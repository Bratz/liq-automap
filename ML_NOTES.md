# LIQ column automapper: notes for ML analysts

What the application learns, how it scores, how it was measured, and where the code review found the
method weak. Written from the code at commit `3161e8a`. Constants are quoted with the file that holds them.

**Names used for the two sides (2026-10-05).** The target is the BaNCS table `IDS_GBP_BP_DOCUMNT`.
The source sample that is mapped into it, `samples/bancs_document_details.csv` (source object
`source_document_details`, "Document Details", 23 columns, 60 rows), is called the **System A file**.
Wherever these notes say "the BaNCS file", "BaNCS: 16 of 17" or "the real file", they mean the
System A file measured against the BaNCS target. Its column names are those of a source dictionary;
whether its 60 rows are an extract from a source system or sample values written to fit that
dictionary is not known, and the target's own sample data is invented from the specification. So
"real" in these notes means real column structure, not confirmed real values.

## 1. The task

Schema matching with instances: for a source file (CSV, header row, up to 5 MB) and a target table,
give each target column the source column(s) that fill it, the rule that turns one into the other,
and a confidence. A person reviews every suggestion; approved ones are stored and used again.

There is one model per target table (`article_model.fit_tables`). Which tables a file feeds is decided
from names only (`structure.suggest`), because a per-table classifier always answers with one of its
own columns and so cannot say "this column belongs to no table here".

## 2. The signals

| Signal | Where | Trained? | What it measures |
|---|---|---|---|
| Value network | `article_model.CharModel` | yes, per table | which target column a single value looks like |
| Name matcher | `automap.header_similarity` | no | how alike a source header and a known name of a target are, by spelling |
| Code-list evidence | `codemap.coverage` | no | share of a column's values that are labels of a target's code list |
| Field term | `names.alike` | pretrained embedding | how alike the two columns' logical names are, by meaning |
| Table term | `names.table_terms` | pretrained embedding | how alike the source object's and the target table's logical names are |
| Reviewer decisions | `automap.suggest`, `planner.plan` | stored | approved / rejected pairs per source system |

### Value network
- Input: the value lower-cased, each character as its code point, padded with -1 to the longest
  training value, standard-scaled per position. No embedding layer, no n-grams.
- Network: Dense 256 (ReLU), Dropout 0.2, Dense 128 (ReLU), softmax over the table's columns.
  Adam, sparse categorical cross-entropy, 30 epochs, batch 256, seed 0.
- Training rows: up to 500 values per target column (`TRAIN_VALUES`), plus up to 500 values for each
  approved mapping, produced by applying the approved rule to the stored upload (`db.approved_samples`).
- Use: up to 300 values of a source column (`PREDICT_VALUES`) are classified; the column's vote for a
  target is the **share of values whose argmax is that target**, not the mean probability.
- A fifth of the values is held back; `accuracy` is per single value on that fifth.

### Name matcher
Both names are normalised (camelCase split, lower case, non-alphanumerics to spaces), short forms are
written out from the glossary, letters are parted from digits, then words are compared pairwise and
averaged in both directions. Two words match at:
- 1.0 when equal;
- 0.5 to 1.0 when one abbreviates the other (same first letter, letters in order; more for a prefix);
- 0.9 when they have the same Metaphone code (`SOUNDS_ALIKE`);
- 0.8 x ratio when `SequenceMatcher` ratio is at least 0.75;
- 0 otherwise. Synonyms score 0.

A name written without separators is also tried as one abbreviation of the other, at 0.8 (`GLUED`).
A target's known names are its column name, its logical name, and every source header approved for it.
The glossary (`glossary.csv`) is mined from the data dictionaries by `glossary.py` and can be edited
by an admin.

### Code-list evidence
For a target with a code list, the share of the source column's values that match a code description
(exact, a word of it, its initials, a prefix, or a near-identical spelling; at least 0.7). Numbers never count. Columns with more
than 50 distinct values are not treated as coded.

### Logical-name terms
Embeddings from bge-small (Q8 GGUF, a llama.cpp container). Cosine similarity is centred on the mean
over the candidates of that source name and clipped to 0..1, because short texts have a high cosine
even when unrelated. A pair with a name missing on either side leaves the term out.

## 3. How the score is put together

For source column *c* and target *t* (`ArticleMapper.match`):

```
evidence = (1 - labels_max) * votes[t] + labels[t]
w        = 0.9 * max over targets of name[c, .]            (W_HEADER)
base     = (1 - w) * evidence + w * name[t]
score    = (base + 0.2 * field + 0.2 * table) / (1 + weights of the terms present)
```

The header weight is not fixed: a header that clearly names some target takes up to 90% of the score,
a cryptic header takes almost none and the values decide.

A suggestion carries a **basis**: `header only` (evidence below 0.1), `values only` (name below 0.3
and code evidence below 0.5), otherwise `model`. One-sided suggestions are never approved automatically.

## 4. From scores to a plan (`planner.plan`)

In order: rules approved for this source system; numbered sibling columns joined; a column split when
its pieces fit different targets better than the whole fits one (bars 0.4 / 0.2, margin 0.05); a
mandatory running-number target generated when no column scores 0.5 for it; then a greedy one-to-one
assignment, best pair first. In the greedy step:
- a pair whose name similarity is at least 0.9 is placed before any pair resting on values (`NAME_FIRST`);
- between targets of the same name similarity and datatype, the mandatory one is taken first;
- a pair scoring under 0.3 is not placed (`PLACE_FROM`); the column is left for the reviewer.

Dates and numbers are read into the target's style before scoring, and a copy becomes a reformat
where the source writes dates, numbers, case or padding differently (`planner.profile`).

The assignment is greedy, not optimal (no Hungarian step).

### Parts that are rules, not models
- **Which tables a file feeds** (`structure.suggest`): from header similarity only. A table is suggested
  when two columns name two of its columns better than any other table's (0.6, and 0.1 clear of the
  rest), when a record-type column's values name it (0.75), or when its logical name is the closest to
  the source object's (table term 0.5 or more) and one column matches.
- **Code values** (`codemap.suggest_values`): a source label is matched to a target code's description
  at fixed scores (1.0 exact, 0.95 a word, 0.85 initials, 0.8 a prefix, else spelling ratio; nothing
  under 0.7, nothing on a tie). Numbers get a suggestion only from an approved crosswalk, or 0.5 when
  the number is itself a target code.
- **Checks** (`structure.build`): one row per key; identical rows collapsed; rows that share a key but
  differ, unfilled mandatory targets and blank mandatory values block saving.
- **SQL** (`sqlgen.statement`): each rule has a fixed SQL form with a cast to the declared datatype;
  code values become `CASE LOWER(TRIM(..))`. Values that are neither translated nor valid codes are
  listed in the script as a warning.

## 5. Confidence levels and automatic approval

| Line | Value | Where | Set from |
|---|---|---|---|
| Not placed below | 0.3 | `planner.PLACE_FROM` | 81 columns the app did not place at 70%: wrong ones scored 0.17 or less, right ones 0.44 or more |
| Low below | 0.6 | `web/src/planState.ts` | 315 simulated columns on the demo schema |
| High from | 0.8 | `web/src/planState.ts` | one file with abbreviated headers |
| Approved for another system | 0.7 | `automap.ELSEWHERE_CONFIDENCE` | hand-set |
| Automatic approval from | 0.8 per table, admin can change | `db.DEFAULT_THRESHOLD` | same as High |

A suggestion is approved on save only when the reviewer left it unchanged, it reaches the table's
threshold, and it rests on both header and values. `article_model.confidence_table` prints the
rejection curve (share right by confidence band) on simulated sources.

The score is not a calibrated probability.

## 6. The feedback loop

Approved and automatically approved mappings (`LIVE`) do three things:
1. for the same source system, the pair is used outright at confidence 1.0;
2. for another source system, it is offered at 0.7 unless the model is surer of something else;
3. at the next retrain, the mapped values join the target's training rows, and for a plain copy the
   source header joins the target's known names.

Rejected pairs are never suggested again for that source system. Logical names and the glossary are
read at training: an edit counts after a retrain.

## 7. The rule builder (`describe.py`)

A reviewer writes one instruction per line; Qwen2.5-Coder 7B (Q4_K_M, llama.cpp, temperature 0)
answers with `{target, rule, sources, params}` under a JSON schema whose enums are the table's
columns, the file's columns and the rule catalogue. The prompt holds the rule list, the table's
specification text, sample values and an optional domain sentence; no worked examples.

The answer is not trusted as it stands (`tidy`): a constant must appear in the instruction; a
constant that is a column name becomes a copy; an instruction with conditional words is answered
"unsupported"; date format, number style and delimiter come from the detectors in `rules.py`, not
from the model. The page marks a described rule for checking, and questions it when the app's own
score for that column and target is under 0.3.

## 8. What was measured

| Set | What | Result |
|---|---|---|
| Simulated sources, 12 tables, 414 columns | planner, columns placed right | 409 (403 before `NAME_FIRST`) |
| Demo schema, 315 simulated columns | top suggestion right by confidence | 100% at 0.6 and above, 73% below |
| NameGuess, 9,218 abbreviated names | name paired with its own logical name | 77.0% to 92.9% with digit split and glued abbreviation |
| SchemaNet bank1-bank2, names only | name matcher F1 | 0.62 strict, 0.80 counting foreign keys (COMA 0.74, LLMatch 0.85 as published) |
| SchemaNet bank1-bank2, 17 columns | with logical-name terms | 12 to 15 right |
| BaNCS document file, 17 columns | with logical-name terms | 16 either way; wrong placements at 70% or more: 2 to 1 |
| SchemaNet imdb-sakila, 16 columns | with logical-name terms | 3 either way |
| Magneto (default settings) against the app's raw ranking | first place right on simulated (414) / facility file (14) / BaNCS file (17) | Magneto 408 / 10 / 12, app 411 / 13 / 16 |
| Rule builder, 50 instructions, live server | usable rules | 38 without examples, 45 with nine examples |
| Rule builder, 35 rule-only cases | by model | 1.5B 16, Phi-4-mini 22, 7B 31 |

The 411 in the Magneto row is the matcher's first place over three runs, before the planner; the 409 in
the first row is what the planner places. They are different measures and should not be compared.

`simulate` fits on half of each table's rows and disguises the other half: headers renamed by one of
four rules (vowels dropped, camelCase, `src_` prefix, four-letter truncation), values upper-cased or
dates rewritten, one column in eight hidden from training as a true no-match.

## 9. Review findings

Ordered by how much they should change what an analyst believes about the numbers.

1. **The simulated benchmark favours the name matcher.** The four header disguises are the kinds of
   abbreviation the matcher is built to undo, and no synonym is ever generated. Values come from the
   same table as the training rows. 409 of 414 is an upper bound; the real files (16 of 17, 12 to 15
   of 17) are the more honest figures, and they are small.
2. **Most figures cannot be reproduced from the repository.** `article_model.evaluate` and
   `confidence_table` are in the repo; the planner benchmark, the NameGuess, SchemaNet, Magneto and
   rule-builder runs were scripts outside it. `evaluate` also runs without logical names, mandatory
   flags and the planner, so it does not measure what the live site does.
3. **The levels were set before the scoring changed.** 0.6 and 0.8 come from the demo schema and one
   file, before the Metaphone, glued-abbreviation and logical-name changes. The logical-name terms
   divide a score by up to 1.4, so a pair that used to reach 0.8 may not now.
4. **Targets without a logical name are favoured over named ones.** Within one source column, a target
   with a missing name keeps `base`; a named target gets `(base + 0.2 * field) / 1.2`, which is lower
   whenever `field < base`. The two are ranked against each other on different scales.
5. **The score depends on whether the embedding server answers.** `names.alike` returns None on any
   error and the terms are dropped without a word. The same file can score differently on two
   requests; only `/health` says whether the server is configured, not whether it answered.
6. **The glossary is in-sample for the BaNCS file.** It is mined from the dictionaries that describe
   that file and its target table. A new source system starts without that advantage.
7. **Automatic approvals train the model on its own answers.** Nobody has looked at an
   `auto_approved` mapping when it enters retraining. The guards (0.8, both kinds of evidence,
   unchanged suggestion) limit this; nothing measures drift.
8. **Class balance is not controlled.** A sparse target column contributes fewer than 500 values; each
   approved mapping adds up to 500 more to its target, with no cap when several uploads are approved
   for the same target.
9. **The value encoding is weak by design.** Code points as scaled numbers put `a` next to `b` and make
   every position its own feature: the same text shifted by one character is a different input. The
   width is the longest training value, so one long free-text value widens that table's input. It
   works here because the header leads and the vote only breaks ties between unlike columns; it cannot
   tell lookalike columns apart (two dates, two amounts).
10. **A vote is a share of argmaxes.** Near-ties between two targets are counted as full votes for one.
    The held-out accuracy is per value on a random split of the same columns; it says nothing about
    column-level accuracy on a new source, is not used for any decision, and is not shown anywhere
    but the self-check.
11. **Logical names count twice.** A target's logical name is one of its known names for the spelling
    matcher and is also embedded for the field term. Both apply only when the source has a dictionary;
    without one the spelling match is the only use, so this is the least of the findings.
12. **All weights and lines are hand-set on small sets.** 0.9, 0.2, 0.2, 0.3, 0.6, 0.8 were each
    picked from a few values tried on 14 to 414 columns, mostly one seed, no intervals; 0.5 (generate a
    running number) and 0.7 (approved elsewhere) were not measured at all. The code says so for the logical-name
    weights: "enough to pick weights that do no harm, not to call them right".
13. **The rule builder offers wrong rules.** Without examples, 38 of 50 usable and 4 wrong rules were
    offered as if right; the automated test uses a stub in place of the model.
14. **No record of which model scored what.** A retrain overwrites the saved models; a stored mapping
    keeps its confidence but not the model, glossary or names it was scored with.

## 10. What would settle the open points

- The benchmark scripts in the repository, run in the test workflow, with disguises that do not come
  from the matcher's author, and results split by disguise kind.
- The rejection curve re-run with today's scoring, to reset 0.6 / 0.8 and the default threshold.
- The glossary mined without the BaNCS dictionary, and the BaNCS file scored again.
- A flag in the response when the logical-name terms were left out.
- An id of the training run stored with each mapping.

Decided on 2026-10-04, not built:
- Finding 4: a target without a logical name counts as zero for the field term, where the source
  column has one. To be measured on the three sets before it is kept.
- Finding 7: retraining learns from admin-approved mappings only; automatic approvals still apply as rules.
- Finding 9: cap the input width; try a character n-gram classifier on the bench, replace only on a yes.
- Finding 13: the prompt keeps no built-in examples; an admin may add examples.

## 11. Gaps against the objective

The objective is transformation code for a source nobody has seen, learned from the target side only:
zero-shot schema matching plus transformation synthesis. Ordered by how much each gap limits that.

1. **Nothing verifies the generated code without labels.** The app blocks on unfilled mandatory
   columns, blank mandatory values and key conflicts. It does not score whether the output casts to the
   declared type, fits the length, has parents for its foreign keys, or resembles the target column's
   own data; untranslated code values are only listed as a warning in the SQL script. Such a conformance score exists for an unseen source, and can also choose
   between rules: the right rule is the one whose output conforms best.
2. **The value model describes values, not columns.** It ignores uniqueness, null rate, cardinality,
   length and character-class distribution, numeric range and value overlap, and has no exact
   detectors beyond dates and numbers (ISO currency and country codes, IBAN, BIC). A column signature compared as a
   distribution gives "no match" as a distance too large, and tells a key from a non-key.
3. **Lookalike columns have no signal.** Two dates or two amounts under cryptic headers are separated
   by nothing. Relations between columns (one date before another, one amount never above another,
   blank together) hold on both sides and can break the tie (Kang and Naughton, matching with opaque
   names and values).
4. **Synonyms need a source dictionary.** Meaning is compared only between logical names. A bare
   header gets spelling only. Embedding the glossary-expanded header would cover files without a
   dictionary; the embedding server is already there.
5. **The transformation language is narrow.** About fifteen single-step rules on one file, row by row:
   no conditions, arithmetic, lookups, or two rules in sequence. Target tables are fed both ways in
   practice (one extract, or several source tables joined); the app covers the first only.
6. **Row overlap** between source and target would give paired examples, the strongest signal in the
   literature. It does not apply here: the target data comes from elsewhere.
7. **Reviewer decisions are not kept as labels.** The suggestion shown is not stored beside what was
   saved, so a new source system cannot be scored after the fact.

Labelled source data does not exist: only the target tables, and one BaNCS file. Accuracy on an unseen
source system therefore cannot be measured yet. Learned weights and calibration can be fitted on
disguised target data split by table, if the disguises come from generators independent of the
matcher (NameGuess abbreviation patterns, a language model that renames, value-format changes), and
must be reported as simulated.

Not worth doing: a larger language model for matching (measured: no gain beyond the 0.3 floor), and a
learned combiner on the labels there are today.

## 12. Consolidated list of gaps

Sections 9 and 11 and the later review merged, duplicates removed. Nothing here is built. "Decided"
marks a fix chosen on 2026-10-04 (section 10).

### A. Evidence and measurement
1. **No real labelled data.** One real source file with 17 labelled columns; accuracy on an unseen
   source system cannot be measured.
2. **The simulated benchmark favours the matcher.** The disguises and the matcher have one author; no
   synonyms are generated.
3. **Most figures are not reproducible.** The benchmark scripts are outside the repository.
4. **The metrics are not the field's.** Counts of columns right; no precision, recall, F1, ranking
   metrics or intervals.
5. **No ablation.** Nothing shows what each signal contributes.
6. **The glossary is in-sample** for the BaNCS file.
7. **The rule-builder test set** was written by the system's author, with no held-out part and no real
   instructions.
8. **Reviewer decisions are not kept as labels.** The suggestion shown is not stored beside what was saved.

### B. Scoring
9. **The score is not calibrated**, and the 0.6 / 0.8 levels predate the current scoring.
10. **All weights and lines are hand-set** on small sets; two were never measured.
11. **Targets without a logical name are favoured.** Decided: a missing name counts as zero, then measure.
12. **Scores change silently** when the embedding server does not answer.
13. **The combination is not learned** from reviewer decisions. Not worth doing until gap 1 is closed.
14. **Logical names count twice** when the source has a dictionary (minor).

### C. The value model
15. **Weak encoding**: characters as scaled numbers, one feature per position. Decided: cap the width,
    test character n-grams.
16. **It describes values, not columns**: no uniqueness, null rate, cardinality, range, or type
    detectors beyond dates and numbers.
17. **"No match" is not modelled**; the 0.3 floor is a heuristic.
18. **Lookalike columns have no signal** (two dates, two amounts); relations between columns are unused.
19. **Class balance is not controlled.**
20. **A vote is a share of argmaxes**, not a mean probability.
21. **Automatic approvals train the model on its own answers.** Decided: retrain from approved only.

### D. Names and meaning
22. **Synonyms need a source dictionary.** A bare header is compared by spelling only.
23. **Source datatypes, lengths and the source table's technical name are not read.**
24. **A new source dictionary needs a commit and a deploy**; only its logical names can be edited on
    the Admin page.

### E. Transformations and output
25. **Nothing verifies the generated code without labels**: no check of type, length, foreign keys or
    resemblance to the target's data.
26. **The rule language is narrow**: fifteen single-step rules; no conditions, arithmetic, lookups or
    chaining.
27. **Several source tables joined into one target are not supported**, and this occurs in practice.
28. **The rule builder offers wrong rules** (4 of 50 without examples). Decided: examples added by an
    admin, plus guards.
29. **The assignment is greedy**, not optimal.
30. **The SQL does not collapse repeated rows**, though the app's own output does.

### F. Operations
31. **No record of which model scored a mapping.**
32. **One shared admin password and no audit trail.**
33. **Saving and the rule builder are open without sign-in** on the public site (accepted for the demo).
34. **Uploaded files are stored whole** and their values used for training; nothing masks or expires them.

### Which matter most
- For trusting the numbers: 1, 2, 3 and 8.
- For the objective (code for an unseen source): 25, 27, 16 and 22.
- Smallest to fix: 12, 20, 21, 22, 29 and 31.

### Libraries
None is missing for what the app does today. scikit-learn and SciPy would be added for the bench
metrics, the n-gram classifier (15), calibration (9) and optimal assignment (29). sentence-transformers,
PyTorch and a vector database are not needed: llama.cpp serves both pretrained models, and 12 tables
need no retrieval.

## 13. Plan

Six phases against the gaps of section 12. Each phase is built and verified locally, reported, and
committed or deployed only on a yes. Nothing is built. Choices made on 2026-10-04: joined sources are
in the plan; a type or length failure blocks saving and poor resemblance warns; the rule language gets
chaining and a conditional value; operations (gaps 32 to 34) are left out.

### Phase 0: measurement first (gaps 2, 3, 4, 5, 6, 8, 31)
- `bench.py` in the repository, using scikit-learn and SciPy for the metrics:
  - disguised target data split by table, with disguises from NameGuess abbreviation patterns, renames
    by the local 7B model (generated once and stored as a file), a meaningless header, and value-format
    changes;
  - the BaNCS file and the facility file as the real sets;
  - precision, recall, F1, mean reciprocal rank, "no match" detection, bootstrap intervals by table;
  - all 32 on/off combinations of the five signals;
  - the BaNCS file scored with a glossary mined without its own dictionary.
- Each saved mapping also stores the suggestion that was shown, whether it was changed, and the id of
  the training run.
- The simulated part runs in the test workflow with a floor.
- Deploy: server only (two new columns).

### Phase 1: small scoring fixes (gaps 11, 12, 19, 20, 21, 22, 29, width cap of 15)
Each is kept only if the bench does not get worse.

| Change | File |
|---|---|
| A missing target logical name counts as zero | `names.py` |
| The response says whether the logical-name terms were used; the page shows a note | `api/main.py`, `Predict.tsx` |
| Class weights; input width capped at the 95th percentile; vote as mean probability | `article_model.py` |
| Retrain from admin-approved mappings only | `db.py` |
| Glossary-expanded header embedded when the source has no dictionary | `names.py`, `article_model.py` |
| Optimal assignment in place of greedy | `planner.py` |

Deploy: server, then page, then retrain.

### Phase 2: conformance check (gaps 25, 23)
- `structure.build` gains, per target column: values that will not cast to the declared type, values
  longer than the declared length, and a resemblance score against the target's own data (length and
  numeric distribution, pattern).
- Type and length failures block saving, with the row count. Resemblance below a line is a warning on
  the rule's row.
- Optional `datatype` and `length` columns of a source dictionary are read, to warn before any data is
  looked at.
- Where the planner has two candidate reformats, it takes the one that conforms better.
- Deploy: server, then page.

### Phase 3: the value model (gaps 15, 16, 17, 18, then 9 and 10)
1. Column signature: uniqueness, blank rate, cardinality, length and character-class distribution,
   numeric range, and exact detectors for currency and country codes, IBAN and BIC. Stored per target
   column at training; compared with each source column as a distance.
2. "No match": the current floor, the first-to-second margin and the signature distance compared on
   the bench; the best replaces the 0.3 heuristic.
3. Lookalike columns: relations between columns (one date before another, one amount never above
   another, blank together) learned from the target and used only to break ties.
4. Character n-gram classifier against the network, headers masked. The network is replaced only on a yes.
5. Last, because everything above moves the scores: calibration and new 0.6 / 0.8 levels, fitted on
   disguised data split by table and reported as simulated.

Deploy: server and retrain; page only if the levels change.

### Phase 4: rule language and rule builder (gaps 26, 28, 30)
- Chaining: an assignment gets an optional list of further steps applied to the first rule's output
  (`substring` then `lpad`). Only single-column rules can be steps. `rules.apply`,
  `sqlgen.expression` and the rule editor change.
- Conditional value: one new rule, "value A when a column equals one of these values, otherwise value
  B or another column". It becomes `CASE` in SQL.
- Rule builder: the schema and prompt gain both; the "conditional words mean unsupported" guard is
  narrowed to what still cannot be done.
- Admin examples: up to ten instruction-and-rule pairs on the Admin page, checked against the rule
  catalogue when saved. The prompt ships with none.
- Guards for the four wrong cases, after each is looked at.
- The SQL collapses identical rows, as the app's own output does.
- Deploy: server, then page.

### Phase 5: several source tables joined (gaps 27, 24)
The largest part; its design is not settled. To be answered before building:
- how the files arrive (several in one upload, or one after another under a named batch);
- where join keys come from (source dictionaries, the reviewer, or proposed from value overlap and
  confirmed);
- what happens to rows without a partner (kept with blanks, or dropped and reported);
- whether one-to-many joins are allowed, and which row wins.

Certain whatever the answers: a target's rules may name columns from more than one source file; the
SQL reads from several staging tables with joins; the checks run on the joined rows; source
dictionaries become editable by an admin.

### Not in the plan
- Gaps 1 and 7 need data that does not exist; phase 0 starts collecting labels from every saved file.
- Gap 13 (learned weights) waits for those labels. Gap 14 is left as it is. Gaps 32 to 34 are left out.

### Order
| Phase | Depends on | Size |
|---|---|---|
| 0 Measurement | nothing | medium |
| 1 Small fixes | 0 | small |
| 2 Conformance | 0 | medium |
| 3 Value model | 0, 1 | large |
| 4 Rules | nothing | medium |
| 5 Joined sources | 2, 4 | largest |

Phase 4 does not depend on the bench and can go before phase 3.

Two risks: the bench's renames need the 7B model and must run on the VM (the local machine is short
of disk); and harder disguises will show a lower figure than 409 of 414, which is the bench becoming
honest, not the app getting worse.

## 14. Progress against the plan

### Phase 0: done (commits `6ffe768`, `1baab1d`, `0ec747c`)
`bench.py` is in the repository; the test workflow runs its quick mode against a floor. Every save
keeps the suggestion shown beside what was saved, with the id of the training run (`shown_plans`).

Simulated sources, 12 tables, three seeds, 414 columns with a target, through the planner:

| Disguise | Right | Precision | Recall | F1 (95% interval) | Matcher's first place | No-match AUROC |
|---|---|---|---|---|---|---|
| Legacy (four renamings by the matcher's author) | 406 | 0.985 | 0.981 | 0.983 (0.969 to 0.995) | 99.5% | 0.79 |
| NameGuess short forms | 409 | 0.993 | 0.988 | 0.990 (0.978 to 1.000) | 98.6% | 0.77 |
| Harder values (codes as labels, number styles) | 406 | 0.985 | 0.981 | 0.983 (0.973 to 0.993) | 99.8% | 0.82 |
| Headers that say nothing | 291 | 0.866 | 0.703 | 0.776 (0.722 to 0.841) | 78.7% | 0.48 |
| Numbered headers (`field_1` ...), before the fix below | 36 | 0.078 | 0.087 | 0.082 | 78.7% | 0.48 |

Names written by the language model on the VM (seed 0): 133 of 138 right over all 153 renames; on the
55 it really put in other words, 45 of 49 right (F1 0.938, interval 0.84 to 0.99), AUROC 0.57. The
model left 50 names unchanged and only shortened most of the rest, even when told not to.

Real files: facility file 12 of 14 placed right (matcher's first place 13 of 14); BaNCS 16 of 17, with
two of six columns that have no target placed anyway.

What this settled:
- Finding 1 (the benchmark favours the matcher): not for abbreviations. Short forms taken from
  NameGuess score as the legacy ones do. Rewordings cost a few columns.
- Finding 6 (the glossary is in-sample): harmless. As shipped, mined without the source dictionary
  and with no glossary at all, the two real files are placed the same; the target's logical names,
  which are also matched by spelling, already cover what the glossary adds.
- The legacy figure is 406 of 414, not the 409 quoted in section 8, which predates the 0.3 floor.
- "No match" is weak with good headers (AUROC about 0.79) and at chance without them.

Which signals do the work (matcher's first place, a tie counted as no answer):
- simulated, usable headers: name alone 100% (legacy) and 99.3% (NameGuess); the value network adds
  nothing there. The simulation cannot measure the network when the header is usable;
- headers that say nothing: the value network alone, 80%;
- BaNCS: name alone 13 of 17, with the value network 16; facility file: all three signals to reach 13 of 14;
- code lists help only where values are labels;
- the field term adds nothing to first place on BaNCS (16 with and without);
- the table term never takes part: it needs two target tables with logical names and one has them.
  Its weight of 0.2 is untested by anything here.

### Phase 1: done (commits `0ec747c`, `6b77038`, `80f3076`, `82581df`; not pushed)
Each change measured on its own against the run before it (seed 0, every disguise, both real files).

| Change | Result | Kept |
|---|---|---|
| Numbered columns joined only when the whole fits better than the parts | numbered headers 12 -> 89 of 138 right; nothing else moved | yes |
| Placement worth most in all (SciPy) in place of best pair first | 100 -> 102 and 89 -> 91 where headers say nothing; more no-target columns left unplaced; nothing worse | yes |
| Retraining from admin-approved mappings only | nothing to measure | yes (decided) |
| A target without a logical name counts as zero | not measurable: every column of the one named table has a name | yes (decided) |
| The plan says when the embedding server did not answer | nothing to measure | yes |
| Vote as mean probability | better on every simulated set but one (AUROC 0.79 -> 0.90 on legacy); BaNCS 16 -> 15, one more wrong placement on the facility file | no: mixed |
| Class weights | worse on most sets; BaNCS 16 -> 14 | no |
| Input width cut at the 95th percentile | three columns lost where only values are left; no gain | no |
| Header embedded when there is no logical name | rewordings 45 -> 45; three to six columns lost where headers say nothing | no: mixed |

Gaps closed: 2, 3, 4, 5, 6, 8, 12, 21, 29, 31, and the numbered-header fault found on the way.
Gaps measured with no fix warranted: 19 (class balance), 20 (vote), the width half of 15, 22 (synonyms:
45 of 49 already right). The vote as mean probability is worth trying again in phase 3, when the 0.3
floor and the levels are set again: it reads as an improvement held back by lines set for the old vote.

### Phase 2: done (commit after `82581df`; not pushed)
- **Type and length check** (gap 25): `structure.misfits` and `conform`. A value the declared type will
  not take stops the save, with the column, the rows and the reason; it is named in the SQL heading and
  shown on the page. Measured on everything the bench places, with the code values the app suggests
  applied first: of 954 right placements over the simulated sets and both real files, 4 are stopped,
  and each holds values with no target code or is a joined set of numbered columns; of 43 wrong
  placements, 17 are stopped. It blocks saving only, like blank mandatory values; export and SQL still run.
- **Resemblance warning: measured and not built.** "Written the way the target writes its own values"
  (letters as A, digits as 9) flagged four right placements on each real file and none of the three
  wrong ones; its AUROC over the simulated sets ran from 0.47 to 0.92 with no pattern. The wrong
  placements the app makes are lookalikes, which resemble the target by definition.
- **Not built:** datatype and length read from a source dictionary (gap 23). No dictionary carries
  them, and the check on the output covers the same failure.
- **A limit kept on purpose:** a number that fits the type but is not in the code list still passes,
  and is only named in the SQL heading.
- **Faults found in the simulation:** a blank was written as the text "nan" in every earlier simulated
  figure; the harder-values disguise restyled dates stored as numbers. Both fixed. The baseline moved
  by one column on two sets.

Baseline after phases 1 and 2 (seed 0, 138 columns with a target per set): legacy 136, NameGuess 136,
renamed 133 (45 of 49 on real rewordings), harder values 135, headers that say nothing 103, numbered
headers 92; facility file 12 of 14, BaNCS 16 of 17.

### Phase 3, first part: done (one commit after `4c903f7`; not pushed)
**The value model was replaced.** Sections 2 and 3 above describe the dense network over character
codes; the app now uses `article_model.ValueModel`: counts of one to three characters in a row
(TF-IDF) into logistic regression. The vote is still the share of a column's values given to each
target. TensorFlow is gone; scikit-learn is a requirement.

Three seeds, 414 columns with a target per set, both models with best pair first at floor 0.3:

| Set | Right: network | Right: n-grams | Wrong placements | F1 (95% interval), n-grams | No-match AUROC |
|---|---|---|---|---|---|
| Legacy | 406 | 411 | 6 -> 3 | 0.993 (0.984 to 1.000) | 0.80 -> 0.91 |
| NameGuess short forms | 409 | 412 | 3 -> 2 | 0.995 (0.988 to 1.000) | 0.77 -> 0.87 |
| Harder values | 406 | 412 | 6 -> 2 | 0.995 (0.989 to 1.000) | 0.83 -> 0.89 |
| Renamed by the language model, all | 397 | 404 | 11 -> 5 | 0.982 (0.957 to 0.998) | 0.67 -> 0.80 |
| Renamed, real rewordings (147) | 132 | 138 | 8 -> 4 | 0.958 (0.912 to 0.993) | 0.49 -> 0.71 |
| Headers that say nothing | 294 | 354 | 45 -> 26 | 0.892 (0.828 to 0.939) | 0.51 -> 0.64 |
| Numbered headers | 268 | 327 | 76 -> 58 | 0.819 (0.737 to 0.906) | 0.51 -> 0.64 |
| Facility file (14) | 12 | 12 | 1 -> 2 | | |
| BaNCS file (17) | 16 | 16 | 2 -> 1 | | 0.80 -> 0.91 |

How it got there, because the first comparison was misleading:
- On seed 0 the n-gram model was better on every simulated set. Over three seeds it was 13 columns
  behind the network where headers are usable. Column by column, it had lost 30 and won 17, and in
  nearly every loss it ranked the right target first and the planner left the column unplaced.
- The cause was the planner, not the model: splits are decided before whole columns are placed, and
  the comma-separated parts of an address with no target were given first_name, last_name and phone.
  The network scored such pieces poorly and rarely triggered it. A piece may no longer take a target
  that another column fits better whole. After that: 2 lost, 11 won; both losses are lookalike amounts.
- **Placement.** The assignment worth most in all (kept in phase 1) places two doubtful columns sooner
  than one sure one: with the n-gram model it moved a right BaNCS column to its second choice to make
  room for a column with no target (15 right, 3 wrong, against 16 and 1). It gained four columns where
  headers say nothing. Best pair first was chosen; SciPy is no longer a direct requirement.
- **Floor.** 0.3, 0.4 and 0.5 were tried with the n-gram model. At 0.5 BaNCS has no wrong placement
  and all six of its columns without a target are left unplaced, at the cost of about five columns
  where headers say nothing and four of the 49 rewordings. 0.3 was kept.

Gaps closed: 15 (encoding), 29 again (by measurement, the other way), and most of 17: "no match" is far
better told apart, though still weak where headers say nothing (AUROC 0.64).
Still open in phase 3: column signatures (16), relations between lookalike columns (18), calibration
and new levels (9, 10), and the vote as mean probability, left out in phase 1 and worth trying again now.

### Phase 3, rest: done (commits `07b0e5f` and the one after; not pushed)
- **Order relations** (gap 18), kept. Measured first: with usable headers, 8 of 10 wrong placements are
  columns that have no target, not lookalikes; where headers say nothing, 14 of 26 are lookalikes the
  target's own order can settle (signing before effective, payment date before value date). At
  training each table records the pairs of date or number columns that keep an order in 95 of 100
  rows; two copied columns holding it the other way round change places. Three seeds: 354 -> 359 and
  327 -> 332 of 414 where headers say nothing, nothing else moved. It cannot settle utilized against
  available (no order between them), which is the facility file's wrong pair.
- **A date is not split.** `2027-03-31` was cut at its hyphens and its parts given to three targets.
- **Vote as mean probability**, tried again on the n-gram model, left out by decision: better on every
  simulated set (rewordings 47 -> 49 of 49; no-match AUROC 0.69 -> 0.81 where headers say nothing), all
  six BaNCS columns without a target left unplaced, one BaNCS column lost to a lookalike account number.
- **Column signatures** (gap 16), measured and not built. Likeness of two columns as columns told a
  column with a target from one without at AUROC 0.88 to 0.90 on simulated sources and 0.47 on BaNCS,
  and lowered the score's own 0.91 to 0.84 when combined. The simulated source is cut from the target's
  table, so the two match as columns by construction. A finding on simulated sources alone would have
  been built, and would have hurt.
- **Confidence levels** (gaps 9, 10). Placements at or above a confidence, three seeds:

  | Confidence | Headers say something: placed / wrong | ...resting on header and values | Headers say nothing: placed / wrong | Sample files: placed / wrong |
  |---|---|---|---|---|
  | 0.90 | 949 / 6 | 893 / 0 | 260 / 7 | 12 / 0 |
  | 0.80 | 1,369 / 11 | 1,301 / 2 | 288 / 7 | 21 / 0 |
  | 0.60 | 1,609 / 11 | 1,528 / 2 | 315 / 8 | 28 / 0 |
  | 0.30 | 1,651 / 12 | 1,559 / 2 | 375 / 16 | 31 / 3 |

  High from 0.8 and Low below 0.6 stand: the three wrong placements on the sample files are all below
  0.6. Automatic approval at 0.8 on header and values: 2 wrong in 1,301 simulated (at most 0.5% at 95%),
  none in 21 on the sample files, which bounds the real error only at 13%. Where headers say nothing,
  no placement rests on both kinds, so none is approved automatically. The score was not turned into a
  probability: with headers it is right 99% of the time at any confidence from 0.3 up, so there is
  little to calibrate, and the 31 real placements cannot check a calibration.
- BaNCS: `PRPS_CODE` and `DCMNT_PRPS` both have `DOC_PRPS` as their target in the truth file, so 16 of
  17 is the most that file allows.

State after phase 3 (three seeds, right of 414 / wrong): legacy 411 / 3, NameGuess 412 / 2, harder values
412 / 2, renamed 404 / 5 (138 of 147 real rewordings), headers that say nothing 359 / 21, numbered 332 / 53;
facility file 12 of 14, 2 wrong; BaNCS 16 of 17, 1 wrong.
What is left wrong is mostly one thing: a column that has no target being placed.

### Phase 4: built (two commits after `5c6a167`; not pushed)
- **A conditional value** (gap 26): the rule `when` writes one value where the first column passes a
  test and another value, or another column, where it does not. Tests: one of a list, blank, not
  blank, above or below a number or a date, equals another column.
- **Chaining** (gap 26): a rule may be followed by up to two more, each applied to the output of the
  one before. Only rules that read one column can follow.
- **SQL** (gap 30): both as SQL. Where a column is a running number, rows are made distinct without it
  and numbered after, as the app does. A test runs the generated statement in DuckDB against what the
  app writes, for a chain, each kind of condition and a repeated row.
- **Rule builder** (gap 28): the prompt and the schema know both. Every value a condition writes or
  tests for must be one the instruction names. An admin can give a table up to five examples; the
  prompt ships with none.
- **Not measured yet.** The prompt changed and the model cannot run on this machine. The 58
  instructions (the 50 used before, 8 for conditions and chains) are in `bench/instructions.json`, with
  `bench.py --instructions` and a workflow to run them against the model on the VM after the deploy.
  Until that has run, nothing is known about how the rule builder does with the new prompt.
- **Not done:** guards for the four wrong rules offered earlier. They are to be read from that run.
- Still not possible in a rule: arithmetic, a lookup into another table, and a choice between two
  columns by a test on a third.

### Phase 4: measured on the VM (commit `f543f95`, live)
The 58 instructions of `bench/instructions.json` through the rule builder and the 7B model:

| Set | Right | Wrong rule offered | Nothing offered |
|---|---|---|---|
| The 50 earlier instructions, before this phase | 38 | 4 | 8 |
| ...with the new prompt, before the guards | 40 | 5 | 5 |
| ...with the guards | 42 | 1 | 7 |
| Conditions and chains (8), no examples | 4 | 0 | 4 |
| Conditions and chains (8), with two examples from an admin | 7 | 0 | 1 |

- Adding the two new rules to the prompt did not damage the old instructions.
- The guards turn a wrong rule into no rule: an instruction that calculates gets none; a constant for
  what reads like a running number is refused; a condition whose two values are the same, or that
  writes a column's name as its value, is refused. One wrong rule is left, a substring of the wrong
  length, which no check can catch.
- Chains work without help (3 of 3). Conditions do not: without examples the model mixes up the two
  values and every condition is refused (0 of 4). With two examples of the same kind for the table, 3
  of 4 are right; the fourth ("above 1") is refused because the instruction does not say the number as
  the model wrote it.
- So conditions through the rule builder depend on the examples an admin gives. Set by hand in the
  editor they work without them.
- The instructions and the two examples were written by the app's author and are close in wording.
  This shows examples can work, not how often they will for a reviewer's own words (gap 7).

### Where the plan stands
Phases 0 to 4 are done and live. Not done: phase 5 (several source tables joined into one target),
which needs four design answers first. Gaps that stay open and why:
- 1, 7: no labelled data from a real source system, and no instructions written by reviewers. Every
  save now keeps the suggestion shown beside what was saved, so labels accumulate from use.
- 13: learned weights wait on those labels. 14: left as it is.
- 16, 19, 20, 22, and the width half of 15: measured, no change warranted.
- 23, 24: source datatypes are not read; a new source dictionary still needs a commit.
- 27: joined sources (phase 5). 32 to 34: operations, left out by decision.
- What still goes wrong most: a column that has no target being placed.

### Phase 5: built (five commits after `3c2c0fe`; not pushed)
Several source files for one target table (gap 27), and dictionaries an admin can upload (gap 24).
- **Join by declaration only.** A source dictionary may give a column `refers: object.column`. One
  file gives a table its rows (the main file, proposed as the one naming most of the table's columns,
  changeable); the others are looked up along declared links, through chains and either way round.
  A file no link reaches is refused by name. Nothing is joined on overlapping values or a guess.
- **Rows.** A main row without a partner is kept with blanks; one with several partners gives a row
  each. Both are counted and shown. For a target with a key, a second partner makes two rows that share
  the key and differ, which the existing check reports and refuses to write.
- **Everything after the join is unchanged**: matching, rules, checks, code values and export read the
  joined rows in place of the one file; a looked-up column is named `object.column`, and its logical
  name from its dictionary is used.
- **SQL**: one staging table per file, LEFT JOINed the same way. A test runs it in DuckDB against what
  the app writes.
- **Saving and retraining**: the upload is stored as one zip of the files with how each table's rows
  were joined, so an approved mapping of a looked-up column is learned from like any other.
- **Not built**: row filters and repeating groups are not suggested for joined files; a table's main
  file is proposed again on the next upload, not remembered; a looked-up file's staging table is
  always named `stg_<object>`.
- **Not measured**: there is no bench for joined sources. The only evidence is one test with two files
  of the demo schema, written by the app's author. How well columns are matched when their names
  carry an object prefix, and how real dictionaries behave, is unknown.

### Source dictionaries in other layouts (commits `e432811`, `73948e0`; live)
Decided on 2026-10-05: what is kept stays one form; what is uploaded may be any layout; nothing is
kept from a guess. No PDF.
- **The kept form** is column, name, key, mandatory, datatype, length, refers. Datatype and length are new.
- **Reading** (`POST /api/v1/dictionaries/read`, nothing stored): a CSV or an Excel workbook under
  its own headings. The heading row is the fullest of the first rows, so a title above it is skipped.
  Each heading is proposed for a role by the name matcher (`automap.ROLES`: the names a role goes
  under in other people's layouts; a heading 0.4 or more alike is proposed, hand-set). The technical
  name is looked for only among headings whose values name each row once: on the layout of
  `SOURCE_DOCUMENT_DETAILS.pdf`, the object-name heading is closer in wording, and the same on every row.
  MANDATORY / OPTIONAL, PRIMARY KEY and Y / N are read; `VARCHAR2(60)` gives its length.
- **Confirming**: the admin sees the proposal, may choose other headings, and edits per column the
  logical name, key, mandatory and what it refers to. Kept by `PUT /api/v1/dictionaries/{object}`.
  A kept dictionary, the repository's included, is changed the same way: this is where links are
  added, since dictionaries as received do not carry them.
- **Declared datatypes held against the target** (gap 23): the check reports, per table, a column
  copied as it is whose dictionary declares it wider than the target or as text where the target is
  a number. A warning shown on the rule, seen before any value is; the values of the file are still
  checked on their own, and that check blocks.
- **Why no PDF**: a PDF holds text at positions, not a table. Extracted, the dictionary PDF gives one
  cell per line, headings wrapped over several lines, and an empty cell simply absent, so a row
  without a logical name is a line shorter and its columns shift. A PDF dictionary is put into a
  spreadsheet first.
- **Limits**: `.xlsx` only, not `.xls`; a "nullable" heading is not read as the opposite of mandatory;
  the role proposal was tried on two layouts (the kept form and the PDF's), so the confirmation step
  is what stands between a wrong proposal and a stored dictionary. The three sample dictionaries
  declare no datatypes, so the warning does not appear with them.
- Gaps closed: 23 (source datatypes), 24 (a new dictionary needed a commit).

### Where the plan stands now
All five phases are built and live. Gaps that stay open: 1 and 7 (no labelled data from a real source
system, no instructions written by reviewers), 13 (learned weights, waiting on those labels), 14, and
32 to 34 (operations, left out by decision). Joined sources have no bench, only tests on demo data.

### A bench for joined sources (`bench.py --joined`; also part of the full run)
With target data only, joined sources with a known right answer are made by cutting: the simulated
source of each table is split into two files, and into three, that share the table's key, with
generated dictionaries that link them in a chain; the app's own join puts them back. The same columns
with the same right targets are scored as one file and as joined files, so the difference is what the
join costs. Each joined set is also run with 20% of every looked-up file's rows left out.

Three seeds, 414 columns with a target per set:

| Set | Right, before the fix | Wrong | No-target columns left unplaced | Right, after |
|---|---|---|---|---|
| One file | 412 | 2 | 100% | 412 |
| 2 files joined | 405 | 9 | 84% | 412 |
| 3 files joined | 406 | 8 | 87% | 412 |
| either, 20% of partners missing | the same | the same | the same | 412 |

- **What it found.** A looked-up column is named `object.column`, and the name matcher compared the
  whole name: the object's name in front counted as words that match nothing and lowered the
  similarity, which let columns with no target compete with well-named ones. Seven columns in 414
  were lost. On the first seed alone it was one column; the three-seed run is what showed it.
- **The fix.** `ArticleMapper._header_scores` compares a column by its own name as well as its
  prefixed one and takes the better. Joined sources then score exactly as the one file does, on every
  figure. A single file is unaffected.
- Missing partners at 20% cost nothing, and two files or three made no difference.
- **The files of `samples/join`** against `bench/truth_join.csv`: the document details file alone
  16 of 17 right; with the party and image files joined 20 of 21, all four looked-up columns that
  have a target placed right and the one that has none left unplaced.
- **What this does not measure.** The cut deals one table's columns out to files; real joined sources
  are different tables with different meanings. This measures the cost of the join's mechanics, not
  whether the right source table is found for a column. The objects are named `src_a`, `src_b`: a real
  object name in the prefix is no longer compared at all, which is safe but also means it cannot help.
  The sample set's two looked-up files are invented, with logical names close to the target's.

### The rule builder with four examples from an admin (run on the VM, commit `a32ec18`)
`bench.EXAMPLES` gained a comparison with a number and a running number, and the workflow a switch to
give the examples to every instruction, not only the conditions. All 58 instructions, same rule-builder code:

| | Right | Wrong rule offered | Nothing offered |
|---|---|---|---|
| No examples | 45 | 1 | 12 |
| Four examples | 50 | 0 | 8 |

By set, no examples -> four examples: the 26 earlier 21 -> 23, the 24 fresh 20 -> 19, the 8 conditions
and chains 4 -> 8.
- **Conditions are all right with the examples** (0 of 4 -> 4 of 4), and two of three running numbers.
- **The examples also cost something.** Four plain instructions that were right without them now get
  no rule ("Received date.", "OU id from the OU code.", "The purpose code fills the document purpose.",
  "When the document is next reviewed."): the model answered with a condition or a constant, and the
  check that a written value must be named in the instruction refused it. Eight instructions moved
  to right, four moved away; none moved to a wrong rule.
- So examples trade plain instructions for conditional ones, and the guards keep the trade from
  producing wrong rules. Whether it is worth it for a table depends on how many of its instructions
  are conditions.
- **One expectation in the set was stale** and is corrected: "Document status is 3 when the status is
  Expired, otherwise 7." was expected to have no rule, from before `when` existed. The model's answer
  to it was right and had been counted as a wrong rule. The figures above use the corrected expectation.
- The third and fourth examples were written after seeing which instructions failed and are close to
  them (same target, or same source column and comparison). The gain on those says what an example
  aimed at a failure does, not what examples do for instructions nobody has seen.

### Two examples against four, all 58 instructions (run on the VM, commit `1c97e53`)
The instruction run takes how many of `bench.EXAMPLES` to give (`--examples=N`; the workflow has the same input).

| | Right | Wrong rule offered | Nothing offered |
|---|---|---|---|
| No examples | 45 | 1 | 12 |
| The first two (a value either way; a value when blank, otherwise the column) | 48 | 0 | 10 |
| All four (with a comparison and a running number) | 50 | 0 | 8 |

- **Two examples lose the same four plain instructions as four do** ("Received date.", "OU id from
  the OU code.", "The purpose code fills the document purpose.", "When the document is next
  reviewed."). The guess that fewer examples would pull less on plain instructions was wrong: the
  pull comes from having condition examples at all, not from how many.
- The third and fourth examples then add what they were aimed at and nothing else: the comparison
  ("above 1") and one plain instruction that happened to come right. They cost nothing further.
- So for this table and these instructions, four examples are better than two, and either is better
  than none; the price of any is those four plain instructions, which get no rule, not a wrong one.
- One run each, temperature 0, 58 instructions written by the app's author.

### Six features for the people using it (five commits after `1c97e53`; not pushed)
Decided on 2026-10-05; built and verified together.
1. **Mapping specification in Excel**, from what a source system has saved: one row per column of
   every target table it fills, filled or not, with the rule in a sentence, its status and the
   confidence it was suggested with; then the columns left out, the code values, the table choices.
2. **Drafts on the server**: the files and the state of the page are kept as the reviewer works,
   listed per source system, open to whoever names it, kept until deleted. The files of a draft are
   stored before anything is saved or approved, and any visitor can open them: acceptable for the
   demo, not for real data without sign-in.
3. **Rows**: the table as it would be written, and the rows behind a problem with the source beside
   the result.
4. **Checked marks, search and filter** in the rules table. Ticks are the reviewer's own record; they
   do not block saving and are not sent to the server except inside a draft.
5. **Suggestions kept**: per save and in total, how often a suggestion was saved as it was, by the
   confidence shown. This reads the `shown_plans` kept since phase 0 and is the first view of real
   reviewer decisions. It is the measure the levels (0.6, 0.8) should be judged by once files are saved.
6. **Target tables on the page**: a table is added with a sample of its data and its dictionary, and
   the demo tables can be switched off. A table without data is refused: the value model and the
   reformat rules learn from the target's own values.

Gaps closed: 8 in full (the labels are now seen, not only stored); the last part of a fresh project
needing files on the server. Still open of the UI review: projects and users, dialect-specific SQL,
a download package, a reconciliation report, versions, notes on a mapping, a "why" for a score.

### The nine remaining items of the UI review (not pushed)
Decided on 2026-10-05; built and verified together. One new table, `mapping_notes`.
1. **Why a suggestion scored as it did.** The best five source columns of each target now carry what
   their score was made of: the share of values voting for the target, how alike the names are, how
   much of the column is labels of its code list, and the two logical-name terms. The page shows it
   under the confidence of a rule and on its alternatives. Only five per target: every pair would
   triple what a draft keeps. Nothing about the score changed; this is `match()`'s own columns shown.
2. **Notes on a mapping**: one per source system and target column, filled or not, kept on save and
   shown to the admin, on Saved mappings and in the specification.
3. **Bulk actions**: the columns shown (after search and filters) emptied, or put back to what was
   suggested; every unused source column left out at once.
4. **Model and service status** (admin): the training in use, what waits for a retrain, and whether
   the rule builder and the embedding server answer (`/health` of each, three seconds).
5. **Progress** (admin): per source system and table, columns mapped, approved, waiting, rejected,
   and the mandatory columns nothing fills. The last rule saved for a column stands.
6. **Import of a specification.** The app's own workbook now holds each rule's parameters and is read
   back exactly. Any other CSV or sheet is read by headings the reviewer confirms; a row with no
   transformation and one source column is a copy, a transformation in words goes to the rule
   builder, and the answer is taken only if it is for the column the row names. A rule that differs
   from the suggestion is marked Imported and counts as to check.
7. **SQL for a chosen database**: generic ANSI as before, PostgreSQL, Oracle, DB2 for LUW. Every rule
   has a form in the three named ones (last word, middle words and the n-th piece included).
   **What was run:** the ANSI and PostgreSQL forms, in DuckDB, against the app's own output
   (`test_core.py`). **What was not:** the Oracle and DB2 forms have never been run against those
   databases; the tests only check that they use the right words (SUBSTR, INSTR or LOCATE,
   REGEXP_SUBSTR, no comparison with `''` on Oracle). Each file says so in its first line.
8. **One package per source system**, from approved mappings only: the specification, the SQL of each
   table, the code crosswalks, a README. Its SQL is built without a file, so it carries none of the
   notes about data; a table saved from several files gets its join from the stored upload.
   Tested: the package's SQL writes the same rows as the page's export.
9. **Reconciliation report** of a file under a mapping, as a workbook: per table the rows in the
   file, read, left out (blank key, repeats), written, keys that disagree, rows without a partner
   and rows added by a join; per column blanks, rows the rule did not fit, values the type refuses.

Not verified: the path from an imported transformation in words through the rule builder (no model
on the development machine; the parts on either side of it are tested), and anything on the live
site. Not built, by decision: undo and redo of a whole table, a history of saves, the rest of joined
files, projects, users.

## 15. Status of the gaps (2026-10-05)

The 34 gaps of section 12, as the sections above record them; nothing was measured again for this
list. 19 closed, 4 measured and left alone, 3 partly closed, 8 open.

### Closed (19)
| Gap | What was done |
|---|---|
| 2 Benchmark favours the matcher | Disguise sets the matcher's author did not write: reworded by a language model, NameGuess, harder values |
| 3 Figures not reproducible | `bench.py` and its truth files are in the repository; a quick run gates every deploy |
| 4 Metrics not the field's | Precision, recall, ranking metrics and intervals in the bench |
| 5 No ablation | Ablation per signal in the bench |
| 6 Glossary in-sample | Measured with the glossary held out |
| 8 Reviewer decisions not kept | The suggestion shown is stored beside what was saved; the admin sees it under "Suggestions kept" |
| 11 Targets without a logical name favoured | A missing name counts as zero |
| 12 Scores change silently | The plan says when the embedding server did not answer |
| 15 Weak encoding | Character n-grams with logistic regression in place of the network |
| 18 Lookalike columns | Order relations between columns swap misplaced pairs |
| 21 Trains on its own answers | Retrains from admin-approved mappings only |
| 23 Source datatypes not read | Read from the source dictionary; a warning when one may not fit the target |
| 24 Dictionary needs a deploy | Uploaded on the Admin page, in any CSV or Excel layout |
| 25 Nothing verifies the output | Type and length are checked and block saving. Foreign keys and resemblance to the target's data are not checked |
| 27 Several source tables | Files joined on the links the dictionaries declare |
| 28 Rule builder offers wrong rules | Admin examples and guards: 1 wrong of 58 without examples, 0 with |
| 29 Greedy assignment | Optimal assignment was tried and was worse; best pair first kept |
| 30 SQL does not collapse repeats | It does, and is written for PostgreSQL, Oracle and DB2 as well (the last two never run) |
| 31 No record of the model | Every training has a run id, stored with each save |

### Measured, no fix warranted (4)
- **16 Column signatures**: helped on simulated sources (AUROC 0.88 to 0.90), failed on the BaNCS file (0.47); not built.
- **19 Class balance**: no effect found.
- **20 Vote as a share**: the mean probability gave a mixed result and was left out.
- **22 Synonyms from a bare header**: 138 of 147 real rewordings already placed right.

### Partly closed (3)
- **9, 10 Calibration and hand-set weights**: the 0.6 and 0.8 levels were measured again and stand
  (2 wrong in 1,301 automatic approvals, simulated). The score is not a probability and the weights
  are still set by hand; on real data the error is bounded only at 13%, from 21 placements.
- **17 "No match"**: far better with usable headers, weak where headers say nothing (AUROC 0.64).
  Most remaining errors are this: a column with no target placed anyway.
- **26 Rule language**: conditions and chains of up to three rules. No arithmetic, no lookup against
  another table.

### Open (8)
- **1 No real labelled data.** One real file with 17 labelled columns. Every accuracy figure is from
  simulated sources or two sample files. The gap that limits the rest.
- **7 Rule-builder test set**: 58 instructions written by the app's author; no held-out part, none
  from a reviewer.
- **13 Combination not learned**: waits on gap 1. "Suggestions kept" now collects what it would learn from.
- **14 Logical names count twice** when the source has a dictionary. Minor, untouched.
- **32 One shared admin password, no audit trail.** Left out by decision.
- **33 Saving and the rule builder open without sign-in.** Accepted for the demo. Drafts widened it:
  uploaded files are stored before any save, and whoever names the source system can open them.
- **34 Uploaded files stored whole**; nothing masks or expires them.
- **Headers that say nothing** (not a numbered gap; the weakest measured area): 359 right and 21
  wrong of 414; numbered headers 332 right and 53 wrong.

### What comes next
Real labels: gaps 1, 7, 9, 10, 13 and 17 wait on them. The site stores every suggestion beside what
the reviewer saved, so a few real source files mapped through it give the first real measurements
with no new code. Before real data goes in, gaps 32 to 34 have to be dealt with.

### Gap 14 tried, and the two lines measured (2026-10-05)
**Gap 14, a target's logical name counted once: built, measured, left off** (`article_model.ONCE = False`).
Where the field term compares a target's logical name with the column's own, the name was taken out
of the spelling match. Only files with a source dictionary can change; both were run both ways, with
the embedding server answering:

| File | Counted twice (as now) | Counted once |
|---|---|---|
| BaNCS document details | 16 of 17 right, 1 wrong; right ones at 0.867 | the same placements; right ones at 0.863 |
| ... with the party and image files joined | 20 of 21 right, 0 wrong; right ones at 0.850 | the same placements; right ones at 0.833 |

No placement moves. Of 23 columns with a dictionary name one changes, `OU_CODE`: its right target
falls from 0.729 to 0.667. The one wrong placement keeps its 0.458. So the change lowers right
answers and leaves the wrong one alone. The two uses are not one piece of evidence after all: one
holds the source's technical header against the target's logical name by spelling, the other holds
the two logical names against each other by meaning. 38 columns of two files: to be tried again
when real files with dictionaries are there.

**`GENERATE_BELOW` = 0.5** (a mandatory running-number target is generated when no column scores
this much for it). `python bench.py --lines`. One target in every table qualifies
(`IDS_GBP_BP_DOCUMNT.ROW_ID`), so this is nine simulated files and one real one:
- with its own column in the file, that column scores 0.875 to 1.0 and is copied, 9 of 9;
- with it taken out, the best any other column reaches is 0.0 to 0.375, and the number is
  generated, 9 of 9; on the BaNCS file, which has no such column, 0.338, and it is generated.

Any line from 0.38 to 0.87 gives these same answers; 0.5 is inside it with room on both sides. It
stands. One target is not much: a second table with a generated key would be the next evidence.

**`ELSEWHERE_CONFIDENCE` = 0.7** (a header approved for another source system is suggested unless
the model is this sure of another target). Every header given a hint, three seeds, 414 columns per
set; right hints say what the header really is, wrong hints the next column's target:

| Headers | Hints | 0.5 | 0.7 (now) | 0.9 | hint always stands |
|---|---|---|---|---|---|
| say something | right | 414 / 0 | 414 / 0 | 414 / 0 | 414 / 0 |
| say something | wrong | 411 / 2 | 402 / 8 | 133 / 212 | 0 / 414 |
| say nothing | right | 392 / 0 | 400 / 0 | 410 / 0 | 414 / 0 |
| say nothing | wrong | 301 / 58 | 239 / 104 | 183 / 151 | 0 / 414 |

(right / wrong; without any hint these sets give 411 / 3 and 359 / 21.)
- A right hint is worth most where headers say nothing (359 right becomes 400), and little where
  they say something (411 becomes 414).
- A higher line trusts the hint more: it gains a few columns when hints are right and loses many
  when they are wrong. From 0.7 to 0.9 with usable headers, nothing is gained and 204 are lost.
  So the line must not go up.
- Going down to 0.5 gains nothing with usable headers and saves 6 columns when hints are wrong;
  where headers say nothing it loses 8 when hints are right and saves 46 when they are wrong, so
  0.5 is better there once more than about one hint in seven is wrong.
- How often a hint from another system is wrong is not known: no two real systems have been mapped.
  The wrong hints here are the worst case (every header, always wrong). 0.7 stands; a mixed result
  is left as it is. A header that says nothing (`field_3`) is the case to watch, since the same
  name in another system need not mean the same thing.

Gaps 9 and 10 after this: no line is unmeasured any more. All are still set by hand, and none is
checked on real decisions.

### The System A file with cryptic headers (2026-10-05)
The System A file's headers replaced, no source dictionary given, the model as the service fits it:

| Headers | Right of 17 with a target | Wrong target | Not placed | Of 6 with no target, placed anyway |
|---|---|---|---|---|
| its own, no dictionary | 16 | 0 | 1 | 2 |
| random letters (`XQZJK`) | 10 | 0 | 7 | 2 |
| numbered (`COL_01`) | 10 | 0 | 7 | 2 |

- From values alone 10 of 17 are found and none of the 17 goes to a wrong target. The simulated
  figure for headers that say nothing was 359 of 414 (87%); here it is 59%.
- Five of the seven not placed are dates: the values say "a date", the target has seven. One more is
  `RMRKS`, whose target `REMARKS` was taken by `DESCR`; the last is `PRPS_CODE`, which shares its
  target with `DCMNT_PRPS`.
- The two placed without a target (`DESCR` on `REMARKS` at 1.0, `REQ_BY_LAW_FLAG` on `IMG_EXT` at
  0.55) are placed with the file's own headers too. Both are marked "values only" and are never
  approved automatically, but the first shows a confidence of 1.0.
- One file, 17 columns, target values invented from the specification. The next thing to try is
  choosing among date targets by the order the dates keep (today the order only swaps two columns
  that were both placed).

### Distribution-based matching: built, measured, left off (2026-10-05)
Zhang et al. (2011), as in the Valentine suite: two columns are alike when their values lie in the
same places, by the Earth Mover's Distance. Built per column, as published, for dates and numbers
(`planner.spread`, `spread_alike`, step 4c of `plan`; the model keeps 21 quantiles per date or number
target, coded ones left out). Used only among source columns whose name says nothing, and only
between targets of one kind; pairs taken best first by score and likeness together; a placement
resting on it alone has the basis "spread of values". `planner.SPREAD = False`.

| Set | Without: right / wrong | With: right / wrong | Placed by spread alone |
|---|---|---|---|
| System A file, cryptic headers (17 with a target) | 10 / 0, and 2 no-target columns placed | 13 / 2, and 3 placed | 6, of which 3 right |
| System A file, its own headers | 16 / 0 | 16 / 0 | 0 |
| simulated, headers that say something (414 x 3 seeds) | 411 / 3 | 411 / 3 | 0 |
| simulated, headers that say nothing | 359 / 21 | 360 / 38 | 19, of which 9 right |
| simulated, numbered headers | 332 / 53 | 333 / 69 | 18, of which 8 right |

- It is right about half the time it acts, on every set. On the simulated sets it adds one right
  column and 16 or 17 wrong ones; those sources are cut from the target's own tables, the case most
  in its favour.
- Why: columns of one kind in one table lie in the same places. On the System A file every date
  scores 0.92 to 0.94 against the target it was given, right or wrong: demand, issue, signed,
  received and scanned dates are days apart. So no floor on the likeness helps (0.3, 0.5 and 0.7
  give the same placements), and it put the mandatory `ISSUE_DATE` on `DEMAND_DT`.
- It also needs source and target to cover the same period, which two invented samples do and a real
  extract need not.
- Left off, as a change that is not a clear gain. What did tell the six System A dates apart, tried
  by hand the same day, is the row-wise form: the order of two dates in a row, the gap between them
  and how often each is blank (6 of 6, the true assignment first of 5,040). That is not built, and
  both samples are invented with the same relationships, so it is not evidence yet either.

### The row-wise form: built, measured, switched on for dates (2026-10-05)
In place of where one column's values lie, how two columns of a kind stand to each other in a row:
the share of rows where one is on or before the other, the gap between them as a distribution
(compared by the same Earth Mover's Distance), and how often each is filled (`planner.beside`,
`stands`; the model keeps these per table for its date columns and for its number columns). Among
source columns whose name says nothing, every way of giving the date columns their date targets is
tried (up to 50,000 ways) and the one where score and standing together are highest is kept. A
column placed on this alone has the basis "spread of values": shown as to check, with "From the
order and gaps between the dates", and never approved automatically.

| Set | Off: right / wrong | Rows, dates and numbers | Rows, dates only (kept) |
|---|---|---|---|
| System A file, cryptic headers (17 with a target; no-target columns placed) | 10 / 0 (2) | 14 / 0 (4) | 15 / 0 (2) |
| System A file, its own headers | 16 / 0 | 16 / 0 | 16 / 0 |
| simulated, headers that say something (414 x 3 seeds) | 411 / 3 | 411 / 3 | 411 / 3 |
| simulated, headers that say nothing | 359 / 21 | 385 / 13 | 383 / 14 |
| simulated, numbered headers | 332 / 53 | 358 / 44 | 355 / 46 |

- Dates only: more right and fewer wrong on every set where it acts, and nothing changed where names
  say something. Every column it placed on this evidence alone in the simulated sets was right
  (17 of 17 and 16 of 16). `planner.SPREAD = "rows"`, `SPREAD_KINDS = ("date",)`.
- With numbers as well the simulated sets gain two or three more columns, but on the System A file a
  column with no target (`DCMNT_SBMTD_ID`) took `DOC_TXN_NUM` from the column that rightly held it,
  and another was placed on `OLD_INSTRMNT_ID`: the gap between two unrelated identifiers says
  nothing. A mixed result, so numbers are left out.
- What this rests on: the simulated sources are cut from the target's own tables, and the System A
  sample and the target's sample are both invented with the same relationships between dates. This
  is the case most in its favour. Real dates have backdating, placeholder dates and columns filled
  for some products only. To be measured again on real target data.
- A model saved before this holds no such facts and behaves as before until it is retrained.

### No source dictionary: the header compared by meaning with the targets' names (2026-10-05, not built)
The header written out with the glossary (`DCMNT_SBMTD_ID` -> "document submitted id") stands in for
the missing logical name and is compared by embedding with each target's logical name: the field
term, which today is absent when the source has no dictionary. This is the retrieval step of the
published name-and-description matchers (ReMatch, Matchmaker, Magneto). An experiment script, three
seeds, embedding server answering throughout; right / wrong:

| Set | A: as now | B: header as the source's name | C: B, and a target with no logical name uses its own name written out |
|---|---|---|---|
| System A file, own headers, no dictionary (17) | 16 / 2 | 16 / 1 | 16 / 1 |
| facility file (14) | 12 / 2 | 12 / 2 | 12 / 2 |
| legacy abbreviations (414) | 411 / 3 | 413 / 1 | 413 / 1 |
| NameGuess | 412 / 2 | 412 / 2 | 411 / 3 |
| reworded | 404 / 5 | 404 / 5 | 405 / 5 |
| reworded, other words only (146) | 138 / 4 | 138 / 4 | 137 / 4 |
| headers that say nothing | 383 / 14 | 383 / 14 | 379 / 17 |

("wrong" counts a column with no target that was placed.)
- B: two more right and three fewer wrong in all, nothing worse anywhere. It only touches the BaNCS
  table, the one target with logical names, so the gain is small because the reach is small.
- C: mixed. Giving every target a name to compare lets a header that says nothing take part:
  a meaningless string still has some likeness to every name, and four right columns are lost.
- Nothing gained on the reworded set, where it was expected to help. The targets' names are two or
  three words ("Issue date"); the published methods embed a description. The test worth making is
  against the long descriptions of a real target dictionary.
- Not built. B would be a few lines in `api/main._source`: where no dictionary is taken for a file,
  the written-out headers are given as its logical names.

### The encoder on values: built, measured, switched on (2026-10-06)
Until now the embedding model was given dictionary names only. Now it is also given values
(`names.meaning`, `meanings_alike`, `nearest`):
- **A term in every score, "what the values say"** (`names.MEANING`, weight `W_MEANING`). Up to 30
  distinct values of a column, the most frequent first, are embedded and averaged into one vector;
  a source column's is compared with each target's, scaled as the logical-name terms are. A column is
  sent only if at least half its distinct values have three letters in a row: dates, numbers and
  identifiers are not. A coded target holds numbers, so its vector comes from the descriptions of
  its codes. A source column with nothing to say gets no term; a target with nothing to say counts
  as zero for a column that has.
- **A code offered by meaning** (`codemap.suggest_values`): where spelling finds no code for a label,
  the label is offered the code whose description is nearest, at confidence 0.6, basis "means the
  same as the description".

Right / wrong, three seeds on the simulated sets, embedding server answering throughout:

| Set | Off | Weight 0.2 | Weight 0.5 (kept) |
|---|---|---|---|
| System A file, cryptic headers (17) | 15, `DESCR` on `REMARKS` | the same | 16, `RMRKS` on `REMARKS`, `DESCR` left out |
| System A file, own headers | 16 | 16 | 16 |
| facility file (14) | 12 / 2 | 12 / 2 | 12 / 2 |
| simulated, legacy abbreviations (414) | 411 / 3 | 411 / 3 | 411 / 3 |
| simulated, harder values | 412 / 2 | 412 / 2 | 412 / 2 |
| simulated, headers that say nothing | 383 / 14 | 385 / 12 | 388 / 12 |
| simulated, numbered headers | 355 / 46 | 385 / 12 | 388 / 12 |

- Better or equal on every set, at both weights; 0.5 is kept because 0.2 leaves the sample files as
  they were. The mistake it was aimed at is gone: the two free-text columns of the System A file
  are told apart, and with cryptic headers that file is at 16 of 17, the most it allows.
- The numbered set gains most (33 more right, 34 fewer wrong) and now equals the set with random
  letters. Not looked into column by column; the likely cause is that numbered siblings joined into
  one text no longer fit a target as well as before, so fewer are joined wrongly.
- What this rests on: simulated sources are cut from the target's own tables, and the System A
  labels are spelt exactly as the BaNCS code descriptions (`RefLetter`, `SpcmnSgntur`), so the sample
  was written to fit the target. The free text on both sides is invented. To be measured again on
  real text; a model in another language would be needed for text that is not English.
- The code offered by meaning is not measured. On five labels written for the purpose against the
  BaNCS status list: "Not needed" was offered Not Required; "Lapsed", "Obtained" and "Turned down"
  were offered nothing; "Banana" nothing. Its two lines (`MEANS_FROM` 0.5, `MEANS_AHEAD` 0.05) are
  set by hand, on the cautious side.
- Values now go to the embedding server: up to 30 per text column of an upload. It runs on the
  same VM; nothing leaves it. A fourth hand-set weight.
- A model must be trained with the embedding server answering to hold the targets' vectors; one
  saved before this behaves as before until it is retrained.

### Plan: weights and thresholds learned from the bench (2026-10-06)
The question: do weights and thresholds learned from the bench beat the hand-set ones on data they
were not tuned on? A "no" is a result too: gap 13 then waits for real decisions. After LSD (weights
by regression), eTuner (tuning on synthetic scenarios made from the target, judged by the final
mapping) and LSM (a small logistic model); against it, YAM++, whose untrained combination ended ahead
of its trained one.

What the bench can teach: the weights of the values vote, the code labels, the name match and what
the values say. Not the two logical-name terms: simulated sources have no dictionary. Those stay 0.2.

1. **Collect.** For every source column against every target of its table: the six signals and
   whether the pair is right. Six disguises, three seeds, 13 tables; kept in `bench_data/pairs.csv`.
2. **Fit candidates**, on some tables and scored on others (the tables in four groups, each scored
   by a model fitted on the other three):
   A, the formula as it is; B, logistic regression on the four signals; C, B with the two
   interactions the formula has (the name weighted by how good the column's best name match is; code
   labels standing in for the values vote); D, C fitted per kind of target (date, number, code, text).
   Judged, as a first filter only, by how often the right target is ranked first and how well right
   pairs are told from wrong ones on the held-out tables. A candidate that does not beat A is dropped.
3. **In the planner.** Each survivor replaces the formula and the whole bench is run, with the
   System A file (its own and cryptic headers) and the facility file. Judged by columns placed right,
   placed wrong, and placed though they have no target: the final mapping, not the pair score.
4. **Thresholds**, for the best candidate only, one at a time: the floor for placing a column (0.3;
   0.2 to 0.5), a name match that goes first (0.9; 0.8 to 0.95), the floor for a placement by date
   order and gaps (0.5; 0.4 to 0.6), the split margin (0.05; 0 to 0.1). Searched on three groups of
   tables with seed 0, confirmed on the fourth with three seeds. The confidence bands and the level
   for automatic approval are left alone: not to be moved on simulated evidence.
5. **Decide.** A clear gain, fixed beforehand: on held-out tables over all sets, more right and
   fewer wrong; no set worse by more than two columns; the System A and facility files no worse,
   under either kind of header; the same direction on each seed. All four, or the hand-set values stay.

Expected before running: about the same as now, most likely; a real risk of better on the bench and
not on the System A file, because simulated sources are cut from the target and a fitted model will
lean on values; per-kind weights may help text and dates.

### Learned weights, steps 1 and 2: no candidate ranks better than the formula (2026-10-06)
`python bench.py --weights`. 35,334 pairs (2,484 right) from 2,754 source columns of the 12 target
tables (eleven demo tables and the BaNCS one; earlier notes that say 13 are wrong), six disguises,
three seeds. What the values say is there for a fifth of the pairs. Each candidate scored on tables
it was not fitted on:

| Candidate | Right target first | Right from wrong (AUROC) | Has a target or not (AUROC) |
|---|---|---|---|
| A, the formula as it is | 0.951 | 0.992 | 0.804 |
| B, logistic regression on four signals | 0.925 | 0.989 | 0.828 |
| C, with the formula's interactions | 0.948 | 0.995 | 0.871 |
| D, as C per kind of target | 0.948 | 0.995 | 0.860 |

- **Ranking: the hand-built formula is not beaten.** C and D are level with it (0.948 against 0.951)
  and B, the plain weighted sum, is clearly worse (0.925): on every set where the header says
  something it loses four to five points. A weighted sum cannot say "trust the name when there is a
  good name match and the values otherwise"; the formula does, and C only catches up by being given
  the same interactions. Fitted, C rebuilds the formula: the name counts through "name x best name".
- **Per kind of target (D) adds nothing** over C. Read on their own, the per-kind weights say what
  one would expect: what the values say counts for text (5.6) and for coded targets (2.3) and not at
  all for dates and numbers; code labels count only for coded targets.
- **Where the learned score is better: telling a column that has a target from one that has none**,
  0.87 against 0.80 by the column's best score. That is the planner's largest remaining error (a
  column with no target placed anyway), so it may show in the final mapping even though ranking does
  not improve.
- By set, right target first, A / C: legacy 0.993 / 0.988, NameGuess 0.993 / 0.990, reworded
  0.981 / 0.976, harder values 0.998 / 0.990, headers that say nothing 0.872 / 0.872, numbered
  0.872 / 0.872. By kind of target both give dates 0.863, the lowest; codes 0.973, numbers 0.977,
  text 0.966 / 0.958.
- By the filter fixed beforehand (a candidate that does not rank better than A is dropped), B and D
  are dropped and C does not pass on ranking. C is the only one with anything to offer, and only
  through the floor for placing a column.

### Learned weights in the planner: worse than the formula; the hand-set values stay (2026-10-06)
Candidate C (logistic regression with the formula's interactions) in place of the formula, every
table scored by weights fitted on the other tables, the two logical-name terms kept as they are.

The formula through the planner, three seeds, floor 0.3 (right / wrong target / placed though it
has no target, of 45 such columns per set):

| Set | Right of 414 | Wrong target | No-target placed |
|---|---|---|---|
| legacy | 411 | 2 | 1 |
| NameGuess | 413 | 0 | 1 |
| reworded | 408 | 0 | 4 |
| harder values | 412 | 0 | 2 |
| headers that say nothing | 388 | 4 | 8 |
| numbered | 388 | 4 | 8 |
| all | 2,420 of 2,484 | 10 | 24 of 270 |

By seed: 807, 803 and 810 right of 828. Facility file 12 of 14 with 2 on a wrong target; System A
file 16 of 17 under its own and under cryptic headers, with 2 and 1 no-target columns placed.

C on seed 0, four sets (552 columns with a target, 60 without), by the floor for placing a column:

| Floor | Right of 552 | Wrong target | No-target placed | Facility | System A, own / cryptic |
|---|---|---|---|---|---|
| 0.1 | 524 | 10 | 10 | 12, 2 wrong | 16 / 16, 1 and 1 placed |
| 0.2 | 514 | 8 | 8 | 12, 1 wrong | 16 / 16, 1 and 1 |
| 0.3 | 504 | 8 | 8 | 12, 1 wrong | 16 / 16, 1 and 1 |
| 0.5 | 487 | 8 | 8 | 10, 0 wrong | 16 / 16, 0 and 0 |
| 0.7 | 472 | 6 | 6 | 10, 0 wrong | 14 / 15, 0 and 0 |

- **Worse at every floor.** On seed 0 the formula misses 21 columns over all six sets and puts 4 on
  a wrong target, so on these four sets it has at least 531 right and at most 4 wrong; C's best is
  524 right with 10 wrong. The numbered set is where it loses most (122 of 138, 8 on a wrong target).
- The better "has a target or not" of step 2 does not carry over: C places no fewer no-target
  columns than the formula until the floor is so high that right columns go too.
- On the sample files C is level or slightly better (one fewer no-target column on the System A
  file, one fewer wrong target on the facility file at floors 0.2 and 0.3). Three columns, against
  a loss of at least seven on one seed of the simulated sets.
- The first condition fixed beforehand (more right and fewer wrong on held-out tables) fails on
  seed 0 by a margin that the other seeds cannot be needed to confirm; the three-seed run was not made.
- Why ranking level and planning worse: the planner's other lines (a name match that goes first, the
  split margins, the running number, the date step that adds the score to the standing) were set
  for the formula's scale, and only the floor was searched. So this says a learned score cannot be
  dropped into this planner, not that no learned score could ever do better in a planner tuned to it.
- **Outcome: the weights 0.9, 0.2, 0.2 and 0.5 and the floor 0.3 stay.** Gap 13 waits for reviewer
  decisions on real files. `bench.py --weights` and the pairs it collects remain for that day.

### Rejected experiments taken out of the code (2026-10-06)
What was measured, did not help, and had been left in behind a switch is removed; the measurements
above stand, and the code is in the history:
- the target's logical name counted once (`article_model.ONCE`, gap 14): commit `ed7b6de`;
- distribution-based matching per column (`planner.SPREAD = "column"`, `spread_alike`) and the
  row-wise form among numbers (`SPREAD_KINDS`): commits `bd33bb5` and `000bc82`;
- `bench.py --lines` (the running-number and other-system lines): commit `ed7b6de`.

Where the sections above name those switches, read "removed". What is live is unchanged in what it
does: lookalike dates are told apart by how they stand in a row (`planner.dates`, `beside`, `stands`),
with no switch; a model keeps the facts under the same key, so a model trained before this needs no
retraining. `bench.py --weights` is kept for the day there are real decisions to fit.

One fault was mended on the way: with several date targets and a single date column under a name
that says nothing, that column could lose the place it had, because the tidying after the search ran
though no search was made. It runs now only after a search.

The whole comparison again after the cuts, through the planner, three seeds: 2,420 right of 2,484,
10 on a wrong target, 24 of 270 no-target columns placed, set by set as before; the facility file
12 of 14; the System A file 16 of 17 under its own and under cryptic headers. Nothing moved.

### Where it goes wrong now (2026-10-06, after the cuts)
Every column of the simulated sources through the planner, three seeds: 2,754 columns, 88 not handled
right (64 with a target not placed right, 24 with none placed anyway).

| Kind of target | Not placed | Wrong target | Placed, has no target | Share of that kind not right |
|---|---|---|---|---|
| code (660) | 17 | 4 | 5 | 3.2% |
| number (432) | 13 | 4 | 10 | 3.9% |
| text (948) | 20 | 0 | 5 | 2.1% |
| date (444) | 4 | 2 | 4 | 1.4% |

- **Dates are now the best kind, not the worst.** At ranking the right date comes first 86% of the
  time; after the step that places dates by how they stand in a row, 1.4% are not right.
- **76 of the 88 are under headers that say nothing** (random letters and numbered, 34 and 34 with the
  no-target ones; reworded 10; the three sets with usable headers 4, 2 and 2).
- **Most are caution, not error**: 54 not placed, 10 on a wrong target.
- **A few columns account for most of it**: `customer.kyc_status` and `risk_rating` (short codes),
  `collateral.insured_flag` (a yes/no flag), `IDS_GBP_BP_DOCUMNT.OLD_REF_ACNT_NO` and `OLD_BP_NUM_REF`
  (identifiers that look like one another), `gl_entry.gl_account`, `loan.principal_amount` against
  `outstanding_amount`, and `DCMNT_LVL_TYPE` taken for `DOC_PRPS` (two coded columns).
- **A column with no target often takes the target of the column that should have had it**: the same
  target shows as "placed, has no target" and as "not placed" for `gl_account` (3 and 4),
  `covenant.actual_value` (3 and 3), `payment.value_date` (2 and 2), `rate_fixing.fixing_date` (2 and
  2). So part of the "not placed" count is this one fault seen twice.
- What these have in common: short codes, flags and bare numbers carry little in their values, and
  nothing else is known of the column. A better classifier of single values has little to work on
  there; the list is in `bench_data/failing.csv`.

### A neural network as the value model, tried again: level with the linear model (2026-10-06)
The value model only was changed; names, embedding terms, weights and planner as they are. Through
the planner, six disguises, three seeds (2,484 columns with a target, 270 without), and the sample
files. Not in the code: experiment scripts only.

| Value model | Single held-back values, mean of 12 tables | Right | Wrong target | No-target placed | Facility (14) | System A, own / cryptic (17) |
|---|---|---|---|---|---|---|
| linear on character 1-3-grams, as now | 0.823 | 2,420 | 10 | 24 | 12, 2 wrong | 16 / 16 |
| feed-forward network on the same n-grams, layers of 256 and 128 | 0.820 | 2,409 | 16 | 30 | 14 | 16 / 16 |
| the same, one layer of 256 | 0.821 | 2,421 | 11 | 21 | 14 | 16 / 16 |
| character-level CNN, start 0 | 0.829 | 2,425 | 6 | 22 | 12, 1 wrong | 16 / 16 |
| character-level CNN, start 1 | 0.828 | 2,421 | 4 | 25 | 12, 1 wrong | 16 / 16 |
| character-level CNN, start 2 | 0.828 | 2,417 | 9 | 22 | 12, 2 wrong | 16 / 16 |

The CNN: characters in order (64 at most), a learned 32-number embedding each, filters over 2, 3, 4
and 5 characters (64 of each), the strongest response of each kept, dropout 0.3, then the targets;
PyTorch, early stopping on a tenth of the values; 3 to 27 seconds a table.

- **On single values the CNN is a little better** (BaNCS 0.63 against 0.615, loan 0.76 against 0.72,
  facility level), the same on each start. The feed-forward network on n-gram counts is not: every
  model given the n-grams lands within half a point, so there the features are the limit.
- **In the final mapping it is level.** Right: 2,417 to 2,425 against 2,420. Wrong target: 4 to 9
  against 10, the one place it is ahead on every start. No-target columns placed: 22 to 25 against 24.
  The three starts differ from one another by as much as any of them differs from the linear model.
- The two feed-forward networks differ from each other by 12 columns from one start each: a single
  start of a network says little. Both put the facility file's two swapped amounts right, which the
  CNN does not; not looked into.
- By the rule used throughout (more right and fewer wrong, the same way on each run), no network
  passes: one CNN start has fewer right than the linear model.
- What it would cost to adopt: PyTorch back on the shared VM, taken off on purpose. For four fewer
  columns on a wrong target of 2,484, on simulated sources, not worth it now.
- What it says about where the errors come from: with a reader that is measurably better on single
  values, the 64 missed columns stay about 64. They are short codes, flags and bare numbers
  ("Where it goes wrong now"), and need something from outside the column.

### The family step: built, measured, kept (2026-10-07)
After LLMatch's Rollup and Drilldown (arXiv 2507.10897): first decide that a column is one of a set of
lookalike target columns, then which. The sets ("families") are proposed by the language model on the
VM from names, datatypes, logical names and code lists (`describe.families`, no data shown to it) and
checked by a person; the dates of a table stay one family by kind. For a source column whose name
says nothing, the share of its values that look like *some* member says it belongs; every way of
giving such columns the family's members is tried, and the one where the score and the fit together
are most is kept (`planner.family`, `belongs`, step 4c of `plan`). The fit of a column to a member:
how alike they are in shape (how often filled, different values for the number filled, the shares of
the commonest values, the usual length), for numbers how they stand to each other in a row (order
and gap, as for dates), and how much of one column's values another has (a reference against the
identifier it refers to). A placement on this alone has the basis "lookalike columns": shown as to
check, never approved automatically.

**The groups.** The model proposed 41 groups over 115 columns of the 12 tables. It groups by topic
more than by likeness ("Currency and amounts", "Names and Addresses"). Nine corrections were made
(`currency` out of the amount groups, `all_in_rate` out of the loan amounts, the BaNCS "Document
Details" cut to its four coded columns, and five groups dissolved): 35 groups over 97 columns,
`bench/families.json`. Other doubtful groups were left as proposed.

Through the planner, six disguises, three seeds (right / wrong target / no-target placed of 270):

| | Without families | With, floor 0.5 | With, floor 0.9 (kept) |
|---|---|---|---|
| headers that say nothing (414) | 388 / 4 / 8 | 405 / 0 / 6 | 405 / 0 / 5 |
| numbered (414) | 388 / 4 / 8 | 405 / 0 / 6 | 405 / 0 / 5 |
| the four sets with usable headers | as before | unchanged | unchanged |
| all (2,484) | 2,420 / 10 / 24 | 2,454 / 2 / 20 | 2,454 / 2 / 18 |
| by seed, right of 828 | 807, 803, 810 | 825, 809, 820 | 825, 809, 820 |
| System A file, cryptic headers (17) | 16, 1 no-target placed | 16, 3 placed | 16, 1 placed |
| System A file, own headers; facility file | 16; 12 | unchanged | unchanged |

- **34 more right, 8 fewer on a wrong target, 6 fewer no-target columns placed**; 36 columns became
  right and 2 no longer are (both in the facility table). By table: BaNCS +20, customer +10, loan +4,
  gl_entry +2, facility -2.
- Two groups place columns on the family's evidence alone, the BaNCS identifiers and the customer's
  codes and flags; the rest of the gain is columns already placed moved to the right member (the two
  loan amounts, the BaNCS coded columns). The doubtful topical groups left in caused no wrong
  placement: light checking seems enough.
- **The floor.** With the date step's 0.5, four columns that have no target were given an identifier
  (`PARTY_ID`, `LEVEL_REFERENCE` on the System A file; two on the simulated sets). Every right
  placement on family evidence alone fitted above 0.9 (20 of them); those four fitted 0.60 to 0.83.
  `FAMILY_FROM = 0.9`. Chosen after seeing these 24: a wide gap, little data.
- Seed 1 places two more no-target columns than before (13 against 11); the other seeds fewer or the same.
- What this rests on: simulated sources, and the groups for the tables that were failing were known
  to matter. A dry run with groups written by hand for four tables gave the same direction. To be
  measured again on a real target with its own confirmed families.
- A model trained without families behaves as before.

### The Admin side, and the columns that fit no member (2026-10-07)

- **Confirming.** Admin > Lookalike columns: per target table, one family per line (a few
  words, a colon, the columns). "Ask the model" fills it from `describe.families` where a language
  model is set up; nothing is stored until Confirm. The server refuses a column the table does not
  have, a date, a column named twice, a family of one. Kept in the `families` table and passed to
  training: **used after the next retrain**. A table with no confirmed family behaves as before.
- **Reported, no more:** a column held against a family, left without a place and fitting its member
  below 0.9 is listed on the mapping page as one that may have no place in the target
  (`plan["fits_none"]`). Measured on the two sets whose headers say nothing, three seeds, 502 columns
  held against a family:

  | | has no target | right |
  |---|---|---|
  | not placed, fit below 0.9 (reported) | 4 | 0 |
  | placed, fit below 0.9 | 0 | 10 |
  | placed, fit 0.9 or more | 4 | 484 |

  So the report is right all four times, and is not made for a placed column: there a low fit was
  right ten times of ten. It does not find the no-target columns that are placed: of the 10 on these
  sets all are placed on their values, 6 with a confidence above 0.9, and neither the confidence nor
  the fit tells them from the right ones. A column left over because every member was taken by a
  better fit is not reported either: not measured.
- Not verified: "Ask the model" through the page against the real model (locally there is none; the
  endpoint is tested with a stand-in, the prompt was run on the VM by the bench workflow).


### The family step on the live site (2026-10-07)

- **Switched on.** "Ask the model" was run through the page against the model on the VM for the first
  time: about a minute, three groups for `IDS_GBP_BP_DOCUMNT`. Its "Document Details" group also held
  `IMG_LOC`, `IMG_EXT`, `VRSN_NUM` and `DOC_TXN_NUM`, which are no lookalikes of the codes; the group
  was cut to the four coded columns, as checked for the bench, and confirmed: identifiers (5), document
  codes (4), `ROW_ID` and `OU_ID`. Then retrained. So the model's proposal needed a correction here too.
- **Live against the bench, column by column**, System A file, 23 source columns (17 with a target):

  | | Bench model | Live | Columns that differ |
  |---|---|---|---|
  | own headers | 20 right | 21 right | 1 |
  | cryptic headers | 21 right | 21 right | 0 |

  Of the 17 with a target both get 16 in both runs. The one difference: under own headers the bench
  model places `LEVEL_REFERENCE` (no target) in `OLD_INSTRMNT_ID` at 0.31, just over the floor of 0.3;
  live leaves it out. Confidences under own headers differ a little on several columns (`OU_CODE`
  0.73 live, 0.88 bench); not traced, the likeliest cause is the embedding server (the local one is
  not the VM's). Under cryptic headers every basis and confidence agrees to two decimals.
- The same two errors on both: `PRPS_CODE` left out (`DCMNT_PRPS` takes `DOC_PRPS`), and
  `REQ_BY_LAW_FLAG` (no target) placed in `IMG_EXT` on its values alone. Under cryptic headers both
  report `PARTY_ID` and `LEVEL_REFERENCE` as fitting no member, rightly.
- The file's rows are the invented sample: this shows that live behaves as the bench does, not how
  either does on real data.

### What waits for a retrain, in one place (2026-10-07)

- `GET /api/v1/waiting`: target tables added or removed, logical names changed, lookalike columns
  changed, approved mappings not learned from yet. A training marks its models with what it was
  given (`told`: the confirmed families, the ids of the approved mappings) and the endpoint compares.
  More than three tables added or removed are counted, not named.
- A model saved before this has no mark: lookalike columns still compare (against none), approved
  mappings are not counted until the next retrain.
- The glossary is not in it: a change there is in force at once.

### Review and Admin: two pages (2026-10-07)

Asked for because the Review page was "too confusing" and a long scroll. Nothing in the matching changed.

- **Review** is one queue: one status filter and one source-system filter for everything, in groups
  of a source system and what it is for (`SYS-A → customer`), collapsed, pending first. A group shows
  only the kinds it has. A line on top says what needs the admin; Suggestions kept and Status and
  progress stay as tabs.
- **Admin** is its own entry in the side rail, behind the same sign-in: one panel on screen at a time,
  under Target (target tables, logical names, lookalike columns), Source (source systems, source
  dictionaries, drafts) and Matching (glossary, rule builder examples, automatic approval). The names
  were kept; each panel has a sentence saying what it is and a mark saying when a change counts.
- One banner for what waits for a retrain, on both pages, and one retrain button, in the bar.
- Not there: approving a whole group in one step; a form half filled in is lost when another panel is
  opened. Not checked: phone width, dark mode.

### Target tables from files (2026-10-07)

Admin > Target tables > Add from files: one workbook, one CSV, or a zip of them.

- **A workbook per table**, named after it. The dictionary is the sheet where most roles find a
  heading, under a title line if there is one; the data is another sheet under the dictionary's column
  names. Which heading is which is proposed once and applies to every file; an admin can change it.
  Two roles were added to a target dictionary: the long description, and the values a column may take.
- **Code lists are made from the dictionary**: the Code Value Domain is the list's name and the Code
  Value Number its values, read either as `1=Active; 2=Dormant` or as `A, B, C`. This replaces the
  earlier decision to keep the allowed values without using them: they now count as code lists do
  (evidence for a column, offers in the code-value step). Allowed values without a domain are ignored.
  The long description is kept in the stored dictionary and enters no score.
- **A CSV is the data alone**: its columns are kept as text, with no key, mandatory columns, code
  lists or logical names, and the page says so before adding. The SQL generated for such a table
  treats every column as text.
- Of a table's data at most 1,000 rows are kept (a fixed random sample). An uploaded table of the same
  name is replaced. A file that does not fit is listed with the reason and left out; the rest are
  added. At most 60 files and 40 MB. The tables are offered after a retrain.
- The workbooks of the last few uploads are kept read in memory, so choosing another heading or adding
  does not read them again (about 1 s against 4 to 5 s); a restart of the server reads again.
- `samples/bulk/fictitious_target_tables.zip` (with `make.py` beside it): five invented tables, allowed
  values written both ways, and two files that do not fit. **Invented**: it tests the upload and its
  page, and says nothing about how the layout of a real dictionary will be read.
- The page was reviewed as a user would meet it and ten things were changed: what happens to a file
  comes first, left-out files on top with the reason on a line of its own, "Will be added" before
  adding, a visible reading state, the nine heading choices behind one line when all are found, a look
  inside a table (columns, declared types, code lists with values), a tick per table, errors beside
  the drop area, a drop area that states the limits.
- Not checked: a real drag and drop, a large zip, phone width, dark mode, keyboard-only use, and one
  workbook on its own through the browser (the API test covers it).

### Saved models of removed tables came back after a restart (2026-10-08, fixed)

- A training saved the models it trained and left the folders of tables it no longer trained; a
  restart loads every folder there is. So after each deploy the live site offered the 11 demo tables
  again, with their old models, although they were switched off. This is also why it listed 12 tables
  on 7 October.
- `article_model.save_tables` now removes the folder of a table it was not given. After the fix was
  deployed and the model retrained, the live site has one table (run `20261008T014708Z`) and the family
  step still reports the two columns that fit no member.
- Seen on the live site on 2026-10-08: after the next deploy restarted the server it still has one table,
  on the same run.
- Any figure read from the live site between a deploy and the next retrain before this fix may have
  been taken with the demo tables present; the BaNCS model itself was always the latest trained.

### The upload tried on the live site, and what that turned up (2026-10-08)

- **Read only, nothing stored**, with the fictitious zip chosen by hand in the page (the browser pane
  does not let a public page read a file from this machine, and that was left as it is). All nine
  headings found; the two files that do not fit on top with their reasons; four tables at 1,000 of
  1,500 rows and one at all 40; code lists read both ways; a table unticked; a heading taken away and
  put back; a CSV on its own with its note; an empty CSV and a text file refused. No sideways scroll at
  a width of 570 px.
- **Timing on the VM:** choosing another heading took 2.5 to 3 s four times, and more than 20 s once,
  the first time. Not explained; it may have been the collision below.
- Not tried on the live site: adding the tables, a real drag and drop, one workbook on its own.
- **Requests that came together after tables were uploaded could fail** (found locally, fixed). The
  uploaded tables are written out as folders the first time they are needed; two requests arriving
  together both found no folder, and one failed with a server error, or could have read a folder half
  written. The page asks for about fifteen things at once after a retrain, so it met this at once: the
  banner of what waits kept a line that was no longer true. The folders are now written by one request
  at a time (`_writing`); a test sends sixteen requests together, and fails without the fix.
- **On the page:** everything is read again after a retrain (the list of target tables kept its marks
  of what was waiting until the next sign-in); an answer about what waits is used only if it is the
  answer to the last question asked; where nothing in an upload fits there is no button, and a line
  says so.
- Left as it is: the banner follows an action by a second or two, and until it has come "Retrain the
  model" can still be greyed out where nothing is approved.
- In the local preview a table trained earlier and not in its fresh database is said to be "from the
  repository": the preview keeps its models and not its database. Not so on the live site.


### The character-level CNN again, on top of the family step: not ahead on any start (2026-10-08)

Asked for because the first comparison (2026-10-06) was made before the family step. The same CNN, the
value model only changed, through the planner with the 35 groups of `bench/families.json`; six
disguises, three seeds; the linear model through the same script. Experiment script only.

| Value model | Single values, mean of 12 tables | Right of 2,484 | Wrong target | No-target placed (of 270) | Facility (14) | System A own / cryptic (17) |
|---|---|---|---|---|---|---|
| linear, as now | 0.823 | 2,454 | 2 | 18 | 12, 2 wrong | 16 / 16 |
| CNN, start 0 | 0.829 | 2,453 | 2 | 24 | 12, 1 wrong | 16 / 16 |
| CNN, start 1 | 0.828 | 2,453 | 2 | 21 | 12, 1 wrong | 16 / 16 |
| CNN, start 2 | 0.828 | 2,445 | 11 | 20 | 12, 2 wrong | 16 / 15 |
| CNN, start 3 | 0.829 | 2,450 | 1 | 26 | 12, 2 wrong | 16 / 16 |
| CNN, start 4 | 0.829 | 2,448 | 6 | 24 | 14 | 16 / 15, 1 wrong |

- **Fewer right on every start** (1 to 9 fewer), **more no-target columns placed on every start** (20 to
  26 against 18). On a wrong target: one start better by one, two level, two worse (6 and 11).
- Where it loses: the two sets whose headers say nothing (402 to 406 of 414 against 405, and 6 to 9
  no-target columns placed against 5). With the header gone the family step leans on the votes to say
  that a column is one of a family, and the CNN's votes take in more columns that have no target.
- The edge it had before the family step, fewer columns on a wrong target, is gone: the family step
  brought the linear model from 10 to 2.
- It still reads single values a little better (0.828 to 0.829 against 0.823), the same on each start.
  As before that does not carry into the mapping.
- Sample files: one start puts both swapped amounts of the facility file right (14 of 14); two starts
  lose a column of the System A file under cryptic headers. No pattern.
- By the rule: fails on every start. **Not adopted; the linear model stays.** The linear figures are
  the ones measured before (2,454 / 2 / 18), so the two were on the same footing.

### The character-level CNN in the code, behind an admin's choice (2026-10-08)

Asked for although it did not pass the bench: so that it can be tried on real data without a change of
code. Nothing about the default changes.

- `charcnn.py`: the network that was measured (characters in order, 64 at most; a learned 32-number
  embedding; 64 filters each over 2, 3, 4 and 5 characters; the strongest response of each; dropout
  0.3; early stopping on a tenth of the values). One fixed start, so a training gives the same model
  again. Saved as its characters and weights in plain numbers and built again when first asked.
- `article_model.VALUE_MODEL` says which model the next training uses; `ValueModel` records which it
  was trained as (`kind`). Admin > Value model sets it (`value_model` in the settings); the banner of
  what waits for a retrain says "value model changed" until the models are trained with it.
- **PyTorch is optional and is not on the VM.** Where it is missing the choice is shown and cannot be
  made, and a training falls back to the linear model whatever the setting says. So on the live site
  the CNN cannot be switched on until PyTorch is added to the server image, which is a decision for
  the shared VM (several hundred MB, and training on its four cores).
- Seen locally: chosen on the page, retrained in about 110 s for 12 tables (the linear model takes
  about 20 s), shown as in use, a plan made with it, and set back.
- The panel states the bench figures beside each choice, so that it is chosen knowing them.
- The page: "Retrain the model" can now always be pressed. It was greyed out while nothing was
  approved and nothing was known to wait, and a click made before the banner arrived was lost.
- Not measured: the CNN as built in, against the experiment script (same network, the start fixed at
  0, which in the script gave 2,453 right, 2 wrong, 24 no-target placed).

### Target tables from their metadata, and their data later (2026-10-21)

How the files really come: one Excel metadata workbook per table and one data CSV per table, uploaded
separately and at different times. The data is synthetic, used only to train. Designed in two rounds of
questions; Admin > Target tables now has **Add metadata** and **Add data**, and nothing else (the
one-table form and its two endpoints are gone).

- **Add metadata:** a workbook or a zip of them. A workbook is for the table its name gives, without a
  suffix such as _metadata, _dictionary or _schema. The table is added with its columns, types, logical
  names and code lists. A CSV dropped here is pointed to Add data. A workbook that also holds a data
  sheet is read with it; one whose data sheet does not fit is reported.
- **A table with no data is added on its names.** `ValueModel` now keeps every target among its classes,
  those with no values too: before, a target column with no values was not scored at all. Its
  suggestions rest on names and code labels, are marked "header only", and are never approved
  automatically. Seen locally: a file planned against such a table placed four columns, three on their
  names and a status code on its code list's labels. Not measured on the bench.
- **Add data:** a CSV or a zip of them, at any time. Each file is shown with a table picker, set to the
  table its name suggests (ACCOUNT_MASTER.csv, ACCOUNT_MASTER_data.csv; a table whose own name ends in
  _DATA first) and changeable; the page says at once whether the columns fit, and the server checks
  again on adding. Exactly the table's columns, or the file is left out with the columns named; one file
  per table. New data replaces the old; 1,000 rows are kept.
- **Metadata again:** a table keeps its data while its columns are the same; otherwise the data is
  dropped and the list says so. Saved mappings that fill columns the new metadata does not have are named.
- **A table that comes with the application** (the BaNCS document table, a demo table) may be replaced
  by an upload of the same name. It starts unticked ("A built-in table: tick to replace it"). Nothing of
  the earlier table stays: its types, mandatory and key marks and logical names are dropped
  (`_train`, `_target_names`). Removing the upload brings the built-in table back.
- **Size:** an upload, and each file in it, up to 50 MB (`UPLOAD_MB`). Uploads pass through Vercel's proxy;
  a probe without sign-in was inconclusive (the server refuses before reading the body). To be confirmed
  with one real 50 MB file, signed in; if it fails, the stated limit comes down and files are cut first.
- `samples/bulk/fictitious_metadata.zip`, `fictitious_data.zip`: the same invented tables in this form, with
  a CSV in the metadata upload, a table with no data file, a data file named with _data, one short of two
  columns, and one with no metadata.

### What the specification says beyond the columns (2026-10-21)

Checked against the BaNCS interface specification (IDS_GBP_BP_DOCUMNT_V1.0): of what it says per column,
only the field name, short description and the four code lists entered the score; types and M/O were
constraints; the field description and target comments reached only the rule builder's prompt; the
mapping status was not used at all. Three changes, as the user chose:

- **Mandatory is read only from a mark that says so** (M, Y, Yes, Mandatory, Required, PK, ...). Before,
  anything not in a short list of "no" words counted, so "O" from an M/O/CM column was mandatory. CM
  (mandatory on a condition) is not mandatory. "M/O/CM" is now recognised as the heading.
- **Mapping status.** NA: the column is not mapped in this migration; no source column is placed in it
  and the page says so. DERIVED: not filled by a guess; the page says it needs a rule. A rule approved for
  the source system still applies. Read from a "Mapping status" heading, kept as `status` in datatypes.csv.
- **Defaults.** A target comment such as "Hence defaulted to 7" makes the column the constant 7, whatever
  the file has, marked "specification default" and never approved automatically. A rule approved for the
  source system wins. Read from a "Target comments" heading, kept as `default` in datatypes.csv.
- The repository's BaNCS table now carries them: OLD_ACNT_NO, OLD_REF_ACNT_NO, OLD_INSTRMNT_ID and
  OLD_BP_NUM_REF are NA; DOC_TXN_NUM is DERIVED; DOC_STAT 7, VRSN_NUM 1, DCMNT_LVL_TYPE 41.
- `datatypes.csv` is read with "NA" as text: pandas reads NA as a missing value by default, and the four NA
  columns had lost their status that way.
- Effect on the System A file: the three defaulted columns no longer take DCMNT_STAT, DOC_VER_NUM and
  LVL_TYPE, and ACCOUNT_REF no longer goes to OLD_ACNT_NO (NA), so 11 source columns are unused and have
  to be marked not migrated before saving. The source column DOC_TXN_NUM, the same name as the target,
  is not placed either: the specification says DERIVED.
- **The bench does not use this**: `bench.targets()` trains without the specification's status and
  defaults, so the figures stay a measure of matching. Through the app, the BaNCS table now behaves
  as the specification says, which the bench's truth (written before) does not.
- Not done (item 4, asked separately): reading valid values written the specification's way, the list
  name and its values in one cell ("d_DocRqdPurpose : 1-AccountOpening", "2->Not Received").

### The first real target files (2026-10-22)

Four BaNCS interface specifications (IDS_GBP_BP_ADDRESS_V1.5, _BASIC_V1.15, _CONTACT_V1.4, _IDENTFN_V1.5)
and their extracts (BP_ADDRESS.CSV and so on), uploaded through the page on the local preview. At first
nothing could be added. What was wrong, and what was done:

- **Every workbook was refused**: its change log, sign-off and issue sheets were taken for the data sheet.
  A sheet is now taken for the data only if most of the dictionary's columns are among its headings.
- **Three extracts are separated by |**, and some rows end in more separators than the header has
  columns. A CSV is now read with whichever of , | ; or tab splits its first row most; empty trailing
  fields are dropped, a row with real values beyond the header still fails. (The same reader serves the
  source files on Map a file.)
- **"NA" was read as a missing value** in workbooks and CSVs (pandas' default): a mapping status NA
  looked blank (17 columns of BASIC), and a STATE value NA was lost. Only an empty cell is missing now.
- **The source half of a specification was read**: TABLE/FILE NAME was taken for the code-list heading.
  The headings from SOURCE SYSTEM on are now left out.
- **Extracts carry ~23 load-control columns** (STATUS, ERR_MSG, LST_UPDATE, USR, BP_ID, NUM1-4,
  ATRBT1-4 ...). As the user chose, they are left out of the kept data and listed; a column the
  metadata has and the file lacks still refuses the file. Names are matched without regard to case and
  spaces (TLPHN_NUM_Mobile, "AREA_CODE ", EXT_VAL21 with a non-breaking space).
- **Dates are written 2011-02-22 00:00:00.0**, which no date format matched: added as
  "YYYY-MM-DD HH:MM:SS.f" (read; written with the time at midnight, in SQL too).
- **Revised marks** ("O" then "M" in one cell, "NA" then "YES"): the last line counts.
- **Defaults**: only a plain "Defaulted to X" is a constant. One under a condition ("Defaulted to
  English. if none applicable", "can be defaulted to 5 for Individual") is shown beside the column as a
  hint; "default can be 01-01-1900" had been read as the value "can". A mapping status DEFAULT with no
  value is a hint too.
- **A datatype TBD** is taken as text.
- **Table names**: the table is the data file's name, so the workbook's name loses its IDS_<system>_
  prefix and its version: IDS_GBP_BP_ADDRESS_V1.5 is BP_ADDRESS.
- Result: four tables added (101, 36, 26, 23 columns); data for BASIC, CONTACT and IDENTFN, 69
  load-control columns left out; BP_ADDRESS stays on its names, because its metadata lists DIST and TALUK
  and its extract does not. Trained: dates recognised in BASIC and IDENTFN; 17 NA columns held in BASIC.
- Still open: no code lists from these workbooks, because their valid values are written in several
  ways and some refer to code-list sheets (item 4, waiting on these very files); no column is marked as
  the key; the repository's BaNCS table keeps the name IDS_GBP_BP_DOCUMNT while these lose the prefix.
- **Item 4, built from these files (same day):** a VALID VALUES cell is read line by line: a list name
  (d_AddrTyp, "Domain:d_AddrTyp", c_custClassification), then a value and its label either way round
  (1-Official, 1->Married, 1:Yes, 10001 GOVERNMENT, Individual - 1, Yes – 1 – Create Customer Role);
  prose lines are passed over. A column whose values sit in a sheet of codes (Profession, SUB_GROUP,
  BSR_ORG_CODE, INDSTRY_CLSFTN_CODE) takes them from there. 44 columns' values are read in the four
  workbooks; 25 code lists come of them. 20 columns give values with no list name and, as the user chose,
  are not made code lists. A list several tables name (d_AddrTyp: 39 values in ADDRESS, 4 in CONTACT)
  holds all their values together.
- **ROW_ID is the key** where a workbook marks none.
- **The built-in table is renamed BP_DOCUMNT** (targets/bp_documnt), so every BaNCS table is named as its
  data file. On start the server renames what the database holds under IDS_GBP_BP_DOCUMNT (lookalike
  groups, thresholds, mappings, notes, drafts; never the stored rows), once, and drops the saved model
  of the old name so it is trained again. The bench's truth, renames and families follow; figures for
  the table in this file before today are under its old name.

### A source that knows nothing of the target: groups and two-digit years (2026-10-22)

`samples/vsam/CUSTMAST.csv`: 12 customers of a legacy customer master, 48 COBOL-style fields, two
address sets (ADR1-*, ADR2-*) and two identification sets (ID1-*, ID2-*), CCYYMMDD and YYMMDD dates, no
source dictionary. On the live site it found BP_BASIC, BP_ADDRESS, BP_IDENTFN and BP_CONTACT by column
names, and showed three faults of the structure step and one of the dates:

- **Sets merged.** The "rest of the set" step joined every numbered template whose first word was among
  those matched, across sets: one group of addresses and IDs together, given to BASIC (21 rows for 12
  customers) and ADDRESS. Now numbered templates form one set by their first word (adr, id, coll); a set
  may feed a table when two of its templates name different columns of it, and a table takes the set
  naming most of its columns.
- **ADR1-LN1 skipped.** A name with two numbers was never numbered. It is now numbered by the number its
  single-numbered siblings use (ADR1-TYP), else by its first.
- **No sense of which tables repeat.** Learned at training now (`article_model.repeats`): a parent is a
  column in several tables' data, filled and distinct on every row of one of them (OLD_BP_NUM); a table
  repeats when that column repeats in it. If no table repeats, the data says nothing (None for all) and
  names decide. A table its data shows as one row per parent takes no group. An admin can set it per
  table (Admin > Target tables > Repeating groups), used from the next suggestion without a retrain.
  On the live tables: BP_DOCUMNT repeats (1,000 rows, 247 partners); BASIC, CONTACT and IDENTFN have one
  row per OLD_BP_NUM in their synthetic CSVs, so IDENTFN is refused the ID set until the admin says
  "Takes them" or its data has several IDs per customer.
- **YYMMDD.** Added to the date formats, pivot 50 (00-49 = 20xx), in the rule and in the SQL. CIF-OPN-DT
  (060317, 950822) now fills OPENG_DT.
- Result, locally on a copy of the live set-up: BASIC 12 rows with no group, ADDRESS 17 rows with lines
  1 and 2, IDENTFN 12 rows (the learned refusal above). Not changed: OLD_BP_NUM still rests on value votes
  that tie (CIF-NO, LAND-NO, ID1-NO are all digit strings), and short legacy names give header-only
  pairs that are wrong (TTL to VALID_TILL). The bench does not go through the structure step: no figures
  move.

## 16. Plan: what the system knows, and finding it again (2026-10-22)

The review of the same day: no retrieval anywhere. Embeddings compare two short texts (a source's and a
target's logical name, what values say); the rule builder is handed a whole specification cut at 12,000
characters, and nothing at all for the tables uploaded from the IDS workbooks; a target's long
description is read and used nowhere; an approved mapping is found again only under the same header.
Four phases, in this order, each one measured and left out on a mixed result (the user's rule).

| Phase | What | Measured by | Done when |
|---|---|---|---|
| 0 | Source column names (commit `a135a03`): names from a dictionary or the reviewer compared like a header; names proposed by the glossary, then the model | `bench.py --names` on the VM; CUSTMAST against the BP tables | the model's names measured; kept or left out |
| A | **Target column documents**: one text per target column (logical name, long description, comments, valid values), embedded at training; a source column's name compared with it | the bench on the VM (the embedding server is there only); CUSTMAST against BP_ADDRESS, which has no data | bench not worse; BP_ADDRESS better |
| B | **Rule-builder retrieval**: an uploaded table gets its specification from its workbook; for an instruction, the columns it is about are retrieved from the documents of A and given in place of the whole text | `bench.py --instructions` (58) on the VM, before and after; new instructions on the BP tables | not worse on the 58; the BP tables get a specification |
| C | **Source memory**: every approved source column kept with its name, a summary of its values and its target, and found again by likeness for a new file's column: a signal, and examples for the name proposer | a bench set: approvals from one disguise, a new file in another | better on the new file, no worse without memory |
| D | **Copybook reader**: a COBOL copybook (levels, PIC, OCCURS, REDEFINES, FILLER, 88-level values, comments) read as a source dictionary | a copybook for CUSTMAST: names, types, repeating sets and code values against the file | CUSTMAST maps at least as well as with proposed names |

Each phase starts with the user's answers to its design questions (asked before building), ends with
tests, the bench, an entry here and a question before it is pushed.

### Phase A: target column documents (built; neutral on CUSTMAST)
- A target column's document: its logical name, long description, comments, up to 12 labels of its code
  list, and its type in words (`article_model.document`). Comments are now kept with an uploaded table's
  dictionary; `automap.load_documents` reads `long` and `comments` from datatypes.csv. The field term is the
  better of name against name and name against document (the user's choice: best of both), weight 0.2.
- New bench set, `python bench.py --bancs`: CUSTMAST.csv against the four BaNCS tables of `bench/bancs`
  (made from the IDS workbooks and CSVs in `bench/bancs/raw` by `bench/bancs/make.py`, the way the site
  reads an upload; BP_ADDRESS names only), planned as the site plans it (columns offered per table, the
  repeating groups), against `bench/custmast.json` (a draft truth the user is to check; 36 columns with a
  target). Embedding server local (bge-small Q8_0, llama.cpp b11819):

| | right | placed |
|---|---|---|
| no names, no documents | 17 | 30 |
| no names, documents | 17 | 30 |
| names a reviewer would accept, no documents | 18 | 31 |
| names, documents | 18 | 31 |

- Field weight tried at 0.35 and 0.5: names 20 right (from 18), documents still nothing. The documents rank
  the right target first where names do not for BR-CD (MU_ID, "base branch code"), BIRTH-INC-DT
  (DT_OF_ORGN, "date of birth or incorporation"), PREF-LANG and LST-MNT-DT, but at these weights never move a
  placement. CIF-NO ("Customer Number") is like nothing in "Old BP Reference" to bge-small.
- The other bench sets have no documents (the demo tables and the repository's BP_DOCUMNT have no long
  descriptions): unchanged by construction.

### Phase B: rule-builder retrieval (built; to be measured on the VM)
- For each instruction, the documents of the 8 target columns it is most likely about (those it names first,
  then by embedding, else by words; `describe.relevant`) go at the end of the prompt. Everything before them
  is the same for every instruction of a table, so the model server still reads that part once. An uploaded
  table, which had no specification text at all, now has its columns' documents.
- Checked by hand on BP_ADDRESS: "Old BP reference is the CIF number" -> OLD_BP_NUM first; "Place is the city
  of the address" -> PLC, CITY; "Area code comes from the PIN" -> AREA_CODE. Not measured: the 7B model runs on
  the VM only; `bench.py --instructions` is to run there after the push, before and after.

### Phase C: the memory of a source system (built; measured, kept)
- `memory.py`. A column an admin approved in a source system is remembered with its target, a sample of its
  values and the name in words the reviewer had for it (kept with the mapping in `source_names`, shown in
  Review). A new file's column is like a remembered one when its header is like the remembered header or
  name (0.6) and its values are of the same kind and alike in shape (0.7): both, as the user chose. Per
  source system only.
- It proposes the remembered name first ("remembered", before the glossary and the model), shows the model
  up to 8 of the system's accepted names as examples, and counts in the score: the remembered target rises
  (and never falls), the column's other targets fall (W_MEMORY 0.5). A placement it took part in has basis
  "remembered" and is never approved automatically.
- Lookalikes: a column whose two likest remembered columns fill different targets of one table within 0.15
  of each other gets nothing from memory (scanned_dt was as like the remembered signedDt as src_scanned_dt);
  a remembered column is recalled for one column of the file.
- Measured (`bench.py --memory`, embedding server local):

| Set | without memory | with memory | with memory and its names |
|---|---|---|---|
| CUSTCOMM.csv, the system's second file, after CUSTMAST's truth was approved (16 with a target) | 4 | 4 | 8 |
| simulated, legacy disguise approved: NameGuess (138) | 138 | 138 | |
| ... renamed (138) | 137 | 137 | |
| ... headers that say nothing (138) | 137 | 137 | |

- On the way: mixing memory in like the other terms lowered a right pair whose memory (0.63) was weaker than
  its own score (avail_amt, 3 lost on NameGuess); taking only the rise lost what lowering the column's other
  targets gave (a mobile number remembered as such stops competing for OLD_BP_NUM). Both kept as above.
- CUSTCOMM's truth is in `bench/custmast.json` ("second"), with CUSTMAST's: both drafts for the user to check.

### Phase D: COBOL copybooks and fixed-width files (built; measured, kept)
- `copybook.py` reads a copybook (levels, PIC X/A/9/S/V, DISPLAY, COMP/BINARY, COMP-3, COMP-1/2, SIGN
  LEADING/TRAILING SEPARATE, OCCURS, REDEFINES, FILLER, 88 levels, comment lines) and a fixed-length file with
  it, in cp037 unless another code page is chosen (cp500, cp1047, cp273, ASCII). As the user chose: an OCCURS
  field is named ADR-TYP-1, ADR-TYP-2; REDEFINES reads the first layout and lists the others; several 01
  records are record types (a record goes to the layout whose first field holds its VALUE or one of its 88
  values, and RECORD-LAYOUT says which); 88 values are the labels of their field's values. OCCURS DEPENDING
  ON and variable-length records (RDW) are refused with a sentence.
- Admin > Source dictionaries takes a .cpy: each field with its name from the comment above it, its type and
  length; the copybook is kept with the dictionary (setting `copybook:<object>`) and an edit keeps it. Map a
  file takes a .dat: the reviewer picks the source object whose copybook reads it, and the code page.
- The 88 labels count twice: a coded column's labels evidence reads M as Male (`article_model.signals`), and
  the code values offered for a copied column are matched by their labels and shown as their values.
- `samples/vsam/CUSTMAST.cpy` and `CUSTMAST.dat` (12 records of 531 bytes, EBCDIC, the last maintenance date
  packed): written from the CSV and read back the same, value for value.
- Measured (`bench.py --copybook`, embedding server local), CUSTMAST against the BaNCS tables, 36 with a target:

| | right | placed |
|---|---|---|
| the CSV, no names | 17 | 30 |
| the CSV, names a reviewer would accept | 18 | 31 |
| the fixed-width file with its copybook | 21 | 32 |

  BP_BASIC goes from 10 to 13: the copybook's comments ("date of birth or of incorporation", "title or
  salutation") and its labels say more than the short names a reviewer would accept.

### Where the plan stands (2026-10-22)
- Built and committed locally, nothing pushed (the user chose: all local first, one push at the end).
- Measured here: A neutral, C and D kept. Still to measure on the VM after the push, with the 7B model: the
  names it proposes (`bench.py --names`, workflow "Bench: proposed source names") and the rule builder with
  retrieval (`bench.py --instructions`, before and after).
- For the user to check: the truth of CUSTMAST and CUSTCOMM in `bench/custmast.json` (drafts; "unsure" lists
  the choices that could go either way).

### The copybook reader extended, checked against Cobrix (2026-10-22)
- A library was looked for first. cobolio 0.1.5 (MIT), the closest in Python, was installed and tried on
  CUSTMAST: it crashed on 88 levels inside an OCCURS group, sized `S9(4) COMP-4` as 4 bytes (every later field
  shifted), dropped a COMP-2 field without a word, and keeps neither 88 values nor comments; it was uninstalled.
  The other Python projects found are parsers only, use their own layout format, or have no licence. Cobrix
  (Scala on Spark, Apache-2.0) covers everything but needs Spark. The user chose to extend `copybook.py`.
- Added, as the user chose: record formats Fixed, Variable (RDW), Variable blocked (BDW and RDW), and a fixed
  layout whose records are as long as their OCCURS DEPENDING ON counts, found by trying each in that order
  (Detect, the default) or chosen per file; OCCURS DEPENDING ON with columns up to the maximum, those beyond a
  record's count blank; COMP-1 and COMP-2 as IBM hexadecimal floats unless IEEE is chosen per file. A variable
  record shorter than its layout has its missing last fields blank. Map a file has the three choices beside
  the code page, sent as one `reading` ("cp037,detect,ibm"), and says which record format a file was read as.
- `bench/cobrix_check.py`: four of Cobrix's own test cases (its copybooks, its EBCDIC and ASCII files, the output
  its tests expect; kept under bench_data/cobrix, not in the repository), compared field by field:

| Case | Records | Fields compared | The same |
|---|---|---|---|
| test1: fixed, OCCURS DEPENDING ON, COMP, COMP-3 | 10 | 94 | 94 |
| test6: every numeric type, IEEE floats | 100 | 19,500 | 19,500 |
| test13b: variable (RDW), 100-byte file header and 120-byte trailer skipped | 20 | 120 | 120 |
| test21: nested OCCURS DEPENDING ON, records sized by their counts | 5 | 18 | 18 |

- What the comparison found and was fixed: edited pictures (`S9(3).99`, `+9(6)V99`, `Z(6)VZZ-`; the point
  takes a byte, a V does not), `COMP-0`, PIC P scaling (`PPP9(5)`, `9(5)PPP`), binary fields over 18 digits
  (sized as Cobrix does), low values and control bytes in text (read as spaces), and singles printed short
  (-30503.93, not -30503.9296875).
- Left as differences of choice: Cobrix's default code page blanks every character outside ASCII, cp037 reads
  them (an accented name keeps its accent); Cobrix's expected decimals over 15 digits went through a double and
  lost their last digits, ours are exact (the check compares those to a double's precision).
- Not covered by these cases: IBM hexadecimal floats (test6 uses IEEE) and blocked files (BDW); both only by
  the self-check, on bytes worked out by hand. Not read: a file's own header and trailer records (Cobrix skips
  them by byte counts given per file), PIC G and N, level 66 RENAMES.

### CUSTMAST.dat on the live site (2026-10-23)
- The copybook was kept as the dictionary of `custmast` and CUSTMAST.dat read: 12 records x 47 columns, fixed
  length, names from the comments, 88 labels in use (SEX_IND at 1.0). Faults found and fixed:
  - **Sets numbered by the wrong number.** A copybook flattens OCCURS as ADR-LN1-1; the set step numbered
    two-number names by the number placed as in ADR1-TYP (after the first word), so line 1 of address 2 was
    read as part of set 1 (BP_ADDRESS 23 rows, not 17; line 1 of both addresses joined). It now takes the
    number in the place its single-numbered siblings carry theirs, the end first, then after the first word.
  - **BP_BASIC took 46 s to plan on the VM** (five tables at once: 502 from the proxy), CSV and .dat alike:
    the Profession code list (3,312 labels, from a code sheet) was fuzzy-matched against every value of every
    column on each of the planner's passes. `codemap.best_label` now keeps its answer per value and code list:
    locally 256 s to 65 s the first time, 6.7 s after; the figures are unchanged.
  - The page: one source-object select for a .dat (its copybook's), the copybook's messages, "mainframe
    file" rather than "fixed-width", and Column names counting the dictionary's names as in use.
- Not changed (reported): the ID set prefers BP_DOCUMNT to BP_IDENTFN when its names say "ID Document Type";
  BP_ADDRESS (names only) fills little; several wrong name-only pairs in BP_BASIC.
- **The label lookup, made fast without changing an answer** (same day). The cache alone left the first plan
  of BP_BASIC at 35 s on the VM. `codemap.best_label` now prepares each code list once (normalised text, words,
  initials, letter counts) and compares a value with a word letter by letter (SequenceMatcher) only when the
  two upper bounds of that comparison (the lengths; the letters they share, i.e. quick_ratio) reach the 0.7
  threshold. A score under 0.7 is never used (no code is suggested), so it is not worked out exactly. Checked
  against scoring every label on BP_BASIC's four largest lists (Profession 3,312 labels, SUB_GROUP 312, and two
  more) with 592 values: 2,368 pairs, the same code and score in every one; 226 s to 22 s. BP_BASIC's first
  plan locally 256 s to 15 s, the same 29 columns filled; the copybook bench unchanged (21 right).

### The hand-set weights out of the code (2026-10-23)
- `weights.json` holds the 33 hand-set weights and thresholds (how the signals add up, placing, column names,
  tables and rows, code values, memory, the page's High/Medium bands) with their defaults, bounds and what each
  does; `weights.py` checks a set and puts it into the modules (`python weights.py` checks that the file says
  what the code says). The learned weights stay what they were: the value models, saved at each retrain.
- Admin > Weights, as the user chose: change any, score the set on the bench in the background
  (`bench.py --weights-check`: CUSTMAST against the BaNCS tables, as CSV with and without names and as its
  mainframe file; in a process of its own, so the server's weights are untouched; 7 to 8 minutes locally,
  figures kept per set of values so the set in force is scored once), see it beside the set in force, apply it.
  Every set is kept (`weight_sets`), any can be put back, and the defaults too; the set in force can be
  downloaded and another uploaded (scored before it can be applied). A saved suggestion records the set it was
  made with. The image now carries bench.py, bench/bancs, bench/custmast.json and samples/vsam for the scoring.

### The first set of weights applied on the live site (2026-10-23)
- Set 1: names.W_FIELD 0.2 -> 0.35, scored on the VM in Admin > Weights (about 16 minutes for this set and the
  defaults): CUSTMAST with names a reviewer would accept 18 -> 20 right of 36, its mainframe file with the
  copybook 21 -> 23, without names 17 -> 17. The full bench (`bench.py --fast`, local, embeddings on) identical
  in every set at 0.2 and 0.35: the simulated sources have no names in words, and the System A file places the
  same columns. Not mixed, so applied (2026-10-23, by the user). The gain rests on the draft truth of CUSTMAST,
  not yet checked by the user, and on one file.

### A newcomer's CUSTMAST, and numbered sets given to a table as a whole (2026-10-23)
- Tried on the live site as someone new would: CUSTMAST.csv, a new source system, Find target tables, Suggest.
  The tables were found by headers alone, while the model wrote the column names (about 6 minutes for 48
  columns, with no estimate); the names were then not used until "Use these names". With them, BP_ADDRESS
  dropped out of the tables found, though 18 columns named it.
- Why BP_ADDRESS dropped out: named in words, each address column is also like other tables' address columns
  (Address City: BP_CONTACT.SITE_ADDS 0.79, BP_BASIC.SHRT_ADRS1 0.64), so few stay BP_ADDRESS's own (0.1 better
  than any other table), and the two left both name STATE.
- The fix follows Cupid (Madhavan, Bernstein, Rahm, "Generic Schema Matching with Cupid", VLDB 2001): two
  structures are as alike as the share of the leaves of both with a strong link (a likeness from the acceptance
  threshold, here MATCHED 0.6) to some leaf of the other (`structure.set_likeness`). A numbered set is given to
  the table it is most alike, and that table is suggested ("numbered set"); a table takes one set at most.
  CUSTMAST: the address set 0.46 / 0.52 (no names / names) for BP_ADDRESS against 0.12 / 0.14 for BP_BASIC
  and 0.10 / 0.23 for BP_CONTACT; the identifiers 0.32 for BP_IDENTFN. Many set columns that all name
  SHRT_ADRS1 count for little: one leaf on the table's side.
- Cupid's boost (c_inc 1.2): the set's columns are raised towards the table given the set
  (`structure.SET_BOOST`, Admin > Weights), for choosing only: the confidence shown is the unboosted score.
  Shown boosted at first, a wrong ADR1-TYP rose from 0.92 to 1.0.
- `bench.py --tables`, new: the tables found and each one's set against the truth. Until now the bench gave the
  tables as the truth has them, which is how the drop-out went unseen. 12 of 12 right with no names, with the
  names a reviewer would accept, and with the names the live model wrote.
- `bench.py --bancs`, names a reviewer would accept: 18 -> 20 right of 36 (ADR1-LN1, ADR1-LN2 now placed, right),
  31 -> 34 placed (ID1-NO now placed, wrong, at 0.26: Low); no names 17 -> 17; the copybook bench unchanged
  (20, 23); the simulated sources at their floor; all tests pass. Mixed in one table, kept by the user's choice
  with the confidence unboosted. Run with the default weights (W_FIELD 0.2; the live site has 0.35).
- Map a file: Find target tables now waits for the model's names, with the time left by how long it took per
  column last time (the setting names_seconds_per_column), then finds the tables with them in use. "Go on
  without them" finds the tables at once, as before.

### Why the identifiers went to BP_DOCUMNT, and a set's likeness on the full score (2026-10-23)
- On the live site CUSTMAST's ID set (ID1-TYP ... ID2-EXP-DT) went to BP_DOCUMNT, leaving ID-TYP and ID-NO unused
  and BP_IDENTFN with nonsense (the title as Valid Till). The bench had no BP_DOCUMNT and listed the tables in
  another order, so it never met the choice.
- Three causes. (1) By names alone BP_IDENTFN and BP_DOCUMNT tie for the set (0.323 each, no names and the
  model's names), and the site lists its tables alphabetically: the tie went to BP_DOCUMNT. (2) Named "Identity
  Document Type / Number / Issue Date / Expiry Date" (the first CSV dictionary), the set shares words with
  BP_DOCUMNT (Document Level Type, Issue date, Expiry Date: 0.452 against 0.323). (3) In the bench, BP_IDENTFN takes
  no set at all: its sample has one row per customer (50 rows, 50 customers), so `repeats` learned False; the
  live site has the admin's "Takes them".
- The values said the other: 58% of ID1-TYP's values (PAN, VOTR, CIN, BRTH ...) are codes of BP_IDENTFN's
  IDENTIFIER_TYP list (d_BPNationalID), none of BP_DOCUMNT's (its lists are loan and account documents).
- Change, grounded in Cupid (whose leaf likeness is the elements' combined one) and COMA (instance matchers beside
  name matchers): a set column links to a target by the matcher's full score (names, the values' vote, code labels,
  logical names) from the bar a column is placed from (planner.PLACE_FROM), not by its name alone
  (`structure._leaves`). About 2 to 5 s more per Find target tables locally (a match of the set's columns per table).
- The bench now has BP_DOCUMNT among the BaNCS tables, the tables in the site's order, and BP_IDENTFN's "Takes
  them" (`bench.REPEATS_SET`). `--tables` with four kinds of names (none, a reviewer's, the live model's, the CSV
  dictionary's): 15 of 20 right tables and 12 of 20 right sets before, 18 and 18 after. The two left were the CSV
  dictionary's: by its words the set is still nearer BP_DOCUMNT (0.387 against 0.355 on the full score: Cupid
  counts links, and BP_DOCUMNT has many date columns). The user chose to word the dictionary as the target does
  (Identification Type / Number / Issue Date / Valid Till) rather than rule links out by code lists: 20 of 20.
- `samples/vsam/CUSTMAST_metadata.xlsx`: CUSTMAST.csv's own dictionary, as an RDBMS would give it (the user's
  choice: field names as the CSV's headers, not the copybook's; CIF-NO the key; NOT NULL where every row is filled).

### Why ID1-NO misses IDENTIFIER_VALUE (2026-10-23), left as it is
- With the CSV dictionary, BP_IDENTFN took the ID set on the live site and placed ID1-TYP, ID1-ISS-DT, ID1-EXP-DT
  right; ID1-NO scored 0.291 (boosted) for IDENTIFIER_VALUE, under the 0.3 a column is placed from.
- The terms (live weights): value vote 0.05, header 0.50, field 0.57 (name and document: "passport number, PAN
  number etc."), meaning 0.0 at weight 0.5. The meaning is 0 because PAN-style values (ABCPP1234K) pass as words
  (three letters in a row) while IDENTIFIER_VALUE's sample is all digits (1110000001000004) and has no meaning, and
  a target with no meaning scores 0 against a source with one. Without that 0: 0.334, 0.40 boosted.
- Tried: a value with a digit and no space is no word (an identifier). CUSTMAST with the CSV dictionary 4 -> 5 right
  in BP_IDENTFN (ID1-NO -> IDENTIFIER_VALUE); with a reviewer's names unchanged; without names 17 -> 16: ID1-NO then
  took OLD_BP_NUM from CIF-NO at 0.63, its value vote leaning there (both targets' samples are digit strings).
  Simulated sources and the real files: the same right and placed. Mixed, so left out (the user's rule).
- The cause underneath: BP_IDENTFN's sample IDENTIFIER_VALUE is made-up digits, not passport or PAN numbers, so the
  values cannot tell an identity number from a customer number. Realistic sample values would let them.

### A model of values and metadata together, trained on the target: tried and stopped (2026-10-23)
- The question: a model trained on the target data and its data model, not a CNN on values alone. Built as an
  experiment (`joint.py`, not kept): the bge-small embedding server, frozen, embeds each column's words (logical name,
  long description and comments, datatype; for a source, its name in words or header) and its values (the mean of up
  to 20 distinct values); a logistic regression over the element-wise products and the four cross likenesses says
  "the same column". Trained on the BaNCS tables alone, Magneto's recipe: each column's other half of rows, perturbed,
  its header mangled or written as its logical name, against its own column and every other column of its table.
  Added to a column's score as a term (as names.combine adds one), the planner planning with it.
- CUSTMAST against the BaNCS tables (36 columns with a target; right / placed / precision):
  no names 17/30/0.57 -> 19/21/0.91 at weight 0.5 (18/22/0.82 at 1.0): it mostly took wrong placements away;
  with the names a reviewer would accept 20/34/0.59 -> 18/30/0.60 (18/25/0.72 at 1.0); the mainframe file with its
  copybook 23/34/0.68 -> 21/32/0.66 (20/30/0.67). Mixed, so not taken (the user's rule).
- Likely why it lost with names: averaging the term in lowers every score, and right but modest pairs (0.3 to 0.35)
  fall under the 0.3 a column is placed from. Not checked column by column.
- Not tried, if it is taken up again: the joint score only to re-rank a column's top three targets (Magneto's
  retrieve-then-re-rank, which cannot pull a right pair under the bar), or only for columns with no name in words;
  more target tables to learn from (five, about 210 columns, here); the simulated sources and the CSV dictionary.
- What no model fixes here: BP_IDENTFN's made-up IDENTIFIER_VALUE sample (digit strings) teaches any model that an
  identifier value is a digit string.
