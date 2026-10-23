"""Measurement: how well the app maps a source it has not seen, as far as that can be measured with
target data only. Everything here is scored through planner.plan, as the site does it.

  python bench.py            every set: three seeds, every disguise, the real files, the ablation, the glossary
  python bench.py --quick    seed 0, two disguises; fails under FLOOR (run by the test workflow)
  python bench.py --fast     seed 0, every disguise, the real files; no ablation, one glossary: for comparing a change
  ... --out FILE             also write the figures as JSON (compare two with: python bench.py --compare BEFORE AFTER)
  python bench.py --families ask the language model (LIQ_LLM_URL) which columns of each target table are lookalikes;
                             prints bench/families.json, to be checked by a person
  python bench.py --renames  ask the language model (LIQ_LLM_URL) for another name of every target column;
                             prints the lines of bench/renames.csv (run on the VM, by a workflow)
  python bench.py --weights  weights learned from the simulated sources, scored on tables they were not fitted on (--again: collect anew)
  python bench.py --joined   several source files joined for one target table (see joined()); also part of the full run
  python bench.py --bancs    CUSTMAST.csv against the four BaNCS tables of bench/bancs (IDS workbooks, BP_ADDRESS with
                             names only), as the site plans it, with and without names in words and target documents
  python bench.py --weights-check FILE --out OUT   a set of hand-set weights (JSON {key: value}, see weights.json) scored on
                             --bancs and --copybook, the figures written to OUT: what Admin > Weights runs before a set is applied
  python bench.py --copybook CUSTMAST read from its fixed-width EBCDIC file with its copybook (phase D): the copybook's names
                             and 88-level labels, against the CSV with and without names a reviewer would accept
  python bench.py --memory   a source system's memory (phase C): CUSTMAST's truth approved, then a second file of the system
                             (CUSTCOMM.csv) scored with and without it; and each simulated table's legacy disguise approved,
                             its other disguises scored with and without it
  python bench.py --names    the disguised sources scored twice: as they are, and with the logical names the page proposes for
                             a file with no dictionary (the glossary, then the language model at LIQ_LLM_URL); run on the VM
  python bench.py --instructions   the rule builder on bench/instructions.json: each instruction in words against
                             the rule it should give, judged by what the rule writes (run on the VM, by a workflow);
                             with --examples=N, given the first N examples an admin might add for the table

Simulated sets: automap.simulate fits on half of each table's rows and hides one column in eight; the
other half is the source. Its headers are then disguised one way per run:
  legacy       the four renamings of automap._mangle (what the earlier figures used);
  meaningless  five letters that name nothing (xqzjk): only the values are left;
  numbered     field_1, field_2 ...: the same, as some extracts really name their columns;
  nameguess    each word shortened as people shortened it in the NameGuess benchmark (word and short form
               at the same position of a name and its logical name), where bench_data/nameguess is there:
                 git clone --depth 1 https://github.com/amazon-science/nameguess bench_data/nameguess
  renamed      the names in bench/renames.csv, written by a language model that knows nothing of the matcher.
               The model left many names as they were or only shortened them, so the columns it really put in
               other words (alike under TOO_CLOSE in the file) are also reported on their own.
"harder values" keeps the legacy headers and writes numbers with thousands separators and codes as
their labels. The disguises after legacy come from outside the matcher's author; a figure from this
file is still a figure on simulated sources.

Real sets: bench/truth.csv names the right target of each column of a sample file (blank = no target).

Joined sources: the same simulated source of a table, cut into files that share its key and joined again
by joins.py, against the one file it was cut from. What is measured is what the join costs the matching:
a looked-up column is named object.column, and where a row finds no partner the column is blank.

Reported per set: precision, recall and F1 of what the planner placed, with an interval from
resampling whole tables; recall at 1 and at 3 and the mean reciprocal rank of the right target in the
matcher's ranking; how well the top score tells a column with a target from one without (AUROC); and
the share of columns without a target that were left unplaced.
"""
import collections
import itertools
import re
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import article_model
import automap
import codemap
import joins
import describe
import memory
import names
import planner
import structure
from automap import _name

SEEDS = (0, 1, 2)
NAMEGUESS = Path("bench_data/nameguess/data")
RENAMES = Path("bench/renames.csv")  # table,column,renamed,alike
TOO_CLOSE = 0.6  # a rename this alike to the given name (by the app's own matcher) is an abbreviation, not another name
TRUTH = Path("bench/truth.csv")      # file,table,source_column,target
FAMILIES = Path("bench/families.json")  # {table: [{"what", "columns"}]}: as the language model proposed them, then checked by a person
MIN_SEEN = 2                         # a short form counts once NameGuess has it this often for the word
# --quick fails below these (F1 of the planner, seed 0): a little under what was measured when they were set
FLOOR = {"legacy": 0.97, "meaningless": 0.80}
LOG = pd.DataFrame(columns=["source_system", "source_column", "target", "status", "rule", "sources", "params"])  # nothing approved
SIGNALS = ("votes", "name", "labels", "field", "table")


def targets():
    """Everything fit() takes, for the demo schema and every folder under targets/."""
    tables, datatypes = automap.synthetic(), dict(automap.SYNTHETIC_DATATYPES)
    links, codes = dict(automap.SYNTHETIC_CODE_LINKS), dict(automap.SYNTHETIC_CODES)
    mandatory, keys, logical, table_names = list(automap.SYNTHETIC_MANDATORY), list(automap.SYNTHETIC_KEYS), {}, {}
    for d in sorted(p for p in Path("targets").glob("*") if p.is_dir()):
        more = automap.load_tables(d)
        tables.update(more)
        datatypes.update(automap.load_datatypes(d, more))
        l, c = automap.load_codes(d)
        links.update(l), codes.update(c)
        mandatory += automap.load_mandatory(d)
        keys += automap.load_keys(d)
        logical.update(automap.load_names(d))
        table_names.update(automap.load_table_names(d))
    families = json.load(open(FAMILIES, encoding="utf-8")) if FAMILIES.exists() and "--no-families" not in sys.argv else {}
    return tables, (datatypes, (), links, codes, mandatory, keys, logical, table_names, families)


# ---- disguises -----------------------------------------------------------------------------

def short_forms():
    """{word: [(short form, times seen)]} from NameGuess, by position: no matcher decides what is an abbreviation."""
    seen = collections.defaultdict(collections.Counter)
    for path in sorted(NAMEGUESS.glob("eval_*.json")):
        for item in json.load(open(path, encoding="utf-8")):
            for technical, label in zip(item["technical_name"], item["gt_label"]):
                tokens, words = _name(technical).split(), _name(label).split()
                if len(tokens) == len(words):
                    for t, w in zip(tokens, words):
                        if t != w and w.isalpha() and t.isalnum():
                            seen[w][t] += 1
    return {w: [(t, n) for t, n in c.items() if n >= MIN_SEEN] for w, c in seen.items() if any(n >= MIN_SEEN for n in c.values())}


def renamers(logical):
    """{kind: rename(table, column, position, rng) -> header} for the disguises there is data for."""
    out = {"legacy": lambda t, c, i, rng: automap._mangle(c, rng),
           "meaningless": lambda t, c, i, rng: "x" + "".join(rng.choices("qzjkvw", k=4)),  # no target word starts with x
           "numbered": lambda t, c, i, rng: f"field_{i + 1}"}
    forms = short_forms()
    if forms:
        def nameguess(t, c, i, rng):
            words = _name(logical.get(f"{t}.{c}") or c).split()  # shortened from the full words, where the dictionary gives them
            pick = lambda w: rng.choices(*zip(*forms[w]))[0] if w in forms else w
            return "_".join(pick(w) for w in words)
        out["nameguess"] = nameguess
    if RENAMES.exists():
        r = pd.read_csv(RENAMES, dtype=str).fillna("")
        given = {(t, c): n for t, c, n in zip(r["table"], r["column"], r["renamed"]) if n.strip()}
        out["renamed"] = lambda t, c, i, rng: given.get((t, c), c)
    return out


def reworded():
    """{(table, new header)} of the renames that are other words, not the given name again or a shortening of it."""
    if not RENAMES.exists():
        return set()
    r = pd.read_csv(RENAMES, dtype=str)
    return {(t, n) for t, n, a in zip(r["table"], r["renamed"], r["alike"].astype(float)) if a < TOO_CLOSE}


_NUMERIC = re.compile(r"(?i)\s*(number|decimal|numeric|integer|smallint|int|bigint|float|double)")


def harder(src, table, links, codes, rng, datatypes):
    """The same data written as another system might: codes as their labels, numbers with thousands separators."""
    out = src.copy()
    for original, c in zip(table.columns, src.columns):
        s, how = out[c].astype(str), rng.random()
        code_list = codes.get(links.get(original))
        if code_list and how < 0.5:
            out[c] = s.map(lambda v: code_list.get(v, v))
        elif how < 0.5 and _NUMERIC.match(datatypes.get(original, "")) and s.str.fullmatch(r"\d{4,}(\.\d+)?").mean() > 0.5:
            out[c] = s.map(lambda v: f"{float(v):,.2f}" if v.replace(".", "", 1).isdigit() else v)
    return out


def disguised(tables, seed, rename, values, links, codes, datatypes=None):
    """automap.simulate, with the headers renamed by `rename`: (train, [(table, source, truth)])."""
    train, sources = automap.simulate(tables, seed)
    rng, out = random.Random(seed), []
    for (t, df), (src, truth) in zip(tables.items(), sources):
        new = []
        for i, (c, old) in enumerate(zip(df.columns, src.columns)):  # simulate keeps the table's column order
            name = rename(t, c, i, rng)
            while name in new:
                name += "_2"
            new.append(name)
        truth = {n: truth[old] for n, old in zip(new, src.columns)}
        src = src.set_axis(new, axis=1)
        if values == "harder":
            src = harder(src, df.rename(columns=lambda c: f"{t}.{c}"), links, codes, rng, datatypes)
        out.append((t, src, truth))
    return train, out


# ---- scoring -------------------------------------------------------------------------------

def score(mapper, src, truth, **tags):
    """One record per source column: the right target's rank, the top score, whether and how it was placed."""
    plan = planner.plan(mapper, src, LOG, "bench")
    placed = {c: a["target"] for a in plan["assignments"] if a["sources"] for c in a["sources"]}
    shown = {c: a for a in plan["assignments"] for c in a["sources"]}  # the confidence and basis the reviewer is shown
    # will the declared type take what each placement writes? Coded columns as the page offers them: with the
    # code suggested for each value, where there is one
    out = structure._columns(mapper, src, plan["assignments"], {
        a["target"]: {r["source_value"]: r["target_value"] for r in codemap.suggest_values(planner.apply(a, src)[0], mapper.codes[mapper.code_of[a["target"]]])
                      if r["target_value"] is not None}
        for a in plan["assignments"] if a["target"] in mapper.code_of and a["sources"]})
    misfit = structure.conform(mapper, out)
    fits = {c: a["target"] not in misfit for a in plan["assignments"] for c in a["sources"]}
    of = collections.defaultdict(dict)
    for t, ranked in plan["ranking"].items():
        for r in ranked:
            of[r["source"]][t] = r["score"]
    rows = []
    for c, want in truth.items():
        order = sorted(of[c], key=lambda t: -of[c][t])
        rows.append({**tags, "column": c, "matchable": want is not None, "top": max(of[c].values(), default=0.0),
                     "rank": order.index(want) + 1 if want in order else np.inf,
                     "placed": c in placed, "right": want is not None and placed.get(c) == want,
                     "fits": fits.get(c), "confidence": shown[c]["confidence"] if c in shown else np.nan,
                     "basis": shown[c]["basis"] if c in shown else ""})
    return rows


def prf(d):
    placed, n, right = d.placed.sum(), d.matchable.sum(), d.right.sum()
    p, r = right / max(placed, 1), right / max(n, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def summary(d, draws=1000):
    """The figures of one set; the interval of F1 from resampling whole tables (columns of a table are not independent)."""
    from sklearn.metrics import roc_auc_score
    p, r, f1 = prf(d)
    by_table, rng = [g for _, g in d.groupby("table")], np.random.default_rng(0)
    f1s = [prf(pd.concat([by_table[i] for i in rng.integers(len(by_table), size=len(by_table))]))[2] for _ in range(draws)] if len(by_table) > 1 else [f1]
    m, hidden = d[d.matchable], d[~d.matchable]
    return {"columns": len(d), "with a target": len(m), "right": int(d.right.sum()), "placed": int(d.placed.sum()),
            "precision": p, "recall": r, "f1": f1,
            "f1 low": float(np.percentile(f1s, 2.5)) if len(by_table) > 1 else np.nan,  # one table: nothing to resample
            "f1 high": float(np.percentile(f1s, 97.5)) if len(by_table) > 1 else np.nan,
            "recall@1": float((m["rank"] == 1).mean()), "recall@3": float((m["rank"] <= 3).mean()), "mrr": float((1 / m["rank"]).mean()),
            "auroc": float(roc_auc_score(d.matchable, d.top)) if 0 < len(hidden) < len(d) else np.nan,
            "no target, left unplaced": float((~hidden.placed).mean()) if len(hidden) else np.nan}


def checks(records):
    """What the check on declared types does to what was placed, per set: how many right placements it would
    stop (a value the type will not take, after the suggested code values), and how many wrong ones."""
    rows = {}
    for key, d in records[records.placed].groupby("set", sort=False):
        right, wrong = d[d.right], d[~d.right]
        rows[key] = {"right": len(right), "right, blocked": int((right.fits == False).sum()),  # noqa: E712  (None = not checked)
                     "wrong": len(wrong), "wrong, blocked": int((wrong.fits == False).sum())}  # noqa: E712
    return rows


CUTS = (0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)


def reliability(d):
    """How often a placement is right, by the confidence it is shown with: what the levels (High, Low) and
    automatic approval should be read from. Per line, over the placements at or above the confidence:
    how many, how many wrong, the share right, and the most the error rate could be (the upper end of a
    95% interval: with no error seen in n placements that is still about 3/n). "both kinds" counts only
    placements resting on header and values, which is what automatic approval takes."""
    from scipy.stats import beta
    worst = lambda wrong, n: float(beta.ppf(0.95, wrong + 1, n - wrong)) if n > wrong else 1.0  # one-sided Clopper-Pearson
    placed = d[d.placed]
    rows = {}
    for cut in CUTS:
        row = {}
        for label, g in (("all", placed), ("both kinds", placed[placed.basis == "model"])):
            at = g[g.confidence >= cut]
            wrong = int((~at.right).sum())
            row.update({f"{label}: placed": len(at), f"{label}: wrong": wrong,
                        f"{label}: right": at.right.mean() if len(at) else np.nan, f"{label}: error at most": worst(wrong, len(at)) if len(at) else np.nan})
        rows[f"{cut:.2f} and above"] = row
    return rows


def ablation(mapper, src, truth, **tags):
    """One record per (source column that has a target, combination of signals): the right target's rank
    with only those signals counted. The matcher's ranking, before the planner."""
    read, _ = planner.read(src, getattr(mapper, "profiles", {}))
    classes, rows = list(mapper.name_model.classes), []
    for col, votes, name, labels, field, table, meaning in mapper.signals(read):
        if truth.get(col) is None:
            continue
        zero = np.zeros(len(classes))
        for on in itertools.product((True, False), repeat=len(SIGNALS)):
            use = dict(zip(SIGNALS, on))
            if (not use["field"] and field is None) or (not use["table"] and table is None):
                continue  # switching off a term that is not there is the same run again
            _, total = article_model.score(votes if use["votes"] else zero, name if use["name"] else zero, labels if use["labels"] else zero,
                                           field if use["field"] else None, table if use["table"] else None, meaning)
            mine = total[classes.index(truth[col])]
            # a tie is no answer: the right target shares the places of everything that scores the same
            better = (total > mine).sum() + ((total == mine).sum() - 1) / 2
            rows.append({**tags, "signals": " + ".join(s for s in SIGNALS if use[s] and not (s == "field" and field is None) and not (s == "table" and table is None)) or "none",
                         "rank": better + 1})
    return rows


# ---- the sets ------------------------------------------------------------------------------

NAMED_KINDS = ("legacy", "meaningless", "nameguess", "renamed")  # the disguises scored again with proposed names (--names)


def named(src, mappers):
    """{column: logical name} as the page proposes them for a file with no source dictionary: the glossary, then the
    language model for the rest (only where LIQ_LLM_URL is set)."""
    out = describe.proposed(list(src.columns), {}, describe.words(mappers))
    said = {c["column"]: c["name"] for c in out if c["name"]}
    ask = [c["column"] for c in out if not c["by"]]
    if ask and describe.LLM_URL:
        for i in range(0, len(ask), 40):
            said.update({c: n for c, n in describe.source_names(src, ask[i:i + 40]).items() if n})
    return said


def simulated(tables, fit_args, kinds, seeds, with_ablation=True):
    datatypes, _, links, codes, *_ = fit_args
    rename, records, parts, other_words = renamers(fit_args[6]), [], [], reworded()
    for seed in seeds:
        train, _ = automap.simulate(tables, seed)
        mappers = {t: article_model.ArticleMapper().fit({t: df}, *fit_args) for t, df in train.items()}
        runs = [(k, "legacy") for k in kinds if k in rename] + ([("legacy", "harder")] if "harder values" in kinds else [])
        for kind, values in runs:
            _, sources = disguised(tables, seed, rename[kind], values, links, codes, datatypes)
            label = "harder values" if values == "harder" else kind
            for t, src, truth in sources:
                rows = score(mappers[t], src, truth, set=label, seed=seed, table=t)
                records += rows
                if "--names" in sys.argv and label in NAMED_KINDS:
                    said = named(src, mappers)
                    names.CONTEXT.set({"columns": said, "tables": {}})
                    records += score(mappers[t], src, truth, set=f"{label}, named", seed=seed, table=t)
                    names.CONTEXT.set(None)
                    print(f"    {t}: " + "; ".join(f"{c} = {said.get(c, '')}" for c in list(src.columns)[:6]), flush=True)
                if kind == "renamed":
                    records += [{**r, "set": "renamed: other words only"} for r in rows if (t, r["column"]) in other_words]
                if with_ablation and seed == seeds[0]:
                    parts += ablation(mappers[t], src, truth, set=label)
            print(f"  seed {seed}: {label} done", flush=True)
    return pd.DataFrame(records), pd.DataFrame(parts)


FACILITY = {"facility_id": "fac_ref", "customer_id": "cust_no", "facility_type": "fac_type", "currency": "ccy",
            "commitment_amount": "commit_amt", "utilized_amount": "drawn_amt", "available_amount": "undrawn_amt",
            "signing_date": "sign_dt", "effective_date": "eff_dt", "maturity_date": "mat_dt", "margin_bps": "margin",
            "agent_bank": "agent", "syndicated_flag": "synd", "status": "state"}  # hand-abbreviated, as in article_model.demo


def real(mappers):
    """[(set, table, source, truth)]: the files of bench/truth.csv, and the facility file with hand-abbreviated headers."""
    fac = automap.synthetic(coded=False, seed=7)["facility"][list(FACILITY)].rename(columns=FACILITY).head(60)
    out = [("facility file", "facility", fac, {h: f"facility.{c}" for c, h in FACILITY.items()})]
    t = pd.read_csv(TRUTH, dtype=str).fillna("")
    for (file, table), g in t.groupby(["file", "table"], sort=False):
        src = pd.read_csv(file, dtype=str, keep_default_na=False)
        out.append((Path(file).stem, table, src, {c: f"{table}.{x}" if x else None for c, x in zip(g.source_column, g.target)}))
    return out


def context(src, mappers):
    """What the API tells the matcher about a file: its dictionary's logical names and the table terms (api/main._source)."""
    known = automap.dictionaries()
    chosen = max(known, key=lambda o: len(set(known[o]["names"]) & set(src.columns)), default="")
    if not chosen or len(set(known[chosen]["names"]) & set(src.columns)) < 0.8 * len(src.columns):
        return None
    return {"columns": {c: n for c, n in known[chosen]["names"].items() if n},
            "tables": names.table_terms(known[chosen]["name"], {t: getattr(m, "table_name", "") for t, m in mappers.items()})}


def real_sets(tables, fit_args, variants=True):
    import glossary
    mappers = article_model.fit_tables(tables, *fit_args)
    shipped = {s: f for s, (f, _) in automap.glossary_file().items()}
    pairs = [(c, n) for p in sorted(Path("targets").glob("*/datatypes.csv")) for d in [pd.read_csv(p, dtype=str).fillna("")]
             if "name" in d for c, n in zip(d["column"], d["name"]) if n.strip()]
    glossaries = {"as shipped": shipped, "mined from the target dictionaries only": {s: f for s, (f, _) in glossary.mine(pairs).items()}, "none": {}}
    records, parts = [], []
    for label, entries in list(glossaries.items())[:None if variants else 1]:
        automap.set_glossary(entries)
        for name, table, src, truth in real(mappers):
            names.CONTEXT.set(context(src, mappers))
            records += score(mappers[table], src, truth, set=name, glossary=label, table=table)
            if label == "as shipped" and variants:
                parts += ablation(mappers[table], src, truth, set=name)
            names.CONTEXT.set(None)
    automap.set_glossary(shipped)
    return pd.DataFrame(records), pd.DataFrame(parts)


# ---- the BaNCS tables uploaded from their IDS workbooks, and a legacy file that knows nothing of them ---------------

BANCS = Path("bench/bancs")       # one folder per table, written by bench/bancs/make.py from the workbooks and CSVs in raw/
CUSTMAST = Path("bench/custmast.json")  # the file, per table its repeating group and truth, and names a reviewer would accept


def bancs_tables():
    """(mappers, the folders' parts) for the tables of BANCS, trained as the site trains uploaded tables."""
    parts = [[{}, {}, {}, {}, [], [], {}, {}, {}]]
    # with the repository's own target (BP_DOCUMNT), as on the live site: a set can go to it as well
    for d in sorted(p for p in [*BANCS.glob("*"), *Path("targets").glob("*")] if (p / automap.DATATYPES_FILE).exists()):
        tables = automap.load_tables(d)
        parts.append([tables, automap.load_datatypes(d, tables), *automap.load_codes(d), automap.load_mandatory(d), automap.load_keys(d),
                      automap.load_names(d), automap.load_spec(d), automap.load_documents(d)])
    merged = parts[0]
    for part in parts[1:]:
        for into, add in zip(merged, part):
            into.update(add) if isinstance(into, dict) else into.extend(add)
    tables, datatypes, links, codes, mandatory, keys, logical, spec, documents = merged
    fitted = article_model.fit_tables(tables, datatypes, (), links, codes, mandatory, keys, logical, None, None, spec, documents)
    return {t: fitted[t] for t in sorted(fitted)}  # in the order the site has them: a tie went to BP_DOCUMNT there, not here


def bancs(mappers=None):
    """One record per source column and table of CUSTMAST, as the site plans each table: the columns offered to it
    (structure.offered), its repeating group, then the planner. Four ways: with or without the names in words a reviewer
    would accept, and with or without the target columns' documents (phase A of ML_NOTES section 16)."""
    case = json.load(open(CUSTMAST, encoding="utf-8"))
    src = pd.read_csv(case["file"], dtype=str, keep_default_na=False)
    mappers = mappers or bancs_tables()
    specs = {t: {"filter": None, "group": {"members": c["group"]} if c["group"] else None} for t, c in case["tables"].items()}
    kept = {t: m.documents for t, m in mappers.items()}
    records = []
    for named in (False, True):
        for documents in (False, True):
            for t, m in mappers.items():
                m.documents = kept[t] if documents else {}
            said = {"columns": {c: n for c, n in case["names"].items() if n}, "tables": {}} if named else {"columns": {}, "tables": {}}
            label = f"{'names' if named else 'no names'}, {'documents' if documents else 'no documents'}"
            for t, c in case["tables"].items():
                names.CONTEXT.set({**said, "set": structure.set_columns(specs[t])})  # as the site plans a table (api/main.py _plan)
                rows = structure.frame(src, specs[t])
                offered = structure.offered(mappers, specs, t, src)
                truth = {col: f"{t}.{c['truth'][col]}" if col in c["truth"] else None for col in rows.columns}
                records += score(mappers[t], rows[offered], truth, set=label, table=t)
            names.CONTEXT.set(None)
    for t, m in mappers.items():
        m.documents = kept[t]
    return pd.DataFrame(records)


def copybook_bancs(mappers=None):
    """CUSTMAST three ways against the BaNCS tables, planned as the site plans it: the CSV with no names, the CSV with
    the names a reviewer would accept, and the fixed-width file read with its copybook (its fields' comments as names,
    its 88 levels as labels). The copybook names a set's fields ADR-TYP-1, the CSV ADR1-TYP: the truth is renamed."""
    import copybook
    case = json.load(open(CUSTMAST, encoding="utf-8"))
    book = open("samples/vsam/CUSTMAST.cpy", encoding="utf-8").read()
    rename = lambda c: re.sub(r"^(ADR|ID)(\d)-(.+)$", r"\1-\3-\2", c)
    rows, labels = copybook.dictionary(book)
    ways = {"CSV, no names": (pd.read_csv(case["file"], dtype=str, keep_default_na=False), lambda c: c, None),
            "CSV, names a reviewer would accept": (pd.read_csv(case["file"], dtype=str, keep_default_na=False), lambda c: c,
                                                   {"columns": {c: n for c, n in case["names"].items() if n}, "tables": {}}),
            "fixed-width file and its copybook": (copybook.read(open("samples/vsam/CUSTMAST.dat", "rb").read(), book), rename,
                                                  {"columns": {r["column"]: r["name"] for r in rows if r["name"]}, "tables": {}, "labels": labels})}
    mappers = mappers or bancs_tables()
    records = []
    for label, (src, named, context) in ways.items():
        tables = {t: {"group": [[named(x) for x in m] for m in c["group"]] if c["group"] else None, "truth": {named(k): v for k, v in c["truth"].items()}}
                  for t, c in case["tables"].items()}
        specs = {t: {"filter": None, "group": {"members": c["group"]} if c["group"] else None} for t, c in tables.items()}
        for t, c in tables.items():
            names.CONTEXT.set({**(context or {"columns": {}, "tables": {}}), "set": structure.set_columns(specs[t])})
            frame = structure.frame(src, specs[t])
            offered = structure.offered(mappers, specs, t, src)
            truth = {col: f"{t}.{c['truth'][col]}" if col in c["truth"] else None for col in frame.columns}
            records += score(mappers[t], frame[offered], truth, set=label, table=t)
        names.CONTEXT.set(None)
    return pd.DataFrame(records)


REPEATS_SET = {"BP_IDENTFN": True}  # as an admin set it on the live site: its sample has one row per customer, its target several


def tables_bancs(mappers=None, names_said=None):
    """Which tables CUSTMAST is found to feed, and the numbered set each takes (structure.suggest, as Find target tables
    does), against the truth: with no names, with the names a reviewer would accept, and with names_said (another
    reading, such as the model's). Until 2026-10-23 the bench gave the tables as the truth has them, and BP_ADDRESS
    dropping out once the columns were named went unseen."""
    case = json.load(open(CUSTMAST, encoding="utf-8"))
    src = pd.read_csv(case["file"], dtype=str, keep_default_na=False)
    mappers = mappers or bancs_tables()
    ways = {"no names": {}, "names a reviewer would accept": {c: n for c, n in case["names"].items() if n}}
    if names_said:
        ways["names given"] = names_said
    rows = []
    for label, said in ways.items():
        names.CONTEXT.set({"columns": said, "tables": {}})
        found = {e["table"]: e for e in structure.suggest(mappers, src, repeats=REPEATS_SET)}
        names.CONTEXT.set(None)
        for t in mappers:
            want, got = t in case["tables"], found[t]["suggested"]
            want_set = sorted(case["tables"][t]["group"] or []) if want else []
            got_set = sorted((found[t]["group"] or {}).get("members") or [])
            rows.append({"set": label, "table": t, "wanted": want, "suggested": got, "basis": found[t]["basis"],
                         "right table": want == got, "right set": want_set == got_set})
    return pd.DataFrame(rows)


def remembered_from(src, tables, names_said=None):
    """The memory an admin's approval of `tables` ({table: {"group", "truth"}}) for the file src would leave:
    one entry per approved column, with its raw values (the rows that fed its table) and its name in words."""
    out = []
    for t, c in tables.items():
        rows = structure.frame(src, {"filter": None, "group": {"members": c["group"]} if c["group"] else None})
        for col, target in c["truth"].items():
            e = memory.entry(col, f"{t}.{target}", rows[col], (names_said or {}).get(col, ""))
            if e:
                out.append(e)
    return out


def memory_bancs(mappers=None):
    """CUSTMAST's truth approved (with the names a reviewer accepted), then CUSTCOMM.csv planned as the site plans it:
    without memory, with its signal, and with its signal and the names it proposes accepted."""
    case = json.load(open(CUSTMAST, encoding="utf-8"))
    first = pd.read_csv(case["file"], dtype=str, keep_default_na=False)
    remembered = remembered_from(first, case["tables"], case["names"])
    second = case["second"]
    src = pd.read_csv(second["file"], dtype=str, keep_default_na=False)
    mappers = mappers or bancs_tables()
    mappers = {t: m for t, m in mappers.items() if t in second["tables"]}
    specs = {t: {"filter": None, "group": None} for t in second["tables"]}
    records = []
    for label, context in (("no memory", None), ("memory", {"columns": {}, "tables": {}, "remembered": remembered}),
                           ("memory and its names", {"columns": memory.names(src, remembered), "tables": {}, "remembered": remembered})):
        names.CONTEXT.set(context)
        for t, c in second["tables"].items():
            offered = structure.offered(mappers, specs, t, src)
            truth = {col: f"{t}.{c['truth'][col]}" if col in c["truth"] else None for col in src.columns}
            records += score(mappers[t], src[offered], truth, set=label, table=t)
        names.CONTEXT.set(None)
    return pd.DataFrame(records)


def memory_disguises(tables, fit_args, seed=SEEDS[0]):
    """Each simulated table's legacy disguise approved as its truth says, then its other disguises scored without and
    with that memory (a source system whose next file names the same columns another way)."""
    datatypes, _, links, codes, *_ = fit_args
    rename = renamers(fit_args[6])
    train, _ = automap.simulate(tables, seed)
    mappers = {t: article_model.ArticleMapper().fit({t: df}, *fit_args) for t, df in train.items()}
    _, approved = disguised(tables, seed, rename["legacy"], "legacy", links, codes, datatypes)
    remembered = {t: [e for col, target in truth.items() if target for e in [memory.entry(col, target, src[col])] if e] for t, src, truth in approved}
    records = []
    for kind in [k for k in ("nameguess", "renamed", "meaningless") if k in rename]:
        _, sources = disguised(tables, seed, rename[kind], "legacy", links, codes, datatypes)
        for t, src, truth in sources:
            for label, context in (("no memory", None), ("memory", {"columns": {}, "tables": {}, "remembered": remembered[t]})):
                names.CONTEXT.set(context)
                records += score(mappers[t], src, truth, set=f"{kind}, {label}", table=t)
                names.CONTEXT.set(None)
    return pd.DataFrame(records)


# ---- weights learned from the simulated sources (ML_NOTES.md: the plan of 2026-10-06) ---------

PAIRS = Path("bench_data/pairs.csv")
KINDS = ("legacy", "meaningless", "numbered", "nameguess", "renamed", "harder values")


def pairs(tables, fit_args, seeds):
    """One record per (source column, target of its table): the signals as score() takes them, the score the
    formula gives now, and whether the pair is right. Columns that have no target are in too, right nowhere."""
    datatypes, _, links, codes, *_ = fit_args
    rename, rows = renamers(fit_args[6]), []
    for seed in seeds:
        train, _ = automap.simulate(tables, seed)
        mappers = {t: article_model.ArticleMapper().fit({t: df}, *fit_args) for t, df in train.items()}
        for kind in KINDS:
            _, sources = disguised(tables, seed, rename["legacy" if kind == "harder values" else kind], "harder" if kind == "harder values" else "legacy", links, codes, datatypes)
            for t, src, truth in sources:
                m = mappers[t]
                classes = list(m.name_model.classes)
                sort = {c: "code" if c in m.code_of else "date" if m.profiles[c].get("date", 0) >= 0.9 else "number" if m.profiles[c].get("numeric", 0) >= 0.9 else "text" for c in classes}
                for col, votes, name, labels, field, table, meaning in m.signals(planner.read(src, m.profiles)[0]):
                    _, now = article_model.score(votes, name, labels, field, table, meaning)
                    for j, target in enumerate(classes):
                        rows.append({"set": kind, "seed": seed, "table": t, "column": col, "target": target, "kind": sort[target], "right": truth.get(col) == target,
                                     "matchable": truth.get(col) is not None, "votes": votes[j], "name": name[j], "labels": labels[j],
                                     "meaning": np.nan if meaning is None else meaning[j], "name_max": name.max(), "labels_max": labels.max(), "now": now[j]})
            print(f"  seed {seed}: {kind} collected", flush=True)
    return pd.DataFrame(rows)


def features(d, interactions):
    """The signals as a model takes them. interactions: also what the formula builds from them, so that a
    model can do what the formula does: the name counted by how good the column's best name match is, and
    code labels standing in for the values vote."""
    x = pd.DataFrame({"votes": d.votes, "labels": d["labels"], "name": d["name"], "meaning": d.meaning.fillna(0), "says something": d.meaning.notna().astype(float)})
    if interactions:
        evidence = (1 - d.labels_max) * d.votes + d["labels"]
        x = x.assign(evidence=evidence, **{"best name": d.name_max, "name x best name": d["name"] * d.name_max, "evidence x (1 - best name)": evidence * (1 - d.name_max)})
    return x


def judged(d, score):
    """How a score ranks, per source column: the right target first (a tie shares its places), right pairs told
    from wrong ones over all pairs, and a column with a target told from one without by its best score."""
    from sklearn.metrics import roc_auc_score
    d = d.assign(score=score)
    key = ["set", "seed", "table", "column"]
    first, best = [], d.groupby(key, sort=False).score.max()
    for _, g in d[d.matchable].groupby(key, sort=False):
        mine = g.score[g.right].iloc[0]
        first.append(((g.score > mine).sum() + ((g.score == mine).sum() - 1) / 2) == 0)
    has = d.groupby(key, sort=False).matchable.first()
    return {"right target first": np.mean(first), "right from wrong (AUROC)": roc_auc_score(d.right, d.score),
            "has a target or not (AUROC)": roc_auc_score(has, best) if has.nunique() > 1 else np.nan}


def weights(tables, fit_args, seeds):
    """Steps 1 and 2 of the plan: collect the pairs, then score candidates on tables they were not fitted on."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    if PAIRS.exists() and "--again" not in sys.argv:
        d = pd.read_csv(PAIRS)
    else:
        d = pairs(tables, fit_args, seeds)
        PAIRS.parent.mkdir(exist_ok=True)
        d.to_csv(PAIRS, index=False)
    print(f"{len(d)} pairs, {int(d.right.sum())} right, {d.groupby(['set', 'seed', 'table', 'column']).ngroups} source columns of {d.table.nunique()} tables;"
          f" what the values say is there for {d.meaning.notna().mean():.0%} of pairs (embedding server {'on' if names.EMBED_URL else 'OFF'})")
    fit = lambda x, y: LogisticRegression(max_iter=2000).fit(x, y)
    scores = {"A the formula as it is": d.now.to_numpy()}
    held = {name: np.zeros(len(d)) for name in ("B four signals", "C with the formula's interactions", "D as C, per kind of target")}
    for train, test in GroupKFold(n_splits=4).split(d, groups=d.table):  # a table is scored by weights that never saw it
        a, b = d.iloc[train], d.iloc[test]
        held["B four signals"][test] = fit(features(a, False), a.right).predict_proba(features(b, False))[:, 1]
        held["C with the formula's interactions"][test] = fit(features(a, True), a.right).predict_proba(features(b, True))[:, 1]
        for kind in d.kind.unique():
            ka, kb = a[a.kind == kind], b[b.kind == kind]
            if len(kb):  # a kind with no right pair among the other tables falls back on all of them
                model = fit(features(ka, True), ka.right) if ka.right.nunique() > 1 else fit(features(a, True), a.right)
                held["D as C, per kind of target"][test[(b.kind == kind).to_numpy()]] = model.predict_proba(features(kb, True))[:, 1]
    scores.update(held)
    show("On tables the weights were not fitted on, every set and seed", pd.DataFrame({k: judged(d, v) for k, v in scores.items()}).T)
    show("... the right target first, by set", pd.DataFrame({k: {s: judged(d[d.set == s], v[(d.set == s).to_numpy()])["right target first"] for s in KINDS} for k, v in scores.items()}).T)
    for label, inter in (("B", False), ("C", True)):
        model = fit(features(d, inter), d.right)
        show(f"Weights of {label}, fitted on every table (log-odds per unit of the signal; intercept {model.intercept_[0]:.2f})",
             pd.Series(model.coef_[0], index=features(d, inter).columns).round(2).to_frame("weight"))
    per = {kind: pd.Series(fit(features(g, False), g.right).coef_[0], index=features(g, False).columns).round(2) for kind, g in d.groupby("kind") if g.right.nunique() > 1}
    show("Weights of the four signals fitted per kind of target (for reading: D uses the interactions as well)", pd.DataFrame(per).T)


# ---- output --------------------------------------------------------------------------------

MISSING = 0.2  # of a looked-up file's rows, left out for the sets where partners are missing

JOIN_TRUTH = Path("bench/truth_join.csv")  # column (as the joined rows name it), target: for the files of samples/join


def _cut(src, key, parts, rng):
    """One source of a table as `parts` files that share its key: {object: frame}, with the dictionaries that
    link them in a chain (src_b refers to src_a, src_c to src_b) and say nothing else."""
    rest = [c for c in src.columns if c != key]
    rng.shuffle(rest)
    objects = [f"src_{'abcdef'[i]}" for i in range(parts)]
    frames = {o: src[[key, *rest[i::parts]]] for i, o in enumerate(objects)}
    said = {o: {"name": "", "names": dict.fromkeys(f.columns, ""), "key": [key], "mandatory": [], "types": {},
                "refers": {key: f"{objects[i - 1]}.{key}"} if i else {}} for i, (o, f) in enumerate(frames.items())}
    return frames, said


def joined(tables, fit_args, seeds):
    """Records for joined sources. Per table and seed, the legacy-disguised source is scored as it is ("one
    file"), then cut into two and into three files on the table's key and joined again, with every partner
    there and with MISSING of each looked-up file's rows left out. The columns and their right targets are
    the same in every set; only how they reach the matcher differs."""
    keys = {k.split(".", 1)[0]: k.split(".", 1)[1] for k in fit_args[5]}
    records = []
    for seed in seeds:
        train, sources = automap.simulate(tables, seed)
        for (t, table), (src, truth) in zip(tables.items(), sources):
            if t not in keys:
                continue
            key = src.columns[list(table.columns).index(keys[t])]  # simulate keeps the table's column order
            mapper = article_model.ArticleMapper().fit({t: train[t]}, *fit_args)
            records += score(mapper, src, truth, set="one file", seed=seed, table=t)
            for parts in (2, 3):
                for missing in (False, True):
                    rng = random.Random(f"{seed}{t}{parts}")
                    frames, said = _cut(src, key, parts, rng)
                    if missing:
                        frames = {o: f if o == "src_a" else f.sample(frac=1 - MISSING, random_state=seed) for o, f in frames.items()}
                    rows, found = joins.frame(frames, said, "src_a")
                    assert len(rows) == len(src) and all(f["extra_rows"] == 0 for f in found.values()), (t, found)
                    named = {c: (c if c in frames["src_a"] else next(f"{o}.{c}" for o in frames if o != "src_a" and c in frames[o])) for c in src.columns}
                    label = f"{parts} files joined" + (f", {MISSING:.0%} of partners missing" if missing else "")
                    records += score(mapper, rows, {named[c]: want for c, want in truth.items()}, set=label, seed=seed, table=t)
        print(f"  seed {seed}: joined sources done", flush=True)
    return pd.DataFrame(records)


def joined_samples(tables, fit_args):
    """The files of samples/join (the document details sample, with a party file and an image file invented to
    be looked up from it) against bench/truth_join.csv, and the document details file alone."""
    table, folder = "BP_DOCUMNT", Path("samples/join")
    mapper = article_model.fit_tables({table: tables[table]}, *fit_args)[table]
    said = {q.stem: automap.dictionary(pd.read_csv(q, dtype=str).fillna("")) for q in sorted((folder / "dictionaries").glob("*.csv"))}
    frames = {"source_document_details": pd.read_csv(folder / "document_details.csv", dtype=str, keep_default_na=False),
              "source_party": pd.read_csv(folder / "party.csv", dtype=str, keep_default_na=False),
              "source_document_image": pd.read_csv(folder / "document_image.csv", dtype=str, keep_default_na=False)}
    rows, found = joins.frame(frames, said, "source_document_details")
    want = dict(pd.read_csv(JOIN_TRUTH, dtype=str).fillna("").itertuples(index=False, name=None))
    truth = lambda frame: {c: f"{table}.{want[c]}" if want.get(c) else None for c in frame.columns}
    records = []
    for label, frame, objects in (("document details alone", frames["source_document_details"], ["source_document_details"]),
                                  ("with the party and image files joined", rows, list(frames))):
        names.CONTEXT.set({"columns": {(c if o == objects[0] else f"{o}.{c}"): n for o in objects for c, n in said[o]["names"].items() if n}, "tables": {}})
        records += score(mapper, frame, truth(frame), set=label, table=table)
        names.CONTEXT.set(None)
    return pd.DataFrame(records), found


def show_joined(tables, fit_args, seeds):
    records = joined(tables, fit_args, seeds)
    show(f"Joined sources: one simulated source cut into files on its key and joined again, {len(tables)} tables, seeds {seeds}", report(records, "set"))
    sample, found = joined_samples(tables, fit_args)
    show("Joined sources: the files of samples/join (the party and image files are invented)", report(sample, "set"))
    print("\n".join(f"  {o}: {f['path']}; {f['no_partner']} rows without a partner, {f['extra_rows']} rows added" for o, f in found.items()))
    looked_up = sample[(sample.set != "document details alone") & sample.column.str.contains(".", regex=False)]
    print("  looked-up columns: " + ", ".join(f"{c} {'right' if ok else 'placed wrongly' if placed else 'unplaced'}" for c, ok, placed in zip(looked_up.column, looked_up.right, looked_up.placed)))
    return records, sample


def show(title, rows):
    print(f"\n{title}")
    frame = pd.DataFrame(rows).T if isinstance(rows, dict) else rows
    print(frame.to_string(float_format=lambda x: f"{x:.3f}"))


def report(records, by):
    return {key if isinstance(key, str) else " / ".join(key): summary(g) for key, g in records.groupby(by, sort=False)}


KEPT_WORDS = "id, code, date, amount, type, flag, number, name"


def families():
    """Ask the language model which columns of each target table are lookalikes (describe.families); print
    bench/families.json. Run on the VM, where the model is; a person checks the groups before they are used."""
    import describe
    tables, fit_args = targets()
    out = {}
    for table, mapper in article_model.fit_tables(tables, *fit_args).items():
        try:
            out[table] = describe.families(mapper, table)
        except Exception as e:  # one table the model could not answer for does not lose the others
            out[table] = []
            print(f"# {table}: no answer ({e})", file=sys.stderr)
    print(json.dumps(out, indent=1))


def renames(rounds=3):
    """Ask the language model for another name of every target column, in other words; print bench/renames.csv.
    A name that is only a shortening of the given one is asked for again, up to `rounds` times; `alike` says
    how alike the last answer still is (to the column's name or its logical name, whichever is closer)."""
    import describe
    tables, fit_args = targets()
    logical, table_names = fit_args[6], fit_args[7]
    system = ("Another bank's core system stores the same fields under its own column names. For each field given, write the column "
              "name that system uses: say the same thing in different words, with the term another bank would use for the main word. "
              f"Do not abbreviate the given words and do not reuse them, except these: {KEPT_WORDS}. "
              "Answer in JSON: {\"names\": [one name per field, in the same order]}.")
    print("table,column,renamed,alike")
    for t, df in tables.items():
        given = {c: [c, logical.get(f"{t}.{c}", "")] for c in df.columns}
        alike = lambda c, n: max(automap.header_similarity(_name(g), _name(n)) for g in given[c] if g)
        best, pending = {}, list(df.columns)
        for attempt in range(rounds):
            fields = "\n".join(f"{i}. {c}" + (f" ({given[c][1]})" if given[c][1] else "") for i, c in enumerate(pending, 1))
            again = "" if not attempt else "\nYour earlier names for these were shortenings of the given words. Use other words."
            ask = [{"role": "system", "content": system},
                   {"role": "user", "content": f"Table: {t}" + (f" ({table_names[t]})" if table_names.get(t) else "") + f"\nFields:\n{fields}{again}"}]
            shape = {"type": "object", "required": ["names"], "additionalProperties": False,
                     "properties": {"names": {"type": "array", "items": {"type": "string"}, "minItems": len(pending), "maxItems": len(pending)}}}
            got = json.loads(describe.chat(ask, shape, max_tokens=16 * len(pending) + 40), strict=False)["names"]
            for c, n in zip(pending, got):
                n = _name(n).replace(" ", "_")
                if n and (c not in best or alike(c, n) < alike(c, best[c])):
                    best[c] = n
            pending = [c for c in pending if c not in best or alike(c, best[c]) >= TOO_CLOSE]
            if not pending:
                break
        for c in df.columns:
            print(f"{t},{c},{best.get(c, c)},{alike(c, best.get(c, c)):.2f}", flush=True)


INSTRUCTIONS = Path("bench/instructions.json")  # [{"set", "instruction", "target", "rule", "sources", "params"}]


# Examples an admin might give for the table, in the answer's own shape: a condition with a value either way, one
# that keeps the column's own value, a comparison with a number, and a running number. None is an instruction of
# the sets, but the last two were written after seeing which of those failed, and are close to them.
EXAMPLES = [
    ("Document code is 5 when the document type is Passport, otherwise 9.",
     {"target": "DOC_CODE", "rule": "when", "sources": ["DCMNT_TYPE"], "params": {"test": "in", "values": "Passport", "than": "", "value": "5", "otherwise": "9"}, "then": []}),
    ("Old BP number: write NEW when the bank reference is blank, otherwise the bank reference.",
     {"target": "OLD_BP_NUM", "rule": "when", "sources": ["BANK_REFERENCE", "BANK_REFERENCE"], "params": {"test": "blank", "values": "", "than": "", "value": "NEW", "otherwise": ""}, "then": []}),
    ("Document status is 3 when the document version number is above 5, otherwise 7.",
     {"target": "DOC_STAT", "rule": "when", "sources": ["DOC_VER_NUM"], "params": {"test": "gt", "values": "", "than": "5", "value": "3", "otherwise": "7"}, "then": []}),
    ("Document transaction number is a running number of 9 digits with no prefix, starting at 1.",
     {"target": "DOC_TXN_NUM", "rule": "sequence", "sources": [], "params": {"prefix": "", "width": 9, "start": 1}, "then": []}),
]


def instructions(ask=None, only=None, examples=()):
    """The rule builder (describe.py) against the model: per instruction, is the rule it gives the right one?
    Right: the same target, and the rule writes what the expected rule writes on the sample file (so "upper"
    for "trim, then upper" is right). For an instruction no rule can do, right is offering nothing.
    Reported per set: right, a wrong rule offered (the reviewer has to catch it), nothing offered.
    The instructions were written by the app's author, on one table: a guard against regressions, not a
    measure of how reviewers will write."""
    import describe
    import rules
    table = "BP_DOCUMNT"
    tables, fit_args = targets()
    mapper = article_model.fit_tables({table: tables[table]}, *fit_args)[table]
    src = pd.read_csv("samples/bancs_document_details.csv", dtype=str, keep_default_na=False)
    spec = describe.specification(table, sorted(Path("targets").glob("*")))
    run = lambda a: rules.apply(a["rule"], [src[c] for c in a["sources"]], a["params"], src.index)[0].tolist()
    count = collections.defaultdict(collections.Counter)
    def same(a, gold):
        try:
            return run(a) == run(gold)
        except (ValueError, KeyError):  # a rule that cannot run is a wrong rule
            return False
    for case in json.load(open(INSTRUCTIONS, encoding="utf-8")):
        if only and case["set"] != only:
            continue
        got = ask(mapper, table, src, spec, case["instruction"]) if ask else describe.rule_for(mapper, table, src, spec, case["instruction"], examples)
        a = got.get("assignment")
        if case["rule"] == "unsupported":
            ok = got["status"] != "ok"
        else:
            gold = {"rule": case["rule"], "sources": case["sources"], "params": dict(case["params"])}
            if case["rule"] == "date":  # the format is read from the data and written as the target writes dates
                gold["params"] = {"format": rules.detect_date_format([v for v in src[case["sources"][0]] if v])[0],
                                  **planner._to(mapper.profiles[f"{table}.{case['target']}"].get("date_format") or planner.ISO)}
            ok = got["status"] == "ok" and a["target"] == f"{table}.{case['target']}" and same(a, gold)
        outcome = "right" if ok else "wrong rule offered" if got["status"] == "ok" else "nothing offered"
        count[case["set"]][outcome] += 1
        shown = json.dumps(a or {k: got.get(k) for k in ("status", "message")})
        print(f"{outcome:18} | {case['instruction'][:70]:70} | {shown[:170]}", flush=True)
    for name, c in count.items():
        print(f"== {name}{f' (with {len(examples)} examples)' if examples else ''}: right {c['right']} of {sum(c.values())}, wrong rule offered {c['wrong rule offered']}, nothing offered {c['nothing offered']}")
    return count


def compare(before, after):
    """What a change did, set by set: right, placed, F1, recall at 1, AUROC, before -> after."""
    a, b = json.load(open(before)), json.load(open(after))
    rows = {k: {m: f"{a[k][m]:.3f} -> {b[k][m]:.3f}" + ("" if not abs(b[k][m] - a[k][m]) >= 5e-4 else "  +" if b[k][m] > a[k][m] else "  -")
                for m in ("right", "placed", "f1", "recall@1", "auroc", "no target, left unplaced")} for k in a if k in b}
    show(f"{before} -> {after}", rows)


def main(argv):
    if "--renames" in argv:
        return renames()
    if "--families" in argv:
        return families()
    if "--instructions" in argv:  # with --examples=N: every instruction given the first N of EXAMPLES, to see what an admin's examples change
        given = next((a.partition("=")[2] for a in argv if a.startswith("--examples")), "0")
        return instructions(examples=EXAMPLES[:int(given or len(EXAMPLES))])
    if "--compare" in argv:
        return compare(*argv[argv.index("--compare") + 1:][:2])
    if "--weights" in argv:
        return weights(*targets(), SEEDS)
    if "--joined" in argv:
        return show_joined(*targets(), SEEDS[:1] if "--fast" in argv else SEEDS)
    if "--weights-check" in argv:
        import weights
        weights.apply(weights.check(json.load(open(argv[argv.index("--weights-check") + 1], encoding="utf-8"))))
        mappers = bancs_tables()
        found = pd.concat([bancs(mappers), copybook_bancs(mappers)])
        figures = {k: {"right": int(v["right"]), "placed": int(v["placed"]), "with a target": int(v["with a target"])} for k, v in report(found, "set").items()}
        json.dump(figures, open(argv[argv.index("--out") + 1], "w", encoding="utf-8"), indent=1)
        return
    if "--tables" in argv:
        found = tables_bancs()
        show("CUSTMAST: the tables found and the numbered set each takes, against the truth", found.set_index(["set", "table"]))
        return
    if "--copybook" in argv:
        found = copybook_bancs()
        show("CUSTMAST against the BaNCS tables: CSV, or its fixed-width file read with its copybook", report(found, "set"))
        show("... by table", report(found, ["set", "table"]))
        return
    if "--memory" in argv:
        found = memory_bancs()
        show("CUSTCOMM.csv, the system's second file, after CUSTMAST.csv was approved", report(found, "set"))
        show("... by table", report(found, ["set", "table"]))
        found = memory_disguises(*targets())
        show("Simulated sources: the legacy disguise approved, the others scored", report(found, "set"))
        return
    if "--bancs" in argv:
        found = bancs()
        show(f"CUSTMAST.csv against the BaNCS tables (logical-name terms {'on' if names.EMBED_URL else 'off: LIQ_EMBED_URL is not set'})", report(found, "set"))
        show("... by table", report(found, ["set", "table"]))
        if "--out" in argv:
            json.dump(report(found, ["set", "table"]), open(argv[argv.index("--out") + 1], "w"), indent=1)
        return
    quick, fast = "--quick" in argv, "--fast" in argv
    seeds = SEEDS[:1] if quick or fast else SEEDS
    tables, fit_args = targets()
    kinds = ["legacy", "meaningless"] if quick else ["legacy", "meaningless", "numbered", "nameguess", "renamed", "harder values"]
    records, parts = simulated(tables, fit_args, kinds, seeds, with_ablation=not (quick or fast))
    sets = report(records, "set")
    show(f"Simulated sources, {len(tables)} tables, seeds {seeds}", sets)
    show("The check on declared types, on what was placed (blocked: the type will not take a value)", checks(records))
    if quick:
        low = {k: round(sets[k]["f1"], 3) for k, v in FLOOR.items() if sets[k]["f1"] < v}
        assert not low, f"under the floor {FLOOR}: {low}"
        return
    usable = records.set.isin(["legacy", "nameguess", "renamed", "harder values"])
    show("How often a placement is right, by confidence: simulated, headers that say something", reliability(records[usable]))
    show("... simulated, headers that say nothing", reliability(records[records.set == "meaningless"]))
    show("Simulated sources by table, legacy disguise (F1)", pd.Series({t: prf(g)[2] for t, g in records[records.set == "legacy"].groupby("table")}).to_frame("f1"))
    real_records, real_parts = real_sets(tables, fit_args, variants=not fast)
    real_sets_ = report(real_records, ["set", "glossary"])
    show(f"Real files (logical-name terms {'on' if names.EMBED_URL else 'off: LIQ_EMBED_URL is not set'})", real_sets_)
    show("How often a placement is right, by confidence: the real files", reliability(real_records[real_records.glossary == "as shipped"]))
    show("The check on declared types, on the real files", checks(real_records[real_records.glossary == "as shipped"]))
    if "--out" in argv:
        json.dump({**sets, **real_sets_}, open(argv[argv.index("--out") + 1], "w"), indent=1)
    if fast:
        return
    show_joined(tables, fit_args, seeds)
    for title, p in (("simulated, seed 0, every disguise", parts), *((f"real: {s}", g) for s, g in real_parts.groupby("set", sort=False))):
        table = p.groupby("signals")["rank"].agg(**{"recall@1": lambda r: (r == 1).mean(), "mrr": lambda r: (1 / r).mean(), "columns": "size"})
        show(f"Signals counted, matcher's ranking ({title})", table.sort_values("recall@1", ascending=False))
        if p.set.nunique() > 1:
            show("... recall@1 by disguise", p.assign(hit=p["rank"] == 1).pivot_table(index="signals", columns="set", values="hit", aggfunc="mean", sort=False))


if __name__ == "__main__":
    main(sys.argv[1:])
