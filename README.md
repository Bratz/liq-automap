# Dovetail

Fits source files to target tables: a column automapper for LIQ migrations.

For every column of a target table Dovetail suggests which source column fills it and by what rule,
shows what the suggestion rests on, and leaves the decision with a person. Reviewers save their
mappings per source system; an admin approves or rejects them; approved mappings are handed to the ETL
team as SQL and a specification, and go back into training.

It started from [this article](https://mahimarnab.medium.com/automapping-of-column-names-and-datatypes-based-on-data-present-4d326d9227ff)
(classify each value into the target column it looks like, and let a column's values vote) and has grown
well beyond it. What was tried, measured, kept and left out is recorded in [ML_NOTES.md](ML_NOTES.md).

Live: page at <https://liq-automap.vercel.app>, API on an OCI VM. The repository and the addresses keep
their earlier name, `liq-automap`.

## What it does

- **One file, several tables.** The tables a file fills are suggested from its column names and
  confirmed. Each table takes every row, the rows a record-type column selects, or one row per set of a
  repeating group of columns (ADR1-CITY, ADR2-CITY; ADR1-LN1 too), and holds one row per key. Which
  tables may take a repeating group is learned from their data (several rows per OLD_BP_NUM, say), and an
  admin can say otherwise per table.
- **Several files as one source.** Files are joined only where the source dictionaries say how one
  points at another; files with no such link are refused.
- **Legacy files.** A COBOL copybook is a source dictionary (names from its comments, types from PIC, sets
  from OCCURS, value labels from 88 levels), and the mainframe file it describes is read into rows with it:
  EBCDIC or ASCII; fixed, variable (RDW) or variable blocked (BDW) records; OCCURS DEPENDING ON; packed,
  zoned, binary, IBM or IEEE floats, edited pictures. Checked against four of Cobrix's own test cases
  (`bench/cobrix_check.py`): 19,732 field values, all read as Cobrix reads them.
- **Names in words.** Each source column's name in words comes from the dictionary, from what the source
  system's earlier approvals remember, from the glossary, or from the language model; the reviewer checks
  and corrects them, and a name is compared like a column name.
- **Memory per source system.** A column like one approved before in the same system is recognised by its
  header and its values, and leans to the same target (never approved automatically on that alone).
- **A rule per target column.** Copy, tidy (trim, case, padding), split, join, date and number formats,
  one value or another by a test, a constant, a running number; up to two further rules can follow.
  Each rule shows a few outputs and counts the rows it does not fit. A rule can be written in words.
- **Code values.** A source column's values are matched to the target's code list by their meaning.
- **Review.** A suggestion left unchanged, at or above the level an admin set for its table and
  backed by both the column name and the values, is approved on save; everything else waits in the
  admin's queue. A suggestion resting on one kind of evidence, a generated number, and a column chosen
  among lookalikes are never approved automatically.
- **Hand-over.** The mapped file; `INSERT ... SELECT` from a staging table in generic ANSI SQL,
  PostgreSQL, Oracle or DB2; a specification workbook that can be edited and read back; a package per
  source system; a reconciliation. The SQL is for review and is never run by the app.
- **Set-up by an admin.** Target tables from their metadata workbooks, and their data CSVs later; logical names;
  lookalike columns; source dictionaries; the glossary; examples for rules in words; the value model;
  the level for automatic approval. One banner says what waits for a retrain.

## How a suggestion is made

Six signals are weighed into one score per source and target column
(`article_model.score`, `names.combine`):

| Signal | How |
|---|---|
| The values vote | Counts of one to three characters (TF-IDF) into a logistic regression, one model per target table, trained on up to 500 values of each column |
| The column name | Spelling against every name known for a target, short forms written out first (`dcmnt` = document) |
| Code labels | The share of values found among a code list's descriptions |
| Field and table logical names | What the columns and tables are called in business words, compared by meaning with an embedding model: a source column's name against a target's name and against its document (name, long description, comments, code labels, type) |
| Memory | A column like one the same source system had approved (header and values), toward that column's target |
| What the values say | About 30 distinct values of each text column, compared by meaning; never dates, numbers or identifiers |

The planner (`planner.plan`) then decides in a fixed order: rules approved for this source system,
joins of numbered sibling columns, splits, a generated key, the best pair first, lookalikes, and
reformat rules. Lookalike columns are told apart by how they stand together: dates by which comes
first in a row, how far apart they are and how often each is filled; families an admin confirmed
(several amounts, identifiers, flags) by fill, distinct values and value shares. An unplaced column that
fits no member of a family is reported as possibly having no place in the target.

The weights are set by hand, and kept in `weights.json` (33 of them, with what each does): an admin can change
them on the Admin page (Weights), where a changed set is scored on the bench before it can be applied, and
every set applied is kept. Weights learned from the bench, a feed-forward network and per-column
distribution matching were measured and left out; a character-level CNN (`charcnn.py`) was not ahead
either and sits behind an admin's choice, off by default and only where PyTorch is installed.

### The models, and where they run

| Model | Job | Runs |
|---|---|---|
| TF-IDF and logistic regression (scikit-learn) | The value model, the default | In the API |
| Character-level CNN (PyTorch), optional | The value model, if an admin chooses it | In the API, where PyTorch is installed; not on the VM |
| bge-small-en-v1.5, through llama.cpp | Names and text values compared by meaning | `liq-embed` on the VM |
| Qwen2.5-Coder 7B, through llama.cpp | A rule from an instruction in words; proposals for lookalike columns | `liq-llm` on the VM |

No hosted AI service is called. The rule builder shows the language model four sample values of every
source column and the documents of the eight target columns an instruction is most likely about (retrieved
by embedding); the name proposer shows it four values of each column it names; the embedding model is given
values of text columns only.

## Measured, and what that is worth

`python bench.py` scores everything through the planner, as the site does it: 12 target tables, six
ways of disguising the source headers, three seeds.

| | Right of 2,484 | On a wrong target | No-target columns placed, of 270 |
|---|---|---|---|
| As it stands | 2,454 | 2 | 18 |

On the System A sample for the BaNCS document table: 16 of the 17 columns that have a target, with its
own headers and with headers that say nothing.

**These are simulated sources and an invented sample, not real data.** Nothing has yet been measured
on a real source file against a real target dictionary.

## Before real data goes in

Accepted for the demo only, and to be settled first:

- one shared admin password;
- saving a mapping needs no sign-in;
- uploaded files are stored whole;
- drafts kept on the server are open to anyone who names the source system.

Also open: the Oracle and DB2 SQL has been generated and read but never run; the real target
dictionary has not arrived, so its long description is kept and not used.

## The files

| File | What it is |
|---|---|
| `article_model.py` | The value model, the header model, and how the signals become one score; one model per target table |
| `charcnn.py` | The value model as a character-level convolutional network (PyTorch), behind an admin's choice; off by default |
| `planner.py` | The target-centred plan: which source column(s) and rule fill each target column; lookalike dates and families |
| `rules.py` | The rules a target column can be filled by; each reports the rows it does not fit |
| `structure.py` | One file to several tables: which tables a file feeds, row filters, repeating groups, one row per key |
| `joins.py` | Several source files read as one, joined by what the source dictionaries declare |
| `memory.py` | A source system's approved columns, recalled for its next file by header and values |
| `documents.py` | The tables of a metadata file: Excel sheets, PDF and Word tables, CSV |
| `copybook.py` | COBOL copybooks as source dictionaries, and fixed-width (EBCDIC) files read with them |
| `codemap.py` | Code values: a source column's values matched to a target code list's descriptions |
| `names.py` | Logical names and what values say, compared by meaning (an embedding model, `liq-embed`). Off unless `LIQ_EMBED_URL` is set |
| `describe.py` | A rule from an instruction in words, and proposals for lookalike columns, by a language model on the same machine (`liq-llm`). The answer is held to the rule catalogue by a JSON schema and is never approved by itself. Off unless `LIQ_LLM_URL` is set |
| `sqlgen.py` | The mapping as `INSERT ... SELECT` from a staging table, in four dialects, for the ETL team to review |
| `automap.py` | Shared helpers: header similarity, reading source files, dictionaries and the target folder, simulated sources |
| `glossary.csv`, `glossary.py` | Short forms and what they stand for, written out before names are compared; an admin's edits live in the database |
| `db.py` | What is kept: mappings, code values, table choices, uploads, drafts, dictionaries, settings; `DATABASE_URL` from `.env` |
| `demo_schema.py` | The built-in demo target: an invented loan-servicing schema (11 tables, 130 columns) with seeded synthetic data |
| `targets/` | Further targets, one folder each. `bp_documnt/` is a BaNCS document table built from its interface specification, with synthetic rows |
| `dictionaries/` | Source dictionaries: what a source object says of its own columns |
| `samples/` | Source files to try: wide rows, record types, a repeating group, the System A file for the BaNCS table, files to join (`join/`), and a fictitious zip of target tables for the upload (`bulk/`) |
| `bench.py`, `bench/` | The measurement, and what it needs that was checked by a person: the truth for the sample files, other names for columns, instructions, families |
| `api/main.py` | FastAPI over the same code, deployed to the OCI VM |
| `web/` | The page (React, Vite, TypeScript), deployed to Vercel: Map a file, Saved mappings, Review, Admin, How this works |
| `deploy/` | Compose file, Caddy block and the deployment guide |
| `ML_NOTES.md` | The record of every experiment and decision, with figures |

## Local setup
```bash
pip install -r api/requirements.txt pytest==9.0.2 httpx==0.28.1 duckdb==1.5.6
(cd web && npm install)
psql -U postgres -h localhost -f bootstrap.sql    # once: creates liq_user / liq_db
cp .env.example .env
```
PyTorch is not needed; install it only to try the character-level CNN.

## Run
```bash
python article_model.py                   # self-check on the synthetic schema
python article_model.py TARGET_DIR        # accuracy on simulated sources cut from your target data
uvicorn api.main:app --port 8070          # API (saving and the admin password come from .env)
(cd web && npm run dev)                   # page at http://localhost:3020, /api proxied to 8070
python -m pytest -q                       # tests (SQLite, no Postgres needed)
python bench.py --fast                    # the measurement, one seed; needs LIQ_EMBED_URL for the meaning terms
```

## Target data

Target tables are added on the Admin page (Target tables: Add metadata, then Add data), or kept as folders.

A folder holds one CSV per table, plus `datatypes.csv` (columns `table,column,datatype`) giving the
declared datatype of every target column, used for the casts in the generated SQL. Optional in
`datatypes.csv`: `name` (the logical name), `code_name` (the code list a column uses, with a `codes.csv`
of `code_name,code_value,description`), `mandatory` (`Y` / blank: must be filled before a mapping can
be saved) and `key` (`Y` / blank: the columns that identify a row; the output then holds one row per
key). `tables.csv` (`table,name`) names the tables in words, and `<TABLE>.txt` is a specification the
rule builder reads.

Uploaded tables come in two steps (Admin > Target tables). **Add metadata**: one Excel workbook, PDF or Word
document per table, or a zip of them, named after the table (`ACCOUNT_MASTER_metadata.xlsx`); the table is added with its
columns, types, names and code lists (made from the Code Value Domain and Code Value Number), and is
matched on its names until data comes. **Add data**: one CSV per table, or a zip of them, at any later
time; each file is paired with its table on screen (pre-selected by name) and must have exactly the
table's columns. An upload may replace a table that comes with the application, once ticked.
A PDF or Word document is read by its tables (one running over pages is joined); one that describes its
fields in sentences can be read by the language model, which lists them for the admin to check. Source
dictionaries are uploaded the same way (Admin > Source dictionaries): several files or a zip, CSV, Excel,
PDF, Word or copybooks, each source object named after its file.

The API reads the main target from `./target` (`LIQ_TARGET_DIR`); with none there it uses the built-in
demo schema unless an admin switched it off. The first start trains one model per table and saves them
to `./model` (`LIQ_MODEL_DIR`); later starts load them. A target's date columns may use any one of the
formats the date rule knows (the BaNCS table writes `YYYYMMDD`): the format is read from the target
data, and date rules write it. After changing the target data, retrain from the Admin page.

Deployment: see [deploy/README.md](deploy/README.md).
