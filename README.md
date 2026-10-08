# Dovetail

Fits source files to target tables: a column automapper for LIQ migrations.

Predicts which target-schema column each column of an arbitrary source file maps to, following [this article](https://mahimarnab.medium.com/automapping-of-column-names-and-datatypes-based-on-data-present-4d326d9227ff):
each value is classified into the target column it looks like, and the majority over a column's sampled
values is the prediction. The classifier is counts of one to three characters into a linear model
(scikit-learn), not the article's network: a character-level CNN (`charcnn.py`) can be chosen by an admin
where PyTorch is installed, and on the bench it was not ahead. A header-name model is applied on top
for files with headers. Each target table has its own model. One source file can fill several target
tables: the tables are suggested from the column names and confirmed by the user, and each table says
which rows of the file feed it (all of them, only those a record-type column selects, or one per set
of a repeating group of columns) and holds one row per key. Beyond the article, each target column is filled by a rule: a copy, a
split (full name into first, middle and last), a join (address lines into one field) or a reformat
(dates, numbers, case, padding); the rule is suggested, shown with its output and the rows it does
not fit, and can be changed. Suggestions and approvals are kept per source system: a suggestion the
user leaves unchanged, at or above the level an admin set for the table and backed by both the column
name and the values, is approved on save and listed for the admin to spot-check; the rest waits. Users save their mappings; an admin signs in to approve or reject them;
approved mappings, with their columns from the stored uploaded files, go back into training.

| File | What it is |
|---|---|
| `article_model.py` | The article's design: a value model for the column name, majority vote, header model, and how the signals become one score |
| `charcnn.py` | The value model as a character-level convolutional network (PyTorch), behind an admin's choice; off by default |
| `demo_schema.py` | The built-in demo target: an invented loan-servicing schema (11 tables, 130 columns) with seeded synthetic data |
| `rules.py` | The rules a target column can be filled by: copy, tidy, split, join, date and number formats, a constant; each reports the rows it does not fit |
| `planner.py` | Builds the target-centred plan: which source column(s) and rule fill each target column |
| `structure.py` | One file to several tables: which tables a file feeds, row filters, repeating groups, one row per key |
| `sqlgen.py` | The mapping as generic ANSI SQL (`INSERT ... SELECT` from a staging table), for the ETL team to review |
| `codemap.py` | Code-value mapping: matches a source column's values to a target code list's descriptions |
| `automap.py` | Shared helpers: header similarity, applying reviewer decisions, reading source files and the target folder, simulated sources for evaluation |
| `db.py` | Column mappings per source system (`mapping_rules`), code-value crosswalks (`value_mappings`), which tables a system's file feeds and how its rows are routed (`table_structures`), per-table auto-approval levels (`table_settings`) and the saved uploaded files (`uploads`); `DATABASE_URL` from `.env` |
| `names.py` | Logical names: what a table or column is called in words, on both sides. Two terms are added to a pair's score, each with its own weight: how alike the field names are, and how alike the table names are, by meaning (an embedding model, `liq-embed` in the compose file). Target names come from `datatypes.csv` (`name`) and `tables.csv`; source names from `dictionaries/<object>.csv` and `dictionaries/objects.csv`; an admin can change any of them on the Review page, and a change counts after a retrain. A pair with a name missing leaves the term out. Off unless `LIQ_EMBED_URL` is set |
| `describe.py` | A rule from an instruction in words ("Issue date from ISSUE_DATE"), by a language model on the same machine (llama.cpp's server, Qwen2.5-Coder 7B; `liq-llm` in the compose file). The answer is held to the rule catalogue by a JSON schema; formats and delimiters are read from the data, not asked of the model. It fills the reviewer's rule editor and is never approved by itself. A table's specification goes into the prompt whole: `<TABLE>.txt` beside its data. `LIQ_LLM_DOMAIN` is one sentence saying what the data is about (banking, by default on the VM). Off unless `LIQ_LLM_URL` is set |
| `glossary.csv`, `glossary.py` | Short forms and what they stand for (`dcmnt` = document), written out before column names are compared. `glossary.py` mines them from the logical names in `targets/*/datatypes.csv` (`name` column) and `dictionaries/*.csv`; rows added by hand are kept. An admin can add, change or switch off entries on the Review page; those edits live in the database |
| `targets/` | Further targets beside the main one, one folder each in the target-folder layout. `ids_gbp_bp_documnt/` is a BaNCS document table built from its interface specification, with synthetic rows (`generate.py` rewrites it) |
| `samples/` | Three source files to try: wide rows (loans with their customers), record types (loan and payment rows), a repeating group (facilities with up to three collaterals) |
| `api/main.py` | FastAPI over the same code — deployed to the OCI VM |
| `web/` | React page (Vite + TypeScript) that calls the API — deployed to Vercel. The plan is shown as a source-to-target picture (drag to connect) or as a table (edit the rules); a read-only page looks up a source system's saved mappings |
| `deploy/` | Compose file, Caddy block and the deployment guide |

## Local setup
```bash
pip install -r api/requirements.txt pytest==9.0.2 httpx==0.28.1 duckdb==1.5.6
(cd web && npm install)
psql -U postgres -h localhost -f bootstrap.sql    # once: creates liq_user / liq_db
cp .env.example .env
```

## Run
```bash
python article_model.py                   # self-check on the synthetic schema
python article_model.py TARGET_DIR        # accuracy on simulated sources cut from your target data
uvicorn api.main:app --port 8070          # API (saving and the admin password come from .env)
(cd web && npm run dev)                   # page at http://localhost:3020, /api proxied to 8070
python -m pytest -q                       # tests (SQLite, no Postgres needed)
```

Target data is one CSV per table, plus `datatypes.csv` (columns `table,column,datatype`) giving the
declared datatype of every target column, used for the casts in the generated SQL. Coded
columns are optional: add a `code_name` column to `datatypes.csv` naming the code list a column uses,
and a `codes.csv` (`code_name,code_value,description`) with the lists. Source values are then mapped
to target codes per source system, and the mapped file can be downloaded with the codes translated.
Mandatory columns are optional too: a `mandatory` column in `datatypes.csv` (`Y` / blank) marks the
target columns that must be filled before a mapping can be saved; where the file has nothing for one,
the reviewer gives it a constant. A `key` column (`Y` / blank) marks the columns that identify a row of
their table: the table's output then holds one row per key (identical rows are collapsed, a row with a
blank key gives none, and rows that share a key but differ block the save until the mapping or the file
is corrected). The finished mapping can be downloaded as the transformed file or as
one `INSERT ... SELECT` per target table in generic ANSI SQL reading from a staging table; the SQL is a specification
for the ETL team to review, with notes on what needs a dialect-specific function, and is never run by the app. The API reads it from `./target` (`LIQ_TARGET_DIR`); with none
there it uses the built-in demo schema (`python demo_schema.py OUT_DIR` writes it out in that same layout). The first start trains one model per table and saves them to `./model`
(`LIQ_MODEL_DIR`); later starts load it. A target's date columns may use any one of the formats the date rule knows (the BaNCS table writes
`YYYYMMDD`): the format is read from the target data, and date rules write it. After changing the target data, retrain from the Admin
page or delete `./model`.

Deployment: see [deploy/README.md](deploy/README.md).
