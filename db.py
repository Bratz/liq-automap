"""Mapping store. DATABASE_URL comes from the environment or .env, never from code."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from functools import cache

import pandas as pd
import sqlalchemy as sa
from dotenv import load_dotenv

import automap
import joins
import rules
import structure

load_dotenv()

LIVE = ("approved", "auto_approved")  # statuses that take effect: used as rules
DEFAULT_THRESHOLD = 0.8                # auto-approval threshold of a table the admin has not set

metadata = sa.MetaData()
# the article's "copy of the data the user previously uploaded": the whole file, as uploaded
uploads = sa.Table(
    "uploads", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("filename", sa.Text, nullable=False),
    sa.Column("has_header", sa.Boolean, nullable=False),  # always true now; kept so the live table needs no migration
    sa.Column("sha256", sa.Text, nullable=False, unique=True),  # the same file saved twice is kept once
    sa.Column("content", sa.LargeBinary, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
)
# How one target column is filled from one source system. Today every row is rule "copy" with a
# single source column; splits, merges, reformats and constants will be further rules with their
# own params, which is why sources is a list and params exists.
# ponytail: a new table instead of altering column_mappings (which stays in the live database,
# unused). There is still no migration tool: the first change to a table that already holds real
# data is the point to bring in Alembic, as uc05 does.
mappings = sa.Table(
    "mapping_rules", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("source_system", sa.Text, nullable=False),
    sa.Column("source_file", sa.Text, nullable=False),
    sa.Column("target", sa.Text, nullable=False),
    sa.Column("rule", sa.Text, nullable=False, server_default="copy"),
    sa.Column("sources", sa.Text, nullable=False),              # JSON list of source column names
    sa.Column("params", sa.Text, nullable=False, server_default="{}"),
    sa.Column("status", sa.Text, nullable=False, server_default="pending"),
    sa.Column("confidence", sa.Float),                          # of the suggestion, when it was saved unchanged
    sa.Column("upload_id", sa.ForeignKey("uploads.id")),        # the file this mapping was saved from
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    sa.CheckConstraint("status in ('pending', 'approved', 'auto_approved', 'rejected')"),
)

# code-value crosswalks: in one source system, this value of a coded column means this target code
value_mappings = sa.Table(
    "value_mappings", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("source_system", sa.Text, nullable=False),
    sa.Column("code_name", sa.Text, nullable=False),
    sa.Column("source_value", sa.Text, nullable=False),
    sa.Column("target_value", sa.Text, nullable=False),
    sa.Column("status", sa.Text, nullable=False, server_default="pending"),
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    sa.UniqueConstraint("source_system", "code_name", "source_value"),
    sa.CheckConstraint("status in ('pending', 'approved', 'rejected')"),
)

# per target table: the confidence from which an unchanged suggestion is approved on save (NULL = never)
table_settings = sa.Table(
    "table_settings", metadata,
    sa.Column("table_name", sa.Text, primary_key=True),
    sa.Column("auto_approve", sa.Float),
)

# How a source system's file feeds a target table: which rows (filter) and whether a repeating group
# becomes rows of its own (grp). A row with neither still records that the file feeds the table.
# Always saved pending: an admin approves it before it is applied to the system's next file.
structures = sa.Table(
    "table_structures", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("source_system", sa.Text, nullable=False),
    sa.Column("source_file", sa.Text, nullable=False),
    sa.Column("table_name", sa.Text, nullable=False),
    sa.Column("filter", sa.Text, nullable=False, server_default=""),  # JSON {"column", "values"}, or empty
    sa.Column("grp", sa.Text, nullable=False, server_default=""),     # JSON {"members": [[columns]]}, or empty
    sa.Column("status", sa.Text, nullable=False, server_default="pending"),
    sa.Column("upload_id", sa.ForeignKey("uploads.id")),
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    sa.CheckConstraint("status in ('pending', 'approved', 'rejected')"),
)

# What the app suggested for a table when a file was saved, beside what the reviewer saved: the
# labels a later measurement needs (was the suggestion kept?), and which training run made it.
shown_plans = sa.Table(
    "shown_plans", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("upload_id", sa.ForeignKey("uploads.id"), nullable=False),
    sa.Column("source_system", sa.Text, nullable=False),
    sa.Column("table_name", sa.Text, nullable=False),
    sa.Column("model_run", sa.Text, nullable=False, server_default=""),
    sa.Column("plan", sa.Text, nullable=False),  # JSON {"shown": [assignments], "unused": [columns], "saved": [assignments], "not_migrated": [columns]}
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
)

# Work in progress on the mapping page: the files of an upload and where the reviewer had got to, kept so a
# reload or another computer can go on with it. Listed per source system and open to whoever names the system;
# kept until someone deletes it. The files of a draft are stored before anything is saved or approved.
drafts = sa.Table(
    "drafts", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("source_system", sa.Text, nullable=False),
    sa.Column("files", sa.Text, nullable=False),          # JSON list of the file names, in the order sent
    sa.Column("content", sa.LargeBinary, nullable=False),  # a zip of the files, named 0, 1, ...
    sa.Column("state", sa.Text, nullable=False),           # JSON: what the page holds (tables chosen, rules, ticks)
    sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
)

# Target tables an admin uploaded, beside the demo schema and the repository's targets/ folders. Each is what a
# target folder holds: a sample of the table's data, its dictionary as datatypes.csv, and optionally its code
# lists and a specification text. Learned from at the next training.
target_tables = sa.Table(
    "target_tables", metadata,
    sa.Column("table_name", sa.Text, primary_key=True),
    sa.Column("name", sa.Text, nullable=False, server_default=""),    # the table's logical name
    sa.Column("data", sa.Text, nullable=False),                       # CSV: a sample of the table's rows
    sa.Column("dictionary", sa.Text, nullable=False),                 # CSV: table,column,datatype,code_name,mandatory,key,name
    sa.Column("codes", sa.Text, nullable=False, server_default=""),   # CSV: code_name,code_value,description
    sa.Column("spec", sa.Text, nullable=False, server_default=""),    # what the rule builder is told of the table
)

# One value per name: switches an admin sets for the whole deployment ("demo_schema": on / off).
settings = sa.Table(
    "settings", metadata,
    sa.Column("key", sa.Text, primary_key=True),
    sa.Column("value", sa.Text, nullable=False),
)

# Source dictionaries an admin uploaded, beside (and over) the repository's dictionaries/<object>.csv.
source_dictionaries = sa.Table(
    "source_dictionaries", metadata,
    sa.Column("object", sa.Text, primary_key=True),
    sa.Column("name", sa.Text, nullable=False, server_default=""),  # the object's logical name
    sa.Column("content", sa.Text, nullable=False),                  # the CSV as uploaded: column, name, key, mandatory, refers
)

# What a source column is called in words, as the reviewer had it when its mappings were saved: the memory of
# the source system (memory.py) uses it once a mapping that reads the column is approved.
source_names = sa.Table(
    "source_names", metadata,
    sa.Column("source_system", sa.Text, primary_key=True),
    sa.Column("source_column", sa.Text, primary_key=True),
    sa.Column("name", sa.Text, nullable=False),
)

# Sets of the hand-set weights and thresholds (weights.py): each as an admin proposed it, with what the bench made of
# it, and whether it was applied. The set in force is the setting "weights"; none: weights.json's defaults.
weight_sets = sa.Table(
    "weight_sets", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("weights", sa.Text, nullable=False),               # JSON {key: value}: only those that differ from the defaults
    sa.Column("note", sa.Text, nullable=False, server_default=""),
    sa.Column("status", sa.Text, nullable=False, server_default="scoring"),  # scoring, scored, failed
    sa.Column("bench", sa.Text, nullable=False, server_default=""),  # JSON: the bench's figures for it
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    sa.Column("applied_at", sa.DateTime(timezone=True)),           # the last time it was put in force
)

# Examples an admin gives the rule builder for a table: an instruction and the rule it should give.
rule_examples = sa.Table(
    "rule_examples", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("table_name", sa.Text, nullable=False),
    sa.Column("instruction", sa.Text, nullable=False),
    sa.Column("answer", sa.Text, nullable=False),  # JSON {"target", "rule", "sources", "params", "then"}
)

# Families of lookalike target columns an admin confirmed, per target table (planner.py); used from the next training.
families_table = sa.Table(
    "families", metadata,
    sa.Column("table_name", sa.Text, primary_key=True),
    sa.Column("groups", sa.Text, nullable=False),  # JSON [{"what": words, "columns": ["table.column", ...]}]
)

# An admin's changes to the glossary, on top of the repository's glossary.csv: a short form with its
# full words, or with nothing, which takes a file entry out of use.
glossary = sa.Table(
    "glossary_entries", metadata,
    sa.Column("short", sa.Text, primary_key=True),
    sa.Column("full", sa.Text, nullable=False, server_default=""),
)

# An admin's changes to logical names, on top of the files (datatypes.csv, tables.csv, dictionaries/):
# side "source" or "target"; column "" = the table's (or source object's) own name.
logical_names = sa.Table(
    "logical_names", metadata,
    sa.Column("side", sa.Text, primary_key=True),
    sa.Column("table_name", sa.Text, primary_key=True),
    sa.Column("column_name", sa.Text, primary_key=True),
    sa.Column("name", sa.Text, nullable=False, server_default=""),
)


# what a reviewer wants said about how one target column is filled (or why it is not), per source system
mapping_notes = sa.Table(
    "mapping_notes", metadata,
    sa.Column("source_system", sa.Text, primary_key=True),
    sa.Column("target", sa.Text, primary_key=True),
    sa.Column("note", sa.Text, nullable=False),
)


RENAMED = {"IDS_GBP_BP_DOCUMNT": "BP_DOCUMNT"}  # target tables renamed: what was saved under the old name moves with them
KEEP_AS_IS = {("target_tables", "data")}  # rows as they were given: never rewritten (uploads hold bytes, not text)


@cache
def get_engine():
    engine = sa.create_engine(os.environ["DATABASE_URL"])
    metadata.create_all(engine)  # creates missing tables only; see the note on `mappings`
    _rename_tables(engine)
    return engine


def _rename_tables(engine):
    """Once per rename: every text the database holds that names the old table (a target column, a table
    choice, a family, a threshold, a note, a draft) names the new one. Files as they were given are left."""
    with engine.begin() as conn:
        for old, new in RENAMED.items():
            mark = f"renamed {old}"
            if conn.scalar(sa.select(settings.c.value).where(settings.c.key == mark)) is not None:
                continue
            for t in metadata.sorted_tables:
                for c in t.columns:
                    if isinstance(c.type, sa.Text) and (t.name, c.name) not in KEEP_AS_IS:
                        conn.execute(sa.update(t).where(c.like(f"%{old}%")).values({c.name: sa.func.replace(c, old, new)}))
            conn.execute(sa.insert(settings).values(key=mark, value=new))


# ---- column mappings ---------------------------------------------------------------------

def _key(system, target, rule, sources, params):
    return (system, target, rule, sources, params)  # sources and params as stored: JSON text


def load_log():
    """Every saved column mapping, oldest first. sources is a list, params a dict; source_column is
    the sources as text (the single column of a copy)."""
    cols = [mappings.c[c] for c in ("id", "source_system", "source_file", "target", "rule", "sources", "params", "status", "confidence")]
    with get_engine().connect() as conn:
        log = pd.read_sql(sa.select(*cols).order_by(mappings.c.id), conn)
    log["sources"] = [json.loads(s) for s in log.sources]
    log["params"] = [json.loads(p) for p in log.params]
    log["source_column"] = [", ".join(s) for s in log.sources]
    return log[["id", "source_system", "source_file", "target", "rule", "sources", "params", "source_column", "status", "confidence"]]


def _upload_id(conn, upload):
    """The id of the stored copy of an uploaded file, storing it if it is new. upload: (filename, raw bytes)."""
    filename, raw = upload
    digest = hashlib.sha256(raw).hexdigest()
    found = conn.scalar(sa.select(uploads.c.id).where(uploads.c.sha256 == digest))
    if found is None:
        found = conn.execute(sa.insert(uploads).values(filename=filename, has_header=True, sha256=digest, content=raw)).inserted_primary_key[0]
    return found


def add_mappings(rows, upload=None):
    """rows: DataFrame with source_system, source_file, target, rule, sources (list), params (dict),
    status, confidence. upload: (filename, raw bytes) of the file they were saved from; stored in full.
    The same rule for the same target and source system, already stored, keeps its row and status.
    Returns the rows that were new."""
    rows = rows.assign(sources=[json.dumps(list(s)) for s in rows.sources],
                       params=[json.dumps({k: str(v) for k, v in sorted(p.items())}) for p in rows.params])
    with get_engine().begin() as conn:
        seen = {_key(*r) for r in conn.execute(sa.select(
            mappings.c.source_system, mappings.c.target, mappings.c.rule, mappings.c.sources, mappings.c.params)).tuples()}
        new = rows[[_key(*k) not in seen for k in zip(rows.source_system, rows.target, rows.rule, rows.sources, rows.params)]]
        if new.empty:
            return new
        upload_id = _upload_id(conn, upload) if upload else None
        conn.execute(sa.insert(mappings), [
            {"source_system": r.source_system, "source_file": r.source_file, "target": r.target, "rule": r.rule,
             "sources": r.sources, "params": r.params, "status": r.status,
             "confidence": None if pd.isna(r.confidence) else float(r.confidence), "upload_id": upload_id}
            for r in new.itertuples()])
    return new


def add_shown(upload, source_system, table, model_run, plan):
    """Keep what was suggested and what was saved for one table of one file. upload: (filename, raw bytes)."""
    with get_engine().begin() as conn:
        conn.execute(sa.insert(shown_plans).values(upload_id=_upload_id(conn, upload), source_system=source_system,
                                                   table_name=table, model_run=model_run, plan=json.dumps(plan)))


def shown():
    """Every kept suggestion, oldest first: [{"source_system", "table", "model_run", "file", "plan"}]."""
    q = (sa.select(shown_plans.c.source_system, shown_plans.c.table_name, shown_plans.c.model_run, uploads.c.filename, shown_plans.c.plan)
         .join(uploads).order_by(shown_plans.c.id))
    with get_engine().connect() as conn:
        return [{"source_system": s, "table": t, "model_run": r, "file": f, "plan": json.loads(p)} for s, t, r, f, p in conn.execute(q).tuples()]


def set_status(ids, status):
    if ids:
        with get_engine().begin() as conn:
            conn.execute(sa.update(mappings).where(mappings.c.id.in_([int(i) for i in ids])).values(status=status))


def _drop_orphans(conn, files):
    """Delete the stored uploads among `files` that no mapping or structure came from; how many went."""
    files = {f for f in files if f is not None}
    still_used = {u for t in (mappings, structures) for u in conn.execute(sa.select(t.c.upload_id).where(t.c.upload_id.in_(files))).scalars()}
    orphans = files - still_used
    if orphans:
        conn.execute(sa.delete(shown_plans).where(shown_plans.c.upload_id.in_(orphans)))
    return conn.execute(sa.delete(uploads).where(uploads.c.id.in_(orphans))).rowcount if orphans else 0


def delete_mappings(ids):
    """Delete mappings for good. A table choice saved from the same file goes with the last mapping of
    its table, and the stored file with the last thing saved from it. Returns (mappings deleted, uploads deleted)."""
    ids = [int(i) for i in ids]
    if not ids:
        return 0, 0
    with get_engine().begin() as conn:
        gone = {(u, t.split(".", 1)[0]) for u, t in conn.execute(sa.select(mappings.c.upload_id, mappings.c.target).where(mappings.c.id.in_(ids))).tuples()}
        n = conn.execute(sa.delete(mappings).where(mappings.c.id.in_(ids))).rowcount
        for upload_id, table in gone:
            left = conn.scalar(sa.select(sa.func.count()).select_from(mappings).where(
                mappings.c.upload_id == upload_id, mappings.c.target.startswith(table + ".", autoescape=True)))
            if not left:
                conn.execute(sa.delete(structures).where(structures.c.upload_id == upload_id, structures.c.table_name == table))
        return n, _drop_orphans(conn, {u for u, _ in gone})


def approved_ids():
    """The mappings an admin approved: what a training learns from (approved_samples)."""
    with get_engine().connect() as conn:
        return sorted(conn.scalars(sa.select(mappings.c.id).where(mappings.c.status == "approved")))


def approved_samples():
    """(source header, target, values) for every mapping an admin approved, produced by applying its rule
    to the stored upload: what retraining learns from. The header is given only for a plain copy.
    A mapping approved automatically is the model's own answer, which nobody has looked at: it applies
    as a rule for its source system, and is not learned from."""
    out = []
    for rule, sources, params, target, src in _approved():
        if rule in rules.RULES and sources and all(c in src for c in sources):  # nothing to learn from a constant or a column left out
            values, _ = rules.apply(rule, [src[c] for c in sources], params)
            out.append((sources[0] if rule == "copy" else "", target, list(automap._clean(values))))
    return out


def remembered(system):
    """[(source column, target, its values in the stored file, the name in words kept for it or "")] for every mapping
    an admin approved in this source system that reads one column: what the system's memory holds (memory.py)."""
    with get_engine().connect() as conn:
        said = {c: n for c, n in conn.execute(sa.select(source_names.c.source_column, source_names.c.name).where(source_names.c.source_system == system)).tuples()}
    return [(sources[0], target, list(src[sources[0]]), said.get(sources[0], ""))
            for rule, sources, params, target, src in _approved(system) if len(sources) == 1 and sources[0] in src]


def add_source_names(system, names):
    """Keep {source column: name in words} for a source system, each replacing what was kept for that column."""
    names = {c: n for c, n in names.items() if n.strip()}
    if names:
        with get_engine().begin() as conn:
            conn.execute(sa.delete(source_names).where(source_names.c.source_system == system, source_names.c.source_column.in_(list(names))))
            conn.execute(sa.insert(source_names), [{"source_system": system, "source_column": c, "name": n} for c, n in names.items()])


def kept_source_names():
    """{(source system, source column): name in words}, for the review queue."""
    with get_engine().connect() as conn:
        return {(s, c): n for s, c, n in conn.execute(sa.select(source_names.c.source_system, source_names.c.source_column, source_names.c.name)).tuples()}


def _approved(system=None):
    """(rule, sources, params, target, the rows its table was fed from) for every mapping an admin approved, of one
    source system or of all. The rows are those that fed its table when it was saved (the structure saved from the
    same file, whatever its status: it is what the mapping was written against)."""
    q = (sa.select(mappings.c.rule, mappings.c.sources, mappings.c.params, mappings.c.target, uploads.c.id, uploads.c.content)
         .join(uploads).where(mappings.c.status == "approved").order_by(mappings.c.id))
    if system is not None:
        q = q.where(mappings.c.source_system == system)
    files, frames, out = {}, {}, []
    with get_engine().connect() as conn:
        shapes = {(u, t): {"filter": json.loads(f) if f else None, "group": json.loads(g) if g else None}
                  for u, t, f, g in conn.execute(sa.select(structures.c.upload_id, structures.c.table_name, structures.c.filter,
                                                           structures.c.grp).order_by(structures.c.id)).tuples()}
        for rule, sources, params, target, upload_id, content in conn.execute(q).tuples():
            sources = json.loads(sources)
            if upload_id not in files:
                files[upload_id] = joins.stored(content)  # table -> its rows: the file, or several files joined as they were
            where = (upload_id, target.split(".", 1)[0])
            if where not in frames:
                try:
                    frames[where] = structure.frame(files[upload_id](where[1]), shapes.get(where, {}))
                except KeyError:  # a structure naming a column the stored file does not have
                    frames[where] = files[upload_id](where[1])
            out.append((rule, sources, json.loads(params), target, frames[where]))
    return out


# ---- per-table settings ------------------------------------------------------------------

def thresholds():
    """{table: auto-approval threshold or None (never)} for the tables the admin has set."""
    with get_engine().connect() as conn:
        return {t: v for t, v in conn.execute(sa.select(table_settings.c.table_name, table_settings.c.auto_approve)).tuples()}


def set_threshold(table, value):
    with get_engine().begin() as conn:
        conn.execute(sa.delete(table_settings).where(table_settings.c.table_name == table))
        conn.execute(sa.insert(table_settings).values(table_name=table, auto_approve=value))


# ---- code-value crosswalks ---------------------------------------------------------------

def load_value_log():
    with get_engine().connect() as conn:
        cols = ("id", "source_system", "code_name", "source_value", "target_value", "status")
        return pd.read_sql(sa.select(*[value_mappings.c[c] for c in cols]).order_by(value_mappings.c.id), conn)


def add_value_mappings(rows):
    """rows: DataFrame with source_system, code_name, source_value, target_value. One row per
    (source system, code list, source value): an entry already stored keeps its target and status.
    Returns how many were new."""
    keys = ["source_system", "code_name", "source_value"]
    with get_engine().begin() as conn:
        seen = set(conn.execute(sa.select(*[value_mappings.c[k] for k in keys])).tuples())
        new = [r for r in rows[keys + ["target_value"]].drop_duplicates(keys).to_dict("records")
               if tuple(r[k] for k in keys) not in seen]
        if new:
            conn.execute(sa.insert(value_mappings), new)
    return len(new)


def set_value_status(ids, status):
    if ids:
        with get_engine().begin() as conn:
            conn.execute(sa.update(value_mappings).where(value_mappings.c.id.in_([int(i) for i in ids])).values(status=status))


def delete_value_mappings(ids):
    if not ids:
        return 0
    with get_engine().begin() as conn:
        return conn.execute(sa.delete(value_mappings).where(value_mappings.c.id.in_([int(i) for i in ids]))).rowcount


def approved_values(source_system):
    """{code_name: {source value: target value}} of the approved crosswalks for one source system."""
    q = (sa.select(value_mappings.c.code_name, value_mappings.c.source_value, value_mappings.c.target_value)
         .where(value_mappings.c.source_system == source_system, value_mappings.c.status == "approved"))
    out = {}
    with get_engine().connect() as conn:
        for name, source, target in conn.execute(q).tuples():
            out.setdefault(name, {})[source] = target
    return out


# ---- table structures --------------------------------------------------------------------

def load_structures():
    """Every saved structure, oldest first; filter and group are objects, or None."""
    cols = [structures.c[c] for c in ("id", "source_system", "source_file", "table_name", "filter", "grp", "status")]
    with get_engine().connect() as conn:
        log = pd.read_sql(sa.select(*cols).order_by(structures.c.id), conn)
    log["filter"] = [json.loads(f) if f else None for f in log["filter"]]
    log["group"] = [json.loads(g) if g else None for g in log.grp]
    return log[["id", "source_system", "source_file", "table_name", "filter", "group", "status"]]


def add_structure(source_system, source_file, table, spec, upload):
    """Record that this source system's file feeds the table, with its row filter and repeating group.
    The same structure for the same system and table, already stored, keeps its row and status.
    Returns 1 if it was new, else 0."""
    f = json.dumps(spec["filter"], sort_keys=True) if spec.get("filter") else ""
    g = json.dumps(spec["group"], sort_keys=True) if spec.get("group") else ""
    s = structures.c
    with get_engine().begin() as conn:
        if conn.scalar(sa.select(s.id).where(s.source_system == source_system, s.table_name == table, s.filter == f, s.grp == g)) is not None:
            return 0
        conn.execute(sa.insert(structures).values(source_system=source_system, source_file=source_file, table_name=table,
                                                  filter=f, grp=g, upload_id=_upload_id(conn, upload)))
    return 1


def set_structure_status(ids, status):
    if ids:
        with get_engine().begin() as conn:
            conn.execute(sa.update(structures).where(structures.c.id.in_([int(i) for i in ids])).values(status=status))


def delete_structures(ids):
    ids = [int(i) for i in ids]
    if not ids:
        return 0
    with get_engine().begin() as conn:
        files = set(conn.execute(sa.select(structures.c.upload_id).where(structures.c.id.in_(ids))).scalars())
        n = conn.execute(sa.delete(structures).where(structures.c.id.in_(ids))).rowcount
        _drop_orphans(conn, files)
    return n


def approved_structures(source_system):
    """[{"table", "filter", "group"}] approved for one source system, the latest per table last."""
    log = load_structures()
    log = log[(log.source_system == source_system) & (log.status == "approved")]
    return [{"table": r.table_name, "filter": r.filter, "group": r.group} for r in log.itertuples()]


# ---- notes, and the stored file of a table -------------------------------------------------

def notes(source_system=None):
    """{(source system, target): note}, of one source system or of all."""
    q = sa.select(mapping_notes)
    with get_engine().connect() as conn:
        return {(s, t): n for s, t, n in conn.execute(q if source_system is None else q.where(mapping_notes.c.source_system == source_system)).tuples()}


def set_notes(source_system, said):
    """said: {target: note}; an empty note forgets the one kept."""
    with get_engine().begin() as conn:
        for target, note in said.items():
            conn.execute(sa.delete(mapping_notes).where(mapping_notes.c.source_system == source_system, mapping_notes.c.target == target))
            if note:
                conn.execute(sa.insert(mapping_notes).values(source_system=source_system, target=target, note=note))


def stored_upload(source_system, table):
    """The stored upload the last mapping of a table was saved from, as bytes; None when there is none."""
    q = (sa.select(uploads.c.content).join(mappings, mappings.c.upload_id == uploads.c.id)
         .where(mappings.c.source_system == source_system, mappings.c.target.startswith(table + ".", autoescape=True))
         .order_by(mappings.c.id.desc()).limit(1))
    with get_engine().connect() as conn:
        return conn.scalar(q)


# ---- source systems ----------------------------------------------------------------------

def source_systems():
    """One entry per source system that has anything saved, by name:
    {"source_system", "mappings", "code_values", "table_choices", "files"}."""
    counts, files = defaultdict(Counter), defaultdict(set)
    with get_engine().connect() as conn:
        for table, what in ((mappings, "mappings"), (value_mappings, "code_values"), (structures, "table_choices")):
            upload = table.c.upload_id if "upload_id" in table.c else sa.null()
            for system, upload_id in conn.execute(sa.select(table.c.source_system, upload)).tuples():
                counts[system][what] += 1
                if upload_id is not None:
                    files[system].add(upload_id)
    return [{"source_system": s, **{k: c[k] for k in ("mappings", "code_values", "table_choices")}, "files": len(files[s])}
            for s, c in sorted(counts.items(), key=lambda x: x[0].lower())]


def delete_source_systems(systems):
    """Delete everything saved for these source systems, for good: column mappings, code values,
    table choices, and the stored files nothing else was saved from. Returns how many of each went."""
    with get_engine().begin() as conn:
        files = {u for t in (mappings, structures)
                 for u in conn.execute(sa.select(t.c.upload_id).where(t.c.source_system.in_(systems))).scalars()}
        gone = {name: conn.execute(sa.delete(t).where(t.c.source_system.in_(systems))).rowcount
                for name, t in (("mappings", mappings), ("code_values", value_mappings), ("table_choices", structures))}
        conn.execute(sa.delete(shown_plans).where(shown_plans.c.source_system.in_(systems)))
        conn.execute(sa.delete(mapping_notes).where(mapping_notes.c.source_system.in_(systems)))
        gone["files"] = _drop_orphans(conn, files)
    return gone


# ---- target tables an admin uploaded, and deployment switches ----------------------------

def targets():
    """{table: {"name", "data", "dictionary", "codes", "spec"}} as uploaded."""
    with get_engine().connect() as conn:
        return {t: {"name": n, "data": d, "dictionary": k, "codes": c, "spec": s} for t, n, d, k, c, s in conn.execute(sa.select(target_tables)).tuples()}


def set_target(table, fields=None):
    """Keep an uploaded target table; fields=None removes it."""
    with get_engine().begin() as conn:
        conn.execute(sa.delete(target_tables).where(target_tables.c.table_name == table))
        if fields is not None:
            conn.execute(sa.insert(target_tables).values(table_name=table, **fields))


def add_weight_set(values, note=""):
    with get_engine().begin() as conn:
        return conn.execute(sa.insert(weight_sets).values(weights=json.dumps(values, sort_keys=True), note=note)).inserted_primary_key[0]


def set_weight_bench(set_id, status, bench):
    with get_engine().begin() as conn:
        conn.execute(sa.update(weight_sets).where(weight_sets.c.id == set_id).values(status=status, bench=json.dumps(bench)))


def weight_sets_all():
    """Every set, newest first: [{"id", "weights", "note", "status", "bench", "created_at", "applied_at"}]."""
    with get_engine().connect() as conn:
        rows = conn.execute(sa.select(weight_sets).order_by(weight_sets.c.id.desc())).mappings().all()
    return [{**dict(r), "weights": json.loads(r["weights"]), "bench": json.loads(r["bench"]) if r["bench"] else None,
             "created_at": str(r["created_at"] or ""), "applied_at": str(r["applied_at"] or "")} for r in rows]


def apply_weight_set(set_id):
    """Put a set in force (None: the defaults); returns its weights."""
    with get_engine().begin() as conn:
        if set_id is None:
            conn.execute(sa.delete(settings).where(settings.c.key == "weights"))
            return {}
        found = conn.execute(sa.select(weight_sets.c.weights).where(weight_sets.c.id == set_id)).scalar()
        if found is None:
            raise KeyError(set_id)
        conn.execute(sa.update(weight_sets).where(weight_sets.c.id == set_id).values(applied_at=sa.func.now()))
        conn.execute(sa.delete(settings).where(settings.c.key == "weights"))
        conn.execute(sa.insert(settings).values(key="weights", value=str(set_id)))
        return json.loads(found)


def weights_in_force():
    """(set id or None, its weights) of the set in force."""
    raw = setting("weights")
    if not raw:
        return None, {}
    with get_engine().connect() as conn:
        found = conn.execute(sa.select(weight_sets.c.weights).where(weight_sets.c.id == int(raw))).scalar()
    return (int(raw), json.loads(found)) if found else (None, {})


def setting(key, default=""):
    with get_engine().connect() as conn:
        value = conn.scalar(sa.select(settings.c.value).where(settings.c.key == key))
    return default if value is None else value


def set_setting(key, value):
    with get_engine().begin() as conn:
        conn.execute(sa.delete(settings).where(settings.c.key == key))
        conn.execute(sa.insert(settings).values(key=key, value=value))


# ---- drafts ------------------------------------------------------------------------------

def list_drafts(source_system=None):
    """[{"id", "source_system", "files", "size", "updated_at"}], newest first; of one source system, or all."""
    q = sa.select(drafts.c.id, drafts.c.source_system, drafts.c.files, sa.func.length(drafts.c.content), drafts.c.updated_at).order_by(drafts.c.id.desc())
    with get_engine().connect() as conn:
        return [{"id": i, "source_system": s, "files": json.loads(f), "size": int(n or 0), "updated_at": str(at)[:19]}
                for i, s, f, n, at in conn.execute(q if source_system is None else q.where(drafts.c.source_system == source_system)).tuples()]


def add_draft(source_system, files, content, state):
    with get_engine().begin() as conn:
        return conn.execute(sa.insert(drafts).values(source_system=source_system, files=json.dumps(files), content=content, state=state)).inserted_primary_key[0]


def get_draft(draft_id):
    """(source system, file names, zip of the files, state as JSON text), or None."""
    with get_engine().connect() as conn:
        row = conn.execute(sa.select(drafts.c.source_system, drafts.c.files, drafts.c.content, drafts.c.state).where(drafts.c.id == int(draft_id))).first()
    return None if row is None else (row[0], json.loads(row[1]), bytes(row[2]), row[3])


def set_draft_state(draft_id, state):
    with get_engine().begin() as conn:
        return conn.execute(sa.update(drafts).where(drafts.c.id == int(draft_id)).values(state=state, updated_at=sa.func.now())).rowcount


def delete_draft(draft_id):
    with get_engine().begin() as conn:
        return conn.execute(sa.delete(drafts).where(drafts.c.id == int(draft_id))).rowcount


# ---- source dictionaries ---------------------------------------------------------------

def dictionaries():
    """{object: (logical name, CSV text)} as an admin uploaded them."""
    with get_engine().connect() as conn:
        return {o: (n, c) for o, n, c in conn.execute(sa.select(source_dictionaries)).tuples()}


def set_dictionary(obj, name=None, content=None):
    """Keep an admin's dictionary for a source object; content=None removes it."""
    with get_engine().begin() as conn:
        conn.execute(sa.delete(source_dictionaries).where(source_dictionaries.c.object == obj))
        if content is not None:
            conn.execute(sa.insert(source_dictionaries).values(object=obj, name=name or "", content=content))


# ---- examples for the rule builder --------------------------------------------------------

def examples(table=None):
    """[{"id", "table", "instruction", "answer"}] an admin gave, oldest first; for one table or all."""
    q = sa.select(rule_examples).order_by(rule_examples.c.id)
    with get_engine().connect() as conn:
        return [{"id": i, "table": t, "instruction": said, "answer": json.loads(a)} for i, t, said, a in
                conn.execute(q if table is None else q.where(rule_examples.c.table_name == table)).tuples()]


def add_example(table, instruction, answer):
    with get_engine().begin() as conn:
        conn.execute(sa.insert(rule_examples).values(table_name=table, instruction=instruction, answer=json.dumps(answer)))


def delete_examples(ids):
    with get_engine().begin() as conn:
        return conn.execute(sa.delete(rule_examples).where(rule_examples.c.id.in_([int(i) for i in ids]))).rowcount


def families():
    """{table: [{"what", "columns"}]} as an admin confirmed them."""
    with get_engine().connect() as conn:
        return {t: json.loads(g) for t, g in conn.execute(sa.select(families_table)).tuples()}


def set_families(table, groups):
    with get_engine().begin() as conn:
        conn.execute(sa.delete(families_table).where(families_table.c.table_name == table))
        if groups:
            conn.execute(sa.insert(families_table).values(table_name=table, groups=json.dumps(groups)))


# ---- glossary ----------------------------------------------------------------------------

def glossary_edits():
    """{short: full} as changed by an admin; "" means the entry is switched off."""
    with get_engine().connect() as conn:
        return {short: full for short, full in conn.execute(sa.select(glossary.c.short, glossary.c.full)).tuples()}


def set_glossary_edit(short, full=None):
    """Record an admin's entry for a short form; full=None forgets the edit (back to what the file says)."""
    with get_engine().begin() as conn:
        conn.execute(sa.delete(glossary).where(glossary.c.short == short))
        if full is not None:
            conn.execute(sa.insert(glossary).values(short=short, full=full))


# ---- logical names -------------------------------------------------------------------------

def name_edits():
    """{(side, table, column): logical name} as changed by an admin; "" = no name."""
    t = logical_names
    with get_engine().connect() as conn:
        return {(side, table, column): name for side, table, column, name in conn.execute(sa.select(t.c.side, t.c.table_name, t.c.column_name, t.c.name))}


def set_name_edit(side, table, column, name=None):
    """Record an admin's logical name; name=None forgets the edit (back to what the files say)."""
    t = logical_names
    with get_engine().begin() as conn:
        conn.execute(sa.delete(t).where(t.c.side == side, t.c.table_name == table, t.c.column_name == column))
        if name is not None:
            conn.execute(sa.insert(t).values(side=side, table_name=table, column_name=column, name=name))
