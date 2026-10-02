"""Mapping store. DATABASE_URL comes from the environment or .env, never from code."""
import hashlib
import json
import os
from functools import cache

import pandas as pd
import sqlalchemy as sa
from dotenv import load_dotenv

import automap
import rules

load_dotenv()

LIVE = ("approved", "auto_approved")  # statuses that take effect: used as rules and in retraining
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
LOG_COLS = ["id", "source_system", "source_file", "target", "rule", "sources", "params", "source_column", "status", "confidence"]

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
VALUE_COLS = ["id", "source_system", "code_name", "source_value", "target_value", "status"]

# per target table: the confidence from which an unchanged suggestion is approved on save (NULL = never)
table_settings = sa.Table(
    "table_settings", metadata,
    sa.Column("table_name", sa.Text, primary_key=True),
    sa.Column("auto_approve", sa.Float),
)


@cache
def get_engine():
    engine = sa.create_engine(os.environ["DATABASE_URL"])
    metadata.create_all(engine)  # creates missing tables only; see the note on `mappings`
    return engine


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
    return log[LOG_COLS]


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
        upload_id = None
        if upload:
            filename, raw = upload
            digest = hashlib.sha256(raw).hexdigest()
            upload_id = conn.scalar(sa.select(uploads.c.id).where(uploads.c.sha256 == digest))
            if upload_id is None:
                upload_id = conn.execute(sa.insert(uploads).values(
                    filename=filename, has_header=True, sha256=digest, content=raw)).inserted_primary_key[0]
        conn.execute(sa.insert(mappings), [
            {"source_system": r.source_system, "source_file": r.source_file, "target": r.target, "rule": r.rule,
             "sources": r.sources, "params": r.params, "status": r.status,
             "confidence": None if pd.isna(r.confidence) else float(r.confidence), "upload_id": upload_id}
            for r in new.itertuples()])
    return new


def set_status(ids, status):
    if ids:
        with get_engine().begin() as conn:
            conn.execute(sa.update(mappings).where(mappings.c.id.in_([int(i) for i in ids])).values(status=status))


def delete_mappings(ids):
    """Delete mappings for good, together with any stored upload that none of the remaining
    mappings came from. Returns (mappings deleted, uploads deleted)."""
    ids = [int(i) for i in ids]
    if not ids:
        return 0, 0
    with get_engine().begin() as conn:
        files = set(conn.execute(sa.select(mappings.c.upload_id).where(mappings.c.id.in_(ids), mappings.c.upload_id.is_not(None))).scalars())
        n = conn.execute(sa.delete(mappings).where(mappings.c.id.in_(ids))).rowcount
        still_used = set(conn.execute(sa.select(mappings.c.upload_id).where(mappings.c.upload_id.in_(files))).scalars())
        orphans = files - still_used
        u = conn.execute(sa.delete(uploads).where(uploads.c.id.in_(orphans))).rowcount if orphans else 0
    return n, u


def approved_samples():
    """(source header, target, values) for every mapping in effect, produced by applying its rule
    to the stored upload: what retraining learns from. The header is given only for a plain copy."""
    q = (sa.select(mappings.c.rule, mappings.c.sources, mappings.c.params, mappings.c.target, uploads.c.id, uploads.c.content)
         .join(uploads).where(mappings.c.status.in_(LIVE)).order_by(mappings.c.id))
    files, out = {}, []
    with get_engine().connect() as conn:
        for rule, sources, params, target, upload_id, content in conn.execute(q).tuples():
            sources = json.loads(sources)
            if upload_id not in files:
                files[upload_id] = automap.read_source(content)
            src = files[upload_id]
            if sources and all(c in src for c in sources):  # a constant reads no column and teaches nothing
                values, _ = rules.apply(rule, [src[c] for c in sources], json.loads(params))
                out.append((sources[0] if rule == "copy" else "", target, list(automap._clean(values))))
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
        return pd.read_sql(sa.select(*[value_mappings.c[c] for c in VALUE_COLS]).order_by(value_mappings.c.id), conn)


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
