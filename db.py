"""Mapping store. DATABASE_URL comes from the environment or .env, never from code."""
import hashlib
import os
from functools import cache

import pandas as pd
import sqlalchemy as sa
from dotenv import load_dotenv

import automap

load_dotenv()

LOG_COLS = ["id", "source_file", "source_column", "target", "status"]

metadata = sa.MetaData()
# the article's "copy of the data the user previously uploaded": the whole file, as uploaded
uploads = sa.Table(
    "uploads", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("filename", sa.Text, nullable=False),
    sa.Column("has_header", sa.Boolean, nullable=False),
    sa.Column("sha256", sa.Text, nullable=False, unique=True),  # the same file saved twice is kept once
    sa.Column("content", sa.LargeBinary, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
)
mappings = sa.Table(
    "column_mappings", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("source_file", sa.Text, nullable=False),
    sa.Column("source_column", sa.Text, nullable=False),
    sa.Column("target", sa.Text, nullable=False),
    sa.Column("status", sa.Text, nullable=False, server_default="pending"),
    sa.Column("upload_id", sa.ForeignKey("uploads.id")),  # the file this mapping was saved from
    sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    sa.UniqueConstraint("source_column", "target"),
    sa.CheckConstraint("status in ('pending', 'approved', 'rejected')"),
)


@cache
def get_engine():
    engine = sa.create_engine(os.environ["DATABASE_URL"])
    # ponytail: create_all for a single table; switch to Alembic (as in uc05) on the first schema change
    metadata.create_all(engine)
    return engine


def load_log():
    with get_engine().connect() as conn:
        return pd.read_sql(sa.select(*[mappings.c[c] for c in LOG_COLS]).order_by(mappings.c.id), conn)


def add_mappings(rows, upload=None):
    """rows: DataFrame with source_file, source_column, target.
    upload: (filename, raw bytes, has_header) of the file they were saved from; stored in full.
    A pair already stored keeps its row and status. Returns how many were new."""
    with get_engine().begin() as conn:
        seen = set(conn.execute(sa.select(mappings.c.source_column, mappings.c.target)).tuples())
        new = [r for r in rows[["source_file", "source_column", "target"]].to_dict("records")
               if (r["source_column"], r["target"]) not in seen]
        if not new:
            return 0
        upload_id = None
        if upload:
            filename, raw, has_header = upload
            digest = hashlib.sha256(raw).hexdigest()
            upload_id = conn.scalar(sa.select(uploads.c.id).where(uploads.c.sha256 == digest))
            if upload_id is None:
                upload_id = conn.execute(sa.insert(uploads).values(
                    filename=filename, has_header=has_header, sha256=digest, content=raw)).inserted_primary_key[0]
        conn.execute(sa.insert(mappings), [{**r, "upload_id": upload_id} for r in new])
    return len(new)


def set_status(changes):
    """changes: DataFrame with id, status."""
    if changes.empty:
        return
    stmt = sa.update(mappings).where(mappings.c.id == sa.bindparam("row_id")).values(status=sa.bindparam("new_status"))
    with get_engine().begin() as conn:
        conn.execute(stmt, [{"row_id": int(i), "new_status": s} for i, s in zip(changes.id, changes.status)])


def delete_mappings(ids):
    """Delete mappings for good, together with any stored upload that no remaining mapping came
    from. Returns (mappings deleted, uploads deleted)."""
    ids = [int(i) for i in ids]
    if not ids:
        return 0, 0
    with get_engine().begin() as conn:
        n = conn.execute(sa.delete(mappings).where(mappings.c.id.in_(ids))).rowcount
        still_used = sa.select(mappings.c.upload_id).where(mappings.c.upload_id.is_not(None))
        u = conn.execute(sa.delete(uploads).where(uploads.c.id.not_in(still_used))).rowcount
    return n, u


def approved_samples():
    """(source_column, target, values) for every approved mapping, read back from the stored
    uploads: what retraining learns from."""
    q = (sa.select(mappings.c.source_column, mappings.c.target, uploads.c.id, uploads.c.content, uploads.c.has_header)
         .join(uploads).where(mappings.c.status == "approved").order_by(mappings.c.id))
    files, out = {}, []
    with get_engine().connect() as conn:
        for column, target, upload_id, content, has_header in conn.execute(q).tuples():
            if upload_id not in files:
                files[upload_id] = automap.read_source(content, has_header)
            if column in files[upload_id]:
                out.append((column, target, list(automap._clean(files[upload_id][column]))))
    return out
