"""HTTP API over article_model + db, for the page in web/.

  uvicorn api.main:app --port 8070      (from the repo root; also serves a built web/dist at http://localhost:8070)
"""
import hmac
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Form, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, TypeAdapter, ValidationError

import article_model
import automap
import db

TARGET_DIR = os.environ.get("LIQ_TARGET_DIR", "target")
MODEL_DIR = os.environ.get("LIQ_MODEL_DIR", "model")
# Off switch: users save mappings without signing in (as in the article), and a save stores the
# whole uploaded file. A public deployment must not accept that from anyone. Off unless set to 1.
ALLOW_WRITES = os.environ.get("LIQ_API_ALLOW_WRITES", "0") == "1"
# The admin signs in with this to review mappings and retrain. Empty = admin sign-in is disabled.
# ponytail: one shared password and no attempt limiting; use a long random one, and put real
# accounts in front before more than one admin needs access.
ADMIN_PASSWORD = os.environ.get("LIQ_ADMIN_PASSWORD", "")
TOKEN_TTL = 8 * 3600
MAX_UPLOAD = 5 * 1024 * 1024  # bytes; prediction samples each column, and a saved file is stored whole

_mappers = None  # {target table: its ArticleMapper}
_lock = threading.Lock()


def _train():
    """One model per target table. Tables come from LIQ_TARGET_DIR (one CSV per table, declared types
    in datatypes.csv), or the synthetic demo schema if it has none; the approved columns of the
    stored uploads are added to the table they were approved for."""
    tables = automap.load_tables(TARGET_DIR)
    if tables:
        datatypes = automap.load_datatypes(TARGET_DIR, tables)
    else:
        tables, datatypes = automap.synthetic(), automap.SYNTHETIC_DATATYPES
    mappers = article_model.fit_tables(tables, datatypes, db.approved_samples())
    article_model.save_tables(mappers, MODEL_DIR)
    return mappers


def get_mappers():
    """The saved models if there are any, else train and save. Saved models are NOT refreshed when
    the target data changes: retrain from the Admin page or delete LIQ_MODEL_DIR."""
    global _mappers
    with _lock:
        if _mappers is None:
            _mappers = article_model.load_tables(MODEL_DIR) or _train()
        return _mappers


def get_mapper(table):
    mappers = get_mappers()
    if table not in mappers:
        raise HTTPException(404, f"unknown target table: {table}")
    return mappers[table]


@asynccontextmanager
async def lifespan(_app):
    get_mappers()  # train or load before the first request, so health means "ready"
    yield


app = FastAPI(title="LIQ column automapper", lifespan=lifespan)


def _records(df):
    return json.loads(df.to_json(orient="records"))


def _read_csv(file, header):
    """(DataFrame, raw bytes) of an upload, refusing oversized, unreadable and empty files."""
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD // 2**20} MB")
    try:
        src = automap.read_source(raw, header)
    except Exception:
        raise HTTPException(400, "could not read the file as CSV")
    if src.empty:
        raise HTTPException(400, "the file has no data rows")
    return src, raw


def _sign(expires):
    return hmac.new(ADMIN_PASSWORD.encode(), str(expires).encode(), "sha256").hexdigest()


def require_admin(authorization: str = Header("")):
    expires, _, signature = authorization.removeprefix("Bearer ").partition(".")
    if not (ADMIN_PASSWORD and expires.isdigit() and int(expires) > time.time()
            and hmac.compare_digest(signature, _sign(expires))):
        raise HTTPException(401, "admin sign-in required")


class Login(BaseModel):
    password: str


class Pair(BaseModel):
    source_column: str
    target: str


class StatusUpdate(BaseModel):
    status: Literal["pending", "approved", "rejected"]


class BulkStatusUpdate(StatusUpdate):
    ids: list[int]


class Ids(BaseModel):
    ids: list[int]


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "tables": len(get_mappers()), "writes": ALLOW_WRITES, "admin": bool(ADMIN_PASSWORD)}


@app.get("/api/v1/tables")
def tables():
    """The target tables a source file can be mapped to, with each table's columns and model accuracy."""
    return [{"table": t, "targets": m.targets,
             "value_accuracy": {"column": round(m.name_model.accuracy, 3), "datatype": round(m.type_model.accuracy, 3)}}
            for t, m in get_mappers().items()]


@app.post("/api/v1/predict")
def predict(file: UploadFile, table: str, header: bool = True):
    """Predict against the one target table the user chose. Nothing is stored here; the file is
    stored only when the user saves."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file, header)
    return _records(automap.suggest(mapper, src, db.load_log(), use_headers=header))


@app.post("/api/v1/mappings")
def save_mappings(file: UploadFile, table: str = Form(...), mappings: str = Form(...), header: bool = Form(True)):
    """The user's confirmed mappings, stored as pending together with the uploaded file."""
    if not ALLOW_WRITES:
        raise HTTPException(403, "saving is switched off on this deployment (LIQ_API_ALLOW_WRITES)")
    known = set(get_mapper(table).targets)
    try:
        pairs = TypeAdapter(list[Pair]).validate_json(mappings)
    except ValidationError:
        raise HTTPException(422, "mappings must be a JSON list of {source_column, target}")
    src, raw = _read_csv(file, header)
    bad = [p.target for p in pairs if p.target not in known] + [p.source_column for p in pairs if p.source_column not in src.columns]
    if bad:
        raise HTTPException(422, f"not a column of the source file or of target table {table}: {bad[:5]}")
    if not pairs:
        return {"added": 0}
    filename = file.filename or "upload.csv"
    rows = pd.DataFrame([p.model_dump() for p in pairs]).assign(source_file=filename)
    return {"added": db.add_mappings(rows, upload=(filename, raw, header))}


@app.post("/api/v1/login")
def login(req: Login):
    if not ADMIN_PASSWORD or not hmac.compare_digest(req.password.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "wrong password" if ADMIN_PASSWORD else "admin sign-in is not configured")
    expires = int(time.time()) + TOKEN_TTL
    return {"token": f"{expires}.{_sign(expires)}"}


@app.get("/api/v1/mappings", dependencies=[Depends(require_admin)])
def list_mappings():
    return _records(db.load_log())


@app.patch("/api/v1/mappings/{mapping_id}", dependencies=[Depends(require_admin)])
def set_status(mapping_id: int, req: StatusUpdate):
    db.set_status(pd.DataFrame({"id": [mapping_id], "status": [req.status]}))
    return {"id": mapping_id, "status": req.status}


@app.post("/api/v1/mappings/status", dependencies=[Depends(require_admin)])
def set_status_bulk(req: BulkStatusUpdate):
    """The same decision for many mappings, in one transaction."""
    db.set_status(pd.DataFrame({"id": req.ids, "status": req.status}))
    return {"updated": len(req.ids), "status": req.status}


@app.post("/api/v1/mappings/delete", dependencies=[Depends(require_admin)])
def delete_mappings(req: Ids):
    """Permanent. A stored upload goes too once none of its mappings are left. An approved mapping
    that was already trained on stays in the model until the next retrain."""
    deleted, uploads = db.delete_mappings(req.ids)
    return {"deleted": deleted, "uploads_deleted": uploads}


@app.post("/api/v1/train", dependencies=[Depends(require_admin)])
def train():
    """Retrain every table's model on its target data plus the approved columns of the stored
    uploads, then swap them in."""
    global _mappers
    mappers = _train()
    with _lock:
        _mappers = mappers
    return tables()


# Local convenience only: serves the built page if `npm run build` has been run in web/.
# The image does not contain web/ (Vercel serves it), so this is skipped there.
if Path("web/dist").is_dir():
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")
