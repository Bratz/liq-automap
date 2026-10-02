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
from fastapi import Depends, FastAPI, Form, Header, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, TypeAdapter, ValidationError

import article_model
import automap
import codemap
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
        code_links, codes = automap.load_codes(TARGET_DIR)
    else:
        tables, datatypes = automap.synthetic(), automap.SYNTHETIC_DATATYPES
        code_links, codes = automap.SYNTHETIC_CODE_LINKS, automap.SYNTHETIC_CODES
    mappers = article_model.fit_tables(tables, datatypes, db.approved_samples(), code_links, codes)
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


def _read_csv(file):
    """(DataFrame, raw bytes) of an upload, refusing oversized, unreadable and empty files.
    The first row is taken as the column names."""
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD // 2**20} MB")
    try:
        src = automap.read_source(raw)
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


class ValuePair(BaseModel):
    source_column: str
    source_value: str
    target_value: str


class StatusUpdate(BaseModel):
    status: Literal["pending", "approved", "rejected"]  # "auto_approved" is only ever set on save


class Threshold(BaseModel):
    auto_approve: float | None  # None = never approve automatically


class BulkStatusUpdate(StatusUpdate):
    ids: list[int]


class Ids(BaseModel):
    ids: list[int]


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "tables": len(get_mappers()), "writes": ALLOW_WRITES, "admin": bool(ADMIN_PASSWORD)}


def _threshold(table, settings=None):
    """The confidence from which an unchanged suggestion for this table is approved on save;
    None = never. A table the admin has not set uses the measured default."""
    settings = db.thresholds() if settings is None else settings
    return settings.get(table, db.DEFAULT_THRESHOLD)


def _system(source_system):
    system = source_system.strip()
    if not system:
        raise HTTPException(422, "name the source system: suggestions and approvals are kept per source system")
    return system


@app.get("/api/v1/tables")
def tables():
    """The target tables a source file can be mapped to, with each table's columns and model accuracy."""
    settings = db.thresholds()
    return [{"table": t, "targets": m.targets, "auto_approve": _threshold(t, settings),
             "value_accuracy": {"column": round(m.name_model.accuracy, 3), "datatype": round(m.type_model.accuracy, 3)},
             # coded target columns and the code lists they use, for the code-value step
             "coded": m.code_of,
             "code_lists": {n: [{"value": v, "description": d} for v, d in entries.items()] for n, entries in m.codes.items()}}
            for t, m in get_mappers().items()]


def _parse(model, text, what):
    try:
        return TypeAdapter(list[model]).validate_json(text)
    except ValidationError:
        raise HTTPException(422, f"{what} is not valid")


def _checked_pairs(mapper, table, src, mappings):
    """The column mappings of a request, refused unless every one names a real source column and a
    column of the chosen target table."""
    pairs = _parse(Pair, mappings, "mappings")
    known = set(mapper.targets)
    bad = [p.target for p in pairs if p.target not in known] + [p.source_column for p in pairs if p.source_column not in src.columns]
    if bad:
        raise HTTPException(422, f"not a column of the source file or of target table {table}: {bad[:5]}")
    return pairs


def _checked_values(mapper, pairs, value_mappings):
    """The code-value choices of a request as [(source_column, code_name, source_value, target_value)],
    refused unless each belongs to a coded target column and names a code of its list."""
    target_of = {p.source_column: p.target for p in pairs}
    out = []
    for v in _parse(ValuePair, value_mappings, "value_mappings"):
        code_name = mapper.code_of.get(target_of.get(v.source_column))
        if code_name is None or v.target_value not in mapper.codes[code_name]:
            raise HTTPException(422, f"{v.source_column}: {v.target_value!r} is not a code of its target column's list")
        out.append((v.source_column, code_name, v.source_value.strip(), v.target_value))
    return out


@app.post("/api/v1/predict")
def predict(file: UploadFile, table: str, source_system: str):
    """Predict against the one target table the user chose, using what has been approved for this
    source system. Nothing is stored here; the file is stored only when the user saves."""
    mapper, system = get_mapper(table), _system(source_system)
    src, _ = _read_csv(file)
    return _records(automap.suggest(mapper, src, db.load_log(), system))


@app.post("/api/v1/value-suggestions")
def value_suggestions(file: UploadFile, table: str = Form(...), mappings: str = Form(...), source_system: str = Form("")):  # noqa: E501
    """For every source column mapped to a coded target column: its distinct values with the target
    code each one most likely means. Nothing is stored."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file)
    approved = db.approved_values(source_system.strip()) if source_system.strip() else {}
    out = []
    for p in _checked_pairs(mapper, table, src, mappings):
        code_name = mapper.code_of.get(p.target)
        if code_name is None:
            continue
        values = automap._clean(src[p.source_column])
        too_many = values.nunique() > codemap.MAX_DISTINCT  # not a coded column after all
        known = {codemap.norm(k): v for k, v in approved.get(code_name, {}).items()}
        out.append({"source_column": p.source_column, "target": p.target, "code_name": code_name,
                    "distinct": int(values.nunique()), "too_many": bool(too_many),
                    "values": [] if too_many else codemap.suggest_values(values, mapper.codes[code_name], known)})
    return out


@app.post("/api/v1/export")
def export(file: UploadFile, table: str = Form(...), mappings: str = Form(...), value_mappings: str = Form("[]")):
    """The uploaded file with target column names as headers and, in coded columns, each source
    value replaced by the target code chosen for it. A value with no chosen code is left as it is.
    Nothing is stored."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file)
    pairs = _checked_pairs(mapper, table, src, mappings)
    translate = {}
    for column, _, source_value, target_value in _checked_values(mapper, pairs, value_mappings):
        translate.setdefault(column, {})[source_value] = target_value
    out = src.copy()
    for column, lookup in translate.items():
        stripped = out[column].str.strip()
        out[column] = stripped.map(lookup).where(stripped.isin(list(lookup)), out[column])
    out = out.rename(columns={p.source_column: p.target.split(".", 1)[1] for p in pairs})
    return Response(out.to_csv(index=False), media_type="text/csv")


@app.post("/api/v1/mappings")
def save_mappings(file: UploadFile, table: str = Form(...), mappings: str = Form(...),
                  source_system: str = Form(""), value_mappings: str = Form("[]")):
    """The user's confirmed column mappings, stored with the uploaded file, and their code-value
    choices, stored as pending crosswalks. A column mapping the user left as suggested, at or above
    the table's threshold, is approved on the spot (and listed for the admin as auto-approved);
    everything else waits for the admin. The suggestions are recomputed here, so what counts as
    "left as suggested" does not depend on what the page sends."""
    if not ALLOW_WRITES:
        raise HTTPException(403, "saving is switched off on this deployment (LIQ_API_ALLOW_WRITES)")
    mapper, system = get_mapper(table), _system(source_system)
    src, raw = _read_csv(file)
    pairs = _checked_pairs(mapper, table, src, mappings)
    values = _checked_values(mapper, pairs, value_mappings)
    counts = {"added": 0, "auto_approved": 0, "pending": 0, "values_added": 0}
    if pairs:
        suggested = automap.suggest(mapper, src, db.load_log(), system).set_index("source_column")
        threshold = _threshold(table)
        filename = file.filename or "upload.csv"
        rows = []
        for p in pairs:
            s = suggested.loc[p.source_column]
            unchanged = s.target == p.target
            auto = unchanged and threshold is not None and s.confidence >= threshold and s.basis not in automap.ONE_SIDED
            rows.append({"source_system": system, "source_file": filename, "source_column": p.source_column, "target": p.target,
                         "status": "auto_approved" if auto else "pending", "confidence": s.confidence if unchanged else None})
        new = db.add_mappings(pd.DataFrame(rows), upload=(filename, raw))
        counts.update(added=len(new), auto_approved=int((new.status == "auto_approved").sum()), pending=int((new.status == "pending").sum()))
    if values:
        rows = pd.DataFrame([(system, name, sv, tv) for _, name, sv, tv in values],
                            columns=["source_system", "code_name", "source_value", "target_value"])
        counts["values_added"] = db.add_value_mappings(rows)
    return counts


@app.post("/api/v1/login")
def login(req: Login):
    if not ADMIN_PASSWORD or not hmac.compare_digest(req.password.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "wrong password" if ADMIN_PASSWORD else "admin sign-in is not configured")
    expires = int(time.time()) + TOKEN_TTL
    return {"token": f"{expires}.{_sign(expires)}"}


@app.get("/api/v1/mappings", dependencies=[Depends(require_admin)])
def list_mappings():
    return _records(db.load_log())


@app.post("/api/v1/mappings/status", dependencies=[Depends(require_admin)])
def set_status_bulk(req: BulkStatusUpdate):
    """The same decision for many mappings, in one transaction."""
    db.set_status(req.ids, req.status)
    return {"updated": len(req.ids), "status": req.status}


@app.post("/api/v1/mappings/delete", dependencies=[Depends(require_admin)])
def delete_mappings(req: Ids):
    """Permanent. A stored upload goes too once none of its mappings are left. An approved mapping
    that was already trained on stays in the model until the next retrain."""
    deleted, uploads = db.delete_mappings(req.ids)
    return {"deleted": deleted, "uploads_deleted": uploads}


@app.put("/api/v1/settings/{table}", dependencies=[Depends(require_admin)])
def set_threshold(table: str, req: Threshold):
    """The auto-approval threshold of one target table."""
    get_mapper(table)
    if req.auto_approve is not None and not 0 <= req.auto_approve <= 1:
        raise HTTPException(422, "the threshold is a confidence between 0 and 1")
    db.set_threshold(table, req.auto_approve)
    return {"table": table, "auto_approve": req.auto_approve}


@app.get("/api/v1/value-mappings", dependencies=[Depends(require_admin)])
def list_value_mappings():
    return _records(db.load_value_log())


@app.post("/api/v1/value-mappings/status", dependencies=[Depends(require_admin)])
def set_value_status(req: BulkStatusUpdate):
    db.set_value_status(req.ids, req.status)
    return {"updated": len(req.ids), "status": req.status}


@app.post("/api/v1/value-mappings/delete", dependencies=[Depends(require_admin)])
def delete_value_mappings(req: Ids):
    return {"deleted": db.delete_value_mappings(req.ids)}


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
