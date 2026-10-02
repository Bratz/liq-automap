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
import planner
import rules
import sqlgen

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
        mandatory = automap.load_mandatory(TARGET_DIR)
    else:
        tables, datatypes = automap.synthetic(), automap.SYNTHETIC_DATATYPES
        code_links, codes, mandatory = automap.SYNTHETIC_CODE_LINKS, automap.SYNTHETIC_CODES, automap.SYNTHETIC_MANDATORY
    mappers = article_model.fit_tables(tables, datatypes, db.approved_samples(), code_links, codes, mandatory)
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


class Assignment(BaseModel):
    """How one target column is filled: a rule over one or more source columns."""
    target: str
    rule: str = "copy"
    sources: list[str] = []  # empty only for a constant
    params: dict[str, str | int | float] = {}


class ValuePair(BaseModel):
    target: str        # the coded target column
    source_value: str  # a value the rule produces for it
    target_value: str  # the code it stands for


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


@app.get("/api/v1/rules")
def rule_catalogue():
    """The rules a target column can be filled by, for the page to build its editor from."""
    return {"rules": [{"rule": r, "family": family, "sources": n, "params": params} for r, (family, n, params) in rules.RULES.items()],
            "date_formats": list(rules.DATE_FORMATS), "number_styles": list(rules.NUMBER_STYLES)}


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
             "mandatory": m.mandatory,  # the target columns that must be filled before saving
             # coded target columns and the code lists they use, for the code-value step
             "coded": m.code_of,
             "code_lists": {n: [{"value": v, "description": d} for v, d in entries.items()] for n, entries in m.codes.items()}}
            for t, m in get_mappers().items()]


def _parse(model, text, what):
    try:
        return TypeAdapter(list[model]).validate_json(text)
    except ValidationError:
        raise HTTPException(422, f"{what} is not valid")


def _checked_assignments(mapper, table, src, text):
    """The assignments of a request as dicts, refused unless each fills a column of the chosen
    table once, by a known rule, from columns the file has."""
    out, seen = [], set()
    for a in _parse(Assignment, text, "assignments"):
        problem = None
        if a.target not in mapper.targets:
            problem = f"is not a column of target table {table}"
        elif a.target in seen:
            problem = "is filled more than once"
        elif a.rule not in rules.RULES:
            problem = f"has an unknown rule {a.rule!r}"
        elif any(c not in src.columns for c in a.sources):
            problem = "reads a column the source file does not have"
        elif rules.RULES[a.rule][1] == 0 and a.sources:
            problem = "is a constant, which reads no source column"
        elif rules.RULES[a.rule][1] == 1 and len(a.sources) != 1:
            problem = f"uses {a.rule}, which reads exactly one source column"
        elif rules.RULES[a.rule][1] is None and not a.sources:
            problem = "joins no columns"
        elif a.rule == "constant" and str(a.params.get("value", "")).strip() == "":
            problem = "is a constant with no value"
        if problem is None:
            try:
                planner.apply(a.model_dump(), src.head(5))
            except (ValueError, TypeError) as e:
                problem = f"has parameters {a.rule} cannot use ({e})"
        if problem:
            raise HTTPException(422, f"{a.target} {problem}")
        seen.add(a.target)
        out.append(a.model_dump())
    return out


def _checked_values(mapper, assignments, value_mappings):
    """The code-value choices of a request as [(target, code_name, source_value, target_value)],
    refused unless each belongs to a coded target column that is being filled and names a code of its list."""
    filled = {a["target"] for a in assignments}
    out = []
    for v in _parse(ValuePair, value_mappings, "value_mappings"):
        code_name = mapper.code_of.get(v.target) if v.target in filled else None
        if code_name is None or v.target_value not in mapper.codes[code_name]:
            raise HTTPException(422, f"{v.target}: {v.target_value!r} is not a code of its list")
        out.append((v.target, code_name, v.source_value.strip(), v.target_value))
    return out


def _unused(src, assignments):
    used = {c for a in assignments for c in a["sources"]}
    return [c for c in src.columns if c not in used]


@app.post("/api/v1/plan")
def plan(file: UploadFile, table: str, source_system: str):
    """For each column of the chosen target table: the source column(s) and rule suggested to fill
    it, using what has been approved for this source system. Nothing is stored here."""
    mapper, system = get_mapper(table), _system(source_system)
    src, _ = _read_csv(file)
    out = planner.plan(mapper, src, db.load_log(), system)
    out["sources"] = [{"name": c, "sample": ", ".join(automap._clean(src[c]).head(3))} for c in src.columns]
    return out


@app.post("/api/v1/preview")
def preview(file: UploadFile, table: str = Form(...), assignments: str = Form(...)):
    """What the given assignments produce on this file: a few outputs each, and the rows the rule
    did not fit. Called as the reviewer edits; nothing is stored."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file)
    return [{"target": a["target"], **planner.describe(a, src)} for a in _checked_assignments(mapper, table, src, assignments)]


@app.post("/api/v1/value-suggestions")
def value_suggestions(file: UploadFile, table: str = Form(...), assignments: str = Form(...), source_system: str = Form("")):
    """For every coded target column being filled: the distinct values its rule produces, with the
    target code each one most likely means. Nothing is stored."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file)
    approved = db.approved_values(source_system.strip()) if source_system.strip() else {}
    out = []
    for a in _checked_assignments(mapper, table, src, assignments):
        code_name = mapper.code_of.get(a["target"])
        if code_name is None:
            continue
        values = automap._clean(planner.apply(a, src)[0])
        too_many = values.nunique() > codemap.MAX_DISTINCT  # not a coded column after all
        known = {codemap.norm(k): v for k, v in approved.get(code_name, {}).items()}
        out.append({"target": a["target"], "sources": a["sources"], "code_name": code_name,
                    "distinct": int(values.nunique()), "too_many": bool(too_many),
                    "values": [] if too_many else codemap.suggest_values(values, mapper.codes[code_name], known)})
    return out


@app.post("/api/v1/export")
def export(file: UploadFile, table: str = Form(...), assignments: str = Form(...), value_mappings: str = Form("[]")):
    """The file in the target's shape: one column per filled target column, in the target's order,
    each produced by its rule; in coded columns each value is replaced by the code chosen for it
    (a value with no chosen code is left as it is). Nothing is stored."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file)
    chosen = _checked_assignments(mapper, table, src, assignments)
    translate = {}
    for target, _, source_value, target_value in _checked_values(mapper, chosen, value_mappings):
        translate.setdefault(target, {})[source_value] = target_value
    out = {}
    for a in sorted(chosen, key=lambda a: mapper.targets.index(a["target"])):
        column = planner.apply(a, src)[0]
        lookup = translate.get(a["target"])
        if lookup:
            stripped = column.str.strip()
            column = stripped.map(lookup).where(stripped.isin(list(lookup)), column)
        out[a["target"].split(".", 1)[1]] = column
    return Response(pd.DataFrame(out).to_csv(index=False), media_type="text/csv")


@app.post("/api/v1/sql")
def sql(file: UploadFile, table: str = Form(...), assignments: str = Form(...), staging_table: str = Form(...),
        value_mappings: str = Form("[]"), source_system: str = Form("")):
    """The mapping as one INSERT ... SELECT in generic ANSI SQL, for the ETL team to review and adapt.
    It reads from the named staging table, which is expected to hold the file as loaded. Nothing is
    stored, and the statement is never run here."""
    mapper = get_mapper(table)
    src, _ = _read_csv(file)
    chosen = sorted(_checked_assignments(mapper, table, src, assignments), key=lambda a: mapper.targets.index(a["target"]))
    translate = {}
    for target, _, source_value, target_value in _checked_values(mapper, chosen, value_mappings):
        translate.setdefault(target, {})[source_value] = target_value
    filled = {a["target"] for a in chosen}
    heading = [f"Source system: {source_system.strip() or '(not given)'}   Source file: {file.filename or 'upload.csv'}   Target table: {table}"]
    for a in chosen:  # what a reviewer of the SQL should know about the data it was built from
        misfits = planner.describe(a, src)["misfits"]
        if misfits["count"]:
            heading.append(f"{a['target'].split('.', 1)[1]}: {misfits['count']} of {misfits['rows']} rows in the file did not fit its rule,"
                           f" e.g. {', '.join(repr(e) for e in misfits['examples'])}")
        code_name = mapper.code_of.get(a["target"])
        if code_name:  # a value that is neither translated nor already a code will not survive the cast
            values = automap._clean(planner.apply(a, src)[0])
            loose = sorted(set(values) - set(translate.get(a["target"], {})) - set(mapper.codes[code_name]))
            if loose:
                heading.append(f"{a['target'].split('.', 1)[1]}: uses code list {code_name}, and {len(loose)} values in the file have no target code"
                               f" (e.g. {', '.join(repr(v) for v in loose[:3])}). Map them in the app, or the cast will fail on them.")
    heading += [f"Not filled (mandatory): {t.split('.', 1)[1]}" for t in mapper.mandatory if t not in filled]
    unused = _unused(src, chosen)
    if unused:
        heading.append(f"Source columns not used: {', '.join(unused)}")
    try:
        text = sqlgen.statement(table, chosen, mapper.datatypes, staging_table, translate, heading)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return Response(text, media_type="text/plain; charset=utf-8")


@app.post("/api/v1/mappings")
def save_mappings(file: UploadFile, table: str = Form(...), assignments: str = Form(...),
                  source_system: str = Form(""), value_mappings: str = Form("[]")):
    """The reviewer's assignments, stored with the uploaded file, and their code-value choices,
    stored as pending crosswalks. An assignment left exactly as suggested, at or above the table's
    threshold and backed by both header and values, is approved on the spot (and listed for the
    admin as auto-approved); everything else waits for the admin. The plan is recomputed here, so
    what counts as "left as suggested" does not depend on what the page sends."""
    if not ALLOW_WRITES:
        raise HTTPException(403, "saving is switched off on this deployment (LIQ_API_ALLOW_WRITES)")
    mapper, system = get_mapper(table), _system(source_system)
    src, raw = _read_csv(file)
    chosen = _checked_assignments(mapper, table, src, assignments)
    values = _checked_values(mapper, chosen, value_mappings)
    unused = _unused(src, chosen)
    if unused:
        raise HTTPException(422, f"every source column must be used somewhere; not used: {', '.join(unused[:8])}")
    filled = {a["target"] for a in chosen}
    empty = [t for t in mapper.mandatory if t not in filled]
    if empty:
        raise HTTPException(422, f"mandatory target columns are not filled: {', '.join(t.split('.', 1)[1] for t in empty[:8])}")
    counts = {"added": 0, "auto_approved": 0, "pending": 0, "values_added": 0}
    if chosen:
        suggested = {planner.key(a): a for a in planner.plan(mapper, src, db.load_log(), system)["assignments"]}
        threshold = _threshold(table)
        filename = file.filename or "upload.csv"
        rows = []
        for a in chosen:
            s = suggested.get(planner.key(a))  # None: the reviewer changed something
            auto = s is not None and threshold is not None and s["confidence"] >= threshold and s["basis"] not in automap.ONE_SIDED
            rows.append({"source_system": system, "source_file": filename, "target": a["target"], "rule": a["rule"],
                         "sources": a["sources"], "params": a["params"],
                         "status": "auto_approved" if auto else "pending", "confidence": s["confidence"] if s else None})
        new = db.add_mappings(pd.DataFrame(rows), upload=(filename, raw))
        counts.update(added=len(new), auto_approved=int((new.status == "auto_approved").sum()), pending=int((new.status == "pending").sum()))
    if values:
        rows = pd.DataFrame([(system, name, sv, tv) for _, name, sv, tv in values],
                            columns=["source_system", "code_name", "source_value", "target_value"])
        counts["values_added"] = db.add_value_mappings(rows)
    return counts


@app.get("/api/v1/source-systems")
def source_systems():
    """Every source system that has saved mappings, with how many, for the read-only lookup.
    Open to anyone who can reach the site, like the rest of the mapping screen."""
    counts = {}
    for system in db.load_log().source_system:
        counts[system] = counts.get(system, {"source_system": system, "mappings": 0, "code_values": 0})
        counts[system]["mappings"] += 1
    for system in db.load_value_log().source_system:
        counts[system] = counts.get(system, {"source_system": system, "mappings": 0, "code_values": 0})
        counts[system]["code_values"] += 1
    return sorted(counts.values(), key=lambda c: c["source_system"].lower())


@app.get("/api/v1/saved")
def saved(source_system: str):
    """What has been saved for one source system and where each stands. Read-only: no ids, nothing
    here can be used to change a mapping."""
    system = _system(source_system)
    log, values = db.load_log(), db.load_value_log()
    cols = ["target", "rule", "sources", "params", "status", "confidence", "source_file"]
    return {"source_system": system,
            "mappings": _records(log[log.source_system == system][cols]),
            "code_values": _records(values[values.source_system == system][["code_name", "source_value", "target_value", "status"]])}


@app.post("/api/v1/login")
def login(req: Login):
    if not ADMIN_PASSWORD or not hmac.compare_digest(req.password.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "wrong password" if ADMIN_PASSWORD else "admin sign-in is not configured")
    expires = int(time.time()) + TOKEN_TTL
    return {"token": f"{expires}.{_sign(expires)}"}


@app.get("/api/v1/mappings", dependencies=[Depends(require_admin)])
def list_mappings():
    return _records(db.load_log())  # sources is a list and params an object in each record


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
