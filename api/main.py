"""HTTP API over article_model + db, for the page in web/.

  uvicorn api.main:app --port 8070      (from the repo root; also serves a built web/dist at http://localhost:8070)
"""
import hashlib
import hmac
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, TypeAdapter, ValidationError

import article_model
import automap
import charcnn
import codemap
import db
import describe
import copybook
import documents
import joins
import memory
import weights
import names
import planner
import rules
import sqlgen
import structure

TARGET_DIR = os.environ.get("LIQ_TARGET_DIR", "target")
MODEL_DIR = os.environ.get("LIQ_MODEL_DIR", "model")
EXTRA_TARGETS = "targets"  # every folder in here is one more target (same layout as LIQ_TARGET_DIR), beside the main one
# Off switch: users save mappings without signing in (as in the article), and a save stores the
# whole uploaded file. A public deployment must not accept that from anyone. Off unless set to 1.
ALLOW_WRITES = os.environ.get("LIQ_API_ALLOW_WRITES", "0") == "1"
# The admin signs in with this to review mappings and retrain. Empty = admin sign-in is disabled.
# ponytail: one shared password and no attempt limiting; use a long random one, and put real
# accounts in front before more than one admin needs access.
ADMIN_PASSWORD = os.environ.get("LIQ_ADMIN_PASSWORD", "")
TOKEN_TTL = 8 * 3600
log = logging.getLogger("uvicorn.error")  # shows in `docker compose logs liq-api`
MAX_FILES = 6                 # of one upload: the main file and what is looked up from it
MAX_UPLOAD = 5 * 1024 * 1024  # bytes; prediction samples each column, and a saved file is stored whole

_mappers = None  # {target table: its ArticleMapper}
_sources = None  # {source object: {"name", "names": {column: logical name}, "key", "mandatory"}}, as of the last training
_lock = threading.Lock()


UPLOADED = Path(tempfile.gettempdir()) / "liq-uploaded-targets"


_writing = threading.Lock()


def _extra_dirs():
    """Every target folder beside the main one: those under targets/, and the tables an admin uploaded, written
    out as folders of the same layout (one per table, under a name that changes with their content)."""
    found = db.targets()
    mark = hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()[:16]
    out = []
    with _writing:  # one request at a time: two that came together both found no folder, and one failed or read a folder half written
        for table, t in found.items():
            d = UPLOADED / mark / table
            if not d.exists():
                d.mkdir(parents=True)
                files = {f"{table}.csv": t["data"], automap.DATATYPES_FILE: t["dictionary"], automap.CODES_FILE: t["codes"], f"{table}.txt": t["spec"],
                         automap.TABLES_FILE: pd.DataFrame({"table": [table], "name": [t["name"]]}).to_csv(index=False) if t["name"] else ""}
                for name, text in files.items():
                    if text:
                        (d / name).write_text(text, encoding="utf-8", newline="\n")
            out.append(d)
    return [*sorted(p for p in Path(EXTRA_TARGETS).glob("*") if p.is_dir()), *out]


def _train():
    """One model per target table. Tables come from LIQ_TARGET_DIR (one CSV per table, declared types
    in datatypes.csv), or the synthetic demo schema if it has none and an admin has not switched it
    off; the approved columns of the stored uploads are added to the table they were approved for.
    The folders under targets/ and the tables an admin uploaded add their tables to either."""
    def folder(d):
        tables = automap.load_tables(d)
        return [tables, automap.load_datatypes(d, tables), *automap.load_codes(d), automap.load_mandatory(d), automap.load_keys(d),
                automap.load_names(d), automap.load_spec(d), automap.load_documents(d)] if tables else None
    demo = [automap.synthetic(), automap.SYNTHETIC_DATATYPES, automap.SYNTHETIC_CODE_LINKS, automap.SYNTHETIC_CODES,
            automap.SYNTHETIC_MANDATORY, automap.SYNTHETIC_KEYS, {}, {}, {}]
    if db.setting("demo_schema", "on") != "on":
        demo = [{}, {}, {}, {}, [], [], {}, {}, {}]
    tables, datatypes, code_links, codes, mandatory, keys, names, spec, documents = [type(part)(part) for part in folder(TARGET_DIR) or demo]  # copies: merged into below
    for extra in _extra_dirs():
        part = folder(extra)
        if not part:
            continue
        mine = lambda k: str(k).split(".", 1)[0] in part[0]  # a table defined again replaces it whole: nothing of the earlier one stays
        for into in (datatypes, code_links, names, spec, documents):
            for k in [k for k in into if mine(k)]:
                del into[k]
        mandatory[:], keys[:] = [k for k in mandatory if not mine(k)], [k for k in keys if not mine(k)]
        for into, add in zip((tables, datatypes, code_links, codes, mandatory, keys, names, spec, documents), part):
            if into is codes:  # a code list kept by several tables (d_AddrTyp in ADDRESS and CONTACT): its values together
                for name, values in add.items():
                    into[name] = {**into.get(name, {}), **values}
            else:
                into.update(add) if isinstance(into, dict) else into.extend(add)
    field_names, table_names = _target_names()
    article_model.VALUE_MODEL = db.setting("value_model", "linear")  # the admin's choice; without PyTorch the linear model is trained all the same
    mappers = article_model.fit_tables(tables, datatypes, db.approved_samples(), code_links, codes, mandatory, keys, field_names, table_names, db.families(), spec, documents)
    # which training this is: when, and a mark of the glossary and the names it was trained with
    told = json.dumps([sorted(automap._glossary.items()), sorted(field_names.items()), sorted(table_names.items())])
    run = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{hashlib.sha256(told.encode()).hexdigest()[:8]}"
    told = {"families": db.families(), "approved": db.approved_ids(), "value_model": db.setting("value_model", "linear")}  # what else it was given: _waiting compares
    for m in mappers.values():
        m.run, m.told = run, told
    article_model.save_tables(mappers, MODEL_DIR)
    return mappers


def _target_names():
    """({"table.column": logical name}, {table: logical name}): what the target folders say, with the admin's edits on top."""
    fields, tables = {}, {}
    for d in [TARGET_DIR, *_extra_dirs()]:
        if (Path(d) / automap.DATATYPES_FILE).exists():
            again = set(automap.load_tables(d))  # a table defined again: its earlier names go with it
            for k in [k for k in fields if k.split(".", 1)[0] in again]:
                del fields[k]
            for t in again & set(tables):
                del tables[t]
            fields.update(automap.load_names(d))
            tables.update(automap.load_table_names(d))
    for (side, table, column), name in db.name_edits().items():
        if side == "target":
            (fields if column else tables)[f"{table}.{column}" if column else table] = name
    return fields, tables


def _source_names():
    """The source dictionaries, with the admin's edits to their logical names on top."""
    out = {o: {**d, "names": dict(d["names"])} for o, d in automap.dictionaries().items()}
    for obj, (name, content) in db.dictionaries().items():  # an admin's upload stands in place of the repository's file
        out[obj] = automap.dictionary(pd.read_csv(io.StringIO(content), dtype=str).fillna(""), name)
        book = db.setting(f"copybook:{obj}")
        if book:  # its 88 levels: the labels of its coded columns' values
            out[obj]["labels"] = copybook.dictionary(book)[1]
    for (side, table, column), name in db.name_edits().items():
        if side == "source" and table in out and (not column or column in out[table]["names"]):
            if column:
                out[table]["names"][column] = name
            else:
                out[table]["name"] = name
    return out


def get_mappers():
    """The saved models if there are any, else train and save. Saved models are NOT refreshed when
    the target data changes: retrain from the Admin page or delete LIQ_MODEL_DIR."""
    global _mappers, _sources
    with _lock:
        if _mappers is None:
            weights.apply(db.weights_in_force()[1])  # the admin's set, if one is in force: before anything is scored
            _mappers = article_model.load_tables(MODEL_DIR) or _train()
            _sources = _source_names()
        return _mappers


def _run():
    """The training run the models in use came from; empty for models saved before runs were marked."""
    return next((getattr(m, "run", "") for m in get_mappers().values()), "")


def get_mapper(table):
    mappers = get_mappers()
    if table not in mappers:
        raise HTTPException(404, f"unknown target table: {table}")
    return mappers[table]


@asynccontextmanager
async def lifespan(_app):
    for old in db.RENAMED:  # the saved model of a renamed table: trained again under its new name
        shutil.rmtree(Path(MODEL_DIR) / old, ignore_errors=True)
    get_mappers()  # train or load before the first request, so health means "ready"
    yield


app = FastAPI(title="Dovetail", lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def _refused(request, e):
    """Every refusal logged with its reason: the access log says only "422", and the page that showed why is gone."""
    log.warning("%s %s refused %s: %.300s", request.method, request.url.path, e.status_code, e.detail)
    return await http_exception_handler(request, e)


@app.exception_handler(RequestValidationError)
async def _invalid(request, e):
    log.warning("%s %s refused 422: %.300s", request.method, request.url.path, e.errors())
    return await request_validation_exception_handler(request, e)


def _records(df):
    return json.loads(df.to_json(orient="records"))


FIXED_WIDTH = (".dat", ".bin", ".ebc", ".vsam")  # an upload so named is a fixed-width file, read with a copybook


def _read_csv(file, source_object="", reading=""):
    """(DataFrame, raw bytes) of an upload, refusing oversized, unreadable and empty files.
    A CSV's first row is taken as the column names. A mainframe file (named .dat, or sent with `reading`) is read with
    the copybook of its source object (Admin > Source dictionaries); reading: "code page,record format,floats", each
    part optional (cp037, detect, ibm; see copybook.read)."""
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD // 2**20} MB")
    if reading or (file.filename or "").lower().endswith(FIXED_WIDTH):
        book = db.setting(f"copybook:{source_object}") if source_object else ""
        if not book:
            raise HTTPException(422, "a fixed-width file is read with its source object's copybook: choose the source object "
                                     "(an admin adds the copybook on the Admin page, Source dictionaries)")
        page, fmt, floats = (reading.split(",") + ["", "", ""])[:3]
        try:
            src = copybook.read(raw, book, page.strip() or copybook.CODE_PAGE, fmt.strip() or "detect", floats.strip() or "ibm")
        except ValueError as e:
            raise HTTPException(422, f"{file.filename}: {e}")
        if src.empty:
            raise HTTPException(400, "the file has no records")
        return src, raw
    try:
        src = automap.read_source(raw)
    except Exception as e:
        log.warning("could not read %s as CSV: %.300s", file.filename, e)
        raise HTTPException(400, f"could not read the file as CSV: {e}")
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


class Filter(BaseModel):
    column: str        # rows feed the table only where this column...
    values: list[str]  # ...holds one of these


class Group(BaseModel):
    members: list[list[str]]  # the columns of each repeat, in the same order; rules read the first


class TableSpec(BaseModel):
    """How the file feeds one target table: its rows (structure.py) and how each column is filled."""
    table: str
    main: str = ""  # with several files: the source object whose file gives the table its rows ("" = proposed)
    notes: dict[str, str] = {}  # {target: what the reviewer wants said about it}; kept on save, "" forgets
    assignments: list[Assignment] = []
    value_mappings: list[ValuePair] = []
    filter: Filter | None = None
    group: Group | None = None


class Threshold(BaseModel):
    auto_approve: float | None  # None = never approve automatically


class Ids(BaseModel):
    ids: list[int]


class GlossaryEntry(BaseModel):
    full: str  # the words the short form stands for; empty = do not expand it


class Decision(Ids):
    status: Literal["pending", "approved", "rejected"]  # "auto_approved" is only ever set on save


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "tables": len(get_mappers()), "writes": ALLOW_WRITES, "admin": bool(ADMIN_PASSWORD), "describe": bool(describe.LLM_URL),
            "logical_names": bool(names.EMBED_URL), "model_run": _run()}


@app.get("/api/v1/rules")
def rule_catalogue():
    """The rules a target column can be filled by, for the page to build its editor from."""
    return {"rules": [{"rule": r, "family": family, "sources": n, "params": params} for r, (family, n, params) in rules.RULES.items()],
            "date_formats": list(rules.DATE_FORMATS), "number_styles": list(rules.NUMBER_STYLES),
            "bands": {"high": weights.PAGE.get("page.HIGH", 0.8), "medium": weights.PAGE.get("page.MEDIUM", 0.6)}}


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
    """The target tables a source file can be mapped to, with each table's columns."""
    settings = db.thresholds()
    return [{"table": t, "targets": m.targets, "auto_approve": _threshold(t, settings),
             "mandatory": m.mandatory,  # the target columns that must be filled before saving
             "keys": m.keys,            # what identifies a row: the table's output holds one row per key
             # coded target columns and the code lists they use, for the code-value step
             "coded": m.code_of,
             "code_lists": {n: [{"value": v, "description": d} for v, d in entries.items()] for n, entries in m.codes.items()}}
            for t, m in get_mappers().items()]


def _parse(model, text, what):
    try:
        return TypeAdapter(list[model]).validate_json(text)
    except ValidationError:
        raise HTTPException(422, f"{what} is not valid")


def _checked_assignments(mapper, table, src, assignments):
    """The assignments of a request as dicts, refused unless each fills a column of the table once,
    by a known rule, from columns its rows have."""
    out, seen = [], set()
    for a in assignments:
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
            problem = f"uses {a.rule}, which reads no source column"
        elif rules.RULES[a.rule][1] == 1 and len(a.sources) != 1:
            problem = f"uses {a.rule}, which reads exactly one source column"
        elif rules.RULES[a.rule][1] is None and not a.sources:
            problem = "reads no column"
        elif a.rule == "constant" and str(a.params.get("value", "")).strip() == "":
            problem = "is a constant with no value"
        if problem is None:
            try:
                planner.apply(a.model_dump(), src.head(5))
            except (ValueError, TypeError) as e:
                problem = f"has parameters {a.rule} cannot use ({e})"
        if problem:
            raise HTTPException(422, f"{a.target} {problem}")
        written = mapper.profiles.get(a.target, {}).get("date_format") or planner.ISO
        if a.rule == "date" and "to" not in a.params and written != planner.ISO:
            a.params["to"] = written  # a date rule set by hand writes dates the way its target does
        seen.add(a.target)
        out.append(a.model_dump())
    return out


def _checked_values(mapper, assignments, pairs):
    """The code-value choices of a request as [(target, code_name, source_value, target_value)],
    refused unless each belongs to a coded target column that is being filled and names a code of its list."""
    filled = {a["target"] for a in assignments}
    out = []
    for v in pairs:
        code_name = mapper.code_of.get(v.target) if v.target in filled else None
        if code_name is None or v.target_value not in mapper.codes[code_name]:
            raise HTTPException(422, f"{v.target}: {v.target_value!r} is not a code of its list")
        out.append((v.target, code_name, v.source_value.strip(), v.target_value))
    return out


NO_SOURCE = {"name": "", "names": {}, "key": [], "mandatory": [], "refers": {}, "types": {}}
MAX_NOTE = 500  # characters of a note on one target column


def _accepted(source_names):
    """{column: logical name} as the reviewer accepted them for this file (JSON); {} for none."""
    try:
        said = TypeAdapter(dict[str, str]).validate_json(source_names) if source_names.strip() else {}
    except ValidationError:
        raise HTTPException(422, "source_names is not valid")
    return {c: " ".join(v.split())[:120] for c, v in said.items() if v.strip()}


def _source(src, wanted="", source_names=""):
    """(source object, what its dictionary says) for a file: the object the uploader named, else the
    dictionary that names at least four in five of the file's columns, else none. Also tells the
    matcher the logical names it may use for this request: the dictionary's, and over them those the
    reviewer accepted (source_names, JSON {column: name}; see /source-names)."""
    mappers, known = get_mappers(), _sources or {}
    chosen = wanted if wanted in known else max(known, key=lambda o: len(set(known[o]["names"]) & set(src.columns)), default="")
    if chosen != wanted and (not chosen or len(set(known[chosen]["names"]) & set(src.columns)) < 0.8 * len(src.columns)):
        chosen = ""
    source = known.get(chosen, NO_SOURCE)
    said = {c: n for c, n in _accepted(source_names).items() if c in src.columns}
    names.CONTEXT.set({"columns": {**{c: n for c, n in source["names"].items() if n}, **said}, "labels": source.get("labels", {}),
                       "tables": names.table_terms(source["name"], {t: getattr(m, "table_name", "") for t, m in mappers.items()})})
    return chosen, source


def _others(more: list[UploadFile] = File([]), more_objects: str = Form("")):
    """The files of an upload after the first, each with the source object the uploader says it is ("" = to be
    recognised): what is looked up from the main file (joins.py)."""
    said = _parse(str, more_objects, "more_objects") if more_objects.strip() else []
    if len(more) + 1 > MAX_FILES:
        raise HTTPException(413, f"at most {MAX_FILES} files in one upload")
    return [(f, said[i] if i < len(said) else "") for i, f in enumerate(more)]


def _frames(file, source_object, others):
    """(the first file, its bytes, {source object: its file's rows}) for an upload of several files. Each
    file must be a source object a dictionary describes: the links between dictionaries are what joins them."""
    known = _sources or {}
    src, raw = _read_csv(file)
    frames, kept = {}, {}
    for f, (frame, data), said in [(file, (src, raw), source_object), *((f, _read_csv(f), said) for f, said in others)]:
        obj = said if said in known else joins.recognise(list(frame.columns), known)
        if not obj:
            raise HTTPException(422, f"{f.filename}: no source dictionary names its columns. Upload its dictionary on the Admin page, "
                                     "or say which source object the file is")
        if obj in frames:
            raise HTTPException(422, f"{f.filename}: another file of this upload is {obj} too")
        frames[obj], kept[obj] = frame, (f.filename or f"{obj}.csv", data)
    return src, kept, frames


def _context(source, others=()):
    """What the matcher may know of a request's columns: their logical names (a looked-up column is named
    object.column) and how alike the source object's name is to each target table's."""
    known = _sources or {}
    columns = {c: n for c, n in source["names"].items() if n}
    columns.update({f"{o}.{c}": n for o in others for c, n in known[o]["names"].items() if n})
    return {"columns": columns, "tables": names.table_terms(source["name"], {t: getattr(m, "table_name", "") for t, m in get_mappers().items()})}


def _main(frames, mapper):
    """The file that gives a table its rows, proposed: the one whose columns name the most of the table's."""
    named = lambda frame: int((structure.similarity({"t": mapper}, list(frame.columns))["t"].max(axis=1) >= structure.MATCHED).sum())
    return max(frames, key=lambda o: named(frames[o]))


def _job(file, tables, source_object="", others=(), source_names="", reading=""):
    """(the first file, its bytes, one entry per target table of the request). tables: JSON list of TableSpec.
    Each entry holds the table's mapper, its structure, the rows that feed it ("src": the file, or with
    several files the table's main file joined to the others), and its checked assignments and
    code-value choices. source_object: which source object the file is (see _source)."""
    specs = _parse(TableSpec, tables, "tables")
    if not specs or len({s.table for s in specs}) != len(specs):
        raise HTTPException(422, "tables must name each target table once")
    if others:
        first, kept, frames = _frames(file, source_object, others)
    else:
        first, raw = _read_csv(file, source_object, reading)
        frames = None
        _, source = _source(first, source_object, source_names)
    jobs = []
    for s in specs:
        mapper = get_mapper(s.table)
        src, join = first, None
        if frames:
            main = s.main if s.main in frames else _main(frames, mapper)
            try:
                src, files = joins.frame(frames, _sources or {}, main)
            except ValueError as e:
                raise HTTPException(422, f"{s.table}: {e}")
            source, join = (_sources or {})[main], {"main": main, "files": files}
        spec = {"filter": s.filter.model_dump() if s.filter else None, "group": s.group.model_dump() if s.group else None}
        try:
            structure.check(spec, src)
        except ValueError as e:
            raise HTTPException(422, f"{s.table}: {e}")
        rows = structure.frame(src, spec)
        chosen = sorted(_checked_assignments(mapper, s.table, rows, s.assignments), key=lambda a: mapper.targets.index(a["target"]))
        values = _checked_values(mapper, chosen, s.value_mappings)
        translate = {}
        for target, _, source_value, target_value in values:
            translate.setdefault(target, {})[source_value] = target_value
        # a repeating group gives several rows per row of the file: the source's key says nothing about those
        source_key = [] if spec["group"] else source["key"]
        if join and any(f["extra_rows"] for f in join["files"].values()):
            source_key = []  # a row for each partner: the main file's key no longer names one row
        jobs.append({"table": s.table, "mapper": mapper, "spec": spec, "rows": rows, "chosen": chosen, "values": values, "translate": translate,
                     "notes": {t: " ".join(n.split())[:MAX_NOTE] for t, n in s.notes.items() if t in mapper.targets},
                     "source_key": source_key, "source": source, "src": src, "join": join,
                     "context": _context(source, [o for o in frames if o != join["main"]]) if join else names.CONTEXT.get()})
    if frames:  # what is stored for such an upload: its files with how each table's rows were joined
        raw = joins.bundle(kept, {j["table"]: j["join"] for j in jobs})
        for j in jobs:
            j["files"] = {o: name for o, (name, _) in kept.items()}
    return first, raw, jobs


def _one(jobs, table):
    job = next((j for j in jobs if j["table"] == table), None)
    if job is None:
        raise HTTPException(422, f"{table} is not among the tables of the request")
    return job


def _check(jobs):
    """What stands between the request and a save, across all its tables: source columns no table
    uses, and per table the mandatory columns not filled, the mandatory columns that rows leave
    blank ("blank_mandatory": {target: rows}), the columns holding values their declared type will not
    take ("type_misfits": {target: {count, why, examples}}) and the keys whose rows disagree. "source_blank":
    columns the source's own dictionary calls mandatory, with the rows that leave them blank. Each
    job gets its output ("out") on the way."""
    # With several files a column is named by the table that reads it: cust_no where its file gives the rows,
    # crm_customer.cust_no where it is looked up. One name for it here, so it is not counted unused under the other.
    one = lambda j, c: c if not j["join"] or c.split(".", 1)[0] in j["join"]["files"] else f"{j['join']['main']}.{c}"
    used = {one(j, c) for j in jobs for c in structure.used(j["spec"], j["chosen"])}
    src = jobs[0]["src"]
    columns = list(dict.fromkeys(one(j, c) for j in jobs for c in j["src"].columns))
    tables = []
    for j in jobs:
        j["out"], report = structure.build(j["mapper"], j["rows"], j["chosen"], j["translate"], j["source_key"])
        filled = {a["target"] for a in j["chosen"]}
        blank = {t: _blank(j["out"][t.split(".", 1)[1]]) for t in j["mapper"].mandatory if t in filled}
        tables.append({"table": j["table"], **report, "mandatory_unfilled": [t for t in j["mapper"].mandatory if t not in filled],
                       "blank_mandatory": {t: n for t, n in blank.items() if n},
                       "type_misfits": structure.conform(j["mapper"], j["out"]), "join": j["join"], "declared": _declared(j)})
    source_blank = {c: _blank(src[c]) for c in jobs[0]["source"]["mandatory"] if c in src.columns}
    return {"unused": [c for c in columns if c not in used], "tables": tables, "source_blank": {c: n for c, n in source_blank.items() if n}}


def _declared(j):
    """{target: sentence} for the columns filled as they are from a source column whose dictionary declares it
    wider than the target, or text where the target is a number: what may not fit, seen before any value is.
    A warning: the values of this file are checked on their own (type_misfits)."""
    known, main = _sources or {}, j["join"]["main"] if j["join"] else None
    out = {}
    for a in j["chosen"]:
        if a["rule"] not in ("copy", "trim", "upper", "lower") or rules.steps(a["params"]):
            continue
        obj, _, column = a["sources"][0].partition(".") if j["join"] and a["sources"][0].split(".", 1)[0] in j["join"]["files"] else (main, "", a["sources"][0])
        datatype, length = (known.get(obj, j["source"]) if obj else j["source"])["types"].get(column, ("", ""))
        found = structure._TYPE.match(j["mapper"].datatypes.get(a["target"], ""))
        kind, size = (found.group(1).lower(), found.group(2)) if found else ("", None)
        said = f"{a['sources'][0]} is declared {datatype}{f'({length})' if length else ''}"
        if kind in structure._TEXT and size and length.isdigit() and int(length) > int(size):
            out[a["target"]] = f"{said}; the target takes {size} characters"
        elif kind in structure._WHOLE | structure._NUMBER and datatype and datatype.lower().rstrip("0123456789") in structure._TEXT and a["target"] not in j["mapper"].code_of:
            out[a["target"]] = f"{said}; the target is a number"
    return out


def _blank(column):
    return int((column.fillna("").astype(str).str.strip() == "").sum())


def _conflicts(report):
    bad = [t["table"] for t in report["tables"] if t["conflicts"]]
    if bad:
        raise HTTPException(422, f"rows with the same key disagree in {', '.join(bad)}: change the mapping or correct the file")


SKIP = "skip"                  # the rule of a saved row saying a source column is deliberately not migrated...
NOT_MIGRATED = "(not migrated)"  # ...and what that row has in place of a target


def _not_migrated(log, system, columns):
    """The columns of a file that an admin has approved as not migrated for this source system."""
    if not len(log):
        return []
    left = log[(log.source_system == system) & (log.rule == SKIP) & log.status.isin(automap.LIVE)]
    names = {automap._name(c) for sources in left.sources for c in sources}
    return [c for c in columns if automap._name(c) in names]


_memories = {}  # (source system, the approved mappings) -> its memory: rebuilt when an admin approves, or names are kept


def _memory(system):
    """The source system's memory (memory.py): its columns an admin approved, with their values and names."""
    key = (system, tuple(db.approved_ids()))
    if key not in _memories:
        if len(_memories) > 20:
            _memories.clear()
        _memories[key] = [e for c, t, v, n in db.remembered(system) if (e := memory.entry(c, t, v, n))]
    return _memories[key]


def _plan(job, jobs, log, system):
    src = job["src"]
    # this table's own columns and logical names, and what the source system remembers
    names.CONTEXT.set({**(job["context"] or {"columns": {}, "tables": {}}), "remembered": _memory(system) if system else [],
                       "set": structure.set_columns(job["spec"])})
    out = set(_not_migrated(log, system, src.columns))
    cols = [c for c in structure.offered(get_mappers(), {j["table"]: j["spec"] for j in jobs}, job["table"], src, log, system) if c not in out]
    return planner.plan(job["mapper"], job["rows"][cols], log, system), cols


def _suggest_joined(file, source_object, others, system):
    """suggest for an upload of several files: each file's object, and per target table the file proposed to
    give it its rows (the one whose own columns point at the table most) with the joined columns it would read."""
    known = _sources or {}
    _, _, frames = _frames(file, source_object, others)
    per = {o: {t["table"]: t for t in structure.suggest(get_mappers(), f, db.approved_structures(system),
                                                         names.table_terms(known[o]["name"], {t: getattr(m, "table_name", "") for t, m in get_mappers().items()}), _repeats_set())}
           for o, f in frames.items()}
    tables = []
    for table in get_mappers():
        main = max(frames, key=lambda o: (per[o][table]["suggested"], len(per[o][table]["own"]), per[o][table]["matched"]))
        tables.append({**per[main][table], "main": main})
    tables.sort(key=lambda t: (not t["suggested"], -len(t["own"])))
    first = next(iter(frames))
    return {"tables": tables, "columns": list(frames[first].columns), "rows": int(len(frames[first])),
            "files": [{"object": o, "name": known[o]["name"], "rows": int(len(f)), "columns": list(f.columns)} for o, f in frames.items()],
            "links": [{"from": a, "columns": mine, "to": b, "to_columns": theirs} for a, mine, b, theirs in joins.links(known) if a in frames and b in frames],
            "not_migrated": [], "filter_values": {}, "numbered": [],
            "source_object": first, "source_objects": [{"object": o, "name": d["name"]} for o, d in known.items()]}


@app.post("/api/v1/suggest")
def suggest(file: UploadFile, source_system: str = Form(...), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """Which target tables the file seems to feed, with the row filter and repeating group suggested
    for each, and what the page needs to let the reviewer change them. source_object: the source
    object the file is, when the uploader has said; the one proposed comes back, with all there are.
    Nothing is stored."""
    system = _system(source_system)
    if others:
        return _suggest_joined(file, source_object, others, system)
    src, _ = _read_csv(file, source_object, reading)
    chosen, _ = _source(src, source_object, source_names)
    found = structure.suggest(get_mappers(), src, db.approved_structures(system), names.CONTEXT.get()["tables"], _repeats_set())
    routing = [t["filter"]["column"] for t in found if t["filter"]]  # always offered, so the page can show what is suggested
    return {"tables": found, "columns": list(src.columns), "rows": int(len(src)), "read_as": src.attrs.get("record_format", ""), "unwrapped": bool(src.attrs.get("unwrapped")),
            "not_migrated": _not_migrated(db.load_log(), system, src.columns),  # approved for this system: left out of every plan
            "filter_values": structure.filter_values(src, routing), "numbered": structure.numbered(src.columns),
            "source_object": chosen, "source_objects": [{"object": o, "name": d["name"]} for o, d in (_sources or {}).items()]}


@app.post("/api/v1/plan")
def plan(file: UploadFile, table: str = Form(...), source_system: str = Form(...), tables: str = Form(""), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """For each column of one target table: the source column(s) and rule suggested to fill it, using
    what has been approved for this source system. tables: every table the file feeds, with its
    structure (default: this table alone, every row); it decides which rows and columns this table
    is planned from. Nothing is stored here."""
    system = _system(source_system)
    src, _, jobs = _job(file, tables or json.dumps([{"table": table}]), source_object, others, source_names, reading)
    job = _one(jobs, table)
    out, cols = _plan(job, jobs, db.load_log(), system)
    out["sources"] = [{"name": c, "sample": ", ".join(automap._clean(job["rows"][c]).head(3))} for c in job["rows"].columns]
    out["rows"], out["offered"] = int(len(job["rows"])), cols
    out["names_unavailable"] = names.DOWN.get()  # logical names were to be compared and the server did not answer
    out["join"] = job["join"]  # with several files: the main file, and per looked-up file its path and counts
    return out


@app.post("/api/v1/preview")
def preview(file: UploadFile, tables: str = Form(...), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """What the given assignments produce on this file: a few outputs each, and the rows the rule
    did not fit. Called as the reviewer edits; nothing is stored."""
    _, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    return [{"target": a["target"], **planner.describe(a, j["rows"])} for j in jobs for a in j["chosen"]]


# Rules from instructions in words. The model takes seconds per line and minutes for the first line of
# a table (it reads the whole prompt once), longer than a proxy keeps a request open: so a request
# starts a job and the page asks for its progress.
# ponytail: jobs live in this process's memory and one model call runs at a time; a queue table and
# more model slots if several reviewers describe rules at once.
MAX_LINES, MAX_LINE_CHARS, MAX_WAITING = 40, 300, 3
_describing = {}  # job id -> {"lines": [one result per instruction, as they finish], "total": int, "done": bool}
_one_at_a_time = threading.Lock()


def _describe(state, mapper, table, rows, spec, lines):
    with _one_at_a_time:
        try:
            examples = [(e["instruction"], e["answer"]) for e in db.examples(table)]
            if not lines:  # opened a table: have the model read the prompt now, before anyone types
                describe.chat(describe.messages(mapper, table, rows, spec, describe.WARM, examples), max_tokens=1)
            for line in lines:
                state["lines"].append(describe.rule_for(mapper, table, rows, spec, line, examples))
        except Exception as e:  # never leave the page waiting on a job that died
            state["lines"].append({"line": "", "status": "failed", "message": f"stopped: {e}"})
        finally:
            state["done"] = True


NAMES_PER_ASK = 40  # columns given to the model at once


def _words():
    return describe.words(get_mappers())


NAMES_RATE = "names_seconds_per_column"  # setting: how long the model took per column last time, for the page's estimate


def _name_columns(state, rows, columns, source, examples=()):
    with _one_at_a_time:
        try:
            state["started"] = time.time()  # waiting for the lock is not the model's time
            for i in range(0, len(columns), NAMES_PER_ASK):
                state["names"].update(describe.source_names(rows, columns[i:i + NAMES_PER_ASK], source, examples))
            db.set_setting(NAMES_RATE, f"{(time.time() - state['started']) / len(columns):.2f}")
        except Exception as e:  # never leave the page waiting on a job that died
            state["message"] = f"the model did not answer ({e})"
        finally:
            state["done"] = True


@app.post("/api/v1/source-names")
def source_names(file: UploadFile, source_object: str = Form(""), source_system: str = Form(""), reading: str = Form("")):
    """What each column of a file is called in words, for the reviewer to check and change: from the source
    dictionary where it says; else the header with the glossary's short forms written out, when that gives
    words the target tables are described in; else, in the background, as the language model reads the
    header and a few values ("job": ask /source-names/{job}). A column like one the source system's memory holds
    (memory.py) gets the remembered name before the glossary is tried, and the model is shown some of them."""
    src, _ = _read_csv(file, source_object, reading)
    chosen, source = _source(src, source_object)
    remembered = _memory(_system(source_system)) if source_system.strip() else []
    out = describe.proposed(list(src.columns), source["names"], _words(), memory.names(src, remembered))
    ask = [c["column"] for c in out if not c["by"]]
    job = None
    if ask and describe.LLM_URL:
        if sum(not s["done"] for s in _describing.values()) >= MAX_WAITING:
            raise HTTPException(429, "the model is busy with other requests: try again in a minute")
        rate = float(db.setting(NAMES_RATE) or 0)
        job, state = os.urandom(8).hex(), {"names": {}, "done": False, "message": "", "estimate": round(rate * len(ask)) if rate else None, "started": time.time()}
        _describing[job] = state
        threading.Thread(target=_name_columns, args=(state, src, ask, source["name"] or chosen, memory.examples(remembered)), daemon=True).start()
    return {"columns": out, "job": job, "estimate": _describing[job]["estimate"] if job else None}


@app.get("/api/v1/source-names/{job_id}")
def source_names_job(job_id: str):
    """{"names": {column: name}, "done", "message", "left"}: what the model has written so far, and about how many
    seconds are left by how long it took per column last time (None the first time)."""
    if job_id not in _describing or "names" not in _describing[job_id]:
        raise HTTPException(404, "no such request (the server may have restarted): ask again")
    state = _describing[job_id]
    left = None if state["estimate"] is None else max(0, round(state["estimate"] - (time.time() - state["started"])))
    return {k: state[k] for k in ("names", "done", "message")} | {"left": left}


# ---- the hand-set weights and thresholds (weights.py): an admin's sets, scored on the bench before they are applied ----

class WeightSet(BaseModel):
    weights: dict[str, float]  # the values to change: the rest keep their defaults
    note: str = ""


_scoring = threading.Lock()  # one set scored at a time: the bench is minutes of the machine's time
BENCH_TIMEOUT = 1800


def _bench(values):
    """The bench's figures for a set of weights, run in a process of its own (the server's weights are not touched):
    CUSTMAST against the BaNCS tables, as a CSV with and without names in words and as its mainframe file with its
    copybook. A set's figures are kept by its values, so the set in force is scored once."""
    key = "weights_bench:" + hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]
    if db.setting(key):
        return json.loads(db.setting(key))
    out = Path(tempfile.mkdtemp()) / "bench.json"
    given = out.with_name("weights.json")
    given.write_text(json.dumps(values), encoding="utf-8")
    done = subprocess.run([sys.executable, "bench.py", "--weights-check", str(given), "--out", str(out)], cwd=Path(__file__).resolve().parent.parent,
                          capture_output=True, text=True, timeout=BENCH_TIMEOUT)
    if done.returncode or not out.exists():
        said = (done.stderr or done.stdout).strip().splitlines()
        raise RuntimeError(said[-1] if said else f"exit {done.returncode}")
    figures = json.loads(out.read_text(encoding="utf-8"))
    db.set_setting(key, json.dumps(figures))
    return figures


def _score_set(set_id, values):
    """Score a set and the set in force beside it, one at a time."""
    with _scoring:
        try:
            db.set_weight_bench(set_id, "scored", {"this set": _bench(values), "in force": _bench(db.weights_in_force()[1])})
        except Exception as e:  # never leave a set "scoring" for ever
            db.set_weight_bench(set_id, "failed", {"error": str(e)[:300]})


def _weights_view():
    in_force, _ = db.weights_in_force()
    return {"specs": weights.specs(), "defaults": weights.defaults(), "in_force": {"set": in_force, "weights": weights.current()},
            "sets": db.weight_sets_all()}


@app.get("/api/v1/weights", dependencies=[Depends(require_admin)])
def list_weights():
    """The hand-set weights and thresholds: what each is, its default, the value in force, and every set an admin
    proposed, with what the bench made of it."""
    get_mappers()
    return _weights_view()


@app.post("/api/v1/weights", dependencies=[Depends(require_admin)])
def propose_weights(req: WeightSet):
    """Keep a set and score it on the bench in the background (minutes); it can be applied once scored. Also how a
    set downloaded from another deployment comes in."""
    try:
        values = weights.check(req.weights)
    except ValueError as e:
        raise HTTPException(422, str(e))
    values = {k: v for k, v in values.items() if v != weights.defaults()[k]}  # only what differs from the defaults
    set_id = db.add_weight_set(values, " ".join(req.note.split())[:200])
    threading.Thread(target=_score_set, args=(set_id, values), daemon=True).start()
    return _weights_view()


@app.post("/api/v1/weights/apply", dependencies=[Depends(require_admin)])
def apply_weights(set_id: int | None = Body(None, embed=True)):
    """Put a scored set in force (none: the defaults), from the next suggestion; no retrain. Every set stays kept, so
    an earlier one, or the defaults, can be put back."""
    if set_id is not None:
        found = next((s for s in db.weight_sets_all() if s["id"] == set_id), None)
        if found is None:
            raise HTTPException(404, "no such set")
        if found["status"] != "scored":
            raise HTTPException(422, "a set is applied once the bench has scored it")
    weights.apply(db.apply_weight_set(set_id))
    return _weights_view()


@app.get("/api/v1/weights/export", dependencies=[Depends(require_admin)])
def export_weights():
    """The set in force as JSON, every key with its value: to keep, compare, or propose on another deployment."""
    in_force, _ = db.weights_in_force()
    return {"set": in_force, "model_run": _run(), "weights": weights.current()}


@app.post("/api/v1/describe")
def describe_rules(file: UploadFile, table: str = Form(...), tables: str = Form(""), instructions: str = Form(""), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """Start turning instructions (one per line) into rules for one target table; {"id"} to ask
    /describe/{id} for the answers as they come. No instruction: only prepares the model for this
    table and file. An answer is a suggestion for the reviewer: nothing is stored or approved here."""
    if not describe.LLM_URL:
        raise HTTPException(503, "describing rules in words is not set up on this deployment (LIQ_LLM_URL)")
    lines = [line.strip() for line in instructions.splitlines() if line.strip()]
    if len(lines) > MAX_LINES or any(len(line) > MAX_LINE_CHARS for line in lines):
        raise HTTPException(422, f"at most {MAX_LINES} instructions of {MAX_LINE_CHARS} characters each")
    if sum(not s["done"] for s in _describing.values()) >= MAX_WAITING:
        raise HTTPException(429, "the model is busy with other requests: try again in a minute")
    _, _, jobs = _job(file, tables or json.dumps([{"table": table}]), source_object, others, source_names, reading)
    job = _one(jobs, table)
    spec = describe.specification(table, [TARGET_DIR, *_extra_dirs()])
    for old in list(_describing)[:-50]:  # finished long ago
        del _describing[old]
    job_id, state = os.urandom(8).hex(), {"lines": [], "total": len(lines), "done": False}
    _describing[job_id] = state
    threading.Thread(target=_describe, args=(state, job["mapper"], table, job["rows"], spec, lines), daemon=True).start()
    return {"id": job_id}


@app.get("/api/v1/describe/{job_id}")
def described(job_id: str):
    if job_id not in _describing:
        raise HTTPException(404, "no such request (the server may have restarted): ask again")
    return _describing[job_id]


@app.post("/api/v1/check")
def check(file: UploadFile, tables: str = Form(...), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """Across all the tables of the request: the source columns nothing uses, and per table how many
    rows it reads and writes, rows left out for a blank key, identical rows collapsed, keys whose
    rows disagree, and mandatory columns not filled. Nothing is stored."""
    src, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    return _check(jobs)


MAX_ROWS = 50  # rows shown to the reviewer at a time


@app.post("/api/v1/rows")
def rows(file: UploadFile, tables: str = Form(...), table: str = Form(...), what: str = Form("output"), target: str = Form(""),
         source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """Rows for the reviewer to look at, the first MAX_ROWS of them and how many there are in all.
    what = "output": the table as it would be written. Otherwise the rows behind something reported of one
    target column, its source columns beside what is written: "rule" (rows its rule did not fit), "blank"
    (rows that leave it blank), "unfit" (values its declared type will not take). Nothing is stored."""
    _, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    job = _one(jobs, table)
    if what == "output":
        _check(jobs)
        frame = job["out"]
    else:
        a = next((a for a in job["chosen"] if a["target"] == target), None)
        if a is None or what not in ("rule", "blank", "unfit"):
            raise HTTPException(422, "name a filled target column, and rule, blank or unfit")
        mapper, source, column = job["mapper"], job["rows"], target.split(".", 1)[1]
        written = structure._columns(mapper, source, [a], job["translate"])[column].fillna("").astype(str)
        style = mapper.profiles.get(target, {})
        mask = {"rule": lambda: planner.apply(a, source)[1], "blank": lambda: written.str.strip() == "",
                "unfit": lambda: structure.misfits(written, mapper.datatypes.get(target, ""), style.get("date_format") if style.get("date", 0) >= 0.9 else planner.ISO)[0]}[what]()
        frame = source.loc[mask, a["sources"]].assign(**{f"written to {column}": written[mask]})
        if not job["join"] and not job["spec"]["filter"] and not job["spec"]["group"]:
            frame.insert(0, "line of the file", frame.index + 2)  # the heading is line 1
    return {"columns": [str(c) for c in frame.columns], "rows": frame.head(MAX_ROWS).fillna("").astype(str).values.tolist(), "total": int(len(frame))}


@app.post("/api/v1/value-suggestions")
def value_suggestions(file: UploadFile, tables: str = Form(...), source_system: str = Form(""), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """For every coded target column being filled: the distinct values its rule produces, with the
    target code each one most likely means. Nothing is stored."""
    _, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    approved = db.approved_values(source_system.strip()) if source_system.strip() else {}
    out = []
    for j in jobs:
        mapper = j["mapper"]
        for a in j["chosen"]:
            code_name = mapper.code_of.get(a["target"])
            if code_name is None:
                continue
            values = automap._clean(planner.apply(a, j["rows"])[0])
            too_many = values.nunique() > codemap.MAX_DISTINCT  # not a coded column after all
            known = {codemap.norm(k): v for k, v in approved.get(code_name, {}).items()}
            # a copied column whose values the source's copybook labels (88 levels): matched by its labels, shown as its values
            said = j["source"].get("labels", {}).get(a["sources"][0], {}) if a["rule"] == "copy" and len(a["sources"]) == 1 else {}
            found = [] if too_many else codemap.suggest_values(values.map(lambda v: said.get(v.strip(), v)), mapper.codes[code_name], known)
            back = {label: v for v, label in said.items()}
            found = [{**r, "source_value": back.get(r["source_value"], r["source_value"])} for r in found]
            out.append({"target": a["target"], "sources": a["sources"], "code_name": code_name,
                        "distinct": int(values.nunique()), "too_many": bool(too_many), "values": found})
    return out


@app.post("/api/v1/export")
def export(file: UploadFile, tables: str = Form(...), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """The file in the targets' shape. Per table: one column per filled target column, in the target's
    order, each produced by its rule, coded values replaced by the codes chosen for them (a value with
    no chosen code is left as it is), one row per key. One table gives a CSV, several a zip of CSVs.
    Refused while rows with the same key disagree. Nothing is stored."""
    src, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    _conflicts(_check(jobs))
    if len(jobs) == 1:
        return Response(jobs[0]["out"].to_csv(index=False), media_type="text/csv")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for j in jobs:
            z.writestr(f"{j['table']}.csv", j["out"].to_csv(index=False))
    return Response(buffer.getvalue(), media_type="application/zip")


@app.post("/api/v1/sql")
def sql(file: UploadFile, tables: str = Form(...), staging_table: str = Form(...), source_system: str = Form(""), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""),
        dialect: str = Form("ansi"), others=Depends(_others)):
    """The mapping in SQL, for the ETL team to review and adapt: one INSERT ... SELECT per target table, all
    reading the named staging table, which is expected to hold the file as loaded. dialect: generic ANSI, or
    one of sqlgen.DIALECTS; each file says at its top whether its form has ever been run. Nothing is stored,
    and the statements are never run here."""
    if dialect not in sqlgen.DIALECTS:
        raise HTTPException(422, f"the SQL can be written for: {', '.join(sqlgen.DIALECTS)}")
    with sqlgen.speaking(dialect):
        return _sql(file, tables, staging_table, source_system, source_object, others, source_names, reading)


def _sql(file, tables, staging_table, source_system, source_object, others, source_names="", reading=""):
    src, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    report = _check(jobs)
    script = []
    for j, r in zip(jobs, report["tables"]):
        mapper, table, chosen = j["mapper"], j["table"], j["chosen"]
        heading = [f"Source system: {source_system.strip() or '(not given)'}   Source file: {file.filename or 'upload.csv'}   Target table: {table}"]
        source = None
        if j["join"]:  # the main file in the named staging table, each looked-up file in stg_<its source object>
            try:
                staging = {o: staging_table if o == j["join"]["main"] else sqlgen.staging_name(f"stg_{o}") for o in j["files"]}
                source = sqlgen.joined(staging, j["join"], list(j["src"].columns))
            except ValueError as e:
                raise HTTPException(422, str(e))
            heading += [f"Staging table {name} is expected to hold {j['files'][o]} ({o})" for o, name in staging.items()]
            heading += [f"{o}: joined on {f['path']}; in the file {f['no_partner']} rows have no partner and {f['extra_rows']} rows are added where a row has several"
                        for o, f in j["join"]["files"].items()]
        if r["conflicts"]:
            heading.append(f"NOT READY: in the file, {r['conflicts']} keys have rows that disagree"
                           f" (e.g. {', '.join(str(e['key']) for e in r['conflict_examples'])}). Change the mapping or correct the file first.")
        if r["blank_key"]:
            heading.append(f"{r['blank_key']} of {r['rows']} rows in the file have a blank key and give no row.")
        for a in chosen:  # what a reviewer of the SQL should know about the data it was built from
            misfits = planner.describe(a, j["rows"])["misfits"]
            if misfits["count"]:
                heading.append(f"{a['target'].split('.', 1)[1]}: {misfits['count']} of {misfits['rows']} rows in the file did not fit its rule,"
                               f" e.g. {', '.join(repr(e) for e in misfits['examples'])}")
            code_name = mapper.code_of.get(a["target"])
            if code_name:  # a value that is neither translated nor already a code will not survive the cast
                values = automap._clean(planner.apply(a, j["rows"])[0])
                mapped = {codemap.fold(k) for k in j["translate"].get(a["target"], {})}
                loose = sorted(v for v in set(values) - set(mapper.codes[code_name]) if codemap.fold(v) not in mapped)
                if loose:
                    heading.append(f"{a['target'].split('.', 1)[1]}: uses code list {code_name}, and {len(loose)} values in the file have no target code"
                                   f" (e.g. {', '.join(repr(v) for v in loose[:3])}). Map them in the app, or the cast will fail on them.")
        heading += [f"Not filled (mandatory): {t.split('.', 1)[1]}" for t in r["mandatory_unfilled"]]
        heading += [f"{t.split('.', 1)[1]} (mandatory) is blank in {n} of the file's rows" for t, n in r["blank_mandatory"].items()]
        heading += [f"{t.split('.', 1)[1]}: {m['count']} values the declared type will not take ({m['why']}; e.g. {', '.join(repr(v) for v in m['examples'])}). The cast will fail on them."
                    for t, m in r["type_misfits"].items()]
        if report["unused"]:
            heading.append(f"Source columns not used by any table: {', '.join(report['unused'])}")
        try:
            script.append(sqlgen.statement(table, chosen, mapper.datatypes, staging_table, j["translate"], heading,
                                           j["spec"], [k.split(".", 1)[1] for k in mapper.keys], source))
        except ValueError as e:
            raise HTTPException(422, str(e))
    return Response("\n".join(script), media_type="text/plain; charset=utf-8")


@app.post("/api/v1/mappings")
def save_mappings(file: UploadFile, tables: str = Form(...), table: str = Form(...), source_system: str = Form(""),
                  not_migrated: str = Form("[]"), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """Store one table's part of a mapping: the reviewer's assignments (with the uploaded file), their
    code-value choices (pending crosswalks) and the table's structure (pending). tables holds every
    table the file feeds, and all of them are checked first: nothing is stored while a source column
    is neither used nor named in not_migrated (JSON list: the columns the reviewer leaves out on
    purpose; stored pending, and applied to this system's next file once an admin approves), a
    mandatory column of any table is unfilled, or rows with the same key disagree. The
    page calls this once per table, so no single request has to recompute every table's plan.
    An assignment left exactly as suggested, at or above the table's threshold and backed by both
    header and values, is approved on the spot (and listed for the admin as auto-approved); everything
    else waits for the admin. The plan is recomputed here, so what counts as "left as suggested" does
    not depend on what the page sends."""
    if not ALLOW_WRITES:
        raise HTTPException(403, "saving is switched off on this deployment (LIQ_API_ALLOW_WRITES)")
    system = _system(source_system)
    src, raw, jobs = _job(file, tables, source_object, others, source_names, reading)
    job = _one(jobs, table)
    report = _check(jobs)
    left_out = TypeAdapter(list[str]).validate_json(not_migrated) if not_migrated.strip() else []
    unused = [c for c in report["unused"] if c not in left_out]
    if unused:
        raise HTTPException(422, f"every source column must be used somewhere or marked not migrated; neither: {', '.join(unused[:8])}")
    empty = [t for r in report["tables"] for t in r["mandatory_unfilled"]]
    if empty:
        raise HTTPException(422, f"mandatory target columns are not filled: {', '.join(empty[:8])}")
    blank = [f"{t.split('.', 1)[1]} in {n} {'row' if n == 1 else 'rows'}" for r in report["tables"] for t, n in r["blank_mandatory"].items()]
    if blank:
        raise HTTPException(422, f"mandatory values are missing: {', '.join(blank[:8])}; correct the file")
    unfit = [f"{t.split('.', 1)[1]} in {m['count']} {'row' if m['count'] == 1 else 'rows'} ({m['why']})" for r in report["tables"] for t, m in r["type_misfits"].items()]
    if unfit:
        raise HTTPException(422, f"values the declared type will not take: {'; '.join(unfit[:8])}. Change the rule, give the values a target code, or correct the file")
    _conflicts(report)
    mapper, chosen, values = job["mapper"], job["chosen"], job["values"]
    filename = " + ".join(job["files"].values()) if job["join"] else file.filename or "upload.csv"  # several files are stored as one, with their join
    counts = {"added": 0, "auto_approved": 0, "pending": 0, "values_added": 0}
    if chosen:
        shown = _plan(job, jobs, db.load_log(), system)[0]
        suggested = {planner.key(a): a for a in shown["assignments"]}
        threshold = _threshold(table)
        rows = []
        for a in chosen:
            s = suggested.get(planner.key(a))  # None: the reviewer changed something
            auto = (s is not None and threshold is not None and s["confidence"] >= threshold
                    and s["basis"] not in (*automap.ONE_SIDED, planner.GENERATED, planner.SPREAD_BASIS, planner.FAMILY_BASIS, planner.DEFAULT_BASIS,
                                           planner.REMEMBERED))
            rows.append({"source_system": system, "source_file": filename, "target": a["target"], "rule": a["rule"],
                         "sources": a["sources"], "params": a["params"],
                         "status": "auto_approved" if auto else "pending", "confidence": s["confidence"] if s else None})
        new = db.add_mappings(pd.DataFrame(rows), upload=(filename, raw))
        # the names in words the reviewer had for the columns these mappings read: the system's memory, once approved
        read = {c for a in chosen for c in a["sources"]}
        db.add_source_names(system, {c: n for c, n in _accepted(source_names).items() if c in read})
        _memories.clear()
        counts.update(added=len(new), auto_approved=int((new.status == "auto_approved").sum()), pending=int((new.status == "pending").sum()))
        keep = lambda a: {k: a[k] for k in ("target", "rule", "sources", "params", "confidence", "basis") if k in a}
        db.add_shown((filename, raw), system, table, _run(),
                     {"shown": [keep(a) for a in shown["assignments"]], "unused": shown["unused"], "weights": db.weights_in_force()[0],
                      "saved": [keep(a) for a in chosen], "not_migrated": left_out})
    if values:
        rows = pd.DataFrame([(system, name, sv, tv) for _, name, sv, tv in values],
                            columns=["source_system", "code_name", "source_value", "target_value"])
        counts["values_added"] = db.add_value_mappings(rows)
    counts["structure_added"] = db.add_structure(system, filename, table, job["spec"], (filename, raw))
    db.set_notes(system, job["notes"])
    left_out = [c for c in left_out if c in report["unused"]]  # a column some table uses is migrated after all
    counts["not_migrated_added"] = len(db.add_mappings(pd.DataFrame(
        [{"source_system": system, "source_file": filename, "target": NOT_MIGRATED, "rule": SKIP, "sources": [c], "params": {},
          "status": "pending", "confidence": None} for c in left_out]), upload=(filename, raw))) if left_out else 0
    return counts


@app.get("/api/v1/source-systems")
def source_systems():
    """Every source system that has saved mappings, with how many, for the read-only lookup.
    Open to anyone who can reach the site, like the rest of the mapping screen."""
    return db.source_systems()


@app.post("/api/v1/source-systems/delete", dependencies=[Depends(require_admin)])
def delete_source_systems(source_systems: list[str] = Body(..., embed=True)):
    """Permanent: everything saved for these source systems (column mappings, code values, table
    choices, and the stored files nothing else came from). The models keep what they learned from
    it until the next retrain."""
    return db.delete_source_systems(source_systems)


@app.get("/api/v1/saved")
def saved(source_system: str):
    """What has been saved for one source system and where each stands. Read-only: no ids, nothing
    here can be used to change a mapping."""
    system = _system(source_system)
    log, values, shapes = db.load_log(), db.load_value_log(), db.load_structures()
    cols = ["target", "rule", "sources", "params", "status", "confidence", "source_file"]
    return {"source_system": system,
            "mappings": _records(log[log.source_system == system][cols]),
            "notes": {t: n for (_, t), n in db.notes(system).items()},
            "structures": _records(shapes[shapes.source_system == system][["table_name", "filter", "group", "status", "source_file"]]),
            "code_values": _records(values[values.source_system == system][["code_name", "source_value", "target_value", "status"]])}


# Drafts: work in progress on the mapping page, kept on the server. Open like saving on this deployment:
# whoever names a source system sees its drafts, and whoever can open one can delete it. The admin sees all.
MAX_STATE = 900_000  # bytes of page state in a draft (the plans of every table, with their rankings): a form field carries up to 1 MB


def _writes():
    if not ALLOW_WRITES:
        raise HTTPException(403, "saving is switched off on this deployment (LIQ_API_ALLOW_WRITES)")


@app.get("/api/v1/drafts")
def drafts(source_system: str):
    """The drafts of one source system, newest first: which files, how large, last changed."""
    return db.list_drafts(_system(source_system))


@app.get("/api/v1/drafts/all", dependencies=[Depends(require_admin)])
def all_drafts():
    return db.list_drafts()


@app.post("/api/v1/drafts")
def start_draft(file: UploadFile, source_system: str = Form(...), state: str = Form(...), others=Depends(_others)):
    """Keep the files of an upload with where the reviewer has got to; {"id"} to go on with it later."""
    _writes()
    if len(state) > MAX_STATE:
        raise HTTPException(413, "the draft is too large to keep")
    files, bundle = [file, *(f for f, _ in others)], io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for i, f in enumerate(files):
            raw = f.file.read(MAX_UPLOAD + 1)
            if len(raw) > MAX_UPLOAD:
                raise HTTPException(413, f"file larger than {MAX_UPLOAD // 2**20} MB")
            z.writestr(str(i), raw)
    return {"id": db.add_draft(_system(source_system), [f.filename or f"file{i}.csv" for i, f in enumerate(files)], bundle.getvalue(), state)}


@app.put("/api/v1/drafts/{draft_id}")
def keep_draft(draft_id: int, state: str = Body(..., embed=True)):
    """Where the reviewer has got to now; the files of the draft stay as they are."""
    _writes()
    if len(state) > MAX_STATE:
        raise HTTPException(413, "the draft is too large to keep")
    if not db.set_draft_state(draft_id, state):
        raise HTTPException(404, "no such draft: it may have been deleted")
    return {"id": draft_id}


@app.get("/api/v1/drafts/{draft_id}")
def open_draft(draft_id: int):
    found = db.get_draft(draft_id)
    if found is None:
        raise HTTPException(404, "no such draft: it may have been deleted")
    system, files, _, state = found
    return {"id": draft_id, "source_system": system, "files": files, "state": state}


@app.get("/api/v1/drafts/{draft_id}/files/{n}")
def draft_file(draft_id: int, n: int):
    """One of a draft's files, as it was uploaded."""
    found = db.get_draft(draft_id)
    if found is None or not 0 <= n < len(found[1]):
        raise HTTPException(404, "no such file in this draft")
    with zipfile.ZipFile(io.BytesIO(found[2])) as z:
        return Response(z.read(str(n)), media_type="text/csv")


@app.delete("/api/v1/drafts/{draft_id}")
def discard_draft(draft_id: int):
    _writes()
    if not db.delete_draft(draft_id):
        raise HTTPException(404, "no such draft: it may have been deleted")
    return {"deleted": draft_id}


def _book(sheets):
    """{sheet name: DataFrame} as an Excel workbook, in bytes."""
    book = io.BytesIO()
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            for i, column in enumerate(frame.columns[:26]):  # wide enough to read without dragging
                width = max([len(str(column)), *(len(str(v)) for v in frame[column].head(200))], default=8)
                writer.sheets[name].column_dimensions[chr(65 + i)].width = min(max(width + 2, 10), 70)
            writer.sheets[name].freeze_panes = "A2"
    return book.getvalue()


XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_slug = lambda text: re.sub(r"[^A-Za-z0-9_-]+", "_", text)


@app.get("/api/v1/saved/specification")
def specification(source_system: str):
    """The mapping specification of one source system as an Excel workbook: what has been saved, with where
    each decision stands. One row per column of every target table the system has mappings for, filled or
    not; then the columns left out, the code values and the table choices. Read-only, like /saved.
    The Rule and Parameters columns hold each rule exactly, so the workbook can be read back (/specification/read)."""
    system = _system(source_system)
    return Response(_specification(system), media_type=XLSX,
                    headers={"Content-Disposition": f'attachment; filename="mapping_specification_{_slug(system)}.xlsx"'})


def _specification(system, approved=False):
    """The workbook in bytes. approved: only what is approved (the package for the ETL team)."""
    log, values, shapes = db.load_log(), db.load_value_log(), db.load_structures()
    live = lambda frame: frame[frame.status.isin(automap.LIVE)] if approved else frame
    mine, values, shapes, said = live(log[log.source_system == system]), live(values), live(shapes), db.notes(system)
    if mine.empty:
        raise HTTPException(404, f"nothing has been {'approved' if approved else 'saved'} for {system}")
    mappers, names_ = get_mappers(), _target_names()[0]
    by_target = {m.target: m for m in mine[mine.rule != SKIP].itertuples()}  # the last saved for a target stands
    rows = []
    for table in dict.fromkeys(t.split(".", 1)[0] for t in by_target):
        mapper = mappers.get(table)
        for target in (mapper.targets if mapper else [t for t in by_target if t.startswith(table + ".")]):
            m = by_target.get(target)
            rows.append({
                "Target table": table, "Target column": target.split(".", 1)[1], "Logical name": names_.get(target, ""),
                "Datatype": mapper.datatypes.get(target, "") if mapper else "", "Mandatory": "Y" if mapper and target in mapper.mandatory else "",
                "Key": "Y" if mapper and target in mapper.keys else "", "Code list": mapper.code_of.get(target, "") if mapper else "",
                "Source column(s)": ", ".join(m.sources) if m else "", "Rule": m.rule if m else "",
                "Parameters": json.dumps(m.params) if m and m.params else "",
                "How it is filled": rules.words(m.rule, list(m.sources), m.params) if m else "not mapped", "Note": said.get((system, target), ""),
                "Status": m.status if m else "", "Confidence when suggested": "" if m is None or pd.isna(m.confidence) else round(float(m.confidence), 2),
                "Source file": m.source_file if m else ""})
    left = mine[mine.rule == SKIP]
    codes = values[values.source_system == system]
    means = {(n, str(v)): d for m in mappers.values() for n, entries in m.codes.items() for v, d in entries.items()}
    chosen = shapes[shapes.source_system == system]
    sheets = {
        "Mappings": pd.DataFrame(rows),
        "Not migrated": pd.DataFrame({"Source column": [s[0] for s in left.sources], "Status": list(left.status), "Source file": list(left.source_file)}),
        "Code values": pd.DataFrame({"Code list": list(codes.code_name), "Source value": list(codes.source_value), "Target code": list(codes.target_value),
                                     "Meaning": [means.get((n, str(v)), "") for n, v in zip(codes.code_name, codes.target_value)], "Status": list(codes.status)}),
        "Table choices": pd.DataFrame({"Target table": list(chosen.table_name),
                                       "Rows": ["only rows where " + f["column"] + " is " + " or ".join(map(str, f["values"])) if f else "every row" for f in chosen["filter"]],
                                       "Repeating group": ["one row for each of " + " | ".join(", ".join(m) for m in g["members"]) if g else "" for g in chosen["group"]],
                                       "Status": list(chosen.status), "Source file": list(chosen.source_file)}),
        "About": pd.DataFrame({"": ["Source system", "Written", "Mappings saved", "Approved", "Approved automatically", "Waiting for an admin", "Rejected", "Model"],
                               " ": [system, time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), len(mine), int((mine.status == "approved").sum()),
                                     int((mine.status == "auto_approved").sum()), int((mine.status == "pending").sum()), int((mine.status == "rejected").sum()), _run()]}),
    }
    return _book(sheets)


# What a row of somebody else's mapping specification says -> the headings it is found under.
SPEC_ROLES = {
    "table": ["target table", "table", "target entity"],
    "target": ["target column", "target field", "target attribute", "target"],
    "sources": ["source column", "source columns", "source field", "source attribute", "source"],
    "transformation": ["transformation", "transformation rule", "mapping rule", "logic", "how it is filled"],
}
OWN = ("Target table", "Target column", "Source column(s)", "Rule", "Parameters")  # the headings of this app's own workbook


@app.post("/api/v1/specification/read")
def read_specification(file: UploadFile, roles: str = Form(""), sheet: str = Form("")):
    """A mapping specification read for the reviewer to bring into the page: one row per target column it fills,
    {"table", "column", "sources", "rule", "params", "instruction"}. This app's own workbook is read back exactly
    ("own": true). Any other layout (CSV or .xlsx) is read by its headings, proposed here and confirmed by the
    reviewer (roles: JSON {role: heading}): a row with no transformation and one source column is a copy
    (rule "copy"); a row with a transformation in words has no rule and an instruction for the rule builder.
    Nothing is stored, and nothing read here is checked against a file or a table: the page does that."""
    table, sheets = _sheet(file, sheet)
    d = automap.dictionary_table(table)
    if d.empty:
        raise HTTPException(422, "the file has no rows under its headings")
    out = {"headings": list(d.columns), "sheets": sheets, "sheet": (sheet if sheet in sheets else sheets[0]) if sheets else ""}
    if set(OWN) <= set(d.columns):
        rows = []
        for r in d[d["Rule"].str.strip() != ""].to_dict("records"):
            try:
                params = json.loads(r["Parameters"] or "{}")
            except ValueError:
                raise HTTPException(422, f"{r['Target column']}: its Parameters cannot be read")
            # ponytail: a source column with ", " in its own name does not survive the workbook; a sheet of exact rules if one turns up
            rows.append({"table": r["Target table"], "column": r["Target column"], "sources": [c for c in r["Source column(s)"].split(", ") if c],
                         "rule": r["Rule"], "params": params, "instruction": "", "note": r.get("Note", "")})
        return {**out, "own": True, "roles": {}, "rows": rows}
    chosen = {**automap.dictionary_roles(d, SPEC_ROLES),
              **{r: h for r, h in (_said(roles) if roles.strip() else {}).items() if r in SPEC_ROLES and (h in d.columns or h == "")}}
    get = lambda role: d[chosen[role]].astype(str).str.strip() if chosen.get(role) in d.columns else pd.Series("", index=d.index)
    rows = []
    for t, column, sources, text in zip(get("table"), get("target"), get("sources"), get("transformation")):
        text = " ".join(text.split())  # an instruction is one line
        if not t and "." in column:
            t, column = column.split(".", 1)  # TABLE.COLUMN under one heading
        sources = [c.strip() for c in re.split(r"[,;+\n]", sources) if c.strip()]
        if column and (sources or text):
            copy = not text and len(sources) == 1
            # ponytail: an instruction is cut at what the rule builder takes; a longer transformation needs a person
            # several source columns and no transformation: neither a rule nor an instruction, and the page says so
            said = f"{column}{' from ' + ', '.join(sources) if sources else ''}: {text}"[:MAX_LINE_CHARS] if text else ""
            rows.append({"table": t, "column": column, "sources": sources, "rule": "copy" if copy else "", "params": {}, "instruction": said, "note": ""})
    return {**out, "own": False, "roles": chosen, "rows": rows}


# ---- the package for the ETL team, from what is approved ---------------------------------------

def _stored_join(system, table):
    """How a table's rows were joined when its mappings were saved from several files, as sqlgen.joined takes it."""
    content = db.stored_upload(system, table)
    if not content or not content.startswith(b"PK"):
        return None
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        t = json.loads(z.read("manifest.json"))["tables"].get(table)
    return t and {"main": t["main"], "files": {h["object"]: {"from": h["from"], "on": h["on"]} for h in t["hops"]}}


@app.get("/api/v1/saved/package")
def package(source_system: str, dialect: str = "ansi"):
    """Everything the ETL team needs for one source system, in one zip, built from approved mappings only:
    the specification, one SQL file per target table (in the dialect asked for), the code crosswalks, and a
    README saying what is in it and what was left out. The SQL is built without a file, so it carries none
    of the notes about the data that the SQL of the mapping page has. Read-only, like /saved."""
    system = _system(source_system)
    if dialect not in sqlgen.DIALECTS:
        raise HTTPException(422, f"the SQL can be written for: {', '.join(sqlgen.DIALECTS)}")
    log = db.load_log()
    mine = log[(log.source_system == system) & (log.rule != SKIP)]
    live = mine[mine.status.isin(automap.LIVE)].drop_duplicates("target", keep="last")
    if live.empty:
        raise HTTPException(404, f"nothing has been approved for {system}")
    mappers, values = get_mappers(), db.approved_values(system)
    shapes = {s["table"]: s for s in db.approved_structures(system)}
    files, listed = {"specification.xlsx": _specification(system, approved=True)}, []
    for table, rows in live.groupby(live.target.str.split(".", n=1).str[0], sort=False):
        mapper = mappers.get(table)
        if mapper is None:
            listed.append(f"{table}: no longer a target table; no SQL written")
            continue
        chosen = sorted(({"target": r.target, "rule": r.rule, "sources": list(r.sources), "params": r.params} for r in rows.itertuples() if r.target in mapper.targets),
                        key=lambda a: mapper.targets.index(a["target"]))
        translate = {a["target"]: values[mapper.code_of[a["target"]]] for a in chosen if mapper.code_of.get(a["target"]) in values}
        spec = {k: shapes.get(table, {}).get(k) for k in ("filter", "group")}
        stage = lambda name: "stg_" + (re.sub(r"[^A-Za-z0-9]+", "_", Path(name).stem).strip("_").lower() or "file")
        staging, join, source = stage(rows.source_file.iloc[-1]), _stored_join(system, table), None
        heading = [f"Source system: {system}   Target table: {table}   From the {len(chosen)} approved mappings of this table.",
                   "Built without a file: nothing here was checked against data. The SQL of the mapping page says what a file's rows do."]
        unfilled = [t.split(".", 1)[1] for t in mapper.mandatory if t not in {a["target"] for a in chosen}]
        if unfilled:
            heading.append(f"NOT COMPLETE: no approved mapping fills the mandatory {', '.join(unfilled)}.")
        try:
            with sqlgen.speaking(dialect):
                if join:
                    stages = {o: stage(o) for o in [join["main"], *join["files"]]}
                    source = sqlgen.joined(stages, join, sorted(structure.used(spec, chosen)))
                    heading += [f"Staging table {name} is expected to hold the file of {o}" for o, name in stages.items()]
                text = sqlgen.statement(table, chosen, mapper.datatypes, staging, translate, heading, spec, [k.split(".", 1)[1] for k in mapper.keys], source)
        except ValueError as e:
            text = f"-- {table}: the SQL could not be written: {e}\n"
        files[f"sql/{table}.sql"] = text
        listed.append(f"{table}: {len(chosen)} of {len(mapper.targets)} columns" + (f"; mandatory not filled: {', '.join(unfilled)}" if unfilled else ""))
    means = {(n, str(v)): d for m in mappers.values() for n, entries in m.codes.items() for v, d in entries.items()}
    for name, pairs in values.items():
        files[f"crosswalks/{_slug(name)}.csv"] = pd.DataFrame({"source_value": list(pairs), "target_code": list(pairs.values()),
                                                               "meaning": [means.get((name, str(v)), "") for v in pairs.values()]}).to_csv(index=False)
    waiting = int((mine.status == "pending").sum())
    files["README.txt"] = "\n".join([
        f"Mapping package for source system {system}", f"Written {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by Dovetail; model {_run()}", "",
        "Built from APPROVED mappings only." + (f" {waiting} saved mappings still wait for an admin and are not in here." if waiting else ""), "",
        "specification.xlsx   what fills each target column, the code values and the table choices",
        f"sql/                 one INSERT ... SELECT per target table, written as {sqlgen.DIALECTS[dialect]}: {sqlgen._RUN[dialect]}",
        "crosswalks/          per code list, the source values and the target code each stands for (also inside the SQL)", "",
        "Target tables:", *[f"  {line}" for line in listed], "",
        "The SQL was built without a file. A reconciliation report (rows read, written, left out) comes from the mapping page, with a file.", ""])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="mapping_package_{_slug(system)}.zip"'})


@app.post("/api/v1/reconciliation")
def reconciliation(file: UploadFile, tables: str = Form(...), source_system: str = Form(""), source_object: str = Form(""), source_names: str = Form(""), reading: str = Form(""), others=Depends(_others)):
    """What happens to the rows of this file under this mapping, as an Excel workbook to keep with a load: per
    target table the rows read and written and why the two differ, and per filled column the rows its rule
    did not fit, the rows left blank and the values its declared type will not take. Nothing is stored."""
    _, _, jobs = _job(file, tables, source_object, others, source_names, reading)
    report = _check(jobs)
    per_table, per_column = [], []
    for j, r in zip(jobs, report["tables"]):
        join = (j["join"] or {}).get("files", {})
        out = j["out"]
        fits = {a["target"]: planner.describe(a, j["rows"])["misfits"]["count"] for a in j["chosen"]}
        per_table.append({
            "Target table": j["table"], "Rows in the file": int(len(j["src"]) - sum(f["extra_rows"] for f in join.values())),
            "Rows added by several partners": sum(f["extra_rows"] for f in join.values()),
            "Rows with no partner": "; ".join(f"{o}: {f['no_partner']}" for o, f in join.items()),
            "Rows read for this table": r["rows"], "Left out: blank key": r["blank_key"], "Left out: same as another row": r["duplicates"],
            "Rows written": r["written"], "Keys whose rows disagree": r["conflicts"],
            "Values that did not fit their rule": sum(fits.values()), "Values the declared type will not take": sum(m["count"] for m in r["type_misfits"].values()),
            "Mandatory values left blank": sum(r["blank_mandatory"].values()), "Mandatory columns not filled": ", ".join(t.split(".", 1)[1] for t in r["mandatory_unfilled"])})
        for a in j["chosen"]:
            column, unfit = a["target"].split(".", 1)[1], r["type_misfits"].get(a["target"], {})
            per_column.append({"Target table": j["table"], "Target column": column, "How it is filled": rules.words(a["rule"], list(a["sources"]), a["params"]),
                               "Rows written": r["written"], "Blank": _blank(out[column]), "Rows the rule did not fit": fits[a["target"]],
                               "Values the declared type will not take": unfit.get("count", 0), "Why": unfit.get("why", ""),
                               "For example": ", ".join(map(str, unfit.get("examples", [])))})
    about = pd.DataFrame({"": ["Source system", "File", "Written", "Source columns not used", "Model"],
                          " ": [source_system.strip(), " + ".join(jobs[0]["files"].values()) if jobs[0]["join"] else file.filename or "upload.csv",
                                time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), ", ".join(report["unused"]), _run()]})
    return Response(_book({"Tables": pd.DataFrame(per_table), "Columns": pd.DataFrame(per_column), "About": about}), media_type=XLSX)


# ---- for the admin: is everything up, and how far along is each source system ------------------

def _answers(url):
    """Whether a model server answers, in a few words."""
    if not url:
        return "not set up"
    try:
        with urllib.request.urlopen(url + "/health", timeout=3):
            return "answers"
    except Exception as e:
        return f"does not answer ({type(e).__name__})"


@app.get("/api/v1/waiting", dependencies=[Depends(require_admin)])
def _waiting():
    """What an admin changed that counts only once the models are retrained, in words; none: nothing waits.
    Target tables added or removed, logical names, lookalike columns, and approved mappings not learned from yet."""
    told = next((getattr(m, "told", None) for m in get_mappers().values()), None) or {"families": {}}  # models saved before this was kept
    out = []
    for how in ("added", "removed"):
        names_ = [t["table"] for t in _targets()["tables"] if t["waiting"] == how]
        out += [f"{t} ({how})" for t in names_] if len(names_) <= 3 else [f"{len(names_)} target tables {how}"]
    out += ["logical names changed"] if _names_listing()["pending"] else []
    if db.families() != told["families"]:
        out.append("lookalike columns changed")
    if db.setting("value_model", "linear") != told.get("value_model", "linear"):
        out.append("value model changed")
    new = len(set(db.approved_ids()) ^ set(told.get("approved", db.approved_ids())))
    return out + ([f"{new} approved mapping{'' if new == 1 else 's'} not learned from yet"] if new else [])


@app.get("/api/v1/status", dependencies=[Depends(require_admin)])
def status():
    """What the service is running on: the training in use and what waits for the next one, and whether the
    database and the two model servers answer."""
    counts = {s["source_system"]: s["mappings"] for s in db.source_systems()}  # the database answers, or there is no answer at all
    run = _run()
    return {"model_run": run, "trained": f"{run[:4]}-{run[4:6]}-{run[6:8]} {run[9:11]}:{run[11:13]} UTC" if re.match(r"\d{8}T\d{6}Z", run) else "",
            "tables": len(get_mappers()), "columns": sum(len(m.targets) for m in get_mappers().values()),
            "waiting": _waiting(),
            "services": [{"name": "Database", "state": "answers"}, {"name": "Rule builder (language model)", "state": _answers(describe.LLM_URL)},
                         {"name": "Logical names (embedding model)", "state": _answers(names.EMBED_URL)}],
            "saving": ALLOW_WRITES, "source_systems": len(counts), "mappings": sum(counts.values()), "drafts": len(db.list_drafts())}


@app.get("/api/v1/progress", dependencies=[Depends(require_admin)])
def progress():
    """How far along each source system is, per target table: of the table's columns how many are mapped (the
    last saved for a column stands; a rejected one does not count), approved or waiting, and which mandatory
    columns nothing fills yet."""
    log, mappers = db.load_log(), get_mappers()
    last = log[log.rule != SKIP].drop_duplicates(["source_system", "target"], keep="last") if len(log) else log
    out = []
    for (system, table), g in (last.groupby([last.source_system, last.target.str.split(".", n=1).str[0]], sort=True) if len(last) else ()):
        mapper, filled = mappers.get(table), set(g.target[g.status != "rejected"])
        out.append({"source_system": system, "table": table, "columns": len(mapper.targets) if mapper else None, "mapped": len(filled),
                    "approved": int(g.status.isin(automap.LIVE).sum()), "pending": int((g.status == "pending").sum()), "rejected": int((g.status == "rejected").sum()),
                    "mandatory_unfilled": [t.split(".", 1)[1] for t in mapper.mandatory if t not in filled] if mapper else []})
    return out


@app.post("/api/v1/login")
def login(req: Login):
    if not ADMIN_PASSWORD or not hmac.compare_digest(req.password.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "wrong password" if ADMIN_PASSWORD else "admin sign-in is not configured")
    expires = int(time.time()) + TOKEN_TTL
    return {"token": f"{expires}.{_sign(expires)}"}


@app.get("/api/v1/mappings", dependencies=[Depends(require_admin)])
def list_mappings():
    said, called = db.notes(), db.kept_source_names()
    return [{**m, "note": said.get((m["source_system"], m["target"]), ""),  # sources is a list and params an object in each record
             "names": {c: called[(m["source_system"], c)] for c in m["sources"] if (m["source_system"], c) in called}}
            for m in _records(db.load_log())]


# What an admin reviews, by the name in its URL: (set the status of many, delete many for good).
REVIEWED = {
    "mappings": (db.set_status, lambda ids: dict(zip(("deleted", "uploads_deleted"), db.delete_mappings(ids)))),
    "value-mappings": (db.set_value_status, lambda ids: {"deleted": db.delete_value_mappings(ids)}),
    "structures": (db.set_structure_status, lambda ids: {"deleted": db.delete_structures(ids)}),
}


def _reviewed(kind):
    if kind not in REVIEWED:
        raise HTTPException(404, f"nothing to review under {kind}")
    return REVIEWED[kind]


@app.post("/api/v1/{kind}/status", dependencies=[Depends(require_admin)])
def set_status(kind: str, req: Decision):
    """The same decision for many saved items, in one transaction."""
    _reviewed(kind)[0](req.ids, req.status)
    return {"updated": len(req.ids), "status": req.status}


@app.post("/api/v1/{kind}/delete", dependencies=[Depends(require_admin)])
def delete(kind: str, req: Ids):
    """Permanent. With a mapping go the table choice left without mappings and the stored upload
    nothing else was saved from. What the model already learned stays until the next retrain."""
    return _reviewed(kind)[1](req.ids)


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


@app.get("/api/v1/structures", dependencies=[Depends(require_admin)])
def list_structures():
    return _records(db.load_structures())


def _glossary():
    """The glossary in use: the repository's glossary.csv with the admin's edits on top. Each entry:
    {"short", "full" ("" = switched off), "origin" (mined / guess / manual, or admin when the file has no such
    entry), "edited" (an admin changed or added it)}. Applied to the matcher as a side effect."""
    file, edits = automap.glossary_file(), db.glossary_edits()
    rows = [{"short": s, "full": edits.get(s, file.get(s, ("",))[0]), "origin": file[s][1] if s in file else "admin", "edited": s in edits}
            for s in sorted(set(file) | set(edits))]
    automap.set_glossary({r["short"]: r["full"] for r in rows if r["full"]})
    return rows


_glossary()  # on start: the admin's edits are in force before the first request


def _rows(d):
    """A dictionary as the rows it is kept in: one {column, name, key, mandatory, datatype, length, refers} per column."""
    return [{"column": c, "name": n, "key": "Y" if c in d["key"] else "", "mandatory": "Y" if c in d["mandatory"] else "",
             "datatype": d["types"].get(c, ("", ""))[0], "length": d["types"].get(c, ("", ""))[1], "refers": d["refers"].get(c, "")} for c, n in d["names"].items()]


def _dictionaries():
    """Every source dictionary: where it comes from and what it says, for the admin page."""
    mine = db.dictionaries()
    return [{"object": o, "name": d["name"], "origin": "admin" if o in mine else "file", "columns": len(d["names"]),
             "key": d["key"], "mandatory": d["mandatory"], "refers": d["refers"], "rows": _rows(d)} for o, d in _source_names().items()]


class DictionaryRows(BaseModel):
    name: str = ""           # the source object's logical name
    rows: list[dict[str, str]]  # one per column, in the kept form
    copybook: str | None = None  # the COBOL copybook the rows were read from, kept to read the object's fixed-width files;
                                 # "" for a dictionary read from another file (the old copybook goes); None: an edit, it stays


def _keep(obj, name, rows, book=None):
    """Store a dictionary given as rows of the kept form, refused unless it names each column once and its links read object.column."""
    global _sources
    if not re.fullmatch(r"[A-Za-z0-9_]+", obj):
        raise HTTPException(422, "the source object's name must be letters, digits and underscores, such as customer_address")
    d = pd.DataFrame(rows, dtype=str).fillna("") if rows else pd.DataFrame()
    if "column" not in d or d["column"].str.strip().eq("").any() or d["column"].duplicated().any():
        raise HTTPException(422, "a dictionary needs a `column` column naming each column of the source object once")
    d = d.reindex(columns=list(automap.DICTIONARY), fill_value="").apply(lambda s: s.str.strip())
    bad = [v for v in d["refers"] if v and not re.fullmatch(r"[A-Za-z0-9_]+\.[^.\s]+", v)]
    if bad:
        raise HTTPException(422, f"refers must read object.column, such as customer.customer_id; got {', '.join(bad[:3])}")
    db.set_dictionary(obj, name.strip(), d.to_csv(index=False))
    if book is not None:
        db.set_setting(f"copybook:{obj}", book)
    _sources = _source_names()
    return _dictionaries()


def _said(roles):
    try:
        return TypeAdapter(dict[str, str]).validate_json(roles)
    except ValidationError:
        raise HTTPException(422, "roles is not valid")


@app.post("/api/v1/dictionaries/read", dependencies=[Depends(require_admin)])
def read_dictionary(file: UploadFile, roles: str = Form(""), sheet: str = Form("")):
    """A dictionary in whatever layout it came (CSV, or Excel .xlsx), read for the admin to confirm: its headings,
    which heading is proposed for what (the technical name, the logical name, key, mandatory, datatype, length,
    refers) and the rows as they would be kept. roles: the admin's own choice of headings, as JSON {role: heading};
    sheet: which sheet of a workbook (default: the first). A COBOL copybook (.cpy, .cbl, .cob) is read as one: each
    field with its name in words from the comment above it, its type and length; "copybook" holds its text, to be
    kept with the rows. Nothing is stored."""
    if (file.filename or "").lower().endswith(COPYBOOK):
        text = file.file.read(MAX_UPLOAD + 1).decode("utf-8", errors="replace")
        try:
            rows, labels = copybook.dictionary(text)
        except ValueError as e:
            raise HTTPException(422, f"{file.filename}: {e}")
        kept = [{"column": r["column"], "name": r["name"], "key": "", "mandatory": "", "datatype": r["datatype"], "length": r["length"], "refers": ""} for r in rows]
        return {"headings": [], "roles": {}, "rows": kept, "sheets": [], "sheet": "", "copybook": text,
                "labels": {c: len(v) for c, v in labels.items()}, "redefines": [x for lay in copybook.layouts(text) for x in lay["redefines"]]}
    return _read_dictionary(file, roles, sheet, automap.ROLES)


COPYBOOK = (".cpy", ".cbl", ".cob", ".copy")


def _dictionary_files(file, roles):
    """Source dictionaries read for the admin to confirm, as target tables are (_zip_tables): ({role: heading} as
    proposed or as given, every heading met, one row per file). The upload is files or a zip of them, one per
    source object, named after it (CUSTMAST.pdf, CUSTMAST_metadata.xlsx); CSV, Excel, PDF, Word or a copybook.
    Nothing is kept: the page keeps each one ticked (PUT /dictionaries/{object})."""
    _, members = _upload_files(file, (*documents.METADATA, ".csv", *COPYBOOK))
    given, proposed, headings, out, mine = _said(roles) if roles.strip() else {}, {}, [], [], _source_names()
    for path, size, read in members:
        name = Path(path).name
        obj = _table_of(name, META_SUFFIX)
        row = {"file": name, "object": obj, "rows": [], "replaces": obj in mine, "problem": "", "prose": False}
        out.append(row)
        try:
            if size > UPLOAD_MB * 2**20:
                raise ValueError(f"larger than {UPLOAD_MB} MB")
            if not obj:
                raise ValueError("its name gives no source object")
            if name.lower().endswith(COPYBOOK):
                text = read().decode("utf-8", errors="replace")
                rows, labels = copybook.dictionary(text)
                if not rows:  # else Keep is refused for want of a `column` column, which says nothing about why
                    raise ValueError("no field was read from the copybook: every field is under a REDEFINES, or its lines are not in COBOL's columns")
                row.update(copybook=text, labels=len(labels), redefines=[x for lay in copybook.layouts(text) for x in lay["redefines"]], rows=[{"column": r["column"], "name": r["name"], "key": "", "mandatory": "", "datatype": r["datatype"],
                                                                     "length": r["length"], "refers": ""} for r in rows])
                continue
            if not name.lower().endswith((*documents.METADATA, ".csv")):
                raise ValueError("not a CSV, an Excel workbook (.xlsx), a PDF, a Word document (.docx) or a copybook")
            sheets = {s: automap.dictionary_table(t) for s, t in documents.tables(name, read()).items()}
            try:
                at, roles_at = _best_sheet(sheets, given, automap.ROLES)
            except ValueError:
                row["prose"] = _prose(name)
                raise
            headings += [h for h in sheets[at].columns if h not in headings]
            proposed = proposed or roles_at
            row["rows"] = automap.dictionary_rows(sheets[at], roles_at)
        except ValueError as e:
            row["problem"] = str(e)
    return given or proposed, headings, out


@app.post("/api/v1/dictionaries/files/read", dependencies=[Depends(require_admin)])
def read_dictionary_files(file: list[UploadFile], roles: str = Form("")):
    """Several source dictionaries read for the admin to confirm: which heading is which (once, for every file), and
    per file its source object, its columns, and what does not fit. Nothing is kept."""
    chosen, headings, files = _dictionary_files(file, roles)
    return {"roles": {r: chosen.get(r, "") for r in automap.ROLES}, "headings": headings, "files": files}


@app.post("/api/v1/documents/fields", dependencies=[Depends(require_admin)])
def document_fields(file: list[UploadFile], name: str = Form(...)):
    """The fields a PDF or Word document describes in prose, as the language model reads them, in the background
    ("job": ask /documents/fields/{job}): {"rows": [{column, name, datatype, length}], "done", "message"}. file: the
    upload as it was read (files, or a zip of them); name: the document of it to read. Only names the document has
    word for word are kept; the admin checks every row before anything is kept."""
    if not _prose(name):
        raise HTTPException(422, "the model reads PDF and Word documents only" if describe.LLM_URL else "the language model is not set up on this server")
    _, members = _upload_files(file, (*documents.METADATA, ".csv", *COPYBOOK))
    found = next((read for path, size, read in members if Path(path).name == name), None)
    if found is None:
        raise HTTPException(404, f"{name} is not in the upload")
    try:
        text = documents.text(name, found())
    except Exception:
        raise HTTPException(400, f"could not read {name}")
    if not text.strip():
        raise HTTPException(422, "the document has no text to read (a scanned one would need OCR first)")
    if sum(not s["done"] for s in _describing.values()) >= MAX_WAITING:
        raise HTTPException(429, "the model is busy with other requests: try again in a minute")
    job, state = os.urandom(8).hex(), {"rows": [], "done": False, "message": ""}
    _describing[job] = state
    threading.Thread(target=_read_fields, args=(state, text), daemon=True).start()
    return {"job": job}


def _read_fields(state, text):
    with _one_at_a_time:
        try:
            state["rows"] = describe.fields(text)
            if not state["rows"]:
                state["message"] = "the model found no fields in the document"
        except Exception as e:  # never leave the page waiting on a job that died
            state["message"] = f"the model did not answer ({e})"
        finally:
            state["done"] = True


@app.get("/api/v1/documents/fields/{job_id}", dependencies=[Depends(require_admin)])
def document_fields_job(job_id: str):
    if job_id not in _describing or "rows" not in _describing[job_id]:
        raise HTTPException(404, "no such request (the server may have restarted): ask again")
    return _describing[job_id]


@app.get("/api/v1/source-objects")
def source_objects():
    """The source objects a dictionary describes, by name only (no columns): offered on the mapping page before a
    file is read, as the copybooks are."""
    get_mappers()
    return [{"object": o, "name": d["name"]} for o, d in (_sources or {}).items()]


@app.get("/api/v1/copybooks")
def copybooks():
    """The source objects that have a copybook, whose fixed-width files can be read, and the code pages there are."""
    return {"objects": [{"object": o, "name": d["name"]} for o, d in (_sources or {}).items() if d.get("labels") is not None],
            "code_pages": copybook.CODE_PAGES, "record_formats": copybook.RECORD_FORMATS, "floats": copybook.FLOATS}


def _sheet(file, sheet):
    """(one table of an uploaded CSV, workbook, PDF or Word document, read without headings; the file's sheets or
    tables, none for a CSV)."""
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD // 2**20} MB")
    try:
        found = documents.tables(file.filename, raw)
    except ValueError as e:
        raise HTTPException(400, f"{file.filename or 'the file'}: {e} (a CSV, an Excel workbook (.xlsx), a PDF or a Word document (.docx) is read)")
    if not found:
        raise HTTPException(422, "the file has no table")
    sheets = [] if documents.kind(file.filename, raw) == ".csv" else list(found)
    return found[sheet if sheet in found else next(iter(found))], sheets


def _read_dictionary(file, roles, sheet, known):
    table, sheets = _sheet(file, sheet)
    d = automap.dictionary_table(table)
    if d.empty:
        raise HTTPException(422, "the file has no rows under its headings")
    proposed = automap.dictionary_roles(d, known)
    chosen = {**proposed, **{r: h for r, h in (_said(roles) if roles.strip() else {}).items() if r in known and (h in d.columns or h == "")}}
    return {"headings": list(d.columns), "roles": chosen, "rows": automap.dictionary_rows(d, chosen), "sheets": sheets, "sheet": (sheet if sheet in sheets else sheets[0]) if sheets else ""}


@app.put("/api/v1/dictionaries/{obj}", dependencies=[Depends(require_admin)])
def keep_dictionary(obj: str, req: DictionaryRows):
    """Keep a dictionary given as rows: what read_dictionary proposed and the admin confirmed, or a kept one
    with its links, keys and mandatory marks changed. It replaces the dictionary of the same object."""
    return _keep(obj, req.name, req.rows, req.copybook)


@app.get("/api/v1/dictionaries", dependencies=[Depends(require_admin)])
def dictionaries():
    return _dictionaries()


@app.post("/api/v1/dictionaries", dependencies=[Depends(require_admin)])
def upload_dictionary(file: UploadFile, object: str = Form(...), name: str = Form("")):
    """Keep a source object's dictionary: a CSV with a `column` column and, as far as it says, `name` (the
    logical name), `key` and `mandatory` (any mark), and `refers` (object.column: the column of another
    object this one points at, which is what lets their files be joined). In force for the next file;
    it replaces a dictionary of the same object, the repository's included."""
    raw = file.file.read(MAX_UPLOAD + 1)
    try:
        d = automap.read_source(raw).fillna("")  # separated by commas, |, ; or tabs, as a data file is
    except Exception as e:
        log.warning("could not read dictionary %s as CSV: %.300s", file.filename, e)
        raise HTTPException(400, f"could not read the dictionary as CSV: {e}")
    if len(raw) > MAX_UPLOAD or "column" not in d or d.empty:
        raise HTTPException(422, "a dictionary needs a `column` column naming each column of the source object once")
    return _keep(object.strip(), name, d.to_dict("records"))


@app.delete("/api/v1/dictionaries/{obj}", dependencies=[Depends(require_admin)])
def remove_dictionary(obj: str):
    """Forget an admin's dictionary: the object goes back to the repository's file, or disappears."""
    global _sources
    if obj not in db.dictionaries():
        raise HTTPException(404, f"no uploaded dictionary for {obj}")
    db.set_dictionary(obj)
    _sources = _source_names()
    return _dictionaries()


# ---- target tables on the page ----------------------------------------------------------------

def _origin(table):
    return "uploaded" if table in db.targets() else "demo" if table in automap.synthetic() else "repository"


def _targets():
    """Every target table there is to train on, with where it comes from, and whether the demo schema is on.
    A table uploaded since the last training is listed as waiting: it is offered once the model is retrained."""
    log = db.load_log()
    saved = log.target.str.split(".", n=1).str[0].value_counts().to_dict() if len(log) else {}
    trained, mine = get_mappers(), db.targets()
    listed = [{"table": t, "origin": _origin(t), "columns": len(m.targets), "mappings": int(saved.get(t, 0)), "waiting": ""} for t, m in trained.items()]
    listed += [{"table": t, "origin": "uploaded", "columns": len(pd.read_csv(io.StringIO(f["dictionary"]))), "mappings": 0, "waiting": "added"} for t, f in mine.items() if t not in trained]
    told = _repeats_set()
    for row in listed:
        row["data"] = _has_data(mine[row["table"]]) if row["table"] in mine else True  # an uploaded table may have its names only
        row["repeats"] = {"learned": getattr(trained.get(row["table"]), "repeats", None), "set": told.get(row["table"])}
    for row in listed:
        if row["origin"] == "uploaded" and row["table"] not in mine:
            row["waiting"] = "removed"
        if row["origin"] == "demo" and db.setting("demo_schema", "on") != "on":
            row["waiting"] = "removed"
    return {"demo": db.setting("demo_schema", "on") == "on", "tables": listed, "zip": {"files": MAX_ZIP_FILES, "mb": UPLOAD_MB}}


@app.get("/api/v1/targets", dependencies=[Depends(require_admin)])
def target_tables():
    return _targets()


UNDECIDED = re.compile(r"(?i)^(tbd|tbc|to be decided|\?)$")  # a datatype not yet decided in the specification


def _target(table, name, said, frame, codes, spec=""):
    """What is kept of an uploaded target table (db.set_target), from its dictionary in the kept form, its data
    and its code lists (code_name, code_value, description; or None). ValueError says what does not fit."""
    if "column" not in said or said.empty or said["column"].str.strip().eq("").any() or said["column"].duplicated().any():
        raise ValueError("the dictionary must name each column of the table once")
    missing, extra = [c for c in said["column"] if c not in frame.columns], [c for c in frame.columns if c not in set(said["column"])]
    if missing or extra:
        raise ValueError("the data and the dictionary must have the same columns"
                         + (f"; not in the data: {', '.join(missing[:6])}" if missing else "") + (f"; not in the dictionary: {', '.join(extra[:6])}" if extra else ""))
    get = lambda c: said[c].str.strip() if c in said else pd.Series("", index=said.index)
    typed = [f"{t}({n})" if t and n else t or "VARCHAR(4000)" for t, n in zip(get("datatype").str.replace(UNDECIDED, "", regex=True), get("length"))]  # no declared type: text
    dictionary = pd.DataFrame({"table": table, "column": said["column"], "datatype": typed, "code_name": get("code"), "mandatory": get("mandatory"),
                               "key": get("key"), "name": get("name"), "long": get("long"), "comments": get("comments"),  # both in the column's document
                               "status": get("status"), "default": get("default"), "hint": get("hint")})
    if not dictionary["key"].eq("Y").any() and "ROW_ID" in set(dictionary["column"]):  # no key marked: ROW_ID identifies a row, as in BaNCS
        dictionary.loc[dictionary["column"] == "ROW_ID", "key"] = "Y"
    used = set(dictionary.code_name) - {""}
    if used - (set(codes.code_name) if codes is not None else set()):
        raise ValueError(f"no values given for the code lists the dictionary names: {', '.join(sorted(used - (set(codes.code_name) if codes is not None else set()))[:6])}")
    return {"name": name.strip(), "data": frame[list(said["column"])].to_csv(index=False), "dictionary": dictionary.to_csv(index=False),
            "codes": codes[["code_name", "code_value", "description"]].to_csv(index=False) if codes is not None and len(codes) else "", "spec": spec.strip()[:describe.SPEC_CHARS]}


MAX_ZIP_FILES, SAMPLE_ROWS = 60, 1000  # a zip holds at most this many files; of a table's data this many rows are kept
UPLOAD_MB = 50  # an upload of target tables, and each file in it: to be confirmed with a real file through Vercel (ML_NOTES.md)
_zip_sheets = {}  # ponytail: the sheets of the last few zips read, by what the zip is; in this process only, so a restart reads again


def _workbook(name, read, mark):
    """{sheet or table: its table under its headings} of one workbook, PDF or Word document of an upload; ValueError
    if it cannot be read."""
    sheets = _zip_sheets.setdefault(mark, {})
    if name not in sheets:
        try:
            sheets[name] = {s: automap.dictionary_table(t) for s, t in documents.tables(name, read()).items()}
        except ValueError as e:
            sheets[name] = str(e)
    if isinstance(sheets[name], str):
        raise ValueError(sheets[name])
    return sheets[name]


def _best_sheet(sheets, given, known):
    """(the sheet or table that is the dictionary: where most roles find a heading, {role: heading} there), as
    proposed, or as given where the heading is there; ValueError if none names each column once."""
    found = {s: {**automap.dictionary_roles(d, known), **{r: h for r, h in given.items() if r in known and (h in d.columns or h == "")}}
             for s, d in sheets.items() if not d.empty}
    found = {s: r for s, r in found.items() if r["column"] and (not given.get("column") or r["column"] == given["column"])}
    if not found:
        raise ValueError("no sheet or table is a dictionary" + (f": none has the heading {given['column']}" if given.get("column") else ": none has a heading that names each column once"))
    at = max(found, key=lambda s: sum(bool(h) for h in found[s].values()))
    return at, found[at]


def _prose(name):
    """Whether the model may read a file's fields from its words: a PDF or Word document, with the model there."""
    return bool(describe.LLM_URL) and name.lower().endswith(documents.DOCUMENTS)


NO_DATA = "No data yet: added with its columns, types, names and code lists; suggestions for it rest on names until its data is added."
VERSION = re.compile(r"[\s_\-]*v\d+(\.\d+)*$", re.I)  # IDS_GBP_BP_ADDRESS_V1.5
IDS_PREFIX = re.compile(r"^IDS_[A-Za-z0-9]+_", re.I)  # an interface specification's name: IDS_<system>_<table>
META_SUFFIX = re.compile(r"[\s_\-.]*(meta[\s_\-]?data|meta|data[\s_\-]?dictionary|dictionary|dict|schema)$", re.I)  # ACCOUNT_MASTER_metadata
DATA_SUFFIX = re.compile(r"[\s_\-.]*(data|sample)$", re.I)  # ACCOUNT_MASTER_data


def _table_of(name, suffix):
    """The table a file is for: its name without the extension and a suffix such as _metadata or _data."""
    stem = Path(name).stem
    if suffix is META_SUFFIX:  # a workbook: the table is named as its data file is (BP_ADDRESS.csv)
        stem = IDS_PREFIX.sub("", VERSION.sub("", META_SUFFIX.sub("", stem)))
    return re.sub(r"\W+", "_", suffix.sub("", stem)).strip("_")


def _upload_files(uploads, kinds):
    """(the uploads' bytes together, [(name, size, read)]): each file itself, or the files of a zip of them. Several
    files may be chosen at once. kinds: the suffixes the upload is for (".csv", documents.METADATA, ...), said in a
    refusal; a file that is no zip passes when it is a CSV upload or has one of them."""
    said = list(dict.fromkeys(documents.WORDS.get(k, "a COBOL copybook") for k in kinds))
    refuse = HTTPException(400, f"could not read the file: it must be {', '.join(said[:-1]) + ' or ' if len(said) > 1 else ''}{said[-1]}, or a zip of them")
    raws, members = [], []
    for upload in uploads:
        raw = upload.file.read(UPLOAD_MB * 2**20 + 1)
        raws.append(raw)
        if sum(map(len, raws)) > UPLOAD_MB * 2**20:
            raise HTTPException(413, f"the upload is too large: at most {UPLOAD_MB} MB and {MAX_ZIP_FILES} files")
        alone = [(Path(upload.filename or "").name, len(raw), lambda raw=raw: raw)]
        if raw[:2] != b"PK":  # no zip, and so no workbook either
            if ".csv" not in kinds and not alone[0][0].lower().endswith(kinds):
                raise refuse
            members += alone
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            raise refuse
        inside = [i for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename and not Path(i.filename).name.startswith((".", "~$"))]
        # a workbook is itself a zip: it is one file, not the parts it is made of
        members += alone if "[Content_Types].xml" in z.namelist() else [(i.filename, i.file_size, lambda i=i, z=z: z.read(i)) for i in inside]
    if len(members) > MAX_ZIP_FILES or sum(size for _, size, _ in members) > 4 * UPLOAD_MB * 2**20:  # sizes as the zip declares them: nothing is unpacked before this
        raise HTTPException(413, f"the upload is too large: at most {UPLOAD_MB} MB and {MAX_ZIP_FILES} files")
    return b"".join(raws), sorted(members, key=lambda m: m[0])


def _has_data(t):
    """Whether a kept uploaded table has rows of data, or only its columns."""
    return len(pd.read_csv(io.StringIO(t["data"]), dtype=str)) > 0


def _target_half(d):
    """A specification's sheet without its "Source information" half: the headings from SOURCE SYSTEM on."""
    names = [re.sub(r"\s+", " ", str(c)).strip().upper() for c in d.columns]
    return d.iloc[:, :names.index("SOURCE SYSTEM")] if "SOURCE SYSTEM" in names else d


def _same_names(wanted, given):
    """{given column: wanted column} for the columns that are the same but for case and spaces (TLPHN_NUM_Mobile)."""
    key = lambda c: re.sub(r"\s+", "", str(c)).upper()
    want = {key(c): c for c in wanted}
    return {c: want[key(c)] for c in given if key(c) in want}


def _zip_tables(file, roles):
    """Target tables from their metadata, read: ({role: heading} as proposed or as given, every heading met, one
    row per file). The upload is a workbook or a zip of them, one per table, named after it (ACCOUNT_MASTER.xlsx,
    ACCOUNT_MASTER_metadata.xlsx). The dictionary is the sheet where most roles find a heading; a code list is
    made of the values a column may take, under the name its row gives. The data comes on its own, as CSV
    (_data_tables); a sheet holding it under the dictionary's column names is taken too. A table with no data
    is added on its names ("note" says so), or keeps the data it has. roles: the admin's, applied to every
    file. A file that does not fit says why in "problem" and has no "keep"."""
    raw, members = _upload_files(file, documents.METADATA)
    given, proposed, headings, out, existing = _said(roles) if roles.strip() else {}, {}, [], [], db.targets()
    mark = hashlib.sha256(raw).hexdigest()
    for old in [m for m in _zip_sheets if m != mark][:-2]:
        del _zip_sheets[old]
    for path, size, read in members:
        name = Path(path).name
        table = _table_of(name, META_SUFFIX)
        row = {"file": name, "table": table, "columns": 0, "rows": 0, "kept": 0, "code_lists": 0, "replaces": table in existing, "problem": "", "note": ""}
        out.append(row)
        try:
            if name.lower().endswith(".csv"):
                raise ValueError("a CSV: data files are added under Add data, once the table's metadata is here")
            if not name.lower().endswith(documents.METADATA):
                raise ValueError("not an Excel workbook (.xlsx), a PDF or a Word document (.docx)")
            if size > UPLOAD_MB * 2**20:
                raise ValueError(f"larger than {UPLOAD_MB} MB")
            if not table:
                raise ValueError("its name gives no table name")
            if _origin(table) != "uploaded" and table in get_mappers():
                row["replaces"] = _origin(table)  # "repository" or "demo": the page asks before replacing it
            sheets = {s: _target_half(d) for s, d in _workbook(path, read, mark).items()}
            try:
                at, roles_at = _best_sheet(sheets, given, automap.TARGET_ROLES)
            except ValueError:
                row["prose"] = _prose(name)  # its fields may be in sentences: the page offers the model's reading
                raise
            headings += [h for h in sheets[at].columns if h not in headings]
            proposed = proposed or roles_at
            said = pd.DataFrame(automap.dictionary_rows(sheets[at], roles_at), dtype=str).fillna("")
            row["columns"] = len(said)
            row["detail"] = {"columns": said[["column", "name", "datatype", "length", "code"]].to_dict("records"), "codes": {}}
            # a sheet holding the data, if there is one: most of the dictionary's columns among its headings. A change
            # log, a sign-off or a list of codes is no data sheet, and is passed over.
            others = [d for s, d in sheets.items() if s != at and len(d) and len(_same_names(said["column"], d.columns)) >= 0.5 * len(said)]
            kept = pd.read_csv(io.StringIO(existing[table]["data"]), dtype=str).fillna("") if table in existing else None
            if others:  # the one nearest the dictionary's columns; one that does not fit is reported, not passed over
                data = max(others, key=lambda d: len(set(said["column"]) & set(d.columns)))
            elif kept is not None and list(kept.columns) == list(said["column"]) and len(kept):
                data, row["note"] = kept, "Keeps the data it has."
            else:
                gone = kept is not None and len(kept)
                data, row["note"] = pd.DataFrame(columns=list(said["column"])), ("Its data does not fit the new columns and is dropped: add it again. " if gone else "") + NO_DATA
            log = db.load_log()
            lost = sorted({t.split(".", 1)[1] for t in (log.target if len(log) else []) if t.startswith(table + ".")} - set(said["column"]))
            if lost:
                row["note"] += f" Saved mappings fill columns this metadata does not have: {', '.join(lost[:6])}."
            row["rows"], row["kept"] = len(data), min(len(data), SAMPLE_ROWS)
            listed = []  # (code list, value, label): a Code Value Domain with its Code Value Number, or a specification's VALID VALUES
            for i, (column, named, text) in enumerate(zip(said["column"], said["code"], said["allowed"])):
                name, pairs = (named, automap.allowed_values(text)) if named else automap.spec_code_list(text)
                if len(pairs) < 2:  # the values are in a sheet of their own: Profession, SUB_GROUP, or one named after the column
                    sheet, pairs = automap.sheet_code_list(sheets, column, text.strip(), name)
                    name = name or sheet
                if name and len(pairs) >= 2:  # a list with no name is not made a code list (as the user chose)
                    said.loc[said.index[i], "code"] = name
                    listed += [(name, v, means) for v, means in pairs]
            codes = pd.DataFrame(listed, columns=["code_name", "code_value", "description"]).drop_duplicates(["code_name", "code_value"])
            row["code_lists"] = codes.code_name.nunique()
            row["detail"]["codes"] = {c: [f"{v} = {means}" if means else v for v, means in zip(g.code_value, g.description)] for c, g in codes.groupby("code_name")}
            row["keep"] = _target(table, "", said, data.sample(row["kept"], random_state=0).sort_index(), codes)
        except ValueError as e:
            row["problem"] = str(e)
    return given or proposed, headings, out


def _data_tables(file, pairs=None):
    """Data for target tables already kept: one row per CSV of the upload (a CSV, or a zip of them), with its
    columns and the table it is guessed to be for, by name (ACCOUNT_MASTER.csv, ACCOUNT_MASTER_data.csv;
    "" when none fits). pairs: {file: table} as the admin confirmed them; a file is then checked against its
    table's metadata (exactly the same columns) and "keep" is what is stored. Of the rows SAMPLE_ROWS are kept."""
    _, members = _upload_files(file, (".csv",))
    existing, out = db.targets(), []
    for path, size, read in members:
        name = Path(path).name
        plain = _table_of(name, re.compile(r"(?!)"))  # CUSTOMER_DATA.csv is the table CUSTOMER_DATA if there is one, else CUSTOMER
        guess = plain if plain in existing else _table_of(name, DATA_SUFFIX)
        row = {"file": name, "guess": guess if guess in existing else "", "table": "", "columns": [], "rows": 0, "kept": 0, "problem": "", "dropped": []}
        out.append(row)
        try:
            if not name.lower().endswith(".csv"):
                raise ValueError("not a CSV: metadata workbooks are added under Add metadata")
            if size > UPLOAD_MB * 2**20:
                raise ValueError(f"larger than {UPLOAD_MB} MB")
            try:
                data = automap.read_source(read())
            except Exception:
                raise ValueError("could not be read as a CSV")
            if data.empty:
                raise ValueError("has no data rows")
            row.update(columns=list(data.columns), rows=len(data), kept=min(len(data), SAMPLE_ROWS))
            if pairs is None:
                continue
            table = row["table"] = pairs.get(name, "")
            if table not in existing:
                raise ValueError("no table chosen for it" if not table else f"no uploaded target table is called {table}")
            t = existing[table]
            said = pd.read_csv(io.StringIO(t["dictionary"]), dtype=str, **automap.TEXT_ONLY).fillna("").rename(columns={"code_name": "code"})
            same = _same_names(said["column"], data.columns)
            row["dropped"] = [c for c in data.columns if c not in same]  # load-control columns and the like: not the table's
            data = data[list(same)].rename(columns=same)
            codes = pd.read_csv(io.StringIO(t["codes"]), dtype=str).fillna("") if t["codes"] else None
            row["keep"] = {**t, "data": _target(table, t["name"], said, data.sample(row["kept"], random_state=0).sort_index(), codes, t["spec"])["data"]}
        except ValueError as e:
            row["problem"] = str(e)
    return out


@app.post("/api/v1/targets/data/read", dependencies=[Depends(require_admin)])
def read_target_data(file: list[UploadFile]):
    """Data CSVs, read for the admin to pair with the uploaded target tables: per file its columns and the table
    its name suggests, and per table its columns and whether it has data. Nothing is kept."""
    tables = {t: {"columns": list(pd.read_csv(io.StringIO(f["dictionary"]), dtype=str)["column"]), "data": _has_data(f)} for t, f in sorted(db.targets().items())}
    return {"files": [{k: v for k, v in f.items() if k != "keep"} for f in _data_tables(file)], "tables": tables, "sample_rows": SAMPLE_ROWS}


@app.post("/api/v1/targets/data", dependencies=[Depends(require_admin)])
def upload_target_data(file: list[UploadFile], pairs: str = Form(...)):
    """Keep the data of each file for the table the admin paired it with ({file: table}, JSON), replacing what
    the table had. A file whose columns are not exactly its table's is left out, with the reason. Learned
    from once the model is retrained."""
    try:
        chosen = TypeAdapter(dict[str, str]).validate_json(pairs)
    except ValidationError:
        raise HTTPException(422, "pairs is not valid")
    if len(set(chosen.values())) < len(chosen):
        raise HTTPException(422, "a table can be given the data of one file only")
    files = [f for f in _data_tables(file, chosen) if f["file"] in chosen]
    for f in files:
        if "keep" in f:
            db.set_target(f["table"], f["keep"])
    return {**_targets(), "added": [f["table"] for f in files if "keep" in f], "left_out": [{"file": f["file"], "problem": f["problem"]} for f in files if "keep" not in f],
            "dropped": {f["table"]: f["dropped"] for f in files if "keep" in f and f["dropped"]}}


@app.post("/api/v1/targets/zip/read", dependencies=[Depends(require_admin)])
def read_target_zip(file: list[UploadFile], roles: str = Form("")):
    """Several target tables in one zip, read for the admin to confirm: which heading is which (once, for every
    file), and per file its table, what was found, and what does not fit. Nothing is kept."""
    chosen, headings, files = _zip_tables(file, roles)
    return {"roles": {r: chosen.get(r, "") for r in automap.TARGET_ROLES}, "headings": headings, "files": [{k: v for k, v in f.items() if k != "keep"} for f in files],
            "sample_rows": SAMPLE_ROWS}  # "detail" of a file: its columns and the values of its code lists, to look at before adding


@app.post("/api/v1/targets/zip", dependencies=[Depends(require_admin)])
def upload_target_zip(file: list[UploadFile], roles: str = Form(...), tables: str = Form("")):
    """Keep the tables of the zip that fit, read with the headings the admin confirmed; an uploaded table of
    the same name is replaced. tables: a JSON list of the ones wanted (default: every one that fits).
    {"added": [tables], "left_out": [{"file", "problem"}]} with the target tables. They are learned from, and
    offered, once the model is retrained."""
    try:
        wanted = set(TypeAdapter(list[str]).validate_json(tables)) if tables.strip() else None
    except ValidationError:
        raise HTTPException(422, "tables is not valid")
    _, _, files = _zip_tables(file, roles)
    for f in files:
        if "keep" in f and wanted is not None and f["table"] not in wanted:
            del f["keep"]
            f["problem"] = "not chosen"
    for f in files:
        if "keep" in f:
            db.set_target(f["table"], f["keep"])
    return {**_targets(), "added": [f["table"] for f in files if "keep" in f], "left_out": [{"file": f["file"], "problem": f["problem"]} for f in files if "keep" not in f]}


REPEATS = {"yes": True, "no": False}


def _repeats_set():
    """{table: True / False}: whether a table holds several rows per parent (one per address of a customer), as an
    admin set it where the target data says otherwise; the tables not set go by what training learned."""
    return {t: REPEATS[db.setting(f"repeats:{t}")] for t in get_mappers() if db.setting(f"repeats:{t}") in REPEATS}


@app.put("/api/v1/targets/{table}/repeats", dependencies=[Depends(require_admin)])
def set_repeats(table: str, several: bool | None = Body(None, embed=True)):
    """Whether a table takes repeating groups of a source row (several rows per parent), in place of what its
    data showed at training; None goes back to that. Used from the next suggestion: no retrain."""
    get_mapper(table)
    db.set_setting(f"repeats:{table}", "" if several is None else "yes" if several else "no")
    return _targets()


@app.delete("/api/v1/targets/{table}", dependencies=[Depends(require_admin)])
def remove_target(table: str):
    """Remove an uploaded target table, refused while anything saved fills it: delete its mappings first.
    It stops being offered once the model is retrained."""
    if table not in db.targets():
        raise HTTPException(404, f"{table} is not an uploaded target table")
    log = db.load_log()
    held = int(log.target.str.startswith(table + ".").sum()) if len(log) else 0
    if held:
        raise HTTPException(409, f"{held} saved mappings fill {table}: delete them on the review lists first")
    db.set_target(table)
    return _targets()


@app.put("/api/v1/targets/demo", dependencies=[Depends(require_admin)])
def set_demo(on: bool = Body(..., embed=True)):
    """Switch the built-in demo tables on or off, from the next training. Refused when switching them off
    would leave nothing to train on."""
    if not on and not (automap.load_tables(TARGET_DIR) if Path(TARGET_DIR).is_dir() else {}) and not _extra_dirs():
        raise HTTPException(422, "there is no other target table: upload one before switching the demo tables off")
    db.set_setting("demo_schema", "on" if on else "off")
    return _targets()


class TargetRows(BaseModel):
    name: str = ""
    rows: list[dict[str, str]]  # one per column: column, and as far as known name, datatype, length, key, mandatory


@app.put("/api/v1/targets/{table}", dependencies=[Depends(require_admin)])
def keep_target(table: str, req: TargetRows):
    """Keep a target table from its columns given as rows (as the model read them from a document, and an admin
    checked): added with no data, or keeping the data it has when its columns are the same. Its data comes under
    Add data; it is offered once the model is retrained."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", table):
        raise HTTPException(422, "a table's name must be letters, digits and underscores")
    said = pd.DataFrame(req.rows, dtype=str).fillna("") if req.rows else pd.DataFrame(columns=["column"])
    said = said.apply(lambda s: s.str.strip()) if len(said) else said
    kept = db.targets().get(table)
    data = pd.read_csv(io.StringIO(kept["data"]), dtype=str).fillna("") if kept else None
    if data is None or list(data.columns) != list(said.get("column", [])):
        data = pd.DataFrame(columns=list(said.get("column", [])))
    try:
        db.set_target(table, _target(table, req.name, said, data, None))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _targets()


# ---- what reviewers did with what was suggested ------------------------------------------------

BANDS = (("80% and above", 0.8), ("60% to 80%", 0.6), ("under 60%", 0.0))


@app.get("/api/v1/changes", dependencies=[Depends(require_admin)])
def changes():
    """What was suggested against what was saved, from every save since suggestions were kept: per save, each
    suggestion kept, changed (from what to what) or removed, and each rule added by hand; in total, how often
    suggestions were kept by the confidence they were shown with and by table. A file saved again counts once,
    as last saved."""
    last = {}
    for s in db.shown():
        last[(s["source_system"], s["table"], s["file"])] = s
    saves, by_band, by_table = [], {b: {"kept": 0, "changed": 0, "removed": 0} for b, _ in BANDS}, {}
    say = lambda a: rules.words(a["rule"], list(a["sources"]), a.get("params") or {})
    for (system, table, file), s in reversed(list(last.items())):
        shown, kept = {a["target"]: a for a in s["plan"]["shown"]}, {a["target"]: a for a in s["plan"]["saved"]}
        rows = []
        for target, a in shown.items():
            b = kept.get(target)
            outcome = "removed" if b is None else "kept" if planner.key(a) == planner.key(b) else "changed"
            band = next(name for name, floor in BANDS if float(a.get("confidence") or 0) >= floor)
            by_band[band][outcome] += 1
            by_table.setdefault(table, {"kept": 0, "changed": 0, "removed": 0, "added": 0})[outcome] += 1
            if outcome != "kept":
                rows.append({"target": target.split(".", 1)[1], "outcome": outcome, "suggested": say(a), "saved": say(b) if b else "", "confidence": a.get("confidence")})
        for target, b in kept.items():
            if target not in shown:
                by_table.setdefault(table, {"kept": 0, "changed": 0, "removed": 0, "added": 0})["added"] += 1
                rows.append({"target": target.split(".", 1)[1], "outcome": "added", "suggested": "", "saved": say(b), "confidence": None})
        saves.append({"source_system": system, "table": table, "file": file, "model_run": s["model_run"], "suggested": len(shown),
                      "kept": sum(planner.key(a) == planner.key(kept[t]) for t, a in shown.items() if t in kept), "rows": rows})
    return {"saves": saves, "by_confidence": [{"band": b, **by_band[b]} for b, _ in BANDS], "by_table": [{"table": t, **c} for t, c in by_table.items()]}


class RuleExample(BaseModel):
    table: str
    instruction: str
    answer: dict  # {"target", "rule", "sources", "params", "then"}: the rule the instruction should give


@app.get("/api/v1/rule-examples", dependencies=[Depends(require_admin)])
def rule_examples():
    """The examples an admin gave the rule builder, and how many a table may have."""
    return {"examples": db.examples(), "max": describe.MAX_EXAMPLES}


@app.post("/api/v1/rule-examples", dependencies=[Depends(require_admin)])
def add_rule_example(req: RuleExample):
    """Give the rule builder an example for a table: an instruction and the rule it should give. Used
    from the next instruction on, for that table only."""
    mapper = get_mapper(req.table)
    if len(db.examples(req.table)) >= describe.MAX_EXAMPLES:
        raise HTTPException(422, f"a table has at most {describe.MAX_EXAMPLES} examples: each one lengthens what the model reads for every instruction")
    if len(req.instruction) > MAX_LINE_CHARS:
        raise HTTPException(422, f"an instruction has at most {MAX_LINE_CHARS} characters")
    try:
        db.add_example(req.table, req.instruction.strip(), describe.check_example(mapper, req.instruction, req.answer))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return rule_examples()


@app.delete("/api/v1/rule-examples/{example_id}", dependencies=[Depends(require_admin)])
def delete_rule_example(example_id: int):
    db.delete_examples([example_id])
    return rule_examples()


def _value_model():
    """The value model an admin chose, the one the models in use were trained with, and which can be chosen here."""
    used = next((getattr(m.name_model, "kind", "linear") for m in get_mappers().values()), "linear")
    return {"chosen": db.setting("value_model", "linear"), "in_use": used,
            "models": [{"kind": k, "name": n, "available": k == "linear" or charcnn.available()} for k, n in article_model.VALUE_MODELS.items()]}


@app.get("/api/v1/value-model", dependencies=[Depends(require_admin)])
def value_model():
    return _value_model()


@app.put("/api/v1/value-model", dependencies=[Depends(require_admin)])
def set_value_model(kind: str = Body(..., embed=True)):
    """Choose how single values are read: "linear" (character n-grams) or "cnn" (a character-level convolutional
    network, where PyTorch is installed). Used from the next training on."""
    if kind not in article_model.VALUE_MODELS:
        raise HTTPException(422, f"the value model is one of {', '.join(article_model.VALUE_MODELS)}")
    if kind == "cnn" and not charcnn.available():
        raise HTTPException(422, "the character-level CNN needs PyTorch, which is not installed on this server")
    db.set_setting("value_model", kind)
    return _value_model()


class Families(BaseModel):
    groups: list[dict]  # [{"what": words, "columns": [column names of the table]}]


@app.get("/api/v1/families", dependencies=[Depends(require_admin)])
def families():
    """The families of lookalike columns an admin confirmed, per target table; the planner uses them from the
    next training on (planner.py), and whether the language model can be asked to propose them."""
    return {"families": db.families(), "model": bool(describe.LLM_URL)}


def _propose(state, mapper, table):
    with _one_at_a_time:
        try:
            state["groups"] = describe.families(mapper, table)
        except Exception as e:
            state["problem"] = f"the model gave no answer: {e}"
        finally:
            state["done"] = True


@app.post("/api/v1/families/{table}/propose", dependencies=[Depends(require_admin)])
def propose_families(table: str):
    """Start asking the language model which columns of the table could be taken for one another, from their
    names and descriptions only; {"id"} to ask /describe/{id} for {"groups"}. Nothing is stored."""
    if not describe.LLM_URL:
        raise HTTPException(503, "the language model is not set up on this deployment (LIQ_LLM_URL)")
    job_id, state = os.urandom(8).hex(), {"groups": [], "problem": "", "done": False}
    _describing[job_id] = state
    threading.Thread(target=_propose, args=(state, get_mapper(table), table), daemon=True).start()
    return {"id": job_id}


@app.put("/api/v1/families/{table}", dependencies=[Depends(require_admin)])
def set_families(table: str, req: Families):
    """Confirm the families of one table (none: the table has none). A column is in one family at most, a
    family has two columns or more, and dates are left out: the dates of a table are one family already."""
    mapper, seen, groups = get_mapper(table), set(), []
    for g in req.groups:
        columns = [c if c.startswith(f"{table}.") else f"{table}.{c}" for c in g.get("columns", [])]
        for c in columns:
            if c not in mapper.targets:
                raise HTTPException(422, f"{table} has no column {c.split('.', 1)[1]}")
            if mapper.profiles.get(c, {}).get("date", 0) >= 0.9:
                raise HTTPException(422, f"{c.split('.', 1)[1]} is a date: the dates of a table are told apart already")
            if c in seen:
                raise HTTPException(422, f"{c.split('.', 1)[1]} is named twice: a column is in one family at most")
            seen.add(c)
        if len(columns) < 2:
            raise HTTPException(422, "a family has two columns or more")
        groups.append({"what": " ".join(str(g.get("what", "")).split())[:80], "columns": columns})
    db.set_families(table, groups)
    return families()


@app.get("/api/v1/glossary", dependencies=[Depends(require_admin)])
def glossary():
    return _glossary()


@app.put("/api/v1/glossary/{short}", dependencies=[Depends(require_admin)])
def set_glossary_entry(short: str, req: GlossaryEntry):
    """Add or change what a short form stands for, or switch it off with an empty `full`. In force at
    once for every suggestion; no retraining."""
    short, full = automap._name(short), automap._name(req.full)
    if not short or " " in short:
        raise HTTPException(422, "the short form must be a single word, such as dcmnt")
    db.set_glossary_edit(short, full)
    return _glossary()


@app.delete("/api/v1/glossary/{short}", dependencies=[Depends(require_admin)])
def reset_glossary_entry(short: str):
    """Forget the admin's edit: the entry goes back to what glossary.csv says, or disappears if it was only the admin's."""
    db.set_glossary_edit(automap._name(short))
    return _glossary()


class LogicalName(BaseModel):
    side: Literal["source", "target"]
    table: str        # a target table, or a source object
    column: str = ""  # "" = the table's (object's) own logical name
    name: str | None  # None = forget the edit: back to what the files say


def _names_listing():
    """Every logical name there is to edit: per side, per table (source object), its own name and its
    columns', each with where it comes from ("file" or "admin"). "pending": the names differ from what
    the models were trained with, so a retrain is needed for them to count."""
    edits = db.name_edits()
    origin = lambda side, table, column: "admin" if (side, table, column) in edits else "file"
    fields, tables = _target_names()
    mappers = get_mappers()
    target = [{"table": t, "name": tables.get(t, ""), "origin": origin("target", t, ""),
               "columns": [{"column": k.split(".", 1)[1], "name": fields.get(k, ""), "origin": origin("target", t, k.split(".", 1)[1])} for k in m.targets]}
              for t, m in mappers.items()]
    sources = _source_names()
    source = [{"table": o, "name": d["name"], "origin": origin("source", o, ""),
               "columns": [{"column": c, "name": n, "origin": origin("source", o, c)} for c, n in d["names"].items()]} for o, d in sources.items()]
    trained = all(getattr(m, "table_name", "") == tables.get(t, "") and getattr(m, "logical", {}) == {k: n for k, n in fields.items() if k in m.targets and n}
                  for t, m in mappers.items()) and sources == (_sources or {})
    return {"target": target, "source": source, "pending": not trained}


@app.get("/api/v1/names", dependencies=[Depends(require_admin)])
def logical_names():
    return _names_listing()


def _nameable(side, table, column):
    """Is there such a table (source object) and column to give a logical name to?"""
    if side == "target":
        mapper = get_mappers().get(table)
        return mapper is not None and (not column or f"{table}.{column}" in mapper.targets)
    known = automap.dictionaries()
    return side == "source" and table in known and (not column or column in known[table]["names"])


@app.post("/api/v1/names", dependencies=[Depends(require_admin)])
def set_logical_name(req: LogicalName):
    """Change a logical name, or forget the change. It counts once the models are retrained."""
    if not _nameable(req.side, req.table, req.column):
        raise HTTPException(422, f"no such {'column' if req.column else 'table'} on the {req.side} side: {req.table}{'.' + req.column if req.column else ''}")
    db.set_name_edit(req.side, req.table, req.column, None if req.name is None else " ".join(req.name.split()))
    return _names_listing()


@app.post("/api/v1/names/import", dependencies=[Depends(require_admin)])
def import_logical_names(file: UploadFile):
    """Logical names in bulk: a CSV with the columns side, table, column, name (column empty = the table's
    own name), as the page exports it. A row that says what is already so changes nothing; a row naming
    a table or column that does not exist is refused and reported. Counts once the models are retrained."""
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD // 2**20} MB")
    try:
        rows = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    except Exception as e:
        log.warning("could not read names file %s as CSV: %.300s", file.filename, e)
        raise HTTPException(400, f"could not read the file as CSV: {e}")
    if not {"side", "table", "column", "name"} <= set(rows.columns):
        raise HTTPException(422, "the file needs the columns side, table, column, name")
    now = {(side, t["table"], c["column"]): c["name"] for side in ("target", "source") for t in _names_listing()[side]
           for c in [{"column": "", "name": t["name"]}, *t["columns"]]}
    updated, refused = 0, []
    for side, table, column, name in zip(rows["side"].str.strip().str.lower(), rows["table"].str.strip(), rows["column"].str.strip(), rows["name"]):
        name = " ".join(name.split())
        if not _nameable(side, table, column):
            refused.append(f"{side} {table}{'.' + column if column else ''}")
        elif now[(side, table, column)] != name:  # ponytail: one statement per changed row; a single transaction if files of many thousands are slow
            db.set_name_edit(side, table, column, name)
            updated += 1
    return {**_names_listing(), "updated": updated, "unchanged": len(rows) - updated - len(refused), "refused": len(refused), "refused_examples": refused[:5]}


@app.post("/api/v1/train", dependencies=[Depends(require_admin)])
def train():
    """Retrain every table's model on its target data plus the approved columns of the stored
    uploads, then swap them in. The answer is short: the page reads the tables with GET /tables. The whole list
    (a quarter of a megabyte with the BaNCS code lists) at the end of a long request came through the Vercel
    proxy cut short, and the page could not read it."""
    global _mappers, _sources
    mappers = _train()
    with _lock:
        _mappers, _sources = mappers, _source_names()
    return {"tables": len(mappers), "model_run": _run()}


# Local convenience only: serves the built page if `npm run build` has been run in web/.
# The image does not contain web/ (Vercel serves it), so this is skipped there.
if Path("web/dist").is_dir():
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")
