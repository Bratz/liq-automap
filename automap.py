"""Shared helpers of Dovetail, the column automapper: name normalisation and abbreviation-aware header
similarity, applying reviewer decisions to the model's ranking (suggest), reading source files and
the target folder (tables, datatypes.csv, codes.csv), and disguising target data as source files
for evaluation (simulate). The model itself is in article_model.py.
"""
import csv
import io
import random
import re
import warnings
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import pandas as pd
from jellyfish import metaphone

def _clean(s):
    s = s.dropna().astype(str).str.strip()
    return s[s != ""]


def _name(col):
    col = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col))  # camelCase -> camel Case
    return re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()


def _abbrev(short, full):
    """Is `short` an abbreviation of `full`: same first letter and its letters appear in `full` in
    order (mat/maturity, dt/date, ccy/currency, frst/first)? 0 if not; otherwise higher for a
    prefix and for covering more of the word."""
    if len(short) < 2 or len(short) >= len(full) or short[0] != full[0]:
        return 0.0
    rest = iter(full)
    if not all(ch in rest for ch in short):
        return 0.0
    return (0.7 if full.startswith(short) else 0.5) + 0.3 * len(short) / len(full)


# Two words that sound the same (the same Metaphone code): rmrks / remarks, nxt / next, dt / date,
# expry / expiry. Measured on simulated sources of all twelve tables and on two files with abbreviated
# headers: with this, 26 of 31 header-led columns came out right against 22 without, and nothing got
# worse. Soundex alone gained nothing, and Jaro-Winkler found too many short words alike (it cost five
# columns in 414 and suggested wrong tables), so neither is used.
SOUNDS_ALIKE = 0.9
_sound = lru_cache(maxsize=None)(metaphone)


def _word_sim(a, b):
    if a == b:
        return 1.0
    sounds = SOUNDS_ALIKE if _sound(a) and _sound(a) == _sound(b) else 0.0  # digits have no sound: "" is not a match
    abbreviation = max(_abbrev(a, b), _abbrev(b, a))
    if abbreviation or sounds:
        return max(abbreviation, sounds)
    ratio = SequenceMatcher(None, a, b).ratio()  # near-identical spellings only (state / status)
    return 0.8 * ratio if ratio >= 0.75 else 0.0


GLOSSARY_FILE = Path(__file__).with_name("glossary.csv")  # short,full,origin: written by glossary.py, edited by hand
_glossary = {}


def glossary_file():
    """{short: (full, origin)} as the repository's glossary.csv has it; empty without the file."""
    if not GLOSSARY_FILE.exists():
        return {}
    d = pd.read_csv(GLOSSARY_FILE, dtype=str).fillna("")
    return {s: (f, o) for s, f, o in zip(d["short"], d["full"], d["origin"])}


def set_glossary(entries):
    """Use {short: full} from now on: the file's entries, or those overlaid with an admin's edits."""
    global _glossary
    _glossary = dict(entries)
    expand.cache_clear()


@lru_cache(maxsize=None)
def expand(name):
    """A normalised name with every short form written out: "dcmnt prps" -> "document purpose"."""
    return " ".join(_glossary.get(word, word) for word in name.split())


_DIGITS = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")  # the boundary between a letter and a digit
GLUED = 0.8  # of a whole-name abbreviation: below a word-by-word match of the same quality


def written_out(column, words):
    """The column's name in words, its short forms written out by the glossary (dcmnt_prps: "document purpose"),
    when every word is then one of `words` or a number; None when a word is still unknown (adr1_ste)."""
    parts = expand(_DIGITS.sub(" ", _name(column))).split()
    return " ".join(parts) if parts and all(p.isdigit() or p in words for p in parts) else None


def header_similarity(a, b):
    """How alike two column names are, 0..1, word by word, after writing out the short forms the
    glossary knows, counting abbreviations and words that sound alike as matches.
    a, b: names already normalised by _name. Synonyms (drawn / utilized) score 0: only values or
    an approved mapping can connect those.
    Two more things are tried, measured on the 9,218 abbreviated names of the NameGuess benchmark
    (77% -> 93% paired with their own logical name) with nothing changed on our own files: letters
    are parted from digits (rte2011 = rate 2011), and a name written without separators counts as
    one abbreviation of the other (licnum = license number)."""
    a, b = expand(a), expand(b)
    x, y = a.replace(" ", ""), b.replace(" ", "")
    return max(word_similarity(_DIGITS.sub(" ", a), _DIGITS.sub(" ", b)), GLUED * max(_abbrev(x, y), _abbrev(y, x)))


def word_similarity(a, b):
    """header_similarity without the glossary: for comparing data values, which it must not rewrite."""
    A, B = a.split(), b.split()
    if not A or not B:
        return 0.0
    forward = sum(max(_word_sim(x, y) for y in B) for x in A) / len(A)
    back = sum(max(_word_sim(x, y) for x in A) for y in B) / len(B)
    return (forward + back) / 2


VALUES_DISAGREE = 0.1  # share of a column's values below which they are said not to support the chosen target
HEADER_SUPPORTS = 0.3  # header similarity below which the header is said not to support the chosen target
ONE_SIDED = ("header only", "values only")  # suggestions resting on one kind of evidence: never approved automatically


LIVE = ("approved", "auto_approved")  # statuses that take effect
ELSEWHERE_CONFIDENCE = 0.7  # of a mapping approved for another source system: a strong hint, below High


def suggest(mapper, src, log, source_system=""):
    """One row per source column (source_column, target, confidence, basis): the best target after
    applying reviewer decisions. log: DataFrame with source_system, source_column, target, status.
    - A header approved for THIS source system is used outright ("approved earlier").
    - A header approved only for other systems is suggested at ELSEWHERE_CONFIDENCE, unless the
      model itself is surer of a different target.
    - A pair rejected for this source system is never suggested."""
    log = log[log.target.isin(mapper.targets)]  # only decisions about this mapper's target table
    if "source_system" not in log:
        log = log.assign(source_system="")
    key, here, live = log["source_column"].map(_name), log.source_system == source_system, log.status.isin(LIVE)
    approved = dict(zip(key[live & here], log.target[live & here]))
    elsewhere = dict(zip(key[live & ~here], log.target[live & ~here]))
    rejected = set(zip(key[(log.status == "rejected") & here], log.target[(log.status == "rejected") & here]))
    rows = []
    for col, g in mapper.match(src, k=len(mapper.targets)).groupby("source_column", sort=False):
        name = _name(col)
        g = g[[(name, t) not in rejected for t in g.target]]
        score_of = dict(zip(g.target, g.score))
        hint = elsewhere.get(name)
        if name in approved:
            target, conf, basis = approved[name], 1.0, "approved earlier"
        elif hint in score_of and (g.target.iloc[0] == hint or g.score.iloc[0] < ELSEWHERE_CONFIDENCE):
            target, conf, basis = hint, max(ELSEWHERE_CONFIDENCE, score_of[hint]), "approved for another source system"
        elif g.empty:  # every target was rejected for this column
            target, conf, basis = "", 0.0, "rejected"
        else:
            target, conf, basis = g.target.iloc[0], g.score.iloc[0], "model"
            # chosen on the strength of the header while hardly any value looks like that target
            if g["evidence"].iloc[0] < VALUES_DISAGREE:
                basis = "header only"
            # chosen by the value network alone: the header matches nothing and no code list backs it.
            # The network always picks some column, and is as sure about junk as about real data.
            elif g["name"].iloc[0] < HEADER_SUPPORTS and g["labels"].iloc[0] < 0.5:
                basis = "values only"
        rows.append({"source_column": col, "target": target, "confidence": conf, "basis": basis})
    return pd.DataFrame(rows)


DATATYPES_FILE = "datatypes.csv"
TABLES_FILE = "tables.csv"
CODES_FILE = "codes.csv"


OBJECTS_FILE = "objects.csv"  # in dictionaries/: object,name - what each source object is called in words


@lru_cache(maxsize=None)
def dictionaries():
    """{source object: {"name": its logical name, "names": {column: logical name or ""}, "key": [columns],
    "mandatory": [columns], "refers": {column: "object.column"}}} from dictionaries/<object>.csv
    (column, name, key, mandatory, refers). refers: the column of another object this one points at,
    which is what lets two files be joined (joins.py)."""
    folder = Path(__file__).with_name("dictionaries")
    called = {}
    if (folder / OBJECTS_FILE).exists():
        o = pd.read_csv(folder / OBJECTS_FILE, dtype=str).fillna("")
        called = dict(zip(o["object"], o["name"].str.strip()))
    out = {}
    for path in sorted(folder.glob("*.csv")):
        d = pd.read_csv(path, dtype=str).fillna("")
        if "column" in d:
            out[path.stem] = dictionary(d, called.get(path.stem, ""))
    return out


DICTIONARY = ("column", "name", "key", "mandatory", "datatype", "length", "refers")  # the one form a dictionary is kept in


def dictionary(d, name=""):
    """One source object's dictionary from its table in the kept form (column, and optionally the rest of DICTIONARY)."""
    flagged = lambda col: [c for c, v in zip(d["column"], d[col]) if v.strip()] if col in d else []
    said = lambda col: {c: v.strip() for c, v in zip(d["column"], d[col]) if v.strip()} if col in d else {}
    return {"name": name, "names": dict(zip(d["column"], d["name"].str.strip() if "name" in d else [""] * len(d))),
            "key": flagged("key"), "mandatory": flagged("mandatory"), "refers": said("refers"),
            "types": {c: (t, said("length").get(c, "")) for c, t in said("datatype").items()}}  # {column: (datatype, length)}, where declared


# What a dictionary says of a column -> the headings it is found under in other people's layouts.
ROLES = {
    "column": ["column", "column name", "attribute name technical", "technical name", "field name", "physical name"],
    "name": ["name", "logical name", "business name", "attribute name business", "description"],
    "key": ["key", "primary key"],
    "mandatory": ["mandatory", "mandatory optional", "required", "m/o/cm", "m/o", "m o cm"],
    "datatype": ["datatype", "data type"],
    "length": ["length", "size", "data length"],
    "refers": ["refers", "references", "foreign key"],
}
# of a target table's dictionary: the code list a column takes its values from in place of what it refers to,
# and what a target dictionary also gives: a long description, and the values the column may take
TARGET_ROLES = {**{r: n for r, n in ROLES.items() if r != "refers"}, "name": [*ROLES["name"], "short description"],
                "code": ["code list", "code name", "codes", "domain", "code value domain"], "long": ["long description", "definition"],
                "allowed": ["code value number", "allowed values", "code values"],
                "status": ["mapping status", "migration status"], "comments": ["target comments", "comments"]}
ROLE_FROM = 0.4  # a heading this alike to one of a role's names is proposed for it: a person confirms it before anything is kept
YES = {"y", "yes", "m", "mandatory", "required", "true", "1", "x", "not null", "pk", "primary key", "primary"}  # O, CM, N, blank: not


def dictionary_table(raw):
    """A table read without headings -> the table under its headings. The heading row is the fullest of the
    first rows: dictionaries often start with a title or a blank line."""
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return raw
    filled = raw.head(15).notna().sum(axis=1)
    at = int(filled.idxmax())
    out = raw.iloc[at + 1:].reset_index(drop=True).fillna("").astype(str)
    out.columns = [" ".join(str(h).split()) if pd.notna(h) else f"column {i + 1}" for i, h in enumerate(raw.iloc[at])]
    return out.loc[:, ~out.columns.duplicated()]


def dictionary_roles(d, roles=None):
    """{role: heading of d, or ""}: each role to the heading most like one of its names; a heading serves one role.
    The technical name is looked for only among headings whose values name each row once. roles: ROLES, or TARGET_ROLES."""
    known = roles or ROLES
    bare = lambda h: _name(re.sub(r"\(.*?\)", " ", str(h)))  # LENGTH (N 4) -> length
    names_rows = lambda h: d[h].str.strip().ne("").all() and not d[h].str.strip().duplicated().any()
    scored = sorted(((max(header_similarity(bare(h), s) for s in names), role, h) for role, names in known.items() for h in d.columns
                     if role != "column" or names_rows(h)), key=lambda x: -x[0])
    out, taken = {}, set()
    for score, role, h in scored:
        if role not in out and h not in taken and score >= ROLE_FROM:
            out[role] = h
            taken.add(h)
    return {role: out.get(role, "") for role in known}


def dictionary_rows(d, roles):
    """The table in the kept form: one {DICTIONARY} per row that names a column. key and mandatory become Y or
    blank (MANDATORY / OPTIONAL, PRIMARY KEY, Y / N are all read); VARCHAR2(60) gives its length."""
    get = lambda role: d[roles[role]].astype(str).str.strip() if roles.get(role) in d.columns else pd.Series("", index=d.index)
    last = lambda s: s.str.split("\n").str[-1].str.strip()  # "O\nM": changed from O to M, as a change log says
    yes = lambda s: ["Y" if v.casefold().strip() in YES else "" for v in last(s)]
    datatype = get("datatype").str.upper()
    inline = datatype.str.extract(r"^([A-Z_0-9 ]+?)\s*\(\s*(\d+)")
    length = get("length").str.extract(r"(\d+)")[0].fillna(inline[1]).fillna("")
    out = pd.DataFrame({"column": get("column"), "name": get("name"), "key": yes(get("key")), "mandatory": yes(get("mandatory")),
                        "datatype": inline[0].fillna(datatype).str.strip(), "length": length, "refers": get("refers")})
    if "code" in roles:  # a target's dictionary: the code list a column takes its values from, and no links
        out = out.drop(columns="refers").assign(code=get("code"), long=get("long"), comments=get("comments"), allowed=get("allowed"),
                                                status=[mapping_status(v) for v in last(get("status"))], default=[default_of(v) for v in get("comments")],
                                                hint=[hint_of(c, s) for c, s in zip(get("comments"), last(get("status")))])
    return out[out["column"] != ""].to_dict("records")


def mapping_status(text):
    """"na" (the specification says the column is not mapped in this migration), "derived" (it is worked out,
    not taken from a source column), or ""."""
    v = re.sub(r"[^a-z]", "", str(text).casefold())
    return "na" if v in ("na", "notapplicable", "notmapped", "notrequired") else "derived" if v.startswith("deriv") else ""


CONDITION_WORDS = re.compile(r"\b(if|can|could|may|when|unless|otherwise|else|for|in case)\b", re.I)


def default_of(text):
    """The value a comment says a column is defaulted to ("Hence defaulted to 7" -> "7"), or "". Only a plain one:
    "Defaulted to English. if none applicable" or "can be defaulted to 5 for Individual" is a hint (hint_of)."""
    m = re.search(r"\bdefaulted\s+to\s+['\"]?([^\s'\",;]+?)['\"]?(?:[.,;\s]|$)", str(text), re.I)
    return m.group(1) if m and not CONDITION_WORDS.search(str(text)) else ""


def hint_of(comment, status=""):
    """What the reviewer is shown beside a column: a default the specification gives under a condition."""
    said = " ".join(str(comment).split())
    if re.search(r"\bdefault", said, re.I) and not default_of(said):
        return said[:200]
    return "The specification's mapping status is DEFAULT." if re.sub(r"[^a-z]", "", str(status).casefold()) == "default" and not default_of(said) else ""


def load_spec(target_dir):
    """{"table.column": {"status": "na" | "derived" | "", "default": value or ""}} from the optional `status` and
    `default` columns of datatypes.csv, for the columns that have either. Read as written: "NA" is a status here, not a gap."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str, keep_default_na=False)
    out = {}
    for _, r in d.iterrows():
        said = {"status": mapping_status(r.get("status", "")), "default": str(r.get("default", "")).strip(), "hint": str(r.get("hint", "")).strip()}
        if said["status"] or said["default"] or said["hint"]:
            out[f"{r['table'].strip()}.{r['column'].strip()}"] = said
    return out


LIST_NAME = re.compile(r"^(?:domain\s*:\s*)?([dc]_[A-Za-z0-9_]+)\s*:?\s*$", re.I)  # d_AddrTyp, Domain:d_AddrTyp, c_custClassification :
_CODE_FIRST = re.compile(r"^(\d+)\s*(?:->|=>|[-–:=]|\s+(?:for\s+)?)\s*(.+)$")   # 1-Official, 1->Married, 1:Yes, 10001 GOVERNMENT, 1 for Permanent
_LABEL_FIRST = re.compile(r"^(.+?)\s*[-–]\s*(\d+)\s*(?:[-–]\s*(.*))?$")          # Individual - 1, Rented house-  2, Yes – 1 – Create Customer Role


def spec_code_list(text):
    """(list name or "", [(value, label)]) from a specification's VALID VALUES cell: an optional list name
    (d_AddrTyp, Domain:d_AddrTyp), then one value and its label per line, either way round. Lines that say
    something else ("Possible values", "ISO Country Code") are passed over. Values are numbers; a value
    given twice keeps its first label."""
    name, pairs = "", {}
    for line in str(text).splitlines():
        line = " ".join(line.split()).strip(" ,;")
        if not line:
            continue
        m = LIST_NAME.match(line)
        if m and not name and not pairs:
            name = m.group(1)
            continue
        first, label_first = _CODE_FIRST.match(line), _LABEL_FIRST.match(line)
        if first:
            value, label = first.group(1), first.group(2)
        elif label_first:
            value, label = label_first.group(2), label_first.group(1) + (f" - {label_first.group(3)}" if label_first.group(3) else "")
        else:
            continue
        pairs.setdefault(value, label.strip(" -–:,;"))
    return name, list(pairs.items())


def sheet_code_list(sheets, *names):
    """(sheet name, [(value, label)]) from a sheet of codes (BaNCS CODE, BaNCS DESCRIPTION) named like one of
    names: the column's own name, or what its valid values say (Profession, SUB_GROUP). ("", []) when none."""
    key = lambda n: re.sub(r"[^a-z0-9]", "", str(n).casefold())
    for sheet, d in sheets.items():
        if any(key(sheet) == key(n) or (len(key(n)) > 6 and header_similarity(_name(sheet), _name(n)) >= 0.85) for n in names if n) and d.shape[1] >= 2:
            code, label = d.columns[0], d.columns[1]
            if "code" in str(code).casefold():
                return sheet, [(str(v).strip(), str(t).strip()) for v, t in zip(d[code], d[label]) if str(v).strip()]
    return "", []


def allowed_values(text):
    """[(value, what it means or "")] from the values a column may take, written in one cell:
    "1=Active; 2=Dormant" or "A, B, C". Parts are divided by ; | or a new line, else by commas."""
    parts = re.split(r"[;|\n]", text) if re.search(r"[;|\n]", text) else text.split(",")
    pairs = [[x.strip() for x in re.split(r"[=:]", part, maxsplit=1)] for part in parts if part.strip()]
    return list(dict.fromkeys((p[0], p[1] if len(p) > 1 else "") for p in pairs if p[0]))


def load_table_names(target_dir):
    """{table: logical name} from the optional tables.csv (table, name) of a target folder."""
    path = Path(target_dir) / TABLES_FILE
    if not path.exists():
        return {}
    d = pd.read_csv(path, dtype=str).fillna("")
    return {t.strip(): n.strip() for t, n in zip(d["table"], d["name"]) if n.strip()}


TEXT_ONLY = {"keep_default_na": False, "na_values": [""]}  # only an empty cell is missing: "NA" (Namibia, not applicable) is kept


def read_source(raw):
    """Uploaded CSV bytes -> DataFrame of strings. The first row is the column names: source files
    always have headers. Separated by commas, or by |, ; or tabs: whichever splits the first row most."""
    raw = raw.lstrip(b"\r\n")  # empty lines before the header (an export, 2026-11-21): the header is the first line with text
    head = raw[:4096].split(b"\n", 1)[0].decode("utf-8", "replace")
    sep = max([",", "|", ";", "\t"], key=head.count)
    # Rows ending in more separators than the header has columns: the extra fields must be empty, and are dropped.
    # pandas would otherwise make the first column the index (every value one column to the left) or, told not to,
    # drop the extra values unseen; csv sees each row as written.
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), delimiter=sep)
    n = len(next(rows, []))
    for fields in rows:
        if any(f.strip() for f in fields[n:]):
            raise ValueError(f"a row has more values than the header has columns: {fields[:3]}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.ParserWarning)  # the empty extra fields, checked above
        try:
            src = pd.read_csv(io.BytesIO(raw), dtype=str, sep=sep, index_col=False, **TEXT_ONLY)
        except pd.errors.ParserError:  # rows of different lengths: the python engine cuts each to the header
            src = pd.read_csv(io.BytesIO(raw), dtype=str, sep=sep, engine="python", index_col=False, on_bad_lines=lambda f: f[:n], **TEXT_ONLY)
    src.columns = [str(c) for c in src.columns]
    while len(src.columns) > 1 and src.columns[-1].startswith("Unnamed: ") and src.iloc[:, -1].isna().all():
        src = src.iloc[:, :-1]  # a header ending in a separator: a nameless, empty last column is no column
    # Every line one quoted value holding the real line, its quotes doubled: a separated file put in one column
    # of Excel and saved as CSV (CUSM_EXT.csv, 2026-11-21). The values, unquoted, are the file.
    inner = max(["|", ";", "\t", ","], key=src.columns[0].count)
    if len(src.columns) == 1 and inner in src.columns[0]:
        src = read_source("\n".join([src.columns[0], *src.iloc[:, 0].fillna("")]).encode())
        src.attrs["unwrapped"] = True
    return src


def load_tables(target_dir):
    return {p.stem: pd.read_csv(p, dtype=str, **TEXT_ONLY) for p in sorted(Path(target_dir).glob("*.csv"))
            if p.name not in (DATATYPES_FILE, CODES_FILE, TABLES_FILE)}


def load_datatypes(target_dir, tables):
    """The target schema's declared datatypes: TARGET_DIR/datatypes.csv with columns
    table,column,datatype. Returns {"table.column": datatype}; every target column must be listed."""
    path = Path(target_dir) / DATATYPES_FILE
    if not path.exists():
        raise ValueError(f"{path} is missing: it must list table,column,datatype for every target column")
    d = pd.read_csv(path, dtype=str)
    datatypes = dict(zip(d["table"].str.strip() + "." + d["column"].str.strip(), d["datatype"].str.strip()))
    missing = [f"{t}.{c}" for t, df in tables.items() for c in df.columns if not datatypes.get(f"{t}.{c}")]
    if missing:
        raise ValueError(f"{path} has no datatype for {len(missing)} target columns, e.g. {missing[:5]}")
    return datatypes


def load_codes(target_dir):
    """Code lists of a target folder, both optional:
    datatypes.csv may carry a code_name column naming the code list a column uses, and codes.csv
    lists code_name,code_value,description. Returns ({"table.column": code_name}, {code_name: {value: description}})."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str).fillna("")
    links = {}
    if "code_name" in d:
        links = {f"{t.strip()}.{c.strip()}": n.strip() for t, c, n in zip(d["table"], d["column"], d["code_name"]) if n.strip()}
    path = Path(target_dir) / CODES_FILE
    codes = {}
    if path.exists():
        for name, value, desc in pd.read_csv(path, dtype=str).fillna("")[["code_name", "code_value", "description"]].itertuples(index=False):
            codes.setdefault(name.strip(), {})[value.strip()] = desc.strip()
    missing = sorted(set(links.values()) - set(codes))
    if missing:
        raise ValueError(f"{path} has no values for code lists named in {DATATYPES_FILE}: {missing[:5]}")
    return links, codes


def _flagged(target_dir, flag):
    """The target columns with Y (or yes, true, 1) in an optional column of datatypes.csv."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str).fillna("")
    if flag not in d:
        return []
    yes = d[flag].str.strip().str.lower().isin(["y", "yes", "true", "1"])
    return [f"{t.strip()}.{c.strip()}" for t, c in zip(d["table"][yes], d["column"][yes])]


def load_mandatory(target_dir):
    """The target columns that must be filled: the optional `mandatory` column of datatypes.csv."""
    return _flagged(target_dir, "mandatory")


def load_documents(target_dir):
    """{"table.column": {"long": the long description, "comments": the specification's comments}} from the optional
    `long` and `comments` columns of datatypes.csv: what a target dictionary says of a column beyond its name."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str, keep_default_na=False)
    out = {}
    for _, r in d.iterrows():
        said = {k: " ".join(str(r.get(k, "")).split()) for k in ("long", "comments")}
        if any(said.values()):
            out[f"{r['table'].strip()}.{r['column'].strip()}"] = said
    return out


def load_names(target_dir):
    """{"table.column": logical name} from the optional `name` column of datatypes.csv ("Old BP
    Reference" for OLD_BP_NUM). A target column is then known by that name as well as its own."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str).fillna("")
    if "name" not in d:
        return {}
    return {f"{t.strip()}.{c.strip()}": n.strip() for t, c, n in zip(d["table"], d["column"], d["name"]) if n.strip()}


def load_keys(target_dir):
    """The target columns that identify a row of their table: the optional `key` column of
    datatypes.csv. A table's output holds one row per key."""
    return _flagged(target_dir, "key")


# ---- evaluation on simulated sources -------------------------------------------------

def _mangle(col, rng):
    parts = _name(col).split()
    return rng.choice([
        lambda: "_".join(p[0] + re.sub(r"[aeiou]", "", p[1:]) for p in parts),  # frst_nm
        lambda: parts[0] + "".join(p.title() for p in parts[1:]),                 # firstName
        lambda: "src_" + "_".join(parts),
        lambda: "_".join(p[:4] for p in parts).upper(),                           # FIRS_NAME
    ])()


def _perturb(s, rng):
    how = rng.choice(["same", "upper", "date"])
    if how == "upper":
        return s.where(s.isna(), s.astype(str).str.upper())  # a blank stays blank, not the text "nan"
    if how == "date":  # 2024-03-31 -> 31/03/2024
        return s.where(s.isna(), s.astype(str).str.replace(r"^(\d{4})-(\d{2})-(\d{2})$", r"\3/\2/\1", regex=True))
    return s


def simulate(tables, seed=0):
    """Fit on half the rows; disguise the other half as sources (renamed headers, changed
    formats). 1 in 8 target columns is hidden from training so its source is a true no-match."""
    rng = random.Random(seed)
    train, sources = {}, []
    for t, df in tables.items():
        df = df.sample(frac=1, random_state=seed)
        half = len(df) // 2
        hidden = rng.sample(list(df.columns), max(1, len(df.columns) // 8))
        train[t] = df.iloc[:half].drop(columns=hidden)
        src, truth = {}, {}
        for c in df.columns:
            new = _mangle(c, rng)
            while new in src:
                new += "_2"
            src[new] = _perturb(df[c].iloc[half:], rng).reset_index(drop=True)
            truth[new] = None if c in hidden else f"{t}.{c}"
        sources.append((pd.DataFrame(src), truth))
    return train, sources


# ---- built-in demo schema (demo_schema.py) ----------------------------------------------------

set_glossary({short: full for short, (full, _) in glossary_file().items()})

from demo_schema import SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES, SYNTHETIC_DATATYPES, SYNTHETIC_KEYS, SYNTHETIC_MANDATORY, synthetic  # noqa: E402,F401  (re-exported)
