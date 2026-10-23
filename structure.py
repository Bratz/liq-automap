"""How one source file feeds several target tables, and which of its rows feed each.

A table's structure is {"filter": {"column", "values"} or None, "group": {"members": [[columns]]} or None}:
  filter  only rows whose column holds one of the values feed the table (record-type files:
          rec_type = LOAN goes to loan);
  group   the row holds the same thing several times (collateral_1_type, collateral_2_type ...) and
          each member becomes a row of its own. Rules are written against the first member's columns.
The table's keys (from the data dictionary) then give one row per key: a row with a blank key gives
no row, identical rows are collapsed, and rows that share a key but differ are a conflict, reported
and never resolved here.

Which tables a file feeds is suggested from column names only. The value networks are trained one
per table and always pick one of their own table's columns, so their scores say nothing about
whether a column belongs to that table at all.

  python structure.py     self-check
"""
import re

import numpy as np
import pandas as pd

import planner
import rules
from codemap import fold
from automap import LIVE, _clean, _name, word_similarity

MATCHED = 0.6         # header similarity from which a source column is said to name a target column
EXCLUSIVE = 0.1       # ...and by this much more than in any other table, to count as that table's own
NAMES_TABLE = 0.75    # ...and from which a record-type value is said to name a table (PEN is not payment)
LEANS = 0.3           # below MATCHED but from here up, a column still goes to the table its name is closest to
MAX_FILTER_VALUES = 20  # a column with more distinct values than this is not offered as a row filter
NAMED_TABLE = 0.5       # the table term from which a table counts as the one the source object is named after
FILTER_REPEATS = 3      # ...nor one whose values do not each cover this many rows on average


def check(spec, src):
    """Raise ValueError unless the structure can be applied to this file."""
    f, g = spec.get("filter"), spec.get("group")
    if f:
        if f["column"] not in src.columns:
            raise ValueError(f"the row filter reads {f['column']!r}, which the file does not have")
        if not f["values"]:
            raise ValueError("the row filter has no values")
    if g:
        members = g["members"]
        cols = [c for m in members for c in m]
        if len(members) < 2 or not members[0] or any(len(m) != len(members[0]) for m in members):
            raise ValueError("a repeating group needs at least two sets of the same number of columns")
        if len(set(cols)) != len(cols) or any(c not in src.columns for c in cols):
            raise ValueError("a repeating group must name columns of the file, each once")


def frame(src, spec):
    """The rows that feed the table, as its rules read them: filtered, and with each member of a
    repeating group as a row of its own under the first member's column names."""
    out = src
    f, g = spec.get("filter"), spec.get("group")
    if f:
        out = out[out[f["column"]].fillna("").astype(str).str.strip().isin([str(v).strip() for v in f["values"]])]
    if g:
        first = g["members"][0]
        grouped = {c for m in g["members"] for c in m}
        order = [c for c in src.columns if c not in grouped or c in first]
        parts = []
        for m in g["members"]:
            part = out.drop(columns=[c for c in grouped if c not in m]).rename(columns=dict(zip(m, first)))
            filled = (part[first].fillna("").astype(str).apply(lambda s: s.str.strip()) != "").any(axis=1)
            parts.append(part[filled][order])                 # an empty member is not a row
        out = pd.concat(parts)
    return out.reset_index(drop=True)


def used(spec, assignments):
    """The file's columns this table uses: what its rules read (for a grouped column, the same column
    of every member) and what its row filter reads."""
    members = (spec.get("group") or {}).get("members") or []
    same = {c: [m[i] for m in members] for i, c in enumerate(members[0])} if members else {}
    out = {c2 for a in assignments for c in a["sources"] for c2 in same.get(c, [c])}
    if spec.get("filter"):
        out.add(spec["filter"]["column"])
    return out


def finish(out, keys):
    """(rows to write, report) for a table's output. keys: its key columns; with none, or with one of
    them not filled, every row is written as it is.
    ponytail: rows are compared as text, so ' 1' and '1' are different rows here though a database
    would cast them alike; strip before comparing if that ever shows up."""
    report = {"rows": int(len(out)), "written": int(len(out)), "blank_key": 0, "duplicates": 0, "conflicts": 0, "conflict_examples": []}
    if not keys or any(k not in out.columns for k in keys) or out.empty:
        return out, report
    blank = (out[keys].apply(lambda s: s.fillna("").astype(str).str.strip()) == "").any(axis=1)
    kept = out[~blank]
    distinct = kept.drop_duplicates()
    clash = distinct[distinct.duplicated(keys, keep=False)]
    examples = []
    for key, rows in list(clash.groupby(keys, sort=False))[:3]:
        differs = [c for c in rows.columns if rows[c].nunique(dropna=False) > 1]
        examples.append({"key": dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                         "differs": {c: rows[c].fillna("").astype(str).drop_duplicates().head(3).tolist() for c in differs[:4]}})
    result = distinct.drop_duplicates(keys)
    report.update(written=int(len(result)), blank_key=int(blank.sum()), duplicates=int(len(kept) - len(distinct)),
                  conflicts=int(clash.drop_duplicates(keys).shape[0]), conflict_examples=examples)
    return result.reset_index(drop=True), report


def _columns(mapper, f, assignments, translate):
    """Every assignment applied to f, coded values replaced by their chosen codes whatever their case."""
    out = {}
    for a in sorted(assignments, key=lambda a: mapper.targets.index(a["target"])):
        column = planner.apply(a, f)[0]
        lookup = {fold(k): v for k, v in (translate or {}).get(a["target"], {}).items()}
        if lookup:
            same = column.map(fold)
            column = same.map(lookup).where(same.isin(list(lookup)), column)
        out[a["target"].split(".", 1)[1]] = column
    return pd.DataFrame(out, index=f.index)


def _clashes(f, body, key):
    """(how many values of the source's key have rows that differ, up to three of them): the file
    holds the same thing twice, entered differently. body: the output without its running numbers,
    identical rows already dropped."""
    whole = (f[key].fillna("").astype(str).apply(lambda s: s.str.strip()) != "").all(axis=1)
    groups = [(k, rows) for k, rows in body[whole].groupby([f.loc[whole, c].astype(str) for c in key], sort=False) if len(rows) > 1]
    examples = [{"key": dict(zip(key, k if isinstance(k, tuple) else (k,))),
                 "differs": {c: rows[c].fillna("").astype(str).drop_duplicates().head(3).tolist() for c in [c for c in rows.columns if rows[c].nunique(dropna=False) > 1][:4]}}
                for k, rows in groups[:3]]
    return len(groups), examples


def build(mapper, f, assignments, translate=None, source_key=()):
    """(the table's output, report): every assignment applied to f, the rows that feed the table
    (frame()), coded values replaced by their chosen codes, then one row per key.
    Where a column is a running number every row has its own key, so there the rows are compared
    without it: rows alike in everything else are written once, and rows that share the source's
    own key (source_key: columns of the file, from its data dictionary) but differ are a conflict."""
    numbered = [a for a in assignments if a["rule"] == "sequence"]
    rest = [a for a in assignments if a["rule"] != "sequence"]
    repeats, clashes, examples = 0, 0, []
    if numbered and rest:
        body = _columns(mapper, f, rest, translate)
        again = body.duplicated()
        repeats, f, body = int(again.sum()), f[~again], body[~again]
        if source_key and all(k in f.columns for k in source_key):
            clashes, examples = _clashes(f, body, list(source_key))
    out, report = finish(_columns(mapper, f, assignments, translate), [k.split(".", 1)[1] for k in getattr(mapper, "keys", [])])
    report.update(rows=report["rows"] + repeats, duplicates=report["duplicates"] + repeats, conflicts=report["conflicts"] + clashes,
                  conflict_examples=report["conflict_examples"] + examples)
    return out, report


# ---- does the output fit the declared type? ----------------------------------------------

_TYPE = re.compile(r"\s*([A-Za-z_]+)\d?\s*(?:\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\))?")  # VARCHAR2(60), NUMBER(18,2), DATE
_TEXT = {"char", "varchar", "nvarchar", "nchar", "text", "string"}
_WHOLE = {"integer", "int", "smallint", "bigint", "tinyint"}
_NUMBER = {"number", "decimal", "numeric", "float", "double", "real"}


def misfits(values, datatype, date_format=planner.ISO):
    """(which of the values will not go into a column of this declared type, why). Blank values go in
    as NULL and are never a misfit; a type not known here is not checked.
    ponytail: digits before the decimal point and length only; a database's own rounding, character
    sets and date ranges are not modelled."""
    v = values.fillna("").astype(str).str.strip()
    found = _TYPE.match(datatype or "")
    kind, size, scale = (found.group(1).lower(), found.group(2), found.group(3)) if found else ("", None, None)
    bad, why = pd.Series(False, index=v.index), ""
    if kind in _TEXT and size:
        bad, why = v.str.len() > int(size), f"longer than {size} characters"
    elif kind in _WHOLE:
        bad, why = ~v.str.fullmatch(r"[+-]?\d+"), "not a whole number"
    elif kind in _NUMBER:
        number = v.str.fullmatch(r"[+-]?\d+(\.\d+)?")
        bad, why = ~number, "not a number"
        if size:
            room = int(size) - int(scale or 0)
            long = number & (v.str.replace(r"^[+-]", "", regex=True).str.split(".").str[0].str.lstrip("0").str.len() > room)
            if long.any():
                bad, why = bad | long, why + f", or more than {room} digits before the decimal point" if bad.any() else f"more than {room} digits before the decimal point"
    elif kind == "date":
        bad, why = rules.read_dates(v, date_format, planner.ISO).isna(), f"not a date written {date_format}"
    elif kind == "timestamp":
        bad, why = pd.to_datetime(v, errors="coerce", format="mixed").isna(), "not a date and time"
    return bad & (v != ""), why


def conform(mapper, out):
    """{target: {"count", "why", "examples"}} for the columns of a table's output that hold values the
    declared type will not take: the load would fail on them."""
    table, found = mapper.targets[0].split(".", 1)[0], {}
    for column in out.columns:
        target = f"{table}.{column}"
        style = getattr(mapper, "profiles", {}).get(target, {})
        bad, why = misfits(out[column], mapper.datatypes.get(target, ""), style.get("date_format") if style.get("date", 0) >= 0.9 else planner.ISO)
        if bad.any():
            found[target] = {"count": int(bad.sum()), "why": why, "examples": out[column][bad].astype(str).drop_duplicates().head(3).tolist()}
    return found


# ---- suggestions -------------------------------------------------------------------------

def numbered(columns):
    """Columns that differ only in a number: [{"template": "collateral # type", "columns": {1: name, 2: name}}],
    for templates with at least two numbers. Candidates for a repeating group (or for a join).
    A name with several numbers is numbered by the one in the place its siblings with a single number carry
    theirs: after the first word (ADR1-TYP, so ADR1-LN1 is "adr # ln1") or at the end (ADR-TYP-1, as a copybook's
    OCCURS is flattened, so ADR-LN1-1 is "adr ln1 #"); else by its first."""
    template = lambda n, r: re.sub(r"\s+", " ", f"{n[:r.start()]} # {n[r.end():]}").strip()
    named = {c: (_name(c), list(re.finditer(r"\d+", _name(c)))) for c in columns}
    places = {}  # first word -> where its single-numbered names carry the number: ("start", index) or ("end", from the end)
    for n, runs in named.values():
        if len(runs) == 1:
            words = template(n, runs[0]).split()
            places.setdefault(words[0], set()).update({("start", words.index("#")), ("end", len(words) - 1 - words.index("#"))})
    found = {}
    for c, (n, runs) in named.items():
        if runs:
            def fits(r, side):
                words = template(n, r).split()
                return (side, words.index("#") if side == "start" else len(words) - 1 - words.index("#")) in places.get(words[0], set())
            # the place counted from the end first: ADR-LN1-1 against ADR-TYP-1 has its set number last, whatever comes before it
            pick = next((r for side in ("end", "start") for r in runs if fits(r, side)), runs[0]) if len(runs) > 1 else runs[0]
            found.setdefault(template(n, pick), {})[int(pick.group())] = c
    return [{"template": t, "columns": dict(sorted(cols.items()))} for t, cols in found.items() if len(cols) >= 2]


def _bare(column):
    """The column's name without its number, for matching a numbered column to a target."""
    return re.sub(r"\d+", " ", _name(column))


def similarity(mappers, columns):
    """{table: array (column, target)} of header similarity, a numbered column also tried without its number."""
    return {t: np.array([np.maximum(m._header_scores(c), m._header_scores(_bare(c))) for c in columns]).reshape(len(columns), -1)
            for t, m in mappers.items()}


def filter_values(src, keep=()):
    """{column: its distinct values} for the columns that could route rows: 2 to MAX_FILTER_VALUES
    values, none blank, and each value on FILTER_REPEATS rows on average. Without the last test a
    ten-row file offers every column, identifiers included, since none of them has many values.
    keep: columns to include whatever their values (a filter already suggested or approved)."""
    out = {}
    for c in src.columns:
        v = src[c].fillna("").astype(str).str.strip()
        groups = 2 <= v.nunique() <= MAX_FILTER_VALUES and (v != "").all() and v.nunique() * FILTER_REPEATS <= len(v)
        if groups or c in keep:
            out[c] = sorted(v.unique())
    return out


def set_likeness(sub, bar=MATCHED):
    """How alike a numbered set and a table are, as Cupid has it for two structures (Madhavan, Bernstein, Rahm,
    "Generic Schema Matching with Cupid", VLDB 2001): the share of the leaves of both, the set's columns and the
    table's, with a strong link (a likeness from bar) to some leaf of the other. sub: (set column, target).
    Many set columns that all name one target count for little: ADR1-CITY, ADR1-PIN ... each like BP_BASIC's
    SHRT_ADRS1 (Short Address 1) once named in words, against BP_ADDRESS's CITY, ADDRS_SHRTCODE, STATE."""
    strong = sub >= bar
    return float((strong.any(axis=1).sum() + strong.any(axis=0).sum()) / sum(sub.shape)) if sub.size else 0.0


SET_BOOST = 1.2  # Cupid's c_inc: a set's columns lean this much towards the table the set is given to (capped at 1)


def set_columns(spec):
    """The columns a table's rows read its numbered set from (the first member's names, as frame() renames them)."""
    g = (spec or {}).get("group")
    return list(g["members"][0]) if g else []


def _leaves(mapper, src, cols):
    """(set column, target) of the matcher's full score, as a column is placed with: names, the values' vote, code
    labels, logical names. Cupid's leaf likeness is the elements' combined one, not their names alone: by names,
    CUSTMAST's Identity Document Type / Expiry Date went to BP_DOCUMNT's Document Level Type / Expiry Date, while
    58% of ID1-TYP's values (PAN, VOTR...) are codes of BP_IDENTFN's IDENTIFIER_TYP and none of BP_DOCUMNT's lists."""
    classes = list(mapper.name_model.classes)
    out = np.zeros((len(cols), len(classes)))
    for r in mapper.match(src[cols], k=len(classes)).itertuples():
        out[cols.index(r.source_column), classes.index(r.target)] = r.score
    return out


def _groups(mappers, columns, sim, templates, repeats=None, src=None):
    """{table: {"members": [[columns]]}}: the repeating groups of a row and the table each feeds.
    Numbered templates form one set by their first word (adr # typ, adr # ln1: the addresses; id # typ: the
    identifiers; coll id #, coll value #: the collateral). A set may feed a table when at least two of its templates name
    different columns of it and they share at least two numbers; it is given to the one such table it is most alike
    (set_likeness, on the full score of each column from the bar a column is placed from: _leaves; on the names
    alone without src), and a table takes one set at most. A table whose target data holds one row per parent (repeats
    False, learned at training) takes none.
    repeats: {table: True / False} an admin set, in place of what was learned."""
    sets = {}
    for tpl in templates:
        lead = tpl["template"].split()[0]
        if lead != "#":
            sets.setdefault(lead, []).append(tpl)
    offers = []
    for lead, tpls in sets.items():
        for t, m in mappers.items():
            if (repeats or {}).get(t, getattr(m, "repeats", None)) is False:
                continue
            fit = [(sim[t][columns.index(next(iter(tpl["columns"].values())))], tpl) for tpl in tpls]
            fit = [(s, tpl) for s, tpl in fit if s.size and s.max() >= MATCHED]
            numbers = set.intersection(*[set(tpl["columns"]) for _, tpl in fit]) if fit else set()
            if len({int(s.argmax()) for s, _ in fit}) >= 2 and len(numbers) >= 2:
                # the rest of the set comes too, whatever its names match (adr # ln 1 beside adr # city)
                members = [[tpl["columns"][n] for tpl in tpls if numbers <= set(tpl["columns"])] for n in sorted(numbers)]
                cols = [c for one in members for c in one]
                alike = set_likeness(_leaves(m, src, cols), planner.PLACE_FROM) if src is not None else set_likeness(sim[t][[columns.index(c) for c in cols]])
                offers.append((alike, lead, t, members))
    out, given = {}, set()
    for _, lead, t, members in sorted(offers, key=lambda o: o[0], reverse=True):
        if lead not in given and t not in out:
            out[t] = {"members": members}
            given.add(lead)
    return out


def suggest(mappers, src, approved=(), table_terms=None, repeats=None):
    """What the file seems to feed. One entry per table, most likely first:
    {"table", "suggested", "basis", "matched", "own": [source columns], "filter", "group"}.
    approved: [{"table", "filter", "group"}] already approved for this source system, used as they are
    where the file still has their columns.
    A table is suggested when
      - a record-type column names it (rows with rec_type = LOAN feed loan), or
      - at least two columns match two of its columns by name better than they match any other table (shared names
        such as customer_id or currency count for no one); one such column is enough when every
        mandatory column of the table is matched. The key need not be among them: it is often named
        differently (loan_ref), and the plan or the reviewer finds it;
      - or one such column, when the table's logical name is the closest of all to the source object's
        (table_terms: {table: how alike the two logical names are}, from names.table_terms).
    repeats: {table: True / False} an admin set: whether the table holds several rows per parent (see _groups)."""
    columns = list(src.columns)
    sim = similarity(mappers, columns)
    best = {t: s.max(axis=1) if s.size else np.zeros(len(columns)) for t, s in sim.items()}
    templates = numbered(columns)

    # record type: the column whose values name the most tables. Most of its values must name a table
    # and at least two tables must be named: one value that happens to read like a table name
    # (payment_type = FEE) routes nothing.
    routes = {}
    for column, values in filter_values(src).items():
        named = {}
        for v in values:
            scores = sorted(((word_similarity(_name(v), _name(t)), t) for t in mappers), reverse=True)  # a value, not a name: no glossary
            if scores[0][0] >= NAMES_TABLE and (len(scores) < 2 or scores[1][0] < scores[0][0]):
                named.setdefault(scores[0][1], []).append(v)
        if len(named) >= 2 and sum(map(len, named.values())) * 2 >= len(values) and len(named) > len(routes.get("named", {})):
            routes = {"column": column, "named": named}

    groups = _groups(mappers, columns, sim, templates, repeats, src)
    out = []
    for t, m in mappers.items():
        classes = list(m.name_model.classes)
        hit = sim[t].max(axis=0) >= MATCHED if sim[t].size else np.zeros(len(classes), bool)
        others = np.max([best[o] for o in mappers if o != t], axis=0) if len(mappers) > 1 else np.zeros(len(columns))
        own = [c for i, c in enumerate(columns) if best[t][i] >= MATCHED and best[t][i] - others[i] >= EXCLUSIVE]
        complete = all(hit[classes.index(k)] for k in getattr(m, "mandatory", []))
        named = {int(sim[t][columns.index(c)].argmax()) for c in own}  # two columns that name the same target count once
        terms = table_terms or {}
        closest = bool(terms) and terms.get(t, 0) >= NAMED_TABLE and terms.get(t, 0) == max(terms.values())
        by_columns = len(named) >= 2 or (len(named) == 1 and complete)
        by_set = t in groups  # a numbered set is most alike this table: its columns may all be like other tables' too
        likely = by_columns or by_set or (closest and len(named) >= 1)
        entry = {"table": t, "suggested": bool(likely), "basis": "column names" if by_columns or not likely else "numbered set" if by_set else "table name",
                 "matched": int(hit.sum()), "own": own, "filter": None, "group": None}
        if t in routes.get("named", {}):
            entry.update(suggested=True, basis="record type", filter={"column": routes["column"], "values": routes["named"][t]})
        entry["group"] = groups.get(t)
        out.append(entry)

    for a in approved:  # what an admin approved for this source system wins, where the file still fits it
        entry = next((e for e in out if e["table"] == a["table"]), None)
        spec = {"filter": a.get("filter"), "group": a.get("group")}
        try:
            check(spec, src)
        except ValueError:
            continue
        if entry:
            entry.update(suggested=True, basis="approved earlier", **spec)
    if not any(e["suggested"] for e in out):
        return sorted(out, key=lambda e: -len(e["own"]))
    return sorted(out, key=lambda e: (not e["suggested"], -len(e["own"])))


def offered(mappers, specs, table, src, log=None, source_system=""):
    """The columns of frame(src, specs[table]) that this table's plan may use.
    specs: {table: structure} of every table the file feeds. With one table, every column. With several:
      - a column of a repeating group goes to the table that has the group, and to no other;
      - a column that is blank in every row that feeds the table is not offered, nor is a column that
        only routes rows (rec_type), unless its name matches a column of the table;
      - a table with a row filter gets every other column: in a record-type file the same column
        (amount, date) means something else for each record type, so names cannot share them out;
      - a column whose name matches a column of some chosen table goes to the table(s) it matches best,
        and one whose name only leans towards a table (loan_ref / loan_id) goes to that table;
      - a column whose name says nothing goes to a table only when its values are labels of one of
        that table's code lists; otherwise it is left for the reviewer to place;
      - a column an approved rule of this source system reads is always offered."""
    f = frame(src, specs[table])
    if len(specs) == 1:
        return list(f.columns)
    grouped = {t: {c for m in (s.get("group") or {}).get("members") or [] for c in m} for t, s in specs.items()}
    chosen = {t: mappers[t] for t in specs}
    sim = similarity(chosen, list(f.columns))
    best = {t: s.max(axis=1) for t, s in sim.items()}
    keep = set()
    if log is not None and len(log):
        mine = log[(log.source_system == source_system) & log.status.isin(LIVE) & log.target.isin(mappers[table].targets)]
        known = {_name(c) for sources in mine.sources for c in sources}
        keep = {c for c in f.columns if _name(c) in known}
    routing = {s["filter"]["column"] for s in specs.values() if s.get("filter")}
    filtered = bool(specs[table].get("filter"))
    out = []
    for i, c in enumerate(f.columns):
        top = max(b[i] for b in best.values())
        if c in keep or c in grouped[table]:
            out.append(c)
        elif any(c in g for g in grouped.values()) or _clean(f[c]).empty:
            continue
        elif c in routing and best[table][i] < MATCHED:
            continue
        elif filtered:
            out.append(c)
        elif top >= MATCHED:
            if best[table][i] >= top - 0.05:
                out.append(c)
        elif top >= LEANS:
            if best[table][i] == top:
                out.append(c)
        else:
            values = list(_clean(f[c]).head(300))
            if values and mappers[table]._code_evidence(values).max() >= 0.5:
                out.append(c)
    return out


def demo():
    # values a declared type will not take; a blank goes in as NULL and an unknown type is not checked
    bad = lambda values, datatype, fmt=planner.ISO: misfits(pd.Series(values), datatype, fmt)[0].tolist()
    assert bad(["abc", "abcdef", ""], "VARCHAR2(5)") == [False, True, False]
    assert bad(["12", "1234", "x", "-7", "012"], "NUMBER(3)") == [False, True, True, False, False]
    assert bad(["12.50", "1234567.1", "1,200"], "DECIMAL(8,2)") == [False, True, True]
    assert bad(["5", "5.0"], "INTEGER") == [False, True] and bad(["x"], "BLOB") == [False]
    assert bad(["2024-03-31", "31/03/2024", ""], "DATE") == [False, True, False]
    assert bad(["31/03/2024", "2024-03-31"], "DATE", "DD/MM/YYYY") == [False, True]
    assert bad(["2024-03-31 10:00:00", "soon"], "TIMESTAMP") == [False, True]

    src = pd.DataFrame({
        "rec": ["A", "A", "B", "A"], "id": ["1", "1", "9", ""], "name": ["x", "x", "q", "z"],
        "c1_type": ["RE", "RE", "", "SEC"], "c1_val": ["10", "10", "", "5"], "c2_type": ["CASH", "", "", ""], "c2_val": ["7", "", "", ""],
    })
    spec = {"filter": {"column": "rec", "values": ["A"]}, "group": {"members": [["c1_type", "c1_val"], ["c2_type", "c2_val"]]}}
    check(spec, src)
    f = frame(src, spec)
    assert list(f.columns) == ["rec", "id", "name", "c1_type", "c1_val"]
    assert f.c1_type.tolist() == ["RE", "RE", "SEC", "CASH"] and f.id.tolist() == ["1", "1", "", "1"]   # B filtered out, empty members skipped
    assert used(spec, [{"sources": ["c1_type"]}, {"sources": ["id"]}]) == {"rec", "id", "c1_type", "c2_type"}
    assert frame(src, {}).equals(src)

    out, report = finish(f[["id", "c1_type", "c1_val"]], ["id", "c1_type"])
    assert out.values.tolist() == [["1", "RE", "10"], ["1", "CASH", "7"]]
    assert (report["rows"], report["written"], report["blank_key"], report["duplicates"], report["conflicts"]) == (4, 2, 1, 1, 0)
    out, report = finish(f[["id", "c1_val"]], ["id"])                                   # the same id with 10 and with 7
    assert report["conflicts"] == 1 and report["conflict_examples"] == [{"key": {"id": "1"}, "differs": {"c1_val": ["10", "7"]}}]
    assert finish(f, [])[0] is f and finish(f, ["nope"])[1]["written"] == 4

    for bad in ({"filter": {"column": "nope", "values": ["A"]}}, {"filter": {"column": "rec", "values": []}},
                {"group": {"members": [["c1_type"]]}}, {"group": {"members": [["c1_type"], ["c1_type"]]}},
                {"group": {"members": [["c1_type", "c1_val"], ["c2_type"]]}}):
        try:
            check(bad, src)
            raise AssertionError(bad)
        except ValueError:
            pass
    found = numbered(["c1_type", "c2_type", "c1_val", "c2_val", "tier1_capital", "addr_line_1", "addr_line_2", "name"])
    assert [t["template"] for t in found] == ["c # type", "c # val", "addr line #"] and found[0]["columns"] == {1: "c1_type", 2: "c2_type"}
    suffixed = numbered(["ADR-TYP-1", "ADR-LN1-1", "ADR-LN2-1", "ADR-TYP-2", "ADR-LN1-2", "ADR-LN2-2"])      # a copybook's OCCURS: the set at the end
    assert [(t["template"], t["columns"]) for t in suffixed] == [("adr typ #", {1: "ADR-TYP-1", 2: "ADR-TYP-2"}), ("adr ln1 #", {1: "ADR-LN1-1", 2: "ADR-LN1-2"}),
                                                                 ("adr ln2 #", {1: "ADR-LN2-1", 2: "ADR-LN2-2"})]
    found = numbered(["ADR1-TYP", "ADR1-LN1", "ADR1-LN2", "ADR2-TYP", "ADR2-LN1", "ADR2-LN2"])                # the address is the set, not the line
    assert [(t["template"], t["columns"]) for t in found] == [("adr # typ", {1: "ADR1-TYP", 2: "ADR2-TYP"}), ("adr # ln1", {1: "ADR1-LN1", 2: "ADR2-LN1"}),
                                                              ("adr # ln2", {1: "ADR1-LN2", 2: "ADR2-LN2"})]
    many = pd.concat([src] * 2, ignore_index=True)                                     # eight rows
    routes = filter_values(many)
    assert routes == {"rec": ["A", "B"]}              # id has a blank; name has three values in eight rows: an attribute, not a router
    assert filter_values(src) == {} and filter_values(src, keep=["rec"]) == {"rec": ["A", "B"]}   # four rows are too few to tell
    # Cupid's likeness: four set columns naming four targets beat four naming one (Short Address 1), however high
    one = np.array([[0.7, 0, 0, 0]] * 4)
    four = np.eye(4) * 0.65
    assert set_likeness(four) == 1.0 and set_likeness(one) == 5 / 8 and set_likeness(np.zeros((4, 4))) == 0.0
    print("ok")


if __name__ == "__main__":
    demo()
