"""The mapping as SQL: INSERT INTO target (...) SELECT ... FROM a staging table holding the file.

Generic ANSI SQL, meant to be read and adjusted by the ETL team before it is run. Each rule of
rules.py has its expression here; test_core.py runs both on the same data and compares. Where
ANSI has no way to say something, the expression calls a function that does not exist
(REVIEW_LAST_WORD), so the statement fails until someone replaces it, and a note says with what.
The staging table is expected to hold the file as loaded: one text column per source column,
named exactly as in the file.

The same statement can be written for one database (DIALECTS, chosen with speaking()). The PostgreSQL
form is run by test_core.py, in DuckDB. The Oracle and DB2 forms have never been run against those
databases: no test here can, and each file says so at its top.
"""
import re
from contextlib import contextmanager
from contextvars import ContextVar

import rules
from codemap import fold

_CHAR_TYPE = re.compile(r"\s*(n?var)?char|\s*text|\s*string|\s*clob", re.I)
_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
# date format -> where year, month and day start (1-based); the month is two digits unless given as a name
_DATE_PARTS = {
    "YYYY-MM-DD": (1, 6, 9), "DD/MM/YYYY": (7, 4, 1), "DD-MM-YYYY": (7, 4, 1), "DD.MM.YYYY": (7, 4, 1), "MM/DD/YYYY": (7, 1, 4),
    "YYYY/MM/DD": (1, 6, 9), "YYYYMMDD": (1, 5, 7), "DD-Mon-YYYY": (8, 4, 1), "DD Mon YYYY": (8, 4, 1), "YYYY-MM-DD HH:MM:SS.f": (1, 6, 9),
    "YYMMDD": (1, 3, 5),  # a two-digit year: the century is put on as rules.PIVOT says
}


DIALECTS = {"ansi": "Generic ANSI SQL", "postgresql": "PostgreSQL", "oracle": "Oracle", "db2": "DB2 for Linux, UNIX and Windows"}
_RUN = {"ansi": "it has not been run against your database", "postgresql": "this form is tested in DuckDB, not in PostgreSQL itself",
        "oracle": "the Oracle form has NEVER been run against an Oracle database", "db2": "the DB2 form has NEVER been run against a DB2 database"}
_DIALECT = ContextVar("dialect", default="ansi")
_SPACE = "[[:space:]]"  # as both Oracle and DB2 (ICU) read it
_LAST, _MIDDLE = r"^.*\s", r"^\S+\s*|\s*\S+$"  # what to take away to leave the last word, or those between the first and last


@contextmanager
def speaking(dialect):
    """The statements built inside are written for this database."""
    if dialect not in DIALECTS:
        raise ValueError(f"the SQL can be written for: {', '.join(DIALECTS)}")
    token = _DIALECT.set(dialect)
    try:
        yield
    finally:
        _DIALECT.reset(token)


def _sub(x, start, length):
    if _DIALECT.get() == "oracle":
        return f"SUBSTR({x}, {start}, {length})"
    if _DIALECT.get() == "db2":  # SUBSTR fails where the value is shorter; SUBSTRING does not
        return f"SUBSTRING({x}, {start}, {length}, CODEUNITS32)"
    return f"SUBSTRING({x} FROM {start} FOR {length})"


def _pos(needle, x):
    return {"oracle": f"INSTR({x}, {needle})", "db2": f"LOCATE({needle}, {x})"}.get(_DIALECT.get(), f"POSITION({needle} IN {x})")


def _len(x):
    return {"oracle": f"LENGTH({x})", "db2": f"CHARACTER_LENGTH({x}, CODEUNITS32)"}.get(_DIALECT.get(), f"CHAR_LENGTH({x})")


def _blank(x, filled=False):
    """x holds nothing (or, filled: something). Oracle keeps an empty text as NULL, so it is asked that way there."""
    if _DIALECT.get() == "oracle":
        return f"{x} IS {'NOT ' if filled else ''}NULL"
    return f"{x} {'<>' if filled else '='} ''"


def _alias(name):
    return name if _DIALECT.get() == "oracle" else f"AS {name}"  # Oracle takes no AS before a table's alias


def _decimal():
    return "DECIMAL(31, 10)" if _DIALECT.get() == "db2" else "DECIMAL(38, 10)"  # 31 digits is the most DB2 holds


def _pattern(text):
    """text as a regular expression that matches exactly it."""
    return re.sub(r"([\\.^$*+?()\[\]{}|])", r"\\\1", text)


def ident(name):
    """A source column or staging name exactly as given, whatever characters it has."""
    return '"' + str(name).replace('"', '""') + '"'


def lit(value):
    return "'" + str(value).replace("'", "''") + "'"


def _name(name):
    """A target table or column name: bare when it is a plain identifier, quoted otherwise."""
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else ident(name)


def staging_name(name):
    """The staging table as it will appear in the statement; refused unless it is a plain, optionally
    schema-qualified, name. It comes from a text box, so it is checked rather than escaped."""
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*){0,2}", name):
        raise ValueError("the staging table must be a plain name such as stg_loans or staging.loans")
    return name


def expression(a):
    """(SQL text expression, [review notes]) producing what rules.apply produces for assignment a."""
    sql, notes = _one(a["rule"], a.get("params") or {}, [ident(c) for c in a["sources"]], list(a["sources"]))
    for rule, params in rules.steps(a.get("params")):  # each further rule reads what the one before wrote
        sql, more = _one(rule, params, [f"({sql})"], [])
        notes += more
    return sql, notes


def _when(params, cols, names):
    """CASE WHEN the first column passes the test THEN one value ELSE another, as rules._when."""
    by, x, test, notes = dict(zip(names, cols)), f"TRIM({cols[0]})", params.get("test", "in"), []
    if test == "in":
        values = [v.strip().lower() for v in str(params.get("values", "")).split("|") if v.strip()]
        cond = f"LOWER({x}) IN ({', '.join(lit(v) for v in values)})" if values else "1 = 0"
    elif test in ("blank", "not_blank"):
        cond = _blank(f"COALESCE({x}, '')", test == "not_blank")
    elif test in ("gt", "lt"):
        than, op = str(params.get("than", "")).strip(), ">" if test == "gt" else "<"
        try:
            cond = f"CAST(NULLIF({x}, '') AS {_decimal()}) {op} {float(than)!r}"
            notes.append("The comparison casts the column to a number: a value that is not one fails the statement, where the app only reports it.")
        except ValueError:
            read, more = _one("date", {"format": params.get("format", "YYYY-MM-DD")}, [cols[0]], [])
            cond, notes = f"NULLIF({read}, '') {op} {lit(than)}", notes + more
    elif test == "same_as":
        cond = _blank(f"COALESCE({x}, '')", True) + f" AND LOWER({x}) = LOWER(TRIM({by[params['same_as']]}))"
    else:
        raise ValueError(f"unknown test: {test}")
    no = f"TRIM({by[params['otherwise_column']]})" if params.get("otherwise_column") else lit(params.get("otherwise", ""))
    return f"CASE WHEN {cond} THEN {lit(params.get('value', ''))} ELSE {no} END", notes


def _one(rule, params, cols, names):
    """One rule over column expressions already in SQL (a column's name, or the rule before it)."""
    notes = []
    if rule == "when":
        return _when(params, cols, names)
    if rule == "constant":
        return lit(params.get("value", "")), notes
    if rule == "sequence":
        width, start = int(params.get("width", 1)), int(params.get("start", 1))
        notes.append("Running number: a staging table has no row order, so the numbers will not match the mapped file row for row; "
                     "order by a real column if the order matters. With a repeating group every SELECT numbers from the start again.")
        over = {"ansi": "ORDER BY 1", "oracle": "ORDER BY NULL"}.get(_DIALECT.get(), "")
        return f"{lit(params.get('prefix', ''))} || LPAD(CAST({start - 1} + ROW_NUMBER() OVER ({over}) AS VARCHAR({width + 10})), {width}, '0')", notes
    x = f"TRIM({cols[0]})"
    if rule == "copy":
        return cols[0], notes
    if rule == "trim":
        return x, notes
    if rule in ("upper", "lower"):
        return f"{rule.upper()}({x})", notes
    if rule == "lpad":
        width, fill = int(params.get("width", 0)), str(params.get("fill", "0"))[:1] or "0"
        if _DIALECT.get() == "ansi":
            notes.append("LPAD is not in every dialect (SQL Server: RIGHT(REPLICATE(fill, width) + value, width)).")
        return f"CASE WHEN {_blank(x)} OR {_len(x)} >= {width} THEN {x} ELSE LPAD({x}, {width}, {lit(fill)}) END", notes
    if rule == "first_word":
        notes.append("First word: this splits on a single space; the app splits on any run of white space.")
        space = _pos("' '", x)
        return f"CASE WHEN {space} = 0 THEN {x} ELSE {_sub(x, 1, space + ' - 1')} END", notes
    if rule in ("last_word", "middle_words") and _DIALECT.get() == "postgresql":
        return f"REGEXP_REPLACE({x}, {lit(_LAST if rule == 'last_word' else _MIDDLE)}, '', 'g')", notes
    if rule in ("last_word", "middle_words") and _DIALECT.get() in ("oracle", "db2"):
        if _DIALECT.get() == "db2":
            notes.append("REGEXP_SUBSTR and REGEXP_REPLACE need DB2 11.1 or later.")
        if rule == "last_word":
            return f"REGEXP_SUBSTR({x}, '[^{_SPACE}]+$')", notes
        return f"REGEXP_REPLACE({x}, '^[^{_SPACE}]+{_SPACE}*|{_SPACE}*[^{_SPACE}]+$', '')", notes
    if rule == "last_word":
        notes.append("Last word has no ANSI form. Replace REVIEW_LAST_WORD, e.g. PostgreSQL: regexp_replace(value, '^.*\\s', '').")
        return f"REVIEW_LAST_WORD({x})", notes
    if rule == "middle_words":
        notes.append("Words between the first and last have no ANSI form. Replace REVIEW_MIDDLE_WORDS, "
                     "e.g. PostgreSQL: regexp_replace(value, '^\\S+\\s*|\\s*\\S+$', '', 'g').")
        return f"REVIEW_MIDDLE_WORDS({x})", notes
    if rule == "split_part":
        delimiter, index = lit(params.get("delimiter", ",")), int(params.get("index", 1))
        if index == 1:
            return f"TRIM(CASE WHEN {_pos(delimiter, x)} = 0 THEN {x} ELSE {_sub(x, 1, _pos(delimiter, x) + ' - 1')} END)", notes
        if _DIALECT.get() in ("oracle", "db2"):  # the n-th piece, an empty one counted: what is before the n-th delimiter or the end
            if _DIALECT.get() == "db2":
                notes.append("REGEXP_SUBSTR needs DB2 11.1 or later.")
            piece = lit(f"(.*?)({_pattern(str(params.get('delimiter', ',')))}|$)")
            flags = "NULL" if _DIALECT.get() == "oracle" else "'c'"
            return f"TRIM(REGEXP_SUBSTR({x}, {piece}, 1, {index}, {flags}, 1))", notes
        if _DIALECT.get() == "postgresql":
            return f"TRIM(SPLIT_PART({x}, {delimiter}, {index}))", notes
        notes.append("SPLIT_PART exists in PostgreSQL, Snowflake and DuckDB; elsewhere replace it with the dialect's own.")
        return f"TRIM(SPLIT_PART({x}, {delimiter}, {index}))", notes
    if rule == "substring":
        return _sub(x, int(params.get("start", 1)), int(params.get("length", 1))), notes
    if rule == "join":
        separator = lit(params.get("separator", " "))
        parts = [f"COALESCE(TRIM({c}), '')" for c in cols]
        out = parts[0]
        for i in range(1, len(parts)):  # the separator only between two parts that both have something
            before = " || ".join(parts[:i])
            out += f" || CASE WHEN {_blank(parts[i], True)} AND {_blank(f'({before})', True)} THEN {separator} ELSE '' END || {parts[i]}"
        return out, notes
    if rule == "date":
        fmt, to = params.get("format", "YYYY-MM-DD"), params.get("to", "YYYY-MM-DD")
        if "Mon" in to:
            raise ValueError("the SQL cannot write a date with a month name; choose a numeric date format for the target")
        year, month, day = _DATE_PARTS[fmt]
        mm = _sub(x, month, 2)
        if "Mon" in fmt:
            whens = " ".join(f"WHEN {lit(m)} THEN {lit(f'{i:02d}')}" for i, m in enumerate(_MONTHS, 1))
            mm = f"CASE UPPER({_sub(x, month, 3)}) {whens} END"
        notes.append(f"Date read as {fmt} by character position: assumes two-digit days and months.")
        part = {"YYYY": _sub(x, year, 4), "MM": mm, "DD": _sub(x, day, 2)}
        if fmt == "YYMMDD":
            yy = _sub(x, year, 2)
            part["YYYY"] = f"CASE WHEN {yy} < {lit(f'{rules.PIVOT:02d}')} THEN '20' ELSE '19' END || {yy}"
            notes.append(f"A two-digit year below {rules.PIVOT} is read as 20xx, from {rules.PIVOT} as 19xx.")
        to = to.replace("HH:MM:SS.f", "00:00:00.0")  # a date: the time is midnight
        written = " || ".join(part.get(piece, lit(piece)) for piece in re.split("(YYYY|MM|DD)", to) if piece)  # e.g. YYYYMMDD, DD/MM/YYYY
        return f"CASE WHEN {_blank(x)} THEN '' ELSE {written} END", notes
    if rule == "number":
        thousands, decimal = rules.NUMBER_STYLES.get(params.get("style"), ("", "."))
        out = f"REPLACE({x}, {lit(thousands)}, '')" if thousands else x
        if decimal != ".":
            out = f"REPLACE({out}, {lit(decimal)}, '.')"
        if _DIALECT.get() == "ansi":
            notes.append("REPLACE is outside core ANSI SQL, though nearly every dialect has it.")
        return out, notes
    raise ValueError(f"unknown rule: {rule}")


def joined(staging, join, columns):
    """The rows of several staging tables as joins.frame gives them, as a FROM: the main file's table with each
    looked-up file's LEFT JOINed on the columns it was matched by, its other columns named object.column.
    staging: {object: staging table name}; join: frame()'s report with "main"; columns: those of the joined rows."""
    main, lines = join["main"], []
    side = lambda obj, column: f"{'main_file' if obj == main else ident(obj)}.{ident(column)}"
    picked = [f"{ident(o)}.{ident(c[len(o) + 1:])} AS {ident(c)}" for o in join["files"] for c in columns if c.startswith(o + ".")]
    lines.append("(SELECT " + ", ".join(["main_file.*", *picked]))
    lines.append(f"   FROM {staging_name(staging[main])} {_alias('main_file')}")
    for obj, f in join["files"].items():
        on = []
        for left, right in f["on"]:
            a, _, col = left.partition(".") if f["from"] != main else (main, "", left)
            on.append(f"TRIM({side(a, col)}) = TRIM({side(obj, right)}) AND " + _blank(f"COALESCE(TRIM({side(obj, right)}), '')", True))
        lines.append(f"   LEFT JOIN {staging_name(staging[obj])} {_alias(ident(obj))} ON " + " AND ".join(on))
    return "\n".join(lines) + ") " + _alias("joined_rows")


def statement(table, assignments, datatypes, staging, translate=None, heading=(), spec=None, keys=(), source=None):
    """The INSERT ... SELECT for one source file and target table.
    assignments: in the target's column order. datatypes: {target: declared type}, for the casts.
    translate: {target: {source value: target code}} for coded columns. heading: lines for the top comment.
    spec: the table's structure (structure.py): a row filter becomes a WHERE, each member of a repeating
    group a SELECT of its own. keys: the table's key columns; when all are filled, rows with a blank
    key are left out and identical rows collapsed (DISTINCT, or UNION between group members).
    Where a column is a running number, the rows are made distinct without it first and numbered after,
    as the app does: rows alike in everything else are written once."""
    translate, staging, spec = translate or {}, source or staging_name(staging), spec or {}  # source: a FROM built by joined()
    members = (spec.get("group") or {}).get("members") or [None]
    keyed = bool(keys) and set(keys) <= {a["target"].split(".", 1)[1] for a in assignments}
    columns, notes, queries = [], [], []
    numbered = {a["target"] for a in assignments if a["rule"] == "sequence"}
    once = bool(numbered) and len(numbered) < len(assignments)  # distinct without the running number, then numbered
    for member in members:
        rename = dict(zip(members[0], member)) if member else {}
        selects, key_sql, outer = [], [], []
        for a in assignments:
            column = a["target"].split(".", 1)[1]
            params = {k: rename.get(v, v) if k in ("same_as", "otherwise_column") else v for k, v in (a.get("params") or {}).items()}
            sql, found = expression({**a, "sources": [rename.get(c, c) for c in a["sources"]], "params": params})
            lookup = translate.get(a["target"])
            if lookup:
                whens = " ".join(f"WHEN {lit(fold(k))} THEN {lit(v)}" for k, v in lookup.items())
                sql = f"CASE LOWER(TRIM({sql})) {whens} ELSE {sql} END"  # RECEIVED and Received are one value
                found.append(f"{len(lookup)} source values are translated to target codes; any other value is passed through unchanged.")
            if keyed and column in keys and a["target"] not in numbered:  # a running number is never blank
                key_sql.append(sql)
            dtype = datatypes.get(a["target"], "")
            if dtype and not _CHAR_TYPE.match(dtype):
                sql = f"CAST(NULLIF(TRIM({sql}), '') AS {dtype})"  # the staging column is text; blank becomes NULL
            if once and a["target"] in numbered:
                outer.append(f"    {sql} AS {_name(column)}")
            else:
                selects.append(f"    {sql} AS {_name(column)}")
                outer.append(f"    {_name(column)}")
            if member is members[0]:
                columns.append(_name(column))
                notes += [f"{column}: {n}" for n in found]
        where = []
        if spec.get("filter"):
            where.append(f"TRIM({ident(spec['filter']['column'])}) IN ({', '.join(lit(str(v).strip()) for v in spec['filter']['values'])})")
        if member:  # a set of the repeating group with nothing in it is not a row
            where.append("(" + " OR ".join(_blank(f"COALESCE(TRIM({ident(c)}), '')", True) for c in member) + ")")
        where += [f"NULLIF(TRIM({k}), '') IS NOT NULL" for k in key_sql]
        query = ["SELECT DISTINCT" if once or (keyed and len(members) == 1) else "SELECT", ",\n".join(selects), f"FROM {staging}"]
        if where:
            query.append("WHERE " + "\n  AND ".join(where))
        if once:
            query = ["SELECT", ",\n".join(outer), "FROM (", *query, ") " + _alias("distinct_rows")]
        queries.append("\n".join(query))
    if spec.get("filter"):
        notes.append(f"Only rows where {spec['filter']['column']} is one of the listed values feed this table.")
    if len(members) > 1:
        notes.append(f"The file repeats this table's columns {len(members)} times in a row; each set is read by its own SELECT.")
    if once:
        notes.append("Rows alike in every column but the running number are read once, then numbered.")
    if keyed:
        notes.append(f"One row per key ({', '.join(keys)}): rows with a blank key are left out and identical rows collapsed. "
                     "Rows that share a key but differ are NOT resolved here and would all be inserted.")
    dialect = _DIALECT.get()
    if dialect == "oracle":
        notes.append("Oracle keeps an empty text as NULL: where the app writes a blank, this writes NULL, and a blank is never equal to a listed value.")
    lines = [f"-- {DIALECTS[dialect]} generated by Dovetail. Review before running: {_RUN[dialect]},",
             "-- and the parts listed below need a decision" + (" or a dialect-specific function." if dialect == "ansi" else ".")]
    lines += [f"-- {h}" for h in heading]
    lines.append("-- Each staging table is expected to hold its file as loaded: one text column per source column, named as in the file." if source else
                 f"-- {staging} is expected to hold the file as loaded: one text column per source column, named as in the file.")
    if notes:
        lines.append("--")
        lines.append("-- Review notes:")
        lines += [f"--   * {n}" for n in notes]
    lines.append("")
    lines.append(f"INSERT INTO {_name(table)} (")
    lines.append(",\n".join(f"    {c}" for c in columns))
    lines.append(")")
    lines.append(("\nUNION\n" if keyed else "\nUNION ALL\n").join(queries) + ";")
    return "\n".join(lines) + "\n"
