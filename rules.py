"""Rules that fill one target column: copy, split, join, reformat, tidy, a constant, or one value or
another by a condition.

Every rule takes the source columns as string Series (blank = "") and returns the output Series plus
a boolean Series marking the rows the rule did not fit. A misfit row still gets the rule's best
effort; it is reported, never dropped.

A rule may be followed by up to MAX_STEPS more, each applied to the output of the one before
("take the part after the dash, then pad it to ten"): its params then hold "then", the further rules
as JSON text [{"rule", "params"}]. Only rules that read one column can follow.
ponytail: the chain is text inside params, not a column of its own in the store, which keeps every
saved mapping as it is; a steps column if chains ever need querying.

  python rules.py     self-check
"""
import json
import re
from datetime import datetime

import pandas as pd

DATE_FORMATS = {  # name shown to the reviewer -> strptime format. A date rule reads "format" and writes "to" (default ISO).
    "YYYY-MM-DD": "%Y-%m-%d", "DD/MM/YYYY": "%d/%m/%Y", "MM/DD/YYYY": "%m/%d/%Y", "DD-MM-YYYY": "%d-%m-%Y",
    "DD.MM.YYYY": "%d.%m.%Y", "YYYY/MM/DD": "%Y/%m/%d", "YYYYMMDD": "%Y%m%d", "DD-Mon-YYYY": "%d-%b-%Y",
    "DD Mon YYYY": "%d %b %Y", "YYYY-MM-DD HH:MM:SS.f": "%Y-%m-%d %H:%M:%S.%f",  # 2011-02-22 00:00:00.0, as database extracts write a date
    "YYMMDD": "%y%m%d",  # a two-digit year, as old files write it: below PIVOT it is 20xx, from it 19xx
}
PIVOT = 50  # 060317 = 2006-03-17, 950822 = 1995-08-22
DATE_WRITE = {"YYYY-MM-DD HH:MM:SS.f": "%Y-%m-%d %H:%M:%S.0"}  # a date written in that form: the time is always midnight
NUMBER_STYLES = {  # name -> (thousands separator, decimal separator). The target style is plain: 1234.56
    "1,234.56": (",", "."), "1.234,56": (".", ","), "1 234,56": (" ", ","), "1234,56": ("", ","),
}
DELIMITERS = [",", ";", "|", "/", " - ", "-", ":"]

# rule -> (family, how many source columns, the parameters it takes). The page builds its form from this.
RULES = {
    "copy": ("as it is", 1, []),
    "trim": ("tidy", 1, []),
    "upper": ("tidy", 1, []),
    "lower": ("tidy", 1, []),
    "lpad": ("tidy", 1, ["width", "fill"]),
    "first_word": ("split", 1, []),
    "last_word": ("split", 1, []),
    "middle_words": ("split", 1, []),
    "split_part": ("split", 1, ["delimiter", "index"]),
    "substring": ("split", 1, ["start", "length"]),
    "join": ("join", None, ["separator"]),
    "date": ("format", 1, ["format"]),
    "number": ("format", 1, ["style"]),
    "constant": ("constant", 0, ["value"]),  # no source column: the same value on every row
    "sequence": ("constant", 0, ["prefix", "width", "start"]),  # no source column: R0000000000000001, ...2, in row order
    # "value" where the first column passes the test, else "otherwise" or what "otherwise_column" holds. test:
    #   in (one of "values", separated by |), blank, not_blank, gt / lt ("than": a number, or a date as
    #   YYYY-MM-DD with the column read as "format"), same_as (the column named there).
    # A column named in the params is one of the rule's sources.
    "when": ("condition", None, ["test", "values", "than", "same_as", "format", "value", "otherwise", "otherwise_column"]),
}
TESTS = ("in", "blank", "not_blank", "gt", "lt", "same_as")
STEPS = [r for r, (_, reads, _) in RULES.items() if reads == 1 and r != "copy"]  # the rules that can follow another
MAX_STEPS = 2


def _words(s):
    return s.str.split()


def _parse_date(value, fmt, to="%Y-%m-%d"):
    if fmt == "%y%m%d":  # strptime's own pivot is 69: the century is put on here, and only six digits are such a date
        if not re.fullmatch(r"\d{6}", value):
            return None
        value, fmt = ("20" if int(value[:2]) < PIVOT else "19") + value, "%Y%m%d"
    try:
        return datetime.strptime(value, fmt).strftime(to)
    except ValueError:
        return None


def _parse_number(value, thousands, decimal):
    """The number in plain form (1234.56), or None. Thousands separators must sit every three
    digits, which is what tells 1,234.56 from 1.234,56."""
    t, d = re.escape(thousands), re.escape(decimal)
    whole = rf"\d{{1,3}}({t}\d{{3}})+|\d+" if thousands else r"\d+"
    if not re.fullmatch(rf"[+-]?({whole})({d}\d+)?", value):
        return None
    return (value.replace(thousands, "") if thousands else value).replace(decimal, ".")


_TESTS = {"in": "is one of", "blank": "is blank", "not_blank": "is not blank", "gt": "is above", "lt": "is below", "same_as": "equals"}


def words(rule, sources, params=None):
    """A rule in a sentence, for a document a person reads (the mapping specification)."""
    p, source = params or {}, " + ".join(sources)
    said = {
        "copy": source, "trim": f"{source}, spaces trimmed", "upper": f"{source}, in upper case", "lower": f"{source}, in lower case",
        "lpad": f"{source}, padded on the left to {p.get('width')} with {p.get('fill', '0')!r}",
        "first_word": f"first word of {source}", "last_word": f"last word of {source}", "middle_words": f"words between the first and last of {source}",
        "split_part": f"part {p.get('index')} of {source}, split on {p.get('delimiter', ',')!r}",
        "substring": f"{p.get('length')} characters of {source} from character {p.get('start')}",
        "join": f"{source}, joined with {p.get('separator', ' ')!r}",
        "date": f"{source}, read as a date written {p.get('format', 'YYYY-MM-DD')}" + (f" and written {p['to']}" if p.get("to") else ""),
        "number": f"{source}, read as a number written {p.get('style', '1234.56')}",
        "constant": f"the value {str(p.get('value', ''))!r} on every row",
        "sequence": f"a running number from {p.get('prefix', '')}{str(p.get('start', 1)).zfill(int(p.get('width', 1) or 1))}",
        "skip": f"{source} is not migrated",
    }.get(rule, f"{rule} of {source}")
    if rule == "when":
        test = p.get("test", "in")
        what = {"in": " " + " or ".join(str(p.get("values", "")).split("|")), "gt": f" {p.get('than', '')}", "lt": f" {p.get('than', '')}", "same_as": f" {p.get('same_as', '')}"}.get(test, "")
        said = f"{str(p.get('value', ''))!r} when {sources[0] if sources else ''} {_TESTS.get(test, test)}{what}, otherwise {p.get('otherwise_column') or repr(str(p.get('otherwise', '')))}"
    try:
        return said + "".join(f"; then {words(r, ['that'], q)}" for r, q in steps(p))
    except ValueError:
        return said


def steps(params):
    """The rules that follow a rule, from its params: [(rule, params)]. ValueError if they cannot."""
    raw = (params or {}).get("then")
    if not raw:
        return []
    try:
        found = json.loads(raw) if isinstance(raw, str) else raw
        out = [(str(s["rule"]), dict(s.get("params") or {})) for s in found]
    except (TypeError, KeyError, ValueError):
        raise ValueError('the further rules must read [{"rule": ..., "params": {...}}]') from None
    if len(out) > MAX_STEPS:
        raise ValueError(f"at most {MAX_STEPS} further rules can follow a rule")
    for rule, _ in out:
        if rule not in STEPS:
            raise ValueError(f"{rule} cannot follow another rule: only a rule that reads one column can")
    return out


def apply(rule, columns, params=None, index=None):
    """(output Series, misfit Series). columns: the source columns, in order. A blank source value
    gives a blank output and is never a misfit: emptiness is the data's business, not the rule's.
    index: the rows to produce, needed only by the rules that read no column (constant, sequence).
    The rules in params["then"] are applied to the output in turn; a row any of them did not fit is a misfit."""
    out, misfit = _one(rule, columns, params, index)
    for step, its in steps(params):
        out, more = _one(step, [out], its)
        misfit = misfit | more
    return out, misfit


def _when(cols, params):
    """One value where the first column passes the test, another where it does not."""
    by = {c.name: c.str.strip() for c in cols}
    s, test = cols[0].str.strip(), params.get("test", "in")
    blank, misfit = s == "", pd.Series(False, index=s.index)

    def column(name):
        if params[name] not in by:
            raise ValueError(f"{params[name]} is named in the rule and is not one of its source columns")
        return by[params[name]]
    if test == "in":
        hit = s.str.casefold().isin([v.strip().casefold() for v in str(params.get("values", "")).split("|") if v.strip()])
    elif test in ("blank", "not_blank"):
        hit = blank if test == "blank" else ~blank
    elif test in ("gt", "lt"):
        than = str(params.get("than", "")).strip()
        try:
            limit, read = float(than), pd.to_numeric(s, errors="coerce")
        except ValueError:
            try:
                limit = datetime.strptime(than, "%Y-%m-%d")
            except ValueError:
                raise ValueError("the value to compare with must be a number, or a date written YYYY-MM-DD") from None
            read = read_dates(s, params.get("format"))
        misfit = ~blank & read.isna()                      # not a number, not a date: neither above nor below
        hit = (read > limit) if test == "gt" else (read < limit)
    elif test == "same_as":
        hit = ~blank & (s.str.casefold() == column("same_as").str.casefold())
    else:
        raise ValueError(f"unknown test: {test} (one of {', '.join(TESTS)})")
    no = column("otherwise_column") if params.get("otherwise_column") else pd.Series(str(params.get("otherwise", "")), index=s.index)
    return no.where(~hit.fillna(False), str(params.get("value", ""))), misfit


def _one(rule, columns, params=None, index=None):
    if rule not in RULES:
        raise ValueError(f"unknown rule: {rule}")
    params = params or {}
    cols = [c.fillna("").astype(str) for c in columns]
    if rule == "when":
        if not cols:
            raise ValueError("when needs the column to test")
        return _when(cols, params)
    if RULES[rule][1] == 0:
        if cols:
            raise ValueError(f"{rule} reads no source column")
        if index is None:
            raise ValueError(f"{rule} needs the rows to fill")
        if rule == "constant":
            return pd.Series(str(params.get("value", "")), index=index), pd.Series(False, index=index)
        prefix, width, start = str(params.get("prefix", "")), int(params.get("width", 1)), int(params.get("start", 1))
        out = pd.Series([f"{prefix}{start + i:0{width}d}" for i in range(len(index))], index=index, dtype=str)
        return out, out.str.len() > len(prefix) + width  # a number that outgrew its width
    if rule != "join" and len(cols) != 1:
        raise ValueError(f"{rule} takes exactly one source column")
    if not cols:
        raise ValueError("join needs at least one source column")
    s = cols[0].str.strip()
    blank = s == ""
    none = pd.Series(False, index=s.index)

    if rule == "copy":
        return cols[0], none
    if rule == "trim":
        return s, none
    if rule == "upper":
        return s.str.upper(), none
    if rule == "lower":
        return s.str.lower(), none
    if rule == "lpad":
        width, fill = int(params.get("width", 0)), str(params.get("fill", "0"))[:1] or "0"
        return s.where(blank, s.str.rjust(width, fill)), s.str.len() > width      # longer than the target: cannot pad
    if rule in ("first_word", "last_word", "middle_words"):
        words = _words(s)
        count = words.str.len().fillna(0)
        # "Smith, John" is in another order than "John Smith", and one word cannot be split
        misfit = ~blank & (s.str.contains(",") | (count < 2))
        if rule == "first_word":
            return words.str[0].fillna(""), misfit
        if rule == "last_word":
            return words.str[-1].fillna(""), misfit
        return words.str[1:-1].str.join(" ").fillna(""), misfit                   # no middle word is not a misfit
    if rule == "split_part":
        delimiter, index = str(params.get("delimiter", ",")), int(params.get("index", 1))
        parts = s.str.split(delimiter, regex=False)
        return parts.str[index - 1].fillna("").str.strip(), ~blank & (parts.str.len().fillna(0) < index)
    if rule == "substring":
        start, length = int(params.get("start", 1)), int(params.get("length", 1))
        return s.str[start - 1:start - 1 + length], ~blank & (s.str.len() < start - 1 + length)
    if rule == "join":
        separator = str(params.get("separator", " "))
        stripped = [c.str.strip() for c in cols]
        out = pd.Series([separator.join(v for v in row if v) for row in zip(*stripped)], index=s.index)
        return out, none
    if rule == "date":
        fmt = DATE_FORMATS.get(params.get("format"), "%Y-%m-%d")
        to = DATE_WRITE.get(params.get("to")) or DATE_FORMATS.get(params.get("to"), "%Y-%m-%d")
        parsed = s.map(lambda v: _parse_date(v, fmt, to) if v else "")
        return parsed.fillna(s).where(parsed.notna(), s), parsed.isna()          # unparseable: left as it was, and reported
    if rule == "number":
        thousands, decimal = NUMBER_STYLES.get(params.get("style"), ("", "."))
        parsed = s.map(lambda v: _parse_number(v, thousands, decimal) if v else "")
        return parsed.where(parsed.notna(), s), parsed.isna()
    raise AssertionError(rule)


def read_dates(s, name, default="YYYY-MM-DD"):
    """The column as pandas dates read in the named format; NaT where a value is not such a date."""
    fmt = DATE_FORMATS.get(name, DATE_FORMATS[default])
    s = s.astype(str).str.strip()
    if fmt == "%y%m%d":
        return pd.to_datetime(s.map(lambda v: _parse_date(v, fmt)), format="%Y-%m-%d", errors="coerce")
    return pd.to_datetime(s, format=fmt, errors="coerce")


def detect_date_format(values):
    """(format name, share of values it parses, other formats that parse as many) for the format
    that reads the most non-blank values, or None if none reads 90%."""
    values = [v for v in values if v]
    if not values:
        return None
    share = {name: sum(_parse_date(v, fmt) is not None for v in values) / len(values) for name, fmt in DATE_FORMATS.items()}
    best = max(share, key=share.get)
    if share[best] < 0.9:
        return None
    return best, share[best], [n for n in share if n != best and share[n] == share[best]]


def detect_number_style(values):
    """The style name if the values are numbers written with separators, None if they are plain or not numbers."""
    values = [v for v in values if v]
    if not values or sum(_parse_number(v, "", ".") is not None for v in values) / len(values) >= 0.9:
        return None
    for name, (thousands, decimal) in NUMBER_STYLES.items():
        if sum(_parse_number(v, thousands, decimal) is not None for v in values) / len(values) >= 0.9:
            return name
    return None


def detect_delimiter(values):
    """The delimiter that splits at least 90% of the non-blank values into the same number (>= 2) of parts."""
    values = [v for v in values if v]
    for d in DELIMITERS:
        counts = pd.Series([len(v.split(d)) for v in values])
        if len(counts) and counts.mode()[0] >= 2 and (counts == counts.mode()[0]).mean() >= 0.9:
            return d, int(counts.mode()[0])
    return None


def demo():
    S = lambda *v: pd.Series(list(v), dtype=str)
    names = S("James Arthur Smith", "Maria Garcia", "Cher", "Smith, John", "Maria de la Cruz", "")
    first, misfit = apply("first_word", [names])
    assert first.tolist() == ["James", "Maria", "Cher", "Smith,", "Maria", ""] and misfit.tolist() == [False, False, True, True, False, False]
    assert apply("last_word", [names])[0].tolist() == ["Smith", "Garcia", "Cher", "John", "Cruz", ""]
    assert apply("middle_words", [names])[0].tolist() == ["Arthur", "", "", "", "de la", ""]

    part, misfit = apply("split_part", [S("12 Mill Lane, Riverton, AB1 2CD", "no commas", "")], {"delimiter": ",", "index": 2})
    assert part.tolist() == ["Riverton", "", ""] and misfit.tolist() == [False, True, False]
    sub, misfit = apply("substring", [S("LN-2021-00012", "LN")], {"start": 4, "length": 4})
    assert sub.tolist() == ["2021", ""] and misfit.tolist() == [False, True]

    joined, _ = apply("join", [S("12 Mill Lane", "5 Kingsway"), S("", "Unit 4"), S("Riverton", "Ashford")], {"separator": ", "})
    assert joined.tolist() == ["12 Mill Lane, Riverton", "5 Kingsway, Unit 4, Ashford"]            # empty parts are skipped

    out, misfit = apply("date", [S("31/12/2024", "01/02/2023", "2024-01-05", "")], {"format": "DD/MM/YYYY"})
    assert out.tolist() == ["2024-12-31", "2023-02-01", "2024-01-05", ""] and misfit.tolist() == [False, False, True, False]
    out, _ = apply("date", [S("2024-12-31", "")], {"format": "YYYY-MM-DD", "to": "YYYYMMDD"})   # a target that writes dates its own way
    assert out.tolist() == ["20241231", ""]
    out, misfit = apply("number", [S("1.234,56", "12,5", "abc")], {"style": "1.234,56"})
    assert out.tolist() == ["1234.56", "12.5", "abc"] and misfit.tolist() == [False, False, True]
    out, misfit = apply("lpad", [S("42", "123456", "")], {"width": 5, "fill": "0"})
    assert out.tolist() == ["00042", "123456", ""] and misfit.tolist() == [False, True, False]
    assert apply("upper", [S(" usd ")])[0].tolist() == ["USD"] and apply("copy", [S(" usd ")])[0].tolist() == [" usd "]

    assert detect_date_format(["31/12/2024", "15/02/2023"])[:2] == ("DD/MM/YYYY", 1.0)
    assert detect_date_format(["01/02/2023", "03/04/2024"])[2] == ["MM/DD/YYYY"]                   # day and month cannot be told apart
    assert detect_date_format(["hello", "world"]) is None
    assert detect_date_format(["060317", "950822", "880402"])[:2] == ("YYMMDD", 1.0)                # two-digit years, pivot 50
    out, misfit = apply("date", [S("060317", "950822", "491231", "500101", "19950822")], {"format": "YYMMDD"})
    assert out.tolist() == ["2006-03-17", "1995-08-22", "2049-12-31", "1950-01-01", "19950822"] and misfit.tolist() == [False] * 4 + [True]
    assert detect_number_style(["1,234.56", "12.50"]) == "1,234.56" and detect_number_style(["1.234,56"]) == "1.234,56"
    assert detect_number_style(["1234.56"]) is None and detect_number_style(["abc"]) is None
    assert detect_delimiter(["a, b, c", "d, e, f"]) == (",", 3) and detect_delimiter(["one two"]) is None
    out, misfit = apply("constant", [], {"value": "EUR"}, index=pd.RangeIndex(3))
    assert out.tolist() == ["EUR"] * 3 and not misfit.any()
    out, misfit = apply("sequence", [], {"prefix": "R", "width": 3, "start": 998}, index=pd.RangeIndex(3))
    assert out.tolist() == ["R998", "R999", "R1000"] and misfit.tolist() == [False, False, True]
    # one value or another, by a test on the first column
    S2 = lambda name, *v: pd.Series(list(v), dtype=str, name=name)
    state, amount, other = S2("state", "Expired", "received", "", "Lost"), S2("amt", "150000", "99", "x", ""), S2("alt", "expired", "A", "B", "LOST")
    when = lambda cols, **p: [x.tolist() for x in apply("when", cols, p)]
    assert when([state], test="in", values="expired|lost", value="3", otherwise="7") == [["3", "7", "7", "3"], [False] * 4]
    assert when([state], test="blank", value="7", otherwise_column="state")[0] == ["Expired", "received", "7", "Lost"]
    assert when([state], test="not_blank", value="Y", otherwise="N")[0] == ["Y", "Y", "N", "Y"]
    assert when([amount], test="gt", than="100000", value="HIGH", otherwise="LOW") == [["HIGH", "LOW", "LOW", "LOW"], [False, False, True, False]]
    assert when([S2("d", "31/12/2024", "01/01/2020", "")], test="lt", than="2023-06-30", format="DD/MM/YYYY", value="OLD", otherwise="")[0] == ["", "OLD", ""]
    assert when([state, other], test="same_as", same_as="alt", value="Y", otherwise="N")[0] == ["Y", "N", "N", "Y"]
    for bad in ({"test": "maybe"}, {"test": "gt", "than": "soon"}, {"test": "same_as", "same_as": "nope"}):
        try:
            apply("when", [state], bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert words("split_part", ["REF"], {"delimiter": "-", "index": 2, "then": '[{"rule": "lpad", "params": {"width": 5}}]'}) == "part 2 of REF, split on '-'; then that, padded on the left to 5 with '0'"
    assert words("when", ["STATE"], {"test": "in", "values": "Expired|Lost", "value": "3", "otherwise": "7"}) == "'3' when STATE is one of Expired or Lost, otherwise '7'"
    assert words("join", ["A", "B"], {"separator": ", "}) == "A + B, joined with ', '" and words("constant", [], {"value": "EUR"}) == "the value 'EUR' on every row"
    # a rule followed by others, each on the output of the one before; a misfit of any is a misfit
    out, misfit = apply("split_part", [S("LN - 42", "LN - 1234567", "nodash")], {"delimiter": "-", "index": 2, "then": '[{"rule": "lpad", "params": {"width": 5}}]'})
    assert out.tolist() == ["00042", "1234567", ""] and misfit.tolist() == [False, True, True]
    assert apply("copy", [S(" ab ")], {"then": [{"rule": "trim"}, {"rule": "upper"}]})[0].tolist() == ["AB"]
    for bad in ('[{"rule": "join"}]', '[{"rule": "trim"}, {"rule": "trim"}, {"rule": "trim"}]', "not json", '[{"params": {}}]'):
        try:
            apply("copy", [S("a")], {"then": bad})
            raise AssertionError(bad)
        except ValueError:
            pass
    for rule in set(RULES) - {"constant", "sequence"}:  # every rule runs on blanks without error and never calls a blank a misfit
        out, misfit = apply(rule, [S("", "")] if rule != "join" else [S("", ""), S("", "")], {"width": 3, "index": 1, "length": 2})
        assert out.tolist() == ["", ""] and not misfit.any(), rule
    print("ok")


if __name__ == "__main__":
    demo()
