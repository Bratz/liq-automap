"""Rules that fill one target column: copy, split, join, reformat, tidy, or a constant.

Every rule takes the source columns as string Series (blank = "") and returns the output Series plus
a boolean Series marking the rows the rule did not fit. A misfit row still gets the rule's best
effort; it is reported, never dropped. One rule per target column: rules are not chained.

  python rules.py     self-check
"""
import re
from datetime import datetime

import pandas as pd

DATE_FORMATS = {  # name shown to the reviewer -> strptime format. A date rule reads "format" and writes "to" (default ISO).
    "YYYY-MM-DD": "%Y-%m-%d", "DD/MM/YYYY": "%d/%m/%Y", "MM/DD/YYYY": "%m/%d/%Y", "DD-MM-YYYY": "%d-%m-%Y",
    "DD.MM.YYYY": "%d.%m.%Y", "YYYY/MM/DD": "%Y/%m/%d", "YYYYMMDD": "%Y%m%d", "DD-Mon-YYYY": "%d-%b-%Y",
    "DD Mon YYYY": "%d %b %Y",
}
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
}


def _words(s):
    return s.str.split()


def _parse_date(value, fmt, to="%Y-%m-%d"):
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


def apply(rule, columns, params=None, index=None):
    """(output Series, misfit Series). columns: the source columns, in order. A blank source value
    gives a blank output and is never a misfit: emptiness is the data's business, not the rule's.
    index: the rows to produce, needed only by the rules that read no column (constant, sequence)."""
    if rule not in RULES:
        raise ValueError(f"unknown rule: {rule}")
    params = params or {}
    cols = [c.fillna("").astype(str) for c in columns]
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
        fmt, to = (DATE_FORMATS.get(params.get(k), "%Y-%m-%d") for k in ("format", "to"))
        parsed = s.map(lambda v: _parse_date(v, fmt, to) if v else "")
        return parsed.fillna(s).where(parsed.notna(), s), parsed.isna()          # unparseable: left as it was, and reported
    if rule == "number":
        thousands, decimal = NUMBER_STYLES.get(params.get("style"), ("", "."))
        parsed = s.map(lambda v: _parse_number(v, thousands, decimal) if v else "")
        return parsed.where(parsed.notna(), s), parsed.isna()
    raise AssertionError(rule)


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
    assert detect_number_style(["1,234.56", "12.50"]) == "1,234.56" and detect_number_style(["1.234,56"]) == "1.234,56"
    assert detect_number_style(["1234.56"]) is None and detect_number_style(["abc"]) is None
    assert detect_delimiter(["a, b, c", "d, e, f"]) == (",", 3) and detect_delimiter(["one two"]) is None
    out, misfit = apply("constant", [], {"value": "EUR"}, index=pd.RangeIndex(3))
    assert out.tolist() == ["EUR"] * 3 and not misfit.any()
    out, misfit = apply("sequence", [], {"prefix": "R", "width": 3, "start": 998}, index=pd.RangeIndex(3))
    assert out.tolist() == ["R998", "R999", "R1000"] and misfit.tolist() == [False, False, True]
    for rule in set(RULES) - {"constant", "sequence"}:  # every rule runs on blanks without error and never calls a blank a misfit
        out, misfit = apply(rule, [S("", "")] if rule != "join" else [S("", ""), S("", "")], {"width": 3, "index": 1, "length": 2})
        assert out.tolist() == ["", ""] and not misfit.any(), rule
    print("ok")


if __name__ == "__main__":
    demo()
