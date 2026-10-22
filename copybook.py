"""COBOL copybooks: a legacy file's layout read as a source dictionary, and a fixed-width file (EBCDIC or ASCII)
read with it into rows (ML_NOTES.md, section 16, phase D).

What is read: level numbers, PIC (X, A, 9, S, V, P), USAGE DISPLAY / COMP / COMP-4 / BINARY / COMP-5 / COMP-3 /
PACKED-DECIMAL / COMP-1 / COMP-2, SIGN LEADING / TRAILING [SEPARATE], OCCURS n [TIMES], REDEFINES, FILLER,
88-level values, and the comment lines above a field, which give its name in words. As the user chose:
  - a field of an OCCURS set is named with the occurrence as a suffix: ADR-TYP-1, ADR-TYP-2 (the set step then
    reads them as a repeating group);
  - REDEFINES: the first layout is read; the redefinitions are listed (layout["redefines"]), not read;
  - several 01 records are record types: a record is read with the layout whose first field holds one of its
    values (its VALUE, or the values of its 88 levels), and the column RECORD-LAYOUT says which;
  - 88 values are code labels of their field: 88 GNDR-MALE VALUE 'M' gives M the label "Male";
  - records are fixed-length; variable-length (RDW) is refused; text in cp037 unless another code page is chosen.
Not read: OCCURS ... DEPENDING ON (refused), level 66 RENAMES, and continuation lines of literals.

  python copybook.py     self-check
"""
import re
import struct
from decimal import Decimal

import pandas as pd

CODE_PAGES = {"cp037": "EBCDIC, US and Canada", "cp500": "EBCDIC, international", "cp1047": "EBCDIC, z/OS Latin-1",
              "cp273": "EBCDIC, Germany and Austria", "ascii": "ASCII"}
CODE_PAGE = "cp037"
LAYOUT_COLUMN = "RECORD-LAYOUT"  # with several 01 records: the record each row was read as
MAX_RECORDS = 200_000

_PIC = re.compile(r"(?:PIC|PICTURE)\s+(?:IS\s+)?(\S+)", re.I)
_OCCURS = re.compile(r"OCCURS\s+(\d+)(?:\s+TO\s+\d+)?(?:\s+TIMES)?", re.I)
_REDEFINES = re.compile(r"REDEFINES\s+([A-Z0-9-]+)", re.I)
_VALUE = re.compile(r"VALUES?\s+(?:IS\s+|ARE\s+)?(.+)$", re.I | re.S)
_LITERAL = re.compile(r"""'((?:[^']|'')*)'|"((?:[^"]|"")*)"|([+-]?\d+(?:\.\d+)?)|\b(ZEROS?|ZEROES|SPACES?)\b""", re.I)


def _lines(text):
    """(code, comment) per line of a copybook, in the fixed format (sequence area, indicator in column 7, code to
    column 72) or free-form; comment is the text of a comment line or of a *> comment."""
    out = []
    for raw in text.replace("\t", "    ").splitlines():
        line = raw.rstrip("\r\n")
        fixed = len(line) > 6 and re.fullmatch(r"[\d ]{6}", line[:6] or "") is not None and line[6] in " *-/D"
        if fixed:
            indicator, code = line[6], line[7:72]
            if indicator in "*/":
                out.append(("", line[7:72].strip(" *=-")))
                continue
        else:
            code = line
            if code.lstrip().startswith(("*", "*>")):
                out.append(("", code.strip().lstrip("*>").strip(" *=-")))
                continue
        code, _, inline = code.partition("*>")
        out.append((code, inline.strip()))
    return out


def _statements(text):
    """[(statement text, the comment above it)]: the copybook's code split at its periods."""
    out, now, said = [], "", []
    for code, comment in _lines(text):
        if not code.strip():
            if comment:
                said.append(comment)
            continue
        if comment and not now:
            said.append(comment)
        now += " " + code
        while re.search(r"\.(\s|$)", now):
            part, _, now = re.split(r"(\.)(?=\s|$)", now, maxsplit=1)[0], ".", re.split(r"\.(?=\s|$)", now, maxsplit=1)[1]
            if part.strip():
                out.append((" ".join(part.split()), " ".join(said)))
            said = []
    if now.strip():
        out.append((" ".join(now.split()), " ".join(said)))
    return out


def _pic(pic):
    """{"kind": "text" | "number", "digits", "scale", "signed", "chars"} of a PIC string such as S9(7)V99 or X(20)."""
    p = re.sub(r"(.)\((\d+)\)", lambda m: m.group(1) * int(m.group(2)), pic.upper().rstrip("."))
    if re.search(r"[XA]", p):
        return {"kind": "text", "digits": 0, "scale": 0, "signed": False, "chars": len(p)}
    whole, _, frac = p.replace("S", "").partition("V")
    return {"kind": "number", "digits": whole.count("9") + frac.count("9"), "scale": frac.count("9"), "signed": p.startswith("S"),
            "chars": whole.count("9") + frac.count("9")}


def _usage(clauses):
    c = clauses.upper()
    for usage, words in (("comp-3", ("COMP-3", "COMPUTATIONAL-3", "PACKED-DECIMAL")), ("comp-1", ("COMP-1", "COMPUTATIONAL-1")),
                         ("comp-2", ("COMP-2", "COMPUTATIONAL-2")), ("comp-5", ("COMP-5", "COMPUTATIONAL-5")),
                         ("binary", ("COMP-4", "COMPUTATIONAL-4", "BINARY", "COMP", "COMPUTATIONAL"))):
        if any(re.search(rf"(?<![A-Z0-9-]){re.escape(w)}(?![A-Z0-9-])", c) for w in words):
            return usage
    return "display"


def _size(item):
    """Bytes an elementary item takes."""
    usage, pic = item["usage"], item["pic"]
    if usage == "comp-3":
        return pic["digits"] // 2 + 1
    if usage in ("binary", "comp-5"):
        return 2 if pic["digits"] <= 4 else 4 if pic["digits"] <= 9 else 8
    if usage == "comp-1":
        return 4
    if usage == "comp-2":
        return 8
    return pic["chars"] + (1 if item["separate"] else 0)


def _literals(text):
    out = []
    for m in _LITERAL.finditer(text):
        quoted, dquoted, number, figurative = m.groups()
        out.append(quoted.replace("''", "'") if quoted is not None else dquoted.replace('""', '"') if dquoted is not None
                   else number if number is not None else ("0" if figurative.upper().startswith("ZERO") else " "))
    return out


def parse(text):
    """The copybook as a tree: [{"level", "name", "pic", "usage", "occurs", "redefines", "comment", "values": [88s],
    "children": [...]}] of its 01 records (a copybook that starts below 01 is one record)."""
    roots, stack = [], []
    for statement, comment in _statements(text):
        m = re.match(r"(\d{1,2})\s+([A-Z0-9][A-Z0-9-]*)?\s*(.*)$", statement, re.I)
        if not m:
            continue
        level, name, rest = int(m.group(1)), (m.group(2) or "FILLER").upper(), m.group(3)
        if name in ("PIC", "PICTURE", "OCCURS", "REDEFINES", "VALUE", "VALUES", "USAGE", "COMP", "COMP-3"):  # an unnamed item: FILLER
            name, rest = "FILLER", f"{m.group(2)} {rest}"
        if level == 66:
            continue
        if level == 88:
            if stack:
                v = _VALUE.search(rest)
                labels = _literals(re.sub(r"\b(THRU|THROUGH)\b.*", "", v.group(1), flags=re.I)) if v else []
                stack[-1]["values"].append((name, labels))
            continue
        if re.search(r"DEPENDING\s+ON", rest, re.I):
            raise ValueError(f"{name}: OCCURS ... DEPENDING ON is not read (a record of varying length)")
        pic = _PIC.search(rest)
        item = {"level": level, "name": name, "pic": _pic(pic.group(1)) if pic else None, "usage": _usage(rest),
                "separate": bool(re.search(r"SEPARATE", rest, re.I)), "leading": bool(re.search(r"LEADING", rest, re.I)),
                "occurs": int(_OCCURS.search(rest).group(1)) if _OCCURS.search(rest) else 1,
                "redefines": (_REDEFINES.search(rest).group(1).upper() if _REDEFINES.search(rest) else ""),
                "value": (_literals(_VALUE.search(rest).group(1)) or [None])[0] if _VALUE.search(rest) else None,
                "comment": comment, "values": [], "children": []}
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        if stack:
            stack[-1]["children"].append(item)
        else:
            roots.append(item)
        stack.append(item)
    if not roots:
        raise ValueError("no field was found: is it a COBOL copybook?")
    if roots[0]["level"] != 1:  # fields given without their 01: one record of them all
        roots = [{"level": 1, "name": "RECORD", "pic": None, "usage": "display", "separate": False, "leading": False, "occurs": 1,
                  "redefines": "", "value": None, "comment": "", "values": [], "children": roots}]
    return roots


def _group_size(item):
    if item["pic"] is not None:
        return _size(item)
    size = 0
    for child in item["children"]:
        if not child["redefines"]:
            size += _group_size(child) * child["occurs"]
    return size


def _label(value_name, field):
    """GNDR-MALE of GNDR -> Male; RES-NON-RESIDENT of RES-STS -> Non Resident."""
    first = field.split("-")[0]
    words = value_name.split("-")
    if len(words) > 1 and words[0] == first:
        words = words[1:]
    return " ".join(words).title()


def layouts(text):
    """[{"record", "length", "fields": [{"column", "offset", "size", "usage", "pic", "name", "labels"}], "redefines": [names],
    "type_values": [values of its first field that name this record]}] of every 01 record."""
    out = []
    for root in parse(text):
        fields, redefined = [], []

        def walk(item, offset, suffix, said):
            if item["redefines"]:
                redefined.append(item["name"])
                return offset
            for n in range(item["occurs"]):
                tail = suffix + (f"-{n + 1}" if item["occurs"] > 1 else "")
                if item["pic"] is not None:
                    if item["name"] != "FILLER":
                        labels = {v: _label(name, item["name"]) for name, values in item["values"] for v in values}
                        fields.append({"column": item["name"] + tail, "offset": offset, "size": _size(item), "usage": item["usage"], "pic": item["pic"],
                                       "separate": item["separate"], "leading": item["leading"], "name": item["comment"].title() if item["comment"] else "",
                                       "labels": labels, "value": item["value"]})
                    offset += _size(item)
                else:
                    for child in item["children"]:
                        offset = walk(child, offset, tail, said)
            return offset

        length = walk(root, 0, "", "")
        first = fields[0] if fields else None
        types = ([first["value"]] if first and first["value"] is not None else []) + (list(first["labels"]) if first else [])
        out.append({"record": root["name"], "length": length, "fields": fields, "redefines": redefined, "type_values": types})
    return out


def dictionary(text):
    """The copybook as a source dictionary: rows of {column, name, datatype, length} (what Admin > Source
    dictionaries keeps), and {column: {value: label}} from its 88 levels."""
    rows, labels, seen = [], {}, set()
    several = len(layouts(text)) > 1
    for lay in layouts(text):
        for f in lay["fields"]:
            if f["column"] in seen:
                continue
            seen.add(f["column"])
            p = f["pic"]
            datatype = f"CHAR({p['chars']})" if p["kind"] == "text" else f"DECIMAL({p['digits']},{p['scale']})" if p["scale"] else f"NUMBER({p['digits']})"
            rows.append({"column": f["column"], "name": f["name"], "datatype": datatype, "length": str(p["chars"] or p["digits"])})
            if f["labels"]:
                labels[f["column"]] = f["labels"]
    if several:
        rows.insert(0, {"column": LAYOUT_COLUMN, "name": "Record Layout", "datatype": "CHAR(30)", "length": "30"})
    return rows, labels


# ---- reading the data --------------------------------------------------------------------

def _text(raw, code_page):
    return raw.decode("ascii" if code_page == "ascii" else code_page, errors="replace")


def _number(raw, f, code_page):
    """A numeric field's value as text ("" for spaces or low values), its implied decimal point placed."""
    p, usage = f["pic"], f["usage"]
    if usage == "comp-3":
        if not raw.strip(b"\x00") or raw.strip(b"\x40") == b"":
            return ""
        nibbles = "".join(f"{b >> 4:x}{b & 15:x}" for b in raw)
        digits, sign = nibbles[:-1], nibbles[-1]
        if not digits.isdigit():
            raise ValueError(f"{f['column']}: not packed decimal")
        n = int(digits) * (-1 if sign in "bd" else 1)
    elif usage in ("binary", "comp-5"):
        n = int.from_bytes(raw, "big", signed=p["signed"])
    elif usage in ("comp-1", "comp-2"):
        return repr(struct.unpack(">f" if usage == "comp-1" else ">d", raw)[0])  # IEEE, as on z/OS with FLOAT(IEEE); hex floats are not read
    else:
        s = _text(raw, code_page)
        if not s.strip():
            return ""
        sign = 1
        if f["separate"]:
            sign, s = (-1 if (s[0] if f["leading"] else s[-1]) == "-" else 1), (s[1:] if f["leading"] else s[:-1])
        elif p["signed"]:
            # zoned: the sign is in the zone of the last (or first) byte, C/F + and D -, which reads as a letter or { }
            pos = 0 if f["leading"] else len(raw) - 1
            zone = raw[pos] >> 4 if code_page != "ascii" else None
            if code_page != "ascii":
                sign = -1 if zone == 0xD else 1
                s = s[:pos] + str(raw[pos] & 15) + s[pos + 1:]
            elif s[pos] in "pqrstuvwxy}JKLMNOPQR":
                sign, s = -1, s[:pos] + str("}JKLMNOPQR".find(s[pos]) % 10 if s[pos] in "}JKLMNOPQR" else "pqrstuvwxy".find(s[pos])) + s[pos + 1:]
        s = s.strip()
        if not s.isdigit():
            return s  # not a number after all: kept as it is, for the reviewer to see
        if not p["scale"] and not p["signed"]:
            return s  # an unsigned whole number keeps its leading zeros: 00100234 is a customer number, not 100234
        n = int(s) * sign
    if p["scale"]:
        return str(Decimal(n).scaleb(-p["scale"]))
    return str(n)


def read(data, text, code_page=CODE_PAGE):
    """The rows of a fixed-width file as text columns, read with its copybook. data: bytes; code_page: one of CODE_PAGES.
    ValueError with a sentence when the file does not fit the layout."""
    if code_page not in CODE_PAGES:
        raise ValueError(f"the code page must be one of {', '.join(CODE_PAGES)}")
    found = layouts(text)
    length = max(lay["length"] for lay in found)
    if code_page == "ascii" and b"\n" in data:  # an ASCII extract may end each record with a line break
        records = [r.rstrip(b"\r").ljust(length) for r in data.split(b"\n") if r.strip()]
    else:
        if len(data) % length:
            near = [lay["record"] for lay in found]
            raise ValueError(f"the file is {len(data)} bytes, not a whole number of {length}-byte records ({', '.join(near)}): "
                             "a different copybook, a variable-length file (RDW, not read), or a header record")
        records = [data[i:i + length] for i in range(0, len(data), length)]
    if len(records) > MAX_RECORDS:
        raise ValueError(f"at most {MAX_RECORDS} records")
    rows = []
    for r in records:
        lay = found[0]
        if len(found) > 1:
            def first(lay):
                f = lay["fields"][0]
                return _text(r[f["offset"]:f["offset"] + f["size"]], code_page).strip()
            lay = next((x for x in found if first(x) in [str(v).strip() for v in x["type_values"]]), None)
            if lay is None:
                raise ValueError(f"record {len(rows) + 1}: its first field fits none of the records {', '.join(x['record'] for x in found)}")
        row = {LAYOUT_COLUMN: lay["record"]} if len(found) > 1 else {}
        for f in lay["fields"]:
            raw = r[f["offset"]:f["offset"] + f["size"]]
            row[f["column"]] = _text(raw, code_page).rstrip() if f["pic"]["kind"] == "text" else _number(raw, f, code_page)
        rows.append(row)
    columns = ([LAYOUT_COLUMN] if len(found) > 1 else []) + list(dict.fromkeys(f["column"] for lay in found for f in lay["fields"]))
    return pd.DataFrame(rows, columns=columns, dtype=str).fillna("")


def write(frame, text, code_page=CODE_PAGE):
    """A frame written as fixed-width records of the copybook's first record: for building test files."""
    lay = layouts(text)[0]
    out = bytearray()
    for _, row in frame.iterrows():
        rec = bytearray((b" " if code_page == "ascii" else b"\x40") * lay["length"])
        for f in lay["fields"]:
            v = str(row.get(f["column"], "") or "")
            p = f["pic"]
            if f["usage"] == "comp-3":
                raw = bytes(f["size"]) if not v else bytes.fromhex(str(abs(int(Decimal(v).scaleb(p["scale"])))).zfill(f["size"] * 2 - 1)
                                                                    + ("d" if v.startswith("-") else "c" if p["signed"] else "f"))
            elif f["usage"] in ("binary", "comp-5"):
                raw = int(Decimal(v or "0").scaleb(p["scale"])).to_bytes(f["size"], "big", signed=p["signed"])
            else:
                s = v.ljust(f["size"])[:f["size"]] if p["kind"] == "text" else (v.zfill(f["size"]) if v else " " * f["size"])
                raw = s.encode("ascii" if code_page == "ascii" else code_page)
            rec[f["offset"]:f["offset"] + f["size"]] = raw
        out += rec
    return bytes(out)


def demo():
    book = """      * ACCOUNT RECORD
       01  ACCT-REC.
      *    ACCOUNT NUMBER
           05  ACCT-NO          PIC 9(8).
           05  ACCT-TYPE        PIC X.
               88  ACCT-SAVINGS     VALUE 'S'.
               88  ACCT-CURRENT     VALUE 'C'.
      *    BALANCE IN RUPEES
           05  BALANCE          PIC S9(9)V99 COMP-3.
           05  RATE             PIC S9(3)V9(4).
           05  LIMIT-AMT        PIC 9(7) COMP.
           05  HOLDER OCCURS 2 TIMES.
               10  HOLDER-NM    PIC X(10).
           05  ALT-VIEW REDEFINES HOLDER PIC X(20).
           05  FILLER           PIC X(3).
"""
    lay = layouts(book)[0]
    assert [f["column"] for f in lay["fields"]] == ["ACCT-NO", "ACCT-TYPE", "BALANCE", "RATE", "LIMIT-AMT", "HOLDER-NM-1", "HOLDER-NM-2"]
    assert [f["size"] for f in lay["fields"]] == [8, 1, 6, 7, 4, 10, 10] and lay["length"] == 8 + 1 + 6 + 7 + 4 + 20 + 3
    assert lay["redefines"] == ["ALT-VIEW"] and lay["fields"][0]["name"] == "Account Number" and lay["fields"][2]["name"] == "Balance In Rupees"
    rows, labels = dictionary(book)
    assert rows[2] == {"column": "BALANCE", "name": "Balance In Rupees", "datatype": "DECIMAL(11,2)", "length": "11"}
    assert labels == {"ACCT-TYPE": {"S": "Savings", "C": "Current"}}
    frame = pd.DataFrame({"ACCT-NO": ["00012345", "00067890"], "ACCT-TYPE": ["S", "C"], "BALANCE": ["-1234.56", "99.00"],
                          "RATE": ["", ""], "LIMIT-AMT": ["5000", "0"], "HOLDER-NM-1": ["ASHA", "RAVI"], "HOLDER-NM-2": ["", "MEERA"]})
    for page in ("cp037", "ascii"):
        back = read(write(frame, book, page), book, page)
        assert back.to_dict("list") == {**frame.to_dict("list"), "BALANCE": ["-1234.56", "99.00"]}, (page, back.to_dict("list"))
    # zoned decimal with its sign in the last byte's zone: -12.3456 in cp037 is F0 F1 F2 F3 F4 F5 D6
    f = {"column": "RATE", "pic": _pic("S9(3)V9(4)"), "usage": "display", "separate": False, "leading": False}
    assert _number(bytes([0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xD6]), f, "cp037") == "-12.3456"
    # several 01 records: each record read with the layout its first field names
    two = """       01  HDR-REC.
           05  REC-TYPE   PIC X VALUE 'H'.
           05  RUN-DATE   PIC 9(8).
       01  DTL-REC.
           05  REC-TYPE   PIC X.
               88  DETAIL     VALUE 'D'.
           05  CUST-ID    PIC X(6).
           05  AMOUNT     PIC 9(3).
"""
    got = read("H20241022 ".encode("cp037") + "DABC123045".encode("cp037"), two)   # records padded to the longest layout
    assert got.to_dict("records") == [{LAYOUT_COLUMN: "HDR-REC", "REC-TYPE": "H", "RUN-DATE": "20241022", "CUST-ID": "", "AMOUNT": ""},
                                      {LAYOUT_COLUMN: "DTL-REC", "REC-TYPE": "D", "RUN-DATE": "", "CUST-ID": "ABC123", "AMOUNT": "045"}]
    assert dictionary(two)[0][0]["column"] == LAYOUT_COLUMN
    for bad, why in ((b"\x40" * 7, "not a whole number"), ):
        try:
            read(bad, book)
            raise AssertionError(why)
        except ValueError as e:
            assert why in str(e)
    try:
        layouts("       01 R.\n           05 N PIC 9.\n           05 X PIC X OCCURS 1 TO 5 DEPENDING ON N.\n")
        raise AssertionError("depending")
    except ValueError as e:
        assert "DEPENDING ON" in str(e)
    print("ok")


if __name__ == "__main__":
    demo()
