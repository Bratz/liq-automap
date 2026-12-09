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
  - records fixed-length, variable (RDW), variable blocked (BDW and RDW), or a fixed layout whose records are as long as
    their OCCURS DEPENDING ON counts make them; found by trying each (or chosen per file); text in cp037 unless another
    code page is chosen; COMP-1 and COMP-2 as IBM hexadecimal floats unless IEEE is chosen;
  - OCCURS ... DEPENDING ON: columns up to the maximum, those beyond a record's count blank.
Not read: level 66 RENAMES, continuation lines of literals, PIC G and N (double-byte), edited pictures (Z, $, CR),
and a file's own header and trailer records.

  python copybook.py     self-check
"""
import re
import struct
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

CODE_PAGES = {"cp037": "EBCDIC, US and Canada", "cp500": "EBCDIC, international", "cp1047": "EBCDIC, z/OS Latin-1",
              "cp273": "EBCDIC, Germany and Austria", "ascii": "ASCII"}
CODE_PAGE = "cp037"
LAYOUT_COLUMN = "RECORD-LAYOUT"  # with several 01 records: the record each row was read as
MAX_RECORDS = 200_000

_PIC = re.compile(r"(?:PIC|PICTURE)\s+(?:IS\s+)?(\S+)", re.I)
_OCCURS = re.compile(r"OCCURS\s+(\d+)(?:\s+TO\s+(\d+))?(?:\s+TIMES)?", re.I)
_DEPENDING = re.compile(r"DEPENDING\s+(?:ON\s+)?([A-Z0-9][A-Z0-9-]*)", re.I)
_REDEFINES = re.compile(r"REDEFINES\s+([A-Z0-9-]+)", re.I)
_VALUE = re.compile(r"VALUES?\s+(?:IS\s+|ARE\s+)?(.+)$", re.I | re.S)
_LITERAL = re.compile(r"""'((?:[^']|'')*)'|"((?:[^"]|"")*)"|([+-]?\d+(?:\.\d+)?)|\b(ZEROS?|ZEROES|SPACES?)\b""", re.I)


def _lines(text):
    """(code, comment) per line of a copybook, in the fixed format (sequence area, indicator in column 7, code to
    column 72) or free-form; comment is the text of a comment line or of a *> comment."""
    out = []
    for raw in text.replace("\t", "    ").splitlines():
        line = raw.rstrip("\r\n")
        # the sequence area holds numbers or change tags (S30145, kb0293, PCR193): one word at most, unlike free-form code
        fixed = len(line) > 6 and re.fullmatch(r" *\S* *", line[:6]) is not None and line[6] in " *-/D"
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
    """{"kind": "text" | "number", "digits", "scale", "signed", "chars", "edited"} of a PIC string such as S9(7)V99,
    X(20) or an edited one (S9(3).99, ZZ,ZZ9.99-, +9(5)): an edited picture's point, commas, Z and signs each take a
    byte, and its value is read as written."""
    p = re.sub(r"(.)\((\d+)\)", lambda m: m.group(1) * int(m.group(2)), pic.upper().rstrip("."))
    if re.search(r"[XA]", p):
        return {"kind": "text", "digits": 0, "scale": 0, "signed": False, "chars": len(p), "edited": False}
    if re.search(r"[.,Z*+\-$B0/]|CR|DB", p.replace("S", "", 1) if p.startswith("S") else p):
        body = p[1:] if p.startswith("S") else p
        whole, point, frac = body.partition(".") if "." in body else body.partition("V")
        digits = sum(body.count(c) for c in "9Z*")
        return {"kind": "number", "digits": digits, "scale": sum(frac.count(c) for c in "9Z*"), "signed": p.startswith("S") or bool(re.search(r"[+\-]|CR|DB", body)),
                "chars": len(body.replace("V", "")), "edited": True, "implied": point == "V"}
    whole, _, frac = p.replace("S", "").partition("V")
    digits = whole.count("9") + frac.count("9")
    # P: a digit position with no byte; leading Ps place the point before them (PPP9(5) is .000ddddd), trailing ones scale up
    lead, trail = len(whole) - len(whole.lstrip("P")), len(whole) - len(whole.rstrip("P"))
    scale = lead + digits if lead else -trail if trail else frac.count("9")
    return {"kind": "number", "digits": digits, "scale": scale, "signed": p.startswith("S"), "chars": digits, "edited": False}


def _usage(clauses):
    c = clauses.upper()
    for usage, words in (("comp-3", ("COMP-3", "COMPUTATIONAL-3", "PACKED-DECIMAL")), ("comp-1", ("COMP-1", "COMPUTATIONAL-1")),
                         ("comp-2", ("COMP-2", "COMPUTATIONAL-2")), ("comp-5", ("COMP-5", "COMPUTATIONAL-5")),
                         ("binary", ("COMP-4", "COMPUTATIONAL-4", "COMP-0", "COMPUTATIONAL-0", "BINARY", "COMP", "COMPUTATIONAL"))):
        if any(re.search(rf"(?<![A-Z0-9-]){re.escape(w)}(?![A-Z0-9-])", c) for w in words):
            return usage
    return "display"


def _size(item):
    """Bytes an elementary item takes."""
    usage, pic = item["usage"], item["pic"]
    if usage == "comp-3":
        return pic["digits"] // 2 + 1
    if usage in ("binary", "comp-5"):  # beyond 18 digits (ARITH(EXTEND)): the bytes the digits need, with a sign bit, as Cobrix reads them
        return 2 if pic["digits"] <= 4 else 4 if pic["digits"] <= 9 else 8 if pic["digits"] <= 18 else int(-(-(pic["digits"] * 3.3219280949 + 1) // 8))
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
        # a placeholder for COPY ... REPLACING ==(INVM)== BY ==INVM==: (INVM)-KEY is read as INVM-KEY (not PIC X(4): after X)
        statement = re.sub(r"(?<![\w)])\(([A-Z][A-Z0-9-]*)\)", r"\1", statement, flags=re.I)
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
        pic, usage, occurs = _PIC.search(rest), _usage(rest), _OCCURS.search(rest)
        if not pic and usage in ("comp-1", "comp-2"):  # a float has no picture
            pic = {"kind": "float", "digits": 0, "scale": 0, "signed": True, "chars": 0}
        else:
            pic = _pic(pic.group(1)) if pic else None
        item = {"level": level, "name": name, "pic": pic, "usage": usage,
                "separate": bool(re.search(r"SEPARATE", rest, re.I)), "leading": bool(re.search(r"LEADING", rest, re.I)),
                "occurs": int(occurs.group(2) or occurs.group(1)) if occurs else 1,
                "depending": (_DEPENDING.search(rest).group(1).upper() if occurs and _DEPENDING.search(rest) else ""),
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

    def fields_first(item):
        # a plain buffer (PIC X(274)) redefined by a group of fields: the fields are the layout, the buffer the redefinition
        kids = item["children"]
        for i, b in enumerate(kids):
            a = next((x for x in kids[:i] if x["name"] == b["redefines"]), None)
            if a is not None and a["pic"] is not None and b["pic"] is None and not a["redefines"]:
                a["redefines"], b["redefines"] = b["name"], ""
                kids.remove(b)
                kids.insert(kids.index(a), b)
        for c in kids:
            fields_first(c)
    for r in roots:
        fields_first(r)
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
        out.append({"record": root["name"], "length": length, "fields": fields, "redefines": redefined, "type_values": types, "root": root})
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
            datatype = (f"CHAR({p['chars']})" if p["kind"] == "text" else "FLOAT" if p["kind"] == "float"
                        else f"DECIMAL({p['digits']},{p['scale']})" if p["scale"] else f"NUMBER({p['digits']})")
            rows.append({"column": f["column"], "name": f["name"], "datatype": datatype, "length": str(p["chars"] or p["digits"])})
            if f["labels"]:
                labels[f["column"]] = f["labels"]
    if several:
        rows.insert(0, {"column": LAYOUT_COLUMN, "name": "Record Layout", "datatype": "CHAR(30)", "length": "30"})
    return rows, labels


# ---- reading the data --------------------------------------------------------------------

_CONTROL = {i: " " for i in [*range(32), *range(0x7F, 0xA0), 0xFFFD]}  # low values (X'00'), control characters, bytes with no character: spaces


def _text(raw, code_page):
    return raw.decode("ascii" if code_page == "ascii" else code_page, errors="replace").translate(_CONTROL)


def _number(raw, f, code_page, floats="ibm"):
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
        value = _ibm_float(raw) if floats == "ibm" else struct.unpack(">f" if usage == "comp-1" else ">d", raw)[0]
        return str(np.float32(value)) if usage == "comp-1" else repr(value)  # a single as short as its precision: -30503.93
    else:
        s = _text(raw, code_page)
        if not s.strip():
            return ""
        if p.get("edited"):  # as written: 1,234.50-, -12.5, 12.50CR; a sign overpunched on the last digit as well
            t = s.strip().replace(",", "").replace("$", "").replace("*", "").replace(" ", "")
            negative = t.endswith(("-", "CR", "DB")) or t.startswith("-")
            t = re.sub(r"(CR|DB|[+\-])", "", t)
            if p["signed"] and t and not t[-1].isdigit() and code_page != "ascii":
                negative, t = negative or raw[len(raw.rstrip(b"\x40")) - 1] >> 4 == 0xD, t[:-1] + str(raw[len(raw.rstrip(b"\x40")) - 1] & 15)
            try:
                value = Decimal(t) * (-1 if negative else 1)
                return str(value.scaleb(-p["scale"]) if p.get("implied") else value)  # +9(6)V99: the point is not written
            except (InvalidOperation, ValueError):
                return s.strip()  # not a number after all: kept as it is, for the reviewer to see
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


RECORD_FORMATS = {"detect": "Detect", "fixed": "Fixed length", "rdw": "Variable (RDW)", "bdw": "Variable blocked (BDW and RDW)",
                  "occurs": "Fixed layout, records as long as their OCCURS DEPENDING ON counts"}
FLOATS = {"ibm": "IBM hexadecimal (z/OS)", "ieee": "IEEE (FLOAT(IEEE))"}
MAX_RECORD = 32760  # the longest record a record descriptor word can give


def _rdw(data, start=0, end=None, include=True):
    """The records of a run of RDW-headed records: each starts with 4 bytes, the record's length (big-endian, the 4
    bytes counted when `include`, as IBM writes them) and two zero bytes. None when the bytes are not such a run."""
    end, out, i = len(data) if end is None else end, [], start
    while i < end:
        if i + 4 > end or data[i + 2:i + 4] != b"\0\0":
            return None
        n = int.from_bytes(data[i:i + 2], "big") - (0 if include else -4)
        if n < 5 or n > MAX_RECORD + 4 or i + n > end:
            return None
        out.append(data[i + 4:i + n])
        i += n
    return out


def _bdw(data):
    """The records of a variable blocked file: blocks of a 4-byte block descriptor (the block's length, BDW included)
    then RDW-headed records. None when the bytes are not such a file."""
    out, i = [], 0
    while i < len(data):
        if i + 4 > len(data):
            return None
        b = int.from_bytes(data[i:i + 4], "big") & 0x7FFFFFFF if data[i] & 0x80 else int.from_bytes(data[i:i + 2], "big")  # extended BDW: 31 bits
        if b < 8 or i + b > len(data) or (not data[i] & 0x80 and data[i + 2:i + 4] != b"\0\0"):
            return None
        got = _rdw(data, i + 4, i + b)
        if got is None:
            return None
        out += got
        i += b
    return out


def _ibm_float(raw):
    """An IBM hexadecimal float (COMP-1: 4 bytes, COMP-2: 8): sign bit, exponent of 16 biased by 64, fraction."""
    b, bits = int.from_bytes(raw, "big"), len(raw) * 8
    fraction = b & ((1 << (bits - 8)) - 1)
    if not fraction:
        return 0.0
    return (-1 if b >> (bits - 1) else 1) * fraction / float(1 << (bits - 8)) * 16.0 ** (((b >> (bits - 8)) & 0x7F) - 64)


def _leaves(item, suffix=""):
    """The column names under an item, every occurrence up to its maximum: ADR-TYP-1, ADR-TYP-2."""
    if item["redefines"]:
        return []
    out = []
    for i in range(item["occurs"]):
        tail = suffix + (f"-{i + 1}" if item["occurs"] > 1 else "")
        out += ([item["name"] + tail] if item["name"] != "FILLER" else []) if item["pic"] is not None else [c for ch in item["children"] for c in _leaves(ch, tail)]
    return out


def _decode(r, item, at, row, suffix, how, counts):
    """Read `item` from record r at byte `at` into row; the byte after it. how: (code page, floats, shrink). An OCCURS
    DEPENDING ON set fills its occurrences up to the count read earlier in the record and leaves the rest blank; with
    shrink, the record holds only those occurrences (it is as long as its counts make it), else every one up to the
    maximum (the record is as long as the layout)."""
    if item["redefines"]:
        return at
    code_page, floats, shrink = how
    n, k = item["occurs"], item["occurs"]
    if item.get("depending"):
        got = str(counts.get(item["depending"], "")).lstrip("+")
        if not got.isdigit():
            raise ValueError(f"{item['name']}: its count {item['depending']} is not a number here ({got!r})")
        k = min(n, int(got))
    one = _group_size(item)
    for i in range(n):
        tail = suffix + (f"-{i + 1}" if n > 1 else "")
        if i >= k:
            row.update(dict.fromkeys(_leaves({**item, "occurs": 1}, tail), ""))
            at += 0 if shrink else one
            continue
        if item["pic"] is not None:
            raw = r[at:at + _size(item)]
            if len(raw) < _size(item):
                raise ValueError(f"the record ends before {item['name']}")
            f = {"column": item["name"] + tail, "pic": item["pic"], "usage": item["usage"], "separate": item["separate"], "leading": item["leading"]}
            value = _text(raw, code_page).rstrip() if item["pic"]["kind"] == "text" else _number(raw, f, code_page, floats)
            if item["name"] != "FILLER":
                row[item["name"] + tail] = value
            counts[item["name"]] = value  # what a later OCCURS DEPENDING ON reads
            at += _size(item)
        else:
            for child in item["children"]:
                at = _decode(r, child, at, row, tail, how, counts)
    return at


def _odo(root):
    """Whether a record has an OCCURS DEPENDING ON anywhere."""
    return bool(root.get("depending")) or any(_odo(c) for c in root["children"])


def read(data, text, code_page=CODE_PAGE, record_format="detect", floats="ibm"):
    """The rows of a mainframe file as text columns, read with its copybook. data: bytes; code_page: one of CODE_PAGES;
    record_format: one of RECORD_FORMATS (detect: variable blocked, then variable, then fixed, then fixed layout sized by
    its counts, the first that reads the whole file); floats: one of FLOATS. The frame's attrs["record_format"] says
    which format was used. ValueError with a sentence when the file does not fit."""
    if code_page not in CODE_PAGES:
        raise ValueError(f"the code page must be one of {', '.join(CODE_PAGES)}")
    if record_format not in RECORD_FORMATS or floats not in FLOATS:
        raise ValueError(f"the record format must be one of {', '.join(RECORD_FORMATS)}, and floats {' or '.join(FLOATS)}")
    found = layouts(text)
    length = max(lay["length"] for lay in found)
    odo = any(_odo(lay["root"]) for lay in found)
    columns = ([LAYOUT_COLUMN] if len(found) > 1 else []) + list(dict.fromkeys(c for lay in found for c in _leaves(lay["root"])))

    def row_of(r, shrink):
        lay = found[0]
        if len(found) > 1:
            first = lambda x: _text(r[:x["fields"][0]["size"]], code_page).strip() if x["fields"] else ""
            lay = next((x for x in found if first(x) in [str(v).strip() for v in x["type_values"]]), None)
            if lay is None:
                raise ValueError(f"record {len(rows) + 1}: its first field fits none of the records {', '.join(x['record'] for x in found)}")
        row = {LAYOUT_COLUMN: lay["record"]} if len(found) > 1 else {}
        return row, _decode(r, lay["root"], 0, row, "", (code_page, floats, shrink), {})

    def by_counts():
        out, at = [], 0
        while at < len(data):
            got, used = row_of(data[at:], True)
            if used == 0:
                raise ValueError("a record of no bytes")
            out.append((got, None))
            at += used
        return out

    if code_page == "ascii" and b"\n" in data and record_format in ("detect", "fixed"):  # an ASCII extract may end each record with a line break
        tried = [("fixed", [r.rstrip(b"\r").ljust(length) for r in data.split(b"\n") if r.strip()])]
    else:
        tried = [("bdw", lambda: _bdw(data)), ("rdw", lambda: _rdw(data) or _rdw(data, include=False)),
                 ("fixed", lambda: [data[i:i + length] for i in range(0, len(data), length)] if len(data) % length == 0 else None),
                 ("occurs", lambda: by_counts() if odo else None)]
        tried = [(f, get) for f, get in tried if record_format in ("detect", f)]
    rows, used = [], None
    for fmt, get in tried:
        try:
            records = get() if callable(get) else get
        except ValueError:
            records = None
        if not records:
            continue
        rows = []
        try:
            for r in records:
                if not isinstance(r, tuple) and fmt in ("rdw", "bdw") and not odo:  # a variable record may stop before its last fields: blank
                    r = r.ljust(length, b" " if code_page == "ascii" else b"@")
                rows.append(r[0] if isinstance(r, tuple) else row_of(r, odo and fmt != "fixed" and len(r) < length)[0])
                if len(rows) > MAX_RECORDS:
                    raise ValueError(f"at most {MAX_RECORDS} records")
        except ValueError as e:
            if record_format != "detect" or "at most" in str(e):
                raise
            continue
        used = fmt
        break
    if used is None:
        near = ", ".join(lay["record"] for lay in found)
        raise ValueError(f"the file ({len(data)} bytes) is not {RECORD_FORMATS[record_format].lower() if record_format != 'detect' else 'fixed-length, variable or blocked'} "
                         f"records of {near} ({length} bytes at most): a different copybook, a file header or trailer, or another record format")
    frame = pd.DataFrame(rows, columns=columns, dtype=str).fillna("")
    frame.attrs["record_format"] = used
    return frame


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
    # change tags in the sequence area, and a buffer redefined by its fields (BaNCS's CUSMMAST): the fields are read
    tagged = """S10148*    03  REC-WA                PIC X(191).
S35304     03  REC-WA                PIC X(12).
           03  REC-RD  REDEFINES  REC-WA.
PCR193         05 CUST-NO          PIC 9(9).
kb0293         05 (INVM)-TYPE      PIC X(3).
"""
    lay = layouts(tagged)[0]  # (INVM)-: a COPY REPLACING placeholder (BaNCS's INVMMAST), read as INVM-
    assert [f["column"] for f in lay["fields"]] == ["CUST-NO", "INVM-TYPE"] and lay["length"] == 12 and lay["redefines"] == ["REC-WA"], lay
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
    try:
        read(b"\x40" * 7, book)
        raise AssertionError("seven bytes")
    except ValueError as e:
        assert "is not fixed-length, variable or blocked records" in str(e)
    # variable records: each with its RDW (length counted with the 4 header bytes), and blocked with a BDW before them
    var = "       01 V.\n           05 KIND PIC X.\n           05 NOTE PIC X(5).\n"
    recs = ["AHELLO".encode("cp037"), "BHI   ".encode("cp037")[:3]]
    rdw = b"".join((len(r) + 4).to_bytes(2, "big") + b"\0\0" + r for r in recs)
    got = read(rdw, var)
    assert got.attrs["record_format"] == "rdw" and got.to_dict("list") == {"KIND": ["A", "B"], "NOTE": ["HELLO", "HI"]}
    bdw = (len(rdw) + 4).to_bytes(2, "big") + b"\0\0" + rdw
    assert read(bdw, var).attrs["record_format"] == "bdw" and read(bdw, var, record_format="bdw").to_dict("list") == got.to_dict("list")
    # OCCURS DEPENDING ON, nested, records as long as their counts (Cobrix's test 21, in ASCII). Code past column 72 is
    # not read, as COBOL does: a statement must end by then
    odo = """      01 RECORD.
          02 COUNT PIC 9(1).
          02 GROUP OCCURS 0 TO 2 TIMES DEPENDING ON COUNT.
             03 INNER-COUNT PIC 9(1).
             03 INNER-GROUP OCCURS 0 TO 3 TIMES
                DEPENDING ON INNER-COUNT.
                04 FIELD PIC X.
"""
    got = read(b"01012AB21A2BC21A1B", odo, "ascii")
    assert got.attrs["record_format"] == "occurs" and len(got) == 5
    assert got.iloc[2][["COUNT", "INNER-COUNT-1", "FIELD-1-1", "FIELD-1-2", "FIELD-1-3"]].tolist() == ["1", "2", "A", "B", ""]
    assert got.iloc[3][["COUNT", "INNER-COUNT-1", "FIELD-1-1", "INNER-COUNT-2", "FIELD-2-1", "FIELD-2-2", "FIELD-2-3"]].tolist() == ["2", "1", "A", "2", "B", "C", ""]
    # IBM hexadecimal floats: 0x42640000 is 100.0, 0xC276A000 -118.625; COMP-2 0x4110000000000000 is 1.0
    fl = "       01 F.\n           05 A COMP-1.\n           05 B COMP-1.\n           05 C COMP-2.\n"
    raw = bytes.fromhex("42640000C276A0004110000000000000")
    assert read(raw, fl).iloc[0].tolist() == ["100.0", "-118.625", "1.0"]
    assert read(raw, fl, floats="ieee").iloc[0, 0] == repr(struct.unpack(">f", raw[:4])[0])
    print("ok")


if __name__ == "__main__":
    demo()
