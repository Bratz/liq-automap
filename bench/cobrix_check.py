"""copybook.py against Cobrix (github.com/AbsaOSS/cobrix, Apache-2.0): its test copybooks and mainframe files, read by
copybook.py and compared field by field with the output Cobrix's own tests expect.

The files are not in the repository: put Cobrix's data/ folder (or the cases below) under bench_data/cobrix/data,
with its LICENSE beside it. A field Cobrix gives and copybook.py does not (a REDEFINES, read by copybook.py as its first
layout only; Cobrix's generated ids) is left out of the comparison and counted; an occurrence beyond an OCCURS
DEPENDING ON count is blank in copybook.py and absent in Cobrix.

  python bench/cobrix_check.py
"""
import json
import math
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import copybook  # noqa: E402

DATA = Path("bench_data/cobrix/data")
# case: (copybook, data file, expected output, code page, record format, floats, bytes of file header, of trailer), as Cobrix's test reads it
CASES = {
    "test1: fixed records, OCCURS DEPENDING ON, COMP, COMP-3": ("test1_copybook.cob", "test1_data/example.bin", "test1_expected/test1.txt", "cp037", "detect", "ibm", 0, 0),
    "test6: every numeric type, IEEE floats": ("test6_copybook.cob", "test6_data/INTEGR.TYPES.NOV28.DATA.dat", "test6_expected/test6.txt", "cp037", "detect", "ieee", 0, 0),
    "test13b: variable records (RDW), file header and trailer": ("test13b_vrl_file_headers.cob", "test13b_data/COMP.DETAILS.JUN02.DATA.RDW.BE.dat",
                                                                "test13_expected/test13b.txt", "cp037", "detect", "ibm", 100, 120),
    "test21: nested OCCURS DEPENDING ON, records as long as their counts": ("test21_copybook.cob", "test21_data/data.dat", "test21_expected/test21.txt", "ascii", "detect", "ibm", 0, 0),
}


def flat(value, prefix="", out=None):
    """Cobrix's nested record as {column as copybook.py names it: value}: groups dropped, arrays numbered from 1."""
    out = {} if out is None else out
    if isinstance(value, dict):
        for k, v in value.items():
            flat(v, k if isinstance(v, list) or not isinstance(v, dict) else "", out) if not prefix else flat(v, f"{k}{prefix}", out)
    elif isinstance(value, list):
        for i, v in enumerate(value, 1):
            if isinstance(v, dict):
                for k, x in v.items():
                    _put(k, x, f"{prefix_suffix(prefix)}-{i}", out)
            else:
                out[f"{prefix}-{i}"] = v
    else:
        out[prefix] = value
    return out


def prefix_suffix(prefix):
    return ""


def _put(key, value, suffix, out):
    if isinstance(value, dict):
        for k, v in value.items():
            _put(k, v, suffix, out)
    elif isinstance(value, list):
        for i, v in enumerate(value, 1):
            _put(key, v, f"{suffix}-{i}", out) if not isinstance(v, dict) else [_put(k, x, f"{suffix}-{i}", out) for k, x in v.items()]
    else:
        out[key + suffix] = value


def leaves(record):
    """{column: value} of one line of Cobrix's output."""
    out = {}
    _put("", record, "", out) if not isinstance(record, dict) else [_put(k, v, "", out) for k, v in record.items()]
    return {k.replace("_", "-"): v for k, v in out.items()}


def same(ours, theirs):
    if theirs is None:
        return ours == ""
    if isinstance(theirs, str) and any(ord(c) > 126 for c in ours):  # Cobrix's default code page blanks characters outside ASCII; cp037 reads them
        return "".join(c if ord(c) <= 126 else " " for c in ours).strip() == theirs.strip()
    if isinstance(theirs, float):  # Cobrix's expected output went through a double: its last digits are not exact
        try:
            return math.isclose(float(ours), theirs, rel_tol=1e-15, abs_tol=1e-300)
        except ValueError:
            return False
    try:
        return Decimal(str(ours)) == Decimal(str(theirs))
    except (InvalidOperation, ValueError):
        return str(ours).strip() == str(theirs).strip()


def check(name, book, data, expected, page, fmt, floats, head, tail):
    text = (DATA / book).read_text(encoding="latin-1")
    raw = (DATA / data).read_bytes()
    raw = raw[head:len(raw) - tail if tail else None]
    got = copybook.read(raw, text, page, fmt, floats)
    want = [leaves(json.loads(line)) for line in (DATA / expected).read_text(encoding="latin-1").splitlines() if line.strip()]
    compared = equal = skipped = 0
    wrong = []
    for i, (row, w) in enumerate(zip(got.to_dict("records"), want)):
        for k, v in w.items():
            if k not in row:
                skipped += 1
                continue
            compared += 1
            if same(row[k], v):
                equal += 1
            elif len(wrong) < 6:
                wrong.append((i, k, row[k], v))
    print(f"{name}\n  read as {got.attrs.get('record_format')}: {len(got)} records (Cobrix {len(want)}); fields compared {compared}, the same {equal}, "
          f"not compared {skipped} (only Cobrix gives them)")
    for w in wrong:
        print(f"    record {w[0]} {w[1]}: ours {w[2]!r}, Cobrix {w[3]!r}")
    return len(got) == len(want) and compared == equal


if __name__ == "__main__":
    if not DATA.exists():
        sys.exit(f"{DATA} is missing: see the docstring")
    ok = [check(name, *case) for name, case in CASES.items()]
    print(f"\n{sum(ok)} of {len(ok)} cases read exactly as Cobrix reads them")
