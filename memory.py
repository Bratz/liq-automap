"""The memory of a source system: the columns of its files an admin approved, each with the target it fills, the
name in words a reviewer accepted for it, and a sample of its values. A new file's column is found in it when its
header is like the remembered column's header or name AND its values are like the remembered values (both, as the
user chose: header alone takes lookalikes by name, values alone two date columns for each other). Memory is kept
per source system only.

What it does (ML_NOTES.md, section 16, phase C):
  names     a remembered column's name is proposed first for a column like it (by "remembered");
  signal    the remembered target gains in the score (W_MEMORY), and a placement that rests on it is never
            approved automatically (planner basis REMEMBERED);
  examples  the language model proposing names is shown a few of the system's accepted names.

  python memory.py     self-check
"""
import numpy as np
import pandas as pd

import planner
from automap import _clean, _name, header_similarity

HEADER_ALIKE = 0.6  # header against the remembered header or name, from which a column may be the remembered one
VALUES_ALIKE = 0.7  # planner.shape_alike of their values, from which it may
AMBIGUOUS = 0.15    # two remembered columns of different targets this close for one column: memory says nothing of it
W_MEMORY = 0.5      # of the remembered target's likeness, in a pair's score (as names.W_MEANING)
EXAMPLES = 8        # accepted names shown to the model
SAMPLE = 200        # values kept of a remembered column


def entry(column, target, values, name=""):
    """One remembered column: {"column", "target", "name", "shape", "kind"}; None when it has no values."""
    s = pd.Series(list(values), dtype=str).head(SAMPLE)
    shape = planner.shape(s)
    return None if shape is None else {"column": column, "target": target, "name": name, "shape": shape, "kind": _kind(s)}


def _kind(s):
    """date, number or text: the values of two alike columns are of one kind."""
    v = _clean(s)
    if v.empty:
        return "text"
    if planner.profile(v).get("date", 0) >= 0.9:
        return "date"
    return "number" if pd.to_numeric(v, errors="coerce").notna().mean() >= 0.9 else "text"


def recall(src, remembered):
    """{column of src: [(entry, likeness 0..1)]}, best first, for the columns like some remembered column. A column
    whose two likest remembered columns fill different targets and are about as alike (AMBIGUOUS) is left out:
    scanned_dt is as like signedDt as src_scanned_dt, both dates and named alike, and memory cannot tell them
    apart (the lookalike step can). A remembered column is recalled for one column of the file, its likest."""
    out = {}
    for c in src.columns:
        shape = planner.shape(src[c])
        if shape is None:
            continue
        kind, here = _kind(src[c]), _name(c)
        found = []
        for e in remembered:
            header = max(header_similarity(here, _name(e["column"])), header_similarity(here, _name(e["name"])) if e["name"] else 0.0)
            values = planner.shape_alike(shape, e["shape"]) if kind == e["kind"] else 0.0
            if header >= HEADER_ALIKE and values >= VALUES_ALIKE:
                found.append((e, min(header, values)))
        found = sorted(found, key=lambda x: -x[1])
        table = lambda e: e["target"].split(".", 1)[0]
        clear = []
        for t in dict.fromkeys(table(e) for e, _ in found):  # lookalikes compete within a table: CIF-NO fills OLD_BP_NUM of each
            here = [(e, l) for e, l in found if table(e) == t]
            rival = next((l for e, l in here[1:] if e["target"] != here[0][0]["target"]), None)
            if rival is None or here[0][1] - rival >= AMBIGUOUS:
                clear += here
        if clear:
            out[c] = sorted(clear, key=lambda x: -x[1])
    taken, kept = set(), {}
    for c, found in sorted(out.items(), key=lambda x: -x[1][0][1]):  # likest first: one column per remembered column
        mine = [(e, l) for e, l in found if id(e) not in taken]
        taken.update(id(e) for e, _ in mine)
        if mine:
            kept[c] = mine
    return {c: kept[c] for c in out if c in kept}


def names(src, remembered):
    """{column: name} proposed from memory: the name of the likest remembered column that has one."""
    return {c: next(e["name"] for e, _ in found if e["name"]) for c, found in recall(src, remembered).items() if any(e["name"] for e, _ in found)}


def signal(src, remembered, targets):
    """{column: array over targets of the remembered likeness, 0 elsewhere} for the columns memory knows, where the
    remembered target is one of `targets`."""
    out = {}
    for c, found in recall(src, remembered).items():
        row = np.zeros(len(targets))
        for e, likeness in found:
            if e["target"] in targets:
                j = targets.index(e["target"])
                row[j] = max(row[j], likeness)
        if row.any():
            out[c] = row
    return out


def examples(remembered, k=EXAMPLES):
    """[(column, name)] of remembered columns with a name, at most k, one per name: for the model's prompt."""
    seen, out = set(), []
    for e in remembered:
        if e["name"] and e["name"].casefold() not in seen:
            seen.add(e["name"].casefold())
            out.append((e["column"], e["name"]))
    return out[:k]


def demo():
    pins = ["411001", "411038", "415001", "400053", "421302"]
    remembered = [entry("ADR1-PIN", "BP_ADDRESS.AREA_CODE", pins, "Address PIN Code"),
                  entry("CIF-OPN-DT", "BP_BASIC.OPENG_DT", ["060317", "950822", "880402"], "Customer Opening Date")]
    src = pd.DataFrame({"ADDR-PIN-CD": ["411004", "410501", "411044", "411003", "411001"],   # renamed, same kind of values
                        "PIN": ["A", "B", "C", "D", "E"],                                        # a name alike, values not
                        "OPEN-DATE": ["20240101", "20230402", "20221111", "20200105", "20210820"]})  # renamed, and dates written another way
    found = recall(src, remembered)
    assert list(found) == ["ADDR-PIN-CD", "OPEN-DATE"] and found["ADDR-PIN-CD"][0][0]["target"] == "BP_ADDRESS.AREA_CODE"
    assert found["OPEN-DATE"][0][0]["target"] == "BP_BASIC.OPENG_DT"                       # a date is like a date, whatever its format
    assert names(src, remembered) == {"ADDR-PIN-CD": "Address PIN Code", "OPEN-DATE": "Customer Opening Date"}
    got = signal(src, remembered, ["BP_ADDRESS.AREA_CODE", "BP_ADDRESS.STATE"])
    assert list(got) == ["ADDR-PIN-CD"] and got["ADDR-PIN-CD"][0] > 0 and got["ADDR-PIN-CD"][1] == 0
    assert examples(remembered + [entry("ADR2-PIN", "BP_ADDRESS.AREA_CODE", pins, "address pin code")]) == [
        ("ADR1-PIN", "Address PIN Code"), ("CIF-OPN-DT", "Customer Opening Date")]
    assert entry("X", "T.X", ["", ""]) is None
    dates = ["20240101", "20230402", "20221111", "20200105", "20210820"]
    lookalikes = [entry("signedDt", "D.SIGNED_DT", dates), entry("src_scanned_dt", "D.SCANNED_DT", dates)]
    assert recall(pd.DataFrame({"scanned_dt": dates}), lookalikes) == {}                                # as like one as the other: nothing
    twice = recall(pd.DataFrame({"ADR-PIN": pins, "ADDR-PIN": pins}), remembered)
    assert len(twice) == 1                                                                          # one remembered column, one column
    print("ok")


if __name__ == "__main__":
    demo()
