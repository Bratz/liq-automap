"""Several source files for one target table: one file gives the table its rows (the main file), the
others are looked up by key, along the links the source dictionaries declare.

A dictionary (dictionaries/<object>.csv, or one an admin uploaded) may give a column a `refers` entry:
`customer.customer_id` on loan.customer_id says a loan's customer is the customer row with that id.
Two columns that refer to the same object are one link over both. Nothing is joined on a guess: a
file no declared link reaches from the main file is refused.

The joined rows are what every later step reads in place of the one file: the main file's columns
under their own names, the others' as `object.column`. The column a file was looked up by is left
out: it holds what the column it was matched with holds. A main row without a partner is kept, with
blanks; one with several partners gives a row for each, as a database join does. Both are counted.

  python joins.py     self-check
"""
import collections

import pandas as pd

RECOGNISED = 0.8  # a file is the object whose dictionary names this share of its columns (as api/main._source)


def links(dictionaries):
    """[(object, [its columns], other object, [the other's columns])] from every dictionary's `refers`."""
    found = collections.defaultdict(lambda: ([], []))
    for obj, d in dictionaries.items():
        for column, target in (d.get("refers") or {}).items():
            other, _, key = str(target).partition(".")
            if other in dictionaries and key and other != obj:
                mine, theirs = found[(obj, other)]
                mine.append(column)
                theirs.append(key)
    return [(obj, mine, other, theirs) for (obj, other), (mine, theirs) in found.items()]


def recognise(columns, dictionaries):
    """The object a file is: the dictionary that names the most of its columns, if it names RECOGNISED of them."""
    share = lambda o: len(set(dictionaries[o]["names"]) & set(columns)) / max(len(columns), 1)
    best = max(dictionaries, key=share, default="")
    return best if best and share(best) >= RECOGNISED else ""


def paths(dictionaries, main, objects):
    """{object: [(from object, [from columns], to object, [to columns])]}: for each other object, the
    links to follow from the main one, shortest first found. An object no link reaches is left out."""
    step = collections.defaultdict(list)
    for a, mine, b, theirs in links(dictionaries):
        if a in objects and b in objects:  # a link may be followed either way
            step[a].append((a, mine, b, theirs))
            step[b].append((b, theirs, a, mine))
    out, queue = {main: []}, collections.deque([main])
    while queue:
        at = queue.popleft()
        for hop in step[at]:
            if hop[2] not in out:
                out[hop[2]] = out[at] + [hop]
                queue.append(hop[2])
    del out[main]
    return out


def _named(obj, main, column):
    return column if obj == main else f"{obj}.{column}"


def frame(frames, dictionaries, main):
    """(the joined rows, report). frames: {object: DataFrame as read from its file}.
    report: {object: {"path": "loan.customer_id = customer.customer_id", "no_partner": main rows without
    one, "extra_rows": rows added because a row had several partners}} for every object but the main.
    ValueError names the files no declared link reaches."""
    route = paths(dictionaries, main, set(frames))
    lost = [o for o in frames if o != main and o not in route]
    if lost:
        raise ValueError(f"no dictionary links {', '.join(lost)} to {main}: a dictionary must say which column refers to which "
                         "(refers: object.column) before the files can be joined")
    out, report, matched = frames[main].reset_index(drop=True), {}, []
    clean = lambda s: s.fillna("").astype(str).str.strip()
    for obj in sorted(route, key=lambda o: len(route[o])):  # nearer objects first: a further one hangs on them
        a, mine, _, theirs = route[obj][-1]
        left = [_named(a, main, c) for c in mine]
        right = frames[obj].rename(columns=lambda c: f"{obj}.{c}")
        keys = [f"{obj}.{c}" for c in theirs]
        right = right[(right[keys].apply(clean) != "").all(axis=1)]  # a blank key is nobody's partner
        before = len(out)
        on_l, on_r = out[left].apply(clean).set_axis(keys, axis=1), right[keys].apply(clean)
        merged = out.assign(**{f"__{k}": on_l[k] for k in keys}).merge(
            right.assign(**{f"__{k}": on_r[k] for k in keys}), how="left", on=[f"__{k}" for k in keys], indicator="__found")
        report[obj] = {"path": " and ".join(f"{_named(a, main, m)} = {obj}.{t}" for m, t in zip(mine, theirs)),
                       "no_partner": int((merged["__found"] == "left_only").sum()), "extra_rows": len(merged) - before}
        out = merged.drop(columns=[c for c in merged.columns if c.startswith("__")])
        matched += keys
    return out.drop(columns=matched).reset_index(drop=True), report  # dropped last: a further file may hang on one of them


def demo():
    S = lambda **cols: pd.DataFrame(cols, dtype=str)
    loan = S(loan_id=["L1", "L2", "L3", "L4"], customer_id=["C1", "C2", "C9", ""], amount=["10", "20", "30", "40"])
    customer = S(customer_id=["C1", "C2", "C3"], legal_name=["Ann", "Bo", "Cy"], branch=["B1", "B1", "B2"])
    branch = S(code=["B1", "B2"], town=["Leeds", "York"])
    address = S(customer_id=["C1", "C1", "C2"], line=["1 High St", "PO Box 7", "9 Low Rd"])
    D = {"loan": {"names": dict.fromkeys(loan.columns, ""), "refers": {"customer_id": "customer.customer_id"}},
         "customer": {"names": dict.fromkeys(customer.columns, ""), "refers": {"branch": "branch.code"}},
         "branch": {"names": dict.fromkeys(branch.columns, "")},
         "address": {"names": dict.fromkeys(address.columns, ""), "refers": {"customer_id": "customer.customer_id"}},
         "orphan": {"names": {"x": ""}}}
    assert recognise(list(customer.columns), D) == "customer" and recognise(["zz", "customer_id"], D) == ""

    # a chain: loan -> customer -> branch. A loan without a customer in the file, or with none named, keeps its row
    out, report = frame({"loan": loan, "customer": customer, "branch": branch}, D, "loan")
    assert list(out.columns) == ["loan_id", "customer_id", "amount", "customer.legal_name", "customer.branch", "branch.town"]
    assert out["customer.legal_name"].fillna("").tolist() == ["Ann", "Bo", "", ""] and out["branch.town"].fillna("").tolist() == ["Leeds", "Leeds", "", ""]
    assert report["customer"] == {"path": "customer_id = customer.customer_id", "no_partner": 2, "extra_rows": 0}
    assert report["branch"] == {"path": "customer.branch = branch.code", "no_partner": 2, "extra_rows": 0}

    # a link declared on the other file is followed the other way; several partners give a row each
    out, report = frame({"customer": customer, "address": address}, D, "customer")
    assert out.customer_id.tolist() == ["C1", "C1", "C2", "C3"] and out["address.line"].fillna("").tolist() == ["1 High St", "PO Box 7", "9 Low Rd", ""]
    assert report["address"] == {"path": "customer_id = address.customer_id", "no_partner": 1, "extra_rows": 1}

    # nothing declared reaches the file: refused, by name
    try:
        frame({"loan": loan, "orphan": S(x=["1"])}, D, "loan")
        raise AssertionError("joined without a link")
    except ValueError as e:
        assert "orphan" in str(e)
    print("ok")


if __name__ == "__main__":
    demo()
