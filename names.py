"""Logical names: what a table or a column is called in words ("Document Status" for DOC_STAT,
"Business Partner Document" for IDS_GBP_BP_DOCUMNT), on the source side and on the target side.

Two terms are added to a pair's score, each with its own weight:
  the field term  how alike the source column's and the target column's logical names are;
  the table term  how alike the source object's and the target table's logical names are.
Alike is meant by meaning, not spelling: the cosine of the two names' embeddings (bge-small, served by
llama.cpp), counted from the average candidate up, because short texts score well above zero even
when they have nothing to do with each other. A source column without a logical name leaves the field
term, and its weight, out; so does everything when no embedding server is set. A target without one
counts as not alike at all (0) for a source column that has one: left out, it kept its whole score
while its named neighbours were pulled down by theirs, and so was ranked on another scale.

    score = (score + W_FIELD * field + W_TABLE * table) / (1 + W_FIELD + W_TABLE)

Measured over a grid of weights, on three small sets:
  SchemaNet bank1-bank2 (two schemas of nine tables, names only): 12 of 17 columns right without the
    terms, 15 with these weights. The table term is what tells apart Name in Branch from Name in Customer.
  the BaNCS file (one table, names and values): 16 of 17 either way; of six columns that have no
    target, five scored 70% or more for one without the field term, three with it.
  SchemaNet imdb-sakila: 3 of 16 either way.
Fifty columns in all: enough to pick weights that do no harm, not to call them right.

  LIQ_EMBED_URL   where the embedding server listens (http://liq-embed:8080); unset = no such terms
"""
import json
import os
import urllib.request
import warnings
from contextvars import ContextVar

import numpy as np

EMBED_URL = os.environ.get("LIQ_EMBED_URL", "").rstrip("/")
W_FIELD = 0.2
W_TABLE = 0.2
TIMEOUT = 30
# What a request knows of the file being matched: {"columns": {source column: logical name},
# "tables": {target table: table term}}. Set by the API around a plan, read where pairs are scored.
CONTEXT = ContextVar("logical names of the file being matched", default=None)
# Set when the embedding server did not answer during a request: the terms were then left out, and
# the scores are not the ones the same file gets when it does answer. The plan says so.
DOWN = ContextVar("the embedding server did not answer", default=False)
_seen = {}  # text -> unit vector: a name is embedded once per process


def embed(texts):
    """Unit vectors of texts, from the embedding server."""
    body = json.dumps({"input": texts}).encode()
    request = urllib.request.Request(EMBED_URL + "/v1/embeddings", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        rows = sorted(json.load(response)["data"], key=lambda r: r["index"])
    v = np.array([r["embedding"] for r in rows], dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _vectors(texts):
    new = [t for t in dict.fromkeys(texts) if t and t not in _seen]
    if new:
        _seen.update(zip(new, embed(new)))
    return [_seen.get(t) for t in texts]


def alike(ours, theirs):
    """How alike each of `ours` is to each of `theirs`, 0..1: a matrix. A row of NaN where ours has no
    name; 0 where only theirs has none.
    None when there is no embedding server, or it does not answer: the terms are then left out."""
    if not EMBED_URL or not any(ours) or not any(theirs):
        return None
    try:
        a, b = _vectors(list(ours)), _vectors(list(theirs))
    except (OSError, KeyError, ValueError):
        DOWN.set(True)
        return None
    cos = np.array([[float(x @ y) if x is not None and y is not None else np.nan for y in b] for x in a])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a row without any name is all NaN, and stays so
        mean = np.nanmean(cos, axis=1, keepdims=True)    # per name: the same for one column or a whole file
    out = np.clip((cos - mean) / (1 - mean + 1e-9), 0, 1)
    out[np.isnan(out) & np.array([bool(x) for x in ours])[:, None]] = 0.0
    return out


def table_terms(source_object, tables):
    """{target table: table term} for a source object's logical name against {table: logical name}.
    With fewer than two named tables there is nothing to compare one with, and no term."""
    named = {t: n for t, n in tables.items() if n}
    if not source_object or len(named) < 2:
        return {}
    got = alike([source_object], list(named.values()))
    return {} if got is None else dict(zip(named, (float(x) for x in got[0])))


def combine(score, field=None, table=None):
    """score: array over targets; field: array over targets (NaN = no name on one side) or None; table: number or None."""
    total, weight = np.array(score, dtype=float), np.ones(len(score))
    if field is not None:
        has = ~np.isnan(field)
        total[has] += W_FIELD * field[has]
        weight[has] += W_FIELD
    if table is not None:
        total, weight = total + W_TABLE * table, weight + W_TABLE
    return total / weight


def demo():
    global EMBED_URL, embed
    real = EMBED_URL, embed
    words = ["document", "status", "date", "issue", "name", "customer", "branch"]
    fake = lambda texts: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(
        np.array([[1.0 + t.lower().split().count(w) for w in words] for t in texts]))  # shares words = alike
    try:
        EMBED_URL = ""
        assert alike(["Issue date"], ["Issue Date"]) is None and table_terms("Customer", {"a": "Customer", "b": "Branch"}) == {}
        EMBED_URL, embed = "http://embed", fake
        got = alike(["Issue date", "", "Customer name"], ["Issue Date", "Document Status", ""])
        assert got[0, 0] > 0.9 > got[0, 1] and np.isnan(got[1]).all()   # a source column without a name: no term
        assert got[0, 2] == 0 == got[2, 2]                                # a target without one: not alike at all
        assert alike(["x"], [""]) is None and not DOWN.get()

        def gone(texts):
            raise OSError("no answer")
        embed = gone
        assert alike(["Maturity"], ["Expiry"]) is None and DOWN.get()   # the server is set and does not answer: said, not hidden
        DOWN.set(False)
        embed = fake
        t = table_terms("Customer", {"cust": "Customer", "br": "Branch", "unnamed": ""})
        assert t["cust"] > t["br"] and "unnamed" not in t and table_terms("Customer", {"cust": "Customer"}) == {}
        out = combine([0.6, 0.6, 0.6], np.array([1.0, 0.0, np.nan]), None)
        assert out[0] > 0.6 > out[1] and out[2] == 0.6                      # raised, lowered, left alone
        assert abs(combine([0.6], None, 1.0)[0] - (0.6 + W_TABLE) / (1 + W_TABLE)) < 1e-9
    finally:
        EMBED_URL, embed = real
        _seen.clear()
    print("ok")


if __name__ == "__main__":
    demo()
