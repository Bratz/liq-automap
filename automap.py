"""Suggest target-schema columns for each column of an arbitrary source file.

Signals: char n-grams of the values (and of their digit/letter "shape"), column-level
statistics, and header-name similarity. Local only: pandas + scikit-learn.

  python automap.py                       self-check on a synthetic schema
  python automap.py TARGET_DIR            accuracy on simulated sources cut from your target data
  python automap.py TARGET_DIR SRC.csv    top-k suggestions for a real source file

TARGET_DIR holds one CSV per target table (file name = table name, header row = column names).
"""
import io
import random
import re
from difflib import SequenceMatcher
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# ponytail: hand-set weights and threshold, no labels exist to fit them.
# Fit them (logistic regression on these three scores) once reviewers have confirmed mappings.
W_VALUES, W_NAME, W_STATS = 0.5, 0.3, 0.2
NO_MATCH = 0.45   # best score below this => flagged "no match"
SAMPLE = 300      # values sampled per column


def _clean(s):
    s = s.dropna().astype(str).str.strip()
    return s[s != ""]


def _doc(s):
    v = _clean(s).str.lower()
    v = v.sample(min(len(v), SAMPLE), random_state=0)
    shapes = v.str.replace(r"\d", "9", regex=True).str.replace(r"[a-z]", "a", regex=True)
    return " ".join(v) + " " + " ".join(shapes)


def _stats(s):
    v = _clean(s)
    if v.empty:
        return np.zeros(8)
    num = pd.to_numeric(v, errors="coerce")
    length = v.str.len()
    chars = max(length.sum(), 1)
    magnitude = np.log10(1 + abs(num.median())) / 10 if num.notna().any() else 0
    return np.clip([
        1 - len(v) / max(len(s), 1),          # null fraction
        v.nunique() / len(v),                 # uniqueness
        num.notna().mean(),                   # numeric fraction
        length.mean() / 40,
        length.std(ddof=0) / 20,
        v.str.count(r"\d").sum() / chars,
        v.str.count(r"[A-Za-z]").sum() / chars,
        magnitude,
    ], 0, 1)


def _name(col):
    col = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col))  # camelCase -> camel Case
    return re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()


def _abbrev(short, full):
    """Is `short` an abbreviation of `full`: same first letter and its letters appear in `full` in
    order (mat/maturity, dt/date, ccy/currency, frst/first)? 0 if not; otherwise higher for a
    prefix and for covering more of the word."""
    if len(short) < 2 or len(short) >= len(full) or short[0] != full[0]:
        return 0.0
    rest = iter(full)
    if not all(ch in rest for ch in short):
        return 0.0
    return (0.7 if full.startswith(short) else 0.5) + 0.3 * len(short) / len(full)


def _word_sim(a, b):
    if a == b:
        return 1.0
    abbreviation = max(_abbrev(a, b), _abbrev(b, a))
    if abbreviation:
        return abbreviation
    ratio = SequenceMatcher(None, a, b).ratio()  # near-identical spellings only (state / status)
    return 0.8 * ratio if ratio >= 0.75 else 0.0


def header_similarity(a, b):
    """How alike two column names are, 0..1, word by word, counting abbreviations as matches.
    a, b: names already normalised by _name. Synonyms (drawn / utilized) score 0: only values or
    an approved mapping can connect those."""
    A, B = a.split(), b.split()
    if not A or not B:
        return 0.0
    forward = sum(max(_word_sim(x, y) for y in B) for x in A) / len(A)
    back = sum(max(_word_sim(x, y) for x in A) for y in B) / len(B)
    return (forward + back) / 2


def infer_dtype(s):
    v = _clean(s)
    if v.empty:
        return "empty"
    if v.str.match(r"0\d").any():  # leading zeros: an identifier, not a number
        return "string"
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().mean() > 0.95:
        return "integer" if (num.dropna() % 1 == 0).all() else "decimal"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if pd.to_datetime(v, errors="coerce", format="mixed").notna().mean() > 0.95:
            return "date"
    return "string"


class Mapper:
    threshold = NO_MATCH

    def fit(self, tables):
        """tables: {table_name: DataFrame of target data}"""
        cols = [(f"{t}.{c}", df[c]) for t, df in tables.items() for c in df.columns]
        self.targets = [k for k, _ in cols]
        self.val_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.name_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        self.T_val = self.val_vec.fit_transform(_doc(s) for _, s in cols)
        self.T_name = self.name_vec.fit_transform(_name(k.split(".", 1)[1]) for k in self.targets)
        self.T_stat = np.array([_stats(s) for _, s in cols])
        return self

    def match(self, src, k=3):
        """One row per (source column, rank). Top-k is not forced one-to-one, so a source
        column that feeds several targets (a split) shows them all as candidates."""
        val = (self.val_vec.transform(_doc(src[c]) for c in src.columns) @ self.T_val.T).toarray()
        name = (self.name_vec.transform(_name(c) for c in src.columns) @ self.T_name.T).toarray()
        S = np.array([_stats(src[c]) for c in src.columns])
        stat = 1 - np.abs(S[:, None, :] - self.T_stat[None]).mean(axis=2)
        score = W_VALUES * val + W_NAME * name + W_STATS * stat
        rows = []
        for i, c in enumerate(src.columns):
            best = np.argsort(-score[i])[:k]
            for rank, j in enumerate(best, 1):
                rows.append({
                    "source_column": c, "inferred_dtype": infer_dtype(src[c]), "rank": rank,
                    "target": self.targets[j], "score": round(score[i, j], 3),
                    "values": round(val[i, j], 2), "name": round(name[i, j], 2), "stats": round(stat[i, j], 2),
                    "no_match": bool(score[i, best[0]] < NO_MATCH),
                })
        return pd.DataFrame(rows)


NONE = "(no match)"
VALUES_DISAGREE = 0.1  # share of a column's values below which they are said not to support the chosen target
HEADER_SUPPORTS = 0.3  # header similarity below which the header is said not to support the chosen target
ONE_SIDED = ("header only", "values only")  # suggestions resting on one kind of evidence: never approved automatically


LIVE = ("approved", "auto_approved")  # statuses that take effect
ELSEWHERE_CONFIDENCE = 0.7  # of a mapping approved for another source system: a strong hint, below High


def suggest(mapper, src, log, source_system="", k=3):
    """One row per source column: the best candidate after applying reviewer decisions.
    log: DataFrame with source_system, source_column, target, status.
    - A header approved for THIS source system is used outright ("approved earlier").
    - A header approved only for other systems is suggested at ELSEWHERE_CONFIDENCE, unless the
      model itself is surer of a different target.
    - A pair rejected for this source system is never suggested.
    candidates: every other target in rank order, for the page's alternatives and full ranking."""
    log = log[log.target.isin(mapper.targets)]  # only decisions about this mapper's target table
    if "source_system" not in log:
        log = log.assign(source_system="")
    key, here, live = log["source_column"].map(_name), log.source_system == source_system, log.status.isin(LIVE)
    approved = dict(zip(key[live & here], log.target[live & here]))
    elsewhere = dict(zip(key[live & ~here], log.target[live & ~here]))
    rejected = set(zip(key[(log.status == "rejected") & here], log.target[(log.status == "rejected") & here]))
    rows = []
    for col, g in mapper.match(src, k=len(mapper.targets)).groupby("source_column", sort=False):
        name = _name(col)
        dtype = g.inferred_dtype.iloc[0]
        g = g[[(name, t) not in rejected for t in g.target]]
        score_of = dict(zip(g.target, g.score))
        hint = elsewhere.get(name)
        if name in approved:
            target, conf, basis = approved[name], 1.0, "approved earlier"
        elif hint in score_of and (g.target.iloc[0] == hint or g.score.iloc[0] < ELSEWHERE_CONFIDENCE):
            target, conf, basis = hint, max(ELSEWHERE_CONFIDENCE, score_of[hint]), "approved for another source system"
        elif g.empty or g.score.iloc[0] < mapper.threshold:
            target, conf, basis = NONE, 0.0 if g.empty else g.score.iloc[0], "below threshold"
        else:
            target, conf, basis = g.target.iloc[0], g.score.iloc[0], "model"
            # chosen on the strength of the header while hardly any value looks like that target
            if "evidence" in g and g["evidence"].iloc[0] < VALUES_DISAGREE:
                basis = "header only"
            # chosen by the value network alone: the header matches nothing and no code list backs it.
            # The network always picks some column, and is as sure about junk as about real data.
            elif "name" in g and g["name"].iloc[0] < HEADER_SUPPORTS and g["labels"].iloc[0] < 0.5:
                basis = "values only"
        others = [(t, s) for t, s in zip(g.target, g.score) if t != target]
        rows.append({
            "source_column": col,
            "sample": ", ".join(_clean(src[col]).head(3)),
            "datatype": dtype,
            "target": target, "confidence": conf, "basis": basis,
            "other_candidates": ", ".join(f"{t} ({s})" for t, s in others[:k - 1]),
            "candidates": [{"target": t, "score": float(s)} for t, s in others],
        })
    return pd.DataFrame(rows)


DATATYPES_FILE = "datatypes.csv"
CODES_FILE = "codes.csv"


def read_source(raw):
    """Uploaded CSV bytes -> DataFrame of strings. The first row is the column names: source files
    always have headers."""
    src = pd.read_csv(io.BytesIO(raw), dtype=str)
    src.columns = [str(c) for c in src.columns]
    return src


def load_tables(target_dir):
    return {p.stem: pd.read_csv(p, dtype=str) for p in sorted(Path(target_dir).glob("*.csv"))
            if p.name not in (DATATYPES_FILE, CODES_FILE)}


def load_datatypes(target_dir, tables):
    """The target schema's declared datatypes: TARGET_DIR/datatypes.csv with columns
    table,column,datatype. Returns {"table.column": datatype}; every target column must be listed."""
    path = Path(target_dir) / DATATYPES_FILE
    if not path.exists():
        raise ValueError(f"{path} is missing: it must list table,column,datatype for every target column")
    d = pd.read_csv(path, dtype=str)
    datatypes = dict(zip(d["table"].str.strip() + "." + d["column"].str.strip(), d["datatype"].str.strip()))
    missing = [f"{t}.{c}" for t, df in tables.items() for c in df.columns if not datatypes.get(f"{t}.{c}")]
    if missing:
        raise ValueError(f"{path} has no datatype for {len(missing)} target columns, e.g. {missing[:5]}")
    return datatypes


def load_codes(target_dir):
    """Code lists of a target folder, both optional:
    datatypes.csv may carry a code_name column naming the code list a column uses, and codes.csv
    lists code_name,code_value,description. Returns ({"table.column": code_name}, {code_name: {value: description}})."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str).fillna("")
    links = {}
    if "code_name" in d:
        links = {f"{t.strip()}.{c.strip()}": n.strip() for t, c, n in zip(d["table"], d["column"], d["code_name"]) if n.strip()}
    path = Path(target_dir) / CODES_FILE
    codes = {}
    if path.exists():
        for name, value, desc in pd.read_csv(path, dtype=str).fillna("")[["code_name", "code_value", "description"]].itertuples(index=False):
            codes.setdefault(name.strip(), {})[value.strip()] = desc.strip()
    missing = sorted(set(links.values()) - set(codes))
    if missing:
        raise ValueError(f"{path} has no values for code lists named in {DATATYPES_FILE}: {missing[:5]}")
    return links, codes


def _flagged(target_dir, flag):
    """The target columns with Y (or yes, true, 1) in an optional column of datatypes.csv."""
    d = pd.read_csv(Path(target_dir) / DATATYPES_FILE, dtype=str).fillna("")
    if flag not in d:
        return []
    yes = d[flag].str.strip().str.lower().isin(["y", "yes", "true", "1"])
    return [f"{t.strip()}.{c.strip()}" for t, c in zip(d["table"][yes], d["column"][yes])]


def load_mandatory(target_dir):
    """The target columns that must be filled: the optional `mandatory` column of datatypes.csv."""
    return _flagged(target_dir, "mandatory")


def load_keys(target_dir):
    """The target columns that identify a row of their table: the optional `key` column of
    datatypes.csv. A table's output holds one row per key."""
    return _flagged(target_dir, "key")


# ---- evaluation on simulated sources -------------------------------------------------

def _mangle(col, rng):
    parts = _name(col).split()
    return rng.choice([
        lambda: "_".join(p[0] + re.sub(r"[aeiou]", "", p[1:]) for p in parts),  # frst_nm
        lambda: parts[0] + "".join(p.title() for p in parts[1:]),                 # firstName
        lambda: "src_" + "_".join(parts),
        lambda: "_".join(p[:4] for p in parts).upper(),                           # FIRS_NAME
    ])()


def _perturb(s, rng):
    how = rng.choice(["same", "upper", "date"])
    if how == "upper":
        return s.astype(str).str.upper()
    if how == "date":  # 2024-03-31 -> 31/03/2024
        return s.astype(str).str.replace(r"^(\d{4})-(\d{2})-(\d{2})$", r"\3/\2/\1", regex=True)
    return s


def simulate(tables, seed=0):
    """Fit on half the rows; disguise the other half as sources (renamed headers, changed
    formats). 1 in 8 target columns is hidden from training so its source is a true no-match."""
    rng = random.Random(seed)
    train, sources = {}, []
    for t, df in tables.items():
        df = df.sample(frac=1, random_state=seed)
        half = len(df) // 2
        hidden = rng.sample(list(df.columns), max(1, len(df.columns) // 8))
        train[t] = df.iloc[:half].drop(columns=hidden)
        src, truth = {}, {}
        for c in df.columns:
            new = _mangle(c, rng)
            while new in src:
                new += "_2"
            src[new] = _perturb(df[c].iloc[half:], rng).reset_index(drop=True)
            truth[new] = None if c in hidden else f"{t}.{c}"
        sources.append((pd.DataFrame(src), truth))
    return train, sources


def evaluate(tables, k=3, seed=0, make=Mapper, **fit_kw):
    train, sources = simulate(tables, seed)
    m = make().fit(train, **fit_kw)
    top1 = topk = n = flagged_bad = nm_caught = nm = 0
    for src, truth in sources:
        out = m.match(src, k)
        for col, g in out.groupby("source_column", sort=False):
            if truth[col] is None:
                nm += 1
                nm_caught += g["no_match"].iloc[0]
            else:
                n += 1
                top1 += g["target"].iloc[0] == truth[col]
                topk += truth[col] in set(g["target"])
                flagged_bad += g["no_match"].iloc[0]
    return {"columns": n, "top1": top1 / n, f"top{k}": topk / n,
            "wrongly_flagged_no_match": flagged_bad / n,
            "true_no_match_columns": nm, "no_match_caught": nm_caught / max(nm, 1)}


# ---- built-in demo schema (demo_schema.py) and the baseline's self-check ----------------------

from demo_schema import SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES, SYNTHETIC_DATATYPES, SYNTHETIC_KEYS, SYNTHETIC_MANDATORY, synthetic  # noqa: E402,F401  (re-exported)


def demo():
    tables = synthetic()
    res = evaluate(tables)
    print("similarity baseline, simulated sources against all tables at once:")
    for key, v in res.items():
        print(f"  {key}: {v:.2f}" if isinstance(v, float) else f"  {key}: {v}")
    assert res["top3"] >= 0.6, res

    # datatype by parsing, on columns whose type is unambiguous
    src = tables["loan"][["start_date", "principal_amount", "spread_bps", "booking_branch"]]  # none of these is coded
    out = Mapper().fit(tables).match(src, k=1)
    assert dict(zip(out.source_column, out.inferred_dtype)) == {
        "start_date": "date", "principal_amount": "decimal", "spread_bps": "integer", "booking_branch": "string"}
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        demo()
    else:
        tables = load_tables(sys.argv[1])
        if not tables:
            sys.exit(f"no CSV files in {sys.argv[1]}")
        if len(sys.argv) == 2:
            print(evaluate(tables))
        else:
            print(Mapper().fit(tables).match(pd.read_csv(sys.argv[2], dtype=str)).to_string(index=False))
