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


def suggest(mapper, src, log, k=3, **match_kw):
    """One row per source column: best candidate after applying reviewer decisions.
    log: DataFrame with source_column, target, status. Approved (header -> target) pairs win
    outright; rejected pairs are never suggested."""
    log = log[log.target.isin(mapper.targets)]  # only decisions about this mapper's target table
    key = log["source_column"].map(_name)
    approved = dict(zip(key[log.status == "approved"], log.target[log.status == "approved"]))
    rejected = set(zip(key[log.status == "rejected"], log.target[log.status == "rejected"]))
    rows = []
    for col, g in mapper.match(src, k=k + len(rejected), **match_kw).groupby("source_column", sort=False):
        name = _name(col)
        dtype = g.inferred_dtype.iloc[0]
        g = g[[(name, t) not in rejected for t in g.target]].head(k)
        if name in approved:
            target, conf, basis = approved[name], 1.0, "approved earlier"
        elif g.empty or g.score.iloc[0] < mapper.threshold:
            target, conf, basis = NONE, 0.0 if g.empty else g.score.iloc[0], "below threshold"
        else:
            target, conf, basis = g.target.iloc[0], g.score.iloc[0], "model"
        rows.append({
            "source_column": col,
            "sample": ", ".join(_clean(src[col]).head(3)),
            "datatype": dtype,
            "target": target, "confidence": conf, "basis": basis,
            "other_candidates": ", ".join(f"{t} ({s})" for t, s in zip(g.target, g.score) if t != target),
            # the same alternatives as data, for the page to offer as one-click choices
            "candidates": [{"target": t, "score": float(s)} for t, s in zip(g.target, g.score) if t != target],
        })
    return pd.DataFrame(rows)


DATATYPES_FILE = "datatypes.csv"


def read_source(raw, header=True):
    """Uploaded CSV bytes -> DataFrame of strings; headerless files get col_0, col_1, ..."""
    src = pd.read_csv(io.BytesIO(raw), dtype=str, header=0 if header else None)
    src.columns = [str(c) if header else f"col_{c}" for c in src.columns]
    return src


def load_tables(target_dir):
    return {p.stem: pd.read_csv(p, dtype=str) for p in sorted(Path(target_dir).glob("*.csv")) if p.name != DATATYPES_FILE}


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


# ---- synthetic schema for the self-check ---------------------------------------------

# declared datatypes of the synthetic schema (what datatypes.csv holds for a real one)
SYNTHETIC_DATATYPES = {
    **{f"customer.{c}": "string" for c in ("customer_id", "first_name", "last_name", "email", "phone", "country_code")},
    "customer.date_of_birth": "date", "customer.credit_score": "integer",
    **{f"loan.{c}": "string" for c in ("loan_id", "customer_id", "currency", "status")},
    "loan.start_date": "date", "loan.maturity_date": "date", "loan.principal_amount": "decimal", "loan.interest_rate": "decimal",
    **{f"payment.{c}": "string" for c in ("payment_id", "loan_id", "method", "reference_note")},
    "payment.payment_date": "date", "payment.amount": "decimal",
}


def synthetic(n=400, seed=0):
    r = random.Random(seed)
    first = ["anna", "ben", "carla", "dev", "elena", "farid", "grace", "hugo", "ines", "jon", "kira", "liam"]
    last = ["smith", "patel", "garcia", "nguyen", "okafor", "rossi", "kim", "mueller", "silva", "cohen"]
    date = lambda y0, y1: f"{r.randint(y0, y1)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
    cust = [f"C{r.randint(0, 99999):06d}" for _ in range(n)]
    loans = [f"LN-{r.randint(2015, 2024)}-{r.randint(0, 99999):05d}" for _ in range(n)]
    f, l = [r.choice(first) for _ in range(n)], [r.choice(last) for _ in range(n)]
    return {
        "customer": pd.DataFrame({
            "customer_id": cust, "first_name": f, "last_name": l,
            "email": [f"{a}.{b}{r.randint(1, 99)}@{r.choice(['mail.com', 'corp.org', 'web.net'])}" for a, b in zip(f, l)],
            "phone": [f"+{r.randint(1, 99)} {r.randint(100, 999)} {r.randint(1000000, 9999999)}" for _ in range(n)],
            "date_of_birth": [date(1950, 2004) for _ in range(n)],
            "country_code": [r.choice(["US", "GB", "DE", "IN", "SG", "BR", "FR"]) for _ in range(n)],
            "credit_score": [r.randint(300, 850) for _ in range(n)],
        }),
        "loan": pd.DataFrame({
            "loan_id": loans, "customer_id": [r.choice(cust) for _ in range(n)],
            "start_date": [date(2015, 2024) for _ in range(n)],
            "maturity_date": [date(2025, 2040) for _ in range(n)],
            "principal_amount": [round(r.uniform(1e4, 5e7), 2) for _ in range(n)],
            "interest_rate": [round(r.uniform(0.5, 12), 4) for _ in range(n)],
            "currency": [r.choice(["USD", "EUR", "GBP", "JPY", "SGD"]) for _ in range(n)],
            "status": [r.choice(["active", "closed", "defaulted", "pending"]) for _ in range(n)],
        }),
        "payment": pd.DataFrame({
            "payment_id": [f"P{r.randint(0, 10**9):010d}" for _ in range(n)],
            "loan_id": [r.choice(loans) for _ in range(n)],
            "payment_date": [date(2016, 2025) for _ in range(n)],
            "amount": [round(r.uniform(50, 2e5), 2) for _ in range(n)],
            "method": [r.choice(["wire", "ach", "cheque", "card"]) for _ in range(n)],
            "reference_note": [" ".join(r.choice(["invoice", "monthly", "repayment", "fee", "adjustment", "q1", "late"]) for _ in range(4)) for _ in range(n)],
        }),
    }


def demo():
    tables = synthetic()
    res = evaluate(tables)
    print("simulated-source accuracy (synthetic schema):")
    for key, v in res.items():
        print(f"  {key}: {v:.2f}" if isinstance(v, float) else f"  {key}: {v}")
    assert res["top3"] >= 0.8, res

    # a merged source column should surface both of its targets, and dtypes should parse
    m = Mapper().fit(tables)
    c = tables["customer"]
    src = pd.DataFrame({"full_name": c["first_name"] + " " + c["last_name"], "dob": c["date_of_birth"],
                        "zip": [f"0{i % 9000 + 1000}" for i in range(len(c))]})
    out = m.match(src, k=3)
    print(out.to_string(index=False))
    got = set(out[out.source_column == "full_name"]["target"])
    assert {"customer.first_name", "customer.last_name"} <= got, got
    assert dict(zip(out.source_column, out.inferred_dtype)) == {"full_name": "string", "dob": "date", "zip": "string"}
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
