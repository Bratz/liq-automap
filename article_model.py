"""The method from https://mahimarnab.medium.com/automapping-of-column-names-and-datatypes-based-on-data-present-4d326d9227ff

Every value is lower-cased, split into characters, replaced by character codes and padded with -1;
the codes are standard-scaled and a Keras network predicts which target column the value came
from. A source column's answer is the majority vote over its sampled values. A second network of
the same shape predicts the datatype. For files with headers, a header-name model is applied on top.
As in the article, one source file is mapped to one target table: each table has its own model,
and the user says which table a file is for.

  python article_model.py                           self-check on the synthetic schema
  python article_model.py TARGET_DIR                accuracy on simulated sources cut from your target data
                                                    (TARGET_DIR: one CSV per table, plus datatypes.csv)
  python article_model.py TARGET_DIR SRC.csv TABLE  suggestions for a real source file against one table
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import automap
import codemap
from automap import SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES, SYNTHETIC_DATATYPES, _clean, _name

TRAIN_VALUES = 500    # values taken from each target column for training
PREDICT_VALUES = 300  # article: predict on the first/random 100~500 records of a column
EPOCHS = 30
# Most the header-name model can count for. Its actual weight for a column is this times the best
# similarity that column's header has to any known name: an exact header match gets the full weight
# and settles lookalike columns (outstanding_amount vs principal_amount), while a cryptic header
# counts for almost nothing, so the vote share alone sets the confidence. Hand-set; measured on
# simulated sources of the demo schema (top-1 0.96-0.97), whose headers derive from the true
# names, so real sources will get less from headers than that.
W_HEADER = 0.7


def encode(values, m):
    X = np.full((len(values), m), -1.0, dtype="float32")
    for i, v in enumerate(values):
        codes = [ord(c) for c in str(v).lower()[:m]]
        X[i, :len(codes)] = codes
    return X


class CharModel:
    """Character codes -> StandardScaler -> dense network with a softmax over the labels."""

    def fit(self, values, labels):
        keras.utils.set_random_seed(0)
        self.m = max(len(str(v)) for v in values)  # article: input width = the longest value
        self.encoder = LabelEncoder().fit(labels)
        self.scaler = StandardScaler().fit(encode(values, self.m))
        X, y = self.scaler.transform(encode(values, self.m)), self.encoder.transform(labels)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
        self.model = keras.Sequential([
            keras.layers.Input((self.m,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(len(self.encoder.classes_), activation="softmax"),
        ])
        self.model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        self.model.fit(X_train, y_train, epochs=EPOCHS, batch_size=256, verbose=0)
        self.accuracy = float(self.model.evaluate(X_test, y_test, verbose=0)[1])  # per single value
        return self

    def votes(self, values):
        """Share of the values predicted as each label, in encoder.classes_ order."""
        if len(values) == 0:
            return np.zeros(len(self.encoder.classes_))
        probs = self.model.predict(self.scaler.transform(encode(values, self.m)), verbose=0)
        return np.bincount(probs.argmax(axis=1), minlength=probs.shape[1]) / len(values)


class ArticleMapper:
    threshold = 0.0  # the article always predicts a column; there is no automatic "no match"

    def fit(self, tables, datatypes, approved=(), code_links=None, codes=None):
        """tables: {table_name: DataFrame of target data}.
        datatypes: {"table.column": declared datatype}, the labels the datatype network learns.
        approved: (source_header, target, values) from reviewer-approved mappings, added to the learning.
        code_links: {"table.column": code_name} for coded columns; codes: {code_name: {value: description}}."""
        cols = [(f"{t}.{c}", df[c]) for t, df in tables.items() for c in df.columns]
        self.targets = [k for k, _ in cols]
        self.code_of = {k: n for k, n in (code_links or {}).items() if k in self.targets}
        self.codes = {n: dict((codes or {})[n]) for n in set(self.code_of.values())}
        dtype_of = {k: datatypes[k] for k in self.targets}
        values, names = [], []
        for key, s in cols:
            v = _clean(s)
            v = list(v.sample(min(len(v), TRAIN_VALUES), random_state=0))
            values += v
            names += [key] * len(v)
        known = [(_name(k.split(".", 1)[1]), k) for k in self.targets]
        for header, target, vals in approved:
            if target in dtype_of:
                vals = list(pd.Series(vals, dtype=str).sample(min(len(vals), TRAIN_VALUES), random_state=0))
                values += vals
                names += [target] * len(vals)
                known.append((_name(header), target))
        self.name_model = CharModel().fit(values, names)
        self.type_model = CharModel().fit(values, [dtype_of[n] for n in names])
        # header-name model: closeness to the names already known for each target
        self.known_targets = [t for _, t in known]
        self.header_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        self.known_names = self.header_vec.fit_transform(n for n, _ in known)
        return self

    def _header_scores(self, col):
        sim = (self.header_vec.transform([_name(col)]) @ self.known_names.T).toarray()[0]
        best = pd.Series(sim).groupby(self.known_targets).max()
        return best.reindex(self.name_model.encoder.classes_, fill_value=0).to_numpy()

    def _code_evidence(self, values):
        """Per target: the share of the column's values that are labels of that target's code list.
        A coded target stores numbers, so the value network cannot recognise a source that holds
        ACTIVE / USD / Y; the descriptions can. Zero for targets without a code list."""
        share = {name: codemap.coverage(values, entries) for name, entries in self.codes.items()}
        return np.array([share.get(self.code_of.get(t), 0.0) for t in self.name_model.encoder.classes_])

    def match(self, src, k=3, use_headers=True):
        """One row per (source column, rank), same shape as automap.Mapper.match."""
        classes = self.name_model.encoder.classes_
        rows = []
        for col in src.columns:
            v = _clean(src[col])
            v = list(v.sample(min(len(v), PREDICT_VALUES), random_state=0))
            votes = self.name_model.votes(v)
            name = self._header_scores(col) if use_headers else np.zeros(len(classes))
            labels = self._code_evidence(v)
            # The more of the column is labels of some code list, the less the vote counts: the value
            # network was trained on code numbers and votes confidently and wrongly on ACTIVE or USD.
            evidence = (1 - labels.max()) * votes + labels
            w = W_HEADER * name.max()  # 0 without headers: name is all zeros
            score = (1 - w) * evidence + w * name
            type_votes = self.type_model.votes(v)
            dtype = self.type_model.encoder.classes_[type_votes.argmax()] if v else "empty"
            for rank, j in enumerate(np.argsort(-score)[:k], 1):
                rows.append({
                    "source_column": col, "inferred_dtype": dtype, "rank": rank,
                    "target": classes[j], "score": round(float(score[j]), 3),
                    "votes": round(float(votes[j]), 2), "name": round(float(name[j]), 2),
                    "labels": round(float(labels[j]), 2),
                    "no_match": False,
                })
        return pd.DataFrame(rows)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        models = {"name": self.name_model, "type": self.type_model}
        for key, cm in models.items():
            cm.model.save(path / f"{key}.keras")
        state = {k: v for k, v in vars(self).items() if k not in ("name_model", "type_model")}
        state["char"] = {key: {a: b for a, b in vars(cm).items() if a != "model"} for key, cm in models.items()}
        joblib.dump(state, path / "meta.joblib")

    @classmethod
    def load(cls, path):
        path = Path(path)
        state = joblib.load(path / "meta.joblib")
        self = cls()
        for key, attrs in state.pop("char").items():
            cm = CharModel()
            vars(cm).update(attrs, model=keras.saving.load_model(path / f"{key}.keras"))
            setattr(self, f"{key}_model", cm)
        vars(self).update(state)
        vars(self).setdefault("code_of", {})  # models saved before code lists existed
        vars(self).setdefault("codes", {})
        return self


def fit_tables(tables, datatypes, approved=(), code_links=None, codes=None):
    """{table: ArticleMapper trained on that table alone}."""
    return {t: ArticleMapper().fit({t: df}, datatypes, approved, code_links, codes) for t, df in tables.items()}


def save_tables(mappers, path):
    for t, m in mappers.items():
        m.save(Path(path) / t)


def load_tables(path):
    return {p.parent.name: ArticleMapper.load(p.parent) for p in sorted(Path(path).glob("*/meta.joblib"))}


def evaluate(tables, datatypes, k=3, seed=0, code_links=None, codes=None):
    """automap.simulate, scored the way the app is used: each disguised source against its own table."""
    train, sources = automap.simulate(tables, seed)
    top1 = topk = n = 0
    for (t, df), (src, truth) in zip(train.items(), sources):
        out = ArticleMapper().fit({t: df}, datatypes, (), code_links, codes).match(src, k)
        for col, g in out.groupby("source_column", sort=False):
            if truth[col] is not None:  # columns hidden from training have no right answer
                n += 1
                top1 += g.target.iloc[0] == truth[col]
                topk += truth[col] in set(g.target)
    return {"columns": n, "top1": top1 / n, f"top{k}": topk / n}


def _show(title, res):
    print(title)
    for key, v in res.items():
        print(f"  {key}: {v:.2f}" if isinstance(v, float) else f"  {key}: {v}")


def demo():
    tables = automap.synthetic()
    mappers = fit_tables(tables, SYNTHETIC_DATATYPES, (), SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES)
    for t, m in mappers.items():
        print(f"{t}: per-value accuracy on held-out values: column name {m.name_model.accuracy:.2f}, datatype {m.type_model.accuracy:.2f}")
        assert m.type_model.accuracy > 0.85, (t, m.type_model.accuracy)

    # a clean copy of a target table must map back to itself, with and without headers
    m = mappers["loan"]
    loan = tables["loan"].sample(200, random_state=1)
    out = m.match(loan, k=1)
    hits = (out.target == "loan." + out.source_column).mean()
    blind = m.match(loan.set_axis([f"col_{i}" for i in range(loan.shape[1])], axis=1), k=1, use_headers=False)
    blind_hits = (blind.target.to_numpy() == ("loan." + loan.columns).to_numpy()).mean()
    print(f"clean loan table mapped back to itself: {hits:.2f} with headers, {blind_hits:.2f} without")
    # Without headers, lookalikes get confused: dates and amounts, and above all coded columns, which
    # all hold small numbers (0.71 on the demo schema since its coded columns became numeric).
    assert hits == 1 and blind_hits >= 0.6, (hits, blind_hits)

    # A source that holds labels (ACTIVE, USD, Y) where the target holds code numbers: the value
    # network has never seen those labels, so coded columns are placed by their code lists.
    src = automap.synthetic(coded=False)["loan"].sample(200, random_state=1)
    coded = [c for c in src.columns if f"loan.{c}" in SYNTHETIC_CODE_LINKS]
    blind = m.match(src[coded].set_axis([f"col_{i}" for i in range(len(coded))], axis=1), k=1, use_headers=False)
    label_hits = (blind.target.to_numpy() == np.array(["loan." + c for c in coded])).mean()
    print(f"loan's {len(coded)} coded columns, source holding labels, no headers: {label_hits:.2f} placed by code list")
    assert label_hits >= 0.8, label_hits

    # save / load round trip gives the same answers
    import tempfile
    d = tempfile.mkdtemp()
    save_tables(mappers, d)
    loaded = load_tables(d)
    assert set(loaded) == set(tables) and loaded["loan"].match(loan, k=1).equals(out)

    _show("simulated sources, article model, each source against its own table:",
          evaluate(tables, SYNTHETIC_DATATYPES, code_links=SYNTHETIC_CODE_LINKS, codes=SYNTHETIC_CODES))
    base = automap.evaluate(tables)
    _show("simulated sources, similarity baseline, against all tables at once:", {k: base[k] for k in ("columns", "top1", "top3")})
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        demo()
    else:
        tables = automap.load_tables(sys.argv[1])
        if not tables:
            sys.exit(f"no CSV files in {sys.argv[1]}")
        datatypes = automap.load_datatypes(sys.argv[1], tables)
        code_links, codes = automap.load_codes(sys.argv[1])
        if len(sys.argv) == 2:
            _show("simulated sources, article model, each source against its own table:", evaluate(tables, datatypes, code_links=code_links, codes=codes))
        elif len(sys.argv) == 4 and sys.argv[3] in tables:
            t = sys.argv[3]
            print(ArticleMapper().fit({t: tables[t]}, datatypes, (), code_links, codes).match(pd.read_csv(sys.argv[2], dtype=str)).to_string(index=False))
        else:
            sys.exit(f"usage: python article_model.py TARGET_DIR SRC.csv TABLE   (tables: {', '.join(tables)})")
