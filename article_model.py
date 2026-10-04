"""The method from https://mahimarnab.medium.com/automapping-of-column-names-and-datatypes-based-on-data-present-4d326d9227ff

Every value is lower-cased, split into characters, replaced by character codes and padded with -1;
the codes are standard-scaled and a Keras network predicts which target column the value came
from. A source column's answer is the majority vote over its sampled values. A header-name model is
applied on top. Each target table has its own model. The article's second network, for the datatype,
is not built: nothing used its answer, and the declared datatypes are read from datatypes.csv.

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

import automap
import codemap
import names
import planner
from automap import SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES, SYNTHETIC_DATATYPES, _clean, _name, header_similarity

TRAIN_VALUES = 500    # values taken from each target column for training
PREDICT_VALUES = 300  # article: predict on the first/random 100~500 records of a column
EPOCHS = 30
# Most the header-name model can count for. Its actual weight for a column is this times the best
# similarity that column's header has to any known name: a header that clearly names a target
# decides, a cryptic one counts for almost nothing and the values decide. Source files always have
# headers, and values cannot tell lookalike columns apart (signing_date / effective_date), so the
# header leads. Hand-set, from measurements on the demo schema at 0.7 / 0.8 / 0.9 / 1.0:
# simulated sources 0.95-0.97 / 0.98-1.00 / 0.99-1.00 / 0.99-1.00 top-1, and a facility file with
# abbreviated headers 11 / 11 / 12 / 13 of 14. Not 1.0: the values would then count for nothing
# under an exactly matching header. automap.suggest flags a header-led choice the values contradict.
W_HEADER = 0.9
# The saved state of a table's model. A model saved under another name (an older layout) is not
# found, so the tables are simply trained again: rename this when the saved layout changes.
META = "model-2.joblib"


def encode(values, m):
    X = np.full((len(values), m), -1.0, dtype="float32")
    for i, v in enumerate(values):
        codes = [ord(c) for c in str(v).lower()[:m]]
        X[i, :len(codes)] = codes
    return X


class CharModel:
    """Character codes, standard-scaled -> dense network with a softmax over the labels."""

    def fit(self, values, labels):
        keras.utils.set_random_seed(0)
        self.m = max(len(str(v)) for v in values)  # article: input width = the longest value
        self.classes, y = np.unique(labels, return_inverse=True)
        X = encode(values, self.m)
        self.mean, self.std = X.mean(axis=0), np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))  # a constant position scales by 1
        X = (X - self.mean) / self.std
        order = np.random.default_rng(0).permutation(len(X))  # a fifth of the values is held back to measure accuracy
        test, train = order[:len(X) // 5], order[len(X) // 5:]
        self.model = keras.Sequential([
            keras.layers.Input((self.m,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(len(self.classes), activation="softmax"),
        ])
        self.model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        self.model.fit(X[train], y[train], epochs=EPOCHS, batch_size=256, verbose=0)
        self.accuracy = float(self.model.evaluate(X[test], y[test], verbose=0)[1])  # per single value
        return self

    def votes(self, values):
        """Share of the values predicted as each label, in self.classes order."""
        if len(values) == 0:
            return np.zeros(len(self.classes))
        probs = self.model.predict((encode(values, self.m) - self.mean) / self.std, verbose=0)
        return np.bincount(probs.argmax(axis=1), minlength=probs.shape[1]) / len(values)


def score(votes, name, labels, field=None, table=None):
    """(evidence, score) over the targets, from what each signal says about one source column.
    votes, name, labels: arrays over the targets; field, table: as names.combine takes them."""
    # The more of the column is labels of some code list, the less the vote counts: the value
    # network was trained on code numbers and votes confidently and wrongly on ACTIVE or USD.
    evidence = (1 - labels.max()) * votes + labels
    w = W_HEADER * name.max()
    return evidence, names.combine((1 - w) * evidence + w * name, field, table)


class ArticleMapper:
    def fit(self, tables, datatypes, approved=(), code_links=None, codes=None, mandatory=(), keys=(), logical=None, table_names=None):
        """tables: {table_name: DataFrame of target data}.
        datatypes: {"table.column": declared datatype}, for the generated SQL's casts.
        approved: (source_header, target, values) from reviewer-approved mappings, added to the learning.
        code_links: {"table.column": code_name} for coded columns; codes: {code_name: {value: description}}.
        logical: {"table.column": logical name} from the data dictionary, where it gives one.
        table_names: {table: logical name}. Both are kept as they are at training: a change needs retraining."""
        cols = [(f"{t}.{c}", df[c]) for t, df in tables.items() for c in df.columns]
        self.targets = [k for k, _ in cols]
        self.profiles = {k: planner.profile(s) for k, s in cols}  # how each target writes its values: for reformat rules
        self.datatypes = {k: datatypes[k] for k in self.targets}  # declared types: for the generated SQL's casts
        self.keys = [k for k in self.targets if k in set(keys)]  # what identifies a row: the output holds one row per key
        self.mandatory = [k for k in self.targets if k in set(mandatory) | set(keys)]  # a key cannot be left empty
        self.code_of = {k: n for k, n in (code_links or {}).items() if k in self.targets}
        self.codes = {n: dict((codes or {})[n]) for n in set(self.code_of.values())}
        self.logical = {k: n for k, n in (logical or {}).items() if k in self.datatypes and n}
        self.table_name = (table_names or {}).get(next(iter(tables)), "") if len(tables) == 1 else ""
        values, labels = [], []
        for key, s in cols:
            v = _clean(s)
            v = list(v.sample(min(len(v), TRAIN_VALUES), random_state=0))
            values += v
            labels += [key] * len(v)
        known = [(_name(k.split(".", 1)[1]), k) for k in self.targets]
        known += [(_name(n), k) for k, n in (logical or {}).items() if k in self.datatypes]  # "old bp reference" for OLD_BP_NUM
        for header, target, vals in approved:
            if target in self.datatypes and len(vals):
                vals = list(pd.Series(vals, dtype=str).sample(min(len(vals), TRAIN_VALUES), random_state=0))
                values += vals
                labels += [target] * len(vals)
                if header:  # a plain copy teaches the header too; a split or join only teaches the values
                    known.append((_name(header), target))
        self.name_model = CharModel().fit(values, labels)
        # header-name model: the names known for each target (its own, plus approved source headers)
        self.known = known
        return self

    def _header_scores(self, col):
        """Per target: the best similarity of this source header to any name known for it."""
        name, best = _name(col), {}
        for known_name, target in self.known:
            best[target] = max(best.get(target, 0.0), header_similarity(name, known_name))
        return np.array([best.get(t, 0.0) for t in self.name_model.classes])

    def _code_evidence(self, values):
        """Per target: the share of the column's values that are labels of that target's code list.
        A coded target stores numbers, so the value network cannot recognise a source that holds
        ACTIVE / USD / Y; the descriptions can. Zero for targets without a code list."""
        share = {name: codemap.coverage(values, entries) for name, entries in self.codes.items()}
        return np.array([share.get(self.code_of.get(t), 0.0) for t in self.name_model.classes])

    def signals(self, src):
        """Per source column: (column, votes, name, labels, field, table), what score() takes."""
        classes = self.name_model.classes
        # the logical names: of this file's columns (what the request knows) against this table's (as trained)
        known, field, table = names.CONTEXT.get(), None, None
        if known:
            mine = getattr(self, "logical", {})
            field = names.alike([known["columns"].get(c, "") for c in src.columns], [mine.get(t, "") for t in classes])
            table = known["tables"].get(classes[0].split(".", 1)[0])
        for i, col in enumerate(src.columns):
            v = _clean(src[col])
            v = list(v.sample(min(len(v), PREDICT_VALUES), random_state=0))
            votes = self.name_model.votes(v)
            yield col, votes, self._header_scores(col), self._code_evidence(v), None if field is None else field[i], table

    def match(self, src, k=3):
        """One row per (source column, rank), sorted best first."""
        classes = self.name_model.classes
        rows = []
        for col, votes, name, labels, mine, table in self.signals(src):
            evidence, total = score(votes, name, labels, mine, table)
            for rank, j in enumerate(np.argsort(-total)[:k], 1):
                rows.append({
                    "source_column": col, "rank": rank,
                    "target": classes[j], "score": round(float(total[j]), 3),
                    "votes": round(float(votes[j]), 2), "name": round(float(name[j]), 2),
                    "labels": round(float(labels[j]), 2), "evidence": round(float(evidence[j]), 2),
                    # the two logical-name terms as they went into the score; NaN = left out
                    "field": np.nan if mine is None else float(mine[j]), "table": np.nan if table is None else float(table),
                })
        return pd.DataFrame(rows)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.name_model.model.save(path / "name.keras")
        state = {k: v for k, v in vars(self).items() if k != "name_model"}
        state["char"] = {a: b for a, b in vars(self.name_model).items() if a != "model"}
        joblib.dump(state, path / META)

    @classmethod
    def load(cls, path):
        path = Path(path)
        state = joblib.load(path / META)
        self = cls()
        self.name_model = CharModel()
        vars(self.name_model).update(state.pop("char"), model=keras.saving.load_model(path / "name.keras"))
        vars(self).update(state)
        return self


def fit_tables(tables, datatypes, approved=(), code_links=None, codes=None, mandatory=(), keys=(), logical=None, table_names=None):
    """{table: ArticleMapper trained on that table alone}."""
    return {t: ArticleMapper().fit({t: df}, datatypes, approved, code_links, codes, mandatory, keys, logical, table_names) for t, df in tables.items()}


def save_tables(mappers, path):
    for t, m in mappers.items():
        m.save(Path(path) / t)


def load_tables(path):
    return {p.parent.name: ArticleMapper.load(p.parent) for p in sorted(Path(path).glob(f"*/{META}"))}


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


def confidence_table(tables, datatypes, code_links=None, codes=None, seeds=(0, 1, 2)):
    """How often the top suggestion is right, by its confidence, on simulated sources: the paper's
    rejection curve, used to decide where High / Medium / Low start. Returns [(confidence, correct)]."""
    points = []
    for seed in seeds:
        train, sources = automap.simulate(tables, seed)
        for (t, df), (src, truth) in zip(train.items(), sources):
            out = ArticleMapper().fit({t: df}, datatypes, (), code_links, codes).match(src, k=1)
            points += [(s, tgt == truth[c]) for c, tgt, s in zip(out.source_column, out.target, out.score) if truth[c] is not None]
    points.sort(reverse=True)
    print(f"confidence of the top suggestion vs how often it is right ({len(points)} columns, simulated sources):")
    for lo, hi in ((0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7), (0.5, 0.6), (0.0, 0.5)):
        band = [ok for s, ok in points if lo <= s < hi]
        if band:
            print(f"  {lo:.1f}-{min(hi, 1.0):.1f}: {len(band):4d} columns, {sum(band) / len(band):.0%} right")
    for cut in (0.9, 0.8, 0.7, 0.6, 0.5):
        kept = [ok for s, ok in points if s >= cut]
        print(f"  at or above {cut:.1f}: {len(kept) / len(points):.0%} of columns, {sum(kept) / max(len(kept), 1):.0%} right")
    return points


def _show(title, res):
    print(title)
    for key, v in res.items():
        print(f"  {key}: {v:.2f}" if isinstance(v, float) else f"  {key}: {v}")


def demo():
    tables = automap.synthetic()
    mappers = fit_tables(tables, SYNTHETIC_DATATYPES, (), SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES)
    for t, m in mappers.items():
        print(f"{t}: per-value accuracy on held-out values: {m.name_model.accuracy:.2f}")

    # a clean copy of a target table maps back to itself
    m = mappers["loan"]
    loan = tables["loan"].sample(200, random_state=1)
    out = m.match(loan, k=1)
    hits = (out.target == "loan." + out.source_column).mean()
    print(f"clean loan table mapped back to itself: {hits:.2f}")
    assert hits == 1, hits

    # A source that holds labels (ACTIVE, USD, Y) where the target holds code numbers, under headers
    # that say nothing: the value network has never seen those labels, so the code lists place them.
    src = automap.synthetic(coded=False)["loan"].sample(200, random_state=1)
    coded = [c for c in src.columns if f"loan.{c}" in SYNTHETIC_CODE_LINKS]
    blind = m.match(src[coded].set_axis([f"field_{i}" for i in range(len(coded))], axis=1), k=1)
    label_hits = (blind.target.to_numpy() == np.array(["loan." + c for c in coded])).mean()
    print(f"loan's {len(coded)} coded columns, source holding labels, meaningless headers: {label_hits:.2f} placed by code list")
    assert label_hits >= 0.8, label_hits

    # Abbreviated headers of the kind a real extract has, on a facility file that holds labels.
    # drawn/undrawn are synonyms of utilized/available, not abbreviations: only the values can place those.
    headers = {"facility_id": "fac_ref", "customer_id": "cust_no", "facility_type": "fac_type", "currency": "ccy",
               "commitment_amount": "commit_amt", "utilized_amount": "drawn_amt", "available_amount": "undrawn_amt",
               "signing_date": "sign_dt", "effective_date": "eff_dt", "maturity_date": "mat_dt", "margin_bps": "margin",
               "agent_bank": "agent", "syndicated_flag": "synd", "status": "state"}
    fac = automap.synthetic(coded=False, seed=7)["facility"][list(headers)].rename(columns=headers).head(60)
    got = mappers["facility"].match(fac, k=1)
    wrong = [f"{h}->{t.split('.')[1]}" for h, t, true in zip(got.source_column, got.target, headers) if t != "facility." + true]
    print(f"facility file with abbreviated headers: {len(headers) - len(wrong)} of {len(headers)} right" + (f"; wrong: {', '.join(wrong)}" if wrong else ""))
    # 12 of 14 on the development machine, 11 on GitHub's runner: the networks' numbers differ a
    # little between machines, and sign_dt sits on the edge between two lookalike date columns.
    assert len(wrong) <= 3, wrong

    # save / load round trip gives the same answers
    import tempfile
    d = tempfile.mkdtemp()
    save_tables(mappers, d)
    loaded = load_tables(d)
    assert set(loaded) == set(tables) and loaded["loan"].match(loan, k=1).equals(out)

    _show("simulated sources, article model, each source against its own table:",
          evaluate(tables, SYNTHETIC_DATATYPES, code_links=SYNTHETIC_CODE_LINKS, codes=SYNTHETIC_CODES))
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
            confidence_table(tables, datatypes, code_links, codes)
        elif len(sys.argv) == 4 and sys.argv[3] in tables:
            t = sys.argv[3]
            print(ArticleMapper().fit({t: tables[t]}, datatypes, (), code_links, codes).match(pd.read_csv(sys.argv[2], dtype=str)).to_string(index=False))
        else:
            sys.exit(f"usage: python article_model.py TARGET_DIR SRC.csv TABLE   (tables: {', '.join(tables)})")
