"""Which target column does a source column fill? After
https://mahimarnab.medium.com/automapping-of-column-names-and-datatypes-based-on-data-present-4d326d9227ff

A classifier learns, from the target's own data, which target column a single value looks like; a
source column's answer is the share of its sampled values given to each target. A header-name model is
applied on top. Each target table has its own model. The article's second model, for the datatype, is
not built: nothing used its answer, and the declared datatypes are read from datatypes.csv.

The article's classifier was a dense network over character codes, one input per position. It was
replaced by counts of one to three characters in a row into a linear classifier (ValueModel), after
both were run through bench.py: see ML_NOTES.md for the figures.

  python article_model.py                           self-check on the synthetic schema
  python article_model.py TARGET_DIR                accuracy on simulated sources cut from your target data
                                                    (TARGET_DIR: one CSV per table, plus datatypes.csv)
  python article_model.py TARGET_DIR SRC.csv TABLE  suggestions for a real source file against one table
"""
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import automap
import charcnn
import codemap
import memory
import names
import planner
import structure
from automap import SYNTHETIC_CODE_LINKS, SYNTHETIC_CODES, SYNTHETIC_DATATYPES, _clean, _name, header_similarity

TRAIN_VALUES = 500    # values taken from each target column for training
PREDICT_VALUES = 300  # article: predict on the first/random 100~500 records of a column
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
META = "model-3.joblib"


VALUE_MODELS = {"linear": "Character n-grams, linear", "cnn": "Character-level CNN"}
VALUE_MODEL = "linear"  # the one the next training uses: set from the admin's choice (api/main.py); "cnn" needs PyTorch


class ValueModel:
    """Which target a value looks like. "linear": counts of one to three characters in a row, weighted
    (TF-IDF), into a linear classifier; a character is the same feature wherever it stands in the value.
    "cnn": a character-level convolutional network that reads the characters in order (charcnn.py)."""

    def fit(self, values, labels, classes=None):
        """classes: every target, those with no values among them (a table added from its metadata alone):
        they are still scored on their names, and no value votes for them."""
        self.kind = VALUE_MODEL if VALUE_MODEL == "linear" or charcnn.available() else "linear"
        values = np.array([str(v).lower() for v in values], dtype=object)
        self.classes = np.array(sorted(set(classes or []) | set(labels)), dtype=object)
        y = np.searchsorted(self.classes, np.array(labels, dtype=object)) if len(labels) else np.array([], dtype=int)
        if len(set(y)) < 2:  # nothing to tell apart: no value votes
            self.model, self.accuracy = None, 0.0
            return self
        order = np.random.default_rng(0).permutation(len(values))  # a fifth of the values is held back to measure accuracy
        test, train = order[:len(values) // 5], order[len(values) // 5:]
        self.model = (charcnn.CharCNN() if self.kind == "cnn" else
                      make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True), LogisticRegression(max_iter=1000)))
        self.model.fit(values[train], y[train])
        self.accuracy = float(self.model.score(values[test], y[test])) if len(test) else 1.0  # per single value
        return self

    def votes(self, values):
        """Share of the values given to each label, in self.classes order."""
        if len(values) == 0 or self.model is None:
            return np.zeros(len(self.classes))
        picked = self.model.predict([str(v).lower() for v in values])
        return np.bincount(picked, minlength=len(self.classes)) / len(values)


def score(votes, name, labels, field=None, table=None, meaning=None):
    """(evidence, score) over the targets, from what each signal says about one source column.
    votes, name, labels: arrays over the targets; field, table, meaning: as names.combine takes them."""
    # The more of the column is labels of some code list, the less the vote counts: the value
    # network was trained on code numbers and votes confidently and wrongly on ACTIVE or USD.
    evidence = (1 - labels.max()) * votes + labels
    w = W_HEADER * name.max()
    return evidence, names.combine((1 - w) * evidence + w * name, field, table, meaning)


class ArticleMapper:
    def fit(self, tables, datatypes, approved=(), code_links=None, codes=None, mandatory=(), keys=(), logical=None, table_names=None, families=None, spec=None,
            documents=None):
        """tables: {table_name: DataFrame of target data}.
        datatypes: {"table.column": declared datatype}, for the generated SQL's casts.
        approved: (source_header, target, values) from reviewer-approved mappings, added to the learning.
        code_links: {"table.column": code_name} for coded columns; codes: {code_name: {value: description}}.
        logical: {"table.column": logical name} from the data dictionary, where it gives one.
        table_names: {table: logical name}. Both are kept as they are at training: a change needs retraining.
        documents: {"table.column": {"long", "comments"}}, what the target dictionary says beyond the name (see document)."""
        cols = [(f"{t}.{c}", df[c]) for t, df in tables.items() for c in df.columns]
        self.targets = [k for k, _ in cols]
        self.profiles = {k: planner.profile(s) for k, s in cols}  # how each target writes its values: for reformat rules
        self.orders = {k: v for t, df in tables.items() for k, v in planner.orders(df, {f"{t}.{c}": self.profiles[f"{t}.{c}"] for c in df.columns}).items()}
        self.datatypes = {k: datatypes[k] for k in self.targets}  # declared types: for the generated SQL's casts
        # what each text column's values say; a coded column holds numbers, so for it the descriptions of its codes say it
        self.meanings = {}
        if names.MEANING:
            said = {k: names.meaning((codes or {}).get((code_links or {}).get(k), {}).values(), words=False) if k in (code_links or {}) else names.meaning(_clean(s))
                    for k, s in cols}
            self.meanings = {k: v for k, v in said.items() if v is not None}
        # and how its date columns stand to each other in a row: which comes first, how far apart, how often each is filled
        self.beside = {"date": planner.beside({k: m for k, s in cols if k not in (code_links or {}) for m in [planner.dates(s, self.profiles[k])] if m is not None})}
        # families of lookalike columns, as confirmed ({table: [{"columns": [targets]} or [targets]]}): what each member is like.
        # The dates of a table are one family already (above), and are left out of these.
        groups = [g["columns"] if isinstance(g, dict) else g for t in tables for g in (families or {}).get(t, [])]
        series = dict(cols)
        kept = [planner.family({k: series[k] for k in g if k in series and self.profiles[k].get("date", 0) < 0.9}) for g in groups]
        self.families = [f for f in kept if len(f["shapes"]) > 1]
        self.keys = [k for k in self.targets if k in set(keys)]  # what identifies a row: the output holds one row per key
        self.mandatory = [k for k in self.targets if k in set(mandatory) | set(keys)]  # a key cannot be left empty
        # what the specification says of a column: not mapped here (na), worked out (derived), or a value it is defaulted to
        self.spec = {k: v for k, v in (spec or {}).items() if k in self.datatypes}
        self.code_of = {k: n for k, n in (code_links or {}).items() if k in self.targets}
        self.codes = {n: dict((codes or {})[n]) for n in set(self.code_of.values())}
        self.logical = {k: n for k, n in (logical or {}).items() if k in self.datatypes and n}
        self.table_name = (table_names or {}).get(next(iter(tables)), "") if len(tables) == 1 else ""
        self.documents = {k: d for k in self.targets if (d := document(self.logical.get(k, ""), (documents or {}).get(k, {}),
                                                                        self.codes.get(self.code_of.get(k), {}), self.datatypes[k], self.profiles[k]))}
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
        self.name_model = ValueModel().fit(values, labels, self.targets)
        # header-name model: the names known for each target (its own, plus approved source headers)
        self.known = known
        return self

    def _header_scores(self, col):
        """Per target: the best similarity of this source header to any name known for it."""
        # A column looked up from another file is named object.column (joins.py): its own name is what says
        # what it is. With the object's name in front it matched less well, and bench.py --joined lost columns.
        mine, best = {_name(col), _name(str(col).split(".", 1)[-1])}, {}
        # and its logical name, from the source dictionary or as the reviewer accepted it (ADR1-STE: "State"):
        # compared like a header, since through the field term alone (weight 0.2) it could not place a pair
        said = ((names.CONTEXT.get() or {}).get("columns") or {}).get(col)
        if said:
            mine.add(_name(said))
        for known_name, target in self.known:
            best[target] = max(best.get(target, 0.0), *(header_similarity(name, known_name) for name in mine))
        return np.array([best.get(t, 0.0) for t in self.name_model.classes])

    def _code_evidence(self, values):
        """Per target: the share of the column's values that are labels of that target's code list.
        A coded target stores numbers, so the value network cannot recognise a source that holds
        ACTIVE / USD / Y; the descriptions can. Zero for targets without a code list."""
        share = {name: codemap.coverage(values, entries) for name, entries in self.codes.items()}
        return np.array([share.get(self.code_of.get(t), 0.0) for t in self.name_model.classes])

    def signals(self, src):
        """Per source column: (column, votes, name, labels, field, table, meaning), what score() takes."""
        classes = self.name_model.classes
        # the logical names: of this file's columns (what the request knows) against this table's (as trained)
        known, field, table = names.CONTEXT.get(), None, None
        if known:
            mine = getattr(self, "logical", {})
            said = [known["columns"].get(c, "") for c in src.columns]
            field = names.alike(said, [mine.get(t, "") for t in classes])
            docs = getattr(self, "documents", {})
            if field is not None and docs:  # the better of the two names alike and the source's name against the target's document
                read = names.alike(said, [docs.get(t, "") for t in classes])
                field = field if read is None else np.fmax(field, read)
            table = known["tables"].get(classes[0].split(".", 1)[0])
        mine = getattr(self, "meanings", {}) if names.MEANING else {}
        said = [names.meaning(_clean(src[c])) for c in src.columns] if mine else []
        meaning = names._alike(said, [mine.get(t) for t in classes]) if any(v is not None for v in said) else None  # a column with nothing to say: no term
        for i, col in enumerate(src.columns):
            v = _clean(src[col])
            v = list(v.sample(min(len(v), PREDICT_VALUES), random_state=0))
            votes = self.name_model.votes(v)
            said = ((names.CONTEXT.get() or {}).get("labels") or {}).get(col, {})  # a copybook's 88 levels: M is Male
            coded = [said.get(x.strip(), x) for x in v] if said else v
            yield col, votes, self._header_scores(col), self._code_evidence(coded), None if field is None else field[i], table, None if meaning is None else meaning[i]

    def match(self, src, k=3):
        """One row per (source column, rank), sorted best first."""
        classes = self.name_model.classes
        rows = []
        # the source system's memory: a column like one an admin approved leans to that column's target (memory.py)
        remembered = (names.CONTEXT.get() or {}).get("remembered") or []
        recalled = memory.signal(src, remembered, list(classes)) if remembered else {}
        # the columns of the numbered set this table was given lean towards it, as Cupid raises the leaves of two
        # structures found alike (structure.set_likeness): ADR1-LN1 to BP_ADDRESS, though Short Address 1 is like it too
        in_set = set((names.CONTEXT.get() or {}).get("set") or ())
        for col, votes, name, labels, mine, table, meaning in self.signals(src):
            evidence, total = score(votes, name, labels, mine, table, meaning)
            mem = recalled.get(col)
            if mem is not None:  # the remembered target rises (never falls: a weaker memory is no evidence against the pair); the column's others fall
                mixed = (total + memory.W_MEMORY * mem) / (1 + memory.W_MEMORY)
                total = np.where(mem > 0, np.maximum(total, mixed), mixed)
            shown = total  # the score the reviewer sees: the boost decides what is placed, not how sure it looks
            if col in in_set:
                total = np.minimum(total * structure.SET_BOOST, 1.0)
            for rank, j in enumerate(np.argsort(-total)[:k], 1):
                rows.append({
                    "source_column": col, "rank": rank,
                    "target": classes[j], "score": round(float(total[j]), 3), "shown": round(float(shown[j]), 3),
                    "votes": round(float(votes[j]), 2), "name": round(float(name[j]), 2),
                    "labels": round(float(labels[j]), 2), "evidence": round(float(evidence[j]), 2),
                    # the two logical-name terms as they went into the score; NaN = left out
                    "field": np.nan if mine is None else float(mine[j]), "table": np.nan if table is None else float(table),
                    "meaning": np.nan if meaning is None else float(meaning[j]),
                    "memory": 0.0 if mem is None else round(float(mem[j]), 2),
                })
        return pd.DataFrame(rows)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(vars(self), path / META)

    @classmethod
    def load(cls, path):
        path = Path(path)
        self = cls()
        vars(self).update(joblib.load(path / META))
        return self


def document(name, said, codes, datatype, profile):
    """A target column in words, for comparing by meaning with a source column's name: its logical name, what the
    dictionary says of it (long description, comments), the labels of its code list, and its type ("PLC: Place. Name
    of the town or city. Text of up to 35 characters."). "" when the dictionary gives nothing beyond the type."""
    parts = [name, said.get("long", ""), said.get("comments", "")]
    if codes:
        parts.append("Values: " + ", ".join(list(dict.fromkeys(v for v in codes.values() if v))[:DOCUMENT_LABELS]))
    if not any(parts):
        return ""
    kind = re.match(r"\s*([A-Za-z_]*)", datatype or "").group(1)
    size = (re.search(r"\(\s*(\d+)", datatype or "") or [None, ""])[1]
    if profile.get("date", 0) >= 0.9 or kind.upper() in ("DATE", "TIMESTAMP"):
        parts.append("A date.")
    elif kind.upper() in ("NUMBER", "NUMERIC", "DECIMAL", "INTEGER", "INT", "BIGINT", "SMALLINT"):
        parts.append("A number.")
    elif kind:
        parts.append(f"Text of up to {size} characters." if size else "Text.")
    return " ".join(" ".join(p.split()).rstrip(".") + "." for p in parts if p and p.strip())


DOCUMENT_LABELS = 12  # labels of a code list given in a column's document


def fit_tables(tables, datatypes, approved=(), code_links=None, codes=None, mandatory=(), keys=(), logical=None, table_names=None, families=None, spec=None,
               documents=None):
    """{table: ArticleMapper trained on that table alone}."""
    out = {t: ArticleMapper().fit({t: df}, datatypes, approved, code_links, codes, mandatory, keys, logical, table_names, families, spec, documents)
           for t, df in tables.items()}
    for t, several in repeats(tables).items():
        out[t].repeats = several
    return out


def repeats(tables):
    """{table: True when its data holds several rows per parent, False when one, None when the data cannot say}:
    which tables a repeating group of a source row (addresses 1 and 2) may feed.
    A parent is a column in the data of several tables that is filled and distinct on every row of one of them
    (OLD_BP_NUM, one per business partner in the basic table). When no table holds several rows per parent the
    data says nothing (synthetic rows often have one each), and every table is None."""
    where = {}
    for t, df in tables.items():
        for c in df.columns:
            v = _clean(df[c])
            if len(v):
                where.setdefault(c.upper(), {})[t] = (v, len(df))
    parents = [ts for ts in where.values() if len(ts) >= 2 and any(len(v) == rows >= 2 and v.nunique() == rows for v, rows in ts.values())]
    out = dict.fromkeys(tables)
    for ts in parents:
        for t, (v, _) in ts.items():
            out[t] = bool(out[t]) or v.nunique() < len(v)
    return out if any(out.values()) else dict.fromkeys(tables)


def save_tables(mappers, path):
    """The models, one folder each; the folder of a table that is no longer trained goes, or load_tables would bring it back."""
    for old in Path(path).glob(f"*/{META}"):
        if old.parent.name not in mappers:
            shutil.rmtree(old.parent)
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
