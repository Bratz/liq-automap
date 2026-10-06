"""From a source file to a target-centred plan: for each target column, which source column(s)
fill it and by which rule (rules.py).

The order of decisions:
  1. rules already approved for this source system are used as they are;
  2. numbered sibling columns (addr_line1, addr_line2 ...) are joined into the target they share;
  3b. a mandatory target that holds running numbers (ROW_ID) and has no fitting column is generated;
  3. a column whose words or delimited parts fit different targets better than the whole fits any
     one target is split (full_name -> first_name, middle_name, last_name);
  4. every other source column gets one target and every target at most one column, best pair
     first: lookalike columns are pushed onto different targets instead of piling onto one;
  5. a copy becomes a reformat where the source writes dates, numbers, case or padding differently
     from the target.
Before any of that, dates and numbers written in another style are read into the target's style
(the date format its date columns use, plain numbers), because the value network only knows that.
"""
import itertools
import json
import math
import re

import numpy as np
import pandas as pd

import automap
import rules
from automap import _clean, _name

SPLIT_MIN = 0.4      # two pieces must each fit their target at least this well for a column to be split
SPLIT_EXTRA = 0.2    # once it is split, a further piece (a middle name) is placed at this lower bar
SPLIT_MARGIN = 0.05  # and the pieces together must beat the whole column's best fit by this much
# A first name used as a middle name looks exactly like a first name, so values alone can put the
# middle words in first_name. The position a piece was cut from is evidence too: this much is added,
# for choosing only, where the target's name says the same position (first word -> first_name).
PIECE_HINT = 0.3
POSITION = {"first_word": "first", "middle_words": "middle", "last_word": "last"}
MAX_PARTS = 5
ISO = "YYYY-MM-DD"
GENERATE_BELOW = 0.5     # a running-number target is generated when no source column scores this much for it
GENERATED = "generated"  # basis of such a suggestion: the reviewer sets the start, so it is never approved automatically
# A source whose name is the target's, or sounds like it (after the glossary), is placed before any
# pair resting on values: a values-only score can reach 1.0 while a named pair is capped just below it,
# and which came first then depended on the training run. Measured through the planner on simulated
# sources of all twelve tables: 409 of 414 columns placed right against 403, none placed wrongly.
NAME_FIRST = automap.SOUNDS_ALIKE
# A column is not placed on a target it scores less than this for: it is left for the reviewer to fill or
# mark not migrated. On 81 columns the app did not place at 70%, every wrong placement but one scored
# 0.17 or less and every right one 0.44 or more: with this line 73 are handled right against 70.
PLACE_FROM = 0.3
# Lookalike targets: when a column's name fits two targets equally well and they have the same
# declared datatype (payment_date and value_date for "date"), only the value network is left to tell
# them apart, and between lookalikes its vote is noise. The mandatory one is then taken first: it
# has to be filled anyway. For choosing only; the confidence shown stays the pair's own score.


def profile(series):
    """What a target column's values look like: what plan() compares a source column against."""
    v = _clean(series)
    if v.empty:
        return {}
    alpha = v[v.str.contains(r"[A-Za-z]")]
    lengths = v.str.len()
    dates = rules.detect_date_format(list(v.head(300)))  # (format, share it reads, ...) or None
    return {
        "date": dates[1] if dates else 0.0, "date_format": dates[0] if dates else None,
        "numeric": float(v.str.fullmatch(r"[+-]?\d+(\.\d+)?").mean()),
        "upper": float((alpha == alpha.str.upper()).mean()) if len(alpha) else 0.0,
        "lower": float((alpha == alpha.str.lower()).mean()) if len(alpha) else 0.0,
        "length": int(lengths.mode()[0]) if (lengths == lengths.mode()[0]).mean() >= 0.95 else None,
        "zero_padded": float((v.str.fullmatch(r"\d+") & v.str.startswith("0")).mean()),
        "separator": ", " if v.str.contains(", ", regex=False).mean() >= 0.5 else " ",
        "sequence": _sequence(v),
    }


ORDER_KEPT = 0.95   # two target columns keep an order when one is the smaller in this share of their rows
ORDER_ROWS = 20     # ...of at least this many rows that have both and differ


def _measure(series, target_profile):
    """A column as numbers that can be compared row by row: dates as the target writes them, or
    plain numbers; None for anything else."""
    if (target_profile or {}).get("date", 0) >= 0.9:
        return pd.to_datetime(series.astype(str).str.strip(), format=rules.DATE_FORMATS[target_profile["date_format"]], errors="coerce")
    if (target_profile or {}).get("numeric", 0) >= 0.9:
        return pd.to_numeric(series, errors="coerce")
    return None


# Distribution-based matching (Zhang et al. 2011, as in the Valentine suite): two date or number columns are
# alike when their values lie in the same places, measured by the Earth Mover's Distance between them.
# Two forms, both behind SPREAD: "column" is the published one (each column on its own); "rows" holds two
# columns of a row against each other: which comes first, how far apart they are, how often each is filled.
SPREAD = "rows"                    # "", "column" or "rows": see ML_NOTES.md for what was measured and why this is as it is
SPREAD_KINDS = ("date",)           # the kinds of column it is used among: among numbers it took a right column's target (ML_NOTES.md)
SPREAD_BASIS = "spread of values"  # basis of a placement resting on it alone: never approved automatically
SPREAD_FROM = 0.5                  # a column is placed on this evidence alone from this likeness
QUANTILES = 21                     # a column is kept as this many evenly spaced quantiles
BESIDE_ROWS = 5                    # two columns are held against each other from this many rows that have both
BESIDE_WAYS = 50_000               # ponytail: every way of giving the columns their targets is tried up to this many; a search above it


def beside(measured):
    """How columns of one kind stand to each other in a row. measured: {column: its values as _measure gives
    them}. ({column: share of rows filled}, {(a, b): (share of rows with a on or before b, the gap from a to b
    as QUANTILES quantiles)}) for every ordered pair with BESIDE_ROWS rows that have both."""
    fill = {c: float(m.notna().mean()) for c, m in measured.items()}
    pairs = {}
    for a, b in itertools.permutations(measured, 2):
        both = measured[a].notna() & measured[b].notna()
        if both.sum() >= BESIDE_ROWS:
            x, y = measured[a][both], measured[b][both]
            gap = (y - x).dt.days if pd.api.types.is_datetime64_any_dtype(x) else (y - x).astype(float)
            pairs[(a, b)] = (float((x <= y).mean()), [float(q) for q in np.quantile(gap, np.linspace(0, 1, QUANTILES))])
    return fill, pairs


def gap_alike(mine, theirs):
    """As spread_alike, for gaps: the width is at least the size of the usual gap, so that review dates a
    year after issue and two years after are not a whole width apart for want of any spread."""
    a, b = np.array(mine), np.array(theirs)
    width = max(b[-2] - b[1], abs(b[QUANTILES // 2]), 1.0)
    return max(0.0, 1 - float(np.abs(a - b).mean()) / width)


def stands(assign, source, target):
    """{column: (how well it stands among the others as its target does among theirs, pairs that say so)} for one
    way of giving columns their targets. source, target: beside() of each side."""
    (sfill, spairs), (tfill, tpairs) = source, target
    out = {}
    for c, t in assign.items():
        parts = [1 - abs(sfill[c] - tfill[t])]
        for c2, t2 in assign.items():
            if c2 != c and (c, c2) in spairs and (t, t2) in tpairs:
                (p, gap), (P, GAP) = spairs[(c, c2)], tpairs[(t, t2)]
                parts.append((1 - abs(p - P) + gap_alike(gap, GAP)) / 2)
        out[c] = (sum(parts) / len(parts), len(parts) - 1)
    return out


def spread(series, target_profile):
    """Where a column's values lie, as QUANTILES quantiles (dates in days), read as the target writes them;
    None unless nearly all of at least ORDER_ROWS values read as that kind."""
    m = _measure(series, target_profile)
    if m is None:
        return None
    filled = _clean(series)
    m = m.dropna()
    if len(m) < ORDER_ROWS or len(m) < 0.9 * len(filled):
        return None
    x = (m - pd.Timestamp("1970-01-01")).dt.days if pd.api.types.is_datetime64_any_dtype(m) else m.astype(float)
    return [float(q) for q in np.quantile(x, np.linspace(0, 1, QUANTILES))]


def spread_alike(mine, theirs):
    """1 less the Earth Mover's Distance between two columns kept as quantiles, in units of the second's
    width (its 5% to 95%): 1 = the same places, 0 = a whole width apart or more."""
    a, b = np.array(mine), np.array(theirs)
    width = (b[-2] - b[1]) or 1.0
    return max(0.0, 1 - float(np.abs(a - b).mean()) / width)


def before(x, y):
    """The share of rows where x is the smaller, among rows that have both and differ; None with too few."""
    both = x.notna() & y.notna() & (x != y)
    return float((x[both] < y[both]).mean()) if both.sum() >= ORDER_ROWS else None


def orders(table, profiles):
    """{(a, b): share of rows with a before b} for the pairs of a table's date or number columns that
    keep an order: signing_date before maturity_date, an amount outstanding never above the principal.
    table: DataFrame; profiles: {"table.column": profile}. What tells two lookalike columns apart when
    names and values cannot."""
    name = next(iter(profiles), ".").split(".", 1)[0]
    measured = {c: _measure(table[c], profiles.get(f"{name}.{c}")) for c in table.columns}
    cols = [c for c, m in measured.items() if m is not None]
    out = {}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if measured[a].dtype == measured[b].dtype:  # a date against a date, a number against a number
                share = before(measured[a], measured[b])
                if share is not None and (share >= ORDER_KEPT or share <= 1 - ORDER_KEPT):
                    out[(f"{name}.{a}", f"{name}.{b}")] = share
    return out


def _sequence(v):
    """{"prefix", "width"} if the values are one prefix followed by running numbers of one width
    (R0000000000000001, R0000000000000002 ...), else None."""
    parts = v.str.extract(r"^(\D*)(\d+)$")
    if parts.isna().any().any() or parts[0].nunique() != 1 or parts[1].str.len().nunique() != 1 or len(v) < 3:
        return None
    numbers = parts[1].astype(int)
    if numbers.nunique() != len(v) or numbers.max() - numbers.min() + 1 != len(v):
        return None
    return {"prefix": parts[0].iloc[0], "width": int(parts[1].str.len().iloc[0])}


def key(a):
    """What makes two assignments the same: the target, the rule, its sources in order, its parameters."""
    return json.dumps([a["target"], a["rule"], list(a["sources"]), {k: str(v) for k, v in sorted((a.get("params") or {}).items())}])


def apply(assignment, src):
    """(output, misfit) of one assignment on a source table."""
    return rules.apply(assignment["rule"], [src[c] for c in assignment["sources"]], assignment.get("params"), index=src.index)


def describe(assignment, src):
    """What the reviewer sees for an assignment: a few outputs, and the rows the rule did not fit."""
    out, misfit = apply(assignment, src)
    shown = out[out.str.strip() != ""]
    examples = []
    if assignment["sources"]:
        first = src[assignment["sources"][0]].fillna("").astype(str)
        examples = first[misfit].drop_duplicates().head(3).tolist()
    return {"sample": shown.drop_duplicates().head(3).tolist() if not assignment["sources"] else shown.head(3).tolist(),
            "misfits": {"count": int(misfit.sum()), "rows": int(len(src)), "examples": examples}}


def _to(fmt):
    """The "to" of a date rule: left out for ISO, which is what a date rule writes anyway."""
    return {} if fmt == ISO else {"to": fmt}


def _style(source_values, date_format=ISO):
    """(rule, params, note) if the column is dates or numbers written in a non-target style, else None.
    date_format: how the target table writes dates."""
    values = list(_clean(source_values))
    found = rules.detect_date_format(values)
    if found:
        if found[0] == date_format:
            return None
        note = f"could also be {found[2][0]}: day and month cannot be told apart in this file" if found[2] else ""
        return "date", {"format": found[0], **_to(date_format)}, note
    style = rules.detect_number_style(values)
    return ("number", {"style": style}, "") if style else None


def _reformat(source_values, target_profile, coded, style):
    """(rule, params, note) to use in place of a plain copy, or None. style: _style() of the column."""
    values = list(_clean(source_values))
    if not values or not target_profile:
        return None
    if target_profile.get("date", 0) >= 0.9:  # written the way this very target writes dates
        if not style or style[0] != "date" or style[1]["format"] == target_profile.get("date_format", ISO):
            return None
        return "date", {"format": style[1]["format"], **_to(target_profile.get("date_format", ISO))}, style[2]
    if target_profile.get("numeric", 0) >= 0.9 and not coded:
        if style and style[0] == "number":
            return style
        width = target_profile.get("length")
        if width and target_profile.get("zero_padded", 0) > 0 and all(v.isdigit() for v in values) and any(len(v) < width for v in values):
            return "lpad", {"width": width, "fill": "0"}, ""
        return None
    if not coded and any(re.search(r"[A-Za-z]", v) for v in values):
        if target_profile.get("upper", 0) >= 0.95 and any(v != v.upper() for v in values):
            return "upper", {}, ""
        if target_profile.get("lower", 0) >= 0.95 and any(v != v.lower() for v in values):
            return "lower", {}, ""
    raw = source_values.dropna().astype(str)
    if (raw != raw.str.strip()).any():
        return "trim", {}, ""
    return None


def read(src, profiles):
    """(the file with dates and numbers written as the target writes them, {column: the style it was read from or None}).
    Scoring is done on these values; the file itself keeps what it holds."""
    formats = [p["date_format"] for p in profiles.values() if p.get("date", 0) >= 0.9 and p.get("date_format")]
    table_dates = max(set(formats), key=formats.count) if formats else ISO  # how most of the table's date columns are written
    styles = {c: _style(src[c], table_dates) for c in src.columns}
    out = src.copy()
    for c, style in styles.items():
        if style:
            out[c] = rules.apply(style[0], [src[c]], style[1])[0]
    return out, styles


WHY = 5  # of a target's ranking, how many say what their score was made of: every pair would triple what a draft keeps


def _basis(row):
    """automap.suggest's one-sided flags, for a (source, target) pair taken from match()."""
    if row["evidence"] < automap.VALUES_DISAGREE:
        return "header only"
    if row["name"] < automap.HEADER_SUPPORTS and row["labels"] < 0.5:
        return "values only"
    return "model"


def plan(mapper, src, log, source_system=""):
    """{"assignments": [...], "unfilled": [targets], "unused": [source columns], "ranking": {target: [{source, score}]}}.
    log: db.load_log() (source_system, target, rule, sources, params, status, source_column)."""
    targets, profiles = list(mapper.targets), getattr(mapper, "profiles", {})
    if src.empty:  # no row or no column feeds this table: nothing to suggest
        return {"assignments": [], "unfilled": targets, "mandatory_unfilled": list(getattr(mapper, "mandatory", [])),
                "unused": list(src.columns), "ranking": {t: [] for t in targets}}
    log = log[log.target.isin(targets)] if len(log) else log
    by_name = {_name(c): c for c in src.columns}
    raw, (src, styles) = src, read(src, profiles)
    ranked = mapper.match(src, k=len(targets))                     # every (source, target) pair, scored
    pair = {(r["source_column"], r["target"]): r for r in ranked.to_dict("records")}
    score = {k: float(r["score"]) for k, r in pair.items()}
    filled, used, out = {}, set(), []

    def add(target, rule, sources, params, confidence, basis, note=""):
        a = {"target": target, "rule": rule, "sources": list(sources), "params": params or {},
             "confidence": round(float(confidence), 3), "basis": basis, "note": note}
        filled[target] = a
        used.update(sources)
        out.append(a)

    # 1. rules approved for this source system, where the file has all the columns they read
    if len(log):
        here = log[(log.source_system == source_system) & log.status.isin(automap.LIVE) & (log.rule != "copy")]
        for r in here.itertuples():
            cols = [by_name.get(_name(c)) for c in r.sources]
            if all(cols) and r.target not in filled and not used & set(cols):
                add(r.target, r.rule, cols, r.params, 1.0, "approved earlier")

    # single-column decisions (approved copies, hints from other systems, rejections) come from suggest()
    copies = log[log.rule == "copy"] if len(log) else log  # for these, source_column is the one column copied
    suggested = automap.suggest(mapper, src, copies, source_system).set_index("source_column")

    # 2. numbered siblings -> one joined target
    groups = {}
    for c in src.columns:
        stem = re.sub(r"[ _]*(line|ln|row)?[ _]*\d+$", "", _name(c))
        if c not in used and stem != _name(c):
            groups.setdefault(stem, []).append(c)
    for stem, cols in groups.items():
        if len(cols) < 2:
            continue
        free = [t for t in targets if t not in filled]
        if not free:
            break
        target = max(free, key=lambda t: sum(score[(c, t)] for c in cols))
        params = {"separator": profiles.get(target, {}).get("separator", " ")}
        # how well the joined values fit, under the first sibling's header: the parts alone look like nothing
        joined, _ = rules.apply("join", [src[c] for c in cols], params)
        fit = mapper.match(pd.DataFrame({cols[0]: joined}), k=len(targets))
        fit = fit[fit.target == target].iloc[0]
        # Joined only when the whole fits better than the parts fit on their own: field_1, field_2 ... are
        # numbered too, and each of those is a column of its own (measured: 12 of 138 columns right when
        # every numbered set was joined).
        apart = sum(max(score[(c, t)] for t in free) for c in cols) / len(cols)
        if fit.score >= apart:
            add(target, "join", cols, params, fit.score, _basis(fit))

    # 3. splits: the pieces of one column fit different targets better than the whole fits one
    for c in src.columns:
        if c in used or suggested.loc[c, "basis"] == "approved earlier":
            continue
        values = _clean(src[c])
        if values.empty or rules.detect_date_format(list(values.head(300))):
            continue  # a date is one thing: 2027-03-31 is not a year, a month and a day for three targets
        pieces = []
        delimited = rules.detect_delimiter(list(values))
        if delimited and delimited[1] <= MAX_PARTS:
            pieces = [("split_part", {"delimiter": delimited[0], "index": i}) for i in range(1, delimited[1] + 1)]
        elif (values.str.split().str.len() >= 2).mean() >= 0.5:
            pieces = [("first_word", {}), ("last_word", {}), ("middle_words", {})]
        if not pieces:
            continue
        whole = max(score[(c, t)] for t in targets)
        fits = []
        for rule, params in pieces:
            piece, _ = rules.apply(rule, [src[c]], params)
            if (piece.str.strip() != "").mean() >= 0.05:              # e.g. hardly anyone has a middle name here
                fit = mapper.match(pd.DataFrame({c: piece}), k=len(targets))
                word = POSITION.get(rule)
                hint = [PIECE_HINT * automap.header_similarity(word, _name(t.split(".", 1)[1])) if word else 0.0 for t in fit.target]
                fit = fit.assign(pick=fit.score + hint).sort_values("pick", ascending=False)
                fits.append((rule, params, fit))
        # the best-fitting pieces claim their targets first; a weaker piece takes what is left
        taken, chosen, placed = set(filled), [], set()
        for bar in (SPLIT_MIN, SPLIT_EXTRA):  # the lower bar only applies once two pieces have made it a split
            if bar == SPLIT_EXTRA and len(chosen) < 2:
                break
            for i, (rule, params, fit) in enumerate(sorted(fits, key=lambda f: -f[2].pick.iloc[0])):
                fit = fit[~fit.target.isin(taken)]
                # A piece does not take a target that another column fits better whole: the parts of an
                # address read like names and numbers, and took first_name, last_name and phone from the
                # columns that held them (bench.py, three seeds: 30 columns lost this way).
                fit = fit[[s > max((score[(o, t)] for o in src.columns if o != c and o not in used), default=0) for t, s in zip(fit.target, fit.score)]]
                if i not in placed and len(fit) and fit.pick.iloc[0] >= bar:
                    best = fit.iloc[0]
                    chosen.append((best.target, rule, params, best.score, _basis(best), best.pick))
                    taken.add(best.target)
                    placed.add(i)
        if len(chosen) >= 2 and sum(pick for *_, pick in chosen[:2]) / 2 > whole + SPLIT_MARGIN:
            for target, rule, params, s, basis, _ in chosen:
                add(target, rule, [c], params, s, basis)

    # 3b. a mandatory target that holds running numbers and that no column of the file clearly fills
    # is generated; the reviewer sets where the numbering starts
    for t in getattr(mapper, "mandatory", []):
        numbering = profiles.get(t, {}).get("sequence")
        if numbering and t not in filled and max((score[(c, t)] for c in src.columns if c not in used), default=0) < GENERATE_BELOW:
            add(t, "sequence", [], {**numbering, "start": 1}, 1.0, GENERATED, "No source column fits: numbered in row order. Set where the numbering starts.")

    # 4. one target per remaining column, best pairs first; decisions already made come before scores
    rest = [c for c in src.columns if c not in used]
    for c in rest:
        s = suggested.loc[c]
        if s.basis in ("approved earlier", "approved for another source system") and s.target not in filled:
            add(s.target, "copy", [c], {}, s.confidence, s.basis)
    rejected = set()
    if len(copies):
        no = copies[(copies.source_system == source_system) & (copies.status == "rejected")]
        rejected = {(by_name.get(_name(c)), t) for c, t in zip(no.source_column, no.target)}
    must, kinds = set(getattr(mapper, "mandatory", [])), getattr(mapper, "datatypes", {})
    pick = dict(score)
    for c in rest:
        alike = {}
        for t in targets:
            if pair[(c, t)]["name"] >= automap.HEADER_SUPPORTS:  # the name has to say something for a tie to mean anything
                alike.setdefault((pair[(c, t)]["name"], kinds.get(t)), []).append(t)
        for group in alike.values():
            best = max(score[(c, t)] for t in group)
            for t in group:
                if len(group) > 1 and t in must:
                    pick[(c, t)] = best + 0.001 * score[(c, t)]  # ahead of its optional lookalikes; the vote still orders mandatory ones
    for (c, t), r in pair.items():
        if r["name"] >= NAME_FIRST:
            pick[(c, t)] += 1  # RMRKS for REMARKS goes ahead of a column that only holds similar values
    # Best pair first. The placement worth most in all (an assignment over every pair) was tried: it places
    # two doubtful columns sooner than one sure one, and so moved a right column to its second choice to
    # make room for a column that has no target (bench.py, ML_NOTES.md).
    cols, free = [c for c in rest if c not in used], [t for t in targets if t not in filled]
    for c, t in sorted(((c, t) for c in cols for t in free if (c, t) not in rejected and score[(c, t)] >= PLACE_FROM), key=lambda x: -pick[x]):
        if c not in used and t not in filled:
            add(t, "copy", [c], {}, score[(c, t)], _basis(pair[(c, t)]))

    # 4b. two columns copied to targets that keep an order, and holding it the other way round, change
    # places: of two dates, the values cannot say which is the signing date; that it comes first can.
    copied = {a["target"]: a for a in out if a["rule"] == "copy" and a["basis"] in ("model", *automap.ONE_SIDED)}
    for (first, second), kept in getattr(mapper, "orders", {}).items():
        a, b = copied.get(first), copied.get(second)
        if a and b:
            seen = before(*(_measure(src[x["sources"][0]], profiles.get(x["target"])) for x in (a, b)))
            if seen is not None and abs(seen - kept) >= ORDER_KEPT:
                ca, cb = a["sources"][0], b["sources"][0]
                for x, c in ((a, cb), (b, ca)):
                    x.update(sources=[c], confidence=round(score[(c, x["target"])], 3), basis=_basis(pair[(c, x["target"])]))

    # 4c. lookalikes told apart by where their values lie (SPREAD = "column") or by how they stand to each
    # other in a row (SPREAD = "rows"). Only among columns whose name says nothing, and only between targets
    # of one kind (dates, or numbers): the score has said what kind a column is, and cannot say which.
    spreads = getattr(mapper, "spreads", {}) if SPREAD else {}
    if spreads:
        unnamed = [c for c in rest if max(pair[(c, t)]["name"] for t in targets) < automap.HEADER_SUPPORTS]
        held = {a["sources"][0]: a for a in out if a["rule"] == "copy" and a["basis"] in ("model", *automap.ONE_SIDED) and a["sources"][0] in unnamed}
        mine_now, dated = {a["target"] for a in held.values()}, set()
        for date in [kind == "date" for kind in SPREAD_KINDS]:
            mine = [t for t in spreads if (profiles[t].get("date", 0) >= 0.9) == date and (t not in filled or t in mine_now)]
            if len(mine) < 2:
                continue
            lie = {c: spread(src[c], profiles[mine[0]]) for c in unnamed if c not in dated and (c in held or c not in used)}
            lie = {c: q for c, q in lie.items() if q and (c not in held or held[c]["target"] in mine)}
            dated |= set(lie) if date else set()
            chosen, alike = {}, {}
            if SPREAD == "column":  # the pairs are taken best first by score and likeness together
                alike = {(c, t): spread_alike(q, spreads[t]) for c, q in lie.items() for t in mine if (c, t) not in rejected}
                taken = set()
                for c, t in sorted((x for x in alike if score[x] >= PLACE_FROM or alike[x] >= SPREAD_FROM), key=lambda x: -(score[x] + alike[x])):
                    if c not in chosen and t not in taken:
                        chosen[c] = t
                        taken.add(t)
            elif len(lie) > 1 and math.perm(max(len(lie), len(mine)), min(len(lie), len(mine))) <= BESIDE_WAYS:
                # every way of giving the columns their targets, and the one where score and standing together are most
                kind = "date" if date else "number"
                source, target = beside({c: _measure(src[c], profiles[mine[0]]) for c in lie}), getattr(mapper, "beside", {}).get(kind)
                cs, best = list(lie), (-1.0, {}, {})
                ways = (zip(cs, ts) for ts in itertools.permutations(mine, len(cs))) if len(cs) <= len(mine) else (zip(xs, mine) for xs in itertools.permutations(cs, len(mine)))
                for way in ways if target else ():
                    assign = dict(way)
                    if any(x in rejected for x in assign.items()):
                        continue
                    how = stands(assign, source, target)
                    total = sum(score[x] + how[x[0]][0] for x in assign.items())
                    if total > best[0]:
                        best = (total, assign, how)
                for c, t in best[1].items():
                    standing, said = best[2][c]
                    if score[(c, t)] >= PLACE_FROM or (said and standing >= SPREAD_FROM):
                        chosen[c], alike[(c, t)] = t, standing
            for c in lie:
                was = held.get(c)
                if was and chosen.get(c) != was["target"]:
                    out.remove(was)
                    del filled[was["target"]]
                    used.discard(c)
            for c, t in chosen.items():
                if t not in filled:
                    add(t, "copy", [c], {}, *((score[(c, t)], _basis(pair[(c, t)])) if score[(c, t)] >= PLACE_FROM else (alike[(c, t)], SPREAD_BASIS)))

    # 5. reformat where the source writes the same thing differently
    coded = getattr(mapper, "code_of", {})
    for a in out:
        if a["rule"] == "copy":
            c = a["sources"][0]
            change = _reformat(raw[c], profiles.get(a["target"]), a["target"] in coded, styles[c])
            if change:
                a["rule"], a["params"], a["note"] = change

    for a in out:
        a.update(describe(a, raw))
    order = {t: i for i, t in enumerate(targets)}
    out.sort(key=lambda a: order[a["target"]])
    # the best few of each target also say what their score was made of: the share of values voting for it,
    # how alike the names are, how much of the column is labels of its code list, and the two logical-name terms
    why = lambda c, t: {k: None if pd.isna(pair[(c, t)][k]) else round(float(pair[(c, t)][k]), 2) for k in ("votes", "name", "labels", "field", "table", "meaning") if k in pair[(c, t)]}
    ranking = {t: [{"source": c, "score": round(score[(c, t)], 3), **(why(c, t) if i < WHY else {})}
                   for i, c in enumerate(sorted(src.columns, key=lambda c: -score[(c, t)]))] for t in targets}
    return {"assignments": out, "unfilled": [t for t in targets if t not in filled],
            "mandatory_unfilled": [t for t in getattr(mapper, "mandatory", []) if t not in filled],
            "unused": [c for c in src.columns if c not in used], "ranking": ranking}
