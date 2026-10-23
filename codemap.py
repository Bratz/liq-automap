"""Code-value mapping: which target code does a source value mean?

A target code list is {code value: description}, e.g. d_LoanStatus = {"4": "Active", "5": "Repaid"}.
A source column holds its own labels ("ACTIVE") or its own numbers ("10"). Labels are matched to the
descriptions; a number carries no meaning, so it only gets a suggestion from a crosswalk someone
approved earlier, or a low-confidence one when it happens to be a valid target code.
No trained model: a coded column has a handful of values, and every suggestion here can be explained.
"""
import re
from collections import Counter
from difflib import SequenceMatcher

import names

MIN_SCORE = 0.7       # below this a label gets no suggestion (0.6 let LIVE match Active by letters alone)
BY_MEANING = 0.6      # the confidence shown for a code offered by meaning alone: below a match by spelling, never "High"
MAX_DISTINCT = 50     # a column with more distinct values than this is not treated as a coded column
_SMALL_WORDS = {"and", "of", "the", "at", "no", "to"}


def norm(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def label_score(value, description):
    """How well a source label fits a target description, 0..1."""
    v, d = norm(value), norm(description)
    if not v:
        return 0.0
    if v == d:
        return 1.0                                            # ACTIVE = Active, WRITTENOFF = Written Off
    tokens = [t for t in re.split(r"[^a-z0-9]+", description.lower()) if t]
    if v in tokens:
        return 0.95                                           # USD in "USD - US Dollar"
    if len(v) > 1 and v == "".join(t[0] for t in tokens if t not in _SMALL_WORDS):
        return 0.85                                           # RCF = Revolving Credit Facility
    score = max(SequenceMatcher(None, v, t).ratio() for t in tokens + [d])
    if any(t.startswith(v) for t in tokens):
        score = max(score, 0.8 if len(v) > 1 else 0.7)        # FIN -> Financial..., Y -> Yes
    return score


_prepared = {}  # id of a code list -> (the list, its size, [(code, normalised, words, initials)]): read once per list
_known = {}     # (value, id of the code list) -> (the list, its size, its answer): asked again on every pass of the planner
MAX_KNOWN = 200_000


def _labels(code_list):
    """[(code, normalised description, its words, their initials)] of a code list, made once per list."""
    got = _prepared.get(id(code_list))
    if got is not None and got[0] is code_list and got[1] == len(code_list):
        return got[2]
    out = []
    for code, desc in code_list.items():
        tokens = [t for t in re.split(r"[^a-z0-9]+", str(desc).lower()) if t]
        d = norm(desc)
        out.append((code, d, tokens, "".join(t[0] for t in tokens if t not in _SMALL_WORDS), [(t, Counter(t)) for t in tokens + [d]]))
    _prepared[id(code_list)] = (code_list, len(code_list), out)  # the list is held, so its id cannot be another list's
    return out


def _fits(v, letters, d, tokens, initials, counted):
    """label_score(value, description) where it is MIN_SCORE or more; something below MIN_SCORE where it is not.
    A word, or the whole description, is compared letter by letter (SequenceMatcher) only when the cheap upper bounds
    of that comparison reach MIN_SCORE: a list of 3,312 professions is mostly passed over without it."""
    if v == d:
        return 1.0
    if v in tokens:
        return 0.95
    if len(v) > 1 and v == initials:
        return 0.85
    score = 0.0
    for t, has in counted:
        if 2 * min(len(v), len(t)) / (len(v) + len(t)) < MIN_SCORE:  # the ratio cannot be more than this
            continue
        if 2 * sum((letters & has).values()) / (len(v) + len(t)) < MIN_SCORE:  # nor more than the letters they share
            continue                                                 # (SequenceMatcher.quick_ratio, from counts made once)
        score = max(score, SequenceMatcher(None, v, t).ratio())
    if any(t.startswith(v) for t in tokens):
        score = max(score, 0.8 if len(v) > 1 else 0.7)
    return score


def best_label(value, code_list):
    """(code value, score) of the description this label fits best; (None, score) if nothing fits
    well enough or two codes fit equally. The same answer as scoring every description with label_score, where it
    matters: a score under MIN_SCORE is not worked out exactly, and is never used. Kept per value and code list."""
    key = (value, id(code_list))
    got = _known.get(key)
    if got is not None and got[0] is code_list and got[1] == len(code_list):
        return got[2]
    v = norm(value)
    letters = Counter(v)
    scored = sorted(((_fits(v, letters, d, tokens, initials, counted), code) for code, d, tokens, initials, counted in _labels(code_list)), reverse=True) if v else []
    if not scored or scored[0][0] < MIN_SCORE or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        answer = None, scored[0][0] if scored else 0.0
    else:
        answer = scored[0][1], scored[0][0]
    if len(_known) > MAX_KNOWN:
        _known.clear()
    _known[key] = (code_list, len(code_list), answer)
    return answer


def coverage(values, code_list):
    """Share of a column's values that are labels of this code list: evidence that the column
    belongs to a target using it. Numbers never count: 1, 2, 3 are valid codes of every list."""
    counts = Counter(str(v).strip() for v in values)
    if not counts or len(counts) > MAX_DISTINCT:
        return 0.0
    hit = sum(n for v, n in counts.items() if not norm(v).isdigit() and best_label(v, code_list)[0] is not None)
    return hit / sum(counts.values())


def fold(value):
    """What makes two source values the same value: case and surrounding spaces do not."""
    return str(value).strip().casefold()


def suggest_values(values, code_list, approved=None):
    """One row per distinct source value, most frequent first:
    {source_value, count, target_value, confidence, basis}. approved: {norm(source value): code}
    from crosswalks an admin approved for this source system and code list."""
    approved = approved or {}
    rows = []
    spelt = Counter(str(v).strip() for v in values)
    total = Counter()
    for value, count in spelt.items():
        total[fold(value)] += count
    shown = {}  # per value, its most frequent spelling
    for value, _ in spelt.most_common():
        shown.setdefault(fold(value), value)
    for key, count in total.most_common():
        value = shown[key]
        if norm(value) in approved and approved[norm(value)] in code_list:
            target, conf, basis = approved[norm(value)], 1.0, "approved earlier"
        else:
            target, conf = (None, 0.0) if norm(value).isdigit() else best_label(value, code_list)
            if target is not None:
                basis = "matches the description"
            elif value in code_list:
                # ponytail: the same number may mean something else in the source; flagged for a person
                target, conf, basis = value, 0.5, "same number as a target code"
            else:
                conf, basis = 0.0, "no suggestion"
        rows.append({"source_value": value, "count": count, "target_value": target,
                     "confidence": round(conf, 2), "basis": basis})
    # what spelling could not place is asked of the embedding model: a label that means what a description says
    left = [r for r in rows if r["target_value"] is None and not norm(r["source_value"]).isdigit()]
    codes = list(code_list)
    for r, i in zip(left, names.nearest([r["source_value"] for r in left], [code_list[c] for c in codes]) if left else ()):
        if i is not None:
            r.update(target_value=codes[i], confidence=BY_MEANING, basis="means the same as the description")
    return rows


def demo():
    status = {"2": "Pending", "4": "Active", "5": "Repaid", "7": "Defaulted", "9": "Written Off"}
    facility = {"10": "Revolving Credit Facility", "20": "Term Loan A", "21": "Term Loan B", "40": "Bridge Loan"}
    assert best_label("ACTIVE", status) == ("4", 1.0) and best_label("written-off", status)[0] == "9"
    assert best_label("RCF", facility)[0] == "10" and best_label("TLB", facility)[0] == "21" and best_label("BRDG", facility)[0] == "40"
    assert best_label("USD", {"840": "USD - US Dollar", "978": "EUR - Euro"})[0] == "840"
    assert best_label("Y", {"1": "Yes", "0": "No"})[0] == "1" and best_label("zzz", status)[0] is None
    assert best_label("T", {"1": "Term", "2": "Trade"})[0] is None                     # a tie is not a suggestion
    # the shortcut gives what scoring every description gives, wherever a code is suggested or a tie refused
    words = ["Active", "Repaid", "Term Loan", "Revolving Credit", "USD - US Dollar", "Bridge Loan B", "Written Off Assets"]
    lists = [{str(i): w for i, w in enumerate(words)}, status, facility]
    for code_list in lists:
        for value in ["ACT", "REPAY", "TL", "RCF", "usd", "bridge", "WRITTEN", "loan", "Y", "credit facility", "ACTIVE", "zz", "Assets"]:
            full = sorted(((label_score(value, d), c) for c, d in code_list.items()), reverse=True)
            want = (None if full[0][0] < MIN_SCORE or (len(full) > 1 and full[1][0] == full[0][0]) else full[0][1])
            assert best_label(value, code_list)[0] == want, (value, code_list)
            if want is not None:
                assert best_label(value, code_list)[1] == full[0][0]

    got = {r["source_value"]: r for r in suggest_values(["ACTIVE"] * 3 + ["10", "4", "LIVE"], status, {"10": "4"})}
    assert got["ACTIVE"]["target_value"] == "4" and got["ACTIVE"]["count"] == 3
    assert got["10"]["basis"] == "approved earlier" and got["10"]["target_value"] == "4"   # a number needs a crosswalk
    assert got["4"]["basis"] == "same number as a target code" and got["4"]["confidence"] == 0.5
    assert got["LIVE"]["target_value"] is None

    assert coverage(["ACTIVE", "REPAID", "active", "PENDING"], status) == 1.0
    assert coverage(["4", "5", "4"], status) == 0.0 and coverage([f"x{i}" for i in range(60)], status) == 0.0
    print("ok")


if __name__ == "__main__":
    demo()
