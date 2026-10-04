"""Mine the glossary (short form -> full words) from data dictionaries that give both the technical
and the logical name of a column, and write glossary.csv.

  python glossary.py     reads the `name` column of every targets/*/datatypes.csv and every
                         dictionaries/*.csv (columns: column,name), rewrites the mined rows of
                         glossary.csv and keeps the rows added by hand (origin "manual")

Two kinds of entry are mined from a pair such as DCMNT_PRPS / "Document purpose":
  mined  the token abbreviates, or sounds like, a word of the logical name (dcmnt = document), or
         is the initials of consecutive words (ou = operational unit);
  guess  what is left over on both sides, paired in order, when the same number of tokens and
         words remain (OLD_BP_NUM_REF / "Old reference customer no" leaves bp = customer). A guess
         can be wrong; an abbreviation found anywhere for the same token wins over it.
"""
import collections
from pathlib import Path

import pandas as pd

from automap import GLOSSARY_FILE, _abbrev, _name, _sound, glossary_file


def mine(pairs):
    """{short: (full, origin)} from (technical name, logical name) pairs; origin is "mined" or "guess"."""
    sure, guessed = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for technical, logical in pairs:
        tokens, words = _name(technical).split(), _name(logical).split()
        used, left = set(), []
        for t in tokens:
            if t in words:
                used.add(t)
                continue
            best = max(words, key=lambda w: _abbrev(t, w), default="")
            alike = next((w for w in words if _sound(t) and _sound(t) == _sound(w)), "")
            initials = next((" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 2, len(words) + 1)
                             if "".join(w[0] for w in words[i:j]) == t), "")
            full = best if best and _abbrev(t, best) else alike or initials
            if full:
                sure[t][full] += 1
                used.update(full.split())
            else:
                left.append(t)
        spare = [w for w in words if w not in used]
        if left and len(left) == len(spare):
            for t, w in zip(left, spare):
                guessed[t][w] += 1
    out = {t: (votes.most_common(1)[0][0], "guess") for t, votes in guessed.items()}
    out.update({t: (votes.most_common(1)[0][0], "mined") for t, votes in sure.items()})
    return out


def dictionaries():
    """(technical, logical) pairs from every data dictionary in the repository."""
    pairs = []
    for path in [*sorted(Path("targets").glob("*/datatypes.csv")), *sorted(Path("dictionaries").glob("*.csv"))]:
        d = pd.read_csv(path, dtype=str).fillna("")
        if "name" in d and "column" in d:
            pairs += [(c, n) for c, n in zip(d["column"], d["name"]) if n.strip()]
    return pairs


def demo():
    got = mine([("DCMNT_PRPS", "Document purpose"), ("DOC_STAT", "Document Status"), ("NXT_REVIEW_DT", "Next Review Date"),
                ("OU_ID", "Operational Unit"), ("OLD_BP_NUM_REF", "Old reference customer no"), ("VRSN_NUM", "Version Number")])
    assert got["dcmnt"] == got["doc"] == ("document", "mined") and got["prps"] == ("purpose", "mined")
    assert got["nxt"] == ("next", "mined") and got["dt"] == ("date", "mined") and got["ou"] == ("operational unit", "mined")
    assert got["bp"] == ("customer", "guess")                      # left over, paired in order with what was left of the name
    assert got["num"] == ("number", "mined")                       # the abbreviation (Version Number) beats the leftover guess (no)
    assert "id" not in got and "old" not in got                    # nothing to pair it with; a word that is already whole
    print("ok")


if __name__ == "__main__":
    demo()
    kept = {s: (f, o) for s, (f, o) in glossary_file().items() if o == "manual"}
    entries = {**mine(dictionaries()), **kept}
    pd.DataFrame([(s, f, o) for s, (f, o) in sorted(entries.items())], columns=["short", "full", "origin"]).to_csv(GLOSSARY_FILE, index=False)
    count = collections.Counter(o for _, o in entries.values())
    print(f"wrote {GLOSSARY_FILE.name}: {count['mined']} mined, {count['guess']} guessed, {count['manual']} kept from hand edits")
