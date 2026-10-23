"""The hand-set weights and thresholds, out of the code: weights.json holds them with their defaults, an admin's
sets are kept in the database (db.py, weight_sets), and the set in force is put into the modules that use them.

A key is module.CONSTANT (names.W_FIELD); page.HIGH and page.MEDIUM are the page's confidence bands, served to it.
These numbers are not learned: the learned weights (the value models) are saved with each training.

  python weights.py     self-check: weights.json says what the code says
"""
import importlib
import json
from pathlib import Path

FILE = Path(__file__).with_name("weights.json")
PAGE = {}  # page.HIGH, page.MEDIUM: what the page is told


def specs():
    """{key: {"group", "value", "min", "max", "what"}} as weights.json has them."""
    return json.loads(FILE.read_text(encoding="utf-8"))["weights"]


def defaults():
    return {k: s["value"] for k, s in specs().items()}


def check(values):
    """The values of a set, refused with a sentence (ValueError) unless every key is known and every value a number
    within its bounds. Keys left out keep their default."""
    known = specs()
    unknown = [k for k in values if k not in known]
    if unknown:
        raise ValueError(f"not a weight: {', '.join(unknown[:5])}")
    out = {}
    for k, v in values.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{k} must be a number")
        if not known[k]["min"] <= v <= known[k]["max"]:
            raise ValueError(f"{k} must be between {known[k]['min']} and {known[k]['max']}")
        out[k] = float(v)
    if out.get("page.MEDIUM", PAGE.get("page.MEDIUM", 0.6)) > out.get("page.HIGH", PAGE.get("page.HIGH", 0.8)):
        raise ValueError("page.MEDIUM must not be above page.HIGH")
    return out


def apply(values):
    """Put a set into the modules (every key; those not given take their default). Answers kept under the old values
    are dropped: the best code label of a value depends on codemap.MIN_SCORE."""
    full = {**defaults(), **values}
    for key, v in full.items():
        module, attr = key.split(".", 1)
        if module == "page":
            PAGE[key] = v
            continue
        setattr(importlib.import_module(module), attr, v)
        if key == "automap.SOUNDS_ALIKE":  # copied by the planner when it is loaded
            importlib.import_module("planner").NAME_FIRST = v
    codemap = importlib.import_module("codemap")
    codemap._known.clear()
    return full


def current():
    """{key: the value in use}."""
    out = {}
    for key in specs():
        module, attr = key.split(".", 1)
        out[key] = PAGE.get(key) if module == "page" else getattr(importlib.import_module(module), attr)
    return out


def demo():
    import planner
    # weights.json says what the code says: a constant changed in one place and not the other is caught here
    code = current() | {k: v for k, v in defaults().items() if k.startswith("page.")}
    assert code == defaults(), {k: (code[k], v) for k, v in defaults().items() if code[k] != v}
    try:
        apply({"names.W_FIELD": 0.5, "automap.SOUNDS_ALIKE": 0.8})
        assert current()["names.W_FIELD"] == 0.5 and planner.NAME_FIRST == 0.8
    finally:
        apply({})
    assert current() | {k: v for k, v in defaults().items() if k.startswith("page.")} == defaults()
    for bad in ({"names.W_NOPE": 1}, {"names.W_FIELD": 3}, {"planner.PLACE_FROM": "0.3"}, {"page.MEDIUM": 0.9}):
        try:
            check(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert check({"names.W_FIELD": 1}) == {"names.W_FIELD": 1.0}
    print("ok")


if __name__ == "__main__":
    demo()
