"""A rule from an instruction written in words ("Issue date from ISSUE_DATE", "Document level type
is always 41"), by a language model running on the same machine (llama.cpp's server).

The model's answer is held to the rule catalogue by a JSON schema, so it can only name a target
column of the table, a rule, source columns of the file and that rule's parameters. What the app
can read from the data it reads itself: the date format, number style and delimiter of the source,
and how the target writes dates. An answer is a suggestion for the reviewer, never approved by itself.

The prompt is short on purpose and carries no worked examples: the rules in a few lines, then the
table and the file. With examples, Qwen2.5-Coder 7B (Q4_K_M) got 23 of 26 instructions for
IDS_GBP_BP_DOCUMNT right; smaller models were not good enough (1.5B: 16 of 35 rules against 31).
`tidy` is what stands between a wrong answer and the reviewer.

  LIQ_LLM_URL      where the model server listens (http://liq-llm:8080); unset = the feature is off
  LIQ_LLM_DOMAIN   one sentence saying what the data is about, put first in the prompt; unset = none
"""
import json
import os
import re
import urllib.request
from pathlib import Path

import planner
import rules

LLM_URL = os.environ.get("LIQ_LLM_URL", "").rstrip("/")
TIMEOUT = 900       # seconds for one answer: the first one for a table reads the whole prompt (minutes on a few cores)
SPEC_CHARS = 12000  # ponytail: the whole specification goes into the prompt; search it (bge-small + pgvector) once one outgrows this
SAMPLES = 4         # values shown per source column
DETECTED = {"date": ("format", "to"), "number": ("style",), "split_part": ("delimiter",)}  # read from the data, not asked of the model
INT, STR = {"type": "integer"}, {"type": "string"}
PARAMS = {"lpad": {"width": INT, "fill": STR}, "split_part": {"index": INT}, "substring": {"start": INT, "length": INT},
          "join": {"separator": STR}, "constant": {"value": STR}, "sequence": {"prefix": STR, "width": INT, "start": INT}}
UNSUPPORTED = "unsupported"
CONDITION = re.compile(r"\b(if|when|unless|otherwise|else)\b", re.I)  # an instruction with one of these is not a constant

DOMAIN = os.environ.get("LIQ_LLM_DOMAIN", "").strip()  # "The source and target are banking systems: ..."; with it the model got 44 of 50 instructions right against 42
SYSTEM = """Turn the instruction into one rule for a data migration. Answer in JSON: {"target", "rule", "sources", "params"}.
target: the target column the instruction is about.
Rules, with their params:
copy, trim, upper, lower
lpad: width, fill
first_word, last_word, middle_words
split_part: index (from 1)
substring: start (from 1), length
join: separator; several sources
date, number: no params
constant: value; no sources
sequence: prefix, width, start; no sources
unsupported: a condition, a calculation, a choice between columns or a lookup; no sources, no params"""


def specification(table, folders):
    """The table's specification as text: <table>.txt beside its data, in the first folder that has one."""
    for folder in folders:
        path = Path(folder) / f"{table}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")[:SPEC_CHARS]
    return ""


def _values(rows, column):
    """The column's values that hold something, as text."""
    return [v for v in rows[column].dropna().astype(str) if v.strip()]


def _ask(targets, columns, line):
    return ("Target table columns:\n" + targets + "\nSource columns and sample values:\n"
            + "\n".join(f"- {c}: {json.dumps(v)}" for c, v in columns.items()) + f"\nInstruction: {line}")


def messages(mapper, table, rows, spec, line):
    """The conversation for one instruction. Everything but the instruction is the same for a table
    and a file, so the model server reads it once and reuses it for the next line."""
    targets = "\n".join(f"- {t.split('.', 1)[1]} {mapper.datatypes.get(t, '')}".rstrip() for t in mapper.targets)
    if spec:
        targets += "\nSpecification of the target table:\n" + spec
    columns = {c: _values(rows, c)[:SAMPLES] for c in rows.columns}
    return [{"role": "system", "content": f"{DOMAIN}\n{SYSTEM}".strip()}, {"role": "user", "content": _ask(targets, columns, line)}]


def schema(targets, columns):
    """One object per rule: the target, the rule's name, as many source columns as it reads, exactly its parameters."""
    options = []
    for rule in [*rules.RULES, UNSUPPORTED]:
        n = rules.RULES.get(rule, ("", 0))[1]
        sources = {"type": "array", "items": {"enum": columns}, "minItems": 2 if n is None else n, **({} if n is None else {"maxItems": n})}
        p = PARAMS.get(rule, {})
        options.append({"type": "object", "additionalProperties": False, "required": ["target", "rule", "sources", "params"],
                        "properties": {"target": {"enum": targets}, "rule": {"const": rule}, "sources": sources,
                                       "params": {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}}})
    return {"anyOf": options}


def chat(messages, schema=None, max_tokens=160):
    """The model server's answer as text. schema: what the answer is held to."""
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True}
    if schema:
        body["response_format"] = {"type": "json_object", "schema": schema}
    request = urllib.request.Request(LLM_URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def tidy(answer, line, rows, table, profile=None, coded=False):
    """The model's answer as an assignment the app can run, or None for "unsupported". Raises ValueError
    with a sentence for the reviewer when the answer cannot be used. profile: what planner.profile
    found in the target's own data (how it writes dates, its length, its case); coded: it has a code list."""
    rule, sources, params = answer["rule"], list(answer["sources"]), dict(answer["params"])
    date_format = (profile or {}).get("date_format") or planner.ISO
    if rule == UNSUPPORTED:
        return None
    if rule == "constant":
        value = str(params.get("value", "")).strip()
        if CONDITION.search(line):  # "3 when expired, otherwise 7" came back as the constant 3: wrong, and it runs without error
            return None
        if value in rows.columns:  # the model sometimes writes the column's name as the constant
            rule, sources, params = "copy", [value], {}
        elif not value or value.lower() not in line.lower():  # the schema guarantees a string, not a sensible one: "}}}" was seen for "always 7"
            raise ValueError("the value to write could not be read from the instruction")
        else:
            params = {"value": value}
    values = _values(rows, sources[0]) if sources else []
    if rule == "date":
        found = rules.detect_date_format(values)
        if not found:
            raise ValueError(f"{sources[0]} does not hold dates in a format the rules know")
        params = {"format": found[0], **planner._to(date_format)}
    elif rule == "number":
        style = rules.detect_number_style(values)
        params = {"style": style} if style else {}
    elif rule == "split_part":
        found = rules.detect_delimiter(values)
        if not found:
            raise ValueError(f"no delimiter splits the values of {sources[0]} the same way")
        params = {"delimiter": found[0], "index": int(params.get("index", 1))}
    if rule == "copy":  # as for the planner's own copies: dates, numbers, padding and case as the target writes them
        change = planner._reformat(rows[sources[0]], profile, coded, planner._style(rows[sources[0]], date_format))
        if change:
            rule, params = change[0], change[1]
    return {"target": f"{table}.{answer['target']}", "rule": rule, "sources": sources, "params": params}


def rule_for(mapper, table, rows, spec, line):
    """One instruction -> {"line", "status": "ok" | "unsupported" | "failed", "assignment"?, "message"?}."""
    targets = [t.split(".", 1)[1] for t in mapper.targets]
    try:
        # strict=False: the model has put a raw control character inside a string
        answer = json.loads(chat(messages(mapper, table, rows, spec, line), schema(targets, list(rows.columns))), strict=False)
        target = f"{table}.{answer['target']}"
        assignment = tidy(answer, line, rows, table, getattr(mapper, "profiles", {}).get(target), target in getattr(mapper, "code_of", {}))
    except ValueError as e:
        return {"line": line, "status": "failed", "message": str(e)}
    except OSError as e:  # the model server is down, still loading, or timed out
        return {"line": line, "status": "failed", "message": f"the model did not answer ({e})"}
    if assignment is None:
        return {"line": line, "status": UNSUPPORTED, "target": target, "message": "none of the rules can do this"}
    return {"line": line, "status": "ok", "assignment": assignment}


def demo():
    import pandas as pd
    rows = pd.DataFrame({"ISSUE_DATE": ["14-Jul-2014", "05-Sep-2014"], "ACCOUNT_REF": ["4616-68236", "3374-20780"], "AMT": ["1.234,56", "99,10"]}, dtype=str)
    dates = {"date": 1.0, "date_format": "YYYYMMDD"}  # the target holds dates, written like this
    go = lambda rule, sources, params, line="x": tidy({"target": "T1", "rule": rule, "sources": sources, "params": params}, line, rows, "TAB", dates)
    assert go("copy", ["ISSUE_DATE"], {})["rule"] == "date" and go("copy", ["ISSUE_DATE"], {}) == go("date", ["ISSUE_DATE"], {})   # a copied date is written the target's way
    assert go("constant", [], {"value": "3"}, "Status is 3 when expired, otherwise 7.") is None                                    # a condition is not a constant
    assert go("date", ["ISSUE_DATE"], {}) == {"target": "TAB.T1", "rule": "date", "sources": ["ISSUE_DATE"], "params": {"format": "DD-Mon-YYYY", "to": "YYYYMMDD"}}
    assert go("split_part", ["ACCOUNT_REF"], {"index": 2})["params"] == {"delimiter": "-", "index": 2}
    assert go("number", ["AMT"], {})["params"] == {"style": "1.234,56"}
    assert go("constant", [], {"value": "ACCOUNT_REF"}) == {"target": "TAB.T1", "rule": "copy", "sources": ["ACCOUNT_REF"], "params": {}}   # a column's name is a copy
    assert go("constant", [], {"value": "7"}, "Status is always 7.")["params"] == {"value": "7"}
    assert go(UNSUPPORTED, [], {}) is None
    for bad in (("constant", [], {"value": "}}}"}, "Status is always 7."), ("date", ["ACCOUNT_REF"], {}, "x")):
        try:
            go(*bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    options = schema(["T1"], ["A", "B"])["anyOf"]
    assert len(options) == len(rules.RULES) + 1 and all(set(o["properties"]["params"]["properties"]) <= set(rules.RULES.get(o["properties"]["rule"]["const"], ("", 0, []))[2]) for o in options)
    print("ok")


if __name__ == "__main__":
    demo()
