"""A rule from an instruction written in words ("Issue date from ISSUE_DATE", "Document level type
is always 41"), by a language model running on the same machine (llama.cpp's server).

The model's answer is held to the rule catalogue by a JSON schema, so it can only name a target
column of the table, a rule, source columns of the file and that rule's parameters. What the app
can read from the data it reads itself: the date format, number style and delimiter of the source,
and how the target writes dates. An answer is a suggestion for the reviewer, never approved by itself.

Measured with Qwen2.5-Coder 7B (Q4_K_M) on 26 instructions for IDS_GBP_BP_DOCUMNT: every target
right, 21 whole answers right. Smaller models were not good enough (1.5B: 16 of 35 rules against
31). The misses that were left are what `tidy` and the copy example below are for.

  LIQ_LLM_URL   where the model server listens (http://liq-llm:8080); unset = the feature is off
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

SYSTEM = """You turn one instruction into one transformation rule for a data migration. Answer with JSON only: {"target": ..., "rule": ..., "sources": [...], "params": {...}}.
target: the target column the instruction is about, chosen from the target table columns.
Rules:
- copy: the value unchanged. trim: remove surrounding spaces. upper / lower: change case.
- lpad: pad on the left. params: width (total length), fill (one character).
- first_word / last_word / middle_words: a part of a name written as words.
- split_part: one piece of a delimited value. params: index (1 = first piece).
- substring: by position. params: start (1 = first character), length (number of characters).
- join: several source columns into one. params: separator. sources: the columns, in order.
- date: rewrite a date. number: make a number plain (1234.56). No params: formats are detected from the data.
- constant: the same value on every row. params: value. sources: [].
- sequence: a running number. params: prefix, width (digits), start. sources: [].
- unsupported: none of the rules can do it (conditions, arithmetic, comparing columns, lookups in other tables). sources: [], params: {}.
Use only the listed source columns."""

# Worked examples: (instruction, source columns, target, rule, sources, params). Without them the model
# refused one out-of-catalogue instruction in four; without the copy example it refused plain copies.
SHOTS = [
    ("The legal name comes from the customer name.", {"CUST_NM": ["Asha Rao", "Li Wei", "Omar Aziz", "Jo Kim"], "SEGMENT": ["RET", "SME", "RET", "CORP"]}, "LEGAL_NAME VARCHAR2(60)", "copy", ["CUST_NM"], {}),
    ("Family name only.", {"CONTACT": ["Priya Nair", "Tom Becker", "Ana Lima", "Ken Ito"]}, "FAMILY_NAME VARCHAR2(30)", "last_word", ["CONTACT"], {}),
    ("The serial is the last of the three slash-separated pieces.", {"CODE": ["LN/2021/0045", "DP/2020/0102", "LN/2019/0007", "FX/2022/0311"]}, "SERIAL CHAR(4)", "split_part", ["CODE"], {"index": 3}),
    ("First two characters of the IBAN.", {"IBAN": ["GB29NWBK60161331926819", "DE89370400440532013000", "FR1420041010050500013M02606", "GB82WEST12345698765432"]}, "IBAN_COUNTRY CHAR(2)", "substring", ["IBAN"], {"start": 1, "length": 2}),
    ("Opening date.", {"OPEN_DT": ["03/28/2018", "11/02/2019", "07/15/2020", "12/30/2021"]}, "OPEN_DATE DATE", "date", ["OPEN_DT"], {}),
    ("The fee as a plain number.", {"FEE": ["2.500,00", "310,75", "1.020,10", "95,00"]}, "FEE_AMT NUMBER(12,2)", "number", ["FEE"], {}),
    ("House number and street in one field.", {"HOUSE_NO": ["12", "7B", "301", "4"], "STREET": ["King St", "Rue Cler", "MG Road", "Elm Ave"], "CITY": ["Leeds", "Paris", "Pune", "Austin"]}, "ADDRESS_LINE VARCHAR2(80)", "join", ["HOUSE_NO", "STREET"], {"separator": " "}),
    ("The channel is always 3.", {"CUST_NM": ["Asha Rao", "Li Wei", "Omar Aziz", "Jo Kim"]}, "CHANNEL NUMBER(2)", "constant", [], {"value": "3"}),
    ("Age in years from the date of birth.", {"DOB": ["1980-02-11", "1975-10-30", "1992-06-05", "1968-12-24"]}, "AGE NUMBER(3)", UNSUPPORTED, [], {}),
    ("Use the mobile number, or the landline when the mobile is blank.", {"MOBILE": ["07700900123", "", "07700900456", ""], "LANDLINE": ["", "02079460958", "01134960000", "01614960111"]}, "PHONE VARCHAR2(20)", UNSUPPORTED, [], {}),
]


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
    out = [{"role": "system", "content": SYSTEM}]
    for ask, columns, target, rule, sources, params in SHOTS:
        others = f"- {target}\n- CREATED_BY VARCHAR2(30)\n- BRANCH_NAME VARCHAR2(60)"
        answer = {"target": target.split()[0], "rule": rule, "sources": sources, "params": params}
        out += [{"role": "user", "content": _ask(others, columns, ask)}, {"role": "assistant", "content": json.dumps(answer)}]
    targets = "\n".join(f"- {t.split('.', 1)[1]} {mapper.datatypes.get(t, '')}".rstrip() for t in mapper.targets)
    if spec:
        targets += "\nSpecification of the target table:\n" + spec
    columns = {c: _values(rows, c)[:SAMPLES] for c in rows.columns}
    return out + [{"role": "user", "content": _ask(targets, columns, line)}]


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
