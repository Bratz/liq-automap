"""A rule from an instruction written in words ("Issue date from ISSUE_DATE", "Document level type
is always 41"), by a language model running on the same machine (llama.cpp's server).

The model's answer is held to the rule catalogue by a JSON schema, so it can only name a target
column of the table, a rule, source columns of the file and that rule's parameters. What the app
can read from the data it reads itself: the date format, number style and delimiter of the source,
and how the target writes dates. An answer is a suggestion for the reviewer, never approved by itself.

The prompt is short on purpose and carries no worked examples of its own: the rules in a few lines,
then the table and the file. An admin can add up to MAX_EXAMPLES examples for a table (an instruction
and the rule it should give); they are put after the rules. With examples, Qwen2.5-Coder 7B (Q4_K_M) got 23 of 26 instructions for
BP_DOCUMNT right; smaller models were not good enough (1.5B: 16 of 35 rules against 31).
`tidy` is what stands between a wrong answer and the reviewer.

  LIQ_LLM_URL      where the model server listens (http://liq-llm:8080); unset = the feature is off
  LIQ_LLM_DOMAIN   one sentence saying what the data is about, put first in the prompt; unset = none
"""
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

import automap
import names
import planner
import rules
import structure

LLM_URL = os.environ.get("LIQ_LLM_URL", "").rstrip("/")
TIMEOUT = 900       # seconds for one answer: the first one for a table reads the whole prompt (minutes on a few cores)
SPEC_CHARS = 12000  # ponytail: the whole specification goes into the prompt; search it (bge-small + pgvector) once one outgrows this
SAMPLES = 4         # values shown per source column
DETECTED = {"date": ("format", "to"), "number": ("style",), "split_part": ("delimiter",)}  # read from the data, not asked of the model
INT, STR = {"type": "integer"}, {"type": "string"}
PARAMS = {"lpad": {"width": INT, "fill": STR}, "split_part": {"index": INT}, "substring": {"start": INT, "length": INT},
          "join": {"separator": STR}, "constant": {"value": STR}, "sequence": {"prefix": STR, "width": INT, "start": INT},
          "when": {"test": {"enum": list(rules.TESTS)}, "values": STR, "than": STR, "value": STR, "otherwise": STR}}
UNSUPPORTED = "unsupported"
CONDITION = re.compile(r"\b(if|when|unless|otherwise|else)\b", re.I)  # an instruction with one of these is not a constant
# What the model was seen to do with the 58 instructions of bench/instructions.json, and is now refused:
CALCULATION = re.compile(r"\b(plus|minus|times|multiplied|divided|subtract\w*|sum of)\b", re.I)  # "issue date plus one year" came back as a date rule
NUMBERING = re.compile(r"\b(numbered|numbering|running number|digits)\b", re.I)                   # "prefix R, 16 digits, numbered from 1" came back as the constant R
FOLLOWING = [r for r in rules.STEPS if r not in DETECTED]  # the rules the model may put after a rule: those it can fill in itself
MAX_EXAMPLES = 5    # per table: each one lengthens the prompt the model reads for every instruction

DOMAIN = os.environ.get("LIQ_LLM_DOMAIN", "").strip()  # "The source and target are banking systems: ..."; with it the model got 44 of 50 instructions right against 42
SYSTEM = """Turn the instruction into one rule for a data migration. Answer in JSON: {"target", "rule", "sources", "params", "then"}.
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
when: one value or another by a test on the first source. test: in, blank, not_blank, gt, lt, same_as; values: for in, separated by |; than: for gt and lt; value: written when the test holds; otherwise: written when it does not. A second source is the column compared with (same_as), or the column written otherwise
then: up to two more rules applied in turn to what the rule writes, each {"rule", "params"}: trim, upper, lower, lpad, substring, first_word, last_word, middle_words; [] if none
unsupported: a calculation or a lookup; no sources, no params"""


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


def _ask(targets, columns, line, found=""):
    return ("Target table columns:\n" + targets + "\nSource columns and sample values:\n"
            + "\n".join(f"- {c}: {json.dumps(v)}" for c, v in columns.items())
            + (f"\nWhat the specification says of the target columns this may be about:\n{found}" if found else "") + f"\nInstruction: {line}")


WARM = "(none yet)"  # the line sent when a table is opened, so the model server reads the fixed part before anyone types
RETRIEVED = 8        # target columns whose documents go with an instruction


def relevant(mapper, line, k=RETRIEVED):
    """The documents (article_model.document) of the k target columns an instruction is most likely about, one line
    each: those it names first (OLD_BP_NUM, or "old bp reference"), then the most alike by meaning (the embedding
    server), else by words. They go at the end of the prompt, after what stays the same for every instruction of a
    table, so the model server still reads that part once."""
    docs = getattr(mapper, "documents", {})
    if not docs or not line.strip() or line == WARM:
        return ""
    keys = list(docs)
    said = f" {automap._name(line)} "
    named = [t for t in keys if f" {automap._name(t.split('.', 1)[1])} " in said
             or (getattr(mapper, "logical", {}).get(t) and f" {automap._name(mapper.logical[t])} " in said)]
    alike = names.alike([line], [docs[t] for t in keys])
    order = (np.argsort(-alike[0]) if alike is not None
             else np.argsort([-automap.word_similarity(automap._name(line), automap._name(docs[t])) for t in keys], kind="stable"))
    chosen = list(dict.fromkeys([*named, *(keys[i] for i in order)]))[:k]
    return "\n".join(f"- {t.split('.', 1)[1]}: {docs[t]}" for t in chosen)


def check_example(mapper, instruction, answer):
    """An admin's example as it is kept: {"target", "rule", "sources", "params", "then"}. ValueError with a
    sentence when it names a column the table does not have or a rule there is not."""
    targets = [t.split(".", 1)[1] for t in mapper.targets]
    if not str(instruction).strip():
        raise ValueError("an example needs its instruction")
    if not isinstance(answer, dict) or answer.get("target") not in targets:
        raise ValueError(f"the example's target must be a column of the table: one of {', '.join(targets[:8])} ...")
    rule = answer.get("rule")
    if rule != UNSUPPORTED and rule not in rules.RULES:
        raise ValueError(f"the example's rule must be one of {', '.join([*rules.RULES, UNSUPPORTED])}")
    sources, params, then = answer.get("sources") or [], answer.get("params") or {}, answer.get("then") or []
    if not isinstance(sources, list) or not isinstance(params, dict) or set(params) - set(rules.RULES.get(rule, ("", 0, []))[2]):
        raise ValueError(f"the example's params must be among those of {rule}: {', '.join(rules.RULES.get(rule, ('', 0, []))[2]) or 'none'}")
    rules.steps({"then": then})
    return {"target": answer["target"], "rule": rule, "sources": [str(c) for c in sources], "params": params, "then": then}


def messages(mapper, table, rows, spec, line, examples=()):
    """The conversation for one instruction. Everything but the instruction is the same for a table
    and a file, so the model server reads it once and reuses it for the next line.
    examples: [(instruction, answer)] an admin gave for this table."""
    targets = "\n".join(f"- {t.split('.', 1)[1]} {mapper.datatypes.get(t, '')}".rstrip() for t in mapper.targets)
    if spec:
        targets += "\nSpecification of the target table:\n" + spec
    columns = {c: _values(rows, c)[:SAMPLES] for c in rows.columns}
    shown = "".join(f"\nInstruction: {i}\nAnswer: {json.dumps(a)}" for i, a in list(examples)[:MAX_EXAMPLES])
    system = f"{DOMAIN}\n{SYSTEM}".strip() + ("\nExamples for this table:" + shown if shown else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": _ask(targets, columns, line, relevant(mapper, line))}]


def schema(targets, columns):
    """One object per rule: the target, the rule's name, as many source columns as it reads, exactly its parameters."""
    params = lambda rule: {"type": "object", "properties": PARAMS.get(rule, {}), "required": list(PARAMS.get(rule, {})), "additionalProperties": False}
    step = {"anyOf": [{"type": "object", "additionalProperties": False, "required": ["rule", "params"],
                       "properties": {"rule": {"const": r}, "params": params(r)}} for r in FOLLOWING]}
    then = {"type": "array", "items": step, "maxItems": rules.MAX_STEPS}
    options = []
    for rule in [*rules.RULES, UNSUPPORTED]:
        n = rules.RULES.get(rule, ("", 0))[1]
        count = {"minItems": 1, "maxItems": 2} if rule == "when" else {"minItems": 2} if n is None else {"minItems": n, "maxItems": n}
        options.append({"type": "object", "additionalProperties": False, "required": ["target", "rule", "sources", "params", "then"],
                        "properties": {"target": {"enum": targets}, "rule": {"const": rule}, "sources": {"type": "array", "items": {"enum": columns}, **count},
                                       "params": params(rule), "then": then if n != 0 else {"type": "array", "maxItems": 0}}})
    return {"anyOf": options}


def chat(messages, schema=None, max_tokens=240):
    """The model server's answer as text. schema: what the answer is held to."""
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True}
    if schema:
        body["response_format"] = {"type": "json_object", "schema": schema}
    request = urllib.request.Request(LLM_URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)["choices"][0]["message"]["content"]


# Families: the columns of a target table that could be taken for one another. The planner first decides that
# a source column is one of a family, then which (planner.py). Proposed here once for a table, for an admin
# to confirm: it is the model's reading of names and descriptions, and no data is shown to it.
FAMILIES = """Group the columns of one table that could be taken for one another: columns that hold the same kind of thing more than once, such as several amounts, several identifiers of the same sort, several yes/no flags, several codes, several names, several addresses. A column that has no such lookalike belongs to no group. Use each column at most once.
Answer in JSON: {"groups": [{"what": a few words saying what the columns of the group have in common, "columns": [two or more of the column names]}]}."""


def families(mapper, table):
    """[{"what": words, "columns": [target, ...]}] proposed for one table. Date columns are left out: all the
    dates of a table are one family already (planner.py). A column is in one group at most."""
    targets = [t for t in mapper.targets if mapper.profiles.get(t, {}).get("date", 0) < 0.9]
    short = [t.split(".", 1)[1] for t in targets]
    if len(short) < 2:
        return []
    logical, coded = getattr(mapper, "logical", {}), mapper.code_of
    lines = "\n".join(f"- {s} {mapper.datatypes.get(t, '')}".rstrip() + (f": {logical[t]}" if logical.get(t) else "") + (f" (a code of the list {coded[t]})" if t in coded else "")
                      for s, t in zip(short, targets))
    name = getattr(mapper, "table_name", "")
    shape = {"type": "object", "required": ["groups"], "additionalProperties": False, "properties": {"groups": {"type": "array", "items": {
        "type": "object", "required": ["what", "columns"], "additionalProperties": False,
        "properties": {"what": {"type": "string"}, "columns": {"type": "array", "items": {"enum": short}, "minItems": 2}}}}}}
    ask = [{"role": "system", "content": f"{DOMAIN}\n{FAMILIES}".strip()},
           {"role": "user", "content": f"Table {table}{f' ({name})' if name else ''}. Columns:\n{lines}"}]
    answer = json.loads(chat(ask, shape, max_tokens=24 * len(short) + 120), strict=False)
    out, seen = [], set()
    for g in answer.get("groups", []):
        columns = [c for c in dict.fromkeys(g.get("columns", [])) if c in short and c not in seen]
        if len(columns) > 1:
            seen.update(columns)
            out.append({"what": " ".join(str(g.get("what", "")).split())[:80], "columns": [f"{table}.{c}" for c in columns]})
    return out


# Source names: what a file's columns are called in words, where no source dictionary says so. Asked only for the
# headers the glossary cannot write out (api/main.py); the reviewer sees each name and can change it.
# A set number kept in the name (Address 1 City) matched BP_BASIC's Short Address 1 better than BP_ADDRESS's City,
# and took the addresses out of the table they belong to (CUSTMAST.csv, 2026-10-22).
SOURCE_NAMES = """Write the business name of each column of a file from an older system, as a data dictionary would: plain words, every short form written out (ADR1-STE: Address State; CIF-NO: Customer Number). Read the sample values for what the column holds. Leave out a number that only tells repeated sets apart: ADR1-CITY and ADR2-CITY are both Address City. A column you cannot read gets an empty name: do not invent one.
Answer in JSON: {"names": {column: name}}."""


def words(mappers):
    """The words the target tables are described in (their columns' and their own logical names), and those
    the glossary writes short forms out to: a source header made of these needs no model to be read."""
    out = {w for f in automap._glossary.values() for w in f.split()}
    for m in mappers.values():
        # a table without logical names is described in its column names (principal_amount); those of a table with
        # them are often short forms themselves (FRST_LN_OF_ADRS), and would pass ln or adrs as words
        said = [*getattr(m, "logical", {}).values(), getattr(m, "table_name", "")] if getattr(m, "logical", {}) else [t.split(".", 1)[1] for t in m.targets]
        out |= {w for n in said for w in automap._name(n).split()}
    return out


def proposed(columns, dictionary, known, remembered=None):
    """[{"column", "name", "by"}] for a file's columns: the source dictionary's name ("dictionary"); else the name of
    a like column the source system remembers ("remembered", memory.names); else the header with the glossary's
    short forms written out, when every word is then known ("glossary"); else nothing yet (by ""): for the model.
    A column of a numbered set is named without its set number, as the model is told to."""
    remembered = remembered or {}
    unnumbered = {c: t["template"].replace("#", " ") for t in structure.numbered(columns) for c in t["columns"].values()}
    out = []
    for c in columns:
        written = automap.written_out(unnumbered.get(c, c), known)
        out.append({"column": c, "name": dictionary[c], "by": "dictionary"} if dictionary.get(c)
                   else {"column": c, "name": remembered[c], "by": "remembered"} if remembered.get(c)
                   else {"column": c, "name": written.title(), "by": "glossary"} if written else {"column": c, "name": "", "by": ""})
    return out


def source_names(rows, columns, source="", examples=()):
    """{column: business name, "" where the model could not read it} for some columns of a file, each shown
    with a few of its values. examples: [(column, name)] this source system's reviewers accepted before."""
    if not columns:
        return {}
    lines = "\n".join(f"- {c}: {', '.join(v[:30] for v in list(dict.fromkeys(_values(rows, c)))[:SAMPLES])}" for c in columns)
    shape = {"type": "object", "required": ["names"], "additionalProperties": False, "properties": {"names": {
        "type": "object", "required": list(columns), "additionalProperties": False,
        "properties": {c: {"type": "string", "maxLength": 60} for c in columns}}}}
    shown = "".join(f"\n- {c}: {n}" for c, n in examples)
    ask = [{"role": "system", "content": f"{DOMAIN}\n{SOURCE_NAMES}".strip() + (f"\nNames accepted before for columns of this system:{shown}" if shown else "")},
           {"role": "user", "content": f"File{f' {source}' if source else ''}. Columns, each with sample values:\n{lines}"}]
    answer = json.loads(chat(ask, shape, max_tokens=14 * len(columns) + 60), strict=False).get("names", {})
    return {c: " ".join(str(answer.get(c, "")).split())[:60] for c in columns}


# Fields in prose: a specification that describes a record in sentences rather than a table (documents.py found
# none). The model lists them, and only names the document has word for word are kept; a person checks every row.
FIELDS = """List the fields (columns) of the record or table this document describes, in the order it gives them. For each: its technical name exactly as written (CUST-NO, FRST_LN_OF_ADRS), its name in words, its datatype and its length, each as the document says; empty where it says nothing. Do not invent fields.
Answer in JSON: {"fields": [{"column", "name", "datatype", "length"}]}."""
MAX_FIELDS = 300


def fields(text):
    """[{"column", "name", "datatype", "length"}] the model reads from a document's words."""
    said = text[:SPEC_CHARS]  # ponytail: the first SPEC_CHARS of the document; split it into parts if a longer one comes
    item = {"type": "object", "required": ["column", "name", "datatype", "length"], "additionalProperties": False,
            "properties": {k: {"type": "string", "maxLength": 80} for k in ("column", "name", "datatype", "length")}}
    shape = {"type": "object", "required": ["fields"], "additionalProperties": False, "properties": {"fields": {"type": "array", "items": item, "maxItems": MAX_FIELDS}}}
    ask = [{"role": "system", "content": f"{DOMAIN}\n{FIELDS}".strip()}, {"role": "user", "content": said}]
    answer = json.loads(chat(ask, shape, max_tokens=4000), strict=False).get("fields", [])
    out, seen = [], set()
    for f in answer:
        f = {k: " ".join(str(f.get(k, "")).split()) for k in ("column", "name", "datatype", "length")}
        if f["column"] and f["column"] not in seen and re.search(rf"(?<![\w-]){re.escape(f['column'])}(?![\w-])", said):
            seen.add(f["column"])
            out.append({**f, "length": (re.findall(r"\d+", f["length"]) or [""])[0]})
    return out


def tidy(answer, line, rows, table, profile=None, coded=False):
    """The model's answer as an assignment the app can run, or None for "unsupported". Raises ValueError
    with a sentence for the reviewer when the answer cannot be used. profile: what planner.profile
    found in the target's own data (how it writes dates, its length, its case); coded: it has a code list."""
    rule, sources, params = answer["rule"], list(answer["sources"]), dict(answer["params"])
    date_format = (profile or {}).get("date_format") or planner.ISO
    if rule == UNSUPPORTED or CALCULATION.search(line):  # no rule calculates, whatever the model made of it
        return None
    if rule == "constant":
        value = str(params.get("value", "")).strip()
        if NUMBERING.search(line):
            raise ValueError("the instruction reads like a running number and the answer was a constant: set the rule by hand")
        if CONDITION.search(line):  # "3 when expired, otherwise 7" came back as the constant 3: wrong, and it runs without error
            return None
        if value in rows.columns:  # the model sometimes writes the column's name as the constant
            rule, sources, params = "copy", [value], {}
        elif not value or value.lower() not in line.lower():  # the schema guarantees a string, not a sensible one: "}}}" was seen for "always 7"
            raise ValueError("the value to write could not be read from the instruction")
        else:
            params = {"value": value}
    values = _values(rows, sources[0]) if sources else []
    if rule == "when":
        params, sources = _condition(params, sources, line, values, list(rows.columns))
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
    then = [{"rule": s["rule"], "params": s.get("params") or {}} for s in answer.get("then") or []]
    if then and rule not in ("constant", "sequence"):
        params = {**params, "then": json.dumps(then)}
        rules.steps(params)  # ValueError when the model has put a rule there that cannot follow
    return {"target": f"{table}.{answer['target']}", "rule": rule, "sources": sources, "params": params}


def _condition(params, sources, line, values, columns=()):
    """A "when" answer held to the instruction: every value it writes or tests for is one the instruction
    names. The model fills every parameter because the schema asks for all; only those of its test are kept."""
    said, test = line.lower(), params.get("test")
    named = lambda v: str(v).strip() != "" and str(v).strip().lower() in said
    out = {"test": test, "value": str(params.get("value", "")).strip()}
    if not named(out["value"]) or out["value"] in columns:  # "RMRKS" came back as the value to write when RMRKS is blank
        raise ValueError("the value to write could not be read from the instruction")
    if test == "in":
        listed = [v.strip() for v in str(params.get("values", "")).split("|") if v.strip()]
        if not listed or not all(named(v) for v in listed):
            raise ValueError("the values to test for could not be read from the instruction")
        out["values"] = "|".join(listed)
    elif test in ("gt", "lt"):
        out["than"] = str(params.get("than", "")).strip()
        if not named(out["than"]):
            raise ValueError("the value to compare with could not be read from the instruction")
        found = rules.detect_date_format(values)
        if found and found[0] != planner.ISO:
            out["format"] = found[0]
    other = sources[1] if len(sources) > 1 else None
    otherwise = str(params.get("otherwise", "")).strip()
    if otherwise == out["value"]:  # "3 when expired, otherwise 7" came back as 7 either way
        raise ValueError("the two values to choose between could not be read from the instruction")
    if otherwise in columns:       # the column's name given as the value: the column is what is meant
        other, otherwise = other or otherwise, ""
    if test == "same_as":
        if not other:
            raise ValueError("the column to compare with could not be read from the instruction")
        out["same_as"] = other
    if otherwise and named(otherwise):
        out["otherwise"] = otherwise
    elif other and test != "same_as":
        out["otherwise_column"] = other
    elif otherwise:
        raise ValueError("the value to write otherwise could not be read from the instruction")
    else:
        out["otherwise"] = ""
    return out, [sources[0], *([other] if other and (test == "same_as" or "otherwise_column" in out) else [])]


def rule_for(mapper, table, rows, spec, line, examples=()):
    """One instruction -> {"line", "status": "ok" | "unsupported" | "failed", "assignment"?, "message"?}."""
    targets = [t.split(".", 1)[1] for t in mapper.targets]
    try:
        # strict=False: the model has put a raw control character inside a string
        answer = json.loads(chat(messages(mapper, table, rows, spec, line, examples), schema(targets, list(rows.columns))), strict=False)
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
    # one value or another: every value written or tested for must be one the instruction names
    rows["STATE"] = ["Expired", "Received"]
    cond = lambda params, sources=("STATE",), line="Status is 3 when the state is expired or lost, otherwise 7.": go("when", list(sources), params, line)
    full = {"test": "in", "values": "expired|lost", "than": "", "value": "3", "otherwise": "7"}
    assert cond(full) == {"target": "TAB.T1", "rule": "when", "sources": ["STATE"], "params": {"test": "in", "value": "3", "values": "expired|lost", "otherwise": "7"}}
    assert cond({**full, "test": "blank", "otherwise": ""}, ("STATE", "AMT"))["params"] == {"test": "blank", "value": "3", "otherwise_column": "AMT"}
    assert cond({**full, "test": "gt", "than": "100000", "otherwise": ""}, ("ISSUE_DATE",), "3 when issued after 100000")["params"] == {"test": "gt", "value": "3", "than": "100000", "format": "DD-Mon-YYYY", "otherwise": ""}
    assert cond({**full, "test": "same_as"}, ("STATE", "AMT"))["params"] == {"test": "same_as", "value": "3", "same_as": "AMT", "otherwise": "7"}
    assert cond({**full, "test": "blank", "otherwise": "STATE"})["params"] == {"test": "blank", "value": "3", "otherwise_column": "STATE"}   # a column named as the other value
    assert go("date", ["ISSUE_DATE"], {}, "Expiry date is the issue date plus one year.") is None                                        # no rule calculates
    for bad in ({**full, "value": "9"}, {**full, "values": "expired|closed"}, {**full, "otherwise": "8"}, {**full, "test": "gt", "than": "50"},
                {**full, "otherwise": "3"}, {**full, "value": "STATE"}):
        try:
            cond(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    # rules that follow a rule become the "then" of its params
    chained = tidy({"target": "T1", "rule": "split_part", "sources": ["ACCOUNT_REF"], "params": {"index": 2}, "then": [{"rule": "lpad", "params": {"width": 8, "fill": "0"}}]}, "x", rows, "TAB")
    assert chained["params"] == {"delimiter": "-", "index": 2, "then": '[{"rule": "lpad", "params": {"width": 8, "fill": "0"}}]'}
    said = messages(type("M", (), {"targets": ["TAB.T1"], "datatypes": {}})(), "TAB", rows, "", "x", [("Status is always 7.", {"target": "T1", "rule": "constant"})])[0]["content"]
    assert said.endswith('Examples for this table:\nInstruction: Status is always 7.\nAnswer: {"target": "T1", "rule": "constant"}')
    for bad in (("constant", [], {"value": "}}}"}, "Status is always 7."), ("date", ["ACCOUNT_REF"], {}, "x"),
                ("constant", [], {"value": "R"}, "ROW_ID: prefix R, 16 digits, numbered from 1.")):
        try:
            go(*bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    options = schema(["T1"], ["A", "B"])["anyOf"]
    assert next(o for o in options if o["properties"]["rule"]["const"] == "when")["properties"]["sources"]["maxItems"] == 2
    assert next(o for o in options if o["properties"]["rule"]["const"] == "constant")["properties"]["then"] == {"type": "array", "maxItems": 0}
    assert next(o for o in options if o["properties"]["rule"]["const"] == "join")["properties"]["then"]["maxItems"] == rules.MAX_STEPS
    assert len(options) == len(rules.RULES) + 1 and all(set(o["properties"]["params"]["properties"]) <= set(rules.RULES.get(o["properties"]["rule"]["const"], ("", 0, []))[2]) for o in options)
    # fields in prose: only names the document has word for word, once each; a length read as its digits
    global chat
    asked, chat = chat, lambda *a, **k: json.dumps({"fields": [
        {"column": "CUST-NO", "name": "Customer number", "datatype": "numeric", "length": "9 digits"},
        {"column": "CUST", "name": "made up", "datatype": "", "length": ""}, {"column": "CUST-NO", "name": "again", "datatype": "", "length": ""}]})
    try:
        assert fields("The record starts with CUST-NO, the customer number, nine digits.") == [
            {"column": "CUST-NO", "name": "Customer number", "datatype": "numeric", "length": "9"}]
    finally:
        chat = asked
    print("ok")


if __name__ == "__main__":
    demo()
