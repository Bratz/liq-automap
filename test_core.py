"""python -m pytest -q   (runs against a throwaway SQLite file, not the Postgres in .env)"""
import json
import os
import tempfile

os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(tempfile.mkdtemp(), "test.db").replace("\\", "/"))

import pandas as pd
import pytest

import automap
import db
import planner
from article_model import ArticleMapper


def test_mapping_store():
    rows = pd.DataFrame({"source_system": "S1", "source_file": "f.csv", "target": ["t.a", "t.b"], "rule": "copy",
                         "sources": [["a"], ["b"]], "params": [{}, {}],
                         "status": ["auto_approved", "pending"], "confidence": [0.93, None]})
    upload = ("f.csv", b"a,b,unmapped\n1 x,x,keep\n2,,me\n")
    assert len(db.add_mappings(rows, upload)) == 2
    assert db.add_mappings(rows, upload).empty                               # re-saving does not duplicate...
    # ...but the same mapping from another source system is its own row, and so is another rule for the same target
    assert len(db.add_mappings(rows.assign(source_system="S2", status="pending"), upload)) == 2
    word = pd.DataFrame({"source_system": "S1", "source_file": "f.csv", "target": ["t.w"], "rule": "first_word", "sources": [["a"]],
                         "params": [{"n": 1}], "status": "approved", "confidence": [None]})
    assert len(db.add_mappings(word, upload)) == 1 and db.add_mappings(word, upload).empty
    log = db.load_log()
    mine = log[(log.source_file == "f.csv") & (log.source_system == "S1")]  # test_api.py shares this database
    assert dict(zip(mine.target, mine.status)) == {"t.a": "auto_approved", "t.b": "pending", "t.w": "approved"}
    assert mine.sources.tolist() == [["a"], ["b"], ["a"]] and mine.params.tolist()[2] == {"n": "1"} and mine.source_column.tolist()[0] == "a"
    assert mine.confidence.tolist()[0] == 0.93 and pd.isna(mine.confidence.tolist()[1])
    # Only what an admin approved feeds retraining: not what was approved automatically (the model's own
    # answer), nor what is pending. A rule's output is what is learned, and only a plain copy teaches the header.
    learned = db.approved_samples()
    assert ("", "t.w", ["1", "2"]) in learned and not any(t in ("t.a", "t.b") for _, t, _ in learned)
    db.set_status(mine.id.tolist()[:1], "approved")
    assert ("a", "t.a", ["1 x", "2"]) in db.approved_samples()
    db.set_status(mine.id.tolist()[:1], "auto_approved")
    with db.get_engine().connect() as conn:  # the whole file is kept, unmapped columns included, once
        stored = conn.execute(db.sa.select(db.uploads.c.content).where(db.uploads.c.filename == "f.csv")).scalars().all()
    assert stored == [upload[1]]

    # deleting: the stored file goes only when its last mapping does
    ids = log[log.source_file == "f.csv"].id.tolist()
    assert db.delete_mappings(ids[:4]) == (4, 0)
    assert db.delete_mappings(ids[4:]) == (1, 1)
    assert db.delete_mappings(ids) == (0, 0) and db.delete_mappings([]) == (0, 0)
    with db.get_engine().connect() as conn:
        assert conn.execute(db.sa.select(db.uploads.c.id).where(db.uploads.c.filename == "f.csv")).all() == []

    # per-table thresholds: unset tables are simply absent, None means never
    db.set_threshold("t", 0.9)
    db.set_threshold("t", None)
    db.set_threshold("u", 0.75)
    got = db.thresholds()
    assert got["t"] is None and got["u"] == 0.75 and "never_set" not in got


def test_suggest_applies_reviewer_decisions():
    tables = automap.synthetic()
    mapper = ArticleMapper().fit({"customer": tables["customer"]}, automap.SYNTHETIC_DATATYPES)
    src = pd.DataFrame({"lgl_nm": tables["customer"]["legal_name"], "onboard_dt": tables["customer"]["onboarding_date"]})
    cols = ["source_system", "source_column", "target", "status"]

    def suggest(log, system="S1"):
        out = automap.suggest(mapper, src, pd.DataFrame(log, columns=cols), system)
        return {r.source_column: (r.target, r.basis, r.confidence) for r in out.itertuples()}

    plain = suggest([])
    assert {c: t for c, (t, _, _) in plain.items()} == {"lgl_nm": "customer.legal_name", "onboard_dt": "customer.onboarding_date"}

    got = suggest([["S1", "ONBOARD_DT", "customer.kyc_status", "approved"],     # header matched case-insensitively
                   ["S1", "lgl_nm", "customer.legal_name", "rejected"],
                   ["S1", "lgl_nm", "loan.status", "approved"]])                # another table: ignored
    assert got["onboard_dt"] == ("customer.kyc_status", "approved earlier", 1.0)
    assert got["lgl_nm"][0] not in ("customer.legal_name", "loan.status")       # a rejected pair is never suggested
    assert suggest([["S1", "onboard_dt", "customer.kyc_status", "auto_approved"]])["onboard_dt"][1] == "approved earlier"
    assert suggest([["S1", "onboard_dt", "customer.kyc_status", "pending"]])["onboard_dt"] == plain["onboard_dt"]

    # decisions made for another source system: an approval is a hint, a rejection is not carried over
    assert suggest([["S2", "lgl_nm", "customer.legal_name", "rejected"]])["lgl_nm"][0] == "customer.legal_name"
    same = suggest([["S2", "lgl_nm", "customer.legal_name", "approved"]])["lgl_nm"]
    assert same[:2] == ("customer.legal_name", "approved for another source system") and same[2] >= automap.ELSEWHERE_CONFIDENCE
    # when the model is surer of a different target than the hint is worth, the model's choice stands
    assert plain["onboard_dt"][2] > automap.ELSEWHERE_CONFIDENCE
    assert suggest([["S2", "onboard_dt", "customer.kyc_status", "approved"]])["onboard_dt"] == plain["onboard_dt"]
    # an approval for this system beats one from elsewhere
    both = suggest([["S2", "lgl_nm", "customer.tax_id", "approved"], ["S1", "lgl_nm", "customer.lei", "approved"]])
    assert both["lgl_nm"][:2] == ("customer.lei", "approved earlier")


def test_declared_datatypes_are_required(tmp_path):
    tables = {"loan": pd.DataFrame({"loan_id": ["a"], "status": ["b"]})}
    tables["loan"].to_csv(tmp_path / "loan.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        automap.load_datatypes(tmp_path, tables)
    (tmp_path / "datatypes.csv").write_text("table,column,datatype\nloan,loan_id,VARCHAR(20)\n")
    with pytest.raises(ValueError, match="loan.status"):
        automap.load_datatypes(tmp_path, tables)
    (tmp_path / "datatypes.csv").write_text("table,column,datatype\nloan,loan_id,VARCHAR(20)\nloan,status,CHAR(1)\n")
    assert automap.load_datatypes(tmp_path, tables) == {"loan.loan_id": "VARCHAR(20)", "loan.status": "CHAR(1)"}
    assert list(automap.load_tables(tmp_path)) == ["loan"]   # datatypes.csv is not mistaken for a table

    # code lists are optional; when a column names one, codes.csv must define it
    assert automap.load_codes(tmp_path) == ({}, {})
    (tmp_path / "datatypes.csv").write_text("table,column,datatype,code_name\nloan,loan_id,VARCHAR(20),\nloan,status,SMALLINT,d_Status\n")
    with pytest.raises(ValueError, match="d_Status"):
        automap.load_codes(tmp_path)
    (tmp_path / "codes.csv").write_text("code_name,code_value,description\nd_Status,4,Active\nd_Status,5,Repaid\n")
    assert automap.load_codes(tmp_path) == ({"loan.status": "d_Status"}, {"d_Status": {"4": "Active", "5": "Repaid"}})
    assert list(automap.load_tables(tmp_path)) == ["loan"]   # nor is codes.csv


def test_header_similarity():
    sim = lambda a, b: automap.word_similarity(automap._name(a), automap._name(b))   # the matcher itself, before any glossary
    assert sim("loan_id", "loan_id") == 1.0 and sim("loanId", "loan_id") == 1.0
    assert sim("mat_dt", "maturity_date") > 0.8 > 0.6 > sim("mat_dt", "start_date")       # abbreviations of both words
    assert sim("ccy", "currency") > 0.6 and sim("ccy", "customer_id") == 0.0
    assert sim("commit_amt", "commitment_amount") > 0.7 > 0.4 > sim("commit_amt", "commitment_fee_bps")
    assert sim("frst_nm", "first_name") > 0.6                                             # vowels dropped
    assert sim("drawn_amt", "utilized_amount") < 0.4                                      # a synonym is not an abbreviation
    assert sim("FIELD_7", "status") == 0.0
    assert sim("rmrks", "remarks") == sim("nxt", "next") == 0.9                           # they sound the same
    assert sim("addr_line_1", "addr_line_2") < 1.0 and sim("line_1", "line_2") < 0.6      # digits have no sound: 1 is not 2


def test_sql_agrees_with_rules():
    """Every rule exists twice: in rules.py for the file the app produces, and in sqlgen.py for the
    statement the ETL team runs. Both are run here on the same rows (the SQL in DuckDB) and compared."""
    from decimal import Decimal

    import duckdb

    import rules
    import sqlgen

    src = pd.DataFrame({
        "code": [" usd ", "Eur", "", "GBP"], "num": ["42", "123456", "", "7"],
        "full name": ["James Arthur Smith", "Cher", "", "Maria Garcia"],          # a header with a space in it
        "addr": ["12 Mill Lane, Riverton, AB1 2CD", "no commas", "", "5 Kingsway, Ashford"],
        "ref": ["LN-2021-00012", "LN-2019-88231", "", "LN-2024-10001"],
        "l1": ["12 Mill Lane", "5 Kingsway", "", "9 Elm Avenue"], "l2": ["", "Unit 4", "", "Flat 2"], "l3": ["Riverton", "Ashford", "", ""],
        "d1": ["31/12/2024", "01/02/2023", "", "15/06/1999"], "d2": ["20241231", "20230201", "", "19990615"],
        "d3": ["31-Dec-2024", "01-Feb-2023", "", "15-Jun-1999"],
        "n1": ["1,234.56", "12.50", "", "1,000,000.00"], "n2": ["1.234,56", "12,5", "", "7"],
        "state": ["ACTIVE", "REPAID", "", "ACTIVE"], "state2": ["ACTIVE", "LIVE", "", "REPAID"],
    })
    cases = [  # (rule, sources, params, declared type, code translation)
        ("copy", ["code"], {}, "VARCHAR(10)", None), ("trim", ["code"], {}, "VARCHAR(10)", None),
        ("upper", ["code"], {}, "CHAR(3)", None), ("lower", ["code"], {}, "CHAR(3)", None),
        ("lpad", ["num"], {"width": 5, "fill": "0"}, "VARCHAR(10)", None),
        ("first_word", ["full name"], {}, "VARCHAR(40)", None),
        ("split_part", ["addr"], {"delimiter": ",", "index": 1}, "VARCHAR(80)", None),
        ("split_part", ["addr"], {"delimiter": ",", "index": 2}, "VARCHAR(80)", None),
        ("substring", ["ref"], {"start": 4, "length": 4}, "INTEGER", None),
        ("join", ["l1", "l2", "l3"], {"separator": ", "}, "VARCHAR(200)", None),
        ("date", ["d1"], {"format": "DD/MM/YYYY"}, "DATE", None), ("date", ["d2"], {"format": "YYYYMMDD"}, "DATE", None),
        ("date", ["d3"], {"format": "DD-Mon-YYYY"}, "DATE", None),
        ("date", ["d1"], {"format": "DD/MM/YYYY", "to": "YYYYMMDD"}, "VARCHAR(8)", None),       # a target that writes dates its own way
        ("date", ["d2"], {"format": "YYYYMMDD", "to": "DD.MM.YYYY"}, "VARCHAR(10)", None),
        ("number", ["n1"], {"style": "1,234.56"}, "DECIMAL(18,2)", None), ("number", ["n2"], {"style": "1.234,56"}, "DECIMAL(18,2)", None),
        ("constant", [], {"value": "O'Brien & Co"}, "VARCHAR(40)", None),          # a quote in a literal
        ("copy", ["state"], {}, "SMALLINT", {"ACTIVE": "4", "REPAID": "5"}),      # every value has a code: it can be cast
        ("copy", ["state2"], {}, "VARCHAR(10)", {"ACTIVE": "4", "REPAID": "5"}),  # LIVE has none: passed through
    ]
    assignments = [{"target": f"t.c{i}", "rule": rule, "sources": sources, "params": params} for i, (rule, sources, params, _, _) in enumerate(cases)]
    datatypes = {f"t.c{i}": dtype for i, (*_, dtype, _) in enumerate(cases)}
    translate = {f"t.c{i}": lookup for i, (*_, lookup) in enumerate(cases) if lookup}
    text = sqlgen.statement("t", assignments, datatypes, "stg.file_1", translate, heading=["a heading line"])
    assert "INSERT INTO t (" in text and "FROM stg.file_1;" in text and "-- a heading line" in text and "Review notes" in text

    con = duckdb.connect()
    con.execute("CREATE SCHEMA stg")
    con.register("frame", src)
    con.execute("CREATE TABLE stg.file_1 AS SELECT * FROM frame")
    con.execute("CREATE TABLE t (" + ", ".join(f"c{i} {dtype}" for i, (*_, dtype, _) in enumerate(cases)) + ")")
    con.execute(text)
    got = con.execute("SELECT * FROM t").df()
    for i, (rule, sources, params, dtype, lookup) in enumerate(cases):
        expected, _ = rules.apply(rule, [src[c] for c in sources], params, index=src.index)
        if lookup:
            expected = expected.str.strip().map(lookup).where(expected.str.strip().isin(list(lookup)), expected)
        for want, have in zip(expected, got[f"c{i}"]):
            have = "" if pd.isna(have) else have
            if dtype.startswith("VARCHAR") or dtype.startswith("CHAR"):
                assert have == want, (rule, sources, want, have)
            elif want.strip() == "":
                assert have == "", (rule, sources, want, have)                    # a blank becomes NULL in a typed column
            elif dtype == "DATE":
                assert str(have)[:10] == want, (rule, sources, want, have)
            else:
                assert Decimal(str(have)) == Decimal(want), (rule, sources, want, have)

    # what ANSI cannot say fails loudly until someone replaces it, and the notes say with what
    last = sqlgen.statement("t", [{"target": "t.c0", "rule": "last_word", "sources": ["full name"], "params": {}}], {}, "stg.file_1")
    assert "REVIEW_LAST_WORD" in last and "Last word has no ANSI form" in last
    with pytest.raises(duckdb.Error):
        con.execute(last)
    # written for PostgreSQL every rule has a form, and it runs (here in DuckDB) and agrees with the app
    words = [("last_word", ["full name"], {}), ("middle_words", ["full name"], {}), ("split_part", ["addr"], {"delimiter": ",", "index": 3}),
             ("first_word", ["full name"], {}), ("lpad", ["num"], {"width": 5, "fill": "0"}), ("date", ["d3"], {"format": "DD-Mon-YYYY", "to": "YYYYMMDD"}),
             ("join", ["l1", "l2", "l3"], {"separator": ", "}), ("when", ["l2"], {"test": "blank", "value": "none", "otherwise_column": "l2"}),
             ("sequence", [], {"prefix": "R", "width": 4})]
    spoken = [{"target": f"p.c{i}", "rule": rule, "sources": sources, "params": params} for i, (rule, sources, params) in enumerate(words)]
    with sqlgen.speaking("postgresql"):
        text = sqlgen.statement("p", spoken, {}, "stg.file_1")
    assert text.startswith("-- PostgreSQL generated") and "REVIEW_" not in text and "tested in DuckDB" in text
    con.execute("CREATE TABLE p (" + ", ".join(f"c{i} VARCHAR" for i in range(len(words))) + ")")
    con.execute(text)
    got = con.execute("SELECT * FROM p ORDER BY c8").df()  # rows alike but for the number are read once: the blank row and three more
    for i, (rule, sources, params) in enumerate(words[:-1]):
        expected, _ = rules.apply(rule, [src[c] for c in sources], params, index=src.index)
        assert sorted(got[f"c{i}"].fillna("")) == sorted(expected), (rule, sorted(got[f"c{i}"].fillna("")), sorted(expected))
    assert list(got["c8"]) == ["R0001", "R0002", "R0003", "R0004"]
    # Oracle and DB2 cannot be run here: each file says so, and uses its database's own words
    with sqlgen.speaking("oracle"):
        oracle = sqlgen.statement("p", spoken, {}, "stg.file_1")
    with sqlgen.speaking("db2"):
        db2 = sqlgen.statement("p", spoken, {}, "stg.file_1")
    assert "NEVER been run against an Oracle database" in oracle and "NEVER been run against a DB2 database" in db2
    for text, has in ((oracle, ["SUBSTR(", "INSTR(", "REGEXP_SUBSTR(", "IS NULL", "ORDER BY NULL", ") distinct_rows"]),
                      (db2, ["CODEUNITS32", "LOCATE(", "REGEXP_SUBSTR(", "OVER ()", ") AS distinct_rows", "11.1 or later"])):
        assert all(h in text for h in has), [h for h in has if h not in text]
        assert not any(h in text for h in ("POSITION(", " FROM 1 FOR", "CHAR_LENGTH(", "SPLIT_PART", "REVIEW_")), text
    assert "= ''" not in oracle and "<> ''" not in oracle                         # Oracle keeps '' as NULL: never compared with
    assert sqlgen._pattern("a.b|c") == r"a\.b\|c"
    with pytest.raises(ValueError):
        with sqlgen.speaking("sqlserver"):
            pass
    assert sqlgen.statement("t", assignments[:1], datatypes, "stg.file_1").startswith("-- Generic ANSI SQL")  # and the choice does not outlast its block
    for bad in ("stg; DROP TABLE t", "a b", "", "x.y.z.w", "1abc"):               # the staging name comes from a text box
        with pytest.raises(ValueError):
            sqlgen.statement("t", assignments[:1], datatypes, bad)


def test_mandatory_is_read_from_the_dictionary(tmp_path):
    (tmp_path / "datatypes.csv").write_text("table,column,datatype\nloan,loan_id,VARCHAR(20)\n")
    assert automap.load_mandatory(tmp_path) == []                                 # the column is optional
    (tmp_path / "datatypes.csv").write_text("table,column,datatype,mandatory\nloan,loan_id,VARCHAR(20),Y\nloan,status,CHAR(1),\nloan,ccy,CHAR(3),yes\n")
    assert automap.load_mandatory(tmp_path) == ["loan.loan_id", "loan.ccy"] and automap.load_keys(tmp_path) == []
    (tmp_path / "datatypes.csv").write_text("table,column,datatype,key\nloan,loan_id,VARCHAR(20),Y\nloan,status,CHAR(1),\n")
    assert automap.load_keys(tmp_path) == ["loan.loan_id"] and automap.load_mandatory(tmp_path) == [] and automap.load_names(tmp_path) == {}
    (tmp_path / "datatypes.csv").write_text("table,column,datatype,name\nloan,loan_id,VARCHAR(20),Loan Reference\nloan,status,CHAR(1),\n")
    assert automap.load_names(tmp_path) == {"loan.loan_id": "Loan Reference"}


def test_glossary_is_mined_and_applied():
    import glossary
    glossary.demo()
    sim = lambda a, b: automap.header_similarity(automap._name(a), automap._name(b))
    try:
        automap.set_glossary({})
        assert sim("DCMNT_TYPE", "DOC_TYPE") == 0.5                                       # dcmnt and doc: neither abbreviates the other
        assert sim("licnum", "License Number") > 0.5 > sim("licnum", "Permit Reason")     # written without separators
        assert sim("crdRte2011", "Crude Rate 2011") > sim("crdRte2011", "Crude Rate 2007")   # letters parted from digits
        automap.set_glossary({"dcmnt": "document", "doc": "document", "ou": "operational unit"})
        assert sim("DCMNT_TYPE", "DOC_TYPE") == 1.0 and sim("OU_CODE", "operational_unit_code") == 1.0   # both written out first
    finally:
        automap.set_glossary({s: f for s, (f, _) in automap.glossary_file().items()})


def test_structure():
    import structure
    structure.demo()


def test_two_dates_the_wrong_way_round_change_places():
    # of two dates the values cannot say which is which; that one always comes first can
    loan = automap.synthetic()["loan"]
    mapper = ArticleMapper().fit({"loan": loan}, automap.SYNTHETIC_DATATYPES)
    assert mapper.orders[("loan.start_date", "loan.maturity_date")] >= 0.95
    src = loan.head(200)[["loan_id", "start_date", "maturity_date"]].set_axis(["loan_id", "xqa", "xqb"], axis=1)
    log = pd.DataFrame(columns=["source_system", "source_column", "target", "status", "rule", "sources", "params"])
    placed = lambda frame: {a["target"]: a["sources"] for a in planner.plan(mapper, frame, log)["assignments"]}
    right = placed(src)
    assert right["loan.start_date"] == ["xqa"] and right["loan.maturity_date"] == ["xqb"]
    # the matcher sure of the wrong one for each: the order they keep puts them back
    real = mapper.match
    def wrong(frame, k=3):
        out = real(frame, k)
        for c, t in (("xqa", "loan.maturity_date"), ("xqb", "loan.start_date")):
            out.loc[(out.source_column == c) & (out.target == t), "score"] = 0.99
        return out.sort_values(["source_column", "score"], ascending=[True, False])
    mapper.match = wrong
    assert placed(src) == right


def test_sql_for_a_chain_a_condition_and_repeated_rows():
    # what the app writes and what the generated statement inserts are the same rows
    import duckdb
    import json
    import sqlgen
    stg = pd.DataFrame({"ref": ["LN - 42", "LN - 7", "LN - 42", "LN - 9"], "state": ["Expired", "received", "Expired", ""],
                        "amt": ["150000", "99", "150000", ""], "alt": ["x", "RECEIVED", "x", "y"], "seen": ["31/12/2024", "01/01/2020", "31/12/2024", ""]})
    rules_for = {
        "ref": ("split_part", ["ref"], {"delimiter": "-", "index": 2, "then": json.dumps([{"rule": "lpad", "params": {"width": 5, "fill": "0"}}])}),
        "status": ("when", ["state"], {"test": "in", "values": "expired|lost", "value": "3", "otherwise": "7"}),
        "size": ("when", ["amt"], {"test": "gt", "than": "100000", "value": "HIGH", "otherwise": "LOW"}),
        "same": ("when", ["state", "alt"], {"test": "same_as", "same_as": "alt", "value": "Y", "otherwise_column": "alt"}),
        "kept": ("when", ["state"], {"test": "blank", "value": "none", "otherwise_column": "state"}),
        "old": ("when", ["seen"], {"test": "lt", "than": "2023-06-30", "format": "DD/MM/YYYY", "value": "OLD", "otherwise": "NEW"}),
    }
    body = [{"target": f"t.{t}", "rule": r, "sources": s, "params": p} for t, (r, s, p) in rules_for.items()]
    number = {"target": "t.id", "rule": "sequence", "sources": [], "params": {"prefix": "R", "width": 3, "start": 1}}
    app = pd.DataFrame({a["target"].split(".")[1]: planner.apply(a, stg)[0] for a in body}).drop_duplicates()
    assert app.ref.tolist() == ["00042", "00007", "00009"] and app.status.tolist() == ["3", "7", "7"] and app["size"].tolist() == ["HIGH", "LOW", "LOW"]
    assert app.same.tolist() == ["x", "Y", "y"] and app.kept.tolist() == ["Expired", "received", "none"] and app.old.tolist() == ["NEW", "OLD", "NEW"]

    script = sqlgen.statement("t", [number, *body], {}, "stg")
    assert "SELECT DISTINCT" in script and "read once, then numbered" in script
    con = duckdb.connect()
    con.register("frame", stg)
    con.execute("CREATE TABLE stg AS SELECT * FROM frame")
    con.execute("CREATE TABLE t (" + ", ".join(f"{c} VARCHAR" for c in ["id", *rules_for]) + ")")
    con.execute(script)
    ran = con.execute("SELECT * FROM t").df()
    assert sorted(ran.id) == ["R001", "R002", "R003"]                               # the repeated row is numbered once
    key = lambda d: sorted(map(tuple, d[list(rules_for)].astype(str).values.tolist()))
    assert key(ran) == key(app)


def test_dates_are_told_apart_by_how_they_stand_to_each_other_in_a_row():
    # which of two columns comes first, how far apart they are, how often each is filled
    import planner

    day = lambda offsets: pd.Series([(pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in offsets])
    written = {"date": 1.0, "date_format": "YYYY-MM-DD"}
    assert planner.dates(day(range(0, 400, 4)), written).notna().all() and planner.dates(day(range(5)), written) is None             # too few
    assert planner.dates(pd.Series(["a", "b"] * 20), written) is None and planner.dates(day(range(0, 400, 4)), {"numeric": 1.0}) is None  # not dates; not a date target
    frame = lambda **cols: {c: pd.to_datetime(v, errors="coerce") for c, v in cols.items()}
    issue = day(range(0, 400, 4))
    target = planner.beside(frame(ISSUE=issue, RECEIVED=day(range(10, 410, 4)), EXPIRY=day(range(1825, 2225, 4)).where(pd.Series(range(100)) % 2 == 0, "")))
    assert target[0] == {"ISSUE": 1.0, "RECEIVED": 1.0, "EXPIRY": 0.5} and target[1][("ISSUE", "RECEIVED")][0] == 1.0 and target[1][("RECEIVED", "ISSUE")][0] == 0.0
    assert target[1][("ISSUE", "EXPIRY")][1][10] == 1825.0                                # the usual gap, in days
    later = day(range(3000, 3400, 4))                                                     # another period altogether: the gaps are what is held
    source = planner.beside(frame(a=later.map(lambda d: str(pd.Timestamp(d) + pd.Timedelta(days=1820))[:10]).where(pd.Series(range(100)) % 2 == 1, ""),
                                  b=later, c=later.map(lambda d: str(pd.Timestamp(d) + pd.Timedelta(days=12))[:10])))
    right = planner.stands({"a": "EXPIRY", "b": "ISSUE", "c": "RECEIVED"}, source, target)
    wrong = planner.stands({"a": "ISSUE", "b": "RECEIVED", "c": "EXPIRY"}, source, target)
    assert all(v[0] > 0.95 and v[1] == 2 for v in right.values()) and sum(v[0] for v in wrong.values()) < 2


def test_what_values_say_is_compared_by_the_embedding_model(monkeypatch):
    # the encoder on values (names.MEANING): a column's values as one vector, and a label offered the code that means the same
    import numpy as np

    import codemap
    import names

    idea = {"live": 0, "active": 0, "ended": 1, "expired": 1, "repaid": 2, "pledge": 3, "agreement": 3, "policy": 3, "post": 4, "received": 4, "scanned": 4}
    def fake(texts):                                                  # words of one idea point the same way
        v = np.array([[0.05 + sum(idea.get(w) == i for w in t.lower().split()) for i in range(5)] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    monkeypatch.setattr(names, "EMBED_URL", "http://embed")
    monkeypatch.setattr(names, "embed", fake)
    monkeypatch.setattr(names, "MEANING", True)
    monkeypatch.setattr(names, "_said", {})
    described, remarked = names.meaning(["Pledge agreement", "Insurance policy"]), names.meaning(["Received by post", "Scanned copy"])
    got = names._alike([names.meaning(["Loan agreement", "Policy"]), names.meaning(["20240101", "12", "A1"]), None], [described, remarked, None])
    assert got[0][0] > 0.9 and got[0][1] == 0 and got[0][2] == 0     # says what the first target says; a target with nothing to say counts as zero
    assert np.isnan(got[1]).all() and np.isnan(got[2]).all()          # dates, numbers and identifiers are not sent, and add no term
    assert names.meaning(["20240101"]) is None and names.meaning(["4", "9"], words=False) is not None
    total = names.combine(np.array([0.5, 0.5, 0.5]), meaning=got[0])
    assert total[0] > 0.5 > total[1] == total[2]
    status = {"4": "Active", "5": "Repaid", "9": "Expired"}
    by = {r["source_value"]: r for r in codemap.suggest_values(["LIVE", "LIVE", "Ended", "ACTIVE", "zzz"], status)}
    assert (by["ACTIVE"]["target_value"], by["ACTIVE"]["basis"]) == ("4", "matches the description")                # spelling comes first
    assert (by["LIVE"]["target_value"], by["LIVE"]["confidence"], by["LIVE"]["basis"]) == ("4", codemap.BY_MEANING, "means the same as the description")
    assert by["Ended"]["target_value"] == "9" and by["zzz"]["target_value"] is None                                 # nothing near: nothing offered
    monkeypatch.setattr(names, "MEANING", False)
    assert codemap.suggest_values(["LIVE"], status)[0]["target_value"] is None                                       # switched off: as before


def test_the_language_model_proposes_families_of_lookalike_columns(monkeypatch):
    import describe

    class M:
        targets = ["t.AMT_A", "t.AMT_B", "t.FLAG_X", "t.FLAG_Y", "t.NAME", "t.ISSUE_DT"]
        profiles = {"t.ISSUE_DT": {"date": 1.0}}
        datatypes = {"t.AMT_A": "NUMBER(18,2)", "t.FLAG_X": "CHAR(1)"}
        logical, code_of, table_name = {"t.AMT_A": "Principal amount"}, {"t.FLAG_X": "d_YesNo"}, "Loans"
    seen = []
    def answer(messages, schema=None, max_tokens=0):
        seen.append((messages, schema))
        return json.dumps({"groups": [{"what": "  amounts of   money ", "columns": ["AMT_A", "AMT_B"]}, {"what": "flags", "columns": ["FLAG_X", "FLAG_Y", "AMT_A"]},
                                      {"what": "alone", "columns": ["NAME", "NAME"]}]})
    monkeypatch.setattr(describe, "chat", answer)
    got = describe.families(M, "t")
    assert got == [{"what": "amounts of money", "columns": ["t.AMT_A", "t.AMT_B"]}, {"what": "flags", "columns": ["t.FLAG_X", "t.FLAG_Y"]}]   # a column once; a group of one is none
    asked, shape = seen[0]
    assert "- AMT_A NUMBER(18,2): Principal amount" in asked[1]["content"] and "(a code of the list d_YesNo)" in asked[1]["content"] and "Table t (Loans)" in asked[1]["content"]
    assert "ISSUE_DT" not in asked[1]["content"] and "ISSUE_DT" not in shape["properties"]["groups"]["items"]["properties"]["columns"]["items"]["enum"]   # the dates are one family already


def test_lookalike_columns_are_told_apart_by_what_each_is_like():
    import planner

    n = 200
    S = lambda values: pd.Series([str(v) for v in values])
    # a flag set for a tenth of the rows against one set for half; an identifier against a column that refers to it
    target = planner.family({"RARE": S(["Y"] * 20 + ["N"] * 180), "EVEN": S(["Y", "N"] * 100), "ID": S(range(1000, 1000 + n)), "REF": S([1000 + i % 20 for i in range(n)])})
    assert target["shapes"]["RARE"]["shares"] == [0.9, 0.1] and target["shapes"]["ID"]["distinct"] == 1.0 and target["within"][("REF", "ID")] == 1.0 and target["within"][("ID", "REF")] == 0.1
    source = planner.family({"a": S(["1"] * 95 + ["0"] * 5 + [""] * 0), "b": S(["0", "1"] * 50), "c": S(range(5000, 5100)), "d": S([5000 + i % 10 for i in range(100)]), "empty": S([""] * 100)})
    assert "empty" not in source["shapes"]                                                # nothing in it: not a member
    right = planner.belongs({"a": "RARE", "b": "EVEN", "c": "ID", "d": "REF"}, source, target)
    wrong = planner.belongs({"a": "EVEN", "b": "RARE", "c": "REF", "d": "ID"}, source, target)
    assert all(right[c][0] > wrong[c][0] for c in "abcd") and min(v[0] for v in right.values()) > 0.85   # other values, the same shapes
    assert planner.shape(S(["", " "])) is None and planner.shape_alike(target["shapes"]["RARE"], target["shapes"]["RARE"]) == 1.0


def test_a_table_no_longer_trained_does_not_come_back_from_its_saved_model(tmp_path):
    import article_model, automap
    tables = {t: df for t, df in automap.synthetic().items() if t in ("fee", "covenant")}
    mappers = article_model.fit_tables(tables, automap.SYNTHETIC_DATATYPES)
    article_model.save_tables(mappers, tmp_path)
    assert sorted(article_model.load_tables(tmp_path)) == ["covenant", "fee"]
    article_model.save_tables({"fee": mappers["fee"]}, tmp_path)   # a training without the other table
    assert sorted(article_model.load_tables(tmp_path)) == ["fee"]


def test_the_character_level_cnn_stands_in_for_the_linear_value_model(tmp_path, monkeypatch):
    pytest = __import__("pytest")
    pytest.importorskip("torch")   # not installed everywhere: the linear model is the one in use
    import article_model, automap
    tables = {"fee": automap.synthetic()["fee"]}
    monkeypatch.setattr(article_model, "VALUE_MODEL", "cnn")
    mapper = article_model.fit_tables(tables, automap.SYNTHETIC_DATATYPES)["fee"]
    assert mapper.name_model.kind == "cnn" and mapper.name_model.accuracy > 0.5           # single values, a fifth held back
    plain = lambda m: {a["target"]: a["sources"] for a in __import__("planner").plan(m, tables["fee"].head(80), __import__("bench").LOG, "s")["assignments"]}
    first = plain(mapper)
    assert sum(t.split(".")[1] in s for t, s in first.items()) >= len(tables["fee"].columns) - 1   # its own table, under its own names
    article_model.save_tables({"fee": mapper}, tmp_path)                                  # saved as plain numbers, built again when asked
    assert plain(article_model.load_tables(tmp_path)["fee"]) == first
    monkeypatch.setattr(article_model.charcnn, "available", lambda: False)                # chosen where there is no PyTorch: the linear model is trained
    assert article_model.fit_tables(tables, automap.SYNTHETIC_DATATYPES)["fee"].name_model.kind == "linear"


def test_a_specification_says_what_is_mandatory_not_mapped_derived_or_defaulted():
    # as the BaNCS interface specification writes it: M/O/CM, a mapping status, comments that give a default
    import automap
    d = pd.DataFrame({"DATABASE FIELD NAME": ["DOC_STAT", "REMARKS", "OLD_ACNT_NO", "DOC_TXN_NUM", "LIMIT_TYPE"],
                      "SHORT DESCRIPTION": ["Document Status", "Remarks", "Old Account no", "DOC_TXN_NUM", "Limit type"],
                      "M/O/CM": ["M", "O", "O", "O", "CM"], "MAPPING STATUS": ["YES", "YES", "NA", "DERIVED", "YES"],
                      "TARGET COMMENTS": ["Only received status to be considered. Hence defaulted to 7", "", "", "", "Bank to provide existing LOV"]})
    roles = automap.dictionary_roles(d, automap.TARGET_ROLES)
    assert (roles["mandatory"], roles["status"], roles["comments"]) == ("M/O/CM", "MAPPING STATUS", "TARGET COMMENTS")
    rows = {r["column"]: r for r in automap.dictionary_rows(d, roles)}
    assert [rows[c]["mandatory"] for c in rows] == ["Y", "", "", "", ""]                      # O and CM are not mandatory
    assert (rows["OLD_ACNT_NO"]["status"], rows["DOC_TXN_NUM"]["status"], rows["REMARKS"]["status"]) == ("na", "derived", "")
    assert rows["DOC_STAT"]["default"] == "7" and rows["LIMIT_TYPE"]["default"] == ""


def test_which_tables_hold_several_rows_per_parent_is_learned_from_the_target_data():
    import article_model, structure
    D = lambda **cols: pd.DataFrame(cols, dtype=str)
    basic = D(ROW_ID=["1", "2", "3"], OLD_BP_NUM=["A", "B", "C"], NAME=["x", "y", "z"])
    address = D(ROW_ID=["1", "2", "3", "4"], OLD_BP_NUM=["A", "A", "B", "C"], CITY=["p", "q", "r", "s"])
    assert article_model.repeats({"basic": basic, "address": address}) == {"basic": False, "address": True}
    flat = D(ROW_ID=["1", "2", "3"], OLD_BP_NUM=["A", "B", "C"], CITY=["p", "q", "r"])         # one row each everywhere: the data says nothing
    assert article_model.repeats({"basic": basic, "address": flat, "empty": D(CITY=[])}) == {"basic": None, "address": None, "empty": None}
    # a table its data shows as one row per parent takes no repeating group, whatever its names match
    src = D(CUST=["A"], ADR1_CITY=["p"], ADR1_LINE=["l"], ADR2_CITY=["q"], ADR2_LINE=["m"])
    tables = {"basic": D(ROW_ID=["1", "2"], OLD_BP_NUM=["A", "B"], ADR_CITY=["p", "q"], ADR_LINE=["l", "m"]),
              "address": D(ROW_ID=["1", "2", "3"], OLD_BP_NUM=["A", "A", "B"], CITY=["p", "q", "r"], ADR_LINE=["l", "m", "n"])}
    mappers = article_model.fit_tables(tables, {f"{t}.{c}": "VARCHAR(20)" for t, df in tables.items() for c in df.columns})
    groups = {e["table"]: e["group"] for e in structure.suggest(mappers, src)}
    assert groups["basic"] is None and groups["address"] == {"members": [["ADR1_CITY", "ADR1_LINE"], ["ADR2_CITY", "ADR2_LINE"]]}


def test_a_target_columns_document_says_what_its_dictionary_says():
    import article_model, automap, tempfile, pathlib
    doc = article_model.document
    assert doc("Place", {"long": "Name of the town or city\nDistrict"}, {}, "VARCHAR2(35)", {}) == "Place. Name of the town or city District. Text of up to 35 characters."
    assert doc("Address Purpose", {"comments": "Mandatory."}, {"1": "Official", "2": "Permanent"}, "NUMBER(5)", {}) == \
        "Address Purpose. Mandatory. Values: Official, Permanent. A number."
    assert doc("Valid From", {}, {}, "TIMESTAMP(6)", {}) == "Valid From. A date." and doc("", {}, {}, "DATE", {"date": 1.0}) == ""   # nothing but a type: no document
    d = pathlib.Path(tempfile.mkdtemp())
    (d / automap.DATATYPES_FILE).write_text("table,column,datatype,name,long,comments\nT,PLC,VARCHAR2(35),Place,Name of the town,\nT,X,DATE,,,\n", encoding="utf-8")
    assert automap.load_documents(d) == {"T.PLC": {"long": "Name of the town", "comments": ""}}
    m = article_model.fit_tables({"T": pd.DataFrame({"PLC": ["Pune", "Satara"], "X": ["2024-01-01", "2024-02-01"]})},
                                 {"T.PLC": "VARCHAR2(35)", "T.X": "DATE"}, logical={"T.PLC": "Place"}, documents=automap.load_documents(d))["T"]
    assert m.documents == {"T.PLC": "Place. Name of the town. Text of up to 35 characters."}


def test_the_rule_builder_is_given_the_documents_an_instruction_is_about_after_what_stays_the_same():
    import article_model, describe
    m = article_model.fit_tables({"T": pd.DataFrame({"PLC": ["Pune", "Satara"], "AREA_CODE": ["411001", "415001"], "OLD_BP_NUM": ["1", "2"]})},
                                 {"T.PLC": "VARCHAR2(35)", "T.AREA_CODE": "VARCHAR2(35)", "T.OLD_BP_NUM": "VARCHAR2(60)"},
                                 logical={"T.PLC": "Place", "T.AREA_CODE": "Area/Zip Code", "T.OLD_BP_NUM": "Old BP Reference"},
                                 documents={"T.PLC": {"long": "Name of the town or city"}, "T.AREA_CODE": {"long": "Postal District or Zone Number"}})["T"]
    rows = pd.DataFrame({"CITY": ["PUNE"], "PIN": ["411001"]})
    ask = lambda line: describe.messages(m, "T", rows, "", line)[1]["content"]
    one, two = ask("Old BP reference is the customer number"), ask("Area zip code is the postal code")
    fixed = one.split("\nWhat the specification says")[0]
    assert two.startswith(fixed) and fixed == ask(describe.WARM).split("\nInstruction:")[0]          # the same prefix for every line
    assert describe.relevant(m, "Old BP reference is the customer number", 1) == "- OLD_BP_NUM: Old BP Reference. Text of up to 60 characters."  # named first
    assert describe.relevant(m, "zip code", 1).startswith("- AREA_CODE:")                                                                # by words, no embedding server here
    assert describe.relevant(m, describe.WARM) == "" and "What the specification says" not in ask(describe.WARM)
