"""python -m pytest -q   (runs against a throwaway SQLite file, not the Postgres in .env)"""
import os
import tempfile

os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(tempfile.mkdtemp(), "test.db").replace("\\", "/"))

import pandas as pd

import automap
import db
from article_model import ArticleMapper


def test_mapping_store():
    rows = pd.DataFrame({"source_file": "f.csv", "source_column": ["a", "b"], "target": ["t.a", "t.b"]})
    upload = ("f.csv", b"a,b,unmapped\n1,x,keep\n2,,me\n")
    assert db.add_mappings(rows, upload) == 2
    log = db.load_log()
    db.set_status(log[log.source_column == "a"].assign(status="approved"))
    assert db.add_mappings(rows, upload) == 0              # re-saving does not duplicate...
    log = db.load_log()
    log = log[log.source_file == "f.csv"]  # test_api.py shares this database
    assert dict(zip(log.source_column, log.status)) == {"a": "approved", "b": "pending"}  # ...or reset
    assert ("a", "t.a", ["1", "2"]) in db.approved_samples()  # only approved rows feed retraining
    assert not any(c == "b" for c, _, _ in db.approved_samples())
    with db.get_engine().connect() as conn:  # the whole file is kept, unmapped columns included, once
        stored = conn.execute(db.sa.select(db.uploads.c.content).where(db.uploads.c.filename == "f.csv")).scalars().all()
    assert stored == [upload[1]]

    # deleting: the stored file goes only when its last mapping does
    ids = dict(zip(log.source_column, log.id))
    assert db.delete_mappings([ids["a"]]) == (1, 0)
    assert db.delete_mappings([ids["b"]]) == (1, 1)
    assert db.delete_mappings([ids["b"]]) == (0, 0) and db.delete_mappings([]) == (0, 0)
    with db.get_engine().connect() as conn:
        assert conn.execute(db.sa.select(db.uploads.c.id).where(db.uploads.c.filename == "f.csv")).all() == []


def test_suggest_applies_reviewer_decisions():
    tables = automap.synthetic()
    mapper = ArticleMapper().fit({"customer": tables["customer"]}, automap.SYNTHETIC_DATATYPES)
    src = pd.DataFrame({"lgl_nm": tables["customer"]["legal_name"], "onboard_dt": tables["customer"]["onboarding_date"]})
    target = lambda log: dict(zip(*[automap.suggest(mapper, src, log)[c] for c in ("source_column", "target")]))

    cols = ["source_file", "source_column", "target", "status"]
    assert target(pd.DataFrame(columns=cols)) == {"lgl_nm": "customer.legal_name", "onboard_dt": "customer.onboarding_date"}

    log = pd.DataFrame([["f.csv", "ONBOARD_DT", "customer.kyc_status", "approved"],
                        ["f.csv", "lgl_nm", "customer.legal_name", "rejected"],
                        ["f.csv", "lgl_nm", "loan.status", "approved"]], columns=cols)   # another table: ignored
    got = target(log)
    assert got["onboard_dt"] == "customer.kyc_status"   # approved pair wins, header matched case-insensitively
    assert got["lgl_nm"] not in ("customer.legal_name", "loan.status")   # rejected pair is never suggested


def test_declared_datatypes_are_required(tmp_path):
    import pytest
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
    sim = lambda a, b: automap.header_similarity(automap._name(a), automap._name(b))
    assert sim("loan_id", "loan_id") == 1.0 and sim("loanId", "loan_id") == 1.0
    assert sim("mat_dt", "maturity_date") > 0.7 > 0.4 > sim("mat_dt", "start_date")       # abbreviations of both words
    assert sim("ccy", "currency") > 0.6 and sim("ccy", "customer_id") == 0.0
    assert sim("commit_amt", "commitment_amount") > 0.7 > 0.4 > sim("commit_amt", "commitment_fee_bps")
    assert sim("frst_nm", "first_name") > 0.6                                             # vowels dropped
    assert sim("drawn_amt", "utilized_amount") < 0.4                                      # a synonym is not an abbreviation
    assert sim("FIELD_7", "status") == 0.0
