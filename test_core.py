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
    upload = ("f.csv", b"a,b,unmapped\n1,x,keep\n2,,me\n", True)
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
    mapper = ArticleMapper().fit(tables, automap.SYNTHETIC_DATATYPES)
    src = pd.DataFrame({"frst_nm": tables["customer"]["first_name"], "dob": tables["customer"]["date_of_birth"]})
    target = lambda log: dict(zip(*[automap.suggest(mapper, src, log)[c] for c in ("source_column", "target")]))

    cols = ["source_file", "source_column", "target", "status"]
    assert target(pd.DataFrame(columns=cols)) == {"frst_nm": "customer.first_name", "dob": "customer.date_of_birth"}

    log = pd.DataFrame([["f.csv", "DOB", "loan.start_date", "approved"],
                        ["f.csv", "frst_nm", "customer.first_name", "rejected"]], columns=cols)
    got = target(log)
    assert got["dob"] == "loan.start_date"           # approved pair wins, header matched case-insensitively
    assert got["frst_nm"] != "customer.first_name"   # rejected pair is never suggested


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
