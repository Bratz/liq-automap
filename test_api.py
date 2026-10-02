"""python -m pytest -q   (throwaway SQLite file and model folder, not the Postgres in .env)"""
import json
import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_tmp, "test.db").replace("\\", "/"))
os.environ["LIQ_MODEL_DIR"] = os.path.join(_tmp, "model")

import pandas as pd
from fastapi.testclient import TestClient

import api.main as main
import automap

client = TestClient(main.app)
LOAN = automap.synthetic()["loan"].head(100)
ODD = [f"@@{i:04d}@@" for i in range(len(LOAN))]
SRC = LOAN.rename(columns={"start_date": "strt_dt"}).assign(flag_cd=ODD).to_csv(index=False).encode()
FILE = {"file": ("loans.csv", SRC, "text/csv")}


def _predict(content=SRC, table="loan", **params):
    return client.post("/api/v1/predict", files={"file": ("loans.csv", content, "text/csv")}, params={"table": table, **params})


def _save(pairs, table="loan"):
    return client.post("/api/v1/mappings", files=FILE, data={"table": table, "mappings": json.dumps(pairs)})


def test_health_and_predict():
    assert client.get("/api/v1/health").json() == {"status": "ok", "tables": 10, "writes": main.ALLOW_WRITES, "admin": bool(main.ADMIN_PASSWORD)}
    loan = next(t for t in client.get("/api/v1/tables").json() if t["table"] == "loan")
    assert loan["targets"] == ["loan." + c for c in LOAN.columns] and loan["value_accuracy"]["datatype"] > 0.85
    rows = {r["source_column"]: r for r in _predict().json()}
    assert rows["strt_dt"]["target"] == "loan.start_date" and rows["strt_dt"]["datatype"] == "DATE"
    alternatives = rows["strt_dt"]["candidates"]   # runner-ups as data, never the chosen target itself
    assert alternatives and all(c["target"].startswith("loan.") and c["target"] != "loan.start_date" for c in alternatives)
    # one source file, one target table: every prediction is a column of the chosen table, so the
    # copies of loan_id / customer_id in other tables cannot be picked
    assert all(r["target"].startswith("loan.") for r in rows.values())
    rows.pop("flag_cd")
    assert rows["loan_id"]["target"] == "loan.loan_id" and rows["customer_id"]["target"] == "loan.customer_id"
    assert all(r["target"].startswith("payment.") for r in _predict(table="payment").json())
    assert _predict(table="nope").status_code == 404
    # without headers the value model alone still places the column
    blind = _predict(LOAN.to_csv(index=False, header=False).encode(), header=False).json()
    assert blind[3]["source_column"] == "col_3" and blind[3]["target"] == "loan.currency"


def test_bad_uploads_are_refused():
    assert _predict(b"\x00\xff" * 10).status_code == 400
    assert _predict(b"a,b\n").status_code == 400
    assert _predict(b"a\n" + b"x" * (main.MAX_UPLOAD + 1)).status_code == 413


def test_save_review_and_retrain(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", False)   # the defaults, whatever a local .env says
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "")
    pair = [{"source_column": "flag_cd", "target": "loan.status"}]
    assert _save(pair).status_code == 403                                   # saving is off by default
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    assert _save([{"source_column": "strt_dt", "target": "no.such_column"}]).status_code == 422
    assert _save([{"source_column": "strt_dt", "target": "payment.payment_date"}]).status_code == 422  # not the chosen table
    assert _save(pair, table="nope").status_code == 404
    assert _save([{"source_column": "not_in_file", "target": "loan.status"}]).status_code == 422
    assert _save(pair).json() == {"added": 1}

    # review needs the admin to sign in
    assert client.get("/api/v1/mappings").status_code == 401
    assert client.post("/api/v1/login", json={"password": "x"}).status_code == 401  # not configured
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "test-admin-pw")
    assert client.post("/api/v1/login", json={"password": "wrong"}).status_code == 401
    assert client.get("/api/v1/mappings", headers={"Authorization": "Bearer 9999999999.forged"}).status_code == 401
    token = client.post("/api/v1/login", json={"password": "test-admin-pw"}).json()["token"]
    auth = {"Authorization": f"Bearer {token}"}

    row = next(m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_column"] == "flag_cd")
    assert client.patch(f"/api/v1/mappings/{row['id']}", json={"status": "approved"}).status_code == 401
    assert client.patch(f"/api/v1/mappings/{row['id']}", json={"status": "bogus"}, headers=auth).status_code == 422
    assert client.patch(f"/api/v1/mappings/{row['id']}", json={"status": "approved"}, headers=auth).status_code == 200

    # bulk: one call decides many; needs sign-in like the single-row call
    ids = [m["id"] for m in client.get("/api/v1/mappings", headers=auth).json()]
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "rejected"}).status_code == 401
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "bogus"}, headers=auth).status_code == 422
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "rejected"}, headers=auth).json() == {"updated": len(ids), "status": "rejected"}
    assert {m["status"] for m in client.get("/api/v1/mappings", headers=auth).json()} == {"rejected"}
    assert client.post("/api/v1/mappings/status", json={"ids": [row["id"]], "status": "approved"}, headers=auth).status_code == 200

    # the approved pair is applied directly...
    rows = {r["source_column"]: r for r in _predict().json()}
    assert rows["flag_cd"]["target"] == "loan.status" and rows["flag_cd"]["basis"] == "approved earlier"
    other = {r["source_column"]: r for r in _predict(table="payment").json()}
    assert other["flag_cd"]["basis"] == "model"       # an approval for a loan column does not leak into another table

    # ...and retraining learns from the stored file: the same odd values under a header nobody has
    # approved are now recognised by the value model, and the approved header by the header model
    def status(column, header):
        out = main.get_mapper("loan").match(pd.DataFrame({header: ODD}), k=99)
        return float(out[out.target == "loan.status"][column].iloc[0])
    assert status("votes", "zz") < 0.5 and status("name", "flag_cd") < 1.0
    assert client.post("/api/v1/train").status_code == 401
    assert client.post("/api/v1/train", headers=auth).status_code == 200
    assert status("votes", "zz") > 0.8 and status("name", "flag_cd") == 1.0

    # delete: admin only, permanent, and the stored file goes with its last mapping
    left = client.get("/api/v1/mappings", headers=auth).json()
    ids = [m["id"] for m in left if m["source_file"] == "loans.csv"]
    assert ids and client.post("/api/v1/mappings/delete", json={"ids": ids}).status_code == 401
    assert client.post("/api/v1/mappings/delete", json={"ids": ids}, headers=auth).json() == {"deleted": len(ids), "uploads_deleted": 1}
    assert not [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_file"] == "loans.csv"]
    rows = {r["source_column"]: r for r in _predict().json()}
    assert rows["flag_cd"]["basis"] == "model"   # the approval no longer applies as a rule
