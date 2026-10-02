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
    # abbreviated headers are matched to the words they stand for
    # (columns whose values are distinctive: between lookalike dates or amounts the result is too
    # close to call and differs from machine to machine; header_similarity itself is tested in test_core)
    short = LOAN[["loan_id", "booking_branch", "interest_basis"]].set_axis(["ln_id", "bk_brnch", "int_basis"], axis=1)
    got = {r["source_column"]: r["target"] for r in _predict(short.to_csv(index=False).encode()).json()}
    assert got == {"ln_id": "loan.loan_id", "bk_brnch": "loan.booking_branch", "int_basis": "loan.interest_basis"}
    # a header that names a target its values do not look like is followed, and says so
    odd = _predict(LOAN[["principal_amount"]].set_axis(["status"], axis=1).to_csv(index=False).encode()).json()[0]
    assert odd["target"] == "loan.status" and odd["basis"] == "header only"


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
    assert _save(pair).json() == {"added": 1, "values_added": 0}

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


def test_code_values(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "test-admin-pw")
    auth = {"Authorization": "Bearer " + client.post("/api/v1/login", json={"password": "test-admin-pw"}).json()["token"]}

    # the target tells the page which columns are coded and what the codes mean
    loan = next(t for t in client.get("/api/v1/tables").json() if t["table"] == "loan")
    assert loan["coded"]["loan.status"] == "d_LoanStatus" and "loan.loan_id" not in loan["coded"]
    assert {"value": "4", "description": "Active"} in loan["code_lists"]["d_LoanStatus"]

    # a source system that holds labels where the target holds numbers
    labels = automap.synthetic(coded=False)["loan"].head(100)[["loan_id", "status", "currency"]]
    labels.columns = ["ref", "state", "ccy"]
    file = {"file": ("sysa.csv", labels.to_csv(index=False).encode(), "text/csv")}
    rows = {r["source_column"]: r for r in client.post("/api/v1/predict", files=file, params={"table": "loan"}).json()}
    assert rows["state"]["target"] == "loan.status" and rows["ccy"]["target"] == "loan.currency"   # placed by their code lists
    pairs = json.dumps([{"source_column": c, "target": rows[c]["target"]} for c in labels.columns])

    def suggestions(system, f=file, p=pairs):
        r = client.post("/api/v1/value-suggestions", files=f, data={"table": "loan", "mappings": p, "source_system": system})
        return {s["source_column"]: {v["source_value"]: v for v in s["values"]} for s in r.json()}
    got = suggestions("SYS-A")
    assert set(got) == {"state", "ccy"}                                   # only columns mapped to coded targets
    assert got["state"]["ACTIVE"]["target_value"] == "4" and got["state"]["WRITTENOFF"]["target_value"] == "9"
    assert got["ccy"]["USD"]["target_value"] == "840" and got["state"]["ACTIVE"]["count"] == int((labels.state == "ACTIVE").sum())

    # the same data from a system that uses its own numbers: nothing to go on until a crosswalk is approved
    numbers = labels.assign(state=labels.state.map({"ACTIVE": "10", "REPAID": "20", "PENDING": "30", "DEFAULTED": "40", "WRITTENOFF": "50"}))
    nfile = {"file": ("sysb.csv", numbers.to_csv(index=False).encode(), "text/csv")}
    assert suggestions("SYS-B", nfile)["state"]["10"]["target_value"] is None

    def save(system, values):
        return client.post("/api/v1/mappings", files=nfile, data={"table": "loan", "mappings": pairs, "source_system": system,
                                                                   "value_mappings": json.dumps(values)})
    crosswalk = [{"source_column": "state", "source_value": "10", "target_value": "4"},
                 {"source_column": "state", "source_value": "20", "target_value": "5"}]
    assert save("", crosswalk).status_code == 422                          # crosswalks belong to a source system
    assert save("SYS-B", [{"source_column": "state", "source_value": "10", "target_value": "3"}]).status_code == 422  # 3 is not a loan status
    assert save("SYS-B", [{"source_column": "ref", "source_value": "x", "target_value": "4"}]).status_code == 422    # ref is not coded
    assert save("SYS-B", crosswalk).json()["values_added"] == 2 and save("SYS-B", crosswalk).json()["values_added"] == 0
    assert suggestions("SYS-B", nfile)["state"]["10"]["target_value"] is None   # pending: not applied yet

    assert client.get("/api/v1/value-mappings").status_code == 401
    stored = [m for m in client.get("/api/v1/value-mappings", headers=auth).json() if m["source_system"] == "SYS-B"]
    assert {(m["code_name"], m["source_value"], m["target_value"], m["status"]) for m in stored} == {
        ("d_LoanStatus", "10", "4", "pending"), ("d_LoanStatus", "20", "5", "pending")}
    ids = [m["id"] for m in stored]
    assert client.post("/api/v1/value-mappings/status", json={"ids": ids, "status": "approved"}).status_code == 401
    assert client.post("/api/v1/value-mappings/status", json={"ids": ids, "status": "approved"}, headers=auth).status_code == 200
    after = suggestions("SYS-B", nfile)["state"]
    assert after["10"]["target_value"] == "4" and after["10"]["basis"] == "approved earlier" and after["30"]["target_value"] is None
    assert suggestions("SYS-C", nfile)["state"]["10"]["target_value"] is None  # another system's 10 may mean something else

    # export: target headers, chosen codes in place of source values, anything unmapped left alone
    r = client.post("/api/v1/export", files=nfile, data={"table": "loan", "mappings": pairs, "value_mappings": json.dumps(crosswalk)})
    out = pd.read_csv(__import__("io").StringIO(r.text), dtype=str)
    assert r.status_code == 200 and list(out.columns) == ["loan_id", "status", "currency"]
    assert set(out.status[numbers.state.to_numpy() == "10"]) == {"4"} and set(out.status[numbers.state.to_numpy() == "30"]) == {"30"}
    assert out.loan_id.tolist() == numbers.ref.tolist()

    assert client.post("/api/v1/value-mappings/delete", json={"ids": ids}).status_code == 401
    assert client.post("/api/v1/value-mappings/delete", json={"ids": ids}, headers=auth).json() == {"deleted": 2}
    assert suggestions("SYS-B", nfile)["state"]["10"]["target_value"] is None
