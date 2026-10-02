"""python -m pytest -q   (throwaway SQLite file and model folder, not the Postgres in .env)"""
import io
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
FRESH = ("model", "values only")  # a suggestion made without any earlier decision


def _predict(content=SRC, table="loan", system="SYS-A"):
    return client.post("/api/v1/predict", files={"file": ("loans.csv", content, "text/csv")},
                       params={"table": table, "source_system": system})


def _save(pairs, table="loan", system="SYS-A"):
    return client.post("/api/v1/mappings", files=FILE, data={"table": table, "mappings": json.dumps(pairs), "source_system": system})


def _admin(monkeypatch):
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "test-admin-pw")
    return {"Authorization": "Bearer " + client.post("/api/v1/login", json={"password": "test-admin-pw"}).json()["token"]}


def test_health_and_predict():
    assert client.get("/api/v1/health").json() == {"status": "ok", "tables": 10, "writes": main.ALLOW_WRITES, "admin": bool(main.ADMIN_PASSWORD)}
    loan = next(t for t in client.get("/api/v1/tables").json() if t["table"] == "loan")
    assert loan["targets"] == ["loan." + c for c in LOAN.columns] and loan["value_accuracy"]["datatype"] > 0.85
    assert _predict(system=" ").status_code == 422                 # suggestions are per source system
    rows = {r["source_column"]: r for r in _predict().json()}
    assert rows["strt_dt"]["target"] == "loan.start_date" and rows["strt_dt"]["datatype"] == "DATE"
    # the full ranking: every other column of the table, best first, never the chosen target itself
    ranking = rows["strt_dt"]["candidates"]
    assert {c["target"] for c in ranking} == set(loan["targets"]) - {"loan.start_date"}
    assert [c["score"] for c in ranking] == sorted((c["score"] for c in ranking), reverse=True)
    # one source file, one target table: the copies of loan_id / customer_id in other tables cannot be picked
    assert all(r["target"].startswith("loan.") for r in rows.values())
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
    # and a column the value network places with no support from its header says that too
    junk = _predict(pd.DataFrame({"zzq": ["ab cd", "ef gh", "ij kl"] * 20}).to_csv(index=False).encode()).json()[0]
    assert junk["basis"] == "values only"


def test_bad_uploads_are_refused():
    assert _predict(b"\x00\xff" * 10).status_code == 400
    assert _predict(b"a,b\n").status_code == 400
    assert _predict(b"a\n" + b"x" * (main.MAX_UPLOAD + 1)).status_code == 413


def test_save_review_and_retrain(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", False)   # the defaults, whatever a local .env says
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "")
    suggested = _predict().json()
    # the user accepts every suggestion except one, which they change
    pairs = [{"source_column": r["source_column"], "target": "loan.status" if r["source_column"] == "flag_cd" else r["target"]} for r in suggested]
    assert _save(pairs).status_code == 403                                   # saving is off by default
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    assert _save([{"source_column": "strt_dt", "target": "no.such_column"}]).status_code == 422
    assert _save([{"source_column": "strt_dt", "target": "payment.payment_date"}]).status_code == 422  # not the chosen table
    assert _save(pairs, table="nope").status_code == 404
    assert _save([{"source_column": "not_in_file", "target": "loan.status"}]).status_code == 422
    assert _save(pairs, system="").status_code == 422                        # approvals are kept per source system

    # Saving: what the user left as suggested, at or above the table's threshold, is approved on the
    # spot; the rest waits. The server decides this from its own suggestions, not from the request.
    expect_auto = {r["source_column"] for r in suggested
                   if r["source_column"] != "flag_cd" and r["confidence"] >= 0.8 and r["basis"] not in automap.ONE_SIDED}
    saved = _save(pairs).json()
    assert saved == {"added": len(pairs), "auto_approved": len(expect_auto), "pending": len(pairs) - len(expect_auto), "values_added": 0}
    assert len(expect_auto) >= 5 and "loan_id" in expect_auto
    assert _save(pairs).json()["added"] == 0                                 # saving again adds nothing

    # review needs the admin to sign in
    assert client.get("/api/v1/mappings").status_code == 401
    assert client.post("/api/v1/login", json={"password": "x"}).status_code == 401  # not configured
    auth = _admin(monkeypatch)
    assert client.post("/api/v1/login", json={"password": "wrong"}).status_code == 401
    assert client.get("/api/v1/mappings", headers={"Authorization": "Bearer 9999999999.forged"}).status_code == 401

    stored = {m["source_column"]: m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "SYS-A"}
    assert {c for c, m in stored.items() if m["status"] == "auto_approved"} == expect_auto
    assert stored["flag_cd"]["status"] == "pending" and stored["flag_cd"]["confidence"] is None   # changed by the user
    assert stored["loan_id"]["confidence"] >= 0.8

    # an auto-approved mapping is in effect at once for its own source system...
    assert {r["source_column"]: r for r in _predict().json()}["loan_id"]["basis"] == "approved earlier"
    # ...and for another system it is a hint, not a rule
    elsewhere = {r["source_column"]: r for r in _predict(system="SYS-B").json()}
    assert elsewhere["loan_id"]["target"] == "loan.loan_id" and elsewhere["loan_id"]["basis"] == "approved for another source system"
    assert elsewhere["flag_cd"]["basis"] in FRESH                          # pending mappings are not hints

    # the admin sets the threshold per table; none = nothing is approved without the admin
    assert client.put("/api/v1/settings/loan", json={"auto_approve": None}).status_code == 401
    assert client.put("/api/v1/settings/loan", json={"auto_approve": 1.5}, headers=auth).status_code == 422
    assert client.put("/api/v1/settings/nope", json={"auto_approve": 0.9}, headers=auth).status_code == 404
    assert client.put("/api/v1/settings/loan", json={"auto_approve": None}, headers=auth).status_code == 200
    tables = {t["table"]: t["auto_approve"] for t in client.get("/api/v1/tables").json()}
    assert tables["loan"] is None and tables["payment"] == 0.8               # the others keep the default
    held = _save([{"source_column": "currency", "target": "loan.currency"}], system="SYS-C").json()
    assert held["added"] == 1 and held["auto_approved"] == 0 and held["pending"] == 1
    assert client.put("/api/v1/settings/loan", json={"auto_approve": 0.8}, headers=auth).status_code == 200

    # the admin's decisions, singly or in bulk
    flag = stored["flag_cd"]["id"]
    assert client.post("/api/v1/mappings/status", json={"ids": [flag], "status": "approved"}).status_code == 401
    assert client.post("/api/v1/mappings/status", json={"ids": [flag], "status": "auto_approved"}, headers=auth).status_code == 422
    assert client.post("/api/v1/mappings/status", json={"ids": [flag], "status": "approved"}, headers=auth).json() == {"updated": 1, "status": "approved"}
    rows = {r["source_column"]: r for r in _predict().json()}
    assert rows["flag_cd"]["target"] == "loan.status" and rows["flag_cd"]["basis"] == "approved earlier"
    other = {r["source_column"]: r for r in _predict(table="payment").json()}
    assert other["flag_cd"]["basis"] in FRESH       # an approval for a loan column does not leak into another table
    # reversing an auto-approval: the spot-check. Rejected, it is no longer suggested for this system.
    assert client.post("/api/v1/mappings/status", json={"ids": [stored["loan_id"]["id"]], "status": "rejected"}, headers=auth).status_code == 200
    assert {r["source_column"]: r for r in _predict().json()}["loan_id"]["target"] != "loan.loan_id"
    assert client.post("/api/v1/mappings/status", json={"ids": [stored["loan_id"]["id"]], "status": "approved"}, headers=auth).status_code == 200

    # retraining learns from the stored file: the same odd values under a header nobody has approved
    # are now recognised by the value model, and the approved header by the header model
    def status(column, header):
        out = main.get_mapper("loan").match(pd.DataFrame({header: ODD}), k=99)
        return float(out[out.target == "loan.status"][column].iloc[0])
    assert status("votes", "zz") < 0.5 and status("name", "flag_cd") < 1.0
    assert client.post("/api/v1/train").status_code == 401
    assert client.post("/api/v1/train", headers=auth).status_code == 200
    assert status("votes", "zz") > 0.8 and status("name", "flag_cd") == 1.0

    # delete: admin only, permanent, and the stored file goes with its last mapping
    ids = [m["id"] for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_file"] == "loans.csv"]
    assert ids and client.post("/api/v1/mappings/delete", json={"ids": ids}).status_code == 401
    assert client.post("/api/v1/mappings/delete", json={"ids": ids}, headers=auth).json() == {"deleted": len(ids), "uploads_deleted": 1}
    assert not [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_file"] == "loans.csv"]
    assert {r["source_column"]: r for r in _predict().json()}["flag_cd"]["basis"] in FRESH   # the approval no longer applies


def test_code_values(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)

    # the target tells the page which columns are coded and what the codes mean
    loan = next(t for t in client.get("/api/v1/tables").json() if t["table"] == "loan")
    assert loan["coded"]["loan.status"] == "d_LoanStatus" and "loan.loan_id" not in loan["coded"]
    assert {"value": "4", "description": "Active"} in loan["code_lists"]["d_LoanStatus"]

    # a source system that holds labels where the target holds numbers
    labels = automap.synthetic(coded=False)["loan"].head(100)[["loan_id", "status", "currency"]]
    labels.columns = ["ref", "state", "ccy"]
    rows = {r["source_column"]: r for r in _predict(labels.to_csv(index=False).encode(), system="SYS-V").json()}
    assert rows["state"]["target"] == "loan.status" and rows["ccy"]["target"] == "loan.currency"   # placed by their code lists
    pairs = json.dumps([{"source_column": c, "target": rows[c]["target"]} for c in labels.columns])

    def upload(frame, name):
        return {"file": (name, frame.to_csv(index=False).encode(), "text/csv")}

    def suggestions(system, f):
        r = client.post("/api/v1/value-suggestions", files=f, data={"table": "loan", "mappings": pairs, "source_system": system})
        return {s["source_column"]: {v["source_value"]: v for v in s["values"]} for s in r.json()}
    got = suggestions("SYS-V", upload(labels, "sysv.csv"))
    assert set(got) == {"state", "ccy"}                                   # only columns mapped to coded targets
    assert got["state"]["ACTIVE"]["target_value"] == "4" and got["state"]["WRITTENOFF"]["target_value"] == "9"
    assert got["ccy"]["USD"]["target_value"] == "840" and got["state"]["ACTIVE"]["count"] == int((labels.state == "ACTIVE").sum())

    # the same data from a system that uses its own numbers: nothing to go on until a crosswalk is approved
    numbers = labels.assign(state=labels.state.map({"ACTIVE": "10", "REPAID": "20", "PENDING": "30", "DEFAULTED": "40", "WRITTENOFF": "50"}))
    nfile = upload(numbers, "sysw.csv")
    assert suggestions("SYS-W", nfile)["state"]["10"]["target_value"] is None

    def save(system, values):
        return client.post("/api/v1/mappings", files=nfile, data={"table": "loan", "mappings": pairs, "source_system": system,
                                                                   "value_mappings": json.dumps(values)})
    crosswalk = [{"source_column": "state", "source_value": "10", "target_value": "4"},
                 {"source_column": "state", "source_value": "20", "target_value": "5"}]
    assert save("", crosswalk).status_code == 422                          # crosswalks belong to a source system
    assert save("SYS-W", [{"source_column": "state", "source_value": "10", "target_value": "3"}]).status_code == 422  # 3 is not a loan status
    assert save("SYS-W", [{"source_column": "ref", "source_value": "x", "target_value": "4"}]).status_code == 422    # ref is not coded
    assert save("SYS-W", crosswalk).json()["values_added"] == 2 and save("SYS-W", crosswalk).json()["values_added"] == 0
    assert suggestions("SYS-W", nfile)["state"]["10"]["target_value"] is None   # code values always wait for the admin

    assert client.get("/api/v1/value-mappings").status_code == 401
    stored = [m for m in client.get("/api/v1/value-mappings", headers=auth).json() if m["source_system"] == "SYS-W"]
    assert {(m["code_name"], m["source_value"], m["target_value"], m["status"]) for m in stored} == {
        ("d_LoanStatus", "10", "4", "pending"), ("d_LoanStatus", "20", "5", "pending")}
    ids = [m["id"] for m in stored]
    assert client.post("/api/v1/value-mappings/status", json={"ids": ids, "status": "approved"}).status_code == 401
    assert client.post("/api/v1/value-mappings/status", json={"ids": ids, "status": "approved"}, headers=auth).status_code == 200
    after = suggestions("SYS-W", nfile)["state"]
    assert after["10"]["target_value"] == "4" and after["10"]["basis"] == "approved earlier" and after["30"]["target_value"] is None
    assert suggestions("SYS-X", nfile)["state"]["10"]["target_value"] is None  # another system's 10 may mean something else

    # export: target headers, chosen codes in place of source values, anything unmapped left alone
    r = client.post("/api/v1/export", files=nfile, data={"table": "loan", "mappings": pairs, "value_mappings": json.dumps(crosswalk)})
    out = pd.read_csv(io.StringIO(r.text), dtype=str)
    assert r.status_code == 200 and list(out.columns) == ["loan_id", "status", "currency"]
    assert set(out.status[numbers.state.to_numpy() == "10"]) == {"4"} and set(out.status[numbers.state.to_numpy() == "30"]) == {"30"}
    assert out.loan_id.tolist() == numbers.ref.tolist()

    assert client.post("/api/v1/value-mappings/delete", json={"ids": ids}).status_code == 401
    assert client.post("/api/v1/value-mappings/delete", json={"ids": ids}, headers=auth).json() == {"deleted": 2}
    assert suggestions("SYS-W", nfile)["state"]["10"]["target_value"] is None
