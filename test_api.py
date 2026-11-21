"""python -m pytest -q   (throwaway SQLite file and model folder, not the Postgres in .env)"""
import io
import json
import os
import tempfile
import time

_tmp = tempfile.mkdtemp()
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_tmp, "test.db").replace("\\", "/"))
os.environ["LIQ_MODEL_DIR"] = os.path.join(_tmp, "model")

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as main
import automap
import bench
import planner

client = TestClient(main.app)
LOAN = automap.synthetic()["loan"].head(100)
ODD = [f"@@{i:04d}@@" for i in range(len(LOAN))]
# every loan column but status (start_date under an abbreviated header), plus a column of odd codes
SRC = LOAN.drop(columns="status").rename(columns={"start_date": "strt_dt"}).assign(flag_cd=ODD)
FRESH = ("model", "values only", "header only")  # a suggestion made without any earlier decision


def _csv(frame, name="loans.csv"):
    return {"file": (name, frame if isinstance(frame, bytes) else frame.to_csv(index=False).encode(), "text/csv")}


def _tables(*specs):
    """The `tables` field of a request: one (table, assignments[, code values[, structure]]) per target table."""
    out = []
    for table, assignments, *rest in specs:
        out.append({"table": table, "assignments": assignments, "value_mappings": list(rest[0]) if rest else [], **(rest[1] if len(rest) > 1 else {})})
    return json.dumps(out)


def _plan(frame=SRC, table="loan", system="SYS-A", tables=""):
    return client.post("/api/v1/plan", files=_csv(frame), data={"table": table, "source_system": system, "tables": tables})


def _by_target(frame=SRC, table="loan", system="SYS-A"):
    return {a["target"]: a for a in _plan(frame, table, system).json()["assignments"]}


def _pick(assignments):
    """What the page sends back: the assignment itself, without what the server computed about it."""
    return [{k: a[k] for k in ("target", "rule", "sources", "params")} for a in assignments]


def _save(assignments, frame=SRC, table="loan", system="SYS-A", values=()):
    return client.post("/api/v1/mappings", files=_csv(frame), data={
        "table": table, "tables": _tables((table, assignments, values)), "source_system": system})


def _admin(monkeypatch):
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "test-admin-pw")
    return {"Authorization": "Bearer " + client.post("/api/v1/login", json={"password": "test-admin-pw"}).json()["token"]}


def test_health_and_plan():
    assert client.get("/api/v1/health").json() == {"status": "ok", "tables": 12, "writes": main.ALLOW_WRITES, "admin": bool(main.ADMIN_PASSWORD), "describe": False, "logical_names": False, "model_run": main._run()}
    loan = next(t for t in client.get("/api/v1/tables").json() if t["table"] == "loan")
    assert loan["targets"] == ["loan." + c for c in LOAN.columns]
    assert "loan.loan_id" in loan["mandatory"] and "loan.booking_branch" not in loan["mandatory"]
    catalogue = client.get("/api/v1/rules").json()
    assert {"copy", "first_word", "join", "date", "constant"} <= {r["rule"] for r in catalogue["rules"]} and "DD/MM/YYYY" in catalogue["date_formats"]

    assert _plan(system=" ").status_code == 422                 # suggestions are per source system
    assert _plan(table="nope").status_code == 404
    plan = _plan().json()
    filled = {a["target"]: a for a in plan["assignments"]}
    assert len(filled) == len(plan["assignments"])              # each target is filled at most once...
    used = [c for a in plan["assignments"] for c in a["sources"]]
    # ...and each source column used once, except the column of odd codes: nothing it could fill scores enough to place it
    assert sorted(used) == sorted(c for c in SRC.columns if c != "flag_cd") and plan["unused"] == ["flag_cd"] and "loan.status" in plan["unfilled"]
    assert filled["loan.start_date"]["sources"] == ["strt_dt"] and filled["loan.loan_id"]["sources"] == ["loan_id"]
    assert filled["loan.loan_id"]["sample"] == LOAN.loan_id.head(3).tolist() and filled["loan.loan_id"]["misfits"]["count"] == 0
    assert all(t.startswith("loan.") for t in filled)           # only the chosen table's columns
    assert all(a["target"].startswith("payment.") for a in _plan(table="payment").json()["assignments"])
    # the ranking: for a target, every source column, best first (a distinctive target: between the
    # date columns the order is too close to call and differs with the machine and the training split)
    ranking = plan["ranking"]["loan.loan_id"]
    assert {r["source"] for r in ranking} == set(SRC.columns) and ranking[0]["source"] == "loan_id"
    assert [r["score"] for r in ranking] == sorted((r["score"] for r in ranking), reverse=True)
    assert {s["name"] for s in plan["sources"]} == set(SRC.columns)

    # abbreviated headers are matched to the words they stand for
    # (columns whose values are distinctive: between lookalike dates or amounts the result is too
    # close to call and differs from machine to machine; header_similarity itself is tested in test_core)
    short = LOAN[["loan_id", "booking_branch", "interest_basis"]].set_axis(["ln_id", "bk_brnch", "int_basis"], axis=1)
    got = {a["sources"][0]: a["target"] for a in _plan(short).json()["assignments"]}
    assert got == {"ln_id": "loan.loan_id", "bk_brnch": "loan.booking_branch", "int_basis": "loan.interest_basis"}
    # a header that names a target its values do not look like is followed, and says so
    odd = _by_target(LOAN[["principal_amount"]].set_axis(["status"], axis=1))["loan.status"]
    assert odd["sources"] == ["status"] and odd["basis"] == "header only"
    # and a column the value network places with no support from its header says that too
    junk = _plan(pd.DataFrame({"zzq": ["ab cd", "ef gh", "ij kl"] * 20})).json()["assignments"][0]
    assert junk["basis"] == "values only"
    # more source columns than the table has room for: the weakest is left over, and reported
    crowded = _plan(SRC.assign(status=LOAN.status)).json()
    assert crowded["unused"] == ["flag_cd"] and crowded["unfilled"] == []
    assert _plan().json()["fits_none"] == []   # no families confirmed: nothing held against one


def test_source_objects_are_listed_by_name():
    got = client.get("/api/v1/source-objects").json()
    assert {"object", "name"} == set(got[0]) and any(o["object"] == "source_document_details" for o in got)


def test_bad_uploads_are_refused():
    assert _plan(b"\x00\xff" * 10).status_code == 400
    assert _plan(b"a,b\n").status_code == 400
    assert _plan(b"a\n" + b"x" * (main.MAX_UPLOAD + 1)).status_code == 413


def test_split_join_and_reformat():
    """A CRM extract against the contact table: a full name to split, address lines to join, a date
    in another format."""
    c = automap.synthetic(coded=False, seed=5)["contact"].head(120).reset_index(drop=True)
    lines = c.address.str.split(", ", expand=True)
    names = (c.first_name + " " + c.middle_name.fillna("") + " " + c.last_name).str.replace("  ", " ")
    names[0], names[1] = "Smith, John", "Cher"                    # two rows a name-splitting rule cannot fit
    crm = pd.DataFrame({
        "contact_ref": c.contact_id, "cust_no": c.customer_id, "full_name": names, "title": c.job_title, "e_mail": c.email,
        "tel": c.phone, "addr_line1": lines[0], "addr_line2": lines[1], "addr_line3": lines[2],
        "dob": pd.to_datetime(c.birth_date).dt.strftime("%d/%m/%Y"), "ctry": c.country_code, "main_contact": c.primary_flag,
        "created": c.created_on})
    plan = _plan(crm, table="contact", system="CRM").json()
    got = {a["target"].split(".")[1]: a for a in plan["assignments"]}
    assert plan["unused"] == [] and plan["unfilled"] == []
    # split: one source column feeds three targets, each by its own rule
    assert [(got[t]["rule"], got[t]["sources"]) for t in ("first_name", "middle_name", "last_name")] == [
        ("first_word", ["full_name"]), ("middle_words", ["full_name"]), ("last_word", ["full_name"])]
    assert got["first_name"]["misfits"] == {"count": 2, "rows": 120, "examples": ["Smith, John", "Cher"]}   # applied, and reported
    # join: numbered siblings into the one target, with the separator the target uses
    assert got["address"]["rule"] == "join" and got["address"]["sources"] == ["addr_line1", "addr_line2", "addr_line3"]
    assert got["address"]["params"] == {"separator": ", "} and got["address"]["sample"][0] == c.address[0]
    # reformat: the source's date style is read and turned into the target's
    assert got["birth_date"]["rule"] == "date" and got["birth_date"]["params"] == {"format": "DD/MM/YYYY"}
    assert got["birth_date"]["sample"][0] == c.birth_date[0] and got["created_on"]["rule"] == "copy"

    # the reviewer edits a rule and asks what it would produce
    def preview(assignments):
        return client.post("/api/v1/preview", files=_csv(crm), data={"tables": _tables(("contact", assignments))})
    town = {"target": "contact.last_name", "rule": "split_part", "sources": ["addr_line2"], "params": {"delimiter": " ", "index": 9}}
    seen = preview([town]).json()[0]
    assert seen["target"] == "contact.last_name" and seen["misfits"]["count"] == 120           # no ninth word anywhere
    assert preview([{**town, "rule": "explode"}]).status_code == 422
    assert preview([{**town, "sources": ["nope"]}]).status_code == 422
    assert preview([{**town, "sources": ["addr_line1", "addr_line2"]}]).status_code == 422     # split reads one column
    assert preview([{**town, "params": {"delimiter": " ", "index": "x"}}]).status_code == 422
    assert preview([town, town]).status_code == 422                                           # a target is filled once

    # the file in the target's shape: target columns in target order, each produced by its rule
    r = client.post("/api/v1/export", files=_csv(crm), data={"tables": _tables(("contact", _pick(plan["assignments"])))})
    out = pd.read_csv(io.StringIO(r.text), dtype=str).fillna("")
    assert list(out.columns) == list(automap.synthetic()["contact"].columns)
    assert out.address.tolist() == c.address.tolist() and out.birth_date.tolist() == c.birth_date.tolist()
    assert out.first_name[2:].tolist() == c.first_name[2:].tolist() and out.first_name[0] == "Smith,"   # a misfit gets the rule's best effort


def test_save_review_and_retrain(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", False)   # the defaults, whatever a local .env says
    monkeypatch.setattr(main, "ADMIN_PASSWORD", "")
    suggested = _plan().json()["assignments"]
    assert "loan.status" not in {a["target"] for a in suggested}               # the odd codes look like nothing: left for the reviewer
    by_hand = {"target": "loan.status", "rule": "copy", "sources": ["flag_cd"], "params": {}}
    # the reviewer places that column by hand and accepts every suggestion except one, whose rule they change
    chosen = _pick(suggested) + [by_hand]
    branch = next(a for a in chosen if a["target"] == "loan.booking_branch")
    branch["rule"] = "upper"
    assert _save(chosen).status_code == 403                                   # saving is off by default
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    one = [a for a in chosen if a["target"] == "loan.loan_id"]
    assert _save([{**one[0], "target": "no.such_column"}]).status_code == 422
    assert _save([{**one[0], "target": "payment.payment_date"}]).status_code == 422   # not the chosen table
    assert _save([{**one[0], "sources": ["not_in_file"]}]).status_code == 422
    assert _save(chosen, table="nope").status_code == 404
    assert _save(chosen, system="").status_code == 422                        # approvals are kept per source system
    left_out = _save(one)
    assert left_out.status_code == 422 and "every source column" in left_out.json()["detail"]

    # Saving: what the reviewer left as suggested, at or above the table's threshold and backed by
    # both header and values, is approved on the spot; the rest waits. The server decides this from
    # its own plan, not from the request.
    expect_auto = {a["target"] for a in suggested
                   if a["target"] != "loan.booking_branch" and a["confidence"] >= 0.8 and a["basis"] not in automap.ONE_SIDED}
    # loan.status is declared a whole number and the odd codes are not: nothing is saved until each has a target code
    unfit = _save(chosen)
    assert unfit.status_code == 422 and "status in 100 rows (not a whole number)" in unfit.json()["detail"]
    codes = [{"target": "loan.status", "source_value": v, "target_value": "4"} for v in ODD]
    saved = _save(chosen, values=codes).json()
    assert saved == {"added": len(chosen), "auto_approved": len(expect_auto), "pending": len(chosen) - len(expect_auto), "values_added": len(ODD),
                     "structure_added": 1, "not_migrated_added": 0}                               # that this file feeds loan is stored too
    assert len(expect_auto) >= 5 and "loan.loan_id" in expect_auto
    assert _save(chosen, values=codes).json()["added"] == 0                   # saving again adds nothing
    # what was suggested is kept beside what was saved, with the training run that suggested it
    kept = [s for s in main.db.shown() if s["source_system"] == "SYS-A"]
    assert len(kept) == 2 and kept[0]["model_run"] == client.get("/api/v1/health").json()["model_run"] != ""
    assert {a["target"] for a in kept[0]["plan"]["shown"]} == {a["target"] for a in suggested}
    assert next(a for a in kept[0]["plan"]["saved"] if a["target"] == "loan.booking_branch")["rule"] == "upper"

    # review needs the admin to sign in
    assert client.get("/api/v1/mappings").status_code == 401
    assert client.post("/api/v1/login", json={"password": "x"}).status_code == 401  # not configured
    auth = _admin(monkeypatch)
    assert client.post("/api/v1/login", json={"password": "wrong"}).status_code == 401
    assert client.get("/api/v1/mappings", headers={"Authorization": "Bearer 9999999999.forged"}).status_code == 401

    stored = {m["target"]: m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "SYS-A"}
    assert {t for t, m in stored.items() if m["status"] == "auto_approved"} == expect_auto
    changed = stored["loan.booking_branch"]
    assert (changed["status"], changed["confidence"], changed["rule"], changed["sources"]) == ("pending", None, "upper", ["booking_branch"])
    assert stored["loan.loan_id"]["confidence"] >= 0.8 and stored["loan.loan_id"]["rule"] == "copy"

    # anyone can look up what a source system has saved and where it stands, but only read it
    systems = {s["source_system"]: s for s in client.get("/api/v1/source-systems").json()}
    assert systems["SYS-A"]["mappings"] == len(chosen)
    mine = client.get("/api/v1/saved", params={"source_system": "SYS-A"}).json()
    assert {m["target"]: m["status"] for m in mine["mappings"]} == {t: m["status"] for t, m in stored.items()}
    assert all("id" not in m for m in mine["mappings"]) and len(mine["code_values"]) == len(ODD)
    assert client.get("/api/v1/saved", params={"source_system": "NOBODY"}).json()["mappings"] == []
    assert client.get("/api/v1/saved", params={"source_system": " "}).status_code == 422
    # the same as a mapping specification in Excel: every column of the table, filled or not, with its rule in words
    book = client.get("/api/v1/saved/specification", params={"source_system": "SYS-A"})
    assert book.status_code == 200 and "mapping_specification_SYS-A.xlsx" in book.headers["content-disposition"]
    sheets = pd.read_excel(io.BytesIO(book.content), sheet_name=None, dtype=str, keep_default_na=False)
    assert list(sheets) == ["Mappings", "Not migrated", "Code values", "Table choices", "About"]
    spec = sheets["Mappings"].set_index("Target column")
    assert len(spec) == len(main.get_mapper("loan").targets) and set(spec["Target table"]) == {"loan"}
    assert spec.loc["booking_branch", "How it is filled"] == "booking_branch, in upper case" and spec.loc["booking_branch", "Status"] == "pending"
    assert spec.loc["loan_id", "Status"] == "auto_approved" and spec.loc["loan_id", "Key"] == "Y" and spec.loc["status", "Code list"] == "d_LoanStatus"
    assert len(sheets["Code values"]) == len(ODD) and sheets["Code values"]["Meaning"][0] == "Active" and sheets["Table choices"]["Rows"][0] == "every row"
    assert client.get("/api/v1/saved/specification", params={"source_system": "NOBODY"}).status_code == 404

    # an auto-approved mapping is in effect at once for its own source system...
    assert _by_target()["loan.loan_id"]["basis"] == "approved earlier"
    # ...and for another system it is a hint, not a rule; pending mappings are not hints
    elsewhere = _by_target(system="SYS-B")
    assert elsewhere["loan.loan_id"]["sources"] == ["loan_id"] and elsewhere["loan.loan_id"]["basis"] == "approved for another source system"
    assert elsewhere["loan.booking_branch"]["basis"] in FRESH and elsewhere["loan.booking_branch"]["rule"] == "copy"

    # the admin sets the threshold per table; none = nothing is approved without the admin
    assert client.put("/api/v1/settings/loan", json={"auto_approve": None}).status_code == 401
    assert client.put("/api/v1/settings/loan", json={"auto_approve": 1.5}, headers=auth).status_code == 422
    assert client.put("/api/v1/settings/nope", json={"auto_approve": 0.9}, headers=auth).status_code == 404
    assert client.put("/api/v1/settings/loan", json={"auto_approve": None}, headers=auth).status_code == 200
    tables = {t["table"]: t["auto_approve"] for t in client.get("/api/v1/tables").json()}
    assert tables["loan"] is None and tables["payment"] == 0.8               # the others keep the default
    held = _save(_pick(_plan(system="SYS-C").json()["assignments"]) + [by_hand], system="SYS-C", values=codes).json()
    assert held["added"] == len(chosen) and held["auto_approved"] == 0
    assert client.put("/api/v1/settings/loan", json={"auto_approve": 0.8}, headers=auth).status_code == 200

    # the admin's decisions, singly or in bulk
    ids = [stored["loan.status"]["id"], changed["id"]]
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "approved"}).status_code == 401
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "auto_approved"}, headers=auth).status_code == 422
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "approved"}, headers=auth).json() == {"updated": 2, "status": "approved"}
    now = _by_target()
    assert now["loan.status"]["sources"] == ["flag_cd"] and now["loan.status"]["basis"] == "approved earlier"
    # an approved rule that is not a plain copy comes back as that rule
    assert (now["loan.booking_branch"]["rule"], now["loan.booking_branch"]["basis"]) == ("upper", "approved earlier")
    assert all(a["basis"] in FRESH for a in _plan(table="payment").json()["assignments"])   # nothing leaks into another table
    # reversing an auto-approval: the spot-check. Rejected, it is no longer suggested for this system.
    loan_id = stored["loan.loan_id"]["id"]
    assert client.post("/api/v1/mappings/status", json={"ids": [loan_id], "status": "rejected"}, headers=auth).status_code == 200
    assert _by_target().get("loan.loan_id", {}).get("sources") != ["loan_id"]
    assert client.post("/api/v1/mappings/status", json={"ids": [loan_id], "status": "approved"}, headers=auth).status_code == 200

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
    assert _by_target()["loan.status"]["basis"] in FRESH                     # the approval no longer applies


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
    full = _plan(labels, system="SYS-V").json()
    plan = {a["target"]: a for a in full["assignments"]}
    assert plan["loan.status"]["sources"] == ["state"] and plan["loan.currency"]["sources"] == ["ccy"]   # placed by their code lists

    # Three columns cannot fill a loan: the target insists on four more. Saving is refused until
    # each is given a constant, which reads no source column.
    assert full["mandatory_unfilled"] == ["loan.facility_id", "loan.customer_id", "loan.principal_amount", "loan.start_date"]
    short = _save(_pick(plan.values()), frame=labels, system="SYS-V")
    assert short.status_code == 422 and "mandatory" in short.json()["detail"]
    constants = [{"target": t, "rule": "constant", "sources": [], "params": {"value": v}} for t, v in
                 zip(full["mandatory_unfilled"], ["FAC-000001", "C00000001", "0.00", "2024-01-01"])]
    assert _save(_pick(plan.values()) + [{**constants[0], "params": {"value": " "}}] + constants[1:], frame=labels, system="SYS-V").status_code == 422
    assert _save(_pick(plan.values()) + [{**constants[0], "sources": ["ref"]}] + constants[1:], frame=labels, system="SYS-V").status_code == 422
    assignments = json.dumps(_pick(plan.values()) + constants)

    def suggestions(system, frame):
        r = client.post("/api/v1/value-suggestions", files=_csv(frame), data={"tables": _tables(("loan", json.loads(assignments))), "source_system": system})
        return {s["target"]: {v["source_value"]: v for v in s["values"]} for s in r.json()}
    got = suggestions("SYS-V", labels)
    # ACTIVE and USD will not go into columns declared whole numbers: saving waits until each label has its code
    unfit = _save(json.loads(assignments), frame=labels, system="SYS-V")
    assert unfit.status_code == 422 and "status in 100 rows (not a whole number)" in unfit.json()["detail"] and "currency" in unfit.json()["detail"]
    coded = lambda target: [{"target": target, "source_value": v, "target_value": s["target_value"]} for v, s in got[target].items()]
    first = _save(json.loads(assignments), frame=labels, system="SYS-V", values=coded("loan.status") + coded("loan.currency")).json()
    assert first["added"] == 7 and first["pending"] >= 4                    # what a reviewer typed always waits for the admin
    assert set(got) == {"loan.status", "loan.currency"}                   # only coded targets
    status = got["loan.status"]
    assert status["ACTIVE"]["target_value"] == "4" and status["WRITTENOFF"]["target_value"] == "9"
    assert got["loan.currency"]["USD"]["target_value"] == "840" and status["ACTIVE"]["count"] == int((labels.state == "ACTIVE").sum())

    # the same data from a system that uses its own numbers: nothing to go on until a crosswalk is approved
    numbers = labels.assign(state=labels.state.map({"ACTIVE": "10", "REPAID": "20", "PENDING": "30", "DEFAULTED": "40", "WRITTENOFF": "50"}))
    assert suggestions("SYS-W", numbers)["loan.status"]["10"]["target_value"] is None

    def save(system, values):  # the currencies are still labels, and keep the codes suggested for them
        return _save(json.loads(assignments), frame=numbers, system=system, values=values + coded("loan.currency"))
    crosswalk = [{"target": "loan.status", "source_value": "10", "target_value": "4"},
                 {"target": "loan.status", "source_value": "20", "target_value": "5"}]
    assert save("", crosswalk).status_code == 422                          # crosswalks belong to a source system
    assert save("SYS-W", [{"target": "loan.status", "source_value": "10", "target_value": "3"}]).status_code == 422  # 3 is not a loan status
    assert save("SYS-W", [{"target": "loan.loan_id", "source_value": "x", "target_value": "4"}]).status_code == 422  # loan_id is not coded
    assert save("SYS-W", crosswalk).json()["values_added"] == 2 + len(got["loan.currency"]) and save("SYS-W", crosswalk).json()["values_added"] == 0
    assert suggestions("SYS-W", numbers)["loan.status"]["10"]["target_value"] is None   # code values always wait for the admin

    assert client.get("/api/v1/value-mappings").status_code == 401
    stored = [m for m in client.get("/api/v1/value-mappings", headers=auth).json() if m["source_system"] == "SYS-W" and m["code_name"] == "d_LoanStatus"]
    assert {(m["code_name"], m["source_value"], m["target_value"], m["status"]) for m in stored} == {
        ("d_LoanStatus", "10", "4", "pending"), ("d_LoanStatus", "20", "5", "pending")}
    ids = [m["id"] for m in stored]
    assert client.post("/api/v1/value-mappings/status", json={"ids": ids, "status": "approved"}).status_code == 401
    assert client.post("/api/v1/value-mappings/status", json={"ids": ids, "status": "approved"}, headers=auth).status_code == 200
    after = suggestions("SYS-W", numbers)["loan.status"]
    assert after["10"]["target_value"] == "4" and after["10"]["basis"] == "approved earlier" and after["30"]["target_value"] is None
    assert suggestions("SYS-X", numbers)["loan.status"]["10"]["target_value"] is None  # another system's 10 may mean something else

    # export: the target's columns in the target's order, chosen codes in place of source values, anything unmapped left alone
    r = client.post("/api/v1/export", files=_csv(numbers), data={"tables": _tables(("loan", json.loads(assignments), crosswalk))})
    out = pd.read_csv(io.StringIO(r.text), dtype=str)
    assert r.status_code == 200 and list(out.columns) == ["loan_id", "facility_id", "customer_id", "currency", "principal_amount", "start_date", "status"]
    assert set(out.facility_id) == {"FAC-000001"} and set(out.start_date) == {"2024-01-01"}       # the constants, on every row
    assert set(out.status[numbers.state.to_numpy() == "10"]) == {"4"} and set(out.status[numbers.state.to_numpy() == "30"]) == {"30"}
    assert out.loan_id.tolist() == numbers.ref.tolist()

    assert client.post("/api/v1/value-mappings/delete", json={"ids": ids}).status_code == 401
    assert client.post("/api/v1/value-mappings/delete", json={"ids": ids}, headers=auth).json() == {"deleted": 2}
    assert suggestions("SYS-W", numbers)["loan.status"]["10"]["target_value"] is None

    # an approved constant comes back for this source system like any other approved rule
    mine = [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "SYS-V" and m["rule"] == "constant"]
    assert len(mine) == 4 and all(m["status"] == "pending" and m["sources"] == [] for m in mine)
    assert client.post("/api/v1/mappings/status", json={"ids": [m["id"] for m in mine], "status": "approved"}, headers=auth).status_code == 200
    again = _plan(labels, system="SYS-V").json()
    kept = {a["target"]: a for a in again["assignments"]}["loan.facility_id"]
    assert again["mandatory_unfilled"] == [] and (kept["rule"], kept["params"], kept["basis"]) == ("constant", {"value": "FAC-000001"}, "approved earlier")

    # the same mapping as SQL for the ETL team: one INSERT ... SELECT from the staging table
    def sql(staging):
        return client.post("/api/v1/sql", files=_csv(numbers), data={
            "tables": _tables(("loan", json.loads(assignments), crosswalk)), "staging_table": staging, "source_system": "SYS-W"})
    text = sql("stg_loans").text
    assert "INSERT INTO loan (" in text and "Source system: SYS-W" in text
    # loan_id is the table's key: one row per key, none for a blank one
    assert "SELECT DISTINCT" in text and text.rstrip().endswith("FROM stg_loans\nWHERE NULLIF(TRIM(\"ref\"), '') IS NOT NULL;")
    assert "WHEN '10' THEN '4'" in text and "'FAC-000001' AS facility_id" in text and 'CAST(NULLIF(TRIM(\'2024-01-01\'), \'\') AS DATE) AS start_date' in text
    assert '"ref" AS loan_id' in text
    assert "status: uses code list d_LoanStatus, and 3 values in the file have no target code (e.g. '30', '40', '50')" in text  # 10 and 20 are mapped
    assert sql("stg; DROP TABLE loan").status_code == 422


def _duck(script, staging, tables):
    """Run a generated script in DuckDB against the file as a staging table; {table: what was inserted}."""
    import duckdb
    con = duckdb.connect()
    con.register("frame", staging)
    con.execute("CREATE TABLE stg AS SELECT * FROM frame")
    for t, columns in tables.items():
        types = main.get_mapper(t).datatypes
        con.execute(f"CREATE TABLE {t} (" + ", ".join(f"{c} {types[f'{t}.{c}']}" for c in columns) + ")")
    con.execute(script)
    return {t: con.execute(f"SELECT * FROM {t}").df() for t in tables}


def _zip(response):
    import zipfile
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        return {name[:-4]: pd.read_csv(z.open(name), dtype=str).fillna("") for name in z.namelist()}


def test_one_file_several_tables(monkeypatch):
    """A wide file: one row per loan, with the customer's details repeated on every row."""
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    T = automap.synthetic()
    keys = {t["table"]: t["keys"] for t in client.get("/api/v1/tables").json()}
    assert keys["loan"] == ["loan.loan_id"] and keys["customer"] == ["customer.customer_id"]

    wide = T["loan"].head(100).merge(T["customer"][["customer_id", "legal_name", "customer_type", "country_code", "kyc_status", "tax_id"]], on="customer_id")
    wide = pd.concat([wide, wide.head(10).assign(loan_id=lambda d: d.loan_id.str[:-1] + "X")], ignore_index=True)   # ten customers are certainly repeated
    customers = wide.customer_id.nunique()

    # the tables are suggested from the column names: shared names (customer_id, currency) count for no one
    found = client.post("/api/v1/suggest", files=_csv(wide), data={"source_system": "WIDE"}).json()
    assert [t["table"] for t in found["tables"] if t["suggested"]] == ["loan", "customer"] and found["rows"] == 110
    assert {"legal_name", "kyc_status"} <= set(found["tables"][1]["own"]) and "customer_id" not in found["tables"][1]["own"]
    assert client.post("/api/v1/suggest", files=_csv(wide), data={"source_system": " "}).status_code == 422

    # each table is planned from the columns that are its own, plus the ones it shares
    both = _tables(("loan", []), ("customer", []))
    plans = {t: _plan(wide, t, "WIDE", both).json() for t in ("loan", "customer")}
    assert set(plans["customer"]["offered"]) == {"customer_id", "legal_name", "customer_type", "country_code", "kyc_status", "tax_id"}
    assert "legal_name" not in plans["loan"]["offered"] and "customer_id" in plans["loan"]["offered"]
    got = {a["target"]: a["sources"] for p in plans.values() for a in p["assignments"]}
    assert got["customer.legal_name"] == ["legal_name"] and got["customer.customer_id"] == got["loan.customer_id"] == ["customer_id"]
    assert all(p["mandatory_unfilled"] == [] for p in plans.values())
    assert _plan(wide, "payment", "WIDE", both).status_code == 422          # not among the tables of the request
    assert _plan(wide, "loan", "WIDE", _tables(("loan", []), ("loan", []))).status_code == 422

    def send(path, frame=wide, **extra):
        spec = _tables(*[(t, _pick(p["assignments"])) for t, p in plans.items()])
        return client.post(f"/api/v1/{path}", files=_csv(frame, "wide.csv"), data={"tables": spec, **extra})

    # one row per key: the customer rows collapse to one per customer
    report = send("check").json()
    loan, customer = report["tables"]
    assert report["unused"] == [] and (loan["rows"], loan["written"], loan["duplicates"]) == (110, 110, 0)
    assert (customer["rows"], customer["written"], customer["duplicates"], customer["conflicts"]) == (110, customers, 110 - customers, 0)
    files = _zip(send("export"))
    assert list(files) == ["loan", "customer"] and len(files["loan"]) == 110
    assert len(files["customer"]) == customers and files["customer"].customer_id.is_unique

    # the SQL says the same: both statements run against the file give the same rows
    script = send("sql", staging_table="stg", source_system="WIDE").text
    assert script.count("INSERT INTO") == 2 and "One row per key (customer_id)" in script
    ran = _duck(script, wide, {t: list(f.columns) for t, f in files.items()})
    assert len(ran["loan"]) == 110 and sorted(ran["customer"].customer_id) == sorted(files["customer"].customer_id)
    assert sorted(ran["customer"].legal_name) == sorted(files["customer"].legal_name)

    # a row without the key gives no row for that table, and is counted
    holed = wide.copy()
    holed.loc[109, ["customer_id", "legal_name"]] = ["", "Nobody Ltd"]
    assert send("check", holed).json()["tables"][1]["blank_key"] == 1
    # the same customer with two names: reported, and nothing can be produced or saved until it is fixed
    clash = wide.copy()
    clash.loc[100, "legal_name"] = "Another Name Ltd"
    customer = send("check", clash).json()["tables"][1]
    assert customer["conflicts"] == 1 and customer["conflict_examples"][0]["key"] == {"customer_id": wide.customer_id[100]}
    assert set(customer["conflict_examples"][0]["differs"]["legal_name"]) == {"Another Name Ltd", wide.legal_name[100]}
    assert send("export", clash).status_code == 422 and "NOT READY" in send("sql", clash, staging_table="stg").text
    refused = send("mappings", clash, table="loan", source_system="WIDE")       # even the table that has no conflict
    assert refused.status_code == 422 and "customer" in refused.json()["detail"]
    # a column no table uses blocks the save of every table
    assert send("check", wide.assign(zz_misc="q")).json()["unused"] == ["zz_misc"]
    assert send("mappings", wide.assign(zz_misc="q"), table="loan", source_system="WIDE").status_code == 422

    # saved one table at a time; the table choice is stored as a structure and waits for the admin
    for t in ("loan", "customer"):
        saved = send("mappings", table=t, source_system="WIDE").json()
        assert saved["added"] == len(plans[t]["assignments"]) and saved["structure_added"] == 1
    assert send("mappings", table="loan", source_system="WIDE").json()["structure_added"] == 0
    assert client.get("/api/v1/structures").status_code == 401
    stored = [s for s in client.get("/api/v1/structures", headers=auth).json() if s["source_system"] == "WIDE"]
    assert [(s["table_name"], s["filter"], s["group"], s["status"]) for s in stored] == [("loan", None, None, "pending"), ("customer", None, None, "pending")]
    assert {s["table_name"] for s in client.get("/api/v1/saved", params={"source_system": "WIDE"}).json()["structures"]} == {"loan", "customer"}
    again = client.post("/api/v1/suggest", files=_csv(wide), data={"source_system": "WIDE"}).json()["tables"]
    assert {t["basis"] for t in again if t["suggested"]} == {"column names"}                       # pending: not applied yet
    ids = [s["id"] for s in stored]
    assert client.post("/api/v1/structures/status", json={"ids": ids, "status": "approved"}, headers=auth).status_code == 200
    again = client.post("/api/v1/suggest", files=_csv(wide), data={"source_system": "WIDE"}).json()["tables"]
    assert {t["table"]: t["basis"] for t in again if t["suggested"]} == {"loan": "approved earlier", "customer": "approved earlier"}
    assert client.post("/api/v1/structures/delete", json={"ids": ids}, headers=auth).json() == {"deleted": 2}


def test_record_types_and_repeating_groups(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    T = automap.synthetic()
    copy = lambda table, pairs: [{"target": f"{table}.{t}", "rule": "copy", "sources": [s], "params": {}} for t, s in pairs.items()]

    # ---- record types: loan rows and payment rows in the same columns, told apart by rec_type ----
    lo = T["loan"].head(30)[["loan_id", "customer_id", "facility_id", "principal_amount", "currency", "start_date", "status"]]
    lo = lo.set_axis(["id", "cust", "fac", "amount", "ccy", "date", "state"], axis=1).assign(rec_type="LOAN")
    pa = T["payment"].head(40)[["payment_id", "loan_id", "amount", "currency", "payment_date", "status"]]
    pa = pa.set_axis(["id", "loan_ref", "amount", "ccy", "date", "state"], axis=1).assign(rec_type="PAYMENT")
    rec = pd.concat([lo, pa], ignore_index=True).fillna("")
    found = client.post("/api/v1/suggest", files=_csv(rec), data={"source_system": "REC"}).json()
    routes = {t["table"]: t["filter"] for t in found["tables"] if t["suggested"]}
    assert routes == {"loan": {"column": "rec_type", "values": ["LOAN"]}, "payment": {"column": "rec_type", "values": ["PAYMENT"]}}
    assert found["filter_values"]["rec_type"] == ["LOAN", "PAYMENT"]
    assert "id" not in found["filter_values"] and "amount" not in found["filter_values"]     # identifiers and amounts route nothing
    spec = _tables(
        ("loan", copy("loan", {"loan_id": "id", "customer_id": "cust", "facility_id": "fac", "principal_amount": "amount",
                               "currency": "ccy", "start_date": "date", "status": "state"}), [], {"filter": routes["loan"]}),
        ("payment", copy("payment", {"payment_id": "id", "loan_id": "loan_ref", "amount": "amount", "currency": "ccy",
                                     "payment_date": "date", "status": "state"}), [], {"filter": routes["payment"]}))
    send = lambda path, tables=spec, **extra: client.post(f"/api/v1/{path}", files=_csv(rec, "rec.csv"), data={"tables": tables, **extra})
    plan = _plan(rec, "payment", "REC", spec).json()
    assert plan["rows"] == 40                                               # a table is planned from its own rows only...
    assert set(plan["offered"]) == {"id", "loan_ref", "amount", "ccy", "date", "state"}   # ...and from every column they fill, but not the router
    assert set(_plan(rec, "loan", "REC", spec).json()["offered"]) == {"id", "cust", "fac", "amount", "ccy", "date", "state"}
    # "date" names payment_date and value_date equally and their values look the same: the mandatory one is filled
    filled = {a["target"]: a["sources"] for a in plan["assignments"]}
    assert filled.get("payment.payment_date") == ["date"] and "payment.payment_date" not in plan["mandatory_unfilled"]
    report = send("check").json()
    assert report["unused"] == [] and [(t["rows"], t["written"]) for t in report["tables"]] == [(30, 30), (40, 40)]   # rec_type is used: it routes
    files = _zip(send("export"))
    assert files["loan"].loan_id.tolist() == lo.id.tolist() and files["payment"].amount.tolist() == pa.amount.tolist()
    script = send("sql", staging_table="stg").text
    assert "WHERE TRIM(\"rec_type\") IN ('LOAN')" in script and "WHERE TRIM(\"rec_type\") IN ('PAYMENT')" in script
    ran = _duck(script, rec, {t: list(f.columns) for t, f in files.items()})
    assert sorted(ran["loan"].loan_id) == sorted(lo.id) and sorted(ran["payment"].payment_id) == sorted(pa.id)
    bad = json.loads(spec)
    bad[0]["filter"] = {"column": "nope", "values": ["LOAN"]}
    assert send("check", json.dumps(bad)).status_code == 422

    # saved with its filter; retraining then learns each rule from the rows that fed its table
    for t in ("loan", "payment"):
        assert send("mappings", table=t, source_system="REC").json()["structure_added"] == 1
    mine = [m["id"] for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "REC"]
    assert client.post("/api/v1/mappings/status", json={"ids": mine, "status": "approved"}, headers=auth).status_code == 200
    learnt = {target: values for header, target, values in main.db.approved_samples() if header in ("amount", "id")}
    assert sorted(learnt["payment.amount"]) == sorted(pa.amount) and sorted(learnt["loan.loan_id"]) == sorted(lo.id)
    # deleting a table's mappings takes its table choice with it, and the stored file once nothing is left of it
    loans = [m["id"] for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "REC" and m["target"].startswith("loan.")]
    assert client.post("/api/v1/mappings/delete", json={"ids": loans}, headers=auth).json()["uploads_deleted"] == 0
    assert [s["table_name"] for s in client.get("/api/v1/structures", headers=auth).json() if s["source_system"] == "REC"] == ["payment"]
    assert client.post("/api/v1/mappings/delete", json={"ids": mine}, headers=auth).json()["uploads_deleted"] == 1
    assert not [s for s in client.get("/api/v1/structures", headers=auth).json() if s["source_system"] == "REC"]

    # ---- repeating group: a facility row carries up to two collaterals ----
    fac = T["facility"].head(20)[["facility_id", "customer_id", "facility_type", "currency", "commitment_amount", "status"]].reset_index(drop=True)
    for n in (1, 2):
        part = T["collateral"].iloc[(n - 1) * 20:n * 20].reset_index(drop=True)
        fac[f"coll_id_{n}"], fac[f"coll_type_{n}"], fac[f"coll_value_{n}"] = part.collateral_id, part.collateral_type, part.market_value
    fac.loc[:4, ["coll_id_2", "coll_type_2", "coll_value_2"]] = ""          # five facilities have one collateral only
    found = client.post("/api/v1/suggest", files=_csv(fac), data={"source_system": "GRP"}).json()
    groups = {t["table"]: t["group"] for t in found["tables"] if t["suggested"]}
    members = [["coll_id_1", "coll_type_1", "coll_value_1"], ["coll_id_2", "coll_type_2", "coll_value_2"]]
    # coll_id and coll_type name collateral columns; coll_value does not, but it is the same numbered set
    assert groups == {"collateral": {"members": members}, "facility": None}
    assert [n["template"] for n in found["numbered"]] == ["coll id #", "coll type #", "coll value #"]
    spec = _tables(
        ("facility", copy("facility", {c: c for c in ["facility_id", "customer_id", "facility_type", "currency", "commitment_amount", "status"]})),
        ("collateral", copy("collateral", {"collateral_id": "coll_id_1", "facility_id": "facility_id", "collateral_type": "coll_type_1",
                                           "market_value": "coll_value_1"}), [], {"group": groups["collateral"]}))
    send = lambda path, **extra: client.post(f"/api/v1/{path}", files=_csv(fac, "fac.csv"), data={"tables": spec, **extra})
    offered = _plan(fac, "facility", "GRP", spec).json()["offered"]
    assert "facility_id" in offered and not [c for c in offered if c.startswith("coll_")]   # the group belongs to collateral
    plan = _plan(fac, "collateral", "GRP", spec).json()
    assert plan["rows"] == 35 and "coll_id_2" not in [s["name"] for s in plan["sources"]]
    report = send("check").json()
    assert report["unused"] == [] and [(t["rows"], t["written"]) for t in report["tables"]] == [(20, 20), (35, 35)]
    files = _zip(send("export"))
    assert sorted(files["collateral"].collateral_id) == sorted(T["collateral"].collateral_id[:20].tolist() + T["collateral"].collateral_id[25:40].tolist())
    assert files["collateral"].facility_id[20:].tolist() == fac.facility_id[5:].tolist()          # the second set keeps its facility
    script = send("sql", staging_table="stg").text
    assert "\nUNION\n" in script and "read by its own SELECT" in script
    ran = _duck(script, fac, {t: list(f.columns) for t, f in files.items()})
    assert sorted(ran["collateral"].collateral_id) == sorted(files["collateral"].collateral_id) and len(ran["facility"]) == 20


def test_delete_a_source_system(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    copy = lambda pairs: [{"target": f"payment.{t}", "rule": "copy", "sources": [s], "params": {}} for t, s in pairs.items()]
    pay = automap.synthetic()["payment"].head(20)[["payment_id", "loan_id", "payment_date", "amount", "currency", "status"]]
    spec = copy({c: c for c in pay.columns})
    code = [{"target": "payment.status", "source_value": "1", "target_value": "1"}]
    for system, frame in (("WIPE-A", pay), ("WIPE-B", pay), ("KEEP", pay.head(10))):
        assert _save(spec, frame=frame, table="payment", system=system, values=code).status_code == 200

    listed = {s["source_system"]: s for s in client.get("/api/v1/source-systems").json()}
    assert listed["WIPE-A"] == {"source_system": "WIPE-A", "mappings": 6, "code_values": 1, "table_choices": 1, "files": 1}
    assert client.post("/api/v1/source-systems/delete", json={"source_systems": ["WIPE-A"]}).status_code == 401
    # WIPE-A and WIPE-B were saved from the same file: it stays while one of them is left
    gone = client.post("/api/v1/source-systems/delete", json={"source_systems": ["WIPE-A"]}, headers=auth).json()
    assert gone == {"mappings": 6, "code_values": 1, "table_choices": 1, "files": 0}
    gone = client.post("/api/v1/source-systems/delete", json={"source_systems": ["WIPE-B", "nobody"]}, headers=auth).json()
    assert gone == {"mappings": 6, "code_values": 1, "table_choices": 1, "files": 1}
    left = {s["source_system"] for s in client.get("/api/v1/source-systems").json()}
    assert "KEEP" in left and not left & {"WIPE-A", "WIPE-B"}
    assert {s["source_system"] for s in main.db.shown()} & {"WIPE-A", "WIPE-B", "KEEP"} == {"KEEP"}
    assert client.get("/api/v1/saved", params={"source_system": "WIPE-A"}).json()["mappings"] == []
    assert len(client.get("/api/v1/saved", params={"source_system": "KEEP"}).json()["mappings"]) == 6


def test_a_target_beside_the_demo_schema_with_its_own_date_format():
    """targets/bp_documnt: a BaNCS document table that writes dates as YYYYMMDD."""
    table = next(t for t in client.get("/api/v1/tables").json() if t["table"] == "BP_DOCUMNT")
    assert len(table["targets"]) == 23 and table["keys"] == ["BP_DOCUMNT.ROW_ID"] and len(table["mandatory"]) == 9
    assert table["coded"]["BP_DOCUMNT.DOC_STAT"] == "d_DocStatus"
    target = pd.read_csv("targets/bp_documnt/BP_DOCUMNT.csv", dtype=str).head(60)
    iso = lambda s: pd.to_datetime(s, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    src = target[["ROW_ID", "OLD_BP_NUM", "ISSUE_DT", "IMG_EXT"]].assign(ISSUE_DT=iso(target.ISSUE_DT), PRINTED=iso(target.ISSUE_DT).str[8:] + "/" + iso(target.ISSUE_DT).str[5:7] + "/" + iso(target.ISSUE_DT).str[:4])
    plan = {a["target"].split(".")[1]: a for a in _plan(src, "BP_DOCUMNT", "BANCS").json()["assignments"]}
    issue = plan["ISSUE_DT"]
    assert (issue["rule"], issue["sources"], issue["params"]) == ("date", ["ISSUE_DT"], {"format": "YYYY-MM-DD", "to": "YYYYMMDD"})
    assert issue["sample"] == target.ISSUE_DT.head(3).tolist()                 # read as ISO, written as the target writes dates
    # a date rule the reviewer sets by hand writes the target's format too, in the file and in the SQL
    by_hand = [{"target": "BP_DOCUMNT.ROW_ID", "rule": "copy", "sources": ["ROW_ID"], "params": {}},
               {"target": "BP_DOCUMNT.SIGNED_DT", "rule": "date", "sources": ["PRINTED"], "params": {"format": "DD/MM/YYYY"}}]
    spec = {"tables": _tables(("BP_DOCUMNT", by_hand))}
    out = pd.read_csv(io.StringIO(client.post("/api/v1/export", files=_csv(src), data=spec).text), dtype=str)
    assert out.SIGNED_DT.tolist() == target.ISSUE_DT.tolist()
    sql = client.post("/api/v1/sql", files=_csv(src), data={**spec, "staging_table": "stg"}).text
    assert "SUBSTRING(TRIM(\"PRINTED\") FROM 7 FOR 4) || SUBSTRING(TRIM(\"PRINTED\") FROM 4 FOR 2) || SUBSTRING(TRIM(\"PRINTED\") FROM 1 FOR 2)" in sql


def test_columns_left_out_and_a_generated_key(monkeypatch):
    """A source in the DOCUMENT_DETAILS shape against the BaNCS table: no column for ROW_ID, and two flags with no home."""
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    T = "BP_DOCUMNT"
    target = pd.read_csv(f"targets/bp_documnt/{T}.csv", dtype=str).fillna("").head(40)
    src = target[["OU_ID", "OLD_BP_NUM", "DOC_PRPS", "DOC_CODE", "DOC_STAT", "ISSUE_DT", "VRSN_NUM", "DCMNT_LVL_TYPE"]].assign(REQ_BY_LAW_FLAG="Y")

    # two columns that both read like payment.reference do not make this a payment file
    twice = src.assign(BANK_REFERENCE="x", LEVEL_REFERENCE="y")
    found = client.post("/api/v1/suggest", files=_csv(twice), data={"source_system": "DOCS"}).json()["tables"]
    assert [t["table"] for t in found if t["suggested"]] == [T]
    assert next(t for t in found if t["table"] == "payment")["own"] == ["BANK_REFERENCE", "LEVEL_REFERENCE"]

    # ROW_ID holds running numbers in the target and nothing in the file fits it: it is generated
    plan = _plan(src, T, "DOCS").json()
    by = {a["target"].split(".")[1]: a for a in plan["assignments"]}
    assert (by["ROW_ID"]["rule"], by["ROW_ID"]["sources"], by["ROW_ID"]["basis"]) == ("sequence", [], "generated")
    assert by["ROW_ID"]["params"] == {"prefix": "R", "width": 16, "start": 1} and by["ROW_ID"]["sample"][0] == "R0000000000000001"
    assert plan["mandatory_unfilled"] == []
    # the flag is placed somewhere all the same; the reviewer empties that target and leaves the column out
    kept = [a for a in _pick(plan["assignments"]) if a["sources"] != ["REQ_BY_LAW_FLAG"]]
    kept = [{**a, "params": {**a["params"], "start": 501}} if a["rule"] == "sequence" else a for a in kept]

    def save(left_out):
        return client.post("/api/v1/mappings", files=_csv(src, "docs.csv"), data={
            "table": T, "tables": _tables((T, kept)), "source_system": "DOCS", "not_migrated": json.dumps(left_out)})
    assert save([]).status_code == 422 and "REQ_BY_LAW_FLAG" in save([]).json()["detail"]      # neither used nor left out
    # the specification defaults DOC_STAT, VRSN_NUM and DCMNT_LVL_TYPE: the file's own columns for them are then not used
    assert {a["target"].split(".")[1]: (a["rule"], a["params"].get("value"), a["basis"]) for a in plan["assignments"] if a["basis"] == "specification default"} == {
        "DOC_STAT": ("constant", "7", "specification default"), "VRSN_NUM": ("constant", "1", "specification default"), "DCMNT_LVL_TYPE": ("constant", "41", "specification default")}
    saved = save(["REQ_BY_LAW_FLAG", "OU_ID", "DOC_STAT", "VRSN_NUM", "DCMNT_LVL_TYPE"]).json()  # OU_ID is used: not recorded as left out
    assert saved["not_migrated_added"] == 4 and saved["added"] == len(kept)
    out = pd.read_csv(io.StringIO(client.post("/api/v1/export", files=_csv(src), data={"tables": _tables((T, kept))}).text), dtype=str)
    assert out.ROW_ID.tolist() == [f"R{501 + i:016d}" for i in range(40)]                       # numbered from where the reviewer said
    sql = client.post("/api/v1/sql", files=_csv(src), data={"tables": _tables((T, kept)), "staging_table": "stg"}).text
    numbering = "'R' || LPAD(CAST(500 + ROW_NUMBER() OVER (ORDER BY 1) AS VARCHAR(26)), 16, '0')"
    assert f"{numbering} AS ROW_ID" in sql
    import duckdb                       # the expression alone: the statement's Oracle types (VARCHAR2, NUMBER) are not DuckDB's
    con = duckdb.connect()
    con.register("frame", src)
    assert sorted(con.execute(f"SELECT {numbering} FROM frame").df().iloc[:, 0]) == out.ROW_ID.tolist()

    # the generated key waits for the admin (the start is the reviewer's), and so does the column left out
    mine = [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "DOCS"]
    status = {(m["target"], m["rule"]): m["status"] for m in mine}
    assert status[(f"{T}.ROW_ID", "sequence")] == "pending" and status[("(not migrated)", "skip")] == "pending"
    found = lambda: client.post("/api/v1/suggest", files=_csv(src), data={"source_system": "DOCS"}).json()
    assert found()["not_migrated"] == []
    ids = [m["id"] for m in mine if m["rule"] in ("skip", "sequence")]
    assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "approved"}, headers=auth).status_code == 200
    # approved: next time the column is left out of the plan, and the numbering rule comes back as it was approved
    assert sorted(found()["not_migrated"]) == ["DCMNT_LVL_TYPE", "DOC_STAT", "REQ_BY_LAW_FLAG", "VRSN_NUM"]
    again = _plan(src, T, "DOCS").json()
    assert "REQ_BY_LAW_FLAG" not in again["offered"] and not [a for a in again["assignments"] if "REQ_BY_LAW_FLAG" in a["sources"]]
    row_id = next(a for a in again["assignments"] if a["target"] == f"{T}.ROW_ID")
    assert (row_id["rule"], row_id["params"]["start"], row_id["basis"]) == ("sequence", "501", "approved earlier")
    assert client.post("/api/v1/train", headers=auth).status_code == 200                          # nothing to learn from either, and no error
    assert client.post("/api/v1/source-systems/delete", json={"source_systems": ["DOCS"]}, headers=auth).json()["mappings"] == len(mine)


def test_glossary_and_logical_names(monkeypatch):
    auth = _admin(monkeypatch)
    T = "BP_DOCUMNT"
    sim = lambda a, b: automap.header_similarity(automap._name(a), automap._name(b))
    # the target's logical names: OLD_BP_NUM is also known as "Old BP Reference", so a header with that word finds it by name
    mapper = main.get_mapper(T)
    assert ("old bp reference", f"{T}.OLD_BP_NUM") in mapper.known
    best = lambda header: max(zip(mapper._header_scores(header), mapper.name_model.classes))[1]

    # the glossary: the repository's file, with the admin's edits on top
    assert client.get("/api/v1/glossary").status_code == 401
    rows = lambda r: {e["short"]: e for e in r.json()}
    listed = rows(client.get("/api/v1/glossary", headers=auth))
    assert listed["dcmnt"] == {"short": "dcmnt", "full": "document", "origin": "mined", "edited": False} and listed["bp"]["origin"] == "guess"
    put = lambda short, full: client.put(f"/api/v1/glossary/{short}", json={"full": full}, headers=auth)
    try:
        before = sim("DOC_TXN_NUM", "document_transaction_number")
        assert client.put("/api/v1/glossary/txn", json={"full": "transaction"}).status_code == 401
        assert rows(put("TXN", "Transaction"))["txn"] == {"short": "txn", "full": "transaction", "origin": "admin", "edited": True}
        assert sim("DOC_TXN_NUM", "document_transaction_number") == 1.0 > before               # in force at once
        assert put("two words", "x").status_code == 422
        # A guess can be wrong: id = reference (mined from PARTY_ID / "Party Reference") makes BANK_REFERENCE read like
        # every ..._ID column. Switched off, the target's logical name decides.
        assert listed["id"] == {"short": "id", "full": "reference", "origin": "guess", "edited": False}
        assert best("BANK_REFERENCE") != f"{T}.OLD_BP_NUM"
        put("id", "")
        assert best("BANK_REFERENCE") == f"{T}.OLD_BP_NUM"
        assert sim("bp_num", "customer_number") == 1.0                                          # the guess bp = customer...
        off = rows(put("bp", ""))["bp"]
        assert (off["full"], off["origin"], off["edited"]) == ("", "guess", True) and sim("bp_num", "customer_number") < 1.0   # ...switched off
        back = rows(client.delete("/api/v1/glossary/bp", headers=auth))
        assert back["bp"] == listed["bp"] and sim("bp_num", "customer_number") == 1.0           # reset: what the file says again
        assert "txn" not in rows(client.delete("/api/v1/glossary/txn", headers=auth))           # an entry that was only the admin's goes
    finally:
        for short in ("txn", "bp", "id"):
            client.delete(f"/api/v1/glossary/{short}", headers=auth)


def test_a_named_column_is_placed_before_one_with_similar_values():
    T = "BP_DOCUMNT"
    mapper, src = main.get_mapper(T), pd.read_csv("samples/bancs_document_details.csv", dtype=str, keep_default_na=False)
    real = mapper.match

    def sure(frame, k=3):  # the value network fully sure that DESCR holds remarks, as one training run was
        out = real(frame, k)
        out.loc[(out.source_column == "DESCR") & (out.target == f"{T}.REMARKS"), ["score", "votes", "evidence", "name"]] = [1.0, 1.0, 1.0, 0.0]
        return out
    try:
        mapper.match = sure
        remarks = next(a for a in main.planner.plan(mapper, src, main.db.load_log(), "X")["assignments"] if a["target"] == f"{T}.REMARKS")
    finally:
        del mapper.match
    assert remarks["sources"] == ["RMRKS"]


def test_rules_from_instructions(monkeypatch):
    T = "BP_DOCUMNT"
    src = pd.read_csv("samples/bancs_document_details.csv", dtype=str, keep_default_na=False)
    ask = lambda text: client.post("/api/v1/describe", files=_csv(src), data={"table": T, "instructions": text})
    assert ask("Issue date").status_code == 503                                             # no model server: switched off
    monkeypatch.setattr(main.describe, "LLM_URL", "http://model")
    answers = {"Issue date from ISSUE_DATE.": {"target": "ISSUE_DT", "rule": "date", "sources": ["ISSUE_DATE"], "params": {}},
               "Status is always 7.": {"target": "DOC_STAT", "rule": "constant", "sources": [], "params": {"value": "}}}"}},
               "Old account number is the account reference.": {"target": "OLD_ACNT_NO", "rule": "constant", "sources": [], "params": {"value": "ACCOUNT_REF"}},
               "Status is 3 when expired, otherwise 7.": {"target": "DOC_STAT", "rule": "unsupported", "sources": [], "params": {}}}
    seen = []

    def model(messages, schema=None, max_tokens=160):  # stands in for the model server
        seen.append((messages, schema))
        line = messages[-1]["content"].rsplit("Instruction: ", 1)[1]
        return json.dumps(answers[line]) if schema else ""
    monkeypatch.setattr(main.describe, "chat", model)

    def wait(job):
        for _ in range(200):
            state = client.get(f"/api/v1/describe/{job}").json()
            if state["done"]:
                return state
            main.time.sleep(0.02)
        raise AssertionError("the job did not finish")
    assert wait(ask("").json()["id"]) == {"lines": [], "total": 0, "done": True} and seen[-1][1] is None   # no instruction: the prompt is only read
    got = wait(ask("\n".join(answers) + "\n\n").json()["id"])
    assert got["total"] == 4 and [r["status"] for r in got["lines"]] == ["ok", "failed", "ok", "unsupported"]
    # formats come from the data and the target, not from the model; a column's name as a constant is a copy
    assert got["lines"][0]["assignment"] == {"target": f"{T}.ISSUE_DT", "rule": "date", "sources": ["ISSUE_DATE"], "params": {"format": "DD-Mon-YYYY", "to": "YYYYMMDD"}}
    assert got["lines"][2]["assignment"] == {"target": f"{T}.OLD_ACNT_NO", "rule": "copy", "sources": ["ACCOUNT_REF"], "params": {}}
    assert "could not be read" in got["lines"][1]["message"]
    # the model is given the specification, every target and every source column, and held to them
    prompt, schema = seen[-1]
    assert "Defaulted to 41" in prompt[-1]["content"] and "- ROW_ID VARCHAR2(20)" in prompt[-1]["content"] and '- RMRKS: ["Received by post"' in prompt[-1]["content"]
    assert len(prompt) == 2 and prompt[0]["content"].startswith("Turn the instruction")                                # the rules and the question: no examples, no domain unless set
    monkeypatch.setattr(main.describe, "DOMAIN", "The data is from a bank.")
    assert main.describe.messages(main.get_mapper(T), T, src, "", "x")[0]["content"].startswith("The data is from a bank.\nTurn the instruction")
    assert schema["anyOf"][0]["properties"]["target"]["enum"][0] == "ROW_ID" and "RMRKS" in schema["anyOf"][0]["properties"]["sources"]["items"]["enum"]
    assert ask("x" * 301).status_code == 422 and client.get("/api/v1/describe/nope").status_code == 404

    # an admin gives the rule builder examples for a table: up to five, each checked against the table and the rules
    auth = _admin(monkeypatch)
    give = lambda answer, said="Status is always 7.", table=T: client.post("/api/v1/rule-examples", json={"table": table, "instruction": said, "answer": answer}, headers=auth)
    good = {"target": "DOC_STAT", "rule": "constant", "sources": [], "params": {"value": "7"}}
    assert client.get("/api/v1/rule-examples").status_code == 401 and client.post("/api/v1/rule-examples", json={"table": T, "instruction": "x", "answer": good}).status_code == 401
    assert give(good, table="nope").status_code == 404
    for bad in ({**good, "target": "NO_SUCH"}, {**good, "rule": "explode"}, {**good, "params": {"width": 3}}, {**good, "then": [{"rule": "join"}]}):
        assert give(bad).status_code == 422, bad
    assert give(good, said=" ").status_code == 422
    kept = give(good).json()
    assert kept["max"] == 5 and [(e["table"], e["instruction"], e["answer"]["rule"]) for e in kept["examples"]] == [(T, "Status is always 7.", "constant")]
    wait(ask("Issue date from ISSUE_DATE.").json()["id"])
    assert seen[-1][0][0]["content"].endswith('Examples for this table:\nInstruction: Status is always 7.\nAnswer: ' + json.dumps(kept["examples"][0]["answer"]))
    for i in range(4):
        assert give(good, said=f"Status is always 7, said again {i}.").status_code == 200
    assert give(good, said="A sixth.").status_code == 422
    ids = [e["id"] for e in client.get("/api/v1/rule-examples", headers=auth).json()["examples"]]
    assert client.delete(f"/api/v1/rule-examples/{ids[0]}").status_code == 401
    assert [len(client.delete(f"/api/v1/rule-examples/{i}", headers=auth).json()["examples"]) for i in ids] == [4, 3, 2, 1, 0]
    wait(ask("Issue date from ISSUE_DATE.").json()["id"])
    assert "Examples for this table" not in seen[-1][0][0]["content"]


def test_an_extract_with_repeats_blank_mandatory_values_and_mixed_case(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    T = "BP_DOCUMNT"
    raw = open("samples/bancs_document_details_extract.csv", "rb").read()
    files = lambda: _csv(raw, "extract.csv")
    plan = client.post("/api/v1/plan", files=files(), data={"table": T, "source_system": "EXTRACT"}).json()
    # the specification defaults DOC_STAT to 7; here the reviewer fills it from the extract's own status instead
    assert next(a for a in plan["assignments"] if a["target"] == f"{T}.DOC_STAT")["basis"] == "specification default"
    assigned = [{k: a[k] for k in ("target", "rule", "sources", "params")} for a in plan["assignments"] if a["target"] != f"{T}.DOC_STAT"]
    assigned.append({"target": f"{T}.DOC_STAT", "rule": "copy", "sources": ["DCMNT_STAT"], "params": {}})
    plan["unused"] = [c for c in plan["unused"] if c != "DCMNT_STAT"]
    job = json.dumps([{"table": T, "assignments": assigned}])
    check = client.post("/api/v1/check", files=files(), data={"tables": job}).json()
    r = check["tables"][0]
    # the row the extract wrote twice is written once, and the numbering has no gap
    assert (r["rows"], r["written"], r["duplicates"]) == (62, 61, 1)
    # the document entered again with another remark: the source's own key (from its dictionary) shows it
    assert r["conflicts"] == 1 and r["conflict_examples"][0]["key"] == {"PARTY_ID": "991516540", "DCMNT_SBMTD_ID": "10000018", "LEVEL_REFERENCE": "991516540"}
    assert r["conflict_examples"][0]["differs"] == {"REMARKS": ["Original sighted at branch", "Re-keyed after branch merger"]}
    # rows without a mandatory value, in the target and as the source's dictionary sees it
    assert r["blank_mandatory"] == {f"{T}.ISSUE_DT": 1} and check["source_blank"] == {"DOC_VER_NUM": 1, "ISSUE_DATE": 1}
    save = client.post("/api/v1/mappings", files=files(), data={"tables": job, "table": T, "source_system": "EXTRACT", "not_migrated": json.dumps(plan["unused"])})
    assert save.status_code == 422 and "mandatory values are missing: ISSUE_DT in 1 row;" in save.json()["detail"]
    # the rows behind what is reported, the source beside what is written; and the table as it would be written
    look = lambda what, target="": client.post("/api/v1/rows", files=files(), data={"tables": job, "table": T, "what": what, "target": target})
    blank = look("blank", f"{T}.ISSUE_DT").json()
    assert blank["total"] == 1 and blank["columns"] == ["line of the file", "ISSUE_DATE", "written to ISSUE_DT"] and blank["rows"][0][1:] == ["", ""]
    unfit = look("unfit", f"{T}.DOC_STAT").json()                                # labels where the target holds code numbers
    assert unfit["total"] == 62 and len(unfit["rows"]) == main.MAX_ROWS and unfit["columns"][-1] == "written to DOC_STAT"
    written = look("output").json()
    assert written["total"] == 61 and written["columns"][0] == "ROW_ID" and written["rows"][0][0] == "R0000000000000001"
    assert look("rule", f"{T}.NO_SUCH").status_code == 422 and look("sideways", f"{T}.ISSUE_DT").status_code == 422
    # RECEIVED, Received and "Received   " are one value to map, and one mapping covers them all
    values = client.post("/api/v1/value-suggestions", files=files(), data={"tables": job, "source_system": "EXTRACT"}).json()
    status = next(v for v in values if v["target"] == f"{T}.DOC_STAT")
    assert [(v["source_value"], v["count"], v["target_value"]) for v in status["values"]] == [("Received", 51, "7"), ("Expired", 11, "3")]
    mapped = json.loads(job)
    mapped[0]["value_mappings"] = [{"target": f"{T}.DOC_STAT", "source_value": v["source_value"], "target_value": v["target_value"]} for v in status["values"]]
    out = pd.read_csv(io.BytesIO(client.post("/api/v1/export", files=_csv(open("samples/bancs_document_details.csv", "rb").read()), data={"tables": json.dumps(mapped)}).content), dtype=str)
    assert set(out.DOC_STAT) == {"7", "3"} and out.ROW_ID.iloc[-1] == "R0000000000000060"
    frame = main.automap.read_source(raw)
    built, _ = main.structure.build(main.get_mapper(T), frame, json.loads(job)[0]["assignments"], {f"{T}.DOC_STAT": {"received": "7", "EXPIRED": "3"}})
    assert set(built.DOC_STAT) == {"7", "3"} and list(built.ROW_ID)[-1] == "R0000000000000061"


def test_pipe_separated_files_with_trailing_separators(monkeypatch):
    read = lambda raw: main.automap.read_source(raw).to_dict("records")
    assert read(b'CIF_NO|NAME|AMT\n1|Smith, John|1,200.50\n2|"Lee|Ann"|3\n') == [
        {"CIF_NO": "1", "NAME": "Smith, John", "AMT": "1,200.50"}, {"CIF_NO": "2", "NAME": "Lee|Ann", "AMT": "3"}]
    # every row one separator longer than the header: no value slides into the column on its left
    assert read(b"CIF_NO|NAME|AMT\n1|Smith|5|\n2|Lee|6|\n") == [{"CIF_NO": "1", "NAME": "Smith", "AMT": "5"}, {"CIF_NO": "2", "NAME": "Lee", "AMT": "6"}]
    assert read(b"CIF_NO|NAME|AMT|\n1|Smith|5|\n") == [{"CIF_NO": "1", "NAME": "Smith", "AMT": "5"}]  # no nameless empty column
    assert read(b'\n\r\n"CODE"|"NAME"\n"AA"|"Smith, J"\n') == [{"CODE": "AA", "NAME": "Smith, J"}]  # empty lines before the header
    wrapped = main.automap.read_source(b'"SOC_NO|""CUST_NO""|""NAME""|"\n"1|""0042""|""Lee, A""|"\n')  # an Excel re-save of a pipe file
    assert wrapped.to_dict("records") == [{"SOC_NO": "1", "CUST_NO": "0042", "NAME": "Lee, A"}] and wrapped.attrs["unwrapped"]
    assert read(b"NOTE\nhello\n") == [{"NOTE": "hello"}]                    # one real column stays one column
    with pytest.raises(ValueError, match="more values than the header"):
        read(b"A|B|C\n1|2|3|x\n")                                          # a value past the header is not dropped
    auth = _admin(monkeypatch)
    kept = client.post("/api/v1/dictionaries", files={"file": ("d.csv", b"column|name|key\nCIF_NO|Customer number|Y\nNAME|Name|\n", "text/csv")},
                       data={"object": "PIPED"}, headers=auth)
    assert kept.status_code == 200, kept.text
    assert "PIPED" in {d["object"] for d in client.get("/api/v1/dictionaries", headers=auth).json()}

def test_logical_names(monkeypatch):
    auth = _admin(monkeypatch)
    T = "BP_DOCUMNT"
    src = pd.read_csv("samples/bancs_document_details.csv", dtype=str, keep_default_na=False)
    mapper = main.get_mapper(T)
    best = lambda col: mapper.match(src[[col]], k=1).iloc[0]

    # what there is to edit, and where each name comes from
    assert client.get("/api/v1/names").status_code == 401
    listed = client.get("/api/v1/names", headers=auth).json()
    target = next(t for t in listed["target"] if t["table"] == T)
    assert (target["name"], target["origin"]) == ("Business Partner Document", "file") and {"column": "DOC_STAT", "name": "Document Status", "origin": "file"} in target["columns"]
    source = next(o for o in listed["source"] if o["table"] == "source_document_details")
    assert source["name"] == "Document Details" and {"column": "DCMNT_STAT", "name": "Status", "origin": "file"} in source["columns"]
    assert next(t for t in listed["target"] if t["table"] == "loan")["name"] == "" and listed["pending"] is False

    # the file is recognised as that source object; the uploader may name another, and an unknown one is ignored
    found = client.post("/api/v1/suggest", files=_csv(src), data={"source_system": "SYS-N"}).json()
    assert found["source_object"] == "source_document_details" and {"object": "source_document_details", "name": "Document Details"} in found["source_objects"]
    assert client.post("/api/v1/suggest", files=_csv(src), data={"source_system": "SYS-N", "source_object": "nope"}).json()["source_object"] == "source_document_details"
    assert client.post("/api/v1/suggest", files=_csv(SRC), data={"source_system": "SYS-N"}).json()["source_object"] == ""   # no dictionary names these columns

    try:
        # no embedding server: the terms are left out
        main._source(src)
        before = {c: float(best(c).score) for c in ("DMND_DT", "PARTY_ID", "BANK_REFERENCE")}
        # with one (here: names that share words are alike), a pair whose logical names agree gains,
        # a column whose logical name fits no target loses, and a column without a logical name is left alone
        words = sorted({w for n in [*mapper.logical.values(), "Demand Date", "Party Reference"] for w in n.lower().split()})
        fake = lambda texts: (lambda v: v / main.names.np.linalg.norm(v, axis=1, keepdims=True))(main.names.np.array([[0.05 + t.lower().split().count(w) for w in words] for t in texts]))
        monkeypatch.setattr(main.names, "EMBED_URL", "http://embed")
        assert _plan(src, T, "SYS-N").json()["names_unavailable"] is True    # set, and nothing answers there: the plan says so
        monkeypatch.setattr(main.names, "embed", fake)
        assert _plan(src, T, "SYS-N").json()["names_unavailable"] is False
        main._source(src)
        after = {c: best(c) for c in before}
        assert after["DMND_DT"].target == f"{T}.DEMAND_DT" and after["DMND_DT"].score >= before["DMND_DT"]
        assert after["PARTY_ID"].score < before["PARTY_ID"] and after["BANK_REFERENCE"].score == before["BANK_REFERENCE"]

        # the admin gives a column a logical name: it waits for a retrain, then counts
        put = lambda **body: client.post("/api/v1/names", json=body, headers=auth)
        assert client.post("/api/v1/names", json={"side": "source", "table": "source_document_details", "column": "BANK_REFERENCE", "name": "x"}).status_code == 401
        assert put(side="source", table="source_document_details", column="NOPE", name="x").status_code == 422
        assert put(side="target", table=T, column="NOPE", name="x").status_code == 422
        changed = put(side="source", table="source_document_details", column="BANK_REFERENCE", name="  Old BP   Reference ").json()
        row = next(c for c in changed["source"][0]["columns"] if c["column"] == "BANK_REFERENCE")
        assert row == {"column": "BANK_REFERENCE", "name": "Old BP Reference", "origin": "admin"} and changed["pending"] is True
        main._source(src)
        assert float(best("BANK_REFERENCE").score) == before["BANK_REFERENCE"]                     # not yet
        assert put(side="target", table=T, column="", name="BP Document").json()["pending"] is True
        assert client.post("/api/v1/train", headers=auth).status_code == 200
        assert client.get("/api/v1/names", headers=auth).json()["pending"] is False and main.get_mapper(T).table_name == "BP Document"
        mapper = main.get_mapper(T)
        main._source(src)
        again = best("BANK_REFERENCE")
        assert again.target == f"{T}.OLD_BP_NUM" and again.score > before["BANK_REFERENCE"]     # "Old BP Reference" on both sides
    finally:
        for body in ({"side": "source", "table": "source_document_details", "column": "BANK_REFERENCE"}, {"side": "target", "table": T, "column": ""}):
            client.post("/api/v1/names", json={**body, "name": None}, headers=auth)
        main.names.CONTEXT.set(None)
        main.names._seen.clear()
        monkeypatch.setattr(main.names, "EMBED_URL", "")
        client.post("/api/v1/train", headers=auth)                                                 # the names as the files have them again


def test_logical_names_in_bulk(monkeypatch):
    auth = _admin(monkeypatch)
    T = "BP_DOCUMNT"
    send = lambda text, **kw: client.post("/api/v1/names/import", files={"file": ("names.csv", text.encode(), "text/csv")}, **kw)
    assert send("side,table,column,name\n").status_code == 401
    assert send("table,name\nx,y\n", headers=auth).status_code == 422                        # not the columns it needs
    try:
        got = send("side,table,column,name\n"
                   f"target,{T},,Business Partner Document\n"                                  # what is already so
                   f"target,{T},IMG_LOC,\"Image location, as  stored\"\n"                       # a change, tidied
                   "source,source_document_details,ACCOUNT_REF,Account Reference\n"
                   "target,loan,,Loan\n"
                   f"target,{T},NOPE,x\nsource,no_such_object,,x\n", headers=auth).json()
        assert (got["updated"], got["unchanged"], got["refused"]) == (3, 1, 2) and got["refused_examples"] == [f"target {T}.NOPE", "source no_such_object"]
        table = next(t for t in got["target"] if t["table"] == T)
        assert {"column": "IMG_LOC", "name": "Image location, as stored", "origin": "admin"} in table["columns"] and got["pending"] is True
        assert next(t for t in got["target"] if t["table"] == "loan")["name"] == "Loan"
    finally:
        for side, table, column in (("target", T, "IMG_LOC"), ("source", "source_document_details", "ACCOUNT_REF"), ("target", "loan", "")):
            client.post("/api/v1/names", json={"side": side, "table": table, "column": column, "name": None}, headers=auth)
    assert client.get("/api/v1/names", headers=auth).json()["pending"] is False


def test_several_files_joined_by_what_the_dictionaries_declare(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    c = automap.synthetic()["customer"].head(30).reset_index(drop=True)
    core = c[["customer_id", "legal_name", "customer_type", "tax_id", "country_code", "kyc_status"]].set_axis(
        ["cust_no", "legal_nm", "cust_type", "tax_no", "ctry", "kyc"], axis=1)
    contact = pd.DataFrame({"cust_no": c.customer_id[:25], "email": c.contact_email[:25], "phone": c.contact_phone[:25]})
    contact = pd.concat([contact, contact.head(1).assign(email="second@example.org")], ignore_index=True)   # one customer with two contacts
    notes = pd.DataFrame({"note_id": ["1", "2"], "text": ["a", "b"]})

    # the dictionaries say what each file is and which column of one points at which of another
    as_csv = lambda rows: ("d.csv", ("column,name,key,refers\n" + "\n".join(rows) + "\n").encode(), "text/csv")
    give = lambda obj, rows, name="": client.post("/api/v1/dictionaries", files={"file": as_csv(rows)}, data={"object": obj, "name": name}, headers=auth)
    assert client.get("/api/v1/dictionaries").status_code == 401 and client.post("/api/v1/dictionaries", files={"file": as_csv(["a,,,"])}, data={"object": "x"}).status_code == 401
    assert give("bad name", ["a,,,"]).status_code == 422 and give("x", ["a,,,nowhere"]).status_code == 422
    assert client.post("/api/v1/dictionaries", files={"file": ("d.csv", b"name\nx\n", "text/csv")}, data={"object": "x"}, headers=auth).status_code == 422
    assert give("crm_customer", ["cust_no,Customer Number,Y,", "legal_nm,Legal Name,,", "cust_type,,,", "tax_no,,,", "ctry,,,", "kyc,,,"], "Customer").status_code == 200
    assert give("crm_notes", ["note_id,,Y,", "text,,,"]).status_code == 200
    listed = {d["object"]: d for d in give("crm_contact", ["cust_no,,,crm_customer.cust_no", "email,Contact Email,,", "phone,Contact Phone,,"], "Customer Contact").json()}
    assert listed["crm_contact"]["refers"] == {"cust_no": "crm_customer.cust_no"} and listed["crm_contact"]["origin"] == "admin"
    assert listed["source_document_details"]["origin"] == "file" and listed["crm_customer"]["key"] == ["cust_no"]

    def send(path, more=(contact,), **data):
        files = [("file", ("customers.csv", core.to_csv(index=False).encode(), "text/csv")),
                 *[("more", (f"more{i}.csv", f.to_csv(index=False).encode(), "text/csv")) for i, f in enumerate(more)]]
        return client.post(f"/api/v1/{path}", files=files, data=data)
    try:
        # each file is recognised by its dictionary; the table's rows come from the file that names most of it
        found = send("suggest", source_system="CRM").json()
        assert [f["object"] for f in found["files"]] == ["crm_customer", "crm_contact"] and found["files"][1]["rows"] == 26
        assert found["links"] == [{"from": "crm_contact", "columns": ["cust_no"], "to": "crm_customer", "to_columns": ["cust_no"]}]
        assert next(t for t in found["tables"] if t["table"] == "customer")["main"] == "crm_customer"

        # the plan reads the customers with their contact beside them: a customer without one keeps its row, one with two has two
        plan = send("plan", table="customer", source_system="CRM").json()
        assert plan["join"] == {"main": "crm_customer", "files": {"crm_contact": {
            "path": "cust_no = crm_contact.cust_no", "from": "crm_customer", "on": [["cust_no", "cust_no"]], "no_partner": 5, "extra_rows": 1}}}
        got = {a["target"].split(".")[1]: a["sources"] for a in plan["assignments"]}
        assert plan["rows"] == 31 and got["customer_id"] == ["cust_no"] and got["legal_name"] == ["legal_nm"]
        assert got["contact_email"] == ["crm_contact.email"] and got["contact_phone"] == ["crm_contact.phone"]
        job = _tables(("customer", _pick(plan["assignments"])))
        report = send("check", tables=job).json()
        assert report["tables"][0]["rows"] == 31 and report["tables"][0]["join"]["files"]["crm_contact"]["extra_rows"] == 1
        # a customer is one row of the target, and the second contact makes two that differ: said, and not written
        assert report["tables"][0]["conflicts"] == 1 and report["tables"][0]["conflict_examples"][0]["differs"] == {"contact_email": [c.contact_email[0], "second@example.org"]}
        assert send("export", tables=job).status_code == 422
        out = pd.read_csv(io.StringIO(send("export", more=(contact.head(25),), tables=job).text), dtype=str).fillna("")
        assert len(out) == 30 and out.contact_email[0] == c.contact_email[0] and out.contact_email[29] == "" and out.legal_name[29] == c.legal_name[29]
        # the reviewer may name the main file; the link is then followed the other way
        other = send("plan", table="customer", source_system="CRM", tables=json.dumps([{"table": "customer", "main": "crm_contact"}])).json()
        assert other["join"]["main"] == "crm_contact" and other["rows"] == 26

        # nothing is joined on a guess: a file no dictionary describes, or none links, is refused by name
        assert send("plan", more=(contact, pd.DataFrame({"zz": ["1"]})), table="customer", source_system="CRM").status_code == 422
        unlinked = send("plan", more=(contact, notes), table="customer", source_system="CRM")
        assert unlinked.status_code == 422 and "crm_notes" in unlinked.json()["detail"] and "refers" in unlinked.json()["detail"]
        assert send("plan", more=(contact, contact), table="customer", source_system="CRM").status_code == 422   # the same object twice
        assert send("plan", more=(contact,) * 6, table="customer", source_system="CRM").status_code == 413
        # the SQL reads one staging table per file and joins them the same way: run, it inserts what the app writes
        once = (contact.head(25),)
        codes = [{"target": f"customer.{t}", "source_value": v, "target_value": v} for t, col in (("customer_type", "cust_type"), ("country_code", "ctry"), ("kyc_status", "kyc"))
                 for v in sorted(set(core[col].astype(str)))]
        script = send("sql", more=once, tables=job, staging_table="stg_customers", source_system="CRM").text
        assert "LEFT JOIN stg_crm_contact" in script and "stg_crm_contact is expected to hold more0.csv (crm_contact)" in script and "5 rows have no partner" in script
        import duckdb
        con = duckdb.connect()
        for name, frame in (("stg_customers", core.astype(str)), ("stg_crm_contact", contact.head(25).astype(str))):
            con.register("frame", frame)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
        filled = [a["target"].split(".")[1] for a in sorted(_pick(plan["assignments"]), key=lambda a: main.get_mapper("customer").targets.index(a["target"]))]
        con.execute("CREATE TABLE customer (" + ", ".join(f"{c} VARCHAR" for c in filled) + ")")
        con.execute(script.replace("CAST(", "TRY_CAST("))
        ran = con.execute("SELECT * FROM customer").df().fillna("")
        assert len(ran) == 30 and sorted(ran.contact_email) == sorted(out.contact_email) and sorted(ran.customer_id) == sorted(out.customer_id)

        # saved: the files are kept as one upload with their join, so what was approved can be learned from again
        left = [c for c in report["unused"]]
        saved = send("mappings", more=once, tables=_tables(("customer", _pick(plan["assignments"]), codes)), table="customer", source_system="CRM", not_migrated=json.dumps(left))
        assert saved.status_code == 200 and saved.json()["added"] == len(plan["assignments"]), saved.text
        mine = [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == "CRM"]
        assert {m["source_file"] for m in mine} == {"customers.csv + more0.csv"}
        email = next(m for m in mine if m["target"] == "customer.contact_email")
        assert email["sources"] == ["crm_contact.email"]
        assert client.post("/api/v1/mappings/status", json={"ids": [email["id"]], "status": "approved"}, headers=auth).status_code == 200
        learned = [v for h, t, v in main.db.approved_samples() if (h, t) == ("crm_contact.email", "customer.contact_email")]
        assert learned and sorted(learned[0]) == sorted(c.contact_email[:25])     # read back through the stored join
        # the next upload of these files starts from what was approved
        again = {a["target"]: a for a in send("plan", more=once, table="customer", source_system="CRM").json()["assignments"]}
        assert again["customer.contact_email"]["basis"] == "approved earlier"
        assert client.post("/api/v1/source-systems/delete", json={"source_systems": ["CRM"]}, headers=auth).status_code == 200
        # one file alone is read as before
        alone = send("plan", more=(), table="customer", source_system="CRM").json()
        assert alone["join"] is None and alone["rows"] == 30
    finally:
        for obj in ("crm_customer", "crm_contact", "crm_notes"):
            client.delete(f"/api/v1/dictionaries/{obj}", headers=auth)
    assert "crm_customer" not in {d["object"] for d in client.get("/api/v1/dictionaries", headers=auth).json()}
    assert client.delete("/api/v1/dictionaries/crm_customer", headers=auth).status_code == 404


def test_a_dictionary_in_another_layout_is_read_confirmed_and_kept(monkeypatch):
    auth = _admin(monkeypatch)
    head = ["SL NO", "OWNER BUSINESS OBJECT NAME - TECHNICAL (X 65)", "BUSINESS OBJECT ATTRIBUTENAME-TECHNICAL(X65)", "BUSINESS OBJECT ATTRIBUTE NAME - BUSINESS (X 65)",
            "DATA TYPE", "LENGTH (N 4)", "MANDATORY/OPTIONAL", "PRIMARY KEY"]
    body = [["1", "DOCS", "PARTY_ID", "Party Reference", "NUMBER", "9", "MANDATORY", "PRIMARY KEY"],
            ["2", "DOCS", "DCMNT_TYPE", "Document Type", "VARCHAR2", "400", "OPTIONAL", ""],
            ["3", "DOCS", "RMRKS", "Remarks", "VARCHAR2", "9000", "OPTIONAL", ""],
            ["4", "DOCS", "ISSUE_DATE", "Issue Date", "DATE", "", "MANDATORY", ""]]
    sheet = pd.DataFrame([["Data dictionary of the source system"] + [None] * 7, [None] * 8, head, *body])
    book = io.BytesIO()
    sheet.to_excel(book, header=False, index=False)
    read = lambda content, name, **data: client.post("/api/v1/dictionaries/read", files={"file": (name, content, "application/octet-stream")}, data=data, headers=auth)
    assert client.post("/api/v1/dictionaries/read", files={"file": ("d.csv", b"a,b\n1,2\n", "text/csv")}).status_code == 401
    assert read(b"\x00\x01 not a table", "d.bin").status_code in (400, 422)

    # a workbook with a title above its headings, in the supplier's own words: each heading is proposed for what it says
    got = read(book.getvalue(), "dictionary.xlsx").json()
    assert got["sheets"] == ["Sheet1"] and got["headings"] == head
    assert got["roles"] == {"column": head[2], "name": head[3], "key": "PRIMARY KEY", "mandatory": "MANDATORY/OPTIONAL", "datatype": "DATA TYPE", "length": "LENGTH (N 4)", "refers": ""}
    assert got["rows"][0] == {"column": "PARTY_ID", "name": "Party Reference", "key": "Y", "mandatory": "Y", "datatype": "NUMBER", "length": "9", "refers": ""}
    assert [r["mandatory"] for r in got["rows"]] == ["Y", "", "", "Y"] and got["rows"][3]["length"] == ""
    # the same as CSV; and the admin's own choice of a heading wins over the proposal
    as_csv = sheet.iloc[2:].to_csv(header=False, index=False).encode()
    assert read(as_csv, "dictionary.csv").json()["rows"] == got["rows"]
    swapped = read(as_csv, "dictionary.csv", roles=json.dumps({"name": head[2], "key": ""})).json()
    assert swapped["rows"][0]["name"] == "PARTY_ID" and swapped["rows"][0]["key"] == "" and swapped["roles"]["column"] == head[2]

    # kept as confirmed, then a link and a key added on the page; nothing is stored by reading
    assert "ext_docs" not in {d["object"] for d in client.get("/api/v1/dictionaries", headers=auth).json()}
    keep = lambda rows, obj="ext_docs": client.put(f"/api/v1/dictionaries/{obj}", json={"name": "Documents", "rows": rows}, headers=auth)
    assert client.put("/api/v1/dictionaries/ext_docs", json={"name": "", "rows": got["rows"]}).status_code == 401
    assert keep(got["rows"], "bad name").status_code == 422 and keep(got["rows"] + got["rows"][:1]).status_code == 422 and keep([]).status_code == 422
    assert keep([{**got["rows"][0], "refers": "nowhere"}]).status_code == 422
    try:
        mine = next(d for d in keep(got["rows"]).json() if d["object"] == "ext_docs")
        assert (mine["name"], mine["origin"], mine["columns"], mine["key"], mine["mandatory"], mine["refers"]) == ("Documents", "admin", 4, ["PARTY_ID"], ["PARTY_ID", "ISSUE_DATE"], {})
        assert mine["rows"] == got["rows"]
        linked = [{**r, "refers": "source_party.PARTY_ID"} if r["column"] == "PARTY_ID" else {**r, "key": "Y"} if r["column"] == "DCMNT_TYPE" else r for r in mine["rows"]]
        mine = next(d for d in keep(linked).json() if d["object"] == "ext_docs")
        assert mine["refers"] == {"PARTY_ID": "source_party.PARTY_ID"} and mine["key"] == ["PARTY_ID", "DCMNT_TYPE"]

        # what the dictionary declares is held against the target before any value is: 9000 characters into 400, text into a number
        T = "BP_DOCUMNT"
        src = pd.DataFrame({"PARTY_ID": ["1", "2"], "DCMNT_TYPE": ["RefLetter", "Passport"], "RMRKS": ["ok", "fine"], "ISSUE_DATE": ["14-Jul-2014", "05-Sep-2014"]})
        copy = lambda target, source: {"target": f"{T}.{target}", "rule": "copy", "sources": [source], "params": {}}
        job = _tables((T, [copy("REMARKS", "RMRKS"), copy("VRSN_NUM", "DCMNT_TYPE"), copy("OLD_BP_NUM", "PARTY_ID")]))
        report = client.post("/api/v1/check", files=_csv(src), data={"tables": job, "source_object": "ext_docs"}).json()["tables"][0]
        assert report["declared"] == {f"{T}.REMARKS": "RMRKS is declared VARCHAR2(9000); the target takes 400 characters",
                                      f"{T}.VRSN_NUM": "DCMNT_TYPE is declared VARCHAR2(400); the target is a number"}
        assert client.post("/api/v1/check", files=_csv(src), data={"tables": job}).json()["tables"][0]["declared"] == {}   # no dictionary, nothing declared
    finally:
        client.delete("/api/v1/dictionaries/ext_docs", headers=auth)


def test_a_draft_is_kept_on_the_server_and_opened_again(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", False)
    start = lambda system="DRAFT-A", state='{"tab": "loan"}', more=(): client.post(
        "/api/v1/drafts", files=[("file", ("loans.csv", SRC.to_csv(index=False).encode(), "text/csv")), *[("more", (f"m{i}.csv", f.to_csv(index=False).encode(), "text/csv")) for i, f in enumerate(more)]],
        data={"source_system": system, "state": state})
    assert start().status_code == 403                                           # nothing is kept where saving is off
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    assert start(system=" ").status_code == 422 and start(state="x" * (main.MAX_STATE + 1)).status_code == 413
    one, two = start().json()["id"], start(more=(SRC.head(3),)).json()["id"]
    listed = client.get("/api/v1/drafts", params={"source_system": "DRAFT-A"}).json()
    assert [(d["id"], d["files"]) for d in listed] == [(two, ["loans.csv", "m0.csv"]), (one, ["loans.csv"])] and listed[0]["size"] > 0   # newest first
    assert client.get("/api/v1/drafts", params={"source_system": "SOMEONE-ELSE"}).json() == []
    # opened again: the state as it was left, and the files as they were uploaded
    assert client.put(f"/api/v1/drafts/{one}", json={"state": '{"tab": "overview", "ticked": 3}'}).json() == {"id": one}
    again = client.get(f"/api/v1/drafts/{one}").json()
    assert (again["source_system"], again["files"], again["state"]) == ("DRAFT-A", ["loans.csv"], '{"tab": "overview", "ticked": 3}')
    assert client.get(f"/api/v1/drafts/{one}/files/0").content == SRC.to_csv(index=False).encode()
    assert client.get(f"/api/v1/drafts/{two}/files/1").content == SRC.head(3).to_csv(index=False).encode()
    assert client.get(f"/api/v1/drafts/{one}/files/1").status_code == 404
    # the admin sees every draft; whoever can open one can discard it
    assert client.get("/api/v1/drafts/all").status_code == 401
    assert {d["id"] for d in client.get("/api/v1/drafts/all", headers=_admin(monkeypatch)).json()} >= {one, two}
    assert client.delete(f"/api/v1/drafts/{one}").json() == {"deleted": one}
    assert client.get(f"/api/v1/drafts/{one}").status_code == 404 and client.put(f"/api/v1/drafts/{one}", json={"state": "{}"}).status_code == 404
    assert client.delete(f"/api/v1/drafts/{one}").status_code == 404 and client.delete(f"/api/v1/drafts/{two}").status_code == 200


def test_what_reviewers_did_with_what_was_suggested(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    suggested = _plan(system="CHG").json()["assignments"]
    chosen = _pick(suggested) + [{"target": "loan.status", "rule": "copy", "sources": ["flag_cd"], "params": {}}]
    next(a for a in chosen if a["target"] == "loan.booking_branch")["rule"] = "upper"
    codes = [{"target": "loan.status", "source_value": v, "target_value": "4"} for v in ODD]
    assert _save(chosen, system="CHG", values=codes).status_code == 200
    assert client.get("/api/v1/changes").status_code == 401
    got = client.get("/api/v1/changes", headers=auth).json()
    mine = next(s for s in got["saves"] if s["source_system"] == "CHG")
    assert (mine["table"], mine["suggested"], mine["kept"]) == ("loan", len(suggested), len(suggested) - 1)
    assert {(r["target"], r["outcome"]) for r in mine["rows"]} == {("booking_branch", "changed"), ("status", "added")}
    changed = next(r for r in mine["rows"] if r["outcome"] == "changed")
    assert (changed["suggested"], changed["saved"]) == ("booking_branch", "booking_branch, in upper case")
    assert [b["band"] for b in got["by_confidence"]] == ["80% and above", "60% to 80%", "under 60%"] and sum(b["kept"] + b["changed"] + b["removed"] for b in got["by_confidence"]) >= len(suggested)
    assert next(t for t in got["by_table"] if t["table"] == "loan")["added"] >= 1
    assert _save(chosen, system="CHG", values=codes).status_code == 200                       # saved again: counted once
    assert len([s for s in client.get("/api/v1/changes", headers=auth).json()["saves"] if s["source_system"] == "CHG"]) == 1
    client.post("/api/v1/source-systems/delete", json={"source_systems": ["CHG"]}, headers=auth)


def test_a_target_table_is_added_on_the_page(monkeypatch):
    auth = _admin(monkeypatch)
    listed = client.get("/api/v1/targets", headers=auth).json()
    assert client.get("/api/v1/targets").status_code == 401 and listed["demo"] is True
    assert {t["table"]: t["origin"] for t in listed["tables"]}["loan"] == "demo" and {t["table"]: t["origin"] for t in listed["tables"]}["BP_DOCUMNT"] == "repository"

    # its metadata as it came, with the code list a column takes its values from and the values in the list
    import io as _io
    meta = pd.DataFrame([["INV_ID", "Invoice id", "VARCHAR2", "12", "Y", "Y", "", ""], ["INV_DT", "Invoice date", "DATE", "", "Y", "", "", ""],
                         ["AMT", "Amount", "NUMBER", "12", "", "", "", ""], ["STAT", "Invoice status", "NUMBER", "1", "", "", "d_InvStat", "1=Open; 2=Paid"]],
                        columns=["Field", "Meaning", "Type", "Size", "Required", "PK", "Code list", "Allowed"])
    book = _io.BytesIO()
    meta.to_excel(book, index=False)
    roles = json.dumps({"column": "Field", "name": "Meaning", "datatype": "Type", "length": "Size", "mandatory": "Required", "key": "PK", "code": "Code list", "allowed": "Allowed"})
    data = pd.DataFrame({"INV_ID": [f"INV-{i:06d}" for i in range(40)], "INV_DT": [f"2024-{1 + i % 12:02d}-{1 + i % 27:02d}" for i in range(40)],
                         "AMT": [str(1000 + 37 * i) for i in range(40)], "STAT": [str(1 + i % 2) for i in range(40)]})
    up = lambda path, name, raw, **form: client.post(f"/api/v1/targets/{path}", files={"file": (name, raw)}, data=form, headers=auth)
    assert client.post("/api/v1/targets/read").status_code in (404, 405) and client.post("/api/v1/targets").status_code in (404, 405)   # the one-table form is gone
    added = {t["table"]: t for t in up("zip", "T_INVOICE_metadata.xlsx", book.getvalue(), roles=roles).json()["tables"]}["T_INVOICE"]
    assert (added["origin"], added["columns"], added["waiting"], added["data"]) == ("uploaded", 4, "added", False)  # not offered until the model is retrained
    give = lambda frame: up("data", "invoices.csv", frame.to_csv(index=False).encode(), pairs=json.dumps({"invoices.csv": "T_INVOICE"})).json()
    assert give(data.drop(columns="AMT"))["left_out"][0]["problem"].endswith("not in the data: AMT")              # a column missing: refused
    assert give(data.assign(EXTRA="x"))["dropped"] == {"T_INVOICE": ["EXTRA"]}                                   # one the metadata has not: left out, listed
    assert give(data)["added"] == ["T_INVOICE"]
    try:
        assert "T_INVOICE" not in {t["table"] for t in client.get("/api/v1/tables").json()}
        assert client.post("/api/v1/train", headers=auth).json()["model_run"] == client.get("/api/v1/health").json()["model_run"]
        trained = {t["table"]: t for t in client.get("/api/v1/tables").json()}
        assert trained["T_INVOICE"]["mandatory"] == ["T_INVOICE.INV_ID", "T_INVOICE.INV_DT"] and trained["T_INVOICE"]["coded"] == {"T_INVOICE.STAT": "d_InvStat"}
        src = data.set_axis(["invoice_id", "invoice_dt", "amount", "status"], axis=1).head(20)
        plan = {a["target"].split(".")[1]: a["sources"] for a in _plan(src, "T_INVOICE", "INV-SYS").json()["assignments"]}
        assert plan["INV_ID"] == ["invoice_id"] and plan["INV_DT"] == ["invoice_dt"]
        # the demo tables can be switched off; they go at the next training, not before
        off = client.put("/api/v1/targets/demo", json={"on": False}, headers=auth).json()
        assert off["demo"] is False and {t["table"]: t["waiting"] for t in off["tables"]}["loan"] == "removed"
        assert client.put("/api/v1/targets/demo", json={"on": True}, headers=auth).json()["demo"] is True
    finally:
        assert client.delete("/api/v1/targets/T_INVOICE", headers=auth).status_code == 200
        client.put("/api/v1/targets/demo", json={"on": True}, headers=auth)
        client.post("/api/v1/train", headers=auth)
    assert client.delete("/api/v1/targets/T_INVOICE", headers=auth).status_code == 404 and len(client.get("/api/v1/tables").json()) == 12


def test_notes_dialects_status_progress_a_specification_read_back_the_package_and_reconciliation(monkeypatch):
    import zipfile
    monkeypatch.setattr(main, "ALLOW_WRITES", True)
    auth = _admin(monkeypatch)
    S = "PKG"
    plan = _plan(system=S).json()
    # the best few of a target's ranking say what their score was made of; the rest only the score
    top = plan["ranking"]["loan.loan_id"]
    assert top[0]["source"] == "loan_id" and top[0]["name"] == 1.0 and 0 <= top[0]["votes"] <= 1 and {"labels", "field", "table"} <= set(top[0])
    assert "votes" in top[main.planner.WHY - 1] and "votes" not in top[main.planner.WHY]

    chosen = _pick(plan["assignments"]) + [{"target": "loan.status", "rule": "copy", "sources": ["flag_cd"], "params": {}}]
    next(a for a in chosen if a["target"] == "loan.booking_branch").update(rule="substring", params={"start": 1, "length": 3})
    codes = [{"target": "loan.status", "source_value": v, "target_value": "4"} for v in ODD]
    tables = json.dumps([{"table": "loan", "assignments": chosen, "value_mappings": codes,
                          "notes": {"loan.status": "  agreed with   the business ", "payment.amount": "not of this table"}}])
    assert client.post("/api/v1/mappings", files=_csv(SRC), data={"table": "loan", "tables": tables, "source_system": S}).status_code == 200
    # a note is kept with the source system and the target, and shown wherever the mapping is
    assert client.get("/api/v1/saved", params={"source_system": S}).json()["notes"] == {"loan.status": "agreed with the business"}
    listed = [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == S]
    assert {m["note"] for m in listed} == {"", "agreed with the business"} and next(m for m in listed if m["note"])["target"] == "loan.status"

    # the SQL of the page, written for one database
    sql = lambda dialect: client.post("/api/v1/sql", files=_csv(SRC), data={"tables": tables, "staging_table": "stg", "dialect": dialect})
    assert sql("oracle").text.startswith("-- Oracle generated") and "SUBSTR(TRIM(" in sql("oracle").text and "NEVER been run" in sql("oracle").text
    assert sql("db2").text.startswith("-- DB2 for Linux, UNIX and Windows generated") and sql("ansi").text.startswith("-- Generic ANSI SQL") and sql("sqlserver").status_code == 422

    # for the admin: what the service runs on, and how far along the source system is
    assert client.get("/api/v1/status").status_code == 401 and client.get("/api/v1/progress").status_code == 401
    status = client.get("/api/v1/status", headers=auth).json()
    assert status["model_run"] == main._run() and status["trained"].endswith("UTC") and status["tables"] == len(main.get_mappers()) and status["saving"]
    assert [s["state"] for s in status["services"]] == ["answers", "not set up", "not set up"]
    monkeypatch.setattr(main.describe, "LLM_URL", "http://127.0.0.1:9")
    assert client.get("/api/v1/status", headers=auth).json()["services"][1]["state"].startswith("does not answer")
    monkeypatch.setattr(main.describe, "LLM_URL", "")
    mine = [p for p in client.get("/api/v1/progress", headers=auth).json() if p["source_system"] == S]
    assert len(mine) == 1 and mine[0]["table"] == "loan" and mine[0]["columns"] == len(LOAN.columns) and mine[0]["mapped"] == len(chosen)
    assert mine[0]["approved"] + mine[0]["pending"] == len(chosen) and mine[0]["pending"] >= 2 and mine[0]["mandatory_unfilled"] == []

    # the specification read back gives exactly the rules that were saved, and the note
    book = client.get("/api/v1/saved/specification", params={"source_system": S}).content
    read = lambda content, name, **data: client.post("/api/v1/specification/read", files={"file": (name, content)}, data=data)
    back = read(book, "spec.xlsx").json()
    rule = lambda target, r: (target, r["rule"], tuple(r["sources"]), json.dumps(r["params"], sort_keys=True))
    assert back["own"] and back["sheets"][0] == "Mappings" and len(back["rows"]) == len(chosen)
    assert {rule(f"{r['table']}.{r['column']}", r) for r in back["rows"]} == {rule(m["target"], m) for m in listed}
    assert next(r for r in back["rows"] if r["column"] == "status")["note"] == "agreed with the business"
    # somebody else's layout: headings proposed, a blank transformation is a copy, words go to the rule builder
    theirs = ("Mapping sheet v2,,,\nTarget Table,Target Field,Source Field,Transformation Rule\nloan,loan_id,LN_ID,\n"
              "loan,status,ST_CD,Map A to 4 and everything else to 5\nloan,branch,B1 + B2,\nloan,nothing,,\n").encode()
    got = read(theirs, "theirs.csv").json()
    assert not got["own"] and got["roles"] == {"table": "Target Table", "target": "Target Field", "sources": "Source Field", "transformation": "Transformation Rule"}
    assert [(r["table"], r["column"], r["rule"], r["sources"], r["instruction"]) for r in got["rows"]] == [
        ("loan", "loan_id", "copy", ["LN_ID"], ""), ("loan", "status", "", ["ST_CD"], "status from ST_CD: Map A to 4 and everything else to 5"),
        ("loan", "branch", "", ["B1", "B2"], "")]
    assert read(theirs, "theirs.csv", roles=json.dumps({"transformation": ""})).json()["rows"][1]["rule"] == "copy"   # the reviewer's own choice of headings
    assert read(b"", "empty.csv").status_code in (400, 422)

    # the package: approved mappings only
    pack = lambda system=S, dialect="postgresql": client.get("/api/v1/saved/package", params={"source_system": system, "dialect": dialect})
    assert pack(dialect="sqlserver").status_code == 422 and pack("NOBODY").status_code == 404
    before = zipfile.ZipFile(io.BytesIO(pack().content))
    assert "still wait for an admin" in before.read("README.txt").decode() and "booking_branch" not in before.read("sql/loan.sql").decode()   # changed by the reviewer: waits
    client.post("/api/v1/mappings/status", json={"ids": [m["id"] for m in listed], "status": "approved"}, headers=auth)
    values = [v["id"] for v in client.get("/api/v1/value-mappings", headers=auth).json() if v["source_system"] == S]
    client.post("/api/v1/value-mappings/status", json={"ids": values, "status": "approved"}, headers=auth)
    got = pack()
    assert "mapping_package_PKG.zip" in got.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(got.content))
    assert set(z.namelist()) == {"specification.xlsx", "sql/loan.sql", "crosswalks/d_LoanStatus.csv", "README.txt"}
    readme, text = z.read("README.txt").decode(), z.read("sql/loan.sql").decode()
    assert "APPROVED mappings only" in readme and "still wait" not in readme and f"loan: {len(chosen)} of {len(LOAN.columns)} columns" in readme and "PostgreSQL" in readme
    assert text.startswith("-- PostgreSQL generated") and "FROM stg_loans" in text and "Built without a file" in text and "booking_branch" in text
    assert len(pd.read_csv(z.open("crosswalks/d_LoanStatus.csv"), dtype=str)) == len(ODD)
    assert set(pd.read_excel(io.BytesIO(z.read("specification.xlsx")), dtype=str, keep_default_na=False)["Status"]) <= {"approved", "auto_approved", ""}
    # and its SQL writes what the page's export writes
    wrote = _duck(text.replace("stg_loans", "stg"), SRC, {"loan": list(LOAN.columns)})["loan"]
    export = pd.read_csv(io.BytesIO(client.post("/api/v1/export", files=_csv(SRC), data={"tables": tables}).content), dtype=str).fillna("")
    assert len(wrote) == len(export) == len(SRC) and sorted(wrote["loan_id"]) == sorted(export["loan_id"]) and set(wrote["status"].astype(str)) == {"4"}
    assert sorted(wrote["booking_branch"]) == sorted(export["booking_branch"])

    # the reconciliation report of a file under a mapping
    rec = client.post("/api/v1/reconciliation", files=_csv(SRC), data={"tables": tables, "source_system": S})
    sheets = pd.read_excel(io.BytesIO(rec.content), sheet_name=None, dtype=str, keep_default_na=False)
    assert list(sheets) == ["Tables", "Columns", "About"] and len(sheets["Columns"]) == len(chosen)
    row = sheets["Tables"].iloc[0]
    assert (row["Target table"], row["Rows in the file"], row["Rows read for this table"], row["Rows written"], row["Keys whose rows disagree"]) == ("loan", "100", "100", "100", "0")
    assert sheets["About"][" "][0] == S and sheets["About"][" "][3] == ""           # no source column is left unused

    client.post("/api/v1/source-systems/delete", json={"source_systems": [S]}, headers=auth)
    assert main.db.notes(S) == {}                                                    # the notes go with the source system


def test_dates_under_names_that_say_nothing_are_told_apart_by_how_they_stand_in_a_row():
    T = "BP_DOCUMNT"
    src = pd.read_csv("samples/bancs_document_details.csv", dtype=str, keep_default_na=False)
    dates = {"DMND_DT": "DEMAND_DT", "SIGNED_DATE": "SIGNED_DT", "EXPRY_DT": "EXPIRY_DT", "ISSUE_DATE": "ISSUE_DT", "NEXT_RVW_DT": "NXT_REVIEW_DT", "RCVD_DT": "RCVD_DT"}
    hidden = {c: f"XQ{i:02d}ZV" for i, c in enumerate(src.columns)}
    plan = client.post("/api/v1/plan", files=_csv(src.rename(columns=hidden), "a.csv"), data={"table": T, "source_system": "SYS-ROWS"}).json()
    by = {a["sources"][0]: a for a in plan["assignments"] if len(a["sources"]) == 1}
    assert {c: by[hidden[c]]["target"] for c in dates} == {c: f"{T}.{t}" for c, t in dates.items()}       # which date is which: from order, gap and blanks
    alone = [a for a in by.values() if a["basis"] == main.planner.SPREAD_BASIS]
    assert len(alone) >= 4 and all(a["rule"] == "date" and a["params"]["format"] == "DD-Mon-YYYY" for a in alone)   # and still rewritten the target's way
    named = client.post("/api/v1/plan", files=_csv(src, "a.csv"), data={"table": T, "source_system": "SYS-ROWS"}).json()
    assert not [a for a in named["assignments"] if a["basis"] == main.planner.SPREAD_BASIS]                 # a name that says something is not overruled


def test_an_admin_confirms_families_of_lookalike_columns_and_training_uses_them(monkeypatch):
    import time
    auth, url = _admin(monkeypatch), "/api/v1/families"
    put = lambda groups, table="loan": client.put(f"{url}/{table}", json={"groups": groups}, headers=auth)
    assert client.get(url).status_code == 401 and client.put(f"{url}/loan", json={"groups": []}).status_code == 401
    assert client.post(f"{url}/loan/propose", headers=auth).status_code == 503                      # no language model set up
    pair = {"what": " two  numbers ", "columns": ["principal_amount", "loan.all_in_rate"]}
    assert put([pair], table="nope").status_code == 404
    for bad in ([{"what": "x", "columns": ["principal_amount", "no_such"]}], [{"what": "x", "columns": ["principal_amount"]}], [pair, {"what": "again", "columns": ["all_in_rate", "loan_id"]}],
                [{"what": "dates", "columns": ["start_date", "principal_amount"]}]):
        assert put(bad).status_code == 422, bad
    assert put([pair]).json() == {"families": {"loan": [{"what": "two numbers", "columns": ["loan.principal_amount", "loan.all_in_rate"]}]}, "model": False}
    # the model proposes, from names only; nothing is stored until an admin confirms
    monkeypatch.setattr(main.describe, "LLM_URL", "http://model")
    monkeypatch.setattr(main.describe, "families", lambda mapper, table: [{"what": "ids", "columns": ["loan.loan_id", "loan.customer_id"]}])
    job = client.post(f"{url}/loan/propose", headers=auth).json()["id"]
    for _ in range(100):
        got = client.get(f"/api/v1/describe/{job}").json()
        if got["done"]:
            break
        time.sleep(0.05)
    assert got["groups"][0]["columns"] == ["loan.loan_id", "loan.customer_id"] and client.get(url, headers=auth).json()["families"]["loan"][0]["what"] == "two numbers"
    # used from the next training on
    assert [sorted(f["shapes"]) for f in main._train()["loan"].families] == [["loan.all_in_rate", "loan.principal_amount"]]
    # and until then they are listed as waiting for a retrain
    waiting = lambda: client.get("/api/v1/waiting", headers=auth).json()
    main._mappers = main._train()
    assert client.get("/api/v1/waiting").status_code == 401 and "lookalike columns changed" not in waiting()
    assert put([]).json()["families"] == {} and "lookalike columns changed" in waiting()
    main._mappers = main._train()
    assert main.get_mapper("loan").families == [] and "lookalike columns changed" not in waiting()


def test_several_target_tables_from_a_zip_of_workbooks(monkeypatch):
    auth, raw = _admin(monkeypatch), open("samples/bulk/fictitious_target_tables.zip", "rb").read()
    send = lambda path, **data: client.post(f"/api/v1/targets/zip{path}", files={"file": ("tables.zip", raw, "application/zip")}, data=data, headers=auth)
    assert client.post("/api/v1/targets/zip/read", files={"file": ("t.zip", raw)}).status_code == 401
    assert client.post("/api/v1/targets/zip/read", files={"file": ("t.zip", b"not a zip")}, headers=auth).status_code == 400
    read = send("/read").json()
    # the headings are proposed once, from under the title line of the dictionary sheet
    assert read["roles"] == {"column": "Column Name", "name": "Short Description", "key": "Primary Key", "mandatory": "Mandatory", "datatype": "Data Type", "length": "Length",
                             "code": "Code Value Domain", "long": "Long Description", "allowed": "Code Value Number", "status": "", "comments": ""}
    files = {f["file"]: f for f in read["files"]}
    detail = files["ACCOUNT_MASTER.xlsx"].pop("detail")   # to look inside before adding
    assert detail["columns"][2] == {"column": "ACCT_STAT", "name": "Account status", "datatype": "CHAR", "length": "1", "code": "d_AccountStatus"}
    assert detail["codes"]["d_AccountStatus"] == ["1 = Active", "2 = Dormant", "9 = Closed"] and detail["codes"]["d_YesNo"] == ["Y", "N"]
    assert files["ACCOUNT_MASTER.xlsx"] == {"file": "ACCOUNT_MASTER.xlsx", "table": "ACCOUNT_MASTER", "columns": 10, "rows": 1500, "kept": 1000, "code_lists": 4, "replaces": False, "problem": "", "note": ""}
    assert files["BRANCH_REF.xlsx"]["kept"] == 40 and files["READ_ME.txt"]["problem"] == "not an Excel workbook (.xlsx), a PDF or a Word document (.docx)"
    assert "not in the data: VALUE_DT, NARRATIVE" in files["LOAN_SCHEDULE.xlsx"]["problem"]
    assert "ACCOUNT_MASTER" not in {t["table"] for t in client.get("/api/v1/targets", headers=auth).json()["tables"]}   # reading keeps nothing
    # a heading the admin points elsewhere is applied to every file
    wrong = send("/read", roles=json.dumps({"column": "Short Description"})).json()   # no sheet has those as its columns: no data sheet is found
    assert wrong["roles"]["column"] == "Short Description" and all(f["note"].startswith("No data yet") for f in wrong["files"] if f["file"] != "READ_ME.txt")
    assert "none has the heading No Such" in send("/read", roles=json.dumps({"column": "No Such"})).json()["files"][0]["problem"]
    one = send("", roles=json.dumps(read["roles"]), tables=json.dumps(["BRANCH_REF"])).json()   # only the ones chosen
    assert one["added"] == ["BRANCH_REF"] and {"file": "TXN_LEDGER.xlsx", "problem": "not chosen"} in one["left_out"] and one["zip"] == {"files": 60, "mb": 50}
    kept = send("", roles=json.dumps(read["roles"])).json()
    assert kept["added"] == ["ACCOUNT_MASTER", "BRANCH_REF", "CARD_DETAILS", "CUSTOMER_PROFILE", "TXN_LEDGER"] and [f["file"] for f in kept["left_out"]] == ["LOAN_SCHEDULE.xlsx", "READ_ME.txt"]
    assert {t["table"]: t["waiting"] for t in kept["tables"] if t["origin"] == "uploaded"} == dict.fromkeys(kept["added"], "added")
    assert "5 target tables added" in client.get("/api/v1/waiting", headers=auth).json()   # more than three: counted, not named
    stored = main.db.targets()["ACCOUNT_MASTER"]
    d = pd.read_csv(io.StringIO(stored["dictionary"]), dtype=str).fillna("").set_index("column")
    assert d.loc["ACCT_STAT", ["datatype", "code_name", "mandatory", "name", "long"]].tolist() == ["CHAR(1)", "d_AccountStatus", "Y", "Account status", "Where the account stands in its life."]
    assert d.loc["ACCT_ID", "key"] == "Y" and len(pd.read_csv(io.StringIO(stored["data"]))) == 1000
    codes = pd.read_csv(io.StringIO(stored["codes"]), dtype=str).fillna("")
    assert codes[codes.code_name == "d_AccountStatus"][["code_value", "description"]].values.tolist() == [["1", "Active"], ["2", "Dormant"], ["9", "Closed"]]   # values with meanings
    assert codes[codes.code_name == "d_Currency"].code_value.tolist() == ["GBP", "EUR", "USD"]                                                                 # values only
    # one workbook on its own is read like a zip of one; a CSV is not metadata
    import zipfile
    book = zipfile.ZipFile(io.BytesIO(raw)).read("BRANCH_REF.xlsx")
    alone = lambda path, name, content, **data: client.post(f"/api/v1/targets/zip{path}", files={"file": (name, content)}, data=data, headers=auth)
    got = alone("/read", "BRANCH_REF.xlsx", book).json()
    assert [(f["file"], f["table"], f["columns"], f["code_lists"], f["problem"], f["replaces"]) for f in got["files"]] == [("BRANCH_REF.xlsx", "BRANCH_REF", 5, 1, "", True)]
    assert alone("/read", "notes.txt", b"hello").status_code == 400 and alone("/read", "boxes.csv", b"A,B\n1,2\n").status_code == 400
    # requests that come together each need the uploaded table's folder: none fails, none reads it half written
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        assert {r.status_code for r in pool.map(lambda _: client.get("/api/v1/waiting", headers=auth), range(16))} == {200}
    # the same zip again replaces them; training takes them in
    assert all(f["replaces"] for f in send("/read").json()["files"] if not f["problem"])
    assert {"ACCOUNT_MASTER", "TXN_LEDGER"} <= set(main._train())
    for t in kept["added"]:
        assert client.delete(f"/api/v1/targets/{t}", headers=auth).status_code == 200


def test_an_admin_chooses_the_value_model(monkeypatch):
    auth, url = _admin(monkeypatch), "/api/v1/value-model"
    put = lambda kind: client.put(url, json={"kind": kind}, headers=auth)
    assert client.get(url).status_code == 401 and client.put(url, json={"kind": "linear"}).status_code == 401
    monkeypatch.setattr(main.charcnn, "available", lambda: False)
    got = client.get(url, headers=auth).json()
    assert got["chosen"] == got["in_use"] == "linear" and [(m["kind"], m["available"]) for m in got["models"]] == [("linear", True), ("cnn", False)]
    assert put("cnn").status_code == 422 and put("forest").status_code == 422              # no PyTorch here; no such model
    monkeypatch.setattr(main.charcnn, "available", lambda: True)
    assert put("cnn").json()["chosen"] == "cnn" and "value model changed" in client.get("/api/v1/waiting", headers=auth).json()
    assert put("linear").json()["chosen"] == "linear" and "value model changed" not in client.get("/api/v1/waiting", headers=auth).json()


def test_target_tables_from_their_metadata_and_later_their_data(monkeypatch):
    auth = _admin(monkeypatch)
    meta, data = (open(f"samples/bulk/fictitious_{n}.zip", "rb").read() for n in ("metadata", "data"))
    send = lambda path, raw, **form: client.post(f"/api/v1/targets/{path}", files={"file": ("f.zip", raw)}, data=form, headers=auth)
    assert client.post("/api/v1/targets/data/read", files={"file": ("d.zip", data)}).status_code == 401
    # metadata first: named after the table with or without _metadata; no data yet, so added on its names
    read = send("zip/read", meta).json()
    files = {f["file"]: f for f in read["files"]}
    assert files["ACCOUNT_MASTER_metadata.xlsx"]["table"] == "ACCOUNT_MASTER" and files["ACCOUNT_MASTER_metadata.xlsx"]["note"].startswith("No data yet")
    assert files["ACCOUNT_MASTER_metadata.xlsx"]["rows"] == 0 and files["ACCOUNT_MASTER_metadata.xlsx"]["code_lists"] == 4
    assert files["ACCOUNT_MASTER.csv"]["problem"].startswith("a CSV: data files are added under Add data")
    # the data is read with the table each file's name suggests; the admin pairs them
    kept = send("zip", meta, roles=json.dumps(read["roles"])).json()
    assert sorted(kept["added"]) == ["ACCOUNT_MASTER", "BRANCH_REF", "CARD_DETAILS", "CUSTOMER_PROFILE", "LOAN_SCHEDULE", "TXN_LEDGER"]
    listed = {t["table"]: t for t in kept["tables"]}
    assert listed["CARD_DETAILS"]["data"] is False and listed["BP_DOCUMNT"]["data"] is True
    read_data = send("data/read", data).json()
    got = {f["file"]: f for f in read_data["files"]}
    assert (got["ACCOUNT_MASTER.csv"]["guess"], got["ACCOUNT_MASTER.csv"]["kept"], got["TXN_LEDGER_data.csv"]["guess"], got["STANDING_ORDERS.csv"]["guess"]) == ("ACCOUNT_MASTER", 1000, "TXN_LEDGER", "")
    assert got["BRANCH_REF.csv"]["columns"][:2] == ["BRANCH_CD", "BRANCH_NM"] and read_data["tables"]["CARD_DETAILS"] == {"columns": read_data["tables"]["CARD_DETAILS"]["columns"], "data": False}
    pairs = {"ACCOUNT_MASTER.csv": "ACCOUNT_MASTER", "TXN_LEDGER_data.csv": "TXN_LEDGER", "LOAN_SCHEDULE.csv": "LOAN_SCHEDULE", "STANDING_ORDERS.csv": ""}
    added = send("data", data, pairs=json.dumps(pairs)).json()
    assert added["added"] == ["ACCOUNT_MASTER", "TXN_LEDGER"] and {f["file"]: f["problem"] for f in added["left_out"]} == {
        "LOAN_SCHEDULE.csv": "the data and the dictionary must have the same columns; not in the data: VALUE_DT, NARRATIVE", "STANDING_ORDERS.csv": "no table chosen for it"}
    assert send("data", data, pairs=json.dumps({"ACCOUNT_MASTER.csv": "CARD_DETAILS"})).json()["left_out"][0]["problem"].startswith("the data and the dictionary must have the same columns")
    assert send("data", data, pairs=json.dumps({"ACCOUNT_MASTER.csv": "BRANCH_REF", "BRANCH_REF.csv": "BRANCH_REF"})).status_code == 422   # one file per table
    stored = main.db.targets()
    assert len(pd.read_csv(io.StringIO(stored["ACCOUNT_MASTER"]["data"]))) == 1000 and len(pd.read_csv(io.StringIO(stored["CARD_DETAILS"]["data"]))) == 0
    assert stored["ACCOUNT_MASTER"]["codes"] and "d_AccountStatus" in stored["ACCOUNT_MASTER"]["dictionary"]   # the metadata is left as it was
    # the metadata again keeps the data it has
    again = {f["file"]: f for f in send("zip/read", meta).json()["files"]}
    assert again["ACCOUNT_MASTER_metadata.xlsx"]["note"] == "Keeps the data it has." and again["ACCOUNT_MASTER_metadata.xlsx"]["kept"] == 1000
    # a table on its names is trained, and its columns are offered on their names
    mappers = main._train()
    assert "CARD_DETAILS.CARD_ID" in mappers["CARD_DETAILS"].name_model.classes and mappers["CARD_DETAILS"].name_model.model is None
    for t in kept["added"]:
        assert client.delete(f"/api/v1/targets/{t}", headers=auth).status_code == 200


def test_a_table_that_comes_with_the_application_is_replaced_by_its_uploaded_metadata(monkeypatch):
    import io as _io
    auth, T = _admin(monkeypatch), "covenant"
    meta = pd.DataFrame([["DOC_TXN_NUM", "Document transaction number", "VARCHAR2", "20", "Y", "Y"], ["DOC_STAT", "Document status", "CHAR", "1", "", ""]],
                        columns=["Column Name", "Short Description", "Data Type", "Length", "Mandatory", "Primary Key"])
    book = _io.BytesIO()
    meta.to_excel(book, index=False)
    up = lambda path, **form: client.post(f"/api/v1/targets/zip{path}", files={"file": (f"{T}_metadata.xlsx", book.getvalue())}, data=form, headers=auth)
    read = up("/read").json()
    assert read["files"][0]["replaces"] == "demo" and read["files"][0]["problem"] == ""                           # the page asks before replacing it
    try:
        assert up("", roles=json.dumps(read["roles"])).json()["added"] == [T]
        trained = main._train()[T]
        assert trained.targets == [f"{T}.DOC_TXN_NUM", f"{T}.DOC_STAT"] and trained.mandatory == [f"{T}.DOC_TXN_NUM"]   # nothing of the repository's table stays
        assert trained.logical[f"{T}.DOC_STAT"] == "Document status"
    finally:
        assert client.delete(f"/api/v1/targets/{T}", headers=auth).status_code == 200
    assert len(main._train()[T].targets) == 8                                                                  # back to the demo's own


def test_target_files_shaped_like_the_bancs_interface_specifications(monkeypatch):
    # as the IDS workbooks and their extracts come: a change log before the dictionary, a title row, a source half,
    # "NA" as a status, a mark revised in its cell, defaults plain and conditional, a type still TBD; data separated
    # by |, rows ending in extra separators, load-control columns, a name in another case, dates with a time
    import io as _io
    auth = _admin(monkeypatch)
    heads = ["S.No", "SHORT DESCRIPTION", "DATABASE FIELD NAME", "FIELD DESCRIPTION", "VALID VALUES", "TARGET COMMENTS", "DATA TYPE", "FIELD LENGTH",
             "MAPPING STATUS", "M/O/CM", "SOURCE SYSTEM", "TABLE/FILE NAME", "DATA FIELD NAME", "FIELD DESCRIPTION"]
    rows = [["1", "Row Id", "ROW_ID", "ROW_ID", "", "Not populated in BaNCS", "VARCHAR2", "20", "YES", "M", "", "", "", ""],
            ["2", "Opening Date", "OPENG_DT", "Opened on", "", "Expected format is YYYYMMDD", "DATE", "8", "YES", "M", "", "", "", ""],
            ["3", "BP Type", "BP_TYPE", "BP type", "", "Defaulted to 1", "NUMBER", "2", "DEFAULT", "M", "", "", "", ""],
            ["4", "Language", "CORR_LNG", "Language", "", "Defaulted to English. if none applicable", "VARCHAR2", "10", "YES", "O", "", "", "", ""],
            ["5", "Old Account no", "OLD_ACNT_NO", "Old Account no", "", "", "VARCHAR2", "20", "NA", "O", "", "", "", ""],
            ["6", "Mobile", "TLPHN_NUM_Mobile", "Mobile number", "", "", "TBD", "", "NA\nYES", "O\nM", "", "", "", ""]]
    book = _io.BytesIO()
    with pd.ExcelWriter(book) as w:
        pd.DataFrame([["Change Log"], ["Version", "Date", "Author", "Description of Change"], ["V1.0", "2020-10-25", "A", "Base"]]).to_excel(w, "Change_Log", header=False, index=False)
        pd.DataFrame([["Target information"], [], heads, *rows]).to_excel(w, "Business_Partner", header=False, index=False)
    up = lambda path, name, raw, **form: client.post(f"/api/v1/targets/{path}", files={"file": (name, raw)}, data=form, headers=auth)
    read = up("zip/read", "IDS_GBP_BP_SAMPLE_V1.15.xlsx", book.getvalue()).json()
    f = read["files"][0]
    assert (f["table"], f["columns"], f["problem"]) == ("BP_SAMPLE", 6, "") and read["roles"]["code"] == ""   # the source half is not read
    assert up("zip", "IDS_GBP_BP_SAMPLE_V1.15.xlsx", book.getvalue(), roles=json.dumps(read["roles"])).json()["added"] == ["BP_SAMPLE"]
    try:
        d = pd.read_csv(io.StringIO(main.db.targets()["BP_SAMPLE"]["dictionary"]), dtype=str, keep_default_na=False).set_index("column")
        assert d["mandatory"].tolist() == ["Y", "Y", "Y", "", "", "Y"] and d.loc["TLPHN_NUM_Mobile", "status"] == ""     # O then M: M; NA then YES: mapped
        assert d.loc["OLD_ACNT_NO", "status"] == "na" and d.loc["BP_TYPE", "default"] == "1" and d.loc["CORR_LNG", "default"] == ""
        assert d.loc["CORR_LNG", "hint"].startswith("Defaulted to English") and d.loc["TLPHN_NUM_Mobile", "datatype"] == "VARCHAR(4000)"
        extract = ("ROW_ID|OPENG_DT|BP_TYPE|CORR_LNG|OLD_ACNT_NO|TLPHN_NUM_MOBILE|STATUS|ERR_MSG\n"
                   + "".join(f"R{i:09d}|2001-03-17 00:00:00.0|1|EN||9999{i:04d}|2|\n" for i in range(30)) + "R000000099|2001-03-17 00:00:00.0|1|NA||99990099|2||||\n")
        got = up("data/read", "BP_SAMPLE.CSV", extract.encode()).json()["files"][0]
        assert (got["guess"], len(got["columns"]), got["rows"], got["problem"]) == ("BP_SAMPLE", 8, 31, "")
        added = up("data", "BP_SAMPLE.CSV", extract.encode(), pairs=json.dumps({"BP_SAMPLE.CSV": "BP_SAMPLE"})).json()
        assert added["added"] == ["BP_SAMPLE"] and added["dropped"] == {"BP_SAMPLE": ["STATUS", "ERR_MSG"]}
        kept = pd.read_csv(io.StringIO(main.db.targets()["BP_SAMPLE"]["data"]), dtype=str, keep_default_na=False)
        assert list(kept.columns) == list(d.index) and "NA" in set(kept.CORR_LNG)                                       # the metadata's spelling; NA kept as text
        trained = main._train()["BP_SAMPLE"]
        assert trained.profiles["BP_SAMPLE.OPENG_DT"]["date_format"] == "YYYY-MM-DD HH:MM:SS.f"
        plan = planner.plan(trained, pd.DataFrame({"opened": ["2001-03-17 00:00:00.0"] * 5, "lang": ["EN"] * 5}), bench.LOG, "s")
        assert plan["hints"] == {"BP_SAMPLE.CORR_LNG": "Defaulted to English. if none applicable"} and "BP_SAMPLE.OLD_ACNT_NO" in plan["held"]
    finally:
        assert client.delete("/api/v1/targets/BP_SAMPLE", headers=auth).status_code == 200


def test_a_renamed_target_table_takes_what_was_saved_under_its_old_name(tmp_path):
    # the BaNCS document table was IDS_GBP_BP_DOCUMNT; what the database holds under that name moves to BP_DOCUMNT
    import importlib, json as _json, sqlalchemy as sa
    import db as dbmod
    url = "sqlite:///" + str(tmp_path / "old.db").replace("\\", "/")
    engine = sa.create_engine(url)
    dbmod.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(sa.insert(dbmod.families_table).values(table_name="IDS_GBP_BP_DOCUMNT", groups=_json.dumps([{"what": "ids", "columns": ["IDS_GBP_BP_DOCUMNT.OLD_BP_NUM", "IDS_GBP_BP_DOCUMNT.OLD_ACNT_NO"]}])))
        conn.execute(sa.insert(dbmod.table_settings).values(table_name="IDS_GBP_BP_DOCUMNT", auto_approve=0.9))
        conn.execute(sa.insert(dbmod.mapping_notes).values(source_system="S", target="IDS_GBP_BP_DOCUMNT.DOC_STAT", note="from IDS_GBP_BP_DOCUMNT_V1.0"))
    dbmod._rename_tables(engine)
    dbmod._rename_tables(engine)  # once only
    with engine.connect() as conn:
        fam = conn.execute(sa.select(dbmod.families_table)).one()
        assert fam.table_name == "BP_DOCUMNT" and _json.loads(fam.groups)[0]["columns"] == ["BP_DOCUMNT.OLD_BP_NUM", "BP_DOCUMNT.OLD_ACNT_NO"]
        assert conn.execute(sa.select(dbmod.table_settings.c.table_name)).scalar() == "BP_DOCUMNT"
        assert conn.execute(sa.select(dbmod.mapping_notes.c.target)).scalar() == "BP_DOCUMNT.DOC_STAT"



def test_several_files_chosen_at_once_are_one_upload(monkeypatch):
    # the four workbooks, or the four CSVs, picked together in the file chooser rather than zipped
    import io as _io, zipfile
    auth = _admin(monkeypatch)
    z = zipfile.ZipFile(open("samples/bulk/fictitious_metadata.zip", "rb"))
    books = [("file", (n, z.read(n))) for n in ("ACCOUNT_MASTER_metadata.xlsx", "BRANCH_REF_metadata.xlsx")]
    read = client.post("/api/v1/targets/zip/read", files=books, headers=auth).json()
    assert [f["table"] for f in read["files"]] == ["ACCOUNT_MASTER", "BRANCH_REF"]
    assert client.post("/api/v1/targets/zip", files=books, data={"roles": json.dumps(read["roles"])}, headers=auth).json()["added"] == ["ACCOUNT_MASTER", "BRANCH_REF"]
    try:
        d = zipfile.ZipFile(open("samples/bulk/fictitious_data.zip", "rb"))
        csvs = [("file", (n, d.read(n))) for n in ("ACCOUNT_MASTER.csv", "BRANCH_REF.csv")]
        got = client.post("/api/v1/targets/data/read", files=csvs, headers=auth).json()
        assert [(f["file"], f["guess"]) for f in got["files"]] == [("ACCOUNT_MASTER.csv", "ACCOUNT_MASTER"), ("BRANCH_REF.csv", "BRANCH_REF")]
        pairs = json.dumps({"ACCOUNT_MASTER.csv": "ACCOUNT_MASTER", "BRANCH_REF.csv": "BRANCH_REF"})
        assert client.post("/api/v1/targets/data", files=csvs, data={"pairs": pairs}, headers=auth).json()["added"] == ["ACCOUNT_MASTER", "BRANCH_REF"]
    finally:
        for table in ("ACCOUNT_MASTER", "BRANCH_REF"):
            client.delete(f"/api/v1/targets/{table}", headers=auth)


def test_an_admin_says_which_tables_take_repeating_groups_where_the_data_cannot(monkeypatch):
    auth = _admin(monkeypatch)
    row = lambda: next(t for t in client.get("/api/v1/targets", headers=auth).json()["tables"] if t["table"] == "collateral")
    assert row()["repeats"]["set"] is None
    src = pd.DataFrame({"loan_id": ["L1"], "coll_id_1": ["C1"], "coll_type_1": ["RE"], "coll_id_2": ["C2"], "coll_type_2": ["CASH"]})
    group = lambda: next(t for t in client.post("/api/v1/suggest", files=_csv(src), data={"source_system": "S"}).json()["tables"] if t["table"] == "collateral")["group"]
    assert group()
    try:
        assert client.put("/api/v1/targets/collateral/repeats", json={"several": False}, headers=auth).status_code == 200
        assert row()["repeats"]["set"] is False and group() is None                      # no retrain: from the next suggestion
    finally:
        client.put("/api/v1/targets/collateral/repeats", json={"several": None}, headers=auth)
    assert row()["repeats"]["set"] is None and group()


def test_source_names_proposed_then_used_as_the_reviewer_accepted_them(monkeypatch):
    # a legacy file: no dictionary, short forms the glossary does not know, two numbered sets
    src = LOAN[["loan_id", "currency"]].head(30).set_axis(["LN-REF", "CCY"], axis=1).assign(
        **{"DOC1-TYP": "A", "DOC2-TYP": "B", "amount": "1"})
    got = client.post("/api/v1/source-names", files=_csv(src)).json()
    by = {c["column"]: (c["name"], c["by"]) for c in got["columns"]}
    assert by["amount"] == ("Amount", "glossary") and by["DOC1-TYP"] == ("", "") and got["job"] is None   # no model set up here
    # with a model: only the columns the glossary could not write out are asked, without their set numbers in the question
    asked = []
    monkeypatch.setattr(main.describe, "LLM_URL", "http://stand-in")
    monkeypatch.setattr(main.describe, "source_names", lambda rows, columns, source="", examples=(): asked.extend(columns) or {c: "Loan Reference" if c == "LN-REF" else "" for c in columns})
    job = client.post("/api/v1/source-names", files=_csv(src)).json()["job"]
    for _ in range(50):
        state = client.get(f"/api/v1/source-names/{job}").json()
        if state["done"]:
            break
        __import__("time").sleep(0.1)
    assert state["names"]["LN-REF"] == "Loan Reference" and "amount" not in asked and "LN-REF" in asked
    assert client.get("/api/v1/source-names/nope").status_code == 404
    # the name the reviewer accepted is compared like a header: LN-REF now names loan_id
    plan = lambda names: {a["target"]: a for a in client.post("/api/v1/plan", files=_csv(src), data={
        "table": "loan", "source_system": "NAMES", "source_names": json.dumps(names)}).json()["assignments"]}
    before, after = plan({}), plan({"LN-REF": "Loan Id"})
    assert after["loan.loan_id"]["sources"] == ["LN-REF"] and after["loan.loan_id"]["confidence"] > before.get("loan.loan_id", {"confidence": 0})["confidence"]
    assert client.post("/api/v1/plan", files=_csv(src), data={"table": "loan", "source_system": "NAMES", "source_names": "[1]"}).status_code == 422


def test_a_source_system_remembers_its_approved_columns_for_its_next_file(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_WRITES", True)   # whatever a local .env says
    auth = _admin(monkeypatch)
    system = "MEMORY-SYS"
    first = LOAN.head(60).rename(columns={"loan_id": "LN-ID", "start_date": "ST-DT"})
    plan = client.post("/api/v1/plan", files=_csv(first), data={"table": "loan", "source_system": system}).json()
    chosen = _pick(plan["assignments"])
    left = [c for c in plan["unused"]]
    saved = client.post("/api/v1/mappings", files=_csv(first), data={
        "table": "loan", "tables": _tables(("loan", chosen)), "source_system": system, "not_migrated": json.dumps(left),
        "source_names": json.dumps({"LN-ID": "Loan Identifier", "ST-DT": "Start Date"})})
    assert saved.status_code == 200, saved.text
    mine = [m for m in client.get("/api/v1/mappings", headers=auth).json() if m["source_system"] == system]
    assert next(m for m in mine if m["sources"] == ["LN-ID"])["names"] == {"LN-ID": "Loan Identifier"}       # kept with the mapping, shown in Review
    ids = [m["id"] for m in mine]
    try:
        assert client.post("/api/v1/mappings/status", json={"ids": ids, "status": "approved"}, headers=auth).status_code == 200
        # the next file of the system names the column another way: memory proposes its name and leans to its target
        second = LOAN.iloc[60:120].rename(columns={"loan_id": "LOAN-IDENT", "start_date": "START-DATE"})
        got = {c["column"]: c for c in client.post("/api/v1/source-names", files=_csv(second), data={"source_system": system}).json()["columns"]}
        assert (got["LOAN-IDENT"]["name"], got["LOAN-IDENT"]["by"]) == ("Loan Identifier", "remembered")
        again = {a["target"]: a for a in client.post("/api/v1/plan", files=_csv(second), data={"table": "loan", "source_system": system}).json()["assignments"]}
        assert again["loan.loan_id"]["sources"] == ["LOAN-IDENT"] and again["loan.loan_id"]["basis"] == "remembered"
        other = client.post("/api/v1/source-names", files=_csv(second), data={"source_system": "ANOTHER"}).json()["columns"]
        assert next(c for c in other if c["column"] == "LOAN-IDENT")["by"] != "remembered"                       # per source system only
    finally:
        client.post("/api/v1/mappings/delete", json={"ids": ids}, headers=auth)


def test_a_copybook_is_a_dictionary_and_its_fixed_width_files_are_read_with_it(monkeypatch):
    import copybook
    auth = _admin(monkeypatch)
    book = open("samples/vsam/CUSTMAST.cpy", encoding="utf-8").read()
    read = client.post("/api/v1/dictionaries/read", files={"file": ("CUSTMAST.cpy", book.encode())}, headers=auth).json()
    rows = {r["column"]: r for r in read["rows"]}
    assert rows["ADR-CITY-1"]["name"] == "City" and rows["CIF-NO"]["name"] == "Customer Information File Number" and read["copybook"] == book
    assert read["labels"]["GNDR"] == 2 and "FILLER" not in rows
    try:
        kept = client.put("/api/v1/dictionaries/custmast", json={"name": "Customer master", "rows": read["rows"], "copybook": read["copybook"]}, headers=auth)
        assert kept.status_code == 200, kept.text
        assert {"object": "custmast", "name": "Customer master"} in client.get("/api/v1/copybooks").json()["objects"]
        dat = open("samples/vsam/CUSTMAST.dat", "rb").read()
        found = client.post("/api/v1/suggest", files={"file": ("CUSTMAST.dat", dat)}, data={"source_system": "VSAM", "source_object": "custmast", "reading": "cp037,detect,ibm"}).json()
        assert found["rows"] == 12 and found["source_object"] == "custmast" and "ADR-TYP-2" in found["columns"] and found["read_as"] == "fixed"
        # an edit of the dictionary keeps its copybook; a .dat with no source object is refused with a sentence
        assert client.put("/api/v1/dictionaries/custmast", json={"name": "Customer master", "rows": read["rows"]}, headers=auth).status_code == 200
        assert client.post("/api/v1/suggest", files={"file": ("CUSTMAST.dat", dat)}, data={"source_system": "VSAM", "source_object": "custmast"}).status_code == 200
        refused = client.post("/api/v1/suggest", files={"file": ("CUSTMAST.dat", dat)}, data={"source_system": "VSAM"})
        assert refused.status_code == 422 and "copybook" in refused.json()["detail"]
        wrong = client.post("/api/v1/suggest", files={"file": ("CUSTMAST.dat", dat[:-3])}, data={"source_system": "VSAM", "source_object": "custmast"})
        assert wrong.status_code == 422 and "is not fixed-length, variable or blocked records" in wrong.json()["detail"]
        # 88 levels: GNDR's M and F are matched to a code list by their labels Male and Female
        frame = copybook.read(dat, book)
        assert frame["GNDR"].tolist()[:3] == ["M", "F", ""] and main._source_names()["custmast"]["labels"]["GNDR"] == {"M": "Male", "F": "Female"}
    finally:
        client.delete("/api/v1/dictionaries/custmast", headers=auth)
        main.db.set_setting("copybook:custmast", "")


def test_an_admin_scores_applies_and_puts_back_sets_of_weights(monkeypatch):
    import names, weights
    auth = _admin(monkeypatch)
    ran = []
    monkeypatch.setattr(main, "_bench", lambda values: ran.append(values) or {"CSV, no names": {"right": 17 + len(values), "placed": 30, "with a target": 36}})
    got = client.get("/api/v1/weights", headers=auth).json()
    assert got["in_force"]["set"] is None and got["in_force"]["weights"]["names.W_FIELD"] == 0.2 and got["specs"]["names.W_FIELD"]["group"]
    assert client.post("/api/v1/weights", json={"weights": {"names.W_NOPE": 1}}, headers=auth).status_code == 422
    assert client.post("/api/v1/weights", json={"weights": {"names.W_FIELD": 9}}, headers=auth).status_code == 422
    try:
        made = client.post("/api/v1/weights", json={"weights": {"names.W_FIELD": 0.35, "planner.PLACE_FROM": 0.3}, "note": "field up"}, headers=auth).json()
        first = made["sets"][0]
        assert first["weights"] == {"names.W_FIELD": 0.35} and first["note"] == "field up"     # only what differs from the defaults
        for _ in range(50):
            first = next(s for s in client.get("/api/v1/weights", headers=auth).json()["sets"] if s["id"] == first["id"])
            if first["status"] != "scoring":
                break
            __import__("time").sleep(0.1)
        assert first["status"] == "scored" and first["bench"]["this set"]["CSV, no names"]["right"] == 18 and first["bench"]["in force"]["CSV, no names"]["right"] == 17
        assert names.W_FIELD == 0.2                                                               # scored, not yet in force
        now = client.post("/api/v1/weights/apply", json={"set_id": first["id"]}, headers=auth).json()
        assert now["in_force"]["set"] == first["id"] and names.W_FIELD == 0.35
        assert client.get("/api/v1/weights/export", headers=auth).json()["weights"]["names.W_FIELD"] == 0.35
        assert client.get("/api/v1/rules").json()["bands"] == {"high": 0.8, "medium": 0.6}
    finally:
        back = client.post("/api/v1/weights/apply", json={"set_id": None}, headers=auth).json()   # the defaults again
    assert back["in_force"]["set"] is None and names.W_FIELD == 0.2 and weights.current()["names.W_FIELD"] == 0.2


def test_metadata_as_pdf_and_word_on_both_sides(monkeypatch):
    import docx
    import describe
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet
    auth = _admin(monkeypatch)
    head = ["Field name", "Business name", "Data type", "Length", "Mandatory"]
    body = [["PARTY_ID", "Party Reference", "NUMBER", "9", "M"], ["DCMNT_TYPE", "Document Type", "VARCHAR2", "40", "O"]]
    pdf = io.BytesIO()
    grid = Table([head, *body])
    grid.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, "black")]))
    SimpleDocTemplate(pdf).build([Paragraph("Documents of a party", getSampleStyleSheet()["Title"]), grid])
    word = docx.Document()
    t = word.add_table(rows=0, cols=len(head))
    for r in [head, *body]:
        for c, v in zip(t.add_row().cells, r):
            c.text = v
    w = io.BytesIO()
    word.save(w)
    prose = io.BytesIO()
    SimpleDocTemplate(prose).build([Paragraph("Each record starts with CUST-NO, the customer number, nine digits.", getSampleStyleSheet()["Normal"])])
    files = [("file", ("PARTY_DOCS.pdf", pdf.getvalue())), ("file", ("PARTY_NOTES_metadata.docx", w.getvalue())),
             ("file", ("CUSTMAST.cpy", open("samples/vsam/CUSTMAST.cpy", "rb").read())), ("file", ("CUST_SPEC.pdf", prose.getvalue())), ("file", ("READ_ME.txt", b"hello"))]
    monkeypatch.setattr(describe, "LLM_URL", "http://model")
    assert client.post("/api/v1/dictionaries/files/read", files=files).status_code == 401
    # the source side: several files at once, each object named after its file
    got = client.post("/api/v1/dictionaries/files/read", files=files, headers=auth).json()
    by = {f["file"]: f for f in got["files"]}
    assert got["roles"]["column"] == "Field name" and got["roles"]["mandatory"] == "Mandatory"
    assert by["PARTY_DOCS.pdf"]["object"] == "PARTY_DOCS" and by["PARTY_NOTES_metadata.docx"]["object"] == "PARTY_NOTES"
    assert by["PARTY_DOCS.pdf"]["rows"] == by["PARTY_NOTES_metadata.docx"]["rows"]
    assert by["PARTY_DOCS.pdf"]["rows"][0] == {"column": "PARTY_ID", "name": "Party Reference", "key": "", "mandatory": "Y", "datatype": "NUMBER", "length": "9", "refers": ""}
    assert by["CUSTMAST.cpy"]["copybook"] and by["CUSTMAST.cpy"]["labels"] > 0 and not by["CUSTMAST.cpy"]["problem"]
    assert by["CUST_SPEC.pdf"]["prose"] and "dictionary" in by["CUST_SPEC.pdf"]["problem"] and by["READ_ME.txt"]["problem"] and not by["READ_ME.txt"]["prose"]
    # the target side: the same documents under Add metadata
    tables = {f["file"]: f for f in client.post("/api/v1/targets/zip/read", files=files[:2] + files[3:4], headers=auth).json()["files"]}
    assert tables["PARTY_DOCS.pdf"]["columns"] == 2 and not tables["PARTY_DOCS.pdf"]["problem"] and tables["CUST_SPEC.pdf"]["prose"]
    # the prose one, read by the model in the background, then kept as a target table from the rows checked
    monkeypatch.setattr(describe, "fields", lambda text: [{"column": "CUST-NO", "name": "Customer number", "datatype": "NUMBER", "length": "9"}] if "CUST-NO" in text else [])
    job = client.post("/api/v1/documents/fields", files=files, data={"name": "CUST_SPEC.pdf"}, headers=auth).json()["job"]
    for _ in range(50):
        state = client.get(f"/api/v1/documents/fields/{job}", headers=auth).json()
        if state["done"]:
            break
        time.sleep(0.1)
    assert state["rows"][0]["column"] == "CUST-NO" and not state["message"]
    assert client.post("/api/v1/documents/fields", files=files, data={"name": "READ_ME.txt"}, headers=auth).status_code == 422
    assert client.post("/api/v1/documents/fields", files=files, data={"name": "ELSE.pdf"}, headers=auth).status_code == 404
    try:
        kept = client.put("/api/v1/targets/CUST_SPEC", json={"name": "Customer", "rows": state["rows"]}, headers=auth)
        assert kept.status_code == 200, kept.text
        assert any(t["table"] == "CUST_SPEC" for t in kept.json()["tables"])
        assert client.put("/api/v1/targets/CUST_SPEC", json={"rows": [{"column": ""}]}, headers=auth).status_code == 422
    finally:
        client.delete("/api/v1/targets/CUST_SPEC", headers=auth)


def test_every_refusal_is_logged_with_its_reason(caplog):
    with caplog.at_level("WARNING", logger="uvicorn.error"):
        assert client.post("/api/v1/suggest", files=_csv(b"x\n1\n"), data={"source_system": " "}).status_code == 422
        assert client.post("/api/v1/suggest", files=_csv(b"x\n1\n")).status_code == 422          # a form field missing
    said = caplog.text
    assert "POST /api/v1/suggest refused 422: name the source system" in said and "source_system" in said.split("name the source system")[1]
