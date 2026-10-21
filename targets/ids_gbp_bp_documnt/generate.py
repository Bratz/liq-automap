"""Synthetic target data for the BaNCS table of IDS_GBP_BP_DOCUMNT_V1.0 (BP documents), in the layout
LIQ_TARGET_DIR expects: the table's CSV, datatypes.csv, codes.csv and tables.csv, written next to this file.

Column names, datatypes, lengths, mandatory flags and code lists are the specification's. The values
are invented: the specification gives formats only for ROW_ID and the dates (YYYYMMDD).

  python targets/ids_gbp_bp_documnt/generate.py [ROWS]     default 1000
"""
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

TABLE = "IDS_GBP_BP_DOCUMNT"
TABLE_NAME = "Business Partner Document"  # what the table is called in words
# (column, datatype, mandatory, code list) in the specification's order, S.No 1 to 23
# What the specification says beyond the columns: its mapping status (NA: not mapped in this migration;
# DERIVED: worked out, not taken from a source) and the values its target comments default columns to.
STATUS = {"OLD_ACNT_NO": "NA", "OLD_REF_ACNT_NO": "NA", "OLD_INSTRMNT_ID": "NA", "OLD_BP_NUM_REF": "NA", "DOC_TXN_NUM": "DERIVED"}
DEFAULT = {"DOC_STAT": "7", "VRSN_NUM": "1", "DCMNT_LVL_TYPE": "41"}
COLUMNS = [
    ("ROW_ID", "VARCHAR2(20)", True, ""), ("OU_ID", "VARCHAR2(15)", True, ""), ("OLD_BP_NUM", "VARCHAR2(60)", True, ""),
    ("DOC_PRPS", "NUMBER(3)", True, "d_DocRqdPurpose"), ("DOC_CODE", "NUMBER(3)", True, "d_RcvDocCode"),
    ("DOC_STAT", "NUMBER(2)", True, "d_DocStatus"), ("REMARKS", "VARCHAR2(400)", False, ""),
    ("ISSUE_DT", "DATE", True, ""), ("DEMAND_DT", "DATE", False, ""), ("SIGNED_DT", "DATE", False, ""),
    ("NXT_REVIEW_DT", "DATE", False, ""), ("RCVD_DT", "DATE", False, ""), ("EXPIRY_DT", "DATE", False, ""),
    ("IMG_LOC", "VARCHAR2(2000)", False, ""), ("IMG_EXT", "VARCHAR2(5)", False, ""), ("SCANNED_DT", "DATE", False, ""),
    ("VRSN_NUM", "NUMBER(3)", True, ""), ("DCMNT_LVL_TYPE", "NUMBER(2)", True, "d_DocLvl"),
    ("OLD_ACNT_NO", "VARCHAR2(20)", False, ""), ("OLD_REF_ACNT_NO", "VARCHAR2(20)", False, ""),
    ("OLD_INSTRMNT_ID", "NUMBER(9)", False, ""), ("OLD_BP_NUM_REF", "VARCHAR2(15)", False, ""),
    ("DOC_TXN_NUM", "NUMBER(9)", False, ""),
]
# S.No 1 to 23: the specification's "Short description", the logical name of each field
NAMES = ["Row Id", "Operational Unit", "Old BP Reference", "Document Purpose", "Document Code", "Document Status", "Remarks", "Issue date",
         "Demand Date", "Signed Date", "Next Review Date", "Received Date", "Expiry Date", "Image Location", "Image Extension", "Scanned Date",
         "Version Number", "Document Level Type", "Old Account no", "Old reference account no", "Old Instrument ID", "Old reference customer no",
         "Document Txn number"]
CODES = {
    "d_DocRqdPurpose": {1: "AccountOpening", 2: "BPOpening", 3: "PortfolioOpenin", 4: "AccOprtnByPrxy", 5: "DerivativeTradi",
                        6: "Loan", 7: "MMDeposit", 8: "RenunciationFor", 9: "InvstmntAcnt", 10: "SightAcnt"},
    "d_RcvDocCode": {1: "DeedOfPledge", 2: "MortgageNote", 3: "InsurancePolicy", 4: "BankGuarantee", 5: "FinancialStmt",
                     11: "ResProof", 12: "RefLetter", 13: "IncrptnDoc", 14: "AccntOpnForm", 15: "SpcmnSgntur"},
    # the specification lists these values without naming the list; d_DocStatus is a made-up name
    "d_DocStatus": {2: "Not Received", 3: "Expired", 6: "OK", 7: "Received", 8: "Rejected", 9: "Waived", 10: "Not Required",
                    11: "Deffered", 13: "Received OK", 14: "Deferred", 15: "Archived"},
    "d_DocLvl": {41: "BP", 44: "Account", 46: "Deposit", 45: "LOC", 49: "BankGuarantee", 48: "Collateral", 50: "Limit", 47: "Loan"},
}
REMARKS = ["Original sighted at branch", "Certified copy held", "Received by post", "Renewal requested from client",
           "Signature verified against specimen", "Translation attached", "Supersedes earlier version", "Scanned from microfiche"]


def rows(n, seed=0):
    r = random.Random(seed)
    ymd = lambda d: d.strftime("%Y%m%d")
    maybe = lambda value, p: value if r.random() < p else ""  # optional columns are sometimes empty
    digits = lambda k: "".join(r.choice("0123456789") for _ in range(k))
    partners = [f"BP{digits(8)}" for _ in range(max(1, n // 4))]  # a business partner has several documents
    out = []
    for i in range(1, n + 1):
        bp = r.choice(partners)
        issued = date(2012, 1, 1) + timedelta(days=r.randrange(4700))
        received = issued + timedelta(days=r.randrange(0, 30))
        expired = r.random() < 0.12
        level = r.choices([41, 44, 47, 46, 48, 45, 49, 50], [70, 12, 6, 4, 3, 2, 2, 1])[0]  # the specification defaults to 41 (BP)
        ext = maybe(r.choice(["pdf", "tif", "jpg", "png", "tiff"]), 0.8)
        out.append({
            "ROW_ID": f"R{i:016d}",                                   # the one format the specification gives
            "OU_ID": r.choice(["GB0010001", "GB0010002", "GB0020001"]),
            "OLD_BP_NUM": bp,
            "DOC_PRPS": r.choice(list(CODES["d_DocRqdPurpose"])),
            "DOC_CODE": r.choice(list(CODES["d_RcvDocCode"])),
            "DOC_STAT": 3 if expired else 7,                          # only received (7) and expired (3) are migrated
            "REMARKS": maybe(r.choice(REMARKS), 0.4),
            "ISSUE_DT": ymd(issued),
            "DEMAND_DT": maybe(ymd(issued - timedelta(days=r.randrange(1, 45))), 0.5),
            "SIGNED_DT": maybe(ymd(issued + timedelta(days=r.randrange(0, 10))), 0.7),
            "NXT_REVIEW_DT": maybe(ymd(issued + timedelta(days=365 * r.choice([1, 2, 3]))), 0.5),
            "RCVD_DT": maybe(ymd(received), 0.9),
            "EXPIRY_DT": ymd(issued + timedelta(days=365 * r.choice([1, 2, 5]))) if expired else maybe(ymd(issued + timedelta(days=365 * r.choice([3, 5, 10]))), 0.4),
            "IMG_LOC": f"/dms/bp/{bp}/DOC{digits(9)}.{ext}" if ext else "",
            "IMG_EXT": ext,
            "SCANNED_DT": maybe(ymd(received + timedelta(days=r.randrange(0, 5))), 0.8) if ext else "",
            "VRSN_NUM": r.choices([1, 2, 3], [90, 8, 2])[0],          # the specification defaults to 1
            "DCMNT_LVL_TYPE": level,
            "OLD_ACNT_NO": f"{digits(4)}-{digits(10)}" if level != 41 else "",
            "OLD_REF_ACNT_NO": maybe(f"{digits(4)}-{digits(10)}", 0.3) if level != 41 else "",
            "OLD_INSTRMNT_ID": digits(9).lstrip("0") if level in (46, 47, 49) else "",
            "OLD_BP_NUM_REF": maybe(r.choice(partners), 0.15),
            "DOC_TXN_NUM": str(100000000 + i),                        # derived in BaNCS; a running number here
        })
    return pd.DataFrame(out, columns=[c for c, *_ in COLUMNS], dtype=str)


if __name__ == "__main__":
    out = Path(__file__).parent
    data = rows(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
    data.to_csv(out / f"{TABLE}.csv", index=False)
    pd.DataFrame([(TABLE, c, d, code, "Y" if must else "", "Y" if c == "ROW_ID" else "", name) for (c, d, must, code), name in zip(COLUMNS, NAMES)],
                 columns=["table", "column", "datatype", "code_name", "mandatory", "key", "name"]).assign(
        status=lambda d: d["column"].map(STATUS).fillna(""), default=lambda d: d["column"].map(DEFAULT).fillna("")).to_csv(out / "datatypes.csv", index=False)
    pd.DataFrame([(TABLE, TABLE_NAME)], columns=["table", "name"]).to_csv(out / "tables.csv", index=False)
    pd.DataFrame([(name, value, text) for name, entries in CODES.items() for value, text in entries.items()],
                 columns=["code_name", "code_value", "description"]).to_csv(out / "codes.csv", index=False)
    # self-check: the files say what the specification says
    assert data.ROW_ID.is_unique and data.ROW_ID.str.fullmatch(r"R\d{16}").all()
    for c, d, must, code in COLUMNS:
        width = int(d[d.index("(") + 1:-1]) if "(" in d else 8
        assert data[c].str.len().max() <= width, c
        assert not must or (data[c] != "").all(), c
        assert not code or set(data[c]) <= {str(v) for v in CODES[code]}, c
        assert d != "DATE" or data[c][data[c] != ""].str.fullmatch(r"(19|20)\d{6}").all(), c
    print(f"wrote {TABLE}.csv ({len(data)} rows, {len(COLUMNS)} columns), datatypes.csv and codes.csv to {out}")
