"""samples/bulk/fictitious_target_tables.zip: invented target tables, one workbook each (a Dictionary sheet under
a title line, a Data sheet), to try the upload of several tables at once. Nothing in it is real."""
import io, random, sys, zipfile
from pathlib import Path
import pandas as pd

rng = random.Random(11)
N = 1500
HEAD = ["Column Name", "Data Type", "Length", "Short Description", "Long Description", "Mandatory", "Primary Key", "Code Value Domain", "Code Value Number"]
day = lambda lo, hi: (pd.Timestamp("2015-01-01") + pd.Timedelta(days=rng.randint(lo, hi))).strftime("%Y-%m-%d")
pick = lambda values, weights=None: lambda i: rng.choices(values, weights)[0]
FIRST, LAST = ["Asha", "Bruno", "Chen", "Dalia", "Emeka", "Farah", "Goran", "Hana", "Ivo", "Jun"], ["Okafor", "Lindqvist", "Marin", "Novak", "Tanaka", "Verma", "Weiss", "Yilmaz"]
CITY = ["Northport", "Eastvale", "Riverton", "Kingsmere", "Oldbridge", "Westhaven"]

# column: (type, length, short, long, mandatory, key, domain, allowed, maker)
TABLES = {
    "ACCOUNT_MASTER": [
        ("ACCT_ID", "VARCHAR2", 12, "Account identifier", "The number the bank knows an account by.", "Y", "Y", "", "", lambda i: f"AC{100000 + i}"),
        ("CUST_ID", "VARCHAR2", 10, "Customer identifier", "The customer who holds the account.", "Y", "", "", "", lambda i: f"CU{50000 + i % 600}"),
        ("ACCT_STAT", "CHAR", 1, "Account status", "Where the account stands in its life.", "Y", "", "d_AccountStatus", "1=Active; 2=Dormant; 9=Closed", pick(["1", "2", "9"], [8, 1, 1])),
        ("PROD_CD", "VARCHAR2", 4, "Product code", "The product the account was opened under.", "Y", "", "d_Product", "SAV=Savings; CUR=Current; TDP=Term deposit", pick(["SAV", "CUR", "TDP"])),
        ("CCY_CD", "CHAR", 3, "Currency", "The currency the account is kept in.", "Y", "", "d_Currency", "GBP, EUR, USD", pick(["GBP", "EUR", "USD"], [6, 2, 2])),
        ("OPEN_DT", "DATE", "", "Opening date", "The day the account was opened.", "Y", "", "", "", lambda i: day(0, 2500)),
        ("CLOSE_DT", "DATE", "", "Closing date", "The day the account was closed, if it was.", "N", "", "", "", lambda i: day(2600, 3900) if rng.random() < 0.1 else ""),
        ("LEDGER_BAL", "NUMBER", 18, "Ledger balance", "The balance as booked at the end of the last day.", "Y", "", "", "", lambda i: f"{rng.uniform(0, 90000):.2f}"),
        ("AVAIL_BAL", "NUMBER", 18, "Available balance", "The balance the holder may draw on now.", "Y", "", "", "", lambda i: f"{rng.uniform(0, 80000):.2f}"),
        ("JOINT_FLG", "CHAR", 1, "Joint account flag", "Whether more than one customer holds the account.", "N", "", "d_YesNo", "Y, N", pick(["Y", "N"], [1, 4])),
    ],
    "CUSTOMER_PROFILE": [
        ("CUST_ID", "VARCHAR2", 10, "Customer identifier", "The number the bank knows a customer by.", "Y", "Y", "", "", lambda i: f"CU{50000 + i}"),
        ("FULL_NM", "VARCHAR2", 80, "Full name", "The customer's name as on their documents.", "Y", "", "", "", lambda i: f"{rng.choice(FIRST)} {rng.choice(LAST)}"),
        ("BIRTH_DT", "DATE", "", "Date of birth", "The customer's date of birth.", "N", "", "", "", lambda i: (pd.Timestamp("1950-01-01") + pd.Timedelta(days=rng.randint(0, 18000))).strftime("%Y-%m-%d")),
        ("RISK_CD", "CHAR", 1, "Risk grade", "How the bank grades the customer's risk.", "Y", "", "d_RiskGrade", "A, B, C, D", pick(["A", "B", "C", "D"], [4, 3, 2, 1])),
        ("SEGMENT_CD", "VARCHAR2", 3, "Segment", "The part of the business that serves the customer.", "Y", "", "d_Segment", "RET=Retail; SME=Small business; PRV=Private", pick(["RET", "SME", "PRV"], [7, 2, 1])),
        ("CITY_NM", "VARCHAR2", 40, "City", "The city of the customer's main address.", "N", "", "", "", pick(CITY)),
        ("EMAIL_ADDR", "VARCHAR2", 80, "E-mail address", "Where the customer is written to.", "N", "", "", "", lambda i: f"person{i}@example.test"),
        ("STAFF_FLG", "CHAR", 1, "Staff flag", "Whether the customer works for the bank.", "N", "", "d_YesNo", "Y, N", pick(["Y", "N"], [1, 19])),
        ("ONBOARD_DT", "DATE", "", "Onboarding date", "The day the customer was taken on.", "Y", "", "", "", lambda i: day(0, 3000)),
    ],
    "CARD_DETAILS": [
        ("CARD_ID", "VARCHAR2", 12, "Card identifier", "The bank's own number for a card; not the number on the card.", "Y", "Y", "", "", lambda i: f"CD{700000 + i}"),
        ("ACCT_ID", "VARCHAR2", 12, "Account identifier", "The account the card draws on.", "Y", "", "", "", lambda i: f"AC{100000 + i % 1500}"),
        ("CARD_TYPE", "VARCHAR2", 3, "Card type", "Debit, credit or prepaid.", "Y", "", "d_CardType", "DBT=Debit; CRD=Credit; PRE=Prepaid", pick(["DBT", "CRD", "PRE"], [6, 3, 1])),
        ("CARD_STAT", "CHAR", 1, "Card status", "Whether the card can be used.", "Y", "", "d_CardStatus", "A=Active; B=Blocked; X=Expired", pick(["A", "B", "X"], [8, 1, 1])),
        ("ISSUE_DT", "DATE", "", "Issue date", "The day the card was issued.", "Y", "", "", "", lambda i: day(1500, 3500)),
        ("EXPIRY_DT", "DATE", "", "Expiry date", "The last day the card is valid.", "Y", "", "", "", lambda i: day(3600, 5200)),
        ("DAILY_LIMIT", "NUMBER", 12, "Daily limit", "The most that may be spent on the card in a day.", "N", "", "", "", pick(["500.00", "1000.00", "2500.00", "5000.00"])),
        ("CONTACTLESS_FLG", "CHAR", 1, "Contactless flag", "Whether contactless payment is switched on.", "N", "", "d_YesNo", "Y, N", pick(["Y", "N"], [4, 1])),
    ],
    "BRANCH_REF": [
        ("BRANCH_CD", "VARCHAR2", 6, "Branch code", "The code of a branch.", "Y", "Y", "", "", lambda i: f"BR{1000 + i}"),
        ("BRANCH_NM", "VARCHAR2", 60, "Branch name", "What the branch is called.", "Y", "", "", "", lambda i: f"{rng.choice(CITY)} {rng.choice(['Central', 'Market Street', 'Station Road', 'Harbour'])} {i}"),
        ("REGION_CD", "VARCHAR2", 2, "Region", "The region the branch reports to.", "Y", "", "d_Region", "N=North; S=South; E=East; W=West", pick(["N", "S", "E", "W"])),
        ("OPEN_DT", "DATE", "", "Opening date", "The day the branch opened.", "N", "", "", "", lambda i: day(-9000, 2000)),
        ("ATM_CNT", "NUMBER", 3, "Number of cash machines", "How many cash machines the branch has.", "N", "", "", "", lambda i: str(rng.randint(0, 8))),
    ],
    "TXN_LEDGER": [
        ("TXN_ID", "VARCHAR2", 14, "Transaction identifier", "The number of one booked transaction.", "Y", "Y", "", "", lambda i: f"TX{90000000 + i}"),
        ("ACCT_ID", "VARCHAR2", 12, "Account identifier", "The account the transaction was booked on.", "Y", "", "", "", lambda i: f"AC{100000 + rng.randint(0, 1499)}"),
        ("TXN_DT", "DATE", "", "Transaction date", "The day the transaction was made.", "Y", "", "", "", lambda i: day(3000, 3900)),
        ("VALUE_DT", "DATE", "", "Value date", "The day from which the amount counts for interest.", "Y", "", "", "", lambda i: day(3000, 3905)),
        ("TXN_AMT", "NUMBER", 18, "Amount", "The amount of the transaction.", "Y", "", "", "", lambda i: f"{rng.uniform(1, 4000):.2f}"),
        ("DR_CR_IND", "CHAR", 1, "Debit or credit", "Whether the amount was taken from or added to the account.", "Y", "", "d_DebitCredit", "D=Debit; C=Credit", pick(["D", "C"], [3, 2])),
        ("CHANNEL_CD", "VARCHAR2", 3, "Channel", "How the transaction reached the bank.", "N", "", "d_Channel", "BRN, ATM, WEB, MOB", pick(["BRN", "ATM", "WEB", "MOB"], [1, 2, 3, 4])),
        ("NARRATIVE", "VARCHAR2", 140, "Narrative", "The text shown on the statement.", "N", "", "", "", lambda i: rng.choice(["Card payment", "Standing order", "Salary", "Cash withdrawal", "Transfer to savings", "Direct debit utilities"]) + f" ref {rng.randint(1000, 9999)}"),
    ],
}


def data(table, columns, drop_from_data=()):
    n = 40 if table == "BRANCH_REF" else N
    return pd.DataFrame({c[0]: [c[9](i) for i in range(n)] for c in columns if c[0] not in drop_from_data})


def workbook(table, columns, drop_from_data=(), with_data=True):
    book = io.BytesIO()
    with pd.ExcelWriter(book, engine="openpyxl") as w:
        rows = [[f"Data dictionary: {table} (fictitious)"] + [None] * (len(HEAD) - 1), [None] * len(HEAD), HEAD] + [list(c[:9]) for c in columns]
        pd.DataFrame(rows).to_excel(w, sheet_name="Dictionary", header=False, index=False)
        if with_data:
            data(table, columns, drop_from_data).to_excel(w, sheet_name="Data", index=False)
    return book.getvalue()


out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples/bulk/fictitious_target_tables.zip")
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for table, columns in TABLES.items():
        z.writestr(f"{table}.xlsx", workbook(table, columns))
    # two files that do not fit, to see how they are reported: data short of two dictionary columns; a note that is no workbook
    z.writestr("LOAN_SCHEDULE.xlsx", workbook("LOAN_SCHEDULE", TABLES["TXN_LEDGER"], drop_from_data=("VALUE_DT", "NARRATIVE")))
    z.writestr("READ_ME.txt", "Fictitious target tables for trying the upload. Nothing in here is real.\n")
print(out, out.stat().st_size // 1024, "KB")

# The same tables as they usually come: a zip of metadata workbooks, and later a zip of data CSVs, paired by name
rng.seed(11)
with zipfile.ZipFile(out.parent / "fictitious_metadata.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for table, columns in TABLES.items():
        z.writestr(f"{table}_metadata.xlsx", workbook(table, columns, with_data=False))
    z.writestr("LOAN_SCHEDULE_metadata.xlsx", workbook("LOAN_SCHEDULE", TABLES["TXN_LEDGER"], with_data=False))
    z.writestr("ACCOUNT_MASTER.csv", data("ACCOUNT_MASTER", TABLES["ACCOUNT_MASTER"]).to_csv(index=False))  # a data file in the wrong upload
with zipfile.ZipFile(out.parent / "fictitious_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for table in ("ACCOUNT_MASTER", "BRANCH_REF", "CUSTOMER_PROFILE"):
        z.writestr(f"{table}.csv", data(table, TABLES[table]).to_csv(index=False))
    z.writestr("TXN_LEDGER_data.csv", data("TXN_LEDGER", TABLES["TXN_LEDGER"]).to_csv(index=False))   # named with a suffix
    z.writestr("LOAN_SCHEDULE.csv", data("LOAN_SCHEDULE", TABLES["TXN_LEDGER"], drop_from_data=("VALUE_DT", "NARRATIVE")).to_csv(index=False))  # short of two columns
    z.writestr("STANDING_ORDERS.csv", "SO_ID,AMOUNT" + chr(10) + "S1,10.00" + chr(10))                                  # no metadata for it
    # CARD_DETAILS has no data file: it stays on its names
for f in ("fictitious_metadata.zip", "fictitious_data.zip"):
    print(out.parent / f, (out.parent / f).stat().st_size // 1024, "KB")
