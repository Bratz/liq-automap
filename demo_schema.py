"""Built-in demo target schema: an invented corporate loan-servicing database with synthetic data.

Eleven tables, 130 columns, keys that join, and the usual lookalikes (several amount, date, rate and
code columns per table). The contact table holds a person's name in three columns and an address
in one, the shapes a source file tends to split or merge differently.
36 columns are coded: they hold a number of up to three digits from one of
23 code lists (d_LoanStatus: 4 = Active ...), several of which are shared between columns.
It is NOT a real system's schema: the code lists, ID formats and value ranges are plausible
inventions. Seeded, so the same seed gives identical tables.

  python demo_schema.py OUT_DIR    write one CSV per table, datatypes.csv (with each coded column's
                                   code_name) and codes.csv: the layout LIQ_TARGET_DIR expects
"""
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

# table -> [(column, declared datatype)]. The datatype network is trained on these labels.
SCHEMA = {
    "customer": [
        ("customer_id", "CHAR(9)"), ("legal_name", "VARCHAR(120)"), ("customer_type", "CHAR(3)"),
        ("tax_id", "VARCHAR(12)"), ("lei", "CHAR(20)"), ("industry_code", "CHAR(4)"), ("country_code", "CHAR(2)"),
        ("risk_rating", "VARCHAR(4)"), ("onboarding_date", "DATE"), ("relationship_manager", "VARCHAR(60)"),
        ("contact_email", "VARCHAR(120)"), ("contact_phone", "VARCHAR(20)"), ("kyc_status", "VARCHAR(10)"),
        ("annual_revenue", "DECIMAL(18,2)"), ("active_flag", "CHAR(1)"),
    ],
    "facility": [
        ("facility_id", "CHAR(10)"), ("customer_id", "CHAR(9)"), ("facility_type", "VARCHAR(4)"),
        ("facility_name", "VARCHAR(80)"), ("currency", "CHAR(3)"), ("commitment_amount", "DECIMAL(18,2)"),
        ("utilized_amount", "DECIMAL(18,2)"), ("available_amount", "DECIMAL(18,2)"), ("signing_date", "DATE"),
        ("effective_date", "DATE"), ("maturity_date", "DATE"), ("margin_bps", "INTEGER"),
        ("commitment_fee_bps", "INTEGER"), ("agent_bank", "VARCHAR(80)"), ("syndicated_flag", "CHAR(1)"),
        ("purpose_code", "CHAR(3)"), ("status", "VARCHAR(10)"),
    ],
    "loan": [
        ("loan_id", "CHAR(13)"), ("facility_id", "CHAR(10)"), ("customer_id", "CHAR(9)"), ("currency", "CHAR(3)"),
        ("principal_amount", "DECIMAL(18,2)"), ("outstanding_amount", "DECIMAL(18,2)"), ("start_date", "DATE"),
        ("maturity_date", "DATE"), ("rate_type", "VARCHAR(5)"), ("base_rate_code", "VARCHAR(8)"),
        ("spread_bps", "INTEGER"), ("all_in_rate", "DECIMAL(9,6)"), ("interest_basis", "VARCHAR(7)"),
        ("repayment_frequency", "CHAR(1)"), ("next_reset_date", "DATE"), ("booking_branch", "CHAR(4)"),
        ("status", "VARCHAR(10)"),
    ],
    "payment": [
        ("payment_id", "CHAR(11)"), ("loan_id", "CHAR(13)"), ("payment_date", "DATE"), ("value_date", "DATE"),
        ("amount", "DECIMAL(18,2)"), ("currency", "CHAR(3)"), ("payment_type", "VARCHAR(4)"),
        ("method", "VARCHAR(6)"), ("reference", "VARCHAR(35)"), ("status", "VARCHAR(9)"), ("created_at", "TIMESTAMP"),
    ],
    "rate_fixing": [
        ("fixing_id", "CHAR(11)"), ("loan_id", "CHAR(13)"), ("fixing_date", "DATE"), ("base_rate_code", "VARCHAR(8)"),
        ("tenor", "VARCHAR(3)"), ("base_rate", "DECIMAL(9,6)"), ("spread_bps", "INTEGER"),
        ("all_in_rate", "DECIMAL(9,6)"), ("period_start", "DATE"), ("period_end", "DATE"), ("day_count", "INTEGER"),
    ],
    "collateral": [
        ("collateral_id", "CHAR(11)"), ("facility_id", "CHAR(10)"), ("collateral_type", "VARCHAR(4)"),
        ("description", "VARCHAR(200)"), ("currency", "CHAR(3)"), ("market_value", "DECIMAL(18,2)"),
        ("haircut_pct", "DECIMAL(5,2)"), ("valuation_date", "DATE"), ("lien_rank", "INTEGER"),
        ("insured_flag", "CHAR(1)"), ("location_country", "CHAR(2)"),
    ],
    "fee": [
        ("fee_id", "CHAR(11)"), ("facility_id", "CHAR(10)"), ("fee_type", "CHAR(3)"), ("amount", "DECIMAL(18,2)"),
        ("currency", "CHAR(3)"), ("accrual_start", "DATE"), ("accrual_end", "DATE"), ("due_date", "DATE"),
        ("paid_flag", "CHAR(1)"),
    ],
    "covenant": [
        ("covenant_id", "CHAR(9)"), ("facility_id", "CHAR(10)"), ("covenant_type", "VARCHAR(5)"),
        ("threshold_value", "DECIMAL(9,4)"), ("actual_value", "DECIMAL(9,4)"), ("test_date", "DATE"),
        ("test_frequency", "CHAR(1)"), ("compliance_status", "VARCHAR(8)"),
    ],
    "participation": [
        ("participation_id", "CHAR(11)"), ("facility_id", "CHAR(10)"), ("lender_name", "VARCHAR(80)"),
        ("lender_bic", "VARCHAR(11)"), ("lender_role", "VARCHAR(5)"), ("share_pct", "DECIMAL(7,4)"),
        ("commitment_amount", "DECIMAL(18,2)"), ("settlement_account", "VARCHAR(34)"),
    ],
    "contact": [
        ("contact_id", "CHAR(10)"), ("customer_id", "CHAR(9)"), ("first_name", "VARCHAR(40)"), ("middle_name", "VARCHAR(40)"),
        ("last_name", "VARCHAR(60)"), ("job_title", "VARCHAR(60)"), ("email", "VARCHAR(120)"), ("phone", "VARCHAR(20)"),
        ("address", "VARCHAR(200)"), ("birth_date", "DATE"), ("country_code", "CHAR(2)"), ("primary_flag", "CHAR(1)"),
        ("created_on", "DATE"),
    ],
    "gl_entry": [
        ("entry_id", "CHAR(14)"), ("loan_id", "CHAR(13)"), ("posting_date", "DATE"), ("gl_account", "CHAR(8)"),
        ("debit_credit", "CHAR(1)"), ("amount", "DECIMAL(18,2)"), ("currency", "CHAR(3)"), ("entry_type", "VARCHAR(4)"),
        ("narrative", "VARCHAR(140)"), ("batch_id", "CHAR(12)"),
    ],
}
# code_name -> {label the generator (and a typical source system) uses: (code value, description)}
CODES = {
    "d_Currency": {"USD": (840, "USD - US Dollar"), "EUR": (978, "EUR - Euro"), "GBP": (826, "GBP - Pound Sterling"),
                   "JPY": (392, "JPY - Japanese Yen"), "CHF": (756, "CHF - Swiss Franc"), "SGD": (702, "SGD - Singapore Dollar"),
                   "AUD": (36, "AUD - Australian Dollar"), "CAD": (124, "CAD - Canadian Dollar"), "HKD": (344, "HKD - Hong Kong Dollar")},
    "d_Country": {"US": (840, "US - United States"), "GB": (826, "GB - United Kingdom"), "DE": (276, "DE - Germany"),
                  "FR": (250, "FR - France"), "NL": (528, "NL - Netherlands"), "CH": (756, "CH - Switzerland"),
                  "SG": (702, "SG - Singapore"), "JP": (392, "JP - Japan"), "AU": (36, "AU - Australia"),
                  "CA": (124, "CA - Canada"), "HK": (344, "HK - Hong Kong"), "IN": (356, "IN - India"),
                  "BR": (76, "BR - Brazil"), "ES": (724, "ES - Spain"), "IT": (380, "IT - Italy"), "SE": (752, "SE - Sweden")},
    "d_YesNo": {"Y": (1, "Yes"), "N": (0, "No")},
    "d_CustomerType": {"COR": (1, "Corporate"), "SME": (2, "Small and Medium Enterprise"), "FIN": (3, "Financial Institution"),
                       "SOV": (4, "Sovereign"), "PSE": (5, "Public Sector Entity")},
    "d_KycStatus": {"PASSED": (1, "Passed"), "PENDING": (2, "Pending"), "EXPIRED": (3, "Expired"), "FAILED": (4, "Failed")},
    "d_FacilityType": {"RCF": (10, "Revolving Credit Facility"), "TLA": (20, "Term Loan A"), "TLB": (21, "Term Loan B"),
                       "LC": (30, "Letter of Credit"), "BRDG": (40, "Bridge Loan"), "SWNG": (50, "Swingline")},
    "d_Purpose": {"WCP": (1, "Working Capital"), "CPX": (2, "Capital Expenditure"), "ACQ": (3, "Acquisition"),
                  "RFN": (4, "Refinancing"), "GEN": (5, "General Corporate Purposes"), "PRJ": (6, "Project Finance")},
    "d_FacilityStatus": {"PENDING": (2, "Pending"), "ACTIVE": (4, "Active"), "MATURED": (6, "Matured"), "CANCELLED": (8, "Cancelled")},
    "d_LoanStatus": {"PENDING": (2, "Pending"), "ACTIVE": (4, "Active"), "REPAID": (5, "Repaid"), "DEFAULTED": (7, "Defaulted"),
                     "WRITTENOFF": (9, "Written Off")},
    "d_RateType": {"FIXED": (1, "Fixed"), "FLOAT": (2, "Floating")},
    "d_BaseRate": {"SOFR": (1, "SOFR"), "EURIBOR": (2, "EURIBOR"), "SONIA": (3, "SONIA"), "TONAR": (4, "TONAR"),
                   "SARON": (5, "SARON"), "SORA": (6, "SORA"), "BBSW": (7, "BBSW"), "CORRA": (8, "CORRA"),
                   "HIBOR": (9, "HIBOR"), "FIXED": (99, "Fixed rate, no index")},
    "d_InterestBasis": {"ACT/360": (1, "Actual/360"), "ACT/365": (2, "Actual/365"), "30/360": (3, "30/360")},
    "d_Frequency": {"M": (1, "Monthly"), "Q": (3, "Quarterly"), "S": (6, "Semi-annual"), "A": (12, "Annual"),
                    "B": (99, "Bullet at maturity")},
    "d_PaymentType": {"PRIN": (1, "Principal"), "INT": (2, "Interest"), "FEE": (3, "Fee"), "PEN": (4, "Penalty")},
    "d_PaymentMethod": {"WIRE": (1, "Wire transfer"), "ACH": (2, "ACH"), "SWIFT": (3, "SWIFT"), "CHEQUE": (4, "Cheque"),
                        "INTRNL": (5, "Internal transfer")},
    "d_PaymentStatus": {"SETTLED": (1, "Settled"), "PENDING": (2, "Pending"), "FAILED": (3, "Failed"), "REVERSED": (4, "Reversed")},
    "d_CollateralType": {"RE": (1, "Real Estate"), "CASH": (2, "Cash"), "SEC": (3, "Securities"), "EQP": (4, "Equipment"),
                         "INV": (5, "Inventory"), "GUA": (6, "Guarantee")},
    "d_FeeType": {"ARR": (1, "Arrangement fee"), "CMT": (2, "Commitment fee"), "UTL": (3, "Utilisation fee"),
                  "AGY": (4, "Agency fee"), "AMD": (5, "Amendment fee")},
    "d_CovenantType": {"LEV": (1, "Leverage ratio"), "ICR": (2, "Interest cover ratio"), "DSCR": (3, "Debt service cover ratio"),
                       "CAPEX": (4, "Capital expenditure limit"), "NW": (5, "Net worth")},
    "d_ComplianceStatus": {"COMPLIED": (1, "Complied"), "BREACHED": (2, "Breached"), "WAIVED": (3, "Waived")},
    "d_LenderRole": {"AGENT": (1, "Agent"), "MLA": (2, "Mandated Lead Arranger"), "BOOK": (3, "Bookrunner"), "PART": (4, "Participant")},
    "d_DebitCredit": {"D": (1, "Debit"), "C": (2, "Credit")},
    "d_EntryType": {"ACCR": (1, "Accrual"), "DISB": (2, "Disbursement"), "REPY": (3, "Repayment"), "FEE": (4, "Fee"),
                    "WOFF": (5, "Write-off")},
}
# which target column uses which code list (what a data dictionary records per column)
SYNTHETIC_CODE_LINKS = {
    "customer.customer_type": "d_CustomerType", "customer.country_code": "d_Country", "customer.kyc_status": "d_KycStatus",
    "customer.active_flag": "d_YesNo",
    "facility.facility_type": "d_FacilityType", "facility.currency": "d_Currency", "facility.syndicated_flag": "d_YesNo",
    "facility.purpose_code": "d_Purpose", "facility.status": "d_FacilityStatus",
    "loan.currency": "d_Currency", "loan.rate_type": "d_RateType", "loan.base_rate_code": "d_BaseRate",
    "loan.interest_basis": "d_InterestBasis", "loan.repayment_frequency": "d_Frequency", "loan.status": "d_LoanStatus",
    "payment.currency": "d_Currency", "payment.payment_type": "d_PaymentType", "payment.method": "d_PaymentMethod",
    "payment.status": "d_PaymentStatus",
    "rate_fixing.base_rate_code": "d_BaseRate",
    "collateral.collateral_type": "d_CollateralType", "collateral.currency": "d_Currency", "collateral.insured_flag": "d_YesNo",
    "collateral.location_country": "d_Country",
    "fee.fee_type": "d_FeeType", "fee.currency": "d_Currency", "fee.paid_flag": "d_YesNo",
    "covenant.covenant_type": "d_CovenantType", "covenant.test_frequency": "d_Frequency",
    "covenant.compliance_status": "d_ComplianceStatus",
    "participation.lender_role": "d_LenderRole",
    "contact.country_code": "d_Country", "contact.primary_flag": "d_YesNo",
    "gl_entry.debit_credit": "d_DebitCredit", "gl_entry.currency": "d_Currency", "gl_entry.entry_type": "d_EntryType",
}
# the columns the target insists on (what a data dictionary records as NOT NULL)
SYNTHETIC_MANDATORY = [f"{t}.{c}" for t, cols in {
    "customer": ["customer_id", "legal_name", "customer_type", "country_code", "kyc_status"],
    "facility": ["facility_id", "customer_id", "facility_type", "currency", "commitment_amount", "status"],
    "loan": ["loan_id", "facility_id", "customer_id", "currency", "principal_amount", "start_date", "status"],
    "payment": ["payment_id", "loan_id", "payment_date", "amount", "currency", "status"],
    "rate_fixing": ["fixing_id", "loan_id", "fixing_date", "base_rate"],
    "collateral": ["collateral_id", "facility_id", "collateral_type"],
    "fee": ["fee_id", "facility_id", "fee_type", "amount", "currency"],
    "covenant": ["covenant_id", "facility_id", "covenant_type"],
    "participation": ["participation_id", "facility_id", "lender_name", "share_pct"],
    "contact": ["contact_id", "customer_id", "last_name", "country_code", "created_on"],
    "gl_entry": ["entry_id", "loan_id", "posting_date", "gl_account", "debit_credit", "amount", "currency"],
}.items() for c in cols]
# what identifies a row of each table (what a data dictionary records as the primary key): its first column
SYNTHETIC_KEYS = [f"{t}.{cols[0][0]}" for t, cols in SCHEMA.items()]
# a coded column stores the number, whatever width its label had
SCHEMA = {t: [(c, "SMALLINT" if f"{t}.{c}" in SYNTHETIC_CODE_LINKS else d) for c, d in cols] for t, cols in SCHEMA.items()}
SYNTHETIC_DATATYPES = {f"{t}.{c}": d for t, cols in SCHEMA.items() for c, d in cols}
SYNTHETIC_CODES = {name: {str(value): desc for value, desc in entries.values()} for name, entries in CODES.items()}

CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CHF", "SGD", "AUD", "CAD", "HKD"]
COUNTRIES = ["US", "GB", "DE", "FR", "NL", "CH", "SG", "JP", "AU", "CA", "HK", "IN", "BR", "ES", "IT", "SE"]
BASE_RATES = {"USD": "SOFR", "EUR": "EURIBOR", "GBP": "SONIA", "JPY": "TONAR", "CHF": "SARON", "SGD": "SORA",
              "AUD": "BBSW", "CAD": "CORRA", "HKD": "HIBOR"}
RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+", "B", "B-", "CCC"]
BRANCHES = ["NY01", "NY02", "LN01", "LN02", "FR01", "SG01", "HK01", "TK01", "SY01", "ZH01", "AM01", "TO01"]
FIRST = ["James", "Maria", "Wei", "Priya", "Lukas", "Sofia", "Ahmed", "Yuki", "Elena", "Carlos", "Anna", "David",
         "Fatima", "Oliver", "Chloe", "Rahul", "Ingrid", "Mateo", "Hannah", "Kenji"]
LAST = ["Smith", "Patel", "Garcia", "Nguyen", "Okafor", "Rossi", "Kim", "Mueller", "Silva", "Cohen", "Dubois",
        "Tanaka", "Jensen", "Kowalski", "Haddad", "Novak", "Fischer", "Moreau", "Singh", "Andersson"]
CO_A = ["Northwind", "Meridian", "Apex", "Bluewater", "Summit", "Harbor", "Ironbridge", "Cedar", "Atlas", "Vertex",
        "Kestrel", "Granite", "Pioneer", "Sterling", "Aurora", "Redwood", "Castle", "Halcyon", "Beacon", "Orchard"]
CO_B = ["Energy", "Logistics", "Foods", "Pharma", "Steel", "Shipping", "Telecom", "Retail", "Mining", "Chemicals",
        "Aviation", "Utilities", "Properties", "Motors", "Textiles", "Software", "Paper", "Agri", "Media", "Hotels"]
CO_SFX = ["Ltd", "Inc", "GmbH", "PLC", "S.A.", "Holdings Ltd", "Group", "B.V.", "Corp", "Pte Ltd", "AG", "LLC"]
BANKS = ["First Continental Bank", "Union Meridian Bank", "Banque Lumiere", "Nordhavn Bank", "Pacific Crest Bank",
         "Alpen Kreditbank", "Thames Mercantile", "Sakura Trust Bank", "Harbourfront Bank", "Maple Commerce Bank",
         "Iberia Credito", "Rhine Landesbank", "Southern Cross Bank", "Lion City Bank", "Atlantic Savings Bank"]
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def synthetic(n=400, seed=0, coded=True):
    """{table: DataFrame of strings}, n rows per table, columns exactly as in SCHEMA.
    coded=False keeps the labels (ACTIVE, USD, Y) in coded columns instead of the code numbers:
    the same data as a source system that uses mnemonics would hold it."""
    r = random.Random(seed)
    day = lambda a, b: date.fromordinal(r.randint(date(a, 1, 1).toordinal(), date(b, 12, 31).toordinal()))
    after = lambda d, lo, hi: d + timedelta(days=r.randint(lo, hi))
    digits = lambda k: "".join(r.choice("0123456789") for _ in range(k))
    code = lambda chars, k: "".join(r.choice(chars) for _ in range(k))
    money = lambda lo, hi: f"{round(r.uniform(lo, hi), 2):.2f}"
    yn = lambda p: "Y" if r.random() < p else "N"
    blank = lambda value, p: "" if r.random() < p else value  # optional columns are sometimes empty
    person = lambda: f"{r.choice(FIRST)} {r.choice(LAST)}"
    company = lambda: f"{r.choice(CO_A)} {r.choice(CO_B)} {r.choice(CO_SFX)}"

    # ---- customer -------------------------------------------------------------------------
    cust = []
    for _ in range(n):
        name = company()
        cust.append({
            "customer_id": "C" + digits(8), "legal_name": name,
            "customer_type": r.choices(["COR", "SME", "FIN", "SOV", "PSE"], [50, 30, 12, 3, 5])[0],
            "tax_id": blank(f"{digits(2)}-{digits(7)}", 0.05), "lei": blank(digits(4) + "00" + code(ALNUM, 12) + digits(2), 0.2),
            "industry_code": digits(4), "country_code": r.choice(COUNTRIES), "risk_rating": r.choice(RATINGS),
            "onboarding_date": day(2005, 2024).isoformat(), "relationship_manager": person(),
            "contact_email": f"treasury@{name.split()[0].lower()}{name.split()[1].lower()}.example",
            "contact_phone": f"+{r.randint(1, 99)} {digits(3)} {digits(3)} {digits(4)}",
            "kyc_status": r.choices(["PASSED", "PENDING", "EXPIRED", "FAILED"], [80, 10, 8, 2])[0],
            "annual_revenue": money(2e6, 9e9), "active_flag": yn(0.9),
        })

    # ---- facility -------------------------------------------------------------------------
    fac = []
    for _ in range(n):
        c, ccy = r.choice(cust), r.choice(CURRENCIES)
        signed = day(2015, 2024)
        commit = round(r.uniform(5e6, 2e9), -4)
        used = round(commit * r.random(), 2)
        ftype = r.choice(["RCF", "TLA", "TLB", "LC", "BRDG", "SWNG"])
        fac.append({
            "facility_id": "FAC-" + digits(6), "customer_id": c["customer_id"], "facility_type": ftype,
            "facility_name": f"{c['legal_name'].split()[0]} {ftype} {signed.year}", "currency": ccy,
            "commitment_amount": f"{commit:.2f}", "utilized_amount": f"{used:.2f}", "available_amount": f"{commit - used:.2f}",
            "signing_date": signed.isoformat(), "effective_date": after(signed, 0, 30).isoformat(),
            "maturity_date": after(signed, 365, 365 * 7).isoformat(), "margin_bps": str(r.randrange(75, 600, 5)),
            "commitment_fee_bps": str(r.randrange(10, 80, 5)), "agent_bank": r.choice(BANKS), "syndicated_flag": yn(0.6),
            "purpose_code": r.choice(["WCP", "CPX", "ACQ", "RFN", "GEN", "PRJ"]),
            "status": r.choices(["ACTIVE", "MATURED", "CANCELLED", "PENDING"], [70, 15, 5, 10])[0],
        })

    # ---- loan (drawdowns under a facility) ------------------------------------------------
    loans = []
    for _ in range(n):
        f = r.choice(fac)
        start = day(2016, 2024)
        principal = round(r.uniform(1e5, 5e8), 2)
        fixed = r.random() < 0.25
        spread = r.randrange(50, 550, 5)
        loans.append({
            "loan_id": f"LN-{start.year}-{digits(5)}", "facility_id": f["facility_id"], "customer_id": f["customer_id"],
            "currency": f["currency"], "principal_amount": f"{principal:.2f}",
            "outstanding_amount": f"{principal * r.choice([1, 1, r.random()]):.2f}", "start_date": start.isoformat(),
            "maturity_date": after(start, 30, 365 * 6).isoformat(), "rate_type": "FIXED" if fixed else "FLOAT",
            "base_rate_code": "FIXED" if fixed else BASE_RATES[f["currency"]], "spread_bps": str(spread),
            "all_in_rate": f"{r.uniform(0.2, 6) + spread / 100:.6f}",
            "interest_basis": r.choice(["ACT/360", "ACT/365", "30/360"]), "repayment_frequency": r.choice("MQSAB"),
            "next_reset_date": "" if fixed else day(2024, 2025).isoformat(), "booking_branch": r.choice(BRANCHES),
            "status": r.choices(["ACTIVE", "REPAID", "DEFAULTED", "PENDING", "WRITTENOFF"], [65, 22, 3, 8, 2])[0],
        })

    # ---- payment --------------------------------------------------------------------------
    pay = []
    for _ in range(n):
        ln = r.choice(loans)
        paid = day(2017, 2025)
        ptype = r.choices(["PRIN", "INT", "FEE", "PEN"], [35, 50, 12, 3])[0]
        pay.append({
            "payment_id": "P" + digits(10), "loan_id": ln["loan_id"], "payment_date": paid.isoformat(),
            "value_date": after(paid, 0, 3).isoformat(), "amount": money(500, 4e7), "currency": ln["currency"],
            "payment_type": ptype, "method": r.choice(["WIRE", "ACH", "SWIFT", "CHEQUE", "INTRNL"]),
            "reference": f"{ptype} {ln['loan_id']} {r.choice(['instalment', 'interest', 'prepayment', 'settlement', 'adj'])} {digits(4)}",
            "status": r.choices(["SETTLED", "PENDING", "FAILED", "REVERSED"], [85, 8, 4, 3])[0],
            "created_at": f"{paid.isoformat()} {r.randint(7, 19):02d}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}",
        })

    # ---- rate_fixing ----------------------------------------------------------------------
    fix = []
    for _ in range(n):
        ln = r.choice([x for x in loans if x["rate_type"] == "FLOAT"])
        fixed_on = day(2018, 2025)
        days = r.choice([1, 28, 30, 31, 90, 91, 92, 181, 182, 184, 365])
        base, spread = r.uniform(-0.5, 5.5), int(ln["spread_bps"])
        fix.append({
            "fixing_id": "RF" + digits(9), "loan_id": ln["loan_id"], "fixing_date": fixed_on.isoformat(),
            "base_rate_code": ln["base_rate_code"], "tenor": {1: "ON"}.get(days, f"{round(days / 30.4)}M"),
            "base_rate": f"{base:.6f}", "spread_bps": str(spread), "all_in_rate": f"{base + spread / 100:.6f}",
            "period_start": after(fixed_on, 2, 2).isoformat(), "period_end": after(fixed_on, 2 + days, 2 + days).isoformat(),
            "day_count": str(days),
        })

    # ---- collateral -----------------------------------------------------------------------
    col = []
    describe = {"RE": ["Office building", "Warehouse", "Retail park", "Industrial land"], "CASH": ["Pledged deposit account"],
                "SEC": ["Listed equity portfolio", "Government bond holding"], "EQP": ["Production line", "Aircraft", "Vessel", "Vehicle fleet"],
                "INV": ["Finished goods inventory", "Raw material stock"], "GUA": ["Parent company guarantee", "Bank guarantee"]}
    for _ in range(n):
        f, ctype = r.choice(fac), r.choice(list(describe))
        country = r.choice(COUNTRIES)
        col.append({
            "collateral_id": "COL-" + digits(7), "facility_id": f["facility_id"], "collateral_type": ctype,
            "description": f"{r.choice(describe[ctype])}, {r.choice(CO_A)} site, {country}", "currency": f["currency"],
            "market_value": money(1e5, 8e8), "haircut_pct": f"{r.choice([0, 5, 10, 15, 20, 25, 30, 40, 50]) + r.choice([0, 0, 0.5]):.2f}",
            "valuation_date": day(2021, 2025).isoformat(), "lien_rank": str(r.choices([1, 2, 3], [80, 15, 5])[0]),
            "insured_flag": yn(0.7), "location_country": country,
        })

    # ---- fee ------------------------------------------------------------------------------
    fees = []
    for _ in range(n):
        f = r.choice(fac)
        start = day(2018, 2025)
        end = after(start, 28, 92)
        fees.append({
            "fee_id": "FEE" + digits(8), "facility_id": f["facility_id"], "fee_type": r.choice(["ARR", "CMT", "UTL", "AGY", "AMD"]),
            "amount": money(250, 3e6), "currency": f["currency"], "accrual_start": start.isoformat(),
            "accrual_end": end.isoformat(), "due_date": after(end, 1, 10).isoformat(), "paid_flag": yn(0.8),
        })

    # ---- covenant -------------------------------------------------------------------------
    cov = []
    for _ in range(n):
        f = r.choice(fac)
        threshold = r.uniform(1, 6)
        actual = threshold * r.uniform(0.5, 1.3)
        cov.append({
            "covenant_id": "CV-" + digits(6), "facility_id": f["facility_id"],
            "covenant_type": r.choice(["LEV", "ICR", "DSCR", "CAPEX", "NW"]), "threshold_value": f"{threshold:.4f}",
            "actual_value": f"{actual:.4f}", "test_date": day(2020, 2025).isoformat(), "test_frequency": r.choice("QSA"),
            "compliance_status": r.choices(["COMPLIED", "BREACHED", "WAIVED"], [85, 9, 6])[0],
        })

    # ---- participation (lenders' shares of a syndicated facility) -------------------------
    part = []
    for _ in range(n):
        f, bank = r.choice(fac), r.choice(BANKS)
        country = r.choice(COUNTRIES)
        share = r.uniform(1, 60)
        part.append({
            "participation_id": "PRT-" + digits(7), "facility_id": f["facility_id"], "lender_name": bank,
            "lender_bic": code(UPPER, 4) + country + code(ALNUM, 2) + r.choice(["", "XXX", code(ALNUM, 3)]),
            "lender_role": r.choices(["AGENT", "MLA", "BOOK", "PART"], [10, 20, 10, 60])[0], "share_pct": f"{share:.4f}",
            "commitment_amount": f"{float(f['commitment_amount']) * share / 100:.2f}",
            "settlement_account": country + digits(2) + code(ALNUM, 4) + digits(r.randint(10, 18)),
        })

    # ---- contact (people at the customer) -------------------------------------------------
    con = []
    streets = ["Harbour Road", "Mill Lane", "Station Street", "Kingsway", "Market Square", "Elm Avenue", "Canal Walk", "Bridge Street"]
    towns = ["Springfield", "Riverton", "Lakeside", "Northport", "Ashford", "Milbrook", "Eastham", "Westbury"]
    surnames = LAST + ["de la Cruz", "van Dijk", "O'Brien", "Al Farsi"]  # some family names are more than one word
    for _ in range(n):
        c = r.choice(cust)
        first, last = r.choice(FIRST), r.choice(surnames)
        con.append({
            "contact_id": "CT-" + digits(7), "customer_id": c["customer_id"], "first_name": first,
            "middle_name": blank(r.choice(FIRST + list(UPPER[:8])), 0.6), "last_name": last,
            "job_title": r.choice(["Treasurer", "Chief Financial Officer", "Finance Director", "Head of Treasury", "Financial Controller",
                                   "Cash Manager", "Company Secretary", "Treasury Analyst"]),
            "email": f"{first.lower()}.{last.lower().replace(' ', '').replace(chr(39), '')}@{c['legal_name'].split()[0].lower()}.example",
            "phone": f"+{r.randint(1, 99)} {digits(3)} {digits(3)} {digits(4)}",
            "address": f"{r.randint(1, 250)} {r.choice(streets)}, {r.choice(towns)}, {code(UPPER, 2)}{r.randint(1, 9)} {r.randint(1, 9)}{code(UPPER, 2)}",
            "birth_date": day(1955, 2000).isoformat(), "country_code": c["country_code"], "primary_flag": yn(0.3),
            "created_on": day(2012, 2025).isoformat(),
        })

    # ---- gl_entry -------------------------------------------------------------------------
    gl = []
    text = {"ACCR": "Interest accrual", "DISB": "Loan disbursement", "REPY": "Principal repayment", "FEE": "Fee income", "WOFF": "Write-off"}
    for _ in range(n):
        ln, etype = r.choice(loans), r.choice(list(text))
        posted = day(2019, 2025)
        gl.append({
            "entry_id": "GL" + digits(12), "loan_id": ln["loan_id"], "posting_date": posted.isoformat(),
            "gl_account": r.choice(["1", "2", "4", "5"]) + digits(7), "debit_credit": r.choice("DC"), "amount": money(10, 5e7),
            "currency": ln["currency"], "entry_type": etype, "narrative": f"{text[etype]} {ln['loan_id']} {posted:%b %Y}",
            "batch_id": f"B{posted:%Y%m%d}{digits(3)}",
        })

    rows = {"customer": cust, "facility": fac, "loan": loans, "payment": pay, "rate_fixing": fix, "collateral": col,
            "fee": fees, "covenant": cov, "participation": part, "contact": con, "gl_entry": gl}
    tables = {t: pd.DataFrame(rows[t], columns=[c for c, _ in cols], dtype=str) for t, cols in SCHEMA.items()}
    if coded:
        for target, code_name in SYNTHETIC_CODE_LINKS.items():
            t, c = target.split(".")
            tables[t][c] = tables[t][c].map(lambda label: str(CODES[code_name][label][0]) if label else "")
    return tables


def write(out_dir, n=1000, seed=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t, df in synthetic(n, seed).items():
        df.to_csv(out / f"{t}.csv", index=False)
    flag = lambda target, flagged: "Y" if target in flagged else ""
    pd.DataFrame([(t, c, d, SYNTHETIC_CODE_LINKS.get(f"{t}.{c}", ""), flag(f"{t}.{c}", SYNTHETIC_MANDATORY), flag(f"{t}.{c}", SYNTHETIC_KEYS))
                  for t, cols in SCHEMA.items() for c, d in cols],
                 columns=["table", "column", "datatype", "code_name", "mandatory", "key"]).to_csv(out / "datatypes.csv", index=False)
    pd.DataFrame([(name, value, desc) for name, entries in SYNTHETIC_CODES.items() for value, desc in entries.items()],
                 columns=["code_name", "code_value", "description"]).to_csv(out / "codes.csv", index=False)


def demo():
    tables = synthetic()
    assert list(tables) == list(SCHEMA) and sum(len(c) for c in SCHEMA.values()) == 130
    for t, df in tables.items():
        assert list(df.columns) == [c for c, _ in SCHEMA[t]] and len(df) == 400, t
    assert synthetic()["loan"].equals(tables["loan"])                                     # seeded: repeatable
    assert set(tables["loan"].facility_id) <= set(tables["facility"].facility_id)           # keys join
    assert set(tables["payment"].loan_id) <= set(tables["loan"].loan_id)
    f = tables["facility"].iloc[0]
    assert abs(float(f.commitment_amount) - float(f.utilized_amount) - float(f.available_amount)) < 0.01
    # coded columns hold numbers of up to three digits from their list; the label version does not
    assert set(SYNTHETIC_CODE_LINKS) <= set(SYNTHETIC_DATATYPES) and set(SYNTHETIC_CODE_LINKS.values()) == set(CODES)
    for target, code_name in SYNTHETIC_CODE_LINKS.items():
        t, c = target.split(".")
        assert set(tables[t][c]) - {""} <= set(SYNTHETIC_CODES[code_name]), target
        assert all(len(v) <= 3 for v in SYNTHETIC_CODES[code_name])
    labels = synthetic(coded=False)
    assert set(labels["loan"].status) <= set(CODES["d_LoanStatus"]) and labels["loan"].loan_id.equals(tables["loan"].loan_id)
    assert set(SYNTHETIC_MANDATORY) <= set(SYNTHETIC_DATATYPES)
    for target in SYNTHETIC_MANDATORY:  # a mandatory column is never blank in the target data
        t, c = target.split(".")
        assert (tables[t][c] != "").all(), target
    assert set(SYNTHETIC_KEYS) <= set(SYNTHETIC_MANDATORY)
    for target in SYNTHETIC_KEYS:  # a key identifies its row
        t, c = target.split(".")
        assert tables[t][c].is_unique, target
    print(f"{len(tables)} tables, {len(SYNTHETIC_DATATYPES)} columns, {len(SYNTHETIC_CODE_LINKS)} coded from {len(CODES)} code lists")
    for t, df in tables.items():
        print(f"  {t}: {df.shape[1]} columns   e.g. " + " | ".join(df.iloc[0].astype(str).head(5)))
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        write(sys.argv[1])
        print(f"wrote {len(SCHEMA)} tables, datatypes.csv and codes.csv to {sys.argv[1]}")
    else:
        demo()
