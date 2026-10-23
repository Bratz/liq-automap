"""The tables of a metadata file, whatever it came as: each sheet of an Excel workbook, each table of a PDF (one
running over pages joined) or of a Word document, or a CSV. Read without headings: automap.dictionary_table finds
them. A document that describes its fields in prose has its text read by the language model instead
(describe.fields), for a person to check.

  python documents.py     self-check
"""
import io
import re
from pathlib import Path

import pandas as pd

METADATA = (".xlsx", ".pdf", ".docx")  # what a target table's or a source object's metadata may come as, besides CSV
DOCUMENTS = (".pdf", ".docx")          # those whose fields may be in prose, for the model
WORDS = {".xlsx": "an Excel workbook (.xlsx)", ".pdf": "a PDF", ".docx": "a Word document (.docx)", ".csv": "a CSV"}
TEXT_ONLY = {"keep_default_na": False, "na_values": [""]}  # as automap.TEXT_ONLY: "NA" is a value, not a gap


def kind(name, raw):
    """.xlsx, .pdf, .docx or .csv: by the name, else by what the file starts with."""
    suffix = Path(name or "").suffix.lower()
    if suffix in (*METADATA, ".csv"):
        return suffix
    return ".pdf" if raw[:4] == b"%PDF" else ".xlsx" if raw[:2] == b"PK" else ".csv"


def tables(name, raw):
    """{label: table read without headings, as text} in the order the file has them; ValueError says why not."""
    k = kind(name, raw)
    try:
        if k == ".xlsx":
            return {str(s): t for s, t in pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=str, **TEXT_ONLY).items()}
        if k == ".csv":
            return {"": pd.read_csv(io.BytesIO(raw), header=None, dtype=str, sep=None, engine="python", **TEXT_ONLY)}
        found = _pdf(raw) if k == ".pdf" else _docx(raw)
    except ValueError:
        raise
    except Exception:
        raise ValueError(f"it could not be read as {WORDS[k]}")
    return {label: pd.DataFrame(rows, dtype=str).replace("", None) for label, rows in found.items()}


def text(name, raw):
    """The document's words, page after page, for the model."""
    if kind(name, raw) == ".pdf":
        import pdfplumber
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    import docx
    return "\n".join(p.text for p in docx.Document(io.BytesIO(raw)).paragraphs)


def _cell(v):
    """A PDF cell's lines as one, as it wrapped: a name broken after _ or - is joined without a space (FRST_LN_OF_ /
    ADRS). Lines of a few letters each are no wrapping and stay lines: O then M, a change log (automap.dictionary_rows)."""
    v = (v or "").strip()
    if all(len(line.strip()) <= 3 for line in v.split("\n")):  # ponytail: by length; a narrow column of short words would stay broken
        return v
    return re.sub(r"\n", " ", re.sub(r"(?<=[_\-])\n", "", v)).strip()


def _pdf(raw):
    """A PDF's tables, by their ruled lines; a PDF with none, by how its words line up. A table that is the last
    of its page and has the width of the first of the next page is continued there; its heading row, repeated, is
    dropped."""
    import pdfplumber
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        if not any(p.chars for p in pdf.pages):
            raise ValueError("a scanned PDF: it has no text to read (it would need OCR first)")
        for settings in ({}, {"vertical_strategy": "text", "horizontal_strategy": "text"}):
            found, last = {}, None  # last: (label, width) of the table that ended the page before
            for n, page in enumerate(pdf.pages, 1):
                on_page = [[[_cell(c) for c in row] for row in t.extract()] for t in page.find_tables(settings)]
                on_page = [t for t in on_page if t and len(t[0]) > 1]
                for i, rows in enumerate(on_page):
                    if i == 0 and last and last[1] == len(rows[0]):
                        kept = found[last[0]]
                        found[last[0]] = kept + (rows[1:] if rows[0] in kept[:3] else rows)
                    else:
                        found[f"Table {len(found) + 1} (page {n})"] = rows
                last = ([k for k in found][-1], len(on_page[-1][0])) if on_page else None
            if found:
                return found
    return {}


def _docx(raw):
    import docx
    return {f"Table {i}": [[c.text.strip() for c in row.cells] for row in t.rows] for i, t in enumerate(docx.Document(io.BytesIO(raw)).tables, 1)}


def demo():
    import automap
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet
    import docx

    heading = ["Field name", "Business name", "Data type", "Length"]
    fields = [[f"ADR_LN_{i}" if i % 7 else f"FRST_LN_OF_ADRS_{i}", f"Address line {i}", "VARCHAR2", str(10 + i)] for i in range(1, 81)]
    # a PDF: a title, then a ruled table over several pages, its heading repeated on each
    out = io.BytesIO()
    table = Table([heading, *fields], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, "black")]))
    SimpleDocTemplate(out, pagesize=A4).build([Paragraph("Interface specification: CUSTOMER_ADDRESS", getSampleStyleSheet()["Title"]), table])
    got = tables("CUSTOMER_ADDRESS.pdf", out.getvalue())
    assert len(got) == 1, list(got)
    d = automap.dictionary_table(next(iter(got.values())))
    rows = automap.dictionary_rows(d, automap.dictionary_roles(d))
    assert [r["column"] for r in rows] == [f[0] for f in fields], [r["column"] for r in rows][:5]
    assert rows[3] == {"column": "ADR_LN_4", "name": "Address line 4", "key": "", "mandatory": "", "datatype": "VARCHAR2", "length": "14", "refers": ""}
    assert "CUSTOMER_ADDRESS" in text("x.pdf", out.getvalue())
    # a Word document: a paragraph, then the table
    w = docx.Document()
    w.add_paragraph("Fields of CUSTOMER_ADDRESS")
    t = w.add_table(rows=0, cols=4)
    for r in [heading, *fields[:5]]:
        for c, v in zip(t.add_row().cells, r):
            c.text = v
    out = io.BytesIO()
    w.save(out)
    got = tables("CUSTOMER_ADDRESS_metadata.docx", out.getvalue())
    d = automap.dictionary_table(got["Table 1"])
    assert [r["column"] for r in automap.dictionary_rows(d, automap.dictionary_roles(d))] == [f[0] for f in fields[:5]]
    assert text("x.docx", out.getvalue()).strip() == "Fields of CUSTOMER_ADDRESS"
    # a PDF of prose only: no table, and its words for the model
    out = io.BytesIO()
    SimpleDocTemplate(out).build([Paragraph("The record starts with CUST-NO, the customer number, nine digits.", getSampleStyleSheet()["Normal"])])
    assert not any(automap.dictionary_roles(automap.dictionary_table(t))["column"] for t in tables("p.pdf", out.getvalue()).values())
    assert "CUST-NO" in text("p.pdf", out.getvalue())
    try:
        tables("bad.pdf", b"%PDF-1.4 nothing")
        raise AssertionError("read a broken PDF")
    except ValueError as e:
        assert "PDF" in str(e)
    assert list(tables("d.csv", b"column,name\nA,Alpha\n")[""].iloc[1]) == ["A", "Alpha"]
    assert (_cell("O\nM"), _cell("FRST_LN_OF_\nADRS"), _cell("Address line\nnumber one")) == ("O\nM", "FRST_LN_OF_ADRS", "Address line number one")
    print("ok")


if __name__ == "__main__":
    demo()
