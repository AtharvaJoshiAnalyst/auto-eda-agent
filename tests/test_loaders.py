
import io  # 1. Python's own standard library

import pandas as pd  # 2. installed third-party packages (alphabetical)
import pytest
from docx import Document

from core.loaders import UnsupportedFileError, load_file  # 3. this project's own code


def test_csv_loads_one_table(csv_bytes):
    loaded = load_file("people.csv", csv_bytes)
    assert loaded.file_type == "csv"
    assert len(loaded.tables) == 1
    assert loaded.tables[0].shape == (6, 3)


def test_excel_skips_empty_sheets(xlsx_bytes):
    loaded = load_file("people.xlsx", xlsx_bytes)
    assert len(loaded.tables) == 1
    assert any("empty" in w for w in loaded.warnings)


def test_docx_extracts_text_and_numeric_table(docx_bytes):
    loaded = load_file("report.docx", docx_bytes)
    assert "Quarterly report" in loaded.text
    df = loaded.tables[0]
    assert list(df.columns) == ["Region", "Sales"]
    assert df["Sales"].sum() == 2150  # "1,200" was converted to a number


def test_pdf_extracts_text_and_table(pdf_bytes):
    loaded = load_file("report.pdf", pdf_bytes)
    assert "Quarterly report" in loaded.text
    assert len(loaded.tables) == 1
    assert loaded.tables[0]["Sales"].sum() == 2150


def test_unsupported_type_raises():
    with pytest.raises(UnsupportedFileError):
        load_file("notes.txt", b"hello")
        

def test_text_dates_become_datetime():
    csv = b"order_date,city\n2026-01-05,Leeds\n2026-01-08,Bath\n2026-01-11,York\n"
    df = load_file("orders.csv", csv).tables[0]
    assert pd.api.types.is_datetime64_any_dtype(df["order_date"])
    assert not pd.api.types.is_datetime64_any_dtype(df["city"])
    
def test_docx_without_tables_still_loads():
    # regression: the return was indented inside the table loop, so a Word file with no tables
    # returned None (found by the evaluation on samples/policy.docx)
    doc = Document()
    doc.add_paragraph("Only text here, no tables at all.")
    buf = io.BytesIO()
    doc.save(buf)
    loaded = load_file("notes.docx", buf.getvalue())
    assert loaded is not None and loaded.tables == [] and "Only text" in loaded.text


def test_docx_with_two_tables_keeps_both():
    doc = Document()
    for _ in range(2):
        t = doc.add_table(rows=2, cols=2)
        for r, row in enumerate([["Region", "Sales"], ["North", "10"]]):
            for c, value in enumerate(row):
                t.cell(r, c).text = value
    buf = io.BytesIO()
    doc.save(buf)
    assert len(load_file("two.docx", buf.getvalue()).tables) == 2