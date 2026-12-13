"""App tests: run the real Streamlit app without a browser, including file uploads.

The LLM is switched off (an unknown provider makes get_llm() return None), so these
tests are fast, free and identical on a Mac and in CI.
"""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = "../app/main.py"   # relative to this test file


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")        # no LLM, so the rule-based plan is used
    st.cache_data.clear()                             # don't reuse a client or plan from another test
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=60).run()


def upload(at, name, data):
    at.file_uploader[0].set_value((name, data, "application/octet-stream"))
    return at.run()


def test_app_starts_without_errors(app):
    assert not app.exception
    assert "Auto-EDA Agent" in app.title[0].value


@pytest.mark.parametrize("name, fixture", [
    ("people.csv", "csv_bytes"),
    ("people.xlsx", "xlsx_bytes"),
    ("report.pdf", "pdf_bytes"),
    ("report.docx", "docx_bytes"),
])
def test_every_file_type_renders_without_errors(app, request, name, fixture):
    # catches crashes that only happen after an upload (like C25, show_analysis calling itself)
    at = upload(app, name, request.getfixturevalue(fixture))
    assert not at.exception
    assert any(s.value.startswith("Table 1") for s in at.subheader)
    assert any("rule-based fallback" in c.value for c in at.caption)
    assert at.get("download_button")[0].label == "Download report (HTML)"


def test_document_text_is_not_shared_without_consent(app, pdf_bytes):
    at = upload(app, "report.pdf", pdf_bytes)
    assert any(s.value == "📄 Document" for s in at.subheader)
    assert at.text_area[0].label == "Preview"                  # only a local preview...
    assert any("switch on" in c.value for c in at.caption)     # ...and an explanation of the switch


def test_unsupported_files_are_refused_by_the_uploader(app):
    # Streamlit enforces type=SUPPORTED_TYPES on the server, before our code runs.
    # Our own loader refuses them too (see test_loaders.py): two lines of defence.
    at = upload(app, "notes.txt", b"hello")
    assert "Invalid file extension" in at.exception[0].message