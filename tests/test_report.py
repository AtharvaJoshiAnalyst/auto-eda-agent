"""The HTML report: complete, self-contained, and safe to open."""

import pandas as pd
import plotly.express as px

from agent.reviewer import Review
from agent.tools import run_tool
from core.profiler import profile_dataframe
from core.report import DocumentSection, TableSection, build_report

ATTACK = "<script>alert('stolen')</script>"


def make_section(df, **extra):
    chart = run_tool(df, "histogram", {"column": "revenue"})
    return TableSection(title="Table 1", profile=profile_dataframe(df),
                        charts=[("Revenue spread", chart)], **extra)


def test_report_contains_profile_charts_and_insights():
    df = pd.DataFrame({"region": ["N", "S", "N"], "revenue": [100.0, 80.0, 120.0]})
    section = make_section(df, insights=[({"text": "Mean revenue is 100.0.", "source": "Distribution of revenue"},
                                        Review("verified"))])
    html = build_report("sales.csv", "groq / test-model", [section])
    assert html.startswith("<!DOCTYPE html>")
    assert "Duplicate rows" in html and "Revenue spread" in html and "Verified" in html
    assert "Plotly.newPlot" in html          # the chart is interactive
    assert "<script src=" not in html       # plotly is embedded: works offline, no third-party request


def test_data_rows_are_left_out_unless_requested():
    df = pd.DataFrame({"customer": ["Alice Smith", "Bob Jones", "Cara Lee"], "revenue": [1.0, 2.0, 3.0]})
    assert "Alice Smith" not in build_report("c.csv", "m", [make_section(df)])
    assert "Alice Smith" in build_report("c.csv", "m", [make_section(df, preview=df.head())])


def test_text_from_users_and_the_llm_cannot_run_as_code():
    df = pd.DataFrame({ATTACK: ["a", "b", "c"], "revenue": [1.0, 2.0, 3.0]})   # malicious column name
    insight = ({"text": ATTACK, "source": ATTACK}, Review("flagged", [ATTACK]))
    document = DocumentSection(words=3, summary={"summary": ATTACK, "key_points": [ATTACK],
                                                "facts": {"people": [ATTACK]}})
    fig_title = px.bar(x=["a"], y=[1], title=ATTACK)
    section = make_section(df, insights=[insight])
    section.charts.append(("why", type("R", (), {"figure": fig_title})()))
    html = build_report(ATTACK, ATTACK, [section], document)
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html     # shown as text instead


def test_cdn_option_makes_a_small_file():
    df = pd.DataFrame({"revenue": [1.0, 2.0, 3.0]})
    small = build_report("x.csv", "m", [make_section(df)], embed_plotly=False)
    big = build_report("x.csv", "m", [make_section(df)])
    assert "<script src='https://cdn.plot.ly" in small and len(small) < 100_000 < len(big)