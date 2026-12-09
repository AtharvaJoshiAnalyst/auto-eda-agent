"""Build a self-contained HTML report of everything the app found.

Design choices:
- ONE file that opens in any browser, with interactive charts.
- Plotly's JavaScript is embedded by default, so the report works offline and opening
it contacts no third-party server (a CDN link would reveal when and where it is opened).
- Every piece of text is HTML-escaped: column names, insights and document text come from
users or the LLM, and must never be able to run as code in the reader's browser.
- Raw data rows are left out unless the user asks for them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from html import escape

import pandas as pd
import plotly.offline as po

BADGES = {"verified": ("Verified", "ok"), "unverifiable": ("Not checkable", "neutral"),
        "flagged": ("Check this", "warn")}
PROFILE_COLUMNS = ["name", "kind", "missing_pct", "unique", "mean", "min", "max"]

STYLE = """
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 980px; margin: 0 auto;
    padding: 24px 16px 64px; color: #1a202c; background: #fff; line-height: 1.5; }
h1 { margin-bottom: 4px; } h2 { border-bottom: 2px solid #2c7a7b; padding-bottom: 4px; margin-top: 40px; }
h3 { color: #2c7a7b; margin-top: 28px; }
.meta, .caption { color: #4a5568; font-size: 0.9em; }
.kpis { display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; }
.kpi { border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 14px; min-width: 110px; }
.kpi b { display: block; font-size: 1.4em; }
.badge { display: inline-block; border-radius: 4px; padding: 1px 8px; font-size: 0.8em; font-weight: 600; }
.ok { background: #e6fffa; color: #234e52; } .warn { background: #fffaf0; color: #7b341e; }
.neutral { background: #edf2f7; color: #2d3748; }
.box { border-left: 4px solid #2c7a7b; background: #f7fafc; padding: 8px 12px; margin: 10px 0; }
.box.warn { border-color: #c05621; }
table { border-collapse: collapse; font-size: 0.85em; margin: 8px 0; display: block; overflow-x: auto; }
th, td { border: 1px solid #e2e8f0; padding: 4px 8px; text-align: left; }
th { background: #edf2f7; }
pre { background: #f7fafc; padding: 10px; overflow-x: auto; font-size: 0.85em; }
.chart { margin: 16px 0; }
footer { margin-top: 48px; border-top: 1px solid #e2e8f0; padding-top: 12px; }
"""


@dataclass
class TableSection:
    title: str
    profile: dict
    charts: list = field(default_factory=list)      # [(reason, ToolResult)]
    insights: list = field(default_factory=list)    # [(insight dict, Review)]
    answer: tuple | None = None                     # (question, CodeAnswer, reviewer flags)
    preview: pd.DataFrame | None = None             # only if the user chose to include data rows


@dataclass
class DocumentSection:
    words: int
    summary: dict | None = None
    answers: list = field(default_factory=list)     # [(question, DocAnswer)]


def build_report(file_name: str, model: str, tables: list[TableSection],
                document: DocumentSection | None = None, embed_plotly: bool = True) -> str:
    parts = [f"<h1>Auto-EDA report: {escape(file_name)}</h1>",
            f"<p class='meta'>Generated {datetime.now():%d %B %Y, %H:%M} · AI: {escape(model)}</p>"]
    for t in tables:
        parts.append(_table_html(t))
    if document:
        parts.append(_document_html(document))
    parts.append(_footer())

    plotly_js = (f"<script>{po.get_plotlyjs()}</script>" if embed_plotly else
                f"<script src='https://cdn.plot.ly/plotly-{po.get_plotlyjs_version()}.min.js'></script>")
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Auto-EDA report: {escape(file_name)}</title><style>{STYLE}</style>{plotly_js}</head>"
            f"<body>{''.join(parts)}</body></html>")


# ---------- sections ----------

def _table_html(t: TableSection) -> str:
    p = t.profile
    out = [f"<h2>{escape(t.title)}</h2>", "<div class='kpis'>"]
    for label, value in [("Rows", f"{p['rows']:,}"), ("Columns", p["columns"]),
                        ("Duplicate rows", p["duplicate_rows"]), ("Warnings", len(p["warnings"]))]:
        out.append(f"<div class='kpi'><b>{escape(str(value))}</b>{label}</div>")
    out.append("</div>")

    if p["warnings"]:
        out.append("<h3>Data quality</h3><ul>" + "".join(f"<li>{escape(w)}</li>" for w in p["warnings"]) + "</ul>")
    profile_df = pd.DataFrame(p["column_profiles"])
    out.append("<h3>Column profile</h3>" + _df_html(profile_df[[c for c in PROFILE_COLUMNS if c in profile_df]]))
    if t.preview is not None:
        out.append("<h3>First rows</h3>" + _df_html(t.preview))

    if t.charts:
        out.append("<h3>Analysis</h3>")
        for reason, result in t.charts:
            out.append(f"<div class='chart'>{_figure_html(result.figure)}"
                    f"<p class='caption'><b>Why:</b> {escape(reason)}</p></div>")
    if t.insights:
        out.append("<h3>Insights</h3>")
        for ins, review in t.insights:
            label, css = BADGES[review.status]
            problems = "".join(f"<br><span class='caption'>↳ {escape(x)}</span>" for x in review.problems)
            out.append(f"<div class='box'><span class='badge {css}'>{label}</span> {escape(ins['text'])}"
                    f"<br><span class='caption'>Source: {escape(ins['source'])}</span>{problems}</div>")
    if t.answer:
        out.append(_code_answer_html(*t.answer))
    return "".join(out)


def _code_answer_html(question: str, answer, flags: list[str]) -> str:
    out = ["<h3>Question</h3>", f"<p><b>Q:</b> {escape(question)}</p>"]
    if not answer.ok:
        out.append(f"<div class='box warn'>Not answered: {escape(answer.error[:300])}</div>")
    else:
        out.append(f"<div class='box'>{escape(answer.explanation)}</div>")
        result = answer.result
        if result.kind == "figure":
            out.append(f"<div class='chart'>{_figure_html(result.value)}</div>")
        elif result.kind == "table":
            out.append(_df_html(result.value))
        else:
            out.append(f"<p><b>{escape(str(result.value))}</b></p>")
        for flag in flags:
            out.append(f"<div class='box warn'>Reviewer: {escape(flag)}</div>")
    out.append(f"<p class='caption'>Generated code ({answer.attempts} attempt(s)), run in a sandbox:</p>"
            f"<pre>{escape(answer.code or '# no code')}</pre>")
    return "".join(out)


def _document_html(d: DocumentSection) -> str:
    out = ["<h2>Document</h2>", f"<p class='meta'>{d.words:,} words</p>"]
    s = d.summary
    if s:
        out.append(f"<p>{escape(s['summary'])}</p>")
        out.append("<ul>" + "".join(f"<li>{escape(k)}</li>" for k in s["key_points"]) + "</ul>")
        facts = {k: v for k, v in s["facts"].items() if v}
        if facts:
            out.append("<h3>Key facts</h3><ul>" + "".join(
                f"<li><b>{escape(k.title())}:</b> {escape(', '.join(v))}</li>" for k, v in facts.items()) + "</ul>")
    for question, answer in d.answers:
        sources = ", ".join(c.label for c in answer.sources) or "none"
        css = "" if answer.found else " warn"
        out.append(f"<p><b>Q:</b> {escape(question)}</p><div class='box{css}'>{escape(answer.answer)}"
                f"<br><span class='caption'>Sources: {escape(sources)}</span></div>")
        out.extend(f"<div class='box warn'>Reviewer: {escape(w)}</div>" for w in answer.warnings)
    return "".join(out)


def _footer() -> str:
    return ("<footer class='caption'>Produced by Auto-EDA Agent. Charts and statistics are calculated with "
            "pandas; insights and answers are written by AI and checked automatically, but AI output can "
            "still be wrong, so verify important figures before acting on them. The AI received column names, "
            "types and summary statistics, not the data rows; document text only if the user allowed it.</footer>")


# ---------- helpers ----------

def _df_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, escape=True, border=0, na_rep="", max_rows=200)


def _figure_html(fig) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})