"""The reviewer: checks AI output against facts that pandas calculated.

Two jobs:
1. review_insight()  - is each plain-English insight supported by its source chart's facts?
2. review_answer()   - does a code answer break basic sanity rules (shares over 100%, stacked "averages")?

Everything here is deterministic: no LLM, so it is fast, free and repeatable.
It cannot prove an answer is right, but it catches the specific mistakes we have seen.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import pandas as pd
import plotly.graph_objects as go

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
HIGHEST = re.compile(r"\b(highest|most|largest|biggest|top|greatest|maximum)\b", re.IGNORECASE)
LOWEST = re.compile(r"\b(lowest|least|smallest|fewest|bottom|minimum)\b", re.IGNORECASE)
SHARE_WORDS = ("share", "pct", "percent", "%", "proportion")
SUMMARY_WORDS = ("average", "mean", "median")


@dataclass
class Review:
    status: str                       # "verified", "unverifiable" or "flagged"
    problems: list[str] = field(default_factory=list)


# ---------- helpers ----------

def numbers_in(value) -> list[float]:
    """Every number inside a fact: plain numbers, dict values and numbers written in text."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [] if math.isnan(value) else [float(value)]
    if isinstance(value, dict):
        return [n for v in value.values() for n in numbers_in(v)] + [
            n for k in value for n in numbers_in(str(k)) if not isinstance(k, (int, float))]
    if isinstance(value, (list, tuple)):
        return [n for v in value for n in numbers_in(v)]
    return [float(m.replace(",", "")) for m in NUMBER.findall(str(value))]


def matches(quoted: str, known: list[float]) -> bool:
    """True if the quoted number is one of the known numbers, allowing for rounding."""
    value = float(quoted.replace(",", ""))
    decimals = len(quoted.split(".")[1]) if "." in quoted else 0
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    return any(abs(value - k) <= tolerance or abs(value - k * 100) <= tolerance for k in known)


def group_values(facts: dict) -> dict:
    """The first {label: number} group in the facts, e.g. medians by region."""
    for value in facts.values():
        if isinstance(value, dict) and value and all(isinstance(v, (int, float)) for v in value.values()):
            return value
    return {}


# ---------- 1. insights ----------

def review_insight(text: str, source: str, evidence: dict, columns: list[str]) -> Review:
    charts = {c["title"]: c["facts"] for c in evidence["charts"]}
    if source in charts:
        facts, known = charts[source], numbers_in(charts[source])
    elif source.lower().startswith("data quality"):
        facts, known = {}, numbers_in(evidence["warnings"]) + numbers_in(
            [evidence["rows"], evidence["columns"], evidence["duplicate_rows"]])
    else:
        return Review("flagged", [f"Source '{source}' is not one of the charts."])

    problems = []
    # a) every quoted number must come from the source (small whole numbers like "top 3" are allowed)
    scrubbed = text
    for col in sorted(columns, key=len, reverse=True):
        scrubbed = scrubbed.replace(col, " ")  # don't read digits inside column names
    quoted = [q for q in NUMBER.findall(scrubbed) if not (q.isdigit() and int(q) <= 10)]
    for q in quoted:
        if not matches(q, known):
            problems.append(f"The number {q} does not appear in the facts of '{source}'.")

    # b) columns named in the insight must be ones the source chart is about
    #    (named in its title, or in its facts - e.g. correlation pairs like "unit_price ~ revenue")
    if source in charts:
        about = source + " " + str(facts)
        for col in columns:
            if re.search(rf"\b{re.escape(col)}\b", text) and not re.search(rf"\b{re.escape(col)}\b", about):
                problems.append(f"Mentions '{col}', but '{source}' is not about that column.")

    # c) "highest"/"lowest" claims must name the right group
    groups = group_values(facts)
    named = [g for g in groups if re.search(rf"\b{re.escape(str(g))}\b", text)]
    if groups and named:
        top, bottom = max(groups, key=groups.get), min(groups, key=groups.get)
        if HIGHEST.search(text) and top not in named:
            problems.append(f"Claims a highest value, but the highest is {top} ({groups[top]}).")
        if LOWEST.search(text) and bottom not in named:
            problems.append(f"Claims a lowest value, but the lowest is {bottom} ({groups[bottom]}).")

    if problems:
        return Review("flagged", problems)
    if not quoted:
        return Review("unverifiable", ["No numbers quoted, so it cannot be checked against the facts."])
    return Review("verified")


# ---------- 2. code answers ----------

def review_answer(question: str, kind: str, value) -> list[str]:
    """Sanity rules for a sandbox result. Returns warnings (an empty list means none found)."""
    warnings = []
    if kind == "table" and isinstance(value, pd.DataFrame):
        for col in value.columns:
            name = str(col).lower()
            numeric = pd.to_numeric(value[col], errors="coerce")
            if any(w in name for w in SHARE_WORDS) and ((numeric > 100) | (numeric < 0)).any():
                warnings.append(f"'{col}' looks like a percentage but has values outside 0–100.")
        if value.isna().any().any():
            warnings.append("The result has missing values (for example, groups with no data).")
    if kind == "figure" and isinstance(value, go.Figure):
        asks_summary = any(w in (question + " " + str(value.layout.title.text or "")).lower()
                        for w in SUMMARY_WORDS)
        for trace in value.data:
            xs = list(trace.x) if getattr(trace, "x", None) is not None else []
            if trace.type == "bar" and asks_summary and len(xs) > len(set(map(str, xs))):
                warnings.append("The chart draws one bar segment per row, so bars show totals, "
                                "not averages. The data should be grouped first.")
                break
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    asks_share = any(w in question.lower() for w in ("share", "percent", "%"))
    if kind == "value" and is_number and asks_share and not 0 <= value <= 100:
        warnings.append("The answer looks like a percentage but is outside 0–100.")
    return warnings