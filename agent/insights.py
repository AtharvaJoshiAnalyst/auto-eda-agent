"""Insights: the LLM turns calculated facts into plain-English findings.

This is "grounded generation": the LLM only sees numbers that pandas calculated
(the key facts behind each chart, plus the profile's warnings) and must quote them
exactly. The reviewer (agent/reviewer.py) then checks every number it quotes.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field, ValidationError

from agent.tools import ToolResult
from core.llm import LLMError

MAX_INSIGHTS = 5
MAX_LABEL_CHARS = 30  # same rule as the code agent: longer "labels" are probably free text

SYSTEM_PROMPT = """You are a senior data analyst writing findings for a business audience.
You receive facts calculated from a dataset: the key numbers behind each chart,
plus data-quality warnings. Write up to {max_insights} short, specific insights.

Rules:
- Use ONLY the numbers given. Quote them exactly as written: do not round, convert,
  or calculate new numbers (no new percentages, differences or ratios).
- Every insight must quote at least one number from its source, so it can be checked.
- Only describe the columns that its source chart is about.
- Each insight is one or two plain-English sentences and says why it matters.
- In "source", give the title of the chart (or "Data quality") the insight is based on.
- If the facts do not support an interesting finding, write fewer insights.

Reply with JSON only: {{"insights": [{{"text": "...", "source": "chart title"}}]}}"""


class Insight(BaseModel):
    text: str
    source: str = ""


class InsightSet(BaseModel):
    insights: list[Insight] = Field(default_factory=list)


def build_evidence(profile: dict, results: list[ToolResult]) -> dict:
    """Everything the LLM may use: calculated numbers only, never raw rows."""
    return {
        "rows": profile["rows"],
        "columns": profile["columns"],
        "duplicate_rows": profile["duplicate_rows"],
        "warnings": profile["warnings"],
        "charts": [{"title": r.title, "facts": hide_free_text(r.facts)} for r in results],
    }


def hide_free_text(facts: dict) -> dict:
    """Keep numbers; drop any group of values labelled with long text (e.g. comments or names)."""
    safe = {}
    for key, value in facts.items():
        if isinstance(value, dict) and any(len(str(label)) > MAX_LABEL_CHARS for label in value):
            safe[key] = "[hidden: labels look like free text]"
        else:
            safe[key] = value
    return safe


def write_insights(evidence: dict, llm) -> list[Insight]:
    """Ask the LLM for insights. Returns an empty list if the LLM fails - insights are optional."""
    system = SYSTEM_PROMPT.format(max_insights=MAX_INSIGHTS)
    try:
        raw = llm.chat_json(system, json.dumps(evidence, indent=1, default=str))
        return InsightSet.model_validate(raw).insights[:MAX_INSIGHTS]
    except (LLMError, ValidationError):
        return []