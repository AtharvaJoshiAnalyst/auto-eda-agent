import json

import pandas as pd

from agent.insights import MAX_INSIGHTS, build_evidence, write_insights
from agent.tools import run_tool
from core.llm import LLMError
from core.profiler import profile_dataframe


class FakeLLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.seen = reply, error, None

    def chat_json(self, system: str, user: str) -> dict:
        self.seen = user
        if self.error:
            raise self.error
        return self.reply


def make_evidence():
    df = pd.DataFrame({"region": ["N", "S", "N", "E"] * 3, "revenue": [100.0, 80.0, 120.0, 50.0] * 3,
                       "note": [f"private comment {i}" for i in range(12)]})
    results = [run_tool(df, "histogram", {"column": "revenue"}),
               run_tool(df, "value_counts", {"column": "region"})]
    return build_evidence(profile_dataframe(df), results)


def test_evidence_contains_facts_but_no_raw_text():
    evidence = make_evidence()
    text = json.dumps(evidence, default=str)
    assert evidence["charts"][0]["facts"]["mean"] == 87.5
    assert "private comment" not in text   # free-text values never reach the LLM


def test_long_text_labels_are_hidden():
    df = pd.DataFrame({"note": ["this is a long free-text customer comment, number one",
                                "this is a long free-text customer comment, number two"] * 3})
    evidence = build_evidence(profile_dataframe(df), [run_tool(df, "value_counts", {"column": "note"})])
    assert "customer comment" not in json.dumps(evidence, default=str)


def test_insights_are_parsed_and_capped():
    reply = {"insights": [{"text": f"Insight {i}", "source": "x"} for i in range(MAX_INSIGHTS + 3)]}
    insights = write_insights(make_evidence(), FakeLLM(reply))
    assert len(insights) == MAX_INSIGHTS
    assert insights[0].text == "Insight 0"


def test_failures_return_no_insights():
    assert write_insights(make_evidence(), FakeLLM(error=LLMError("down"))) == []
    assert write_insights(make_evidence(), FakeLLM({"insights": "not a list"})) == []