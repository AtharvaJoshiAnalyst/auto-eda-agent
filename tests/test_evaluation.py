"""The evaluation's scoring must pass correct answers and fail the real mistakes from the build."""

from pathlib import Path

import pytest

from agent.sandbox import run_code
from core.loaders import load_file
from evaluation.cases import code_cases
from evaluation.run import Scorecard, code_answer_correct, evaluate_offline

SALES = Path(__file__).resolve().parents[1] / "samples" / "sales.csv"
pytestmark = pytest.mark.skipif(not SALES.exists(), reason="samples/sales.csv is not in the repository")

CORRECT = {
    "Which product earned the most revenue in the North region?":
        "result = df[df['region'] == 'North'].groupby('product')['revenue'].sum().sort_values(ascending=False)",
    "What is the total revenue?": "result = df['revenue'].sum()",
    "How many orders are there in each region?": "result = df.groupby('region').size()",
    "Show average discount by region as a bar chart":
        "s = df.groupby('region')['discount_pct'].mean().reset_index()\nresult = px.bar(s, x='region', y='discount_pct')",
    "For each region, what share of revenue comes from laptops, as a percentage?":
        "t = df.groupby('region')['revenue'].sum()\n"
        "l = df[df['product'] == 'Laptop'].groupby('region')['revenue'].sum()\nresult = (l / t * 100).round(1)",
}
WRONG = {   # the real mistakes from Day 4
    "Show average discount by region as a bar chart": "result = px.bar(df, x='region', y='discount_pct')",
    "For each region, what share of revenue comes from laptops, as a percentage?":
        "t = df.groupby('region')['revenue'].sum().reset_index()\n"
        "t['share'] = df[df['product'] == 'Laptop']['revenue'].sum() / t['revenue'] * 100\nresult = t",
}


@pytest.fixture(scope="module")
def cases():
    df = load_file("sales.csv", SALES.read_bytes()).tables[0]
    return df, {c["question"]: c for c in code_cases(df)}


@pytest.mark.parametrize("question", CORRECT)
def test_correct_answers_score_as_correct(cases, question):
    df, by_question = cases
    result = run_code(CORRECT[question], df)
    assert result.ok and code_answer_correct(by_question[question], result)


@pytest.mark.parametrize("question", WRONG)
def test_real_mistakes_score_as_wrong(cases, question):
    df, by_question = cases
    result = run_code(WRONG[question], df)
    assert result.ok and not code_answer_correct(by_question[question], result)


def test_offline_evaluation_passes():
    card = Scorecard()
    evaluate_offline(card)
    assert all(c["ok"] for c in card.checks), [c for c in card.checks if not c["ok"]]
