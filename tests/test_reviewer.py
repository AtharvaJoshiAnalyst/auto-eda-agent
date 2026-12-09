"""The reviewer, tested on the real insights and answers that went wrong during the build."""

import pandas as pd
import plotly.express as px
import pytest

from agent.reviewer import review_answer, review_insight

# The real evidence for samples/sales.csv (fallback plan)
EVIDENCE = {
    "rows": 62, "columns": 9, "duplicate_rows": 2,
    "warnings": ["'unit_price' has 13 potential outliers (IQR rule).", "2 duplicate rows found."],
    "charts": [
        {"title": "Distribution of units", "facts": {"mean": 12.258, "median": 6.0, "skew": 7.833}},
        {"title": "Correlation between numeric columns",
         "facts": {"strongest_pairs": {"unit_price ~ revenue": 0.72, "units ~ revenue": 0.4}}},
        {"title": "units by region", "facts": {"median_by_group": {"East": 6.0, "North": 5.0,
                                                                   "South": 8.0, "West": 6.5}}},
        {"title": "Total units per week", "facts": {"period": "week", "peak_period": "2026-02-01",
                                                    "peak": 403.0}},
    ],
}
COLUMNS = ["order_id", "order_date", "region", "product", "units", "unit_price", "revenue", "discount_pct"]


def review(text, source):
    return review_insight(text, source, EVIDENCE, COLUMNS)


# ---------- the five insights Ollama wrote on 4 December ----------

def test_wrong_group_called_highest_is_flagged():
    r = review("The 'region' column shows that the East region has the highest median number of "
               "units sold.", "units by region")
    assert r.status == "flagged" and "South" in r.problems[0]


def test_insight_about_the_wrong_column_is_flagged():
    r = review("The 'revenue' column has a peak period in February 2026.", "Total units per week")
    assert r.status == "flagged" and "revenue" in r.problems[0]


def test_correct_quoted_number_is_verified():
    r = review("The 'units' column shows a median of 6.0, so most orders are small.", "Distribution of units")
    assert r.status == "verified"


def test_columns_named_in_the_facts_are_accepted():
    r = review("The 'unit_price' column has a strong positive correlation with 'revenue'.",
               "Correlation between numeric columns")
    assert r.status == "unverifiable"  # not flagged: both columns are in the correlation facts


def test_insight_without_numbers_is_unverifiable():
    r = review("The skewness of the units distribution is extremely high.", "Distribution of units")
    assert r.status == "unverifiable"


# ---------- other rules ----------

@pytest.mark.parametrize("text, source, expected", [
    ("Units have a mean of 12.26.", "Distribution of units", "verified"),            # rounding is fine
    ("Units have a mean of 14.1.", "Distribution of units", "flagged"),              # invented number
    ("South has the highest median at 8.0 units.", "units by region", "verified"),
    ("North has the lowest median, 5.0 units.", "units by region", "verified"),
    ("There are 2 duplicate rows and 13 price outliers.", "Data quality", "verified"),
    ("Prices rise 37% each month.", "A chart that does not exist", "flagged"),
])
def test_insight_rules(text, source, expected):
    assert review(text, source).status == expected


# ---------- code answers (the Day 4 mistakes) ----------

def test_shares_over_100_percent_are_flagged():
    table = pd.DataFrame({"region": ["East", "West"], "laptop_share": [303.8, 1759.1]})
    assert "outside 0–100" in review_answer("laptop share by region", "table", table)[0]


def test_stacked_average_chart_is_flagged():
    df = pd.DataFrame({"region": ["N", "N", "S"], "discount_pct": [5, 10, 0]})
    fig = px.bar(df, x="region", y="discount_pct", title="Average Discount by Region")
    assert "grouped first" in review_answer("average discount by region", "figure", fig)[0]


def test_correct_answers_pass():
    grouped = pd.DataFrame({"region": ["N", "S"], "discount_pct": [7.5, 0.0]})
    fig = px.bar(grouped, x="region", y="discount_pct")
    assert review_answer("average discount by region", "figure", fig) == []
    assert review_answer("laptop share", "table", pd.DataFrame({"share_pct": [7.3, 87.5]})) == []