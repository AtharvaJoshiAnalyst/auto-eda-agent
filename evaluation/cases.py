"""The evaluation set: what the agent SHOULD do on each sample file.

Expected answers are calculated from the data with pandas where possible, rather than
typed in, so they stay correct if a sample file is regenerated.
"""

import pandas as pd

# ---------- 1. every sample file: loading, routing and data-quality rules ----------
# warnings: text that must appear in at least one profile warning of that table
FILE_CASES = [
    {"file": "sales.csv", "route": "tabular", "tables": 1,
     "warnings": ["'order_id' counts up by 1", "'currency' has a single constant", "2 duplicate rows"]},
    {"file": "reviews_small.csv", "route": "tabular", "tables": 1, "warnings": ["'Unnamed: 0' counts up by 1"]},
    {"file": "european.csv", "route": "tabular", "tables": 1, "warnings": [], "contains": "Zürich"},
    {"file": "employees.xlsx", "route": "tabular", "tables": 2, "warnings": [],
     "loader_warning": "Sheet 'notes' is empty"},
    {"file": "report.pdf", "route": "both", "tables": 1, "warnings": []},
    {"file": "report.docx", "route": "both", "tables": 1, "warnings": []},
    {"file": "policy.pdf", "route": "text", "tables": 0, "warnings": []},
    {"file": "policy.docx", "route": "text", "tables": 0, "warnings": []},
    {"file": "handbook.pdf", "route": "text", "tables": 0, "warnings": []},
    {"file": "notes.txt", "rejected": True},
]

# ---------- 2. document questions on samples/handbook.pdf ----------
# page: where the answer is; fact: text a correct answer must contain; found=False: not in the handbook
DOC_CASES = [
    {"question": "How much can I spend on a hotel in London?", "page": "page 2", "fact": "180"},
    {"question": "Who do I report a data breach to?", "page": "page 3", "fact": "Priya Shah"},
    {"question": "How many unused leave days can I carry over?", "page": "page 1", "fact": "5"},
    {"question": "What is the yearly learning budget?", "page": "page 5", "fact": "1,000"},
    {"question": "How many days a week can I work remotely?", "page": "page 4", "fact": "three"},
    {"question": "What is the CEO's salary?", "found": False},
]

# ---------- 3. insights the reviewer must judge correctly (on the real sales.csv evidence) ----------
REVIEW_CASES = [
    ("South has the highest median at 8.0 units.", "units by region", "verified"),
    ("The East region has the highest median number of units sold.", "units by region", "flagged"),
    ("The 'revenue' column has a peak period in February 2026.", "Total units per week", "flagged"),
    ("North is the most common region with 23 orders.", "Most common values of region", "verified"),
    ("Units have a mean of 14.1.", "Distribution of units", "flagged"),
    ("Unit price is strongly correlated with revenue.", "Correlation between numeric columns", "unverifiable"),
]


# ---------- 4. questions for the code agent on samples/sales.csv (needs an LLM) ----------

def code_cases(df: pd.DataFrame) -> list[dict]:
    """Each case: a question and the numbers or label a correct answer must contain."""
    north = df[df["region"] == "North"].groupby("product")["revenue"].sum()
    totals = df.groupby("region")["revenue"].sum()
    laptops = df[df["product"] == "Laptop"].groupby("region")["revenue"].sum()
    shares = (laptops / totals * 100).dropna().round(1)
    return [
        {"question": "Which product earned the most revenue in the North region?",
         "label": north.idxmax()},
        {"question": "What is the total revenue?",
         "numbers": [round(df["revenue"].sum(), 2)]},
        {"question": "How many orders are there in each region?",
         "numbers": df.groupby("region").size().tolist()},
        {"question": "Show average discount by region as a bar chart",
         "numbers": df.groupby("region")["discount_pct"].mean().round(2).tolist(), "kind": "figure"},
        {"question": "For each region, what share of revenue comes from laptops, as a percentage?",
         "numbers": shares.tolist(), "max": 100},
    ]
