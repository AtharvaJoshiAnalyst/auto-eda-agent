"""Evaluate the agent on the sample files and print a scorecard.

    uv run python -m evaluation.run           # offline: no LLM; used as a quality gate in CI
    uv run python -m evaluation.run --llm     # also scores the real LLM (Ollama or Groq, from .env)

Offline checks must all pass (exit code 1 otherwise). LLM scores are measurements, not a
gate: real models vary from run to run, so they are recorded for comparison instead.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from agent.code_agent import answer_question
from agent.documents import answer_question as answer_from_document
from agent.documents import make_chunks, retrieve
from agent.insights import build_evidence, write_insights
from agent.planner import fallback_plan, make_plan
from agent.reviewer import NUMBER, review_answer, review_insight
from agent.tools import ToolError, run_tool
from core.loaders import UnsupportedFileError, load_file
from core.profiler import profile_dataframe
from core.router import choose_path
from evaluation.cases import DOC_CASES, FILE_CASES, REVIEW_CASES, code_cases

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
RESULTS = Path(__file__).resolve().parent / "results"


class Scorecard:
    def __init__(self):
        self.checks: list[dict] = []

    def check(self, area: str, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append({"area": area, "check": name, "ok": bool(ok), "detail": detail})
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))

    def summary(self) -> dict:
        areas = {}
        for c in self.checks:
            a = areas.setdefault(c["area"], [0, 0])
            a[0] += c["ok"]
            a[1] += 1
        return {area: f"{ok}/{total}" for area, (ok, total) in areas.items()}


def load(name: str):
    return load_file(name, (SAMPLES / name).read_bytes())


def missing(card: Scorecard, area: str, name: str) -> bool:
    """Record a clean failure (instead of crashing) when a sample file is not in the repository."""
    if (SAMPLES / name).exists():
        return False
    card.check(area, f"{name}: present", False, "sample file missing from the repository")
    return True


# ---------- offline: deterministic, no LLM ----------

def evaluate_offline(card: Scorecard) -> None:
    print("\nFiles: loading, routing, data-quality rules")
    for case in FILE_CASES:
        name = case["file"]
        if missing(card, "files", name):
            continue
        if case.get("rejected"):
            try:
                load(name)
                card.check("files", f"{name}: rejected", False, "was accepted")
            except UnsupportedFileError:
                card.check("files", f"{name}: rejected", True)
            continue
        loaded = load(name)
        card.check("files", f"{name}: route is {case['route']}", choose_path(loaded) == case["route"],
                   f"got {choose_path(loaded)}")
        card.check("files", f"{name}: {case['tables']} table(s)", len(loaded.tables) == case["tables"],
                   f"got {len(loaded.tables)}")
        warnings = [w for df in loaded.tables for w in profile_dataframe(df)["warnings"]]
        for expected in case["warnings"]:
            card.check("files", f"{name}: warns \"{expected}\"", any(expected in w for w in warnings))
        if "loader_warning" in case:
            card.check("files", f"{name}: loader warns \"{case['loader_warning']}\"",
                       any(case["loader_warning"] in w for w in loaded.warnings))
        if "contains" in case:
            text = " ".join(df.to_string() for df in loaded.tables)
            card.check("files", f"{name}: decodes \"{case['contains']}\"", case["contains"] in text)
        for i, df in enumerate(loaded.tables, start=1):
            failures = []
            for step in fallback_plan(profile_dataframe(df)):
                try:
                    run_tool(df, step.tool, step.args)
                except ToolError as e:
                    failures.append(f"{step.tool}: {e}")
            card.check("files", f"{name}: table {i} fallback plan runs", not failures, "; ".join(failures))

    print("\nDocuments: retrieval finds the right page (BM25+)")
    if not missing(card, "retrieval", "handbook.pdf"):
        chunks = make_chunks(load("handbook.pdf").sections)
        for case in DOC_CASES:
            if "page" in case:
                top = retrieve(case["question"], chunks)[0].label
                card.check("retrieval", f"\"{case['question']}\" -> {case['page']}", top == case["page"],
                           f"got {top}")

    print("\nReviewer: judges known insights correctly")
    if missing(card, "reviewer", "sales.csv"):
        return
    evidence, columns = sales_evidence()
    for text, source, expected in REVIEW_CASES:
        status = review_insight(text, source, evidence, columns).status
        card.check("reviewer", f"{expected}: \"{text[:50]}\"", status == expected, f"got {status}")


def sales_evidence():
    df = load("sales.csv").tables[0]
    profile = profile_dataframe(df)
    results = [run_tool(df, s.tool, s.args) for s in fallback_plan(profile)]
    return build_evidence(profile, results), [c["name"] for c in profile["column_profiles"]]


# ---------- with a real LLM: measurements ----------

def chart_values(values) -> list[float]:
    """Numbers from a chart axis. Plotly 6+ stores them as base64 "typed arrays", not plain lists."""
    if values is None:
        return []
    if isinstance(values, dict) and "bdata" in values:
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).astype(float).tolist()
    return [float(v) for v in values if isinstance(v, (int, float))]


def numbers_in_result(result) -> list[float]:
    if result.kind == "table":
        return [float(v) for v in pd.to_numeric(result.value.stack(), errors="coerce").dropna()]
    if result.kind == "figure":
        return [v for trace in result.value.data for v in chart_values(getattr(trace, "y", None))]
    return [float(n.replace(",", "")) for n in NUMBER.findall(str(result.value))]


def top_label(result) -> str:
    if result.kind == "table":
        table = result.value
        numeric = table.select_dtypes("number")
        row = table.loc[numeric.iloc[:, -1].idxmax()] if len(table) > 1 and not numeric.empty else table.iloc[0]
        return " ".join(map(str, row.tolist()))
    return str(result.value)


def code_answer_correct(case: dict, result) -> bool:
    if case.get("kind") and result.kind != case["kind"]:
        return False
    if "label" in case:
        return case["label"] in top_label(result)
    found = numbers_in_result(result)
    near = all(any(abs(f - n) <= max(0.06, abs(n) * 0.005) for f in found) for n in case["numbers"])
    return near and all(f <= case.get("max", float("inf")) for f in found)


def evaluate_llm(card: Scorecard, llm) -> dict:
    metrics = {}

    print("\nPlanner (real LLM)")
    planner = []
    for name in ["sales.csv", "reviews_small.csv", "employees.xlsx", "report.pdf"]:
        for df in load(name).tables:
            profile = profile_dataframe(df)
            start = time.perf_counter()
            plan = make_plan(profile, llm)
            rejected = [r for r in plan.rejected if "unusable" not in r]
            planner.append({"file": name, "source": plan.source, "steps": len(plan.steps),
                            "rejected": len(rejected), "seconds": round(time.perf_counter() - start, 1)})
            card.check("planner", f"{name}: AI plan used (not fallback)", plan.source == "llm")
    proposed = sum(p["steps"] + p["rejected"] for p in planner)
    metrics["planner"] = {"runs": planner, "rejection_rate": round(sum(p["rejected"] for p in planner)
                                                                   / max(proposed, 1), 2)}

    print("\nInsights (real LLM) - reviewer verdicts")
    evidence, columns = sales_evidence()
    insights = write_insights(evidence, llm)
    verdicts = [review_insight(i.text, i.source, evidence, columns).status for i in insights]
    metrics["insights"] = {v: verdicts.count(v) for v in ("verified", "unverifiable", "flagged")}
    card.check("insights", f"{len(insights)} insights written", len(insights) > 0)
    print(f"        verdicts: {metrics['insights']}")

    print("\nCode agent (real LLM) on sales.csv")
    df = load("sales.csv").tables[0]
    profile = profile_dataframe(df)
    answers = []
    for case in code_cases(df):
        start = time.perf_counter()
        a = answer_question(case["question"], df, profile, llm)
        correct = a.ok and code_answer_correct(case, a.result)
        flags = review_answer(case["question"], a.result.kind, a.result.value) if a.ok else []
        answers.append({"question": case["question"], "ran": a.ok, "correct": correct, "attempts": a.attempts,
                        "reviewer_flags": len(flags), "seconds": round(time.perf_counter() - start, 1),
                        "code": a.code, "error": a.error})   # kept so failures can be diagnosed later
        card.check("code", f"correct: \"{case['question'][:55]}\"", correct,
                   f"ran={a.ok}, attempts={a.attempts}, reviewer flags={len(flags)}")
    metrics["code_agent"] = answers

    print("\nDocument Q&A (real LLM) on handbook.pdf")
    chunks = make_chunks(load("handbook.pdf").sections)
    for case in DOC_CASES:
        a = answer_from_document(case["question"], chunks, llm)
        if case.get("found") is False:
            card.check("documents", f"admits not found: \"{case['question']}\"", not a.found)
        else:
            cited = [c.label for c in a.sources]
            card.check("documents", f"answers + cites: \"{case['question'][:45]}\"",
                       a.found and case["fact"] in a.answer and case["page"] in cited,
                       f"found={a.found}, cited={cited}")
    return metrics


# ---------- main ----------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", action="store_true", help="also score the LLM configured in .env")
    args = parser.parse_args()

    card = Scorecard()
    evaluate_offline(card)
    offline_failures = [c for c in card.checks if not c["ok"]]

    record = {"date": datetime.now().isoformat(timespec="seconds"), "mode": "llm" if args.llm else "offline"}
    if args.llm:
        from core.llm import LLMClient
        llm = LLMClient()
        record["model"] = f"{llm.config.provider}/{llm.config.model}"
        record["metrics"] = evaluate_llm(card, llm)

    record["summary"] = card.summary()
    record["checks"] = card.checks
    print("\nScorecard:", "  ".join(f"{area} {score}" for area, score in record["summary"].items()))

    RESULTS.mkdir(exist_ok=True)
    label = record.get("model", "offline").replace("/", "_").replace(":", "-")
    out = RESULTS / f"{datetime.now():%Y-%m-%d_%H%M}_{label}.json"
    out.write_text(json.dumps(record, indent=1, default=str))
    print(f"Saved {out.relative_to(ROOT)}")

    if offline_failures:
        print(f"\n{len(offline_failures)} offline check(s) failed - this is a quality gate.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
