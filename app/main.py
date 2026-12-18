import json

import pandas as pd
import streamlit as st

from agent.code_agent import answer_question
from agent.documents import MAX_SUB_QUESTIONS, answer_questions, make_chunks, split_questions, summarise
from agent.insights import build_evidence, write_insights
from agent.planner import PlanResult, fallback_plan, make_plan
from agent.reviewer import review_answer, review_insight
from agent.tools import ToolError, run_tool
from core.llm import LLMClient, LLMError
from core.loaders import SUPPORTED_TYPES, UnsupportedFileError, load_file
from core.profiler import profile_dataframe
from core.report import DocumentSection, TableSection, build_report
from core.router import choose_path

# Uploaded files and results are kept in server memory only briefly: at most an hour,
# and only the most recent entries (see docs/DATA_HANDLING.md)
CACHE_SECONDS = 3600
CACHE_ENTRIES = 20

st.set_page_config(page_title="Auto-EDA Agent", page_icon="📊", layout="wide")
st.title("📊 Auto-EDA Agent")
st.caption("Upload a CSV, Excel, PDF or Word file and get an instant first-pass analysis.")


# ---------- cached helpers ----------

@st.cache_data(show_spinner="Reading file...", ttl=CACHE_SECONDS, max_entries=CACHE_ENTRIES)
def cached_load(name: str, data: bytes):
    return load_file(name, data)


@st.cache_resource
def get_llm():
    """Create the LLM client once. Returns None if it isn't configured."""
    try:
        return LLMClient()
    except LLMError:
        return None


@st.cache_data(show_spinner="The agent is planning the analysis...", ttl=CACHE_SECONDS, max_entries=CACHE_ENTRIES)
def cached_plan(profile_json: str, use_ai: bool, _llm):
    # Cache key = profile + toggle. The leading underscore tells Streamlit not to hash
    # the client, so the same profile is only sent to the LLM once.
    profile = json.loads(profile_json)
    if not use_ai or _llm is None:
        return PlanResult(steps=fallback_plan(profile), source="fallback", rejected=["No LLM configured"])
    return make_plan(profile, _llm)


@st.cache_data(show_spinner="Summarising the document...", ttl=CACHE_SECONDS, max_entries=CACHE_ENTRIES)
def cached_summary(text: str, _llm) -> dict | None:
    result = summarise(text, _llm)
    return result.model_dump() if result else None


@st.cache_data(show_spinner="Writing insights...", ttl=CACHE_SECONDS, max_entries=CACHE_ENTRIES)
def cached_insights(evidence_json: str, _llm) -> list[dict]:
    return [i.model_dump() for i in write_insights(json.loads(evidence_json), _llm)]


# ---------- sidebar ----------

llm = get_llm()
with st.sidebar:
    st.header("Agent settings")
    use_ai = st.toggle("Use AI planner", value=llm is not None, disabled=llm is None)
    if llm:
        st.caption(f"Provider: **{llm.config.provider}**  \nModel: `{llm.config.model}`")
    else:
        st.warning("No LLM configured, so the rule-based plan is used.")
    st.caption("The AI sees column names, types and quality figures only, never your data values.")
    st.divider()
    share_documents = st.toggle("Send document text to the AI", value=False, disabled=llm is None,
                                help="Needed to summarise PDF and Word files and answer questions about them.")
    if share_documents and llm:
        local = "localhost" in llm.config.base_url or "127.0.0.1" in llm.config.base_url
        st.caption("Document text stays on this computer (local model)." if local else
                   f"Document text will be sent to **{llm.config.provider}** to summarise it.")
    st.divider()
    include_rows = st.toggle("Include data rows in the report", value=False,
                            help="Adds the first 20 rows of each table to the downloaded report.")


# ---------- page sections ----------

def show_profile(df: pd.DataFrame, profile: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{profile['rows']:,}")
    c2.metric("Columns", profile["columns"])
    c3.metric("Duplicate rows", profile["duplicate_rows"])
    c4.metric("Memory (MB)", profile["memory_mb"])

    if profile["warnings"]:
        with st.expander(f"⚠️ {len(profile['warnings'])} data-quality warnings", expanded=True):
            for w in profile["warnings"]:
                st.write(f"- {w}")

    with st.expander("Data preview and column profile"):
        st.dataframe(df.head(20))
        # columns mix numbers and text (e.g. "min" is a date for date columns), so show everything as text
        st.dataframe(pd.DataFrame(profile["column_profiles"]).astype(str))


def show_analysis(df: pd.DataFrame, profile: dict) -> tuple[list, list]:
    """Show the plan, charts and insights. Returns (charts, insights) for the report."""
    st.markdown("#### 🤖 Agent analysis")
    plan = cached_plan(json.dumps(profile), use_ai, llm)

    label = "AI planner" if plan.source == "llm" else "rule-based fallback"
    st.caption(f"Plan from the **{label}** · {len(plan.steps)} analyses")
    if plan.rejected:
        with st.expander(f"🛡️ Validation notes ({len(plan.rejected)})"):
            for r in plan.rejected:
                st.write(f"- {r}")

    cols = st.columns(2)
    results, charts = [], []
    for i, step in enumerate(plan.steps):
        with cols[i % 2]:
            try:
                result = run_tool(df, step.tool, step.args)
            except ToolError as e:
                st.warning(f"{step.tool} skipped: {e}")
                continue
            results.append(result)
            charts.append((step.reason, result))
            st.plotly_chart(result.figure, use_container_width="stretch")
            st.caption(f"**Why:** {step.reason}")
            with st.expander("Key numbers"):
                st.json(result.facts)

    insights = show_insights(profile, results) if use_ai and llm and results else []
    return charts, insights


BADGES = {"verified": "✅ Verified", "unverifiable": "➖ Not checkable", "flagged": "⚠️ Check this"}


def show_insights(profile: dict, results: list) -> list:
    """Show reviewed insights. Returns [(insight, review)] for the report."""
    st.markdown("#### 📝 Insights")
    evidence = build_evidence(profile, results)
    insights = cached_insights(json.dumps(evidence, default=str), llm)
    if not insights:
        st.caption("No insights this time (the AI was unavailable or had nothing well supported to say).")
        return []
    columns = [c["name"] for c in profile["column_profiles"]]
    reviewed = []
    for ins in insights:
        review = review_insight(ins["text"], ins["source"], evidence, columns)
        reviewed.append((ins, review))
        st.markdown(f"**{BADGES[review.status]}** · {ins['text']}  \n*Source: {ins['source']}*")
        for problem in review.problems:
            st.caption(f"↳ {problem}")
    st.caption("Insights are written by AI from the numbers above and checked automatically against them.")
    return reviewed


MAX_QUESTION_CHARS = 300
MAX_QUESTIONS_PER_SESSION = 20  # protects the free LLM quota on the public app


def show_result(result) -> None:
    if result.kind == "figure":
        st.plotly_chart(result.value, use_container_width="stretch")
    elif result.kind == "table":
        st.dataframe(result.value)
    else:
        st.markdown(f"### {result.value}")


def show_question_box(df: pd.DataFrame, profile: dict, key: str) -> tuple | None:
    """Show the question box and the latest answer. Returns (question, answer, flags) for the report."""
    st.markdown("#### 💬 Ask your own question")
    if not (use_ai and llm):
        st.caption("Switch on the AI planner (and configure an LLM) to ask questions.")
        return None

    with st.form(f"question_form_{key}"):
        question = st.text_input("Question", max_chars=MAX_QUESTION_CHARS,
                                placeholder="e.g. Which product earned the most revenue in the North region?")
        asked = st.form_submit_button("Ask")

    used = st.session_state.get("questions_asked", 0)
    if asked and question.strip():
        if used >= MAX_QUESTIONS_PER_SESSION:
            st.warning(f"Question limit reached ({MAX_QUESTIONS_PER_SESSION} per session).")
        else:
            st.session_state["questions_asked"] = used + 1
            with st.spinner("Writing and running code in the sandbox..."):
                st.session_state[f"answer_{key}"] = (question, answer_question(question, df, profile, llm))

    if f"answer_{key}" not in st.session_state:
        return None
    question, answer = st.session_state[f"answer_{key}"]
    st.markdown(f"**Q:** {question}")
    flags = []
    if answer.ok:
        st.success(answer.explanation or "Answer")
        show_result(answer.result)
        flags = review_answer(question, answer.result.kind, answer.result.value)
        for flag in flags:
            st.warning(f"Reviewer: {flag}")
        if not flags:
            st.caption("✅ Passed the reviewer's sanity checks. AI-written analysis can still be wrong, "
                    "so check the code below.")
    else:
        st.error(f"Sorry, I couldn't answer that safely. {answer.error[:300]}")

    with st.expander(f"🔍 Generated code ({answer.attempts} attempt{'s' if answer.attempts != 1 else ''})"):
        st.code(answer.code or "# no code", language="python")
        for h in answer.history:
            status = "✅ ran successfully" if h["ok"] else f"❌ {h['error'][:200]}"
            st.caption(f"Attempt {h['attempt']}: {status}")
        st.caption("Every attempt was checked for unsafe code, then run in an isolated process "
                "with no network, no secrets and time and memory limits.")
    return question, answer, flags


def show_document(loaded) -> DocumentSection:
    """Show the document summary and Q&A. Returns what was shown, for the report."""
    st.subheader("📄 Document")
    words = len(loaded.text.split())
    section = DocumentSection(words=words)
    if not (share_documents and llm):
        st.caption(f"{words:,} words. To summarise it and ask questions, switch on "
                "**Send document text to the AI** in the sidebar.")
        st.text_area("Preview", loaded.text[:3000], height=200)
        return section

    summary = cached_summary(loaded.text, llm)
    section.summary = summary
    if summary is None:
        st.warning("The AI could not summarise this document right now.")
    else:
        if summary["truncated"]:
            st.caption("This document is long, so the summary covers its beginning only.")
        st.markdown(summary["summary"])
        for point in summary["key_points"]:
            st.markdown(f"- {point}")
        facts = {k: v for k, v in summary["facts"].items() if v}
        if facts:
            for col, (kind, items) in zip(st.columns(len(facts)), facts.items(), strict=True):
                col.markdown(f"**{kind.title()}**  \n" + "  \n".join(items))
        if summary["removed"]:
            st.caption(f"Removed {len(summary['removed'])} suggested facts that do not appear in the document.")

    with st.form(f"doc_question_{loaded.name}"):
        question = st.text_input("Ask about this document", max_chars=MAX_QUESTION_CHARS,
                                placeholder="e.g. Who do I report a data breach to?")
        asked = st.form_submit_button("Ask")
    key = f"doc_answer_{loaded.name}"
    used = st.session_state.get("questions_asked", 0)
    if asked and question.strip():
        if used >= MAX_QUESTIONS_PER_SESSION:
            st.warning(f"Question limit reached ({MAX_QUESTIONS_PER_SESSION} per session).")
        else:
            st.session_state["questions_asked"] = used + 1
            with st.spinner("Searching the document..."):
                st.session_state[key] = (question, answer_questions(question, make_chunks(loaded.sections), llm))
    if key in st.session_state:
        question, results = st.session_state[key]
        section.answers = results
        asked_parts = len(split_questions(question))
        if asked_parts > MAX_SUB_QUESTIONS:
            st.caption(f"You asked {asked_parts} questions; the first {MAX_SUB_QUESTIONS} are answered. "
                    "Ask the rest separately.")
        for n, (part, answer) in enumerate(results, start=1):
            st.markdown(f"**Q{n if len(results) > 1 else ''}:** {part}")
            (st.success if answer.found else st.info)(answer.answer)
            for w in answer.warnings:
                st.warning(f"Reviewer: {w}")
            if answer.sources:
                st.caption("Sources: " + ", ".join(c.label for c in answer.sources))
                with st.expander("Show the cited text"):
                    for c in answer.sources:
                        st.markdown(f"**{c.label}**")
                        st.caption(c.text)
    return section


# ---------- main flow ----------

uploaded = st.file_uploader("Upload a file", type=SUPPORTED_TYPES)

if uploaded:
    try:
        loaded = cached_load(uploaded.name, uploaded.getvalue())
    except UnsupportedFileError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:  # noqa: BLE001 - show a message instead of crashing on corrupt files
        st.error(f"Could not read this file: {e}")
        st.exception(e)
        st.stop()

    path = choose_path(loaded)
    st.info(f"File type: **{loaded.file_type.upper()}** · Analysis path: **{path}** · "
            f"Tables found: **{len(loaded.tables)}**")
    for w in loaded.warnings:
        st.warning(w)

    sections = []
    for i, df in enumerate(loaded.tables, start=1):
        source = df.attrs.get("source", "")
        title = f"Table {i}" + (f" ({source})" if source else "")
        st.subheader(title)
        profile = profile_dataframe(df)
        show_profile(df, profile)
        charts, insights = show_analysis(df, profile)
        answer = show_question_box(df, profile, key=f"{uploaded.name}_{i}")
        sections.append(TableSection(title=title, profile=profile, charts=charts, insights=insights,
                                    answer=answer, preview=df.head(20) if include_rows else None))
        st.divider()

    document = show_document(loaded) if path in ("text", "both") else None

    # ---------- report download ----------
    st.subheader("⬇️ Report")
    model = f"{llm.config.provider} / {llm.config.model}" if (llm and use_ai) else "rule-based (no AI)"
    st.download_button(
        "Download report (HTML)",
        data=lambda: build_report(uploaded.name, model, sections, document),  # built only when clicked
        file_name=f"{uploaded.name.rsplit('.', 1)[0]}_report.html",
        mime="text/html",
    )
    st.caption("One file with the profile, charts, insights and answers shown above. Opens in any browser, "
            "works offline. " + ("Includes the first 20 data rows." if include_rows else
                                    "Data rows are not included (see the sidebar)."))
