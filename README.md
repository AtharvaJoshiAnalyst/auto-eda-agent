---
title: Auto EDA Agent
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

[![CI](https://github.com/AtharvaJoshiAnalyst/auto-eda-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/AtharvaJoshiAnalyst/auto-eda-agent/actions/workflows/ci.yml)

# Auto-EDA Agent

Upload a CSV, Excel, PDF or Word file and get a first-pass analysis in seconds: a profile of
every column, charts chosen by an AI planner, plain-English insights that are checked against
the data, answers to your own questions, and a downloadable HTML report.

**Live demo:** https://huggingface.co/spaces/Atharva1999/auto-eda-agent

## Business value

A first look at a new dataset usually takes an analyst an hour or more of repetitive work:
checking types, missing values, outliers and distributions, then drawing the obvious charts.
This agent does that first pass in seconds, so the analyst's time goes on the questions that
need judgement. Every AI statement is checked against the data before it is shown, so the
speed does not come at the cost of trust.

## How it works

```
upload ─► loader ─► router ─► profiler (no AI) ─► planner (AI or rules) ─► safe chart tools
                         │                                                      │
                         │        question ─► code agent ─► code check ─► sandbox ─► reviewer
                         │
                         └─► documents: chunk ─► BM25 search ─► grounded answer ─► citation check
                                                                     │
                                                    insights + charts ─► HTML report
```

| Folder | What it does |
|---|---|
| `core/` | Loading files into one common shape, profiling, the LLM client, the HTML report |
| `agent/` | Planner, chart tools, code agent (LangGraph), code checker, sandbox, reviewer, documents |
| `app/` | The Streamlit interface |
| `evaluation/` | Test cases with known answers and the scorer |
| `scripts/` | Deployment to Hugging Face and a sample-file checker |
| `tests/` | 127 automated tests, including the app itself driven through uploads |

## Run it locally

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AtharvaJoshiAnalyst/auto-eda-agent.git
cd auto-eda-agent
uv sync
cp .env.example .env        # then choose a provider, see below
uv run python -m streamlit run app/main.py
```

Or with Docker:

```bash
docker build -t auto-eda-agent .
docker run -p 7860:7860 --env-file .env auto-eda-agent
```

## Configuration

All settings are environment variables; nothing is hard-coded.

| Variable | Example | Notes |
|---|---|---|
| `LLM_PROVIDER` | `ollama`, `groq` or `none` | `none` runs without AI (rules-based planner only) |
| `LLM_MODEL` | `qwen2.5-coder:3b`, `openai/gpt-oss-20b` | Any model the provider offers |
| `LLM_API_KEY` | — | Needed for Groq; keep it in `.env` or the Space's Secrets, never in code |
| `LLM_BASE_URL` | — | Optional; any OpenAI-compatible endpoint |

## Evaluation

The agent is measured against cases with known answers (`evaluation/cases.py`).

```bash
uv run python -m evaluation.run          # offline checks: no AI, runs in CI on every change
uv run python -m evaluation.run --llm    # full scorecard with the configured model
```

Latest scorecards:

| Check | Ollama qwen2.5-coder:3b | Groq gpt-oss-20b |
|---|---|---|
| File loading and profiling | 32/32 | 32/32 |
| Document retrieval | 5/5 | 5/5 |
| Reviewer catches known mistakes | 6/6 | 6/6 |
| Planner produces a valid plan | 5/5 | 5/5 |
| Insights verified against the data | 5/5 | 5/5 |
| Code agent answers correctly | 4/5 | 4/5 |
| Document questions (incl. refusing an unanswerable one) | 6/6 | 6/6 |

## CI/CD

Every pull request runs lint (ruff), the tests and the offline evaluation in GitHub Actions.
`main` is protected: a change can only be merged once those checks pass. When it is merged,
a second job uploads only the runtime files (`scripts/deploy_space.py`) to the Hugging Face
Space, which rebuilds the container. No AI calls happen in CI.

## Security and data handling

- Code written by the AI is checked against an allow-list, then run in a separate process
  with no network, no secrets, and limits on time and memory.
- The container runs as an unprivileged user and cannot modify its own code.
- Document text is only sent to the AI if you switch that on; data rows are never sent.
- Uploads are held in memory for at most an hour. The only time data touches disk is a
  temporary copy for the sandbox, deleted as soon as the code has run.

Details: [SECURITY.md](SECURITY.md) and [docs/DATA_HANDLING.md](docs/DATA_HANDLING.md).

## Limitations

- A small model (3B) sometimes writes wrong analysis code; the reviewer flags many such answers, but not all.
- Scanned PDFs (images of text) are not read; there is no OCR.
- Files up to 50 MB.
- The free Hugging Face Space sleeps when idle, so the first visit can take a minute.
- This is a portfolio project, not a certified tool: do not upload personal or confidential data to the public demo.
