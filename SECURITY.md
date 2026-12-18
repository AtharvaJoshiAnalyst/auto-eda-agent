# Security

## Reporting a problem

Please do not open a public issue for a security problem. Use GitHub's
**Report a vulnerability** button on the repository's Security tab instead,
and I will reply within a week.

## Threat model

The agent accepts files from anyone and asks an AI to write Python code about them.
The main risks, and what stops each one:

| Risk | Control | Where |
|---|---|---|
| The AI writes harmful code (deleting files, reading secrets, calling the internet) | Code is parsed first and rejected unless every import and call is on an allow-list | `agent/code_check.py` |
| Harmful code gets past the checker | It runs in a separate process: isolated mode (`-I`), no environment variables (so no API keys), no network, a 20 s CPU limit, a 2 GB memory limit (Linux), a 30 s timeout, and only JSON can come back | `agent/sandbox.py`, `agent/sandbox_runner.py` |
| A document tells the AI to ignore its instructions (prompt injection) | Document text is wrapped in tags and the model is told it is data, never instructions; answers must cite a page, and citations are checked | `agent/documents.py` |
| The AI states numbers that are not in the data | Every insight and answer is checked by a deterministic reviewer and labelled verified, unverifiable or flagged | `agent/reviewer.py` |
| A malicious file name or value breaks the HTML report (XSS) | Everything placed in the report is HTML-escaped | `core/report.py` |
| Cross-site request forgery on uploads | Streamlit's protection is switched off only because Hugging Face serves the app inside an iframe, where it breaks uploads; uploads are limited to 50 MB and to `.csv/.xlsx/.pdf/.docx` | `.streamlit/config.toml`, `app/main.py` |
| A compromised app changes itself | The container runs as an unprivileged user (uid 1000); the code and libraries belong to root and are read-only to it | `Dockerfile` |
| API keys leak | Keys come only from environment variables (`.env` locally, Space Secrets in production); `.env` is git-ignored; the key is hidden from `repr`, so it does not appear when the config is printed | `core/llm.py`, `.gitignore` |
| A bad change reaches production | `main` is protected; lint, 127 tests and the offline evaluation must pass before merging; only then does CI deploy | `.github/workflows/ci.yml` |
| The deploy token is misused | A fine-grained Hugging Face token with write access to this one Space only, stored as a GitHub secret in a `production` environment; workflows get read-only repository access by default | `.github/workflows/ci.yml` |
| Tests, samples or secrets end up in production | The deploy script uploads an explicit allow-list of runtime files and never `.env*`; a test fails if that changes | `scripts/deploy_space.py`, `tests/test_deploy.py` |

## Known limitations

- The sandbox is a process with limits, not a virtual machine or a container of its own.
  It is designed against mistakes and casual misuse by the AI, not against a determined attacker
  with a kernel exploit.
- The memory limit only applies on Linux (it is not enforced on macOS during local development).
- The public demo has no login and no rate limit beyond what Hugging Face and Groq apply.
- Dependencies are pinned in `uv.lock` but not yet scanned automatically for known vulnerabilities.
