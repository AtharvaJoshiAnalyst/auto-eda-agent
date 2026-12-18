"""What gets deployed: everything the app needs, and never secrets, tests or sample data."""

import re
from pathlib import Path

from scripts.deploy_space import select_files

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", ".pytest_cache", ".ruff_cache"}


def repo_files() -> list[str]:
    return [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
            if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts)]


def test_secrets_tests_and_data_are_never_deployed():
    chosen = select_files([".env", ".env.local", "tests/test_app.py", "samples/sales.csv", "evaluation/run.py",
                           "docs/report.docx", ".github/workflows/ci.yml", "app/__pycache__/main.cpython-312.pyc"])
    assert chosen == []


def test_everything_the_dockerfile_copies_is_deployed():
    # if someone adds COPY newdir ./newdir to the Dockerfile but forgets the deploy list, this fails
    deployed = select_files(repo_files())
    sources = []
    for line in (ROOT / "Dockerfile").read_text().splitlines():
        if line.startswith("COPY"):
            sources += line.split()[1:-1]   # everything between COPY and the destination
    for source in sources:
        assert any(f == source or f.startswith(source.rstrip("/") + "/") for f in deployed), source


def test_readme_keeps_the_space_configuration():
    readme = (ROOT / "README.md").read_text()
    assert re.search(r"^---\s*$.*^sdk: docker$.*^app_port: 7860$.*^---\s*$", readme, re.MULTILINE | re.DOTALL)


def test_container_does_not_run_as_root():
    """The last USER line in the Dockerfile must name an unprivileged user."""
    lines = Path("Dockerfile").read_text().splitlines()
    users = [line.split()[1] for line in lines if line.startswith("USER ")]
    assert users, "Dockerfile has no USER line, so the app would run as root"
    assert users[-1] not in {"root", "0"}


def test_container_reports_its_health():
    assert "HEALTHCHECK" in Path("Dockerfile").read_text()
