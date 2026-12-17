"""Deploy the app to its Hugging Face Space: upload ONLY the files the app needs to run.

Run by GitHub Actions after the tests pass on main:
    HF_TOKEN=... HF_SPACE=Atharva1999/auto-eda-agent uv run python scripts/deploy_space.py

Why upload instead of `git push`: production gets only runtime files (no tests, samples,
documents or .env), and Hugging Face rejects binary files such as PDFs in a plain git push.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import filter_repo_objects

ROOT = Path(__file__).resolve().parents[1]

# Everything the Dockerfile copies, plus the README (its header configures the Space).
RUNTIME_FILES = ["Dockerfile", "README.md", "pyproject.toml", "uv.lock",
                 ".streamlit/*", "app/*", "core/*", "agent/*"]
NEVER_UPLOAD = ["*__pycache__*", "*.pyc", "*.env", ".env*"]


def select_files(paths: list[str]) -> list[str]:
    """Which of these repository paths would be deployed (used by the tests too)."""
    return list(filter_repo_objects(paths, allow_patterns=RUNTIME_FILES, ignore_patterns=NEVER_UPLOAD))


def main() -> int:
    token, space = os.environ.get("HF_TOKEN"), os.environ.get("HF_SPACE")
    if not token or not space:
        print("HF_TOKEN and HF_SPACE must be set.", file=sys.stderr)
        return 1
    commit = os.environ.get("GITHUB_SHA", "local")[:7]
    info = HfApi(token=token).upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=ROOT,
        allow_patterns=RUNTIME_FILES,
        ignore_patterns=NEVER_UPLOAD,
        delete_patterns=["*"],  # remove anything on the Space we no longer ship (old tests, samples...)
        commit_message=f"Deploy {commit} from GitHub Actions",
    )
    print(f"Deployed {commit} to https://huggingface.co/spaces/{space}\nSpace commit: {info.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
