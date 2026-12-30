"""Telemetry: an append-only audit and feedback log, one JSON line per event.

Where the lines go:
- Always: a local folder (default ~/.auto-eda-agent/logs; the app's own code folder is read-only
  in the container, the user's home is not).
- Production only: if LOG_DATASET and LOG_TOKEN are set, a CommitScheduler pushes that folder to a
  private Hugging Face dataset every few minutes, so logs survive the Space restarting.

What is never logged (data minimisation, see docs/DATA_HANDLING.md): data rows, column values,
document text, file names, IP addresses, API keys. log() refuses those field names outright, and
caps every text field, so a careless call cannot leak them.

Logging must never break the app: any failure to write or sync is reported once and ignored.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

EVENTS = {"upload", "plan", "insights", "question", "document_question", "feedback", "error"}
FORBIDDEN_FIELDS = {"rows", "data", "dataframe", "values", "text", "document", "chunks",
                    "file_name", "filename", "path", "ip", "api_key", "token", "password"}
MAX_TEXT = 300          # questions, comments, error messages
MAX_CODE = 4000         # generated code is kept longer: it is what explains a failure
SYNC_MINUTES = 5


def new_session_id() -> str:
    """A random ID per browser session: links one visit's events, identifies nobody."""
    return uuid.uuid4().hex[:12]


def _clean(key: str, value):
    """Make a value small, JSON-safe and free of anything unexpected."""
    if hasattr(value, "item") and not isinstance(value, (list, tuple, dict, str)):
        value = value.item()                  # NumPy numbers and booleans -> plain Python
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, (list, tuple)):
        return [_clean(key, v) for v in list(value)[:50]]
    if isinstance(value, dict):
        return {str(k)[:60]: _clean(str(k), v) for k, v in list(value.items())[:50]}
    limit = MAX_CODE if key == "code" else MAX_TEXT
    return str(value)[:limit]


class Telemetry:
    def __init__(self, folder: Path | str | None = None, dataset: str | None = None,
                 token: str | None = None, every: float = SYNC_MINUTES):
        self.folder = Path(folder or Path.home() / ".auto-eda-agent" / "logs")
        self.folder.mkdir(parents=True, exist_ok=True)
        # A new file per process: after a restart the local folder is empty, and reusing a name
        # would overwrite that file's earlier lines in the dataset.
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.file = self.folder / f"events-{stamp}-{uuid.uuid4().hex[:6]}.jsonl"
        self.scheduler = None
        self.sync = "local only"
        self._lock = threading.Lock()
        self._warned = False
        if dataset and token:
            try:
                from huggingface_hub import CommitScheduler
                self.scheduler = CommitScheduler(
                    repo_id=dataset, repo_type="dataset", private=True, token=token,
                    folder_path=self.folder, path_in_repo="events",
                    allow_patterns=["*.jsonl"], every=every)
                self.sync = f"synced to {dataset} every {every:g} min"
            except Exception as e:  # noqa: BLE001 - bad token, no network, wrong name: stay local
                self.sync = f"local only (sync failed: {type(e).__name__})"
                logger.warning("Telemetry sync disabled: %s", e)

    def log(self, event: str, session: str, **fields) -> dict | None:
        """Append one event. Returns the record written, or None if writing failed."""
        if event not in EVENTS:
            raise ValueError(f"Unknown telemetry event {event!r}; expected one of {sorted(EVENTS)}")
        leaked = FORBIDDEN_FIELDS & {k.lower() for k in fields}
        if leaked:
            raise ValueError(f"Telemetry must not record {sorted(leaked)}")
        record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"),
                  "event": event, "session": session}
        record.update({k: _clean(k, v) for k, v in fields.items()})
        try:
            # the scheduler's lock stops it uploading a half-written line
            with (self.scheduler.lock if self.scheduler else nullcontext()), self._lock, \
                    self.file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            return record
        except Exception as e:  # noqa: BLE001 - logging must never break the app
            if not self._warned:
                logger.warning("Telemetry write failed: %s", e)
                self._warned = True
            return None

    def flush(self):
        """Push to the dataset now (used at shutdown and by tests); no-op when local only."""
        if self.scheduler:
            self.scheduler.trigger().result()


def telemetry_from_env() -> Telemetry:
    """Build from LOG_DIR, LOG_DATASET and LOG_TOKEN; without the last two, logs stay local."""
    return Telemetry(folder=os.getenv("LOG_DIR") or None,
                     dataset=os.getenv("LOG_DATASET") or None,
                     token=os.getenv("LOG_TOKEN") or None)
