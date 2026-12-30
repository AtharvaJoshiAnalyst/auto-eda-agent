"""Telemetry: records are small, JSON-safe, never contain data, and never break the app."""

import json
import threading

import pytest

from core import telemetry
from core.telemetry import MAX_CODE, MAX_TEXT, Telemetry, new_session_id, telemetry_from_env


def lines(t: Telemetry) -> list[dict]:
    return [json.loads(line) for line in t.file.read_text().splitlines()]


def test_event_is_written_as_one_json_line(tmp_path):
    t = Telemetry(folder=tmp_path)
    t.log("upload", "abc123", file_type="csv", route="tabular", tables=1)
    [record] = lines(t)
    assert record["event"] == "upload" and record["session"] == "abc123"
    assert record["file_type"] == "csv" and record["tables"] == 1
    assert record["ts"].endswith("+00:00")          # UTC, so timings compare across machines


def test_unknown_event_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown telemetry event"):
        Telemetry(folder=tmp_path).log("anything", "s")


@pytest.mark.parametrize("field", ["rows", "text", "file_name", "api_key", "Filename"])
def test_fields_that_could_leak_data_are_refused(tmp_path, field):
    with pytest.raises(ValueError, match="must not record"):
        Telemetry(folder=tmp_path).log("upload", "s", **{field: "secret"})


def test_text_and_code_are_capped(tmp_path):
    t = Telemetry(folder=tmp_path)
    t.log("question", "s", question="x" * 1000, code="y" * 10_000)
    [record] = lines(t)
    assert len(record["question"]) == MAX_TEXT
    assert len(record["code"]) == MAX_CODE


def test_values_are_made_json_safe(tmp_path):
    import numpy as np
    t = Telemetry(folder=tmp_path)
    t.log("plan", "s", seconds=1.23456, rejected=np.int64(2), ok=np.bool_(True),
          steps=("a", "b"), verdicts={"verified": 3})
    [record] = lines(t)
    assert record["seconds"] == 1.235 and record["rejected"] == 2 and record["ok"] is True
    assert record["steps"] == ["a", "b"] and record["verdicts"] == {"verified": 3}


def test_each_process_writes_its_own_file(tmp_path):
    # a restarted Space must not overwrite the file an earlier run already synced
    assert Telemetry(folder=tmp_path).file != Telemetry(folder=tmp_path).file


def test_parallel_sessions_do_not_corrupt_lines(tmp_path):
    t = Telemetry(folder=tmp_path)
    threads = [threading.Thread(target=lambda i=i: [t.log("feedback", f"s{i}", rating=1) for _ in range(50)])
               for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(lines(t)) == 400                       # every line is complete, valid JSON


def test_write_failure_does_not_break_the_app(tmp_path):
    t = Telemetry(folder=tmp_path)
    t.file = tmp_path / "missing-folder" / "events.jsonl"
    assert t.log("upload", "s") is None


def test_without_settings_logs_stay_local(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.delenv("LOG_DATASET", raising=False)
    monkeypatch.delenv("LOG_TOKEN", raising=False)
    t = telemetry_from_env()
    assert t.scheduler is None and t.sync == "local only"
    assert t.folder == tmp_path


def test_failed_sync_falls_back_to_local(tmp_path, monkeypatch):
    import huggingface_hub

    def refuse(**kwargs):
        raise PermissionError("bad token")
    monkeypatch.setattr(huggingface_hub, "CommitScheduler", refuse)
    t = Telemetry(folder=tmp_path, dataset="someone/logs", token="hf_wrong")
    assert t.scheduler is None and "sync failed" in t.sync
    assert t.log("upload", "s") is not None           # the app keeps working


def test_sync_settings_when_configured(tmp_path, monkeypatch):
    seen = {}

    class FakeScheduler:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.lock = threading.Lock()
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "CommitScheduler", FakeScheduler)
    t = Telemetry(folder=tmp_path, dataset="someone/logs", token="hf_x", every=5)
    assert seen["repo_type"] == "dataset" and seen["private"] is True
    assert seen["allow_patterns"] == ["*.jsonl"]
    assert t.log("feedback", "s", rating=1) is not None


def test_session_ids_are_random_and_short():
    a, b = new_session_id(), new_session_id()
    assert a != b and len(a) == 12


def test_telemetry_module_never_reads_the_token_into_records(tmp_path):
    t = Telemetry(folder=tmp_path)
    record = t.log("upload", "s", file_type="csv")
    assert "token" not in json.dumps(record).lower()
    assert telemetry.FORBIDDEN_FIELDS >= {"token", "api_key"}
