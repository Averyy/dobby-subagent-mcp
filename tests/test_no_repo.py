"""``repo_root="no-repo"``: read-only runs on files that are in no repository.

In process, a real server, runner and background manager drive the fake workers
(``fixtures/stop_fake_worker.py``) against a plain folder of notes; the last
section drives the real stdio server. HOME, CODEX_HOME and the private runtime
base stay in pytest's temporary tree, and every worker group a test starts is
killed afterwards. The notes folder is no git repository by construction, and a
no-repo run never looks for a worktree around it.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pytest

from dobby_subagent_mcp import no_repo_runs, ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.models import (
    NO_REPO_RECORD_TTL_SECONDS,
    NO_REPO_RUNS_DIRNAME,
)


def _base() -> Path:
    return paths_module.private_runtime_base()


# ------------------------------------------------------------------ choosing it


# ------------------------------------------------------------------ what it refuses


# ------------------------------------------------------------------ what a run is


# ------------------------------------------------------------------ results


# ------------------------------------------------------------------ lookups


# ------------------------------------------------------------------ follow-ups


# ------------------------------------------------------------------ the records sweep


NOW = 2_000_000_000.0


def _record(base: Path, name: str, age: float, *, now: float = NOW) -> Path:
    directory = base / NO_REPO_RUNS_DIRNAME / name
    directory.mkdir(parents=True)
    (directory / "result.json").write_text("{}", encoding="utf-8")
    os.utime(directory, (now - age, now - age))
    return directory


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def collected():
    logger = logging.getLogger("dobby-test-no-repo")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _Collect()
    logger.addHandler(handler)
    yield logger, handler.records
    logger.removeHandler(handler)


def test_a_failing_background_sweep_only_logs(monkeypatch: pytest.MonkeyPatch, collected) -> None:
    logger, records = collected

    def explode(_base: Path, **_kwargs: object) -> None:
        raise RuntimeError("records boom")

    monkeypatch.setattr(no_repo_runs, "sweep", explode)

    thread = no_repo_runs.sweep_in_background(logger=logger)
    thread.join(timeout=30)

    assert thread.daemon and not thread.is_alive()
    assert any(entry.exc_info and "records boom" in str(entry.exc_info[1]) for entry in records)


def test_the_startup_sweep_removes_old_records_and_logs_its_own_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collected
) -> None:
    logger, records = collected
    base = tmp_path / "base"
    old = _record(base, "old", 2 * NO_REPO_RECORD_TTL_SECONDS, now=time.time())

    ownership.start_startup_sweep(base, logger=logger).join(timeout=30)
    assert not os.path.lexists(old)

    def explode(_base: Path, **_kwargs: object) -> None:
        raise RuntimeError("records boom")

    monkeypatch.setattr(no_repo_runs, "sweep", explode)
    ownership.start_startup_sweep(base, logger=logger).join(timeout=30)
    assert any(entry.exc_info and "records boom" in str(entry.exc_info[1]) for entry in records)


# ------------------------------------------------------------------ the real stdio server
