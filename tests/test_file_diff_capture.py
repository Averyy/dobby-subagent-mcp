"""File-diff reconstruction.

`file_diffs` is caller-visible output and the only record of what a mutating
run changed. The capture helpers and the merge in `_file_diffs_for_run` had no
boundary tests, so the size cap, the binary and symlink guards, the
deleted-vs-unreadable distinction, and the worker-fills-gaps rule were all
unpinned.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp import repo_state as repo_state_module
from dobby_subagent_mcp.models import ToolName
from dobby_subagent_mcp.repo_state import (
    _file_diffs_for_run,
)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def _budgeted_diffs(
    tmp_path: Path, monkeypatch, *, budget: float, step: float, dirty: dict[str, str | None] | None = None
):
    """Run diff capture for f0..f4 with a clock that advances ``step`` per git show."""

    repo = _repo(tmp_path)
    files = [f"f{index}.txt" for index in range(5)]
    for name in files:
        (repo / name).write_text("new\n", encoding="utf-8")
    now = [0.0]
    calls: list[tuple[str, float]] = []

    def fake_show(repo_root, head, relative_path, *, timeout):  # type: ignore[no-untyped-def]
        calls.append((relative_path, timeout))
        now[0] += step
        return ("old\n", False)

    monkeypatch.setattr(repo_state_module, "_git_show_head_contents", fake_show)
    warnings: list[str] = []
    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD,
        repo_root=repo,
        files_changed=files,
        baseline_head="abc123",
        baseline_dirty_contents=dirty or {},
        worker_result=None,
        warnings=warnings,
        budget_seconds=budget,
        clock=lambda: now[0],
    )
    return diffs, calls, warnings


def test_files_past_the_budget_get_no_diff_even_without_git(tmp_path: Path, monkeypatch) -> None:
    dirty = {"f3.txt": "was dirty\n", "f4.txt": "was dirty\n"}
    diffs, calls, warnings = _budgeted_diffs(tmp_path, monkeypatch, budget=30.0, step=30.0, dirty=dirty)
    assert [name for name, _timeout in calls] == ["f0.txt"]
    assert [Path(diff.path).name for diff in diffs] == ["f0.txt"]
    assert "4 changed files" in warnings[0]


# ------------------------------------------------------- snapshot fingerprints
def _opened_paths(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    real_open = repo_state_module.os.open

    def record(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(repo_state_module.os, "open", record)
    return opened


def test_a_fifo_is_fingerprinted_by_type_and_metadata_without_being_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    directory = tmp_path / "dir"
    directory.mkdir()
    os.mkfifo(directory / "nested-pipe")
    opened = _opened_paths(monkeypatch)

    first = call_unless_blocked(lambda: repo_state_module._path_fingerprint(fifo), fifo)
    in_directory = call_unless_blocked(lambda: repo_state_module._path_fingerprint(directory), directory / "nested-pipe")

    assert opened == []
    assert isinstance(first, str) and isinstance(in_directory, str)
    os.chmod(fifo, 0o600)
    assert repo_state_module._path_fingerprint(fifo) != first
