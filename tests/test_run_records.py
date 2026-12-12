"""Old run directories in ``.dobby/runs`` are removed; everything else there, and around it, stays."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import run_records
from dobby_subagent_mcp.models import RUN_RECORD_TTL_SECONDS

NOW = 2_000_000_000.0


def _entry(runs: Path, *, name: str | None = None, age: float = 2 * RUN_RECORD_TTL_SECONDS) -> Path:
    directory = runs / (name or uuid.uuid4().hex)
    directory.mkdir(parents=True)
    (directory / "result.json").write_text("{}", encoding="utf-8")
    os.utime(directory, (NOW - age, NOW - age))
    return directory


def test_only_old_finished_runs_without_a_worktree_are_removed(tmp_path: Path) -> None:
    runs = tmp_path / "repo" / ".dobby" / "runs"
    old = _entry(runs)
    recent = _entry(runs, age=RUN_RECORD_TTL_SECONDS - 60)
    not_a_run = _entry(runs, name="my-notes")
    # Its private runtime exists: the run is live, or its server died and the startup sweep has yet to finish it.
    live = _entry(runs)
    (paths_module.private_runtime_base() / live.name).mkdir(parents=True)
    # An isolated build whose changes nobody has taken or thrown away yet.
    unreviewed = _entry(runs)
    worktree = runs.parent / "worktrees" / unreviewed.name
    worktree.mkdir(parents=True)

    assert run_records.sweep(runs, clock=lambda: NOW) == [old]

    assert sorted(runs.iterdir()) == sorted([recent, not_a_run, live, unreviewed])
    assert worktree.is_dir()


def test_the_sweep_never_follows_a_link(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere" / "runs"
    kept = _entry(elsewhere)
    linked = tmp_path / "linked" / ".dobby"
    linked.parent.mkdir()
    linked.symlink_to(elsewhere.parent, target_is_directory=True)
    runs = tmp_path / "repo" / ".dobby" / "runs"
    runs.mkdir(parents=True)
    (runs / uuid.uuid4().hex).symlink_to(kept, target_is_directory=True)

    far_future = NOW + 100 * RUN_RECORD_TTL_SECONDS
    assert run_records.sweep(linked / "runs", clock=lambda: far_future) == []
    assert run_records.sweep(runs, clock=lambda: far_future) == []

    assert (kept / "result.json").is_file()
