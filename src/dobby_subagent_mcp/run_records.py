"""Removing old run directories, ``<repo>/.dobby/runs/<task id>/``.

Every repository run's end sweeps the runs of its own repository, in the
background, so a repository Dobby is used in never collects logs for ever. A
directory goes ``RUN_RECORD_TTL_SECONDS`` after the last write into it, unless
its run's private runtime exists (it is live, or its server died and the
startup sweep has yet to mark it) or its isolated build's worktree does, whose
changes may still be waiting for a review. Worktrees are never touched, nor is
anything in ``runs`` that is not a directory named as Dobby names one.

The repository's files are not Dobby's own, so every directory is opened, and
every entry removed, without following a link.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import threading
import time
from collections.abc import Callable
from pathlib import Path

# ``paths.private_runtime_base`` is always looked up on the module, so that a
# test that redirects it redirects this too.
from dobby_subagent_mcp import paths
from dobby_subagent_mcp.fsutil import open_tree_directory
from dobby_subagent_mcp.logging_utils import get_logger
from dobby_subagent_mcp.models import RUN_RECORD_TTL_SECONDS, WORKTREES_DIRNAME


_LOGGER = get_logger("run-records")
# ``uuid4().hex``: stricter than ``paths.is_task_id``, which a user's own directory could match.
_RUN_NAME = re.compile(r"[0-9a-f]{32}")


def sweep(
    runs: Path,
    *,
    clock: Callable[[], float] = time.time,
    logger: logging.Logger | None = None,
) -> list[Path]:
    """Remove the old run directories in ``runs``, a repository's ``.dobby/runs``; what was removed."""
    log = logger or _LOGGER
    base = paths.private_runtime_base()
    removed: list[Path] = []
    try:
        dobby_fd = open_tree_directory(runs.parent)
        try:
            runs_fd = open_tree_directory(runs.name, dir_fd=dobby_fd)
        finally:
            os.close(dobby_fd)
    except OSError:
        return removed
    try:
        for name in sorted(os.listdir(runs_fd)):
            if _RUN_NAME.fullmatch(name) is None:
                continue
            try:
                metadata = os.lstat(name, dir_fd=runs_fd)
            except OSError:
                continue
            if not stat.S_ISDIR(metadata.st_mode) or clock() - metadata.st_mtime < RUN_RECORD_TTL_SECONDS:
                continue
            if os.path.lexists(base / name) or os.path.lexists(runs.parent / WORKTREES_DIRNAME / name):
                continue
            failure = _remove(name, runs_fd)
            if failure is not None:
                log.warning("Could not fully remove the old run directory %s: %s", runs / name, failure)
            else:
                removed.append(runs / name)
    finally:
        os.close(runs_fd)
    if removed:
        log.info("Removed %d old run directories from %s", len(removed), runs)
    return removed


def _remove(name: str, runs_fd: int) -> OSError | None:
    """Remove a run directory without following any link; the first failure, or None."""
    failures: list[OSError] = []

    def collect(_function, _path, exc: OSError) -> None:  # type: ignore[no-untyped-def]
        # Another server's sweep may be removing the same one.
        if not isinstance(exc, FileNotFoundError):
            failures.append(exc)

    shutil.rmtree(name, dir_fd=runs_fd, onexc=collect)
    return failures[0] if failures else None


def sweep_in_background(runs: Path) -> None:
    """``sweep`` in a daemon thread nothing waits for, logging any failure.

    An await at the end of a run would let a cancel arriving then record a
    finished run as cancelled.
    """

    def run() -> None:
        try:
            sweep(runs)
        except Exception:
            _LOGGER.exception("The sweep of old run directories in %s failed", runs)

    threading.Thread(target=run, name="dobby-run-records-sweep", daemon=True).start()
