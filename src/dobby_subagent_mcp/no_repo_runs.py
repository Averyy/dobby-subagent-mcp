"""Runs with ``repo_root="no-repo"``: read-only tools on files that are in no repository.

There is no repository to hold anything, so such a run is split as an isolated
build is. Its caller root is the string ``"no-repo"``, which lookups,
``request.json``, every response and a kept session carry. Its worker works in
an empty private directory, ``<private runtime base>/<task id>/workspace``,
removed with the runtime. Its records, the artifacts a repository run keeps in
``.dobby/runs/<task id>/``, are in::

    <private runtime base>/.no-repo-runs/<task id>/   mode 0700

Nothing is ever created or changed in a folder the caller names, and nothing
but run artifacts goes into the records tree: a server from before no-repo
runs deletes a directory of the base whose ``.lock`` it can take, so there is
no lock or owner file anywhere in it. A record is live while the run's private
runtime exists, which the sweep checks instead. It is removed
``NO_REPO_RECORD_TTL_SECONDS`` after the last write into it.
"""

from __future__ import annotations

import logging
import os
import stat
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path

# ``paths.private_runtime_base`` is always looked up on the module, so that a
# test that redirects it redirects this too.
from dobby_subagent_mcp import ownership, paths
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import open_tree_directory
from dobby_subagent_mcp.logging_utils import get_logger
from dobby_subagent_mcp.models import NO_REPO_RECORD_TTL_SECONDS, NO_REPO_RUNS_DIRNAME, RunArtifacts
from dobby_subagent_mcp.retained_sessions import _open_owned_directory


_LOGGER = get_logger("no-repo")


def resolve_named_paths(files: Sequence[str], extra_roots: Sequence[str]) -> tuple[list[Path], list[Path]]:
    """``(files, extra_roots)`` of a no-repo request, resolved; creates nothing.

    Each must be absolute and exist: a file a regular file, so that no grant
    covers a whole folder by accident and no FIFO or device is ever opened,
    and an extra root a directory. None may hold, or lie inside, the private
    runtime base: Dobby writes the run's records and runtime there, and a read
    grant over it would cover other runs' copied credentials.
    """
    named_files = [_resolve_named(item, "files", directory=False) for item in files]
    named_roots = [_resolve_named(item, "extra_roots", directory=True) for item in extra_roots]
    return list(dict.fromkeys(named_files)), list(dict.fromkeys(named_roots))


def _resolve_named(item: str, parameter: str, *, directory: bool) -> Path:
    try:
        candidate = Path(item).expanduser()
        resolved = candidate.resolve(strict=True) if candidate.is_absolute() else None
        mode = resolved.stat().st_mode if resolved is not None else 0
    except FileNotFoundError:
        raise paths.PathResolutionError(f"{parameter} path does not exist: {item}") from None
    except (OSError, ValueError, RuntimeError) as exc:
        # A NUL character, a symlink loop (RuntimeError on Python 3.12) or a
        # folder the server may not read.
        raise paths.PathResolutionError(f"{parameter} path cannot be used: {item!r}: {exc}") from None
    if resolved is None:
        raise paths.PathResolutionError(f'files and extra_roots must be absolute with repo_root="no-repo": {item}')
    if directory:
        if not stat.S_ISDIR(mode):
            raise paths.PathResolutionError(f"Extra root is not a directory: {resolved}")
    elif stat.S_ISDIR(mode):
        raise paths.PathResolutionError(f"files names a directory: {resolved}. Name a folder in extra_roots.")
    elif not stat.S_ISREG(mode):
        raise paths.PathResolutionError(f"files must name regular files: {resolved}")
    base = paths.private_base_overlapping(resolved)
    if base is not None:
        raise paths.PathResolutionError(
            f"{resolved} holds, or lies inside, {base}, where Dobby keeps its private runtimes, kept sessions and "
            "run records; name something else."
        )
    return resolved


def work_dir(task_id: str) -> Path:
    """The empty private directory a no-repo run's worker works in, inside its private runtime."""
    return paths.private_runtime_base() / task_id / ownership.WORKSPACE_DIRNAME


def create_record() -> RunArtifacts:
    """A new record directory for a no-repo run, mode 0700, under the private runtime base; never adopted.

    Every directory is opened without following a link and must be the
    user's. Raises ``PathResolutionError``, which the caller sees.
    """
    base = paths.private_runtime_base()
    if paths.is_inside_temp(base):
        # As for a private runtime: before anything is created there.
        raise paths.PathResolutionError(
            f"Private runtime base {base} is inside a system temp directory, which agy's sandbox can read and write"
        )
    task_id = uuid.uuid4().hex
    record = base / NO_REPO_RUNS_DIRNAME / task_id
    try:
        base_fd = paths._open_private_runtime_base(base)
        try:
            with suppress(FileExistsError):
                os.mkdir(NO_REPO_RUNS_DIRNAME, 0o700, dir_fd=base_fd)
            records_fd = _open_owned_directory(NO_REPO_RUNS_DIRNAME, dir_fd=base_fd)
        finally:
            os.close(base_fd)
        try:
            os.fchmod(records_fd, 0o700)
            os.mkdir(task_id, 0o700, dir_fd=records_fd)
            # mkdir's mode is filtered through the umask; set it outright.
            os.chmod(task_id, 0o700, dir_fd=records_fd)
            metadata = os.lstat(task_id, dir_fd=records_fd)
        finally:
            os.close(records_fd)
    except (OSError, RunnerError) as exc:
        raise paths.PathResolutionError(f"Could not create the run record {record}: {exc}") from exc
    return paths.run_artifacts_in(record, identity=(metadata.st_dev, metadata.st_ino))


def sweep(
    base: Path,
    *,
    clock: Callable[[], float] = time.time,
    logger: logging.Logger | None = None,
) -> list[Path]:
    """Remove the no-repo run records under ``base`` that are old and no longer live; what was removed.

    A record is live while its run's private runtime, ``<base>/<task id>``,
    exists: it runs in some server, or its server died and the runtime sweep
    has yet to mark and remove it. Only real directories named as task ids are
    touched, and nothing is followed.
    """
    log = logger or _LOGGER
    removed: list[Path] = []
    try:
        base_fd = open_tree_directory(base)
        try:
            records_fd = open_tree_directory(NO_REPO_RUNS_DIRNAME, dir_fd=base_fd)
        finally:
            os.close(base_fd)
    except OSError:
        return removed
    try:
        for name in sorted(os.listdir(records_fd)):
            if not paths.is_task_id(name):
                continue
            try:
                metadata = os.lstat(name, dir_fd=records_fd)
            except OSError:
                continue
            if not stat.S_ISDIR(metadata.st_mode) or clock() - metadata.st_mtime < NO_REPO_RECORD_TTL_SECONDS:
                continue
            if os.path.lexists(base / name):
                continue
            record = base / NO_REPO_RUNS_DIRNAME / name
            failure = ownership._remove_tree(record)
            if failure is not None:
                log.warning("Could not fully remove the old run record %s: %s", record, failure)
            else:
                removed.append(record)
                log.info("Removed the old run record %s", record)
    finally:
        os.close(records_fd)
    return removed


def sweep_in_background(*, logger: logging.Logger | None = None) -> threading.Thread:
    """``sweep`` the private runtime base in a daemon thread, logging rather than raising any failure.

    For the end of a no-repo run, on the event loop: removing old records
    takes as long as their logs are big. Nothing waits for the thread, so
    neither the run's response nor a cancel does. An await there would also
    let a cancel_run arriving then record a finished run as cancelled. The
    base is looked up by the caller's thread.
    """
    log = logger or _LOGGER
    base = paths.private_runtime_base()

    def run() -> None:
        try:
            sweep(base, logger=log)
        except Exception:
            log.exception("The sweep of no-repo run records failed")

    thread = threading.Thread(target=run, name="dobby-no-repo-sweep", daemon=True)
    thread.start()
    return thread
