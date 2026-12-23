"""Who owns a private runtime, how it is removed, and the startup sweep for orphans.

Every run's private runtime (``<base>/<task id>``) holds ``.lock``, created
right after the directory with ``O_EXCL`` and kept under an exclusive
``flock`` for the whole run, and ``owner.json`` naming the run, its run
directory, the server pid and, once started, the worker's pid and process
group. The lock dies with the server, however it dies, so a runtime whose
lock can be taken has no live owner.

A server sweeps the base on startup, in a thread. An orphan's processes are
found by their environment (see ``leftovers``), asked to exit and killed after
a grace. That comes first: a worker that outlived its server still shows which
commands are its own, and gets to stop them. Whatever is left of its group is
then killed, only when a live member's command line names the run's own runtime
or run directory, which a reused pid cannot. What a Claude run left in the
user's Claude config is removed by its session id, which is the task id's
UUID. Then the keychain link is unlinked, the tree is removed without
following links, and a placeholder ``result.json`` becomes a final cancelled
result, but only in a directory shaped like the run's own run directory. A runtime without a lock file is never deleted: it is
skipped while young and only reported when old. One with a lock but no
``owner.json`` yet is skipped while young, without taking the lock, because
its claim may still be in progress.

A no-repo run's records are in ``<base>/.no-repo-runs`` rather than in a
repository (see ``no_repo_runs``); the sweep marks an orphan's placeholder
there the same way.

``hold_workspace`` puts an ended Gemini run's ``<base>/<task id>/workspace``
back for the follow-ups of its conversation, with a ``.lock`` they share and
no ``owner.json``: the last to release it removes it, and the same sweep
removes one that nobody holds any more.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import shutil
import signal
import stat
import subprocess
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from dobby_subagent_mcp import claude_cli
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import open_tree_directory, read_regular_file
from dobby_subagent_mcp.leftovers import stop_leftovers
from dobby_subagent_mcp.logging_utils import get_logger
from dobby_subagent_mcp.models import (
    CLAUDE_SESSIONS_DIRNAME,
    DEEPSEEK_SESSIONS_DIRNAME,
    DOBBY_DIRNAME,
    GEMINI_SESSIONS_DIRNAME,
    NO_REPO_RUNS_DIRNAME,
    NO_REPO_SESSIONS_DIRNAME,
    RETAINED_SESSIONS_DIRNAME,
    RUNS_DIRNAME,
)


LOCK_FILENAME = ".lock"
OWNER_FILENAME = "owner.json"
# agy's working directory in a Gemini run's private runtime.
WORKSPACE_DIRNAME = "workspace"
# How long a follow-up waits for the workspace while someone makes or removes it.
WORKSPACE_LOCK_WAIT_SECONDS = 5.0
_WORKSPACE_LOCK_INTERVAL_SECONDS = 0.05
# The clock and the pause between those attempts, replaceable in tests.
_monotonic = time.monotonic
_sleep = time.sleep
# A runtime directory exists for a moment before its lock does, and its lock
# for a moment before it is held and owner.json written.
LOCKLESS_GRACE_SECONDS = 120.0
INTERRUPTED_SUMMARY = (
    "Interrupted: the Dobby server that owned this run exited without cleaning up; "
    "cleaned up on a later start."
)
_KEYCHAINS = ("home", "Library", "Keychains")
_OWNER_MAX_BYTES = 64 * 1024
_RESULT_MAX_BYTES = 1024 * 1024
_PS_TIMEOUT_SECONDS = 10.0
_LOGGER = get_logger("ownership")


@dataclass
class _Claim:
    fd: int
    record: dict


# Runtimes this process owns: root -> its held lock and owner record.
_claims: dict[Path, _Claim] = {}
_claims_lock = threading.Lock()


def claim_runtime(root_fd: int, root: Path, *, task_id: str, run_dir: Path | None) -> None:
    """Create ``.lock`` in the new runtime, hold it exclusively, and write ``owner.json``.

    ``root_fd`` is the runtime directory itself, opened without following a
    link. The lock file is never adopted or followed.
    """
    fd = os.open(
        LOCK_FILENAME,
        os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=root_fd,
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # owner.json only once the lock is held: the sweep leaves a young
        # runtime without one alone, which covers the moment between creating
        # the lock and taking it.
        record = {
            "task_id": task_id,
            "run_dir": str(run_dir) if run_dir is not None else None,
            "server_pid": os.getpid(),
            "worker_pid": None,
            "worker_pgid": None,
            "started_at": time.time(),
        }
        _write_owner(root, record)
    except BaseException:
        os.close(fd)
        raise
    with _claims_lock:
        _claims[root] = _Claim(fd, record)


def holds_runtime(root: Path) -> bool:
    """Whether this process holds the lock of ``root``."""
    with _claims_lock:
        return root in _claims


def record_worker(root: Path | None, pid: int, pgid: int) -> None:
    """Add the worker's pid and process group to ``owner.json``, for a later sweep.

    A no-op for a runtime this process has not claimed (or none at all).
    """
    with _claims_lock:
        claim = _claims.get(root)
        if claim is None:
            return
        claim.record.update(worker_pid=pid, worker_pgid=pgid)
        record = dict(claim.record)
    try:
        _write_owner(root, record)
    except OSError as exc:
        _LOGGER.warning("Could not record the worker in %s: %s", root / OWNER_FILENAME, exc)


def runtime_is_held(root: Path) -> bool:
    """Whether the lock of the private runtime ``root`` is held: a live server is still running its run.

    Only a claimed runtime is probed: ``owner.json`` is written once the lock
    is held, so a claim in progress never meets this. A shared lock is taken
    for an instant; nothing is created, changed or followed.
    """
    if not os.path.lexists(root / OWNER_FILENAME):
        return False
    try:
        fd = os.open(root / LOCK_FILENAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        return not _flock_now(fd, fcntl.LOCK_SH)
    except OSError:
        return False
    finally:
        os.close(fd)


def release_runtime(root: Path) -> None:
    """Give up the lock of ``root``; a no-op when this process does not hold it."""
    with _claims_lock:
        claim = _claims.pop(root, None)
    if claim is not None:
        os.close(claim.fd)


def _write_owner(root: Path, record: dict) -> None:
    from dobby_subagent_mcp.paths import write_json

    write_json(root / OWNER_FILENAME, record)


def unlink_keychain_link(root: Path) -> None:
    """Unlink ``home/Library/Keychains`` when it is a symlink; never follows it."""
    link = root.joinpath(*_KEYCHAINS)
    try:
        if stat.S_ISLNK(os.lstat(link).st_mode):
            os.unlink(link)
    except FileNotFoundError:
        pass


def remove_private_runtime(root: Path) -> OSError | None:
    """Remove a private runtime without following any link; the first failure, or None.

    The keychain link goes first. ``.lock`` is removed last, and kept when
    anything else could not be removed, so a later sweep still recognises an
    orphan and retries. A runtime that became a symlink is unlinked, never
    followed. This process's own lock on ``root`` is released either way.
    """
    try:
        return _remove_tree(root)
    finally:
        release_runtime(root)


def cleanup_private_runtime(path: Path, logger: logging.Logger | None = None) -> str | None:
    """Remove a run's private runtime (any provider's); the issue to report when that failed.

    The runtime holds copied credentials and session data, so a failure here
    fails the run.
    """
    failure = remove_private_runtime(path)
    if failure is None:
        return None
    issue = (
        "Failed to delete private runtime containing copied credentials and session data at "
        f"{path}: {failure}"
    )
    if logger is not None:
        logger.warning(issue)
    return issue


def cleanup_scratch_root(path: Path, logger: logging.Logger | None = None) -> str | None:
    """Remove the worker's TMPDIR and cache tree; the issue to report when that failed.

    Separate from ``cleanup_private_runtime`` because the consequences differ:
    this tree holds only scratch data, so failing to delete it is reported and
    the result still stands.
    """
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        issue = f"Failed to delete the child runtime scratch directory at {path}: {exc}"
        if logger is not None:
            logger.warning(issue)
        return issue
    return None


def _remove_tree(root: Path) -> OSError | None:
    try:
        metadata = os.lstat(root)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return exc
    failures: list[OSError] = []
    try:
        if not stat.S_ISDIR(metadata.st_mode):
            os.unlink(root)
            return None
        unlink_keychain_link(root)
        with os.scandir(root) as entries:
            children = [entry for entry in entries if entry.name != LOCK_FILENAME]
        for entry in children:
            _remove_entry(Path(entry.path), failures)
        if failures:
            return failures[0]
        _unlink_quietly(root / LOCK_FILENAME)
        os.rmdir(root)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return exc
    return None


def _remove_entry(path: Path, failures: list[OSError]) -> None:
    def collect(_function, _path, exc: OSError) -> None:  # type: ignore[no-untyped-def]
        if not isinstance(exc, FileNotFoundError):
            failures.append(exc)

    try:
        is_directory = stat.S_ISDIR(os.lstat(path).st_mode)
    except FileNotFoundError:
        return
    if is_directory:
        # rmtree never follows a symlink it meets inside the tree.
        shutil.rmtree(path, onexc=collect)
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        failures.append(exc)


def _unlink_quietly(path: Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


# -------------------------------------------------- a conversation's workspace


class HeldWorkspace(NamedTuple):
    # ``<base>/<task id>``, holding the lock and the workspace.
    root: Path
    # The lock file, held shared.
    fd: int


def hold_workspace(base: Path, task_id: str) -> HeldWorkspace:
    """Put back an ended run's ``<base>/<task_id>/workspace`` and share it until ``release_workspace``.

    agy keeps running a resumed conversation's commands in the workspace of
    the run that started it, which was removed with that run's private
    runtime. Whoever takes the directory alone empties it first; the others
    join it as it is, and none of their workers may write it. Raises
    ``RunnerError`` when it cannot be had: it stays in use for the wait, the
    run's runtime was never removed, or it is not a directory of ours.
    """
    root = base / task_id
    try:
        return HeldWorkspace(root, _wait_to_hold(base, task_id))
    except (OSError, RunnerError) as exc:
        raise RunnerError(
            f"Dobby could not put back {root / WORKSPACE_DIRNAME}, where agy runs the continued "
            f"conversation's commands: {exc}"
        ) from None


def _wait_to_hold(base: Path, task_id: str) -> int:
    """The shared lock of ``<base>/<task_id>``, trying until ``WORKSPACE_LOCK_WAIT_SECONDS`` are spent."""
    from dobby_subagent_mcp.paths import _open_private_runtime_base, is_task_id

    if not is_task_id(task_id):
        # Whoever holds a directory alone empties it: only ever a run's.
        raise RunnerError(f"{task_id!r} is not a run's task id")
    root = base / task_id
    deadline = _monotonic() + WORKSPACE_LOCK_WAIT_SECONDS
    base_fd = _open_private_runtime_base(base)
    try:
        while True:
            fd = _try_hold(base_fd, root)
            if fd is not None:
                return fd
            remaining = deadline - _monotonic()
            if remaining <= 0:
                raise RunnerError(f"{root} stayed in use or without a lock; try again")
            _sleep(min(_WORKSPACE_LOCK_INTERVAL_SECONDS, remaining))
    finally:
        os.close(base_fd)


def _try_hold(base_fd: int, root: Path) -> int | None:
    """One attempt of ``hold_workspace``: the shared lock's descriptor, or None to try again."""
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        os.mkdir(root.name, 0o700, dir_fd=base_fd)
        # Only whoever made the directory makes its lock: one found without
        # a lock is being made, or removed.
        flags |= os.O_CREAT | os.O_EXCL
    except FileExistsError:
        pass
    try:
        root_fd = open_tree_directory(root.name, dir_fd=base_fd)
    except FileNotFoundError:
        return None
    try:
        try:
            lock_fd = os.open(LOCK_FILENAME, flags, 0o600, dir_fd=root_fd)
        except FileNotFoundError:
            return None
        held = False
        try:
            held = _share_workspace(root, root_fd, lock_fd)
        finally:
            if not held:
                os.close(lock_fd)
        return lock_fd if held else None
    finally:
        os.close(root_fd)


def _share_workspace(root: Path, root_fd: int, lock_fd: int) -> bool:
    """Take the lock and make the workspace ready; True once it is held shared."""
    alone = _flock_now(lock_fd, fcntl.LOCK_EX)
    if not alone and not _flock_now(lock_fd, fcntl.LOCK_SH):
        return False
    if not _still_linked(root_fd, lock_fd):
        # Removed between our open and our lock.
        return False
    if os.path.lexists(root / OWNER_FILENAME):
        # A run's runtime, not ours to empty or to share.
        raise RunnerError(
            f"{root} is still that run's private runtime, which Dobby could not remove; "
            "the next server start removes it"
        )
    if alone:
        os.fchmod(root_fd, 0o700)
        _empty(root)
    with suppress(FileExistsError):
        os.mkdir(WORKSPACE_DIRNAME, 0o700, dir_fd=root_fd)
    if not stat.S_ISDIR(os.lstat(WORKSPACE_DIRNAME, dir_fd=root_fd).st_mode):
        raise RunnerError(f"{root / WORKSPACE_DIRNAME} is not a directory")
    if not alone:
        return True
    # Down to a shared lock. Changing it releases it first, so a sweep can
    # take it in between and remove everything.
    return _flock_now(lock_fd, fcntl.LOCK_SH) and _still_linked(root_fd, lock_fd)


def _flock_now(fd: int, operation: int) -> bool:
    """``flock`` without waiting; False when someone else's lock is in the way."""
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise
        return False
    return True


def _still_linked(root_fd: int, lock_fd: int) -> bool:
    """Whether the locked file is still the directory's lock."""
    try:
        linked = os.stat(LOCK_FILENAME, dir_fd=root_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return os.path.samestat(linked, os.fstat(lock_fd))


def _empty(root: Path) -> None:
    """Remove everything in ``root`` but its lock, without following anything."""
    with os.scandir(root) as entries:
        names = [entry.name for entry in entries if entry.name != LOCK_FILENAME]
    failures: list[OSError] = []
    for name in names:
        _remove_entry(root / name, failures)
    if failures:
        raise failures[0]


def release_workspace(held: HeldWorkspace, logger: logging.Logger | None = None) -> None:
    """Give up a held workspace, removing it when no one else holds it.

    A directory that cannot be removed holds nothing of a run's, so it is
    only logged: the next follow-up empties it, or a startup sweep removes it.
    """
    log = logger or _LOGGER
    try:
        if _flock_now(held.fd, fcntl.LOCK_EX):
            failure = _remove_tree(held.root)
            if failure is not None:
                log.warning("Could not remove the conversation workspace %s: %s", held.root, failure)
    except OSError as exc:
        log.warning("Could not remove the conversation workspace %s: %s", held.root, exc)
    finally:
        os.close(held.fd)


# ------------------------------------------------------------------- the sweep


@dataclass
class SweepReport:
    removed: list[Path] = field(default_factory=list)
    marked: list[Path] = field(default_factory=list)
    killed_groups: list[int] = field(default_factory=list)
    locked: list[Path] = field(default_factory=list)
    young: list[Path] = field(default_factory=list)
    # Things left in place that a person may want to look at.
    left: list[str] = field(default_factory=list)


def sweep_private_runtimes(
    base: Path,
    *,
    clock=time.time,  # type: ignore[no-untyped-def]
    logger: logging.Logger | None = None,
) -> SweepReport:
    """Clean up the runtimes under ``base`` whose owning server is gone."""
    log = logger or _LOGGER
    report = SweepReport()
    try:
        if not stat.S_ISDIR(os.lstat(base).st_mode):
            return report
        with os.scandir(base) as entries:
            # The kept sessions have their own locks and expiry, and their own
            # sweep (``retained_sessions.sweep``); no-repo runs' records have
            # theirs (``no_repo_runs.sweep``). None of these is a runtime.
            kept = (
                RETAINED_SESSIONS_DIRNAME,
                GEMINI_SESSIONS_DIRNAME,
                DEEPSEEK_SESSIONS_DIRNAME,
                CLAUDE_SESSIONS_DIRNAME,
                NO_REPO_SESSIONS_DIRNAME,
                NO_REPO_RUNS_DIRNAME,
            )
            names = sorted(entry.name for entry in entries if entry.name not in kept)
    except OSError:
        return report
    for name in names:
        _sweep_entry(base / name, report, clock=clock, logger=log)
    return report


def _sweep_entry(root: Path, report: SweepReport, *, clock, logger: logging.Logger) -> None:  # type: ignore[no-untyped-def]
    try:
        metadata = os.lstat(root)
    except OSError:
        return
    if not stat.S_ISDIR(metadata.st_mode):
        return
    try:
        fd = os.open(root / LOCK_FILENAME, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        if not os.path.lexists(root):
            return
        if clock() - metadata.st_mtime < LOCKLESS_GRACE_SECONDS:
            report.young.append(root)
            return
        _leave(report, logger, f"Private runtime {root} has no ownership lock; left in place for inspection")
        return
    except OSError as exc:
        _leave(report, logger, f"Private runtime {root} has an unusable ownership lock ({exc}); left in place")
        return
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            _leave(report, logger, f"Private runtime {root} has an ownership lock that is not a file; left in place")
            return
        if not os.path.lexists(root / OWNER_FILENAME) and clock() - metadata.st_mtime < LOCKLESS_GRACE_SECONDS:
            # A claim in progress: its lock exists but may not be held yet,
            # and taking it now would make the claim fail or delete the new
            # runtime. owner.json is written only once the lock is held, so a
            # runtime that has one is past that point. Not locked here at all.
            report.young.append(root)
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                report.locked.append(root)
                return
            _leave(report, logger, f"Could not lock private runtime {root} ({exc}); left in place")
            return
        _clean_orphan(root, report, logger)
    finally:
        os.close(fd)


def _clean_orphan(root: Path, report: SweepReport, logger: logging.Logger) -> None:
    if not os.path.lexists(root):
        # Another sweeper finished it between our open and our lock.
        return
    owner = _read_owner(root)
    run_dir = _owner_run_dir(owner, root)
    if owner.get("worker_pid") is not None:
        leftovers = stop_leftovers(root)
        if leftovers is not None:
            logger.warning("%s: %s", root, leftovers)
    _kill_proven_group(owner, root, run_dir, report, logger)
    unlink_keychain_link(root)
    # Before the removal: until the tree (its lock last) is gone, a sweeper
    # that dies here leaves an orphan the next sweep finishes.
    with suppress(ValueError, OSError):
        claude_cli.remove_run_traces(claude_cli.run_session_id(root.name))
    if run_dir is not None and _mark_interrupted(run_dir):
        report.marked.append(run_dir / "result.json")
    failure = _remove_tree(root)
    if failure is not None:
        _leave(report, logger, f"Could not fully remove orphaned private runtime {root}: {failure}")
    else:
        report.removed.append(root)
        logger.info("Removed the orphaned private runtime %s", root)


def _leave(report: SweepReport, logger: logging.Logger, message: str) -> None:
    report.left.append(message)
    logger.warning(message)


def _read_owner(root: Path) -> dict:
    read = read_regular_file(root / OWNER_FILENAME, max_bytes=_OWNER_MAX_BYTES)
    if read.data is None:
        return {}
    try:
        payload = json.loads(read.data)
    except (ValueError, RecursionError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _owner_run_dir(owner: dict, root: Path) -> Path | None:
    """The run directory named by the owner, only when it is the run's own one.

    ``owner.json`` is not trusted to name just any directory: the sweep
    writes ``result.json`` into the one it names, so it must have the shape
    of this run's run directory, ``<repo>/.dobby/runs/<task id>``, or for a
    no-repo run ``.no-repo-runs/<task id>`` in the runtime's own base,
    spelled without ``.`` or ``..``.
    """
    value = owner.get("run_dir")
    if not isinstance(value, str) or not os.path.isabs(value) or os.path.normpath(value) != value:
        return None
    run_dir = Path(value)
    if run_dir.name != root.name or owner.get("task_id") != root.name:
        return None
    if run_dir.parent.name == NO_REPO_RUNS_DIRNAME and run_dir.parent.parent == root.parent:
        return run_dir
    if run_dir.parent.name != RUNS_DIRNAME or run_dir.parent.parent.name != DOBBY_DIRNAME:
        return None
    return run_dir


def command_proves_run(command: str, root: Path, run_dir: Path | None) -> bool:
    """Whether a process's command line names this run's runtime or run directory.

    Gemini's ``--settings <runtime>/settings.json`` and Codex's
    ``--output-last-message <run dir>/last_message.txt`` both do, as does any
    descendant handed a path inside them. Task ids are unique, so an
    unrelated process that reused the pid never does.
    """
    markers = [f"{root}{os.sep}"]
    if run_dir is not None:
        markers.append(f"{run_dir}{os.sep}")
    return any(marker in command for marker in markers)


def process_table() -> list[tuple[int, int, str]] | None:
    """Every process as ``(pid, pgid, command line)``; None when ``ps`` fails."""
    try:
        listing = subprocess.run(
            ["ps", "-ww", "-A", "-o", "pid=,pgid=,command="],
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=_PS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if listing.returncode != 0:
        # Its output is partial at best: an empty listing would read as
        # "the group already exited" and skip the kill without a word.
        return None
    rows: list[tuple[int, int, str]] = []
    for line in listing.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid, pgid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        rows.append((pid, pgid, parts[2] if len(parts) == 3 else ""))
    return rows


def _kill_proven_group(
    owner: dict, root: Path, run_dir: Path | None, report: SweepReport, logger: logging.Logger
) -> None:
    pgid = owner.get("worker_pgid")
    if not isinstance(pgid, int) or pgid <= 1 or pgid == os.getpgrp():
        return
    table = process_table()
    if table is None:
        _leave(report, logger, f"Could not list processes to check worker group {pgid} of {root}; not killed")
        return
    members = [command for _pid, group, command in table if group == pgid]
    if not members:
        return
    if not any(command_proves_run(command, root, run_dir) for command in members):
        _leave(
            report,
            logger,
            f"Process group {pgid} recorded for {root} is alive but no member proves it belongs to the run; "
            "not killed",
        )
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return
    report.killed_groups.append(pgid)
    logger.warning("Killed orphaned worker process group %s of %s", pgid, root)


def _mark_interrupted(run_dir: Path) -> bool:
    """Turn a placeholder ``result.json`` final; True when one was rewritten."""
    from dobby_subagent_mcp.models import (
        Completeness,
        ResultArtifactState,
        RunStatus,
        StopReason,
        ToolResponse,
    )
    from dobby_subagent_mcp.paths import (
        RunDirectoryError,
        read_run_artifact,
        run_artifacts_in,
        write_run_artifact_json,
    )
    from dobby_subagent_mcp.reverse_engineer_details import interrupted_run_ghidra_details

    # Read and written only inside the directory itself, never through a link to it.
    artifacts = run_artifacts_in(run_dir)
    # A placeholder is small; anything past this is a final result.
    read = read_run_artifact(artifacts, artifacts.result_json, max_bytes=_RESULT_MAX_BYTES)
    if read.data is None:
        return False
    try:
        stub = ToolResponse.model_validate_json(read.data)
    except ValueError:
        return False
    if stub.result_state != ResultArtifactState.PLACEHOLDER:
        return False
    update: dict[str, object] = {
        "status": RunStatus.ERROR,
        "summary": INTERRUPTED_SUMMARY,
        "completeness": Completeness.BLOCKED,
        "warnings": [INTERRUPTED_SUMMARY],
        "result_state": ResultArtifactState.FINAL,
        "stop_reason": StopReason.CANCELLED,
    }
    ghidra = stub.reverse_engineer_details.ghidra if stub.reverse_engineer_details is not None else None
    if ghidra is not None and ghidra.configured:
        # The stub was written before launch; the run's log says how far it got.
        update["reverse_engineer_details"] = interrupted_run_ghidra_details(artifacts.events_jsonl)
    final = stub.model_copy(update=update)
    try:
        write_run_artifact_json(artifacts, artifacts.result_json, final.model_dump(mode="json", by_alias=True))
    except (OSError, RunDirectoryError):
        return False
    return True


def start_startup_sweep(base: Path, *, logger: logging.Logger | None = None) -> threading.Thread:
    """Sweep ``base`` in a daemon thread, so startup never waits for it.

    Orphaned runtimes first, which marks their runs' results final, then
    expired sessions and old no-repo run records.
    """
    log = logger or _LOGGER

    def sweep() -> None:
        from dobby_subagent_mcp import no_repo_runs, retained_sessions

        try:
            sweep_private_runtimes(base, logger=log)
        except Exception:
            log.exception("The startup sweep of private runtimes failed")
        try:
            retained_sessions.sweep(base, logger=log)
        except Exception:
            log.exception("The startup sweep of kept sessions failed")
        try:
            no_repo_runs.sweep(base, logger=log)
        except Exception:
            log.exception("The startup sweep of no-repo run records failed")

    thread = threading.Thread(target=sweep, name="dobby-runtime-sweep", daemon=True)
    thread.start()
    return thread
