"""What Dobby keeps of a finished run's worker session, so that continue_run can continue it.

A run's private runtime is removed when the run ends, credentials and all.
Just before that, an eligible run's session data, and nothing else, is moved
into a store of its own for ``RETAINED_SESSION_TTL_SECONDS``. A Codex run
keeps ``sessions/`` and ``session_index.jsonl`` from its private
``CODEX_HOME``; a Gemini run keeps ``conversations/<id>.db`` from agy's
private ``HOME`` (``.gemini/antigravity-cli``), the one file its conversation
is in::

    <private runtime base>/.sessions/<task id>/          a Codex run
    <private runtime base>/.gemini-sessions/<task id>/   a Gemini run
    <private runtime base>/.deepseek-sessions/<task id>/ a DeepSeek run, kept as a Codex run is
    <private runtime base>/.claude-sessions/<task id>/   a Claude run: its transcript
    <private runtime base>/.no-repo-sessions/<task id>/  a no-repo run of any
      .lock          created with O_EXCL: held exclusively while the store is
                     written or removed, shared while a follow-up copies it
      session.json   written last: the run, its session id, and what a
                     follow-up inherits (tool, provider, model, effort, extra
                     roots, review lens, for Gemini the conversation's
                     token total when the run ended and the run whose
                     workspace its commands run in, and for a no-repo run the
                     files it could read)
      data/          the moved session data, in the layout it has in a
                     private runtime

Gemini stores are apart from Codex's because a server from before Gemini
runs could be continued sweeps ``.sessions`` and removes a record with fields
it does not know. DeepSeek and Claude stores are apart for the same reason: an
older server does not know those providers. A no-repo run's record has a field of its
own too, so those stores are apart from the rest.

The store never holds credentials, config or either CLI's other state, which
names the dead runtime's directories. Every directory is opened without
following a link and must belong to the user; a store is created fresh and
never adopted, and is removed without following anything. A follow-up copies
``data/`` into its own new runtime under a shared lock, so any number of
follow-ups, from any server, start from the same untouched session: agy
resumes a conversation in place, so the copy, never the store, is what it
mutates.

The startup sweep, and every retention and continue_run, remove expired
stores, never one whose lock is held. A record they cannot read, another
version's or a damaged one, is kept until a session written when it was would
expire.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from dobby_subagent_mcp import ownership, paths
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import (
    PrivateTreeError,
    copy_private_tree,
    open_tree_directory,
    private_tree_size,
    read_regular_file,
)
from dobby_subagent_mcp.logging_utils import get_logger
from dobby_subagent_mcp.models import (
    DEEPSEEK_SESSIONS_DIRNAME,
    CLAUDE_SESSIONS_DIRNAME,
    GEMINI_SESSIONS_DIRNAME,
    NO_REPO,
    NO_REPO_SESSIONS_DIRNAME,
    RETAINED_SESSION_MAX_BYTES,
    RETAINED_SESSION_TTL_SECONDS,
    RETAINED_SESSIONS_DIRNAME,
    SESSION_ID_PATTERN,
    Provider,
    RepoRef,
    ResolvedInvocation,
    ResultArtifactState,
    ReviewAgent,
    StopReason,
    TokenUsage,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.review_common import is_orchestrated_review


# What a run's private CODEX_HOME holds of its session, relative to it, each
# kept only when it exists. Everything else stays behind and is removed with
# the runtime: auth.json, config.toml, the state databases (which name the
# dead runtime's working directory and roots), claude-config, the keychain
# link, scratch and the output schema.
CODEX_SESSION_ENTRIES = ("sessions", "session_index.jsonl")
LOCK_FILENAME = ownership.LOCK_FILENAME
RECORD_FILENAME = "session.json"
DATA_DIRNAME = "data"
RECORD_FORMAT = 1
_STORE_DIRNAMES = (
    RETAINED_SESSIONS_DIRNAME,
    GEMINI_SESSIONS_DIRNAME,
    DEEPSEEK_SESSIONS_DIRNAME,
    CLAUDE_SESSIONS_DIRNAME,
    NO_REPO_SESSIONS_DIRNAME,
)
# Starts the warning a run carries when its session could not be kept, which
# continue_run recognises when it explains why the run cannot be continued.
RETENTION_ISSUE_PREFIX = "Dobby could not keep this run's session for continue_run"
_RECORD_MAX_BYTES = 64 * 1024
# How long a follow-up waits for a store another server is writing or removing.
_RESTORE_LOCK_WAIT_SECONDS = 5.0
_RESTORE_LOCK_INTERVAL_SECONDS = 0.05
_LOGGER = get_logger("sessions")

# Why NotContinuable was raised: a store that is not there, one Dobby cannot
# use, or a final refusal whose message stands as it is.
MISSING = "missing"
UNUSABLE = "unusable"
REFUSED = "refused"

CANCELLED_REASON = "it was cancelled. Start a new run."
MULTI_AGENT_REASON = (
    "it was a multi-agent review, whose findings come from reviewers that cannot be continued. Start a new review."
)
DANGER_REASON = "it ran with danger=true. Start a new run."
SANDBOX_VIOLATION_REASON = (
    "it ended in sandbox_violation. Inspect the files it names before running a worker in this repository again."
)
# What continue_run says of a no-repo run, which has no repository.
NO_REPO_SANDBOX_VIOLATION_REASON = (
    "it ended in sandbox_violation. Check what its sandbox_violations report, then start a new run."
)
INTERRUPTED_REASON = (
    "it ended on a timeout, and Dobby cannot tell that agy left its conversation whole. Start a new run."
)
ISOLATED_REASON = "it ran in an isolated worktree. Start a new isolated build."
NO_SESSION_REASON = "its worker never started a session."
NO_CONVERSATION_REASON = "agy never reported a conversation, or exited without finishing its turn."
# For an eligible run with no store and no warning why: its records do not say
# whether a session was ever kept.
MISSING_SESSION_REASON = (
    "no kept session was found for it: its worker never started one, or the kept session has since been removed. "
    "Start a new run."
)
MISSING_CONVERSATION_REASON = (
    "no kept session was found for it: agy never reported a conversation or exited without finishing its turn, "
    "or the kept session has since been removed. Start a new run."
)
NOT_KEPT_REASON = "Dobby could not keep its session (see that run's warnings)."
UNUSABLE_REASON = "its kept session cannot be read: it is damaged, or another Dobby version wrote it. Start a new run."


def ttl_hours() -> int:
    return RETAINED_SESSION_TTL_SECONDS // 3600


def utc_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def expired_reason(expires_at: float) -> str:
    return f"its session expired at {utc_iso(expires_at)} (sessions are kept {ttl_hours()} hours)."


def not_found_message(task_id: str, repo_root: RepoRef | None = None) -> str:
    where = "among this user's no-repo runs" if repo_root == NO_REPO else "under this repository"
    return f"Run {task_id} was not found {where}. Lookups are keyed by repo_root + task_id; call list_runs."


def running_message(task_id: str) -> str:
    return f"Run {task_id} is still running; wait for it to finish (wait_run) before continuing it."


def unfinished_message(task_id: str) -> str:
    """A run with no final result that this server is not running.

    It is live in another Dobby server, or that server died: only a server's
    next start marks the dead one's runs, and the run's records cannot tell
    the two apart (``get_run`` does, by the run's runtime lock). ``wait_run``
    here does not wait for another server's run.
    """
    return (
        f"Run {task_id} has no final result yet: it is still running in another Dobby server, or that server died "
        "and left it unfinished, and a run that died cannot be continued. Check it with get_run, and continue it "
        "once that shows it finished."
    )


def cannot_continue(task_id: str, reason: str) -> str:
    return f"Run {task_id} cannot be continued: {reason}"


class NotContinuable(Exception):
    """A run continue_run cannot continue; the message says why, as the caller sees it."""

    def __init__(self, message: str, *, kind: str = REFUSED) -> None:
        super().__init__(message)
        self.kind = kind


class RetainedSessionRecord(BaseModel):
    """``session.json``: a kept session and the only settings a follow-up inherits.

    Nothing here widens a sandbox: there is no danger flag, and the roots are
    the caller's own request, resolved again for every follow-up.
    """

    model_config = ConfigDict(extra="forbid")

    format: Literal[1]
    task_id: str = Field(..., min_length=1)
    provider: Provider
    tool: ToolName
    model: str = Field(..., min_length=1)
    reasoning_effort: str = Field(..., min_length=1)
    session_id: str
    repo_root: str = Field(..., min_length=1)
    extra_roots: list[str]
    agents: list[ReviewAgent]
    # Gemini only: what agy reported for the whole conversation when the run
    # ended. Absent from a Codex record, which keeps its format as it was.
    usage: TokenUsage | None = None
    # Gemini only: the run that started the conversation, whose workspace agy
    # runs a resumed conversation's commands in.
    workspace_task_id: str | None = None
    # No-repo runs only: the files the run could read, which its follow-ups
    # read again. A repository run's files are hints and are not inherited.
    files: list[str] | None = None
    created_at: float
    expires_at: float

    @field_validator("session_id")
    @classmethod
    def require_session_id(cls, value: str) -> str:
        if not is_session_id(value):
            raise ValueError("session_id must be a lowercase Codex thread id or agy conversation id")
        return value

    @field_validator("workspace_task_id")
    @classmethod
    def require_task_id(cls, value: str | None) -> str | None:
        # A follow-up empties and works in that run's directory.
        if value is not None and not paths.is_task_id(value):
            raise ValueError("workspace_task_id must be a run's task id")
        return value

    @model_validator(mode="after")
    def require_gemini_workspace(self) -> RetainedSessionRecord:
        if self.provider == Provider.GEMINI and self.workspace_task_id is None:
            raise ValueError("a Gemini record must name the run whose workspace its conversation uses")
        return self


def is_session_id(value: object) -> bool:
    """Whether ``value`` is a worker session id: a lowercase UUID, nothing around it."""
    return isinstance(value, str) and SESSION_ID_PATTERN.fullmatch(value) is not None


# Stop reasons of a run Dobby ended itself, which can leave agy's conversation half written.
_INTERRUPTED = (StopReason.TIMEOUT, StopReason.STALL)


def no_session_reason(provider: Provider) -> str:
    return NO_CONVERSATION_REASON if provider == Provider.GEMINI else NO_SESSION_REASON


def missing_session_reason(provider: Provider) -> str:
    return MISSING_CONVERSATION_REASON if provider == Provider.GEMINI else MISSING_SESSION_REASON


def store_dirname(provider: Provider, *, no_repo: bool) -> str:
    """The directory of the private runtime base that holds ``provider``'s stores, or every no-repo run's."""
    if no_repo:
        return NO_REPO_SESSIONS_DIRNAME
    return {
        Provider.CODEX: RETAINED_SESSIONS_DIRNAME,
        Provider.GEMINI: GEMINI_SESSIONS_DIRNAME,
        Provider.DEEPSEEK: DEEPSEEK_SESSIONS_DIRNAME,
        Provider.CLAUDE: CLAUDE_SESSIONS_DIRNAME,
    }[provider]


def _conversation_workspace_task_id(spec: ResolvedInvocation) -> str | None:
    """The run that started a Gemini run's conversation: itself, unless it continued one."""
    if spec.provider != Provider.GEMINI:
        return None
    return spec.follow_up.workspace_task_id if spec.follow_up is not None else spec.artifacts.run_dir.name


def retention_refusal(spec: ResolvedInvocation, response: ToolResponse, session_id: str | None) -> str | None:
    """Why this finished run's session is not kept; None when it is.

    A danger run's worker could write its own private home, an isolated
    build's session names a worktree Dobby may already have removed, a
    multi-agent review's findings come from reviewers a follow-up cannot
    reach, a cancelled run was stopped on purpose, and a sandbox violation is
    a hazard to inspect, not to build on. Codex writes its session as it goes
    and can fork what a stopped run left; agy's whole conversation is one
    SQLite file a killed agy may not have closed, so a Gemini run that Dobby
    stopped is never kept.
    """
    if spec.request.danger:
        return DANGER_REASON
    if spec.isolation is not None:
        return ISOLATED_REASON
    if is_orchestrated_review(spec):
        return MULTI_AGENT_REASON
    if spec.provider == Provider.GEMINI and response.stop_reason in _INTERRUPTED:
        return INTERRUPTED_REASON
    if not is_session_id(session_id):
        return no_session_reason(spec.provider)
    if response.stop_reason == StopReason.CANCELLED:
        return CANCELLED_REASON
    if response.stop_reason == StopReason.SANDBOX_VIOLATION:
        return SANDBOX_VIOLATION_REASON
    return None


# ------------------------------------------------------------------ keeping


def _describe(exc: BaseException) -> str:
    if isinstance(exc, OSError) and exc.strerror:
        return f"{exc.filename}: {exc.strerror}" if exc.filename else exc.strerror
    return str(exc)


def _open_owned_directory(name: str | Path, *, dir_fd: int | None = None) -> int:
    """A real directory the user owns, opened without following a link."""
    fd = open_tree_directory(name, dir_fd=dir_fd)
    try:
        owner = os.fstat(fd).st_uid
        if owner != os.geteuid():
            raise PrivateTreeError(errno.EPERM, f"{name} is owned by uid {owner}, not uid {os.geteuid()}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _exists(dir_fd: int, name: str) -> bool:
    try:
        os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return False
    return True


def _serialized(record: RetainedSessionRecord) -> bytes:
    """``session.json`` as written: without what is unset, so a Codex record is as it always was."""
    return (json.dumps(record.model_dump(mode="json", exclude_none=True), indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _write_record(store_fd: int, record: RetainedSessionRecord) -> None:
    """Write ``session.json`` through the store's descriptor, atomically, mode 0600."""
    data = _serialized(record)
    temporary = f".{RECORD_FILENAME}.{uuid.uuid4().hex}.tmp"
    fd = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=store_fd
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, RECORD_FILENAME, src_dir_fd=store_fd, dst_dir_fd=store_fd)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=store_fd)
        raise


def retain(
    spec: ResolvedInvocation,
    session_id: str,
    source_root: Path,
    *,
    entries: tuple[str, ...] = CODEX_SESSION_ENTRIES,
    prefix: tuple[str, ...] = (),
    required: tuple[str, ...] = (),
    usage: TokenUsage | None = None,
    clock: Callable[[], float] = time.time,
) -> str | None:
    """Move the run's session out of its private runtime into a new store.

    ``source_root`` is the directory holding ``entries`` (Codex's
    ``CODEX_HOME``, agy's ``conversations/``); the store keeps them under
    ``data/`` and ``prefix``. Returns the warning the run should carry when
    the session could not be kept, None when it was kept or there was
    nothing to keep. A ``required`` entry that is missing is a warning, not
    nothing to keep. Nothing is kept unless every entry is a directory or
    regular file, looked at with ``lstat`` alone, and all of it fits
    ``RETAINED_SESSION_MAX_BYTES``. Any failure removes what was created, so a
    store is either whole or absent.
    """
    task_id = spec.artifacts.run_dir.name
    try:
        source_fd = open_tree_directory(source_root)
    except OSError as exc:
        return f"{RETENTION_ISSUE_PREFIX}: {_describe(exc)}."
    try:
        try:
            present = [name for name in entries if _exists(source_fd, name)]
            missing = [name for name in required if name not in present]
            if missing:
                return f"{RETENTION_ISSUE_PREFIX}: {', '.join(missing)} is missing from {source_root}."
            files = 0
            size = 0
            for name in present:
                found, measured = private_tree_size(source_fd, name, max_bytes=RETAINED_SESSION_MAX_BYTES - size)
                files += found
                size += measured
        except OSError as exc:
            return f"{RETENTION_ISSUE_PREFIX}: its session data in {source_root} cannot be kept ({_describe(exc)})."
        if files == 0:
            return None
        created_at = clock()
        try:
            record = RetainedSessionRecord(
                format=RECORD_FORMAT,
                task_id=task_id,
                provider=spec.provider,
                tool=spec.tool,
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                session_id=session_id,
                repo_root=str(spec.caller_root),
                extra_roots=list(spec.request.extra_roots),
                files=list(spec.request.files) if spec.no_repo else None,
                agents=list(spec.request.agents),
                usage=usage,
                workspace_task_id=_conversation_workspace_task_id(spec),
                created_at=created_at,
                expires_at=created_at + RETAINED_SESSION_TTL_SECONDS,
            )
        except ValidationError as exc:
            return f"{RETENTION_ISSUE_PREFIX}: {exc.errors()[0]['msg']}."
        if len(_serialized(record)) > _RECORD_MAX_BYTES:
            # It could be written but never read back, such as a no-repo run naming hundreds of files.
            return f"{RETENTION_ISSUE_PREFIX}: its record would be larger than {_RECORD_MAX_BYTES // 1024} KiB."
        return _store(task_id, record, source_fd, present, prefix)
    finally:
        os.close(source_fd)


def _store(
    task_id: str, record: RetainedSessionRecord, source_fd: int, entries: list[str], prefix: tuple[str, ...]
) -> str | None:
    base = paths.private_runtime_base()
    dirname = store_dirname(record.provider, no_repo=record.repo_root == NO_REPO)
    store = base / dirname / task_id
    if paths.is_inside_temp(base):
        return f"{RETENTION_ISSUE_PREFIX}: the private runtime base {base} is inside a system temp directory."
    opened: list[int] = []
    created = False
    try:
        base_fd = paths._open_private_runtime_base(base)
        opened.append(base_fd)
        try:
            os.mkdir(dirname, 0o700, dir_fd=base_fd)
        except FileExistsError:
            pass
        sessions_fd = _open_owned_directory(dirname, dir_fd=base_fd)
        opened.append(sessions_fd)
        os.fchmod(sessions_fd, 0o700)
        try:
            os.mkdir(task_id, 0o700, dir_fd=sessions_fd)
        except FileExistsError:
            return f"{RETENTION_ISSUE_PREFIX}: {store} already exists, and a store is never adopted."
        created = True
        store_fd = _open_owned_directory(task_id, dir_fd=sessions_fd)
        opened.append(store_fd)
        os.fchmod(store_fd, 0o700)
        lock_fd = os.open(
            LOCK_FILENAME, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=store_fd
        )
        opened.append(lock_fd)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        os.mkdir(DATA_DIRNAME, 0o700, dir_fd=store_fd)
        data_fd = open_tree_directory(DATA_DIRNAME, dir_fd=store_fd)
        opened.append(data_fd)
        for name in prefix:
            # The directories the entries sit in, below the store's data/.
            os.mkdir(name, 0o700, dir_fd=data_fd)
            data_fd = open_tree_directory(name, dir_fd=data_fd)
            opened.append(data_fd)
        # The runtime is on the same file system, so each is a rename, not a
        # copy. The worker has exited, and a sandboxed one cannot write its
        # private home; a danger run's session is never kept.
        for name in entries:
            os.rename(name, name, src_dir_fd=source_fd, dst_dir_fd=data_fd)
        # Last: a store without it is never continued, and is swept once old.
        _write_record(store_fd, record)
    except (OSError, RunnerError) as exc:
        if created:
            # Still under our lock, so no sweep or follow-up touches it meanwhile.
            ownership._remove_tree(store)
        return f"{RETENTION_ISSUE_PREFIX}: {_describe(exc)}."
    finally:
        for fd in reversed(opened):
            os.close(fd)
    return None


def discard(task_id: str) -> OSError | None:
    """Remove run ``task_id``'s store, if it has one, without following a link; the failure, if any.

    For a run that turned out not to be continuable after its session was
    kept: one cancelled while Dobby was keeping it.
    """
    try:
        _check_task_id(task_id)
    except NotContinuable:
        return None
    base = paths.private_runtime_base()
    first: OSError | None = None
    for dirname in _STORE_DIRNAMES:
        sessions = base / dirname
        try:
            if not stat.S_ISDIR(os.lstat(sessions).st_mode):
                continue
        except OSError:
            continue
        failure = ownership._remove_tree(sessions / task_id)
        if failure is not None:
            _LOGGER.warning("Could not remove the kept session of cancelled run %s: %s", task_id, failure)
            first = first or failure
    return first


def retain_and_sweep(
    spec: ResolvedInvocation,
    session_id: str,
    source_root: Path,
    *,
    entries: tuple[str, ...] = CODEX_SESSION_ENTRIES,
    prefix: tuple[str, ...] = (),
    required: tuple[str, ...] = (),
    usage: TokenUsage | None = None,
    clock: Callable[[], float] = time.time,
    logger: logging.Logger | None = None,
) -> str | None:
    """``retain``, then sweep expired stores; the warning the run should carry, if any."""
    log = logger or _LOGGER
    issue = retain(
        spec, session_id, source_root, entries=entries, prefix=prefix, required=required, usage=usage, clock=clock
    )
    if issue is not None:
        log.warning("%s", issue)
    sweep_quietly(clock=clock, logger=log)
    return issue


# ------------------------------------------------------------------ reading


def _open_store(base_fd: int, task_id: str) -> int:
    """The run's store in whichever of the store directories has it; ``FileNotFoundError`` when none does."""
    for dirname in _STORE_DIRNAMES:
        try:
            sessions_fd = _open_owned_directory(dirname, dir_fd=base_fd)
        except FileNotFoundError:
            continue
        try:
            return _open_owned_directory(task_id, dir_fd=sessions_fd)
        except FileNotFoundError:
            continue
        finally:
            os.close(sessions_fd)
    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), task_id)


@contextmanager
def _opened_store(task_id: str) -> Iterator[int]:
    """The store's descriptor, through the base and its store directory, all real directories the user owns.

    Raises ``FileNotFoundError`` when any of them is missing, and another
    ``OSError`` or ``RunnerError`` when one cannot be used. Never creates one.
    """
    opened: list[int] = []
    try:
        base_fd = _open_owned_directory(paths.private_runtime_base())
        opened.append(base_fd)
        store_fd = _open_store(base_fd, task_id)
        opened.append(store_fd)
        yield store_fd
    finally:
        for fd in reversed(opened):
            os.close(fd)


def _check_task_id(task_id: str, repo_root: RepoRef | None = None) -> None:
    """A task id Dobby could have made; anything else is a run that cannot exist."""
    if not paths.is_task_id(task_id):
        raise NotContinuable(not_found_message(task_id, repo_root))


def _read_record(store_fd: int, task_id: str) -> RetainedSessionRecord:
    read = read_regular_file(RECORD_FILENAME, max_bytes=_RECORD_MAX_BYTES, dir_fd=store_fd, label=RECORD_FILENAME)
    if read.data is None:
        raise NotContinuable(cannot_continue(task_id, UNUSABLE_REASON), kind=UNUSABLE)
    try:
        return RetainedSessionRecord.model_validate_json(read.data)
    except ValidationError:
        raise NotContinuable(cannot_continue(task_id, UNUSABLE_REASON), kind=UNUSABLE) from None


def _check_record(
    record: RetainedSessionRecord, task_id: str, repo_root: RepoRef, clock: Callable[[], float]
) -> None:
    if record.task_id != task_id or len(record.agents) > 1:
        raise NotContinuable(cannot_continue(task_id, UNUSABLE_REASON), kind=UNUSABLE)
    # A no-repo run's record names ``NO_REPO``, which no repository's path equals.
    if record.repo_root != str(repo_root):
        raise NotContinuable(not_found_message(task_id, repo_root))
    if clock() >= record.expires_at:
        raise NotContinuable(cannot_continue(task_id, expired_reason(record.expires_at)))


def load(task_id: str, repo_root: RepoRef, *, clock: Callable[[], float] = time.time) -> RetainedSessionRecord:
    """The kept session of run ``task_id`` in ``repo_root``, while it can still be continued.

    Raises ``NotContinuable``: kind ``MISSING`` when there is no store,
    ``UNUSABLE`` when it cannot be used, ``REFUSED`` (with the final message)
    for an impossible task id, another repository's run, or an expired one.
    """
    _check_task_id(task_id, repo_root)
    try:
        with _opened_store(task_id) as store_fd:
            record = _read_record(store_fd, task_id)
    except FileNotFoundError:
        raise NotContinuable(not_found_message(task_id, repo_root), kind=MISSING) from None
    except (OSError, RunnerError):
        raise NotContinuable(cannot_continue(task_id, UNUSABLE_REASON), kind=UNUSABLE) from None
    _check_record(record, task_id, repo_root, clock)
    return record


def continuable_until(task_id: str, repo_root: RepoRef, *, clock: Callable[[], float] = time.time) -> str | None:
    """When (ISO 8601 UTC) continue_run stops accepting run ``task_id``; None when it cannot continue it now."""
    try:
        record = load(task_id, repo_root, clock=clock)
    except NotContinuable:
        return None
    return utc_iso(record.expires_at)


def load_or_explain(
    task_id: str,
    repo_root: RepoRef,
    *,
    running: bool,
    clock: Callable[[], float] = time.time,
) -> RetainedSessionRecord:
    """``load``, or ``NotContinuable`` saying, as precisely as the run's records allow, why not.

    ``running`` is whether the run is live in this server. Without a usable
    store the run's ``result.json`` and ``request.json`` word the message;
    both are untrusted and used for nothing else.
    """
    try:
        return load(task_id, repo_root, clock=clock)
    except NotContinuable as exc:
        if exc.kind == REFUSED:
            raise
        unusable = exc.kind == UNUSABLE
    raise NotContinuable(_explain(task_id, repo_root, running=running, store_unusable=unusable, clock=clock))


def _explain(
    task_id: str, repo_root: RepoRef, *, running: bool, store_unusable: bool, clock: Callable[[], float]
) -> str:
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    if running:
        return running_message(task_id)
    try:
        artifacts = paths.run_artifacts_for_task(repo_root, task_id)
        is_run = stat.S_ISDIR(os.lstat(artifacts.run_dir).st_mode)
    except (paths.PathResolutionError, OSError):
        is_run = False
    if not is_run:
        return not_found_message(task_id, repo_root)
    result, _issue = BackgroundRunManager._load_result(artifacts)
    request = BackgroundRunManager._load_request(artifacts)
    if result is None or result.result_state == ResultArtifactState.PLACEHOLDER:
        # Written when a run starts and replaced when it ends: a run live in
        # another server, or one whose server died, which the next start
        # marks. Nothing here can tell which, so the message names both.
        return unfinished_message(task_id)
    reason = _ineligible_reason(result, request)
    if reason is None:
        if any(warning.startswith(RETENTION_ISSUE_PREFIX) for warning in result.warnings):
            reason = NOT_KEPT_REASON
        elif store_unusable:
            reason = UNUSABLE_REASON
        else:
            reason = _expired_or_missing(artifacts.result_json, result.provider, clock)
    return cannot_continue(task_id, reason)


def _ineligible_reason(result: ToolResponse, request: dict) -> str | None:
    """Why a finished run was never kept, as ``retention_refusal`` decided it, read back from its records."""
    raw_request = request.get("request")
    if isinstance(raw_request, dict) and raw_request.get("danger") is True:
        return DANGER_REASON
    resolved = request.get("resolved")
    if isinstance(resolved, dict) and resolved.get("isolation") is not None:
        return ISOLATED_REASON
    if result.review_details is not None and result.review_details.orchestration_protocol is not None:
        return MULTI_AGENT_REASON
    if result.provider == Provider.GEMINI and result.stop_reason in _INTERRUPTED:
        return INTERRUPTED_REASON
    if result.stop_reason == StopReason.CANCELLED:
        return CANCELLED_REASON
    if result.stop_reason == StopReason.SANDBOX_VIOLATION:
        return NO_REPO_SANDBOX_VIOLATION_REASON if result.repo_root == NO_REPO else SANDBOX_VIOLATION_REASON
    return None


def _expired_or_missing(result_json: Path, provider: Provider, clock: Callable[[], float]) -> str:
    """An eligible run with no store: kept and since swept, when it ended longer ago than sessions are kept.

    The store is written as the run's final result is, so that result's age
    stands in for the store's. Younger than that, nothing says whether a
    session was ever kept: it may have been removed since.
    """
    try:
        ended = os.lstat(result_json).st_mtime
    except OSError:
        return missing_session_reason(provider)
    if clock() >= ended + RETAINED_SESSION_TTL_SECONDS:
        return expired_reason(ended + RETAINED_SESSION_TTL_SECONDS)
    return missing_session_reason(provider)


# ------------------------------------------------------------------ restoring


# The clock and the pause between attempts, replaceable in tests.
_monotonic = time.monotonic
_sleep = time.sleep


def _lock_shared(lock_fd: int, task_id: str) -> None:
    """Share the store's lock, retrying while a writer or sweeper holds it, for at most the wait."""
    deadline = _monotonic() + _RESTORE_LOCK_WAIT_SECONDS
    while True:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except OSError as exc:
            if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise
        remaining = deadline - _monotonic()
        if remaining <= 0:
            raise RunnerError(
                f"The session of run {task_id} is busy: a Dobby server is writing or removing it. Try again."
            )
        _sleep(min(_RESTORE_LOCK_INTERVAL_SECONDS, remaining))


def restore(
    task_id: str,
    repo_root: RepoRef,
    destination: Path,
    *,
    clock: Callable[[], float] = time.time,
) -> RetainedSessionRecord:
    """Copy run ``task_id``'s kept session into a follow-up's new private runtime.

    ``destination`` is the runtime directory the store's ``data/`` mirrors:
    Codex's ``CODEX_HOME``, agy's ``.gemini/antigravity-cli``.

    Under a shared lock, so no sweep removes the store meanwhile and any
    number of follow-ups copy it at once. ``session.json`` is checked again,
    expiry included; the store itself is only read. Raises ``RunnerError``,
    copying nothing usable, on any problem: a follow-up never starts cold.
    """
    prefix = f"Dobby could not restore the session of run {task_id} for this follow-up"
    try:
        with _opened_store(task_id) as store_fd:
            lock_fd = os.open(LOCK_FILENAME, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=store_fd)
            try:
                if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                    raise PrivateTreeError(errno.EINVAL, f"{LOCK_FILENAME} is not a regular file")
                _lock_shared(lock_fd, task_id)
                record = _read_record(store_fd, task_id)
                _check_record(record, task_id, repo_root, clock)
                data_fd = open_tree_directory(DATA_DIRNAME, dir_fd=store_fd)
                try:
                    destination_fd = open_tree_directory(destination)
                    try:
                        copy_private_tree(data_fd, destination_fd, max_bytes=RETAINED_SESSION_MAX_BYTES)
                    finally:
                        os.close(destination_fd)
                finally:
                    os.close(data_fd)
            finally:
                os.close(lock_fd)
    except NotContinuable as exc:
        raise RunnerError(f"{prefix}: {exc}") from None
    except RunnerError as exc:
        raise RunnerError(f"{prefix}: {exc}") from None
    except OSError as exc:
        raise RunnerError(f"{prefix}: {_describe(exc)}.") from None
    return record


# ------------------------------------------------------------------ sweeping


@dataclass
class StoreSweepReport:
    removed: list[Path] = field(default_factory=list)
    locked: list[Path] = field(default_factory=list)
    young: list[Path] = field(default_factory=list)
    kept: list[Path] = field(default_factory=list)
    # Stores left in place that a person may want to look at.
    left: list[str] = field(default_factory=list)


def sweep(
    base: Path,
    *,
    clock: Callable[[], float] = time.time,
    logger: logging.Logger | None = None,
) -> StoreSweepReport:
    """Remove the stores under ``base`` that expired, or that never got a ``session.json`` and are old.

    A record this version cannot read expires as one written when it was
    would. A store whose lock is held (being written, removed, or copied by a
    follow-up) is skipped. One without a lock file is never removed: it is
    skipped while young and reported once old. Nothing is followed: a store
    directory or store that is a symlink is ignored.
    """
    log = logger or _LOGGER
    report = StoreSweepReport()
    try:
        base_fd = open_tree_directory(base)
    except OSError:
        return report
    try:
        for dirname in _STORE_DIRNAMES:
            try:
                sessions_fd = open_tree_directory(dirname, dir_fd=base_fd)
            except OSError:
                continue
            try:
                for name in sorted(os.listdir(sessions_fd)):
                    _sweep_store(sessions_fd, base / dirname / name, report, clock=clock, logger=log)
            except OSError:
                pass
            finally:
                os.close(sessions_fd)
    finally:
        os.close(base_fd)
    return report


def sweep_quietly(*, clock: Callable[[], float] = time.time, logger: logging.Logger | None = None) -> None:
    """``sweep`` the private runtime base, logging rather than raising any failure."""
    log = logger or _LOGGER
    try:
        sweep(paths.private_runtime_base(), clock=clock, logger=log)
    except Exception:
        log.exception("The sweep of kept sessions failed")


def _sweep_store(
    sessions_fd: int, store: Path, report: StoreSweepReport, *, clock: Callable[[], float], logger: logging.Logger
) -> None:
    try:
        metadata = os.lstat(store.name, dir_fd=sessions_fd)
    except OSError:
        return
    if not stat.S_ISDIR(metadata.st_mode):
        return
    try:
        store_fd = open_tree_directory(store.name, dir_fd=sessions_fd)
    except OSError:
        return
    try:
        old = clock() - metadata.st_mtime >= ownership.LOCKLESS_GRACE_SECONDS
        try:
            lock_fd = os.open(LOCK_FILENAME, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=store_fd)
        except FileNotFoundError:
            if old:
                _leave(report, logger, f"Kept session {store} has no lock; left in place for inspection")
            else:
                report.young.append(store)
            return
        except OSError as exc:
            _leave(report, logger, f"Kept session {store} has an unusable lock ({exc}); left in place")
            return
        try:
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                _leave(report, logger, f"Kept session {store} has a lock that is not a file; left in place")
                return
            expires_at = _expiry(store_fd)
            if expires_at is None:
                if not old:
                    # Still being written, or its server just died writing it.
                    report.young.append(store)
                    return
            elif clock() < expires_at:
                report.kept.append(store)
                return
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                    report.locked.append(store)
                    return
                _leave(report, logger, f"Could not lock kept session {store} ({exc}); left in place")
                return
            failure = ownership._remove_tree(store)
            if failure is not None:
                _leave(report, logger, f"Could not fully remove kept session {store}: {failure}")
            else:
                report.removed.append(store)
                logger.info("Removed the kept session %s", store)
        finally:
            os.close(lock_fd)
    finally:
        os.close(store_fd)


def _expiry(store_fd: int) -> float | None:
    """When the store expires; None when it never got a record.

    A record this version cannot read, another's or a damaged one, may still
    be continuable by the server that wrote it: it expires when one written
    then would.
    """
    read = read_regular_file(RECORD_FILENAME, max_bytes=_RECORD_MAX_BYTES, dir_fd=store_fd)
    if read.data is not None:
        with suppress(ValidationError):
            return RetainedSessionRecord.model_validate_json(read.data).expires_at
    try:
        written = os.lstat(RECORD_FILENAME, dir_fd=store_fd).st_mtime
    except FileNotFoundError:
        return None
    return written + RETAINED_SESSION_TTL_SECONDS


def _leave(report: StoreSweepReport, logger: logging.Logger, message: str) -> None:
    report.left.append(message)
    logger.warning(message)
