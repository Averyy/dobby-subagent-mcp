"""Subprocess start and termination with deadlines."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
import os
import signal
from pathlib import Path


_POST_TIMEOUT_TERMINATE_GRACE_SECONDS = 1.0
_POST_TIMEOUT_KILL_WAIT_SECONDS = 0.25
# How often a group whose leader exited is checked for remaining members.
_GROUP_POLL_SECONDS = 0.02
_GROUP_FINISHED_ATTRIBUTE = "_dobby_group_finished"
# How long a stopped launch is given to hand over its process, so the whole group can be killed.
_PROCESS_START_SETTLE_SECONDS = 5.0


def _seconds_remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise asyncio.TimeoutError
    return remaining


async def _create_process_with_deadline(
    argv: list[str],
    repo_root: Path,
    child_env: dict[str, str],
    deadline: float,
    *,
    start_new_session: bool = False,
):
    process_task = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(repo_root),
            env=child_env,
            **({"start_new_session": True} if start_new_session else {}),
        )
    )
    try:
        return await asyncio.wait_for(asyncio.shield(process_task), timeout=_seconds_remaining(deadline))
    except asyncio.TimeoutError:
        await _cleanup_timed_out_process_start(process_task, kill_process_group=start_new_session)
        raise
    except asyncio.CancelledError as caller_cancel:
        # Any re-delivered cancel is already ``caller_cancel``'s repeat.
        with suppress(asyncio.CancelledError):
            await _cleanup_timed_out_process_start(process_task, kill_process_group=start_new_session)
        raise caller_cancel


async def _communicate_with_deadline(
    process,
    deadline: float,
    stdin_payload: bytes | None = None,
    *,
    kill_process_group: bool = False,
) -> tuple[bytes, bytes]:  # type: ignore[no-untyped-def]
    """Run ``communicate`` for a short-lived helper, reaping it if it does not finish.

    ``communicate`` neither terminates the child on timeout nor on
    cancellation, so both paths run the shielded SIGTERM→SIGKILL escalation
    before re-raising: an unshielded escalation interrupted by a re-delivered
    (level-triggered) cancel would orphan a child that ignores SIGTERM. A
    caller's cancel re-raises as the first caught object, so an anyio scope
    still recognises its own cancellation.
    """
    try:
        return await asyncio.wait_for(
            process.communicate(stdin_payload),
            timeout=_seconds_remaining(deadline),
        )
    except asyncio.TimeoutError:
        await _shielded_terminate_process(
            process,
            timeout=_POST_TIMEOUT_TERMINATE_GRACE_SECONDS,
            kill_process_group=kill_process_group,
        )
        raise
    except asyncio.CancelledError as caller_cancel:
        # Any re-delivered cancel is already ``caller_cancel``'s repeat.
        with suppress(asyncio.CancelledError):
            await _shielded_terminate_process(
                process,
                timeout=_POST_TIMEOUT_TERMINATE_GRACE_SECONDS,
                kill_process_group=kill_process_group,
            )
        raise caller_cancel


async def _cleanup_timed_out_process_start(
    process_task: asyncio.Task,
    *,
    kill_process_group: bool,
):
    """Stop a launch that timed out or was cancelled, with everything it has already started.

    The child can be running, with children of its own, before asyncio hands
    it over. Cancelling the launch then would have asyncio kill that child
    alone and drop the handle, leaving the rest of its group running. So wait
    for the handle, through any re-delivered cancel, and cancel only a launch
    that never produces one.
    """
    caller_cancel: asyncio.CancelledError | None = None
    settle_by = time.monotonic() + _PROCESS_START_SETTLE_SECONDS
    while not process_task.done() and (remaining := max(0.0, settle_by - time.monotonic())):
        try:
            # Unlike wait_for, wait never cancels the task it waits on.
            await asyncio.wait({process_task}, timeout=remaining)
        except asyncio.CancelledError as exc:
            if caller_cancel is None:
                caller_cancel = exc
    if not process_task.done():
        process_task.cancel()
        # A spawn that failed instead has nothing to reap; its error must not
        # replace the timeout or the caller's cancel being propagated.
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(process_task, timeout=0.1)
    if process_task.done() and not process_task.cancelled() and process_task.exception() is None:
        process = process_task.result()
        await _shielded_terminate_process(
            process,
            timeout=_POST_TIMEOUT_TERMINATE_GRACE_SECONDS,
            kill_process_group=kill_process_group,
        )
    if caller_cancel is not None:
        raise caller_cancel


async def _terminate_process(
    process,
    timeout: float | None = None,
    *,
    kill_process_group: bool,
) -> None:  # type: ignore[no-untyped-def]
    if kill_process_group:
        await _terminate_process_group(
            process, _POST_TIMEOUT_TERMINATE_GRACE_SECONDS if timeout is None else timeout
        )
        return
    if getattr(process, "returncode", None) is not None:
        return
    _terminate_leader(process)
    wait = getattr(process, "wait", None)
    if not callable(wait):
        return
    try:
        if timeout is None:
            with suppress(ProcessLookupError):
                await wait()
        else:
            with suppress(ProcessLookupError):
                await asyncio.wait_for(wait(), timeout=timeout)
    except asyncio.TimeoutError:
        if getattr(process, "returncode", None) is None:
            with suppress(ProcessLookupError):
                process.kill()
        with suppress(ProcessLookupError, asyncio.TimeoutError):
            await asyncio.wait_for(wait(), timeout=_POST_TIMEOUT_KILL_WAIT_SECONDS)


def _terminate_leader(process) -> None:  # type: ignore[no-untyped-def]
    terminate = getattr(process, "terminate", None)
    with suppress(ProcessLookupError):
        if callable(terminate):
            terminate()
        else:
            process.kill()


async def _terminate_process_group(process, grace: float) -> None:  # type: ignore[no-untyped-def]
    """SIGTERM a session worker's whole group, wait out the grace, then SIGKILL what is left.

    Every member, not only the leader, gets SIGTERM first: a git child
    holding ``index.lock`` can clean up. Members that outlive the leader
    keep the group (and so its number) alive, which is what makes the
    final SIGKILL safe; a group that empties within the grace is never
    signalled again. A worker that already exited has whatever it left
    behind killed at once.
    """
    if getattr(process, "returncode", None) is not None:
        _kill_process_group(process)
        return
    if not _group_finished(process) and not _kill_process_group(process, signal.SIGTERM):
        # Not a group leader after all: the leader alone can still be asked.
        _terminate_leader(process)
    deadline = time.monotonic() + grace
    if await _leader_exited_by(process, deadline) and await _group_emptied_by(process, deadline):
        _mark_group_finished(process)
        return
    if not _kill_process_group(process) and getattr(process, "returncode", None) is None:
        # No group took the signal: the leader alone can still be killed. An
        # unreaped child's pid cannot belong to anything else. After a group
        # SIGKILL the leader is left alone: Popen.kill() polls first, and that
        # waitpid can reap the dying leader before asyncio's child watcher
        # does, which then reports exit status 255 instead of -SIGKILL.
        with suppress(ProcessLookupError):
            process.kill()
    if getattr(process, "returncode", None) is None:
        await _leader_exited_by(process, time.monotonic() + _POST_TIMEOUT_KILL_WAIT_SECONDS)


async def _leader_exited_by(process, deadline: float) -> bool:  # type: ignore[no-untyped-def]
    """Wait for the group leader until ``deadline``; True once it is reaped."""
    wait = getattr(process, "wait", None)
    if not callable(wait):
        return getattr(process, "returncode", None) is not None
    try:
        with suppress(ProcessLookupError):
            await asyncio.wait_for(wait(), timeout=max(0.0, deadline - time.monotonic()))
    except asyncio.TimeoutError:
        return False
    return True


async def _group_emptied_by(process, deadline: float) -> bool:  # type: ignore[no-untyped-def]
    """Poll the group until no member is left or ``deadline`` passes; True when it emptied."""
    while _kill_process_group(process, 0):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_GROUP_POLL_SECONDS)
    return True


async def _shielded_terminate_process(
    process,
    timeout: float | None = None,
    *,
    kill_process_group: bool,
) -> None:  # type: ignore[no-untyped-def]
    """Terminate a live process so the SIGTERM→SIGKILL escalation always finishes.

    On client cancellation (Esc in Claude Code) the ambient cancel scope can be
    *level-triggered* (anyio): every ``await`` in the unwind path re-raises
    ``CancelledError``, which would abort ``_terminate_process`` mid-escalation
    and orphan a codex that ignored SIGTERM — it keeps running, burning credits
    and possibly still editing the repo. Run the escalation as a shielded task
    and keep re-awaiting it through re-delivered cancels until it actually
    reaps the process, then re-raise the first caught cancellation itself: an
    edge-triggered asyncio cancel is never swallowed, and an anyio scope still
    recognises its own cancellation (by its message) instead of it escaping.
    """
    if getattr(process, "returncode", None) is not None:
        if kill_process_group:
            _kill_process_group(process)
        return
    task = asyncio.ensure_future(
        _terminate_process(process, timeout=timeout, kill_process_group=kill_process_group)
    )
    caller_cancel: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            # The shielded task is unaffected and keeps running; loop until it
            # has reaped, through any re-delivered (level-triggered) cancels.
            if caller_cancel is None:
                caller_cancel = exc
    if caller_cancel is not None:
        # The shielded task is never cancelled. Retrieve any failure so
        # asyncio does not log it; the caller's cancellation takes precedence.
        task.exception()
        raise caller_cancel


def _group_finished(process) -> bool:  # type: ignore[no-untyped-def]
    """Whether Dobby already SIGKILLed this worker's group or saw it empty: never signal it again."""
    return bool(getattr(process, _GROUP_FINISHED_ATTRIBUTE, False))


def _mark_group_finished(process) -> None:  # type: ignore[no-untyped-def]
    with suppress(AttributeError):
        setattr(process, _GROUP_FINISHED_ATTRIBUTE, True)


def _kill_process_group(process, sig: int = signal.SIGKILL) -> bool:  # type: ignore[no-untyped-def]
    """Signal everything a worker started, for workers launched in their own session.

    Signalling only the direct child leaves its MCP servers, subagents and
    background commands running. SIGKILL is sent at most once per worker,
    and nothing is sent after it: by then the number may lead another
    group. Signal 0 only probes for live members. True when delivered.
    """
    if _group_finished(process):
        return False
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or pid <= 1:
        return False
    if sig == signal.SIGKILL:
        _mark_group_finished(process)
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _backstop_kill_process_group(process) -> None:  # type: ignore[no-untyped-def]
    """Kill a worker group nothing has stopped yet; never one whose worker was already reaped.

    For the runners' ``finally`` blocks and for shutdown. The streaming
    helper normally finishes the group itself; a reaped worker's pid may
    by now lead an unrelated group.
    """
    if getattr(process, "returncode", None) is not None:
        return
    _kill_process_group(process)


def _ask_process_group_to_stop(process) -> None:  # type: ignore[no-untyped-def]
    """SIGTERM to a worker group nothing has stopped yet; never one whose worker was already reaped."""
    if getattr(process, "returncode", None) is None:
        _kill_process_group(process, signal.SIGTERM)


async def _backstop_terminate_process(
    process, grace: float = _POST_TIMEOUT_TERMINATE_GRACE_SECONDS
) -> None:  # type: ignore[no-untyped-def]
    """The SIGTERM-then-SIGKILL escalation, for a worker group nothing has stopped yet."""
    if getattr(process, "returncode", None) is not None or _group_finished(process):
        return
    await _shielded_terminate_process(process, timeout=grace, kill_process_group=True)
