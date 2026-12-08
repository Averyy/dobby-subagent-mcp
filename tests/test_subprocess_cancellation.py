"""Short-lived helper subprocesses never outlive a cancelled or timed-out probe.

Each probe (the ``codex --version`` and ``agy --version`` checks and
the repo snapshot worker) runs a real fake binary that ignores SIGTERM, so
only the shielded SIGTERM -> SIGKILL escalation reaps it. A caller's cancel
must re-raise as the same object after the child is gone.

The timeout tests need the deadline to pass while the fake is running. On a
loaded machine (a mutation sweep runs eight suites at once) starting the fake
can take longer than a short deadline, so such an attempt is inconclusive
rather than a failure, and is retried with a longer deadline and grace.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path

import pytest

import dobby_subagent_mcp.backends.codex.runtime as codex_runtime
import dobby_subagent_mcp.backends.gemini.runtime as gemini_runtime
import dobby_subagent_mcp.process as process_module
import dobby_subagent_mcp.runner as runner_module


# (deadline, SIGTERM grace) per attempt; the first is the fast path.
_ATTEMPTS = ((0.5, 0.3), (2.0, 1.0), (8.0, 3.0))
_NEVER_STARTED = f"the fake binary never started within the longest deadline ({_ATTEMPTS[-1][0]} s)"
_SIGTERM_IGNORED = "trap '' TERM\n"


def _fake_binary(tmp_path: Path, body: str) -> tuple[Path, Path]:
    pidfile = tmp_path / "pids"
    script = tmp_path / "fake-bin"
    script.write_text("#!/bin/sh\n" + body.replace("PIDFILE", str(pidfile)), encoding="utf-8")
    script.chmod(0o755)
    return script, pidfile


def _hanging_binary(tmp_path: Path, *, with_grandchild: bool) -> tuple[Path, Path]:
    if with_grandchild:
        # The background sleep stands in for a grandchild such as the
        # snapshot worker's `git status`.
        body = 'sleep 30 &\necho "$$ $!" > PIDFILE\nwait\n'
    else:
        body = "echo $$ > PIDFILE\nexec sleep 30\n"
    return _fake_binary(tmp_path, _SIGTERM_IGNORED + body)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _read_pids(pidfile: Path, task: asyncio.Task) -> list[int] | None:
    """The fake's pids once it has started; None when the probe ended first."""
    for _ in range(3000):
        text = pidfile.read_text(encoding="utf-8") if pidfile.exists() else ""
        if text.endswith("\n"):
            return [int(part) for part in text.split()]
        if task.done():
            return None
        await asyncio.sleep(0.01)
    raise AssertionError("the fake binary never started")


async def _assert_gone(pids: list[int]) -> None:
    # A loaded three-core runner can take seconds to reap a killed grandchild. One never killed sleeps for 30 s.
    for _ in range(1000):
        if not any(_alive(pid) for pid in pids):
            return
        await asyncio.sleep(0.01)
    left = [pid for pid in pids if _alive(pid)]
    # What each is: a live process (state S or R), or a dead one nothing has reaped yet (Z).
    listing = subprocess.run(
        ["ps", "-ww", "-o", "pid=,ppid=,pgid=,stat=,command=", "-p", ",".join(map(str, left))],
        capture_output=True, text=True,
    ).stdout
    raise AssertionError(f"processes still running: {left} of {pids} (shell, then grandchild)\n{listing}")


def _kill_leftovers(pidfile: Path) -> None:
    if not pidfile.exists():
        return
    for part in pidfile.read_text(encoding="utf-8").split():
        with suppress(ProcessLookupError, ValueError):
            os.kill(int(part), signal.SIGKILL)


def _set_grace(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    for module in (codex_runtime, gemini_runtime, process_module, runner_module):
        if hasattr(module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS"):
            monkeypatch.setattr(module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", seconds)


@pytest.fixture(autouse=True)
def _short_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_grace(monkeypatch, _ATTEMPTS[0][1])
    monkeypatch.setattr(gemini_runtime.sys, "platform", "darwin")


Probe = Callable[[Path, Path, float], Awaitable[object]]


async def _codex_probe(binary: Path, cwd: Path, deadline: float) -> object:
    return await codex_runtime.ensure_codex_ready(str(binary), cwd, dict(os.environ), deadline)


async def _agy_probe(binary: Path, cwd: Path, deadline: float) -> object:
    return await gemini_runtime.ensure_agy_ready(str(binary), cwd, dict(os.environ), deadline)


async def _snapshot_probe(binary: Path, cwd: Path, deadline: float) -> object:
    # The snapshot helper runs ``sys.executable -m ...``; the fake ignores its
    # arguments. Patched only for the duration of the call.
    original = sys.executable
    sys.executable = str(binary)
    try:
        return await runner_module._capture_repo_snapshot_with_deadline(
            cwd, deadline, include_head=False, use_metadata_fingerprints=False
        )
    finally:
        sys.executable = original


async def _review_scope_probe(binary: Path, cwd: Path, deadline: float) -> object:
    # The review-scope helper, like the snapshot helper, runs ``sys.executable -m ...``.
    from dobby_subagent_mcp.models import ReviewScope
    from dobby_subagent_mcp.review_scope import capture_review_scope_with_deadline

    commit = "a" * 40
    scope = ReviewScope(base="HEAD", base_commit=commit, merge_base=commit, head_commit=commit)
    original = sys.executable
    sys.executable = str(binary)
    try:
        return await capture_review_scope_with_deadline(cwd, scope, deadline)
    finally:
        sys.executable = original


_PROBES = {
    "codex_version": (_codex_probe, asyncio.TimeoutError, 'echo "codex-cli 0.171.0"'),
    "agy_version": (_agy_probe, asyncio.TimeoutError, 'echo "agy 1.5.24"'),
    "repo_snapshot": (
        _snapshot_probe,
        asyncio.TimeoutError,
        """echo '{"head_commit": null, "status_entries": [], "dirty_files": [], "path_fingerprints": {}}'""",
    ),
    "review_scope": (_review_scope_probe, asyncio.TimeoutError, "echo '{}'"),
}
# Helpers whose own git commands must die with them: their fakes leave a grandchild.
_GROUP_KILLED = {"repo_snapshot", "review_scope"}


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_name", sorted(_PROBES))
async def test_probe_succeeds_when_the_child_exits_promptly(tmp_path: Path, probe_name: str) -> None:
    probe, _timeout_error, success_body = _PROBES[probe_name]
    binary, _pidfile = _fake_binary(tmp_path, success_body + "\n")
    # Must not raise: the cleanup paths are only for cancel and timeout.
    await probe(binary, tmp_path, time.monotonic() + 10.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_name", sorted(_PROBES))
async def test_cancelled_probe_kills_its_child_then_reraises_the_same_cancel(
    tmp_path: Path, probe_name: str
) -> None:
    probe, _timeout_error, _success = _PROBES[probe_name]
    binary, pidfile = _hanging_binary(tmp_path, with_grandchild=probe_name in _GROUP_KILLED)
    try:
        task = asyncio.create_task(probe(binary, tmp_path, time.monotonic() + 10.0))
        pids = await _read_pids(pidfile, task)
        assert pids is not None, "the probe ended before the fake started"
        assert all(_alive(pid) for pid in pids)
        task.cancel("caller-cancel")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("caller-cancel",)
        await _assert_gone(pids)
    finally:
        _kill_leftovers(pidfile)


async def _attempt(
    probe: Probe, binary: Path, cwd: Path, pidfile: Path, timeout_error: type[BaseException], deadline_in: float
) -> tuple[asyncio.Task, list[int], float] | None:
    """Start the probe with a short deadline; None when the deadline passed before the fake started."""
    pidfile.unlink(missing_ok=True)
    deadline = time.monotonic() + deadline_in
    task = asyncio.create_task(probe(binary, cwd, deadline))
    pids = await _read_pids(pidfile, task)
    if pids is None:
        with pytest.raises(timeout_error):
            await task
        return None
    return task, pids, deadline


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_name", sorted(_PROBES))
async def test_timed_out_probe_kills_its_child(
    tmp_path: Path, probe_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, timeout_error, _success = _PROBES[probe_name]
    binary, pidfile = _hanging_binary(tmp_path, with_grandchild=probe_name in _GROUP_KILLED)
    try:
        for deadline_in, grace in _ATTEMPTS:
            _set_grace(monkeypatch, grace)
            started = await _attempt(probe, binary, tmp_path, pidfile, timeout_error, deadline_in)
            if started is None:
                continue
            task, pids, _deadline = started
            with pytest.raises(timeout_error):
                await task
            await _assert_gone(pids)
            return
        pytest.fail(_NEVER_STARTED)
    finally:
        _kill_leftovers(pidfile)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_name", sorted(_PROBES))
async def test_cancel_during_timeout_cleanup_still_kills_the_child(
    tmp_path: Path, probe_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, timeout_error, _success = _PROBES[probe_name]
    binary, pidfile = _hanging_binary(tmp_path, with_grandchild=probe_name in _GROUP_KILLED)
    try:
        for deadline_in, grace in _ATTEMPTS:
            _set_grace(monkeypatch, grace)
            started = await _attempt(probe, binary, tmp_path, pidfile, timeout_error, deadline_in)
            if started is None:
                continue
            task, pids, deadline = started
            # Land inside the SIGTERM grace the timeout path is waiting out (the
            # fake ignores SIGTERM, so only the SIGKILL escalation reaps it).
            await asyncio.sleep(max(0.0, deadline + grace / 2 - time.monotonic()))
            if task.done():
                # Woke only after the whole cleanup: inconclusive, but the
                # timeout path must still have reaped the child.
                with pytest.raises(timeout_error):
                    await task
                await _assert_gone(pids)
                continue
            task.cancel("caller-cancel")
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            assert caught.value.args == ("caller-cancel",)
            await _assert_gone(pids)
            return
        pytest.fail(_NEVER_STARTED)
    finally:
        _kill_leftovers(pidfile)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["timeout", "caller-cancel"])
async def test_a_spawn_that_fails_while_being_stopped_never_replaces_the_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    started = asyncio.Event()

    async def spawn_failing_on_cancel(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise OSError("spawn failed while being cancelled") from None

    monkeypatch.setattr(process_module.asyncio, "create_subprocess_exec", spawn_failing_on_cancel)
    monkeypatch.setattr(process_module, "_PROCESS_START_SETTLE_SECONDS", 0.05)
    deadline = time.monotonic() + (0.2 if stop == "timeout" else 30.0)
    task = asyncio.create_task(
        process_module._create_process_with_deadline(["fake"], tmp_path, dict(os.environ), deadline)
    )
    await started.wait()
    if stop == "timeout":
        with pytest.raises(asyncio.TimeoutError):
            await task
    else:
        task.cancel("caller-cancel")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("caller-cancel",)


def _slow_to_finish_starting(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Hold asyncio between forking a child and handing it over, as a loaded machine does."""
    loop = asyncio.get_running_loop()
    connect = loop.connect_write_pipe

    async def slow_connect(*args, **kwargs):  # type: ignore[no-untyped-def]
        await asyncio.sleep(seconds)
        return await connect(*args, **kwargs)

    monkeypatch.setattr(loop, "connect_write_pipe", slow_connect)


async def _stopped_by_deadline_while_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binary: Path, pidfile: Path
) -> tuple[asyncio.Task, list[int], float]:
    """A probe whose deadline passes one second before asyncio hands its running child over."""
    for deadline_in, _grace in _ATTEMPTS:
        with monkeypatch.context() as patch:
            _slow_to_finish_starting(patch, deadline_in + 1.0)
            started = await _attempt(_snapshot_probe, binary, tmp_path, pidfile, asyncio.TimeoutError, deadline_in)
            if started is not None:
                # The child was forked before the patch ends, so its launch keeps the delay.
                await asyncio.sleep(max(0.0, started[2] + 0.3 - time.monotonic()))
                return started
    pytest.fail(_NEVER_STARTED)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["cancel", "deadline"])
async def test_a_probe_stopped_while_its_child_is_still_starting_leaves_no_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """The child already runs, with a git command of its own, before Dobby holds it. Cancelling the start
    would kill only the child, and the rest of its process group would run on with nothing to stop it."""
    binary, pidfile = _hanging_binary(tmp_path, with_grandchild=True)
    _set_grace(monkeypatch, _ATTEMPTS[0][1])
    try:
        if stop == "deadline":
            task, pids, _deadline = await _stopped_by_deadline_while_starting(tmp_path, monkeypatch, binary, pidfile)
        else:
            _slow_to_finish_starting(monkeypatch, 1.0)
            task = asyncio.create_task(_snapshot_probe(binary, tmp_path, time.monotonic() + 30.0))
            pids = await _read_pids(pidfile, task)
            assert pids is not None, "the probe ended before the fake started"
            task.cancel("caller-cancel")
        with pytest.raises(asyncio.CancelledError if stop == "cancel" else asyncio.TimeoutError):
            await task
        await _assert_gone(pids)
    finally:
        _kill_leftovers(pidfile)


@pytest.mark.asyncio
async def test_a_second_cancel_while_the_child_is_still_starting_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary, pidfile = _hanging_binary(tmp_path, with_grandchild=True)
    _slow_to_finish_starting(monkeypatch, 1.0)
    _set_grace(monkeypatch, _ATTEMPTS[0][1])
    try:
        task = asyncio.create_task(_snapshot_probe(binary, tmp_path, time.monotonic() + 10.0))
        pids = await _read_pids(pidfile, task)
        assert pids is not None, "the probe ended before the fake started"
        task.cancel("caller-cancel")
        await asyncio.sleep(0.1)
        assert not task.done()
        task.cancel("again")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("caller-cancel",)
        await _assert_gone(pids)
    finally:
        _kill_leftovers(pidfile)


@pytest.mark.asyncio
async def test_a_cancel_while_a_timed_out_start_is_being_cleaned_up_reaches_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deadline passes first, then the caller gives up: the cancel is the answer, not the timeout."""
    binary, pidfile = _hanging_binary(tmp_path, with_grandchild=True)
    _set_grace(monkeypatch, _ATTEMPTS[0][1])
    try:
        task, pids, _deadline = await _stopped_by_deadline_while_starting(tmp_path, monkeypatch, binary, pidfile)
        assert not task.done()
        task.cancel("caller-cancel")
        await asyncio.sleep(0.1)
        task.cancel("again")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("caller-cancel",)
        await _assert_gone(pids)
    finally:
        _kill_leftovers(pidfile)
