"""Killing a worker's session process group: SIGTERM to the whole group first, and no late kills.

Workers run in their own session, so their pid is also their process group.
Stopping one sends SIGTERM to every member (a git child holding index.lock
gets to clean up), waits the grace period, then SIGKILLs whatever is left.
Once Dobby has SIGKILLed a group, or the worker has been reaped, the
backstops never signal that number again: it may by then lead an unrelated
group.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

import dobby_subagent_mcp.binaries as binaries_module
import dobby_subagent_mcp.process as process_module
import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp.models import InvocationRequest, ToolName
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from stop_harness import init_repo, kill_group_quietly, make_fake_bins, make_fake_codex_home, pid_alive, wait_for

_GRACE = 0.6

# A session leader with two children in its group. Child A records the
# SIGTERM it receives, child B ignores SIGTERM unless told otherwise.
_GROUP_SCRIPT = r"""
import os, signal, subprocess, sys, time
marker, leader_ignores, b_ignores = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
child_a = (
    "import os, signal, sys, time\n"
    "def h(n, f):\n"
    "    open(sys.argv[1], 'a').write('A got SIGTERM\\n')\n"
    "    os._exit(0)\n"
    "signal.signal(signal.SIGTERM, h)\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)
child_b = (
    "import signal, sys, time\n"
    + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if b_ignores else "")
    + "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)
a = subprocess.Popen([sys.executable, "-I", "-c", child_a, marker], stdout=subprocess.PIPE, text=True)
b = subprocess.Popen([sys.executable, "-I", "-c", child_b], stdout=subprocess.PIPE, text=True)
a.stdout.readline(); b.stdout.readline()
if leader_ignores:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(a.pid, b.pid, flush=True)
time.sleep(60)
"""


async def _spawn_group(tmp_path: Path, *, leader_ignores: bool, b_ignores: bool):
    marker = tmp_path / "marker"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        _GROUP_SCRIPT,
        str(marker),
        "1" if leader_ignores else "0",
        "1" if b_ignores else "0",
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert process.stdout is not None
    line = await asyncio.wait_for(process.stdout.readline(), timeout=20)
    child_a, child_b = (int(part) for part in line.split())
    return process, marker, child_a, child_b


@pytest.fixture
def recorded_killpg(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def recording(pgid: int, sig: int) -> None:
        calls.append((pgid, sig))
        real_killpg(pgid, sig)

    monkeypatch.setattr(process_module.os, "killpg", recording)
    return calls


async def _finishes_within(attempt, bound: float, attempts: int = 3) -> None:  # type: ignore[no-untyped-def]
    """Run ``attempt(root)`` until one takes less than ``bound`` seconds.

    A loaded machine can slow a correct escalation past the bound, so a slow
    attempt is inconclusive; code that waits too long misses every time.
    """
    elapsed: list[float] = []
    for index in range(attempts):
        elapsed.append(await attempt(index))
        if elapsed[-1] < bound:
            return
    pytest.fail(f"never finished within {bound}s: {elapsed}")


@pytest.mark.asyncio
async def test_the_whole_group_gets_sigterm_then_sigkill_after_the_grace(
    tmp_path: Path, recorded_killpg: list[tuple[int, int]]
) -> None:
    async def attempt(index: int) -> float:
        recorded_killpg.clear()
        root = tmp_path / str(index)
        root.mkdir()
        process, marker, child_a, child_b = await _spawn_group(root, leader_ignores=False, b_ignores=True)
        try:
            started = time.monotonic()
            await process_module._terminate_process(process, timeout=_GRACE, kill_process_group=True)
            elapsed = time.monotonic() - started

            # A non-leader member got SIGTERM: the group was signalled, not only the leader.
            assert marker.read_text(encoding="utf-8") == "A got SIGTERM\n"
            assert process.returncode == -signal.SIGTERM
            # B ignored SIGTERM and held the group for the whole grace, then got SIGKILL.
            assert elapsed >= _GRACE - 0.05
            wait_for(lambda: not pid_alive(child_b), 5)
            assert [sig for _pgid, sig in recorded_killpg if sig != 0] == [signal.SIGTERM, signal.SIGKILL]
            assert {pgid for pgid, _sig in recorded_killpg} == {process.pid}
            assert process_module._group_finished(process) is True
            return elapsed
        finally:
            kill_group_quietly(process.pid)
            for pid in (child_a, child_b):
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)

    # ...and no longer than the grace plus the post-kill wait.
    await _finishes_within(attempt, _GRACE + 0.35)


@pytest.mark.asyncio
async def test_a_group_that_exits_on_sigterm_is_never_sigkilled(
    tmp_path: Path, recorded_killpg: list[tuple[int, int]]
) -> None:
    process, marker, child_a, child_b = await _spawn_group(tmp_path, leader_ignores=False, b_ignores=False)
    try:
        started = time.monotonic()
        await process_module._terminate_process(process, timeout=5.0, kill_process_group=True)

        assert time.monotonic() - started < 2.5
        assert marker.read_text(encoding="utf-8") == "A got SIGTERM\n"
        # killpg(pgid, 0) stops finding a member that is still exiting, while
        # kill(pid, 0) still does: the group counts as empty a moment before
        # the member's pid is gone.
        wait_for(lambda: not pid_alive(child_b), 5)
        # The group emptied within the grace: no SIGKILL for a number that may be reused.
        assert signal.SIGKILL not in [sig for _pgid, sig in recorded_killpg]
        assert recorded_killpg[0] == (process.pid, signal.SIGTERM)
    finally:
        kill_group_quietly(process.pid)


@pytest.mark.asyncio
async def test_a_leader_that_ignores_sigterm_is_killed_with_its_group(
    tmp_path: Path, recorded_killpg: list[tuple[int, int]]
) -> None:
    process, marker, child_a, child_b = await _spawn_group(tmp_path, leader_ignores=True, b_ignores=True)
    try:
        await process_module._terminate_process(process, timeout=_GRACE, kill_process_group=True)

        # The escalation waits only briefly for the reaping, which may lag on
        # a loaded machine; the signal that ended the leader is what counts.
        await asyncio.wait_for(process.wait(), timeout=10)
        assert process.returncode == -signal.SIGKILL
        assert marker.read_text(encoding="utf-8") == "A got SIGTERM\n"
        wait_for(lambda: not pid_alive(child_b), 5)
        assert [sig for _pgid, sig in recorded_killpg if sig != 0] == [signal.SIGTERM, signal.SIGKILL]
    finally:
        kill_group_quietly(process.pid)


@pytest.mark.asyncio
async def test_a_leader_killed_with_its_group_is_not_killed_again_on_its_own(
    tmp_path: Path, recorded_killpg: list[tuple[int, int]]
) -> None:
    """Popen.kill() polls before it signals, and that waitpid can reap the dying
    leader ahead of asyncio's child watcher, which then reports exit status 255.
    So once the group SIGKILL is delivered, the leader is only waited for."""
    process, _marker, _a, child_b = await _spawn_group(tmp_path, leader_ignores=True, b_ignores=True)
    direct_kills: list[int] = []
    real_kill = process.kill

    def recording_kill() -> None:
        direct_kills.append(process.pid)
        real_kill()

    process.kill = recording_kill  # type: ignore[method-assign]
    try:
        await process_module._terminate_process(process, timeout=_GRACE, kill_process_group=True)

        assert [sig for _pgid, sig in recorded_killpg if sig != 0] == [signal.SIGTERM, signal.SIGKILL]
        assert direct_kills == []
        # Generous: the reaping, not the signal, may lag on a loaded machine.
        await asyncio.wait_for(process.wait(), timeout=10)
        assert process.returncode == -signal.SIGKILL
        wait_for(lambda: not pid_alive(child_b), 5)
    finally:
        kill_group_quietly(process.pid)


@pytest.mark.asyncio
async def test_a_group_dobby_already_killed_is_never_signalled_again(
    tmp_path: Path, recorded_killpg: list[tuple[int, int]]
) -> None:
    process, _marker, _a, child_b = await _spawn_group(tmp_path, leader_ignores=True, b_ignores=True)
    try:
        process_module._kill_process_group(process)
        assert recorded_killpg == [(process.pid, signal.SIGKILL)]

        await process_module._terminate_process(process, timeout=_GRACE, kill_process_group=True)
        process_module._kill_process_group(process)
        process_module._backstop_kill_process_group(process)

        assert recorded_killpg == [(process.pid, signal.SIGKILL)]
        assert process.returncode == -signal.SIGKILL
    finally:
        kill_group_quietly(process.pid)


@pytest.mark.asyncio
async def test_without_a_group_only_the_leader_is_signalled(
    tmp_path: Path, recorded_killpg: list[tuple[int, int]]
) -> None:
    process = await asyncio.create_subprocess_exec(sys.executable, "-I", "-c", "import time; time.sleep(60)")
    await process_module._terminate_process(process, timeout=_GRACE, kill_process_group=False)
    assert process.returncode == -signal.SIGTERM
    assert recorded_killpg == []


@pytest.mark.asyncio
async def test_a_missing_group_falls_back_to_terminating_the_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker that is not a group leader cannot be signalled as a group; its leader still is."""

    def no_group(pgid: int, sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(process_module.os, "killpg", no_group)
    process = await asyncio.create_subprocess_exec(sys.executable, "-I", "-c", "import time; time.sleep(60)")
    try:
        await process_module._terminate_process(process, timeout=_GRACE, kill_process_group=True)
        assert process.returncode == -signal.SIGTERM
    finally:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()


# ----------------------------------------------------------------- backstops


class _Reaped:
    """A worker the event loop already reaped, whose pid now belongs to someone else."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode = 0


def test_the_backstop_never_signals_a_reaped_worker_whose_pid_was_reused() -> None:
    stranger = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        process_module._backstop_kill_process_group(_Reaped(stranger.pid))
        time.sleep(0.1)
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait(timeout=5)


@pytest.mark.asyncio
async def test_the_backstop_kills_an_unreaped_worker_group_exactly_once(
    recorded_killpg: list[tuple[int, int]]
) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c", "import time; time.sleep(60)", start_new_session=True
    )
    process_module._backstop_kill_process_group(process)
    await asyncio.wait_for(process.wait(), timeout=5)
    process_module._backstop_kill_process_group(process)

    assert process.returncode == -signal.SIGKILL
    assert recorded_killpg == [(process.pid, signal.SIGKILL)]


def test_the_group_kill_ignores_impossible_pids(recorded_killpg: list[tuple[int, int]]) -> None:
    class _NoPid:
        pid = None
        returncode = None

    class _Init:
        pid = 1
        returncode = None

    process_module._kill_process_group(_NoPid())
    process_module._kill_process_group(_Init())
    assert recorded_killpg == []


@pytest.mark.asyncio
@pytest.mark.parametrize("silence", ["0", "30"])
async def test_a_run_never_signals_the_worker_group_after_the_helper_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded_killpg: list[tuple[int, int]], silence: str
) -> None:
    """The runner's finally-block backstop fires only for a group nothing handled yet.

    Before, it SIGKILLed the worker's pid again after every run, however long
    after the worker was reaped.
    """
    repo = init_repo(tmp_path / "repo")
    bins = make_fake_bins(tmp_path / "bin")
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", silence)
    assets = Path(runner_module.__file__).resolve().parent / "assets"
    runner = DobbyRunner(
        prompts_root=assets / "prompts",
        worker_schema_path=assets / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets),
        codex_binary=str(bins["codex"]),
    )
    helper_returned: list[int] = []
    real_helper = runner_module._execute_process_with_streaming_logs

    async def watched(*args, **kwargs):  # type: ignore[no-untyped-def]
        try:
            return await real_helper(*args, **kwargs)
        finally:
            helper_returned.append(len(recorded_killpg))

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", watched)
    request = InvocationRequest(provider="codex", model="gpt-fake", prompt="p", repo_root=str(repo))
    task = asyncio.create_task(runner.run(ToolName.PLAN, request))
    run_dir = await asyncio.to_thread(
        wait_for, lambda: next(iter((repo / ".dobby" / "runs").glob("*/fake-worker.json")), None), 30
    )
    worker = json.loads(run_dir.read_text(encoding="utf-8"))
    try:
        if silence == "0":
            await asyncio.wait_for(task, timeout=30)
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert helper_returned and recorded_killpg[helper_returned[0]:] == []
        assert recorded_killpg.count((worker["pgid"], signal.SIGKILL)) <= 1
        # The group kill has landed, but the grandchild may still be exiting.
        wait_for(lambda: not pid_alive(worker["grandchild_pid"]), 5)
    finally:
        kill_group_quietly(worker["pgid"])
        with suppress(ProcessLookupError):
            os.kill(worker["grandchild_pid"], signal.SIGKILL)


@pytest.mark.asyncio
async def test_a_streaming_helper_that_fails_still_leaves_no_worker_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's own backstop kills a group the failed helper never stopped."""
    repo = init_repo(tmp_path / "repo")
    spawned: list[asyncio.subprocess.Process] = []

    async def spawn(argv, cwd, env, deadline, *, start_new_session=False):  # type: ignore[no-untyped-def]
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            "import time; time.sleep(60)",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=start_new_session,
        )
        spawned.append(process)
        return process

    async def broken(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("streaming helper failed")

    monkeypatch.setattr(runner_module, "_create_process_with_deadline", spawn)
    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", broken)
    assets = Path(runner_module.__file__).resolve().parent / "assets"
    runner = DobbyRunner(
        prompts_root=assets / "prompts",
        worker_schema_path=assets / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets),
    )
    request = InvocationRequest(provider="codex", model="gpt-fake", prompt="p", repo_root=str(repo))
    try:
        with pytest.raises(RuntimeError, match="^streaming helper failed$"):
            await runner.run(ToolName.PLAN, request)
        (process,) = spawned
        await asyncio.wait_for(process.wait(), timeout=5)
        assert process.returncode == -signal.SIGKILL
    finally:
        for process in spawned:
            if process.returncode is None:
                kill_group_quietly(process.pid)
                await process.wait()


@pytest.mark.asyncio
async def test_a_missing_timeout_still_bounds_the_group_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded_killpg: list[tuple[int, int]]
) -> None:
    monkeypatch.setattr(process_module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", 0.3)

    async def attempt(index: int) -> float:
        root = tmp_path / str(index)
        root.mkdir()
        process, _marker, _a, _b = await _spawn_group(root, leader_ignores=True, b_ignores=True)
        try:
            started = time.monotonic()
            await process_module._terminate_process(process, timeout=None, kill_process_group=True)
            elapsed = time.monotonic() - started
            assert elapsed >= 0.25
            await asyncio.wait_for(process.wait(), timeout=10)
            assert process.returncode == -signal.SIGKILL
            return elapsed
        finally:
            kill_group_quietly(process.pid)

    await _finishes_within(attempt, 0.65)


@pytest.mark.asyncio
async def test_a_group_still_alive_at_the_deadline_has_not_emptied(monkeypatch: pytest.MonkeyPatch) -> None:
    """The grace ends at the deadline itself: no further poll once it is reached."""
    probes: list[int] = []

    def probe(process, sig: int = signal.SIGKILL) -> bool:  # type: ignore[no-untyped-def]
        probes.append(sig)
        # Members remain for two probes, then the group empties.
        return len(probes) < 3

    monkeypatch.setattr(process_module, "_kill_process_group", probe)
    monkeypatch.setattr(process_module, "time", SimpleNamespace(monotonic=lambda: 100.0))

    assert await process_module._group_emptied_by(object(), 100.0) is False
    assert probes == [0]


@pytest.mark.asyncio
async def test_a_group_dobby_finished_counts_as_empty_without_a_probe(recorded_killpg: list[tuple[int, int]]) -> None:
    """A finished group's number may lead another group by now: it is neither
    probed nor waited on, and reports no live members."""

    class _Finished:
        pid = 2**22 + 12345
        returncode = None

    process = _Finished()
    process_module._mark_group_finished(process)

    started = time.monotonic()
    assert await process_module._group_emptied_by(process, started + 1.0) is True
    assert time.monotonic() - started < 0.5
    assert recorded_killpg == []


class _NoWait:
    pid = None

    def __init__(self, returncode: int | None) -> None:
        self.returncode = returncode


@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [None, 0])
async def test_a_leader_without_wait_counts_as_exited_only_with_a_returncode(returncode: int | None) -> None:
    exited = await process_module._leader_exited_by(_NoWait(returncode), time.monotonic() + 0.1)
    assert exited is (returncode is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("exits", [True, False])
async def test_a_leader_counts_as_exited_only_once_its_wait_returns(exits: bool) -> None:
    """A leader still running at the deadline has not exited. That matters where
    its group cannot be probed (no group to signal, as in the not-a-leader
    fallback): the probe then reports the group empty, so a leader taken for
    exited would skip the SIGKILL attempt and the wait for it."""

    class _Leader:
        pid = None
        returncode = None

        async def wait(self) -> int:
            if not exits:
                await asyncio.Event().wait()
            self.returncode = 0
            return 0

    exited = await process_module._leader_exited_by(_Leader(), time.monotonic() + 0.05)

    assert exited is exits


@pytest.mark.asyncio
async def test_the_escalation_waits_for_the_leader_it_sigkilled() -> None:
    """The caller gets the leader back reaped, with its exit status, not merely signalled."""

    class _IgnoresSigterm:
        pid = None  # no group to signal: the leader is killed on its own
        returncode = None
        killed = False

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            self.killed = True

        async def wait(self) -> int:
            while not self.killed:
                await asyncio.sleep(0.005)
            self.returncode = -signal.SIGKILL
            return self.returncode

    process = _IgnoresSigterm()

    await process_module._terminate_process_group(process, 0.05)

    assert process.killed is True
    assert process.returncode == -signal.SIGKILL


@pytest.mark.asyncio
async def test_a_leader_without_its_own_group_that_ignores_sigterm_is_still_killed() -> None:
    """With no group to signal, the escalation falls back to the leader for SIGKILL as it does for SIGTERM."""
    # No session of its own, so killpg on its pid finds no group (and never
    # reaches pytest's, which this child shares).
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)",
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        assert await asyncio.wait_for(process.stdout.readline(), timeout=30) == b"ready\n"

        await process_module._terminate_process_group(process, 0.1)

        # Generous: the reaping, not the signal, may lag on a loaded machine.
        await asyncio.wait_for(process.wait(), timeout=10)
        assert process.returncode == -signal.SIGKILL
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["live", "finished", "reaped"])
async def test_the_cancel_backstop_only_stops_a_group_nothing_stopped(
    recorded_killpg: list[tuple[int, int]], state: str
) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c", "import time; time.sleep(60)", start_new_session=True
    )
    try:
        if state == "finished":
            process_module._mark_group_finished(process)
        elif state == "reaped":
            process.kill()
            await process.wait()

        await process_module._backstop_terminate_process(process)

        if state == "live":
            assert recorded_killpg[0] == (process.pid, signal.SIGTERM)
            assert process.returncode == -signal.SIGTERM
        else:
            assert recorded_killpg == []
    finally:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()


# ------------------------------------------------------------ version probes

# (deadline, SIGTERM grace) per attempt. Starting the fake can outlast a short
# deadline on a loaded machine; such an attempt proves nothing and is retried.
_PROBE_ATTEMPTS = ((0.5, 0.2), (2.0, 0.5), (8.0, 1.0))


@pytest.mark.asyncio
async def test_a_timed_out_version_probe_stays_in_dobbys_group_and_is_stopped_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded_killpg: list[tuple[int, int]]
) -> None:
    """The CLI ``--version`` probe is a short-lived helper, not a worker: it stays
    in Dobby's own process group, so a signal to Dobby's group reaches it too,
    and a probe that outlives its deadline is stopped by signalling it alone.
    No group carries its pid as a number while it runs, and once it is reaped
    that number may lead an unrelated group."""
    report = tmp_path / "probe"
    binary = tmp_path / "fake-cli"
    binary.write_text(
        f"#!{sys.executable} -I\n"
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"with open({str(report)!r}, 'w') as handle:\n"
        "    handle.write(f'{os.getpid()} {os.getpgrp()}\\n')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    communicated: list[bool] = []
    real_communicate = binaries_module._communicate_with_deadline

    async def watched(*args, **kwargs):  # type: ignore[no-untyped-def]
        # Passed through untouched, so the helper's own defaults apply.
        communicated.append(True)
        return await real_communicate(*args, **kwargs)

    monkeypatch.setattr(binaries_module, "_communicate_with_deadline", watched)
    pids: list[int] = []
    try:
        for deadline_in, grace in _PROBE_ATTEMPTS:
            monkeypatch.setattr(process_module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", grace)
            report.unlink(missing_ok=True)
            communicated.clear()
            recorded_killpg.clear()
            with pytest.raises(asyncio.TimeoutError):
                await binaries_module.ensure_minimum_version(
                    str(binary),
                    minimum=(0, 0, 1),
                    product="fake-cli",
                    missing_message="fake-cli is missing",
                    cwd=tmp_path,
                    env={"PATH": "/usr/bin:/bin"},
                    deadline=time.monotonic() + deadline_in,
                )
            text = report.read_text(encoding="utf-8") if report.exists() else ""
            if text.endswith("\n"):
                pids.append(int(text.split()[0]))
            if not text.endswith("\n") or not communicated:
                # The deadline passed before the probe was running: inconclusive.
                continue
            pid, pgid = (int(part) for part in text.split())
            assert pgid == os.getpgrp()
            assert recorded_killpg == []
            wait_for(lambda probe=pid: not pid_alive(probe), 5)
            return
        pytest.fail(f"the fake CLI never ran within the longest deadline ({_PROBE_ATTEMPTS[-1][0]} s)")
    finally:
        for leftover in pids:
            with suppress(ProcessLookupError):
                os.kill(leftover, signal.SIGKILL)
