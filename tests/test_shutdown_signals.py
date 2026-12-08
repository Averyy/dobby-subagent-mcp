"""Stopping the Dobby server: signals, stdin EOF, MCP cancels and cancel_run.

The first half drives ``ShutdownCoordinator`` in process with real fake
workers. The second half runs the real stdio server in its own session (as an
MCP client does) and checks what each way of stopping leaves behind: no
worker or grandchild, no private runtime (the Gemini keychain link unlinked,
never followed), and a final ``stop_reason: cancelled`` result.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

import dobby_subagent_mcp.process as process_module
import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp import ownership, shutdown
from dobby_subagent_mcp.background_runs import CANCEL_RUN_REASON, BackgroundRunManager
from dobby_subagent_mcp.models import InvocationRequest, ToolName
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    CLIENT_CANCEL_REASON,
    DobbyRunner,
)
from stop_harness import (
    MODELS,
    PACKAGE_PARENT,
    DobbyServer,
    init_repo,
    kill_group_quietly,
    make_fake_bins,
    make_fake_codex_home,
    pid_alive,
    wait_for,
    worker_state,
)

GEMINI_ONLY_ON_MACOS = pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
PROVIDERS = ["codex", pytest.param("gemini", marks=GEMINI_ONLY_ON_MACOS)]

# The module's `outcomes` fixture runs every real shutdown scenario once; a
# second worker process would run them all again.
pytestmark = pytest.mark.xdist_group("shutdown-signals")


# ====================================================== in-process coordinator


class _Exit:
    """Stands in for os._exit: records each call and the thread it came from."""

    def __init__(self, on_exit=None) -> None:  # type: ignore[no-untyped-def]
        self.calls: list[tuple[int, str]] = []
        self._on_exit = on_exit

    def __call__(self, code: int) -> None:
        self.calls.append((code, threading.current_thread().name))
        if self._on_exit is not None:
            self._on_exit()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = init_repo(tmp_path / "repo")
    bins = make_fake_bins(tmp_path / "bin")
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", "60")
    assets = Path(runner_module.__file__).resolve().parent / "assets"
    runner = DobbyRunner(
        prompts_root=assets / "prompts",
        worker_schema_path=assets / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets),
        codex_binary=str(bins["codex"]),
        agy_binary=str(bins["agy"]),
    )
    groups: list[int] = []
    yield repo, runner, BackgroundRunManager(runner), groups
    for pgid in groups:
        kill_group_quietly(pgid)


def _request(repo: Path) -> InvocationRequest:
    return InvocationRequest(provider="codex", model="gpt-fake", prompt="p", repo_root=str(repo))


async def _workers(repo: Path, count: int, groups: list[int]) -> dict[str, dict]:
    def ready():  # type: ignore[no-untyped-def]
        found = {path.parent.name: worker_state(path.parent) for path in (repo / ".dobby" / "runs").glob("*/fake-worker.json")}
        return found if len(found) == count and all(found.values()) else None

    states = await asyncio.to_thread(wait_for, ready, 30)
    groups.extend(state["pgid"] for state in states.values())
    return states


def _result(repo: Path, task_id: str) -> dict:
    return json.loads((repo / ".dobby" / "runs" / task_id / "result.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_shutdown_stops_direct_and_background_runs_and_exits_once(world) -> None:
    repo, runner, background, groups = world
    direct = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo)))
    handle = background.start(runner.prepare(ToolName.PLAN, _request(repo)))
    states = await _workers(repo, 2, groups)
    roots = {run.task_id: run.private_root for run in runner.active_runs()}
    exits = _Exit()
    probes: list[bool] = []
    coordinator = shutdown.ShutdownCoordinator(
        runner, background, exit_process=exits, kill_probes=lambda: probes.append(True)
    )

    started = time.monotonic()
    coordinator.request("Dobby server stopped (SIGTERM)", 143)
    # Every worker group is SIGKILLed synchronously, before anything awaits.
    assert all(process_module._group_finished(run.process) for run in runner.active_runs())
    coordinator.request("Dobby server stopped (SIGINT)", 130)
    await asyncio.wait_for(coordinator.wait(), timeout=10)

    assert time.monotonic() - started < shutdown.TASK_WAIT_SECONDS + 1.0
    assert exits.calls == [(143, threading.current_thread().name)]
    assert probes == [True]
    assert coordinator.reason == "Dobby server stopped (SIGTERM)"
    assert direct.done() and background.get(repo, handle.task_id).state.value == "finished"
    for task_id, state in states.items():
        result = _result(repo, task_id)
        assert (result["result_state"], result["stop_reason"]) == ("final", "cancelled")
        assert result["summary"] == "Dobby server stopped (SIGTERM)"
        assert not os.path.lexists(roots[task_id])
        assert not pid_alive(state["pid"])
        await asyncio.to_thread(wait_for, lambda state=state: not pid_alive(state["grandchild_pid"]), 5)
    assert runner.active_runs() == []


@pytest.mark.asyncio
async def test_shutdown_waits_no_longer_than_its_cap_for_a_stubborn_run(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, runner, background, _groups = world
    release = threading.Event()

    async def stubborn(spec, *, event_sink=None):  # type: ignore[no-untyped-def]
        while not release.is_set():
            with suppress(asyncio.CancelledError):
                await asyncio.sleep(0.01)

    monkeypatch.setattr(runner, "run_resolved", stubborn)
    spec = runner.prepare(ToolName.PLAN, _request(repo))
    handle = background.start(spec)
    await asyncio.sleep(0.05)
    exits = _Exit()
    coordinator = shutdown.ShutdownCoordinator(
        runner, background, exit_process=exits, task_wait_seconds=0.3, kill_probes=lambda: None
    )
    try:
        started = time.monotonic()
        coordinator.request("Dobby server stopped (SIGHUP)", 129)
        await asyncio.wait_for(coordinator.wait(), timeout=5)
        elapsed = time.monotonic() - started

        assert 0.25 <= elapsed < 1.5
        assert [code for code, _thread in exits.calls] == [129]
        result = _result(repo, handle.task_id)
        assert (result["result_state"], result["summary"]) == ("final", "Dobby server stopped (SIGHUP)")
    finally:
        release.set()
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_the_watchdog_cleans_up_and_exits_when_the_loop_wedges(world, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, runner, background, groups = world
    unwedge = threading.Event()

    async def wedging(spec, *, event_sink=None):  # type: ignore[no-untyped-def]
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            # Blocks the event loop thread itself, as a hung syscall would.
            unwedge.wait(10)
            raise

    direct = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo)))
    states = await _workers(repo, 1, groups)
    (task_id,) = states
    root = runner.active_run(task_id).private_root
    monkeypatch.setattr(background._runner, "run_resolved", wedging)
    background.start(runner.prepare(ToolName.PLAN, _request(repo)))
    await asyncio.sleep(0.05)

    seen_at_exit: dict[str, object] = {}

    def at_exit() -> None:
        seen_at_exit.update(runtime=os.path.lexists(root), result=_result(repo, task_id))
        unwedge.set()

    exits = _Exit(at_exit)
    coordinator = shutdown.ShutdownCoordinator(
        runner, background, exit_process=exits, task_wait_seconds=5.0, watchdog_seconds=0.4,
        kill_probes=lambda: None,
    )
    coordinator.request("Dobby server stopped (SIGTERM)", 143)
    await asyncio.wait_for(coordinator.wait(), timeout=10)

    # Exactly one exit, from the watchdog, after it removed the runtime and
    # wrote the result the wedged loop never got to.
    assert exits.calls == [(143, "dobby-shutdown-watchdog")]
    assert seen_at_exit["runtime"] is False
    assert seen_at_exit["result"]["summary"] == "Dobby server stopped (SIGTERM)"
    assert seen_at_exit["result"]["result_state"] == "final"
    # The watchdog's SIGKILL may leave the worker unreaped and still exiting.
    await asyncio.to_thread(wait_for, lambda: not pid_alive(states[task_id]["pid"]), 5)
    with suppress(asyncio.CancelledError):
        await direct


@pytest.mark.asyncio
async def test_a_finished_shutdown_never_lets_the_watchdog_fire(world) -> None:
    _repo, runner, background, _groups = world
    exits = _Exit()
    probes: list[str] = []
    coordinator = shutdown.ShutdownCoordinator(
        runner, background, exit_process=exits, watchdog_seconds=0.2,
        kill_probes=lambda: probes.append(threading.current_thread().name),
    )
    coordinator.request("Dobby server stopped (SIGTERM)", 143)
    await asyncio.wait_for(coordinator.wait(), timeout=5)
    await asyncio.sleep(0.4)
    assert [code for code, _thread in exits.calls] == [143]
    assert probes == [threading.current_thread().name]


@pytest.mark.asyncio
async def test_each_stopped_run_is_finalized_with_the_shutdown_reason() -> None:
    """The runner falls back to this reason for a run that recorded none of its own."""
    finalized: list[str] = []

    class _Run:
        task = None
        task_id = "run"

    class _Runner:
        def active_runs(self) -> list[_Run]:
            return [_Run()]

        def stop_runs(self, runs, reason) -> None:  # type: ignore[no-untyped-def]
            pass

        def kill_worker_groups(self, runs) -> None:  # type: ignore[no-untyped-def]
            pass

        def finalize_stopped_run(self, run, reason, *, lock_timeout=-1) -> bool:  # type: ignore[no-untyped-def]
            finalized.append(reason)
            return True

    class _Background:
        def pending_runs(self) -> list:
            return []

    exits = _Exit()
    runner, background = _Runner(), _Background()
    coordinator = shutdown.ShutdownCoordinator(runner, background, exit_process=exits, kill_probes=lambda: None)
    coordinator.request("Dobby server stopped (SIGTERM)", 143)
    await asyncio.wait_for(coordinator.wait(), timeout=5)

    assert finalized == ["Dobby server stopped (SIGTERM)"]
    assert [code for code, _thread in exits.calls] == [143]


@pytest.mark.asyncio
async def test_a_shutdown_with_no_wait_left_finalizes_without_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the clock exactly at the deadline the shutdown never waits on a run, even one ignoring its cancel."""
    release = asyncio.Event()

    async def ignores_cancellation() -> None:
        while not release.is_set():
            with suppress(asyncio.CancelledError):
                await release.wait()

    stubborn = asyncio.create_task(ignores_cancellation())
    await asyncio.sleep(0)
    finalized: list[str] = []

    class _Run:
        task = stubborn
        task_id = "run"

    class _Runner:
        def active_runs(self) -> list[_Run]:
            return [_Run()]

        def stop_runs(self, runs, reason) -> None:  # type: ignore[no-untyped-def]
            pass

        def kill_worker_groups(self, runs) -> None:  # type: ignore[no-untyped-def]
            pass

        def finalize_stopped_run(self, run, reason, *, lock_timeout=-1) -> bool:  # type: ignore[no-untyped-def]
            finalized.append(reason)
            return True

    class _Background:
        def pending_runs(self) -> list:
            return []

    loop = asyncio.get_running_loop()
    real_time = loop.time
    frozen = real_time()
    frozen_reads: list[float] = []

    def clock() -> float:
        # The shutdown's first two reads (its deadline, then the loop test)
        # see one instant; everything else, the event loop included, runs on
        # real time.
        if sys._getframe(1).f_code.co_name == "_shutdown" and len(frozen_reads) < 2:
            frozen_reads.append(frozen)
            return frozen
        return real_time()

    monkeypatch.setattr(loop, "time", clock)
    real_wait = asyncio.wait
    waits: list[float | None] = []

    async def recording_wait(fs, *, timeout=None, **kwargs):  # type: ignore[no-untyped-def]
        waits.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    monkeypatch.setattr(shutdown.asyncio, "wait", recording_wait)
    exits = _Exit()
    coordinator = shutdown.ShutdownCoordinator(
        _Runner(), _Background(), exit_process=exits, task_wait_seconds=0.0, kill_probes=lambda: None
    )
    try:
        coordinator.request("Dobby server stopped (SIGTERM)", 143)
        await asyncio.wait_for(coordinator.wait(), timeout=5)
    finally:
        release.set()
        await stubborn

    assert len(frozen_reads) == 2
    assert waits == []
    assert finalized == ["Dobby server stopped (SIGTERM)"]


_ABANDONED_SHUTDOWN = r"""
import asyncio

from dobby_subagent_mcp import shutdown


async def stubborn():
    while True:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass


class Run:
    task_id = "stubborn"

    def __init__(self, task):
        self.task = task


class Runner:
    def __init__(self, runs):
        self.runs = runs

    def active_runs(self):
        return self.runs

    def stop_runs(self, runs, reason):
        pass

    def kill_worker_groups(self, runs):
        pass

    def finalize_stopped_run(self, run, reason, *, lock_timeout=-1):
        return True


class Background:
    def pending_runs(self):
        return []


async def main():
    run = Run(asyncio.create_task(stubborn()))
    coordinator = shutdown.ShutdownCoordinator(
        Runner([run]), Background(), exit_process=lambda code: None,
        task_wait_seconds=60, watchdog_seconds=60, kill_probes=lambda: None,
    )
    coordinator.request("stop", 0)
    await asyncio.sleep(0.05)


# The loop stops with the shutdown still waiting on the stubborn run, and the
# interpreter leaves: nothing but the watchdog thread could hold it open.
asyncio.new_event_loop().run_until_complete(main())
"""


def test_the_shutdown_watchdog_never_keeps_the_interpreter_alive(tmp_path: Path) -> None:
    """The watchdog is a backstop for a wedged loop, not a reason to stay up:
    an interpreter that is leaving anyway must not wait out its timer."""
    env = {key: value for key, value in os.environ.items() if key not in {"VIRTUAL_ENV", "PYTHONPATH"}}
    env.update(PYTHONPATH=str(PACKAGE_PARENT), PYTHONDONTWRITEBYTECODE="1", HOME=str(tmp_path))
    started = time.monotonic()

    completed = subprocess.run(
        [sys.executable, "-c", _ABANDONED_SHUTDOWN], env=env, capture_output=True, text=True, timeout=20
    )

    assert completed.returncode == 0, completed.stderr
    assert time.monotonic() - started < 10


class _FakeStdioServer:
    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour

    async def run_stdio_async(self) -> None:
        if self.behaviour == "eof":
            return
        if self.behaviour == "crash":
            raise RuntimeError("transport broke")
        if self.behaviour == "cancelled":
            raise asyncio.CancelledError
        await asyncio.sleep(3600)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("behaviour", "code", "reason"),
    [
        ("eof", 0, shutdown.STDIN_CLOSED_REASON),
        ("cancelled", 0, shutdown.STDIN_CLOSED_REASON),
        ("crash", 1, "Dobby server stopped (the stdio transport failed: RuntimeError('transport broke'))"),
        ("signal", 143, "Dobby server stopped (SIGTERM)"),
    ],
)
async def test_serving_ends_in_exactly_one_shutdown(world, behaviour: str, code: int, reason: str) -> None:
    _repo, runner, background, _groups = world
    exits = _Exit()
    coordinator = shutdown.ShutdownCoordinator(runner, background, exit_process=exits, kill_probes=lambda: None)
    if behaviour == "signal":
        asyncio.get_running_loop().call_later(0.05, coordinator.request, shutdown.signal_reason(signal.SIGTERM), 143)

    await asyncio.wait_for(shutdown.serve(_FakeStdioServer(behaviour), coordinator), timeout=10)

    assert [exit_code for exit_code, _thread in exits.calls] == [code]
    assert coordinator.reason == reason


def test_each_stop_signal_is_routed_to_the_coordinator() -> None:
    installed: dict[int, tuple] = {}

    class _Loop:
        def add_signal_handler(self, sig, callback, *args):  # type: ignore[no-untyped-def]
            installed[sig] = (callback, args)

    class _Coordinator:
        def request(self, reason: str, exit_code: int = 0) -> None:
            pass

    coordinator = _Coordinator()
    shutdown.install_signal_handlers(_Loop(), coordinator)  # type: ignore[arg-type]

    assert installed == {
        signal.SIGTERM: (coordinator.request, ("Dobby server stopped (SIGTERM)", 143)),
        signal.SIGINT: (coordinator.request, ("Dobby server stopped (SIGINT)", 130)),
        signal.SIGHUP: (coordinator.request, ("Dobby server stopped (SIGHUP)", 129)),
    }


def test_serve_stdio_owns_a_fresh_loop_and_installs_the_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def install(loop, coordinator, signals=shutdown.STOP_SIGNALS):  # type: ignore[no-untyped-def]
        seen["loop"], seen["coordinator"] = loop, coordinator

    async def serve(server, coordinator):  # type: ignore[no-untyped-def]
        seen["running"] = asyncio.get_running_loop()
        seen["served"] = server

    class _Runner:
        pass

    monkeypatch.setattr(shutdown, "install_signal_handlers", install)
    monkeypatch.setattr(shutdown, "serve", serve)
    server = object()

    shutdown.serve_stdio(server, _Runner(), object())  # type: ignore[arg-type]

    assert seen["served"] is server and seen["running"] is seen["loop"]
    assert isinstance(seen["coordinator"], shutdown.ShutdownCoordinator)
    assert seen["loop"].is_closed()


# ============================================================ the real server
#
# Each scenario below starts its own real server (and, for the sweep, a second
# one), drives it, and records what is left behind. Each is mostly waiting on
# subprocesses, so one module fixture runs them all concurrently and every test
# asserts on its own scenario's record.

SIGNALS = ("SIGTERM", "SIGINT", "SIGHUP")


class _World:
    """The servers and worker groups one scenario started; all stopped afterwards."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.servers: list[DobbyServer] = []
        self.groups: list[int] = []

    def server(self, *, env: dict[str, str] | None = None) -> DobbyServer:
        server = DobbyServer(self.root / "world", env=env)
        self.servers.append(server)
        keychains = server.home / "Library" / "Keychains"
        keychains.mkdir(parents=True, exist_ok=True)
        (keychains / "canary").write_text("secret", encoding="utf-8")
        server.initialize()
        return server

    def run(self, server: DobbyServer, repo: Path, provider: str, mode: str) -> tuple[int, Path, dict]:
        arguments = {"prompt": "stop test", "repo_root": str(repo), "provider": provider, "model": MODELS[provider]}
        if mode == "direct":
            request_id = server.call("plan", arguments)
        else:
            request_id = server.call("start_run", {"tool": "plan", **arguments})
            assert server.result(request_id)["task_id"]

        def started_worker():  # type: ignore[no-untyped-def]
            for path in (repo / ".dobby" / "runs").glob("*/fake-worker.json"):
                state = worker_state(path.parent)
                if state is not None:
                    return path.parent, state
            return None

        run_dir, state = wait_for(started_worker, 30)
        self.groups.append(state["pgid"])
        return request_id, run_dir, state

    def close(self) -> None:
        for server in self.servers:
            server.close()
        for pgid in self.groups:
            kill_group_quietly(pgid)


def _observe_cleanup(server: DobbyServer, run_dir: Path, state: dict) -> dict:
    """Wait (bounded) for the cleanup to show, then record what is left."""
    runtime = server.runtime_base / run_dir.name

    def result() -> dict:
        return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    def settled() -> bool:
        try:
            # The runtime goes first, so a removal failure can be reported in the result.
            final = result()["result_state"] == "final"
        except (OSError, ValueError, KeyError):
            final = False
        gone = not pid_alive(state["pid"]) and not pid_alive(state["grandchild_pid"])
        return final and gone and not os.path.lexists(runtime)

    with suppress(AssertionError):
        wait_for(settled, 5)
    return {
        "worker_alive": pid_alive(state["pid"]),
        "grandchild_alive": pid_alive(state["grandchild_pid"]),
        "runtime_left": os.path.lexists(runtime),
        "canary": (server.home / "Library" / "Keychains" / "canary").read_text(encoding="utf-8"),
        "result": result(),
        "stderr": server.stderr(),
    }


def _stop_scenario(world: _World, stop: str, provider: str, mode: str, ignore_term: bool) -> dict:
    repo = init_repo(world.root / "repo")
    server = world.server(env={"FAKE_IGNORE_TERM": "1"} if ignore_term else None)
    _request_id, run_dir, state = world.run(server, repo, provider, mode)
    started = time.monotonic()
    if stop == "stdin-eof":
        server.close_stdin()
    elif stop == "repeated-SIGTERM":
        for _ in range(3):
            os.kill(server.process.pid, signal.SIGTERM)
            time.sleep(0.02)
    elif stop == "client-group":
        # What a tool harness does to stop a task: SIGTERM its whole process
        # group, then SIGKILL it after a 2 s grace.
        os.killpg(server.process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            server.wait_exit(timeout=2.0)
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(server.process.pid, signal.SIGKILL)
    else:
        os.kill(server.process.pid, getattr(signal, stop))
    exit_code = server.wait_exit(timeout=shutdown.WATCHDOG_SECONDS + 3)
    elapsed = time.monotonic() - started
    return {"exit_code": exit_code, "elapsed": elapsed, **_observe_cleanup(server, run_dir, state)}


def _mcp_cancel_scenario(world: _World, provider: str) -> dict:
    repo = init_repo(world.root / "repo")
    server = world.server()
    request_id, run_dir, state = world.run(server, repo, provider, "direct")
    server.cancel(request_id)
    record = _observe_cleanup(server, run_dir, state)
    record["serving_after_cancel"] = server.process.poll() is None
    listing = server.result(server.call("list_runs", {"repo_root": str(repo)}))
    record["listed_stop_reason"] = listing["runs"][0]["stop_reason"]
    server.close_stdin()
    record["exit_code"] = server.wait_exit(timeout=5)
    return record


def _wait_run_then_cancel_run_scenario(world: _World) -> dict:
    repo = init_repo(world.root / "repo")
    server = world.server()
    _request_id, run_dir, state = world.run(server, repo, "codex", "background")
    task_id = run_dir.name
    waiting = server.call("wait_run", {"repo_root": str(repo), "task_id": task_id, "timeout_seconds": 600})
    time.sleep(0.3)
    server.cancel(waiting)
    time.sleep(0.7)
    record: dict = {
        "alive_after_wait_cancel": pid_alive(state["pid"]) and pid_alive(state["grandchild_pid"]),
        "runtime_after_wait_cancel": (server.runtime_base / task_id).is_dir(),
        "peek": server.result(server.call("get_run", {"repo_root": str(repo), "task_id": task_id})),
        "cancelled": server.result(server.call("cancel_run", {"repo_root": str(repo), "task_id": task_id})),
    }
    record.update(_observe_cleanup(server, run_dir, state))
    record["again"] = server.result(server.call("cancel_run", {"repo_root": str(repo), "task_id": task_id}))
    server.close_stdin()
    record["exit_code"] = server.wait_exit(timeout=5)
    return record


def _sigkill_then_sweep_scenario(world: _World, provider: str) -> dict:
    repo = init_repo(world.root / "repo")
    first = world.server()
    _request_id, run_dir, state = world.run(first, repo, provider, "direct")
    runtime = first.runtime_base / run_dir.name
    record: dict = {"owner": json.loads((runtime / "owner.json").read_text(encoding="utf-8")), "first_pid": first.process.pid}
    os.kill(first.process.pid, signal.SIGKILL)
    first.wait_exit(timeout=5)
    time.sleep(0.3)
    # Nothing ran any cleanup: the worker, its runtime and the placeholder remain.
    record["left_by_sigkill"] = (
        pid_alive(state["pid"]),
        runtime.is_dir(),
        json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["result_state"],
    )
    second = world.server()
    record.update(_observe_cleanup(second, run_dir, state))
    record["state"] = state
    record["second_serving"] = second.process.poll() is None
    second.close_stdin()
    record["exit_code"] = second.wait_exit(timeout=5)
    return record


def _children(parent: int, needle: str) -> list[int]:
    listing = subprocess.run(["ps", "-ww", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    pids = []
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and int(parts[1]) == parent and needle in parts[2]:
            pids.append(int(parts[0]))
    return pids


def _probe_diagnostics(server: DobbyServer) -> str:
    """What the server reported and ran, for a catalog probe that never appeared."""
    pid = server.process.pid
    listing = subprocess.run(["ps", "-ww", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    related = [
        line.strip()
        for line in listing.splitlines()
        if "stop_fake_worker" in line or str(pid) in line.split(None, 2)[:2]
    ]
    instructions = server.initialize_response.get("result", {}).get("instructions", "")
    _, _, options = instructions.partition("Model options when this server started")
    stderr = server.stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    return f"server pid {pid}; catalog {options[:600]!r}; processes {related}; stderr {stderr!r}"


def _slow_probes_scenario(world: _World) -> dict:
    server = world.server(env={"FAKE_PROBE_SLEEP": "30", "DOBBY_TEST_STARTUP_CATALOG_TIMEOUT": "0.2"})
    try:
        probes = wait_for(lambda: _children(server.process.pid, " models"), 5)
    except AssertionError as exc:
        raise AssertionError(f"no catalog probe appeared: {_probe_diagnostics(server)}") from exc
    started = time.monotonic()
    os.kill(server.process.pid, signal.SIGTERM)
    exit_code = server.wait_exit(timeout=shutdown.WATCHDOG_SECONDS + 2)
    elapsed = time.monotonic() - started
    with suppress(AssertionError):
        wait_for(lambda: not any(pid_alive(pid) for pid in probes), 5)
    record = {"probes": probes, "exit_code": exit_code, "elapsed": elapsed}
    record["probes_alive"] = [pid for pid in probes if pid_alive(pid)]
    for pid in record["probes_alive"]:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    return record


_SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"


def _store_hashes(store: Path) -> dict[str, str]:
    import hashlib

    return {
        str(path.relative_to(store)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(store.rglob("*"))
        if path.is_file()
    }


def _finished_parent(world: _World, server: DobbyServer, repo: Path) -> str:
    """A plan run started and waited for on ``server``; its task id."""
    arguments = {"prompt": "first", "repo_root": str(repo), "provider": "codex", "model": MODELS["codex"]}
    parent = server.result(server.call("start_run", {"tool": "plan", **arguments}))["task_id"]
    done = server.result(
        server.call("wait_run", {"repo_root": str(repo), "task_id": parent, "timeout_seconds": 60}), timeout=90
    )
    state = worker_state(repo / ".dobby" / "runs" / parent)
    if state is not None:
        world.groups.append(state["pgid"])
    assert (done["state"], done["result"]["status"]) == ("finished", "success"), done
    return parent


def _continue_across_servers_scenario(world: _World) -> dict:
    """A run finished on one server, continued on the next one over the same runtime base."""
    repo = init_repo(world.root / "repo")
    env = {"FAKE_SILENCE": "0", "FAKE_SESSION_ID": _SESSION}
    first = world.server(env=env)
    parent = _finished_parent(world, first, repo)
    store = first.runtime_base / ".sessions" / parent
    first.close_stdin()
    record: dict = {"first_exit": first.wait_exit(timeout=10), "store_after_first": _store_hashes(store)}
    second = world.server(env=env)
    handle = second.result(
        second.call("continue_run", {"repo_root": str(repo), "task_id": parent, "prompt": "again"})
    )
    record["handle"] = handle
    record["done"] = second.result(
        second.call("wait_run", {"repo_root": str(repo), "task_id": handle["task_id"], "timeout_seconds": 60}),
        timeout=90,
    )
    state = worker_state(repo / ".dobby" / "runs" / handle["task_id"])
    if state is not None:
        world.groups.append(state["pgid"])
    record.update(
        parent=parent,
        state=state,
        store_after_second=_store_hashes(store),
        runtime_left=os.path.lexists(second.runtime_base / handle["task_id"]),
    )
    second.close_stdin()
    record["second_exit"] = second.wait_exit(timeout=10)
    return record


def _sigterm_during_follow_up_scenario(world: _World) -> dict:
    repo = init_repo(world.root / "repo")
    server = world.server(env={"FAKE_SILENCE": "0", "FAKE_FORK_SILENCE": "60", "FAKE_SESSION_ID": _SESSION})
    parent = _finished_parent(world, server, repo)
    store = server.runtime_base / ".sessions" / parent
    kept = _store_hashes(store)
    follow_up = server.result(
        server.call("continue_run", {"repo_root": str(repo), "task_id": parent, "prompt": "again"})
    )["task_id"]
    run_dir = repo / ".dobby" / "runs" / follow_up
    state = wait_for(lambda: worker_state(run_dir), 30)
    world.groups.append(state["pgid"])
    os.kill(server.process.pid, signal.SIGTERM)
    exit_code = server.wait_exit(timeout=shutdown.WATCHDOG_SECONDS + 3)
    record = _observe_cleanup(server, run_dir, state)
    record.update(exit_code=exit_code, state=state, kept=kept, store_after=_store_hashes(store), parent=parent)
    return record


_PROVIDERS_HERE = ("codex", "gemini") if sys.platform == "darwin" else ("codex",)
_SIGNAL_SCENARIOS = [(sig, provider, mode, False) for sig in SIGNALS for provider in ("codex", "gemini") for mode in ("direct", "background")]
_EOF_SCENARIOS = [("stdin-eof", provider, mode, False) for provider in ("codex", "gemini") for mode in ("direct", "background")]
_IGNORED_SIGTERM_SCENARIOS = [(stop, provider, "direct", True) for stop in ("SIGTERM", "stdin-eof") for provider in ("codex", "gemini")]
_STOP_SCENARIOS = (
    _SIGNAL_SCENARIOS
    + _EOF_SCENARIOS
    + _IGNORED_SIGTERM_SCENARIOS
    + [("repeated-SIGTERM", "codex", "background", False), ("client-group", "codex", "direct", False)]
)


def _scenarios() -> dict:
    scenarios: dict = {
        scenario: (lambda world, scenario=scenario: _stop_scenario(world, *scenario))
        for scenario in _STOP_SCENARIOS
        if scenario[1] in _PROVIDERS_HERE
    }
    for provider in _PROVIDERS_HERE:
        scenarios[("mcp-cancel", provider)] = lambda world, provider=provider: _mcp_cancel_scenario(world, provider)
        scenarios[("sigkill-sweep", provider)] = (
            lambda world, provider=provider: _sigkill_then_sweep_scenario(world, provider)
        )
    scenarios[("wait-run-cancel-run",)] = _wait_run_then_cancel_run_scenario
    scenarios[("slow-probes",)] = _slow_probes_scenario
    scenarios[("continue-across-servers",)] = _continue_across_servers_scenario
    scenarios[("sigterm-during-follow-up",)] = _sigterm_during_follow_up_scenario
    return scenarios


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    def run(scenario) -> dict:  # type: ignore[no-untyped-def]
        world = _World(tmp_path_factory.mktemp("stop"))
        try:
            return scenario(world)
        finally:
            world.close()

    records: dict = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {key: pool.submit(run, scenario) for key, scenario in _scenarios().items()}
        for key, future in futures.items():
            try:
                records[key] = future.result()
            except BaseException as exc:  # reported by the scenario's own test
                records[key] = exc
    return records


def _outcome(outcomes: dict, *key: object) -> dict:
    record = outcomes[key]
    if isinstance(record, BaseException):
        raise record
    return record


def _params(scenarios: list[tuple[str, str, str, bool]]) -> list:
    return [
        pytest.param(*scenario, marks=GEMINI_ONLY_ON_MACOS) if scenario[1] == "gemini" else pytest.param(*scenario)
        for scenario in scenarios
    ]


def _assert_stopped_cleanly(record: dict, summary: str) -> None:
    assert record["worker_alive"] is False and record["grandchild_alive"] is False, record["stderr"]
    assert record["runtime_left"] is False, record["stderr"]
    # The keychain link was unlinked, never followed.
    assert record["canary"] == "secret"
    result = record["result"]
    assert (result["result_state"], result["stop_reason"], result["status"]) == ("final", "cancelled", "error")
    assert result["summary"] == summary, record["stderr"]


@pytest.mark.parametrize(("stop", "provider", "mode", "ignore_term"), _params(_SIGNAL_SCENARIOS))
def test_a_stop_signal_with_stdin_still_open_cleans_up_and_exits(
    outcomes: dict, stop: str, provider: str, mode: str, ignore_term: bool
) -> None:
    record = _outcome(outcomes, stop, provider, mode, ignore_term)
    assert record["exit_code"] == 128 + getattr(signal, stop)
    assert record["elapsed"] < shutdown.TASK_WAIT_SECONDS + 1.5
    _assert_stopped_cleanly(record, f"Dobby server stopped ({stop})")


@pytest.mark.parametrize(("stop", "provider", "mode", "ignore_term"), _params(_EOF_SCENARIOS))
def test_stdin_eof_cleans_up_and_exits_zero(
    outcomes: dict, stop: str, provider: str, mode: str, ignore_term: bool
) -> None:
    record = _outcome(outcomes, stop, provider, mode, ignore_term)
    assert record["exit_code"] == 0
    # The SDK cancels an in-flight request on EOF before the server stops.
    _assert_stopped_cleanly(record, CLIENT_CANCEL_REASON if mode == "direct" else shutdown.STDIN_CLOSED_REASON)


@pytest.mark.parametrize(("stop", "provider", "mode", "ignore_term"), _params(_IGNORED_SIGTERM_SCENARIOS))
def test_a_worker_that_ignores_sigterm_is_still_stopped(
    outcomes: dict, stop: str, provider: str, mode: str, ignore_term: bool
) -> None:
    record = _outcome(outcomes, stop, provider, mode, ignore_term)
    signalled = stop == "SIGTERM"
    assert record["exit_code"] == (143 if signalled else 0)
    # A signal SIGKILLs at once; on EOF the cancelled request's SIGTERM grace runs first.
    assert record["elapsed"] < (shutdown.TASK_WAIT_SECONDS + 1.5 if signalled else shutdown.WATCHDOG_SECONDS + 1.0)
    _assert_stopped_cleanly(record, "Dobby server stopped (SIGTERM)" if signalled else CLIENT_CANCEL_REASON)


def test_a_repeated_sigterm_is_harmless(outcomes: dict) -> None:
    record = _outcome(outcomes, "repeated-SIGTERM", "codex", "background", False)
    assert record["exit_code"] == 143
    _assert_stopped_cleanly(record, "Dobby server stopped (SIGTERM)")
    assert record["stderr"].count("Shutting down") == 1


def test_the_clients_process_group_getting_sigterm_then_sigkill(outcomes: dict) -> None:
    record = _outcome(outcomes, "client-group", "codex", "direct", False)
    # Cleaned up and gone on the SIGTERM, within the client's 2 s grace.
    assert record["exit_code"] == 143
    assert record["elapsed"] < 2.0
    _assert_stopped_cleanly(record, "Dobby server stopped (SIGTERM)")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_mcp_cancel_notification_cleans_up_and_the_server_keeps_serving(outcomes: dict, provider: str) -> None:
    record = _outcome(outcomes, "mcp-cancel", provider)
    _assert_stopped_cleanly(record, CLIENT_CANCEL_REASON)
    assert record["serving_after_cancel"] is True
    assert record["listed_stop_reason"] == "cancelled"
    assert record["exit_code"] == 0


def test_a_cancelled_wait_run_leaves_its_run_alone_until_cancel_run(outcomes: dict) -> None:
    record = _outcome(outcomes, "wait-run-cancel-run")
    assert record["alive_after_wait_cancel"] is True
    assert record["runtime_after_wait_cancel"] is True
    assert record["peek"]["state"] == "running"
    cancelled = record["cancelled"]
    assert (cancelled["state"], cancelled["stop_reason"], cancelled["summary"]) == (
        "finished", "cancelled", CANCEL_RUN_REASON,
    )
    assert cancelled["result"]["summary"] == CANCEL_RUN_REASON
    _assert_stopped_cleanly(record, CANCEL_RUN_REASON)
    assert record["again"]["state"] == "finished"
    assert record["again"]["warnings"][-1].endswith("had already finished; nothing was cancelled.")
    assert record["exit_code"] == 0


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_sigkilled_servers_orphan_is_swept_by_the_next_server(outcomes: dict, provider: str) -> None:
    record = _outcome(outcomes, "sigkill-sweep", provider)
    assert (record["owner"]["worker_pid"], record["owner"]["server_pid"]) == (
        record["state"]["pid"], record["first_pid"],
    )
    assert record["left_by_sigkill"] == (True, True, "placeholder")
    _assert_stopped_cleanly(record, ownership.INTERRUPTED_SUMMARY)
    assert record["second_serving"] is True
    assert record["exit_code"] == 0


def test_a_run_finished_on_one_server_is_continued_by_the_next(outcomes: dict) -> None:
    record = _outcome(outcomes, "continue-across-servers")
    parent, handle, done = record["parent"], record["handle"], record["done"]

    assert record["first_exit"] == 0 and record["second_exit"] == 0
    # The first server's shutdown left the kept session alone, and the second
    # server's startup sweep kept it: it has not expired.
    assert record["store_after_first"] and record["store_after_second"] == record["store_after_first"]
    assert handle["parent_task_id"] == parent and handle["task_id"] != parent
    assert (done["state"], done["result"]["status"], done["result"]["parent_task_id"]) == (
        "finished", "success", parent,
    )
    assert record["state"]["argv"][-3:] == ["fork", _SESSION, "-"]
    assert record["state"]["fork_rollouts"]
    assert record["runtime_left"] is False


def test_a_follow_up_stopped_by_sigterm_is_cancelled_and_leaves_its_parents_session(outcomes: dict) -> None:
    record = _outcome(outcomes, "sigterm-during-follow-up")

    assert record["exit_code"] == 143
    assert record["state"]["fork_id"] == _SESSION
    _assert_stopped_cleanly(record, "Dobby server stopped (SIGTERM)")
    assert record["result"]["parent_task_id"] == record["parent"]
    assert record["kept"] and record["store_after"] == record["kept"]


def test_slow_catalog_probes_never_delay_the_exit(outcomes: dict) -> None:
    """Catalog CLIs run in threads that cannot be cancelled; shutdown neither waits for nor leaves them."""
    record = _outcome(outcomes, "slow-probes")
    assert record["probes"]
    assert record["exit_code"] == 143
    assert record["elapsed"] < shutdown.TASK_WAIT_SECONDS + 1.0
    assert record["probes_alive"] == []
