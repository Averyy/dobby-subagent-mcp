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
import sys
import threading
from contextlib import suppress
from pathlib import Path

import pytest

import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp import background_runs, shutdown
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.models import InvocationRequest, RunStatus, ToolName
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from stop_harness import (
    MODELS,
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

        def mark_stopped(self, runs, reason) -> None:  # type: ignore[no-untyped-def]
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


def _stop_a_real_server(root: Path, provider: str, mode: str, stop) -> None:  # type: ignore[no-untyped-def]
    """Start the stdio server as an MCP client does, stop it mid-run, and check nothing is left behind."""
    repo = init_repo(root / "repo")
    server = DobbyServer(root / "world", env={"FAKE_DETACHED": "1"})
    groups: list[int] = []
    try:
        keychains = server.home / "Library" / "Keychains"
        keychains.mkdir(parents=True, exist_ok=True)
        (keychains / "canary").write_text("secret", encoding="utf-8")
        server.initialize()
        arguments = {"prompt": "stop test", "repo_root": str(repo), "provider": provider, "model": MODELS[provider]}
        server.call(*(("plan", arguments) if mode == "direct" else ("start_run", {"tool": "plan", **arguments})))

        def started_worker():  # type: ignore[no-untyped-def]
            for path in (repo / ".dobby" / "runs").glob("*/fake-worker.json"):
                state = worker_state(path.parent)
                if state is not None:
                    return path.parent, state
            return None

        run_dir, state = wait_for(started_worker, 60)
        groups.extend((state["pgid"], state["detached_pid"]))
        stop(server)
        server.wait_exit(timeout=shutdown.WATCHDOG_SECONDS + 10)

        def result() -> dict:
            return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

        wait_for(lambda: not any(pid_alive(state[key]) for key in ("pid", "grandchild_pid", "detached_pid")), 10)
        assert (result()["result_state"], result()["stop_reason"]) == ("final", "cancelled"), server.stderr()
        assert not os.path.lexists(server.runtime_base / run_dir.name), server.stderr()
        # The keychain link was unlinked, never followed.
        assert (keychains / "canary").read_text(encoding="utf-8") == "secret"
    finally:
        server.close()
        for pgid in groups:
            kill_group_quietly(pgid)


@pytest.mark.asyncio
async def test_a_process_that_left_the_workers_group_is_stopped_when_the_run_ends(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, runner, _background, groups = world
    monkeypatch.setenv("FAKE_SILENCE", "0")
    monkeypatch.setenv("FAKE_DETACHED", "1")

    response = await runner.run(
        ToolName.PLAN, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-fake", prompt="p")
    )

    state = worker_state(Path(response.artifact_paths["run_dir"]))
    assert state is not None
    detached = state["detached_pid"]
    groups.append(detached)
    assert response.status == RunStatus.SUCCESS
    wait_for(lambda: not pid_alive(detached), 5)
    assert any(str(detached) in warning for warning in response.warnings), response.warnings


@pytest.mark.asyncio
async def test_a_shutdown_kills_the_other_workers_while_one_runs_clean_up_holds_the_loop() -> None:
    """Listing processes and removing a scratch folder can take longer than the half second Claude Code gives a server."""
    killed = threading.Event()
    in_time: list[bool] = []

    async def cleans_up_on_the_loop() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            in_time.append(killed.wait(10))

    first = asyncio.create_task(cleans_up_on_the_loop())
    await asyncio.sleep(0)

    class _Run:
        task = first
        task_id = "run"

    class _Runner:
        def active_runs(self) -> list[_Run]:
            return [_Run()]

        def mark_stopped(self, runs, reason) -> None:  # type: ignore[no-untyped-def]
            pass

        def kill_worker_groups(self, runs) -> None:  # type: ignore[no-untyped-def]
            killed.set()

        def finalize_stopped_run(self, run, reason, *, lock_timeout=-1) -> bool:  # type: ignore[no-untyped-def]
            return True

    class _Background:
        def pending_runs(self) -> list:
            return []

    coordinator = shutdown.ShutdownCoordinator(
        _Runner(), _Background(), exit_process=_Exit(), watchdog_seconds=600, kill_probes=lambda: None
    )
    coordinator.request("Dobby server stopped (SIGTERM)", 143)
    await asyncio.wait_for(coordinator.wait(), timeout=20)

    assert in_time == [True]


@pytest.mark.asyncio
async def test_cancel_run_asks_the_worker_first_so_it_stops_the_commands_dobby_cannot_find(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS hides the environment of its own programs, ``xcodebuild`` included, and only that says whose they are."""
    repo, runner, background, groups = world
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_TERMINATE_GRACE_SECONDS", 30.0)
    monkeypatch.setattr(background_runs, "_CANCEL_RUN_WAIT_SECONDS", 30.0)
    monkeypatch.setenv("FAKE_DETACHED", "hidden")
    request = InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-fake", prompt="p")
    spec = runner.prepare(ToolName.PLAN, request)
    background.start(spec)
    async with asyncio.timeout(60):
        while (state := worker_state(spec.artifacts.run_dir)) is None:
            await asyncio.sleep(0.02)
    groups.extend((state["pgid"], state["detached_pid"]))

    cancelled = await background.cancel(repo, spec.artifacts.run_dir.name)

    assert cancelled.stop_reason == "cancelled"
    wait_for(lambda: not pid_alive(state["detached_pid"]), 5)


@pytest.mark.asyncio
async def test_a_finalize_that_overtakes_a_runs_own_slow_search_stops_its_leftovers_itself(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the watchdog does, which then exits: what it leaves running has no runtime left to be found by."""
    repo, runner, background, groups = world
    monkeypatch.setenv("FAKE_DETACHED", "1")
    request = InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-fake", prompt="p")
    spec = runner.prepare(ToolName.PLAN, request)
    handle = background.start(spec)
    async with asyncio.timeout(60):
        while (state := worker_state(spec.artifacts.run_dir)) is None:
            await asyncio.sleep(0.02)
    groups.extend((state["pgid"], state["detached_pid"]))
    run = runner.active_run(handle.task_id)
    searching, overtaken = threading.Event(), threading.Event()
    stop_leftovers = runner_module.stop_leftovers
    stopped: list[bool] = []

    def slow_on_the_loop(*args, **kwargs):  # type: ignore[no-untyped-def]
        if threading.current_thread() is threading.main_thread():
            searching.set()
            overtaken.wait(30)
        return stop_leftovers(*args, **kwargs)

    def overtake() -> None:
        if searching.wait(30) and runner.finalize_stopped_run(run, "stopped by the test", lock_timeout=5):
            with suppress(AssertionError):
                stopped.append(wait_for(lambda: not pid_alive(state["detached_pid"]), 5))
        overtaken.set()

    monkeypatch.setattr(runner_module, "stop_leftovers", slow_on_the_loop)
    threading.Thread(target=overtake, daemon=True).start()
    await background.cancel(repo, handle.task_id)

    assert stopped == [True]


def test_sigterm_stops_a_background_codex_run_and_leaves_nothing_behind(tmp_path: Path) -> None:
    _stop_a_real_server(tmp_path, "codex", "background", lambda server: os.kill(server.process.pid, signal.SIGTERM))


@pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
def test_closing_stdin_stops_a_direct_gemini_run_and_leaves_nothing_behind(tmp_path: Path) -> None:
    _stop_a_real_server(tmp_path, "gemini", "direct", lambda server: server.close_stdin())
