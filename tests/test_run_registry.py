"""The runner's registry of live runs, and the final result a clean cancel leaves.

Every run, direct or background, is registered while it runs with its task,
private runtime and worker process, so shutdown and ``cancel_run`` can stop
it. A cancel Dobby controls (an MCP cancellation, ``cancel_run``, a server
stop) writes a final ``stop_reason: cancelled`` result; the placeholder then
only ever means the server died without cleaning up.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

import dobby_subagent_mcp.process as process_module
import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp import ownership
from dobby_subagent_mcp.backends.base import RunExit, WorkerOutcome
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.models import (
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    ProviderUsage,
    ResultArtifactState,
    StopReason,
    ToolName,
    ToolResponse,
    UsageWindow,
)
from dobby_subagent_mcp.paths import private_runtime_root
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    CLIENT_CANCEL_REASON,
    ActiveRun,
    DobbyRunner,
)
from dobby_subagent_mcp.usage import USAGE_TTL_SECONDS, UsageReading, UsageService
from stop_harness import (
    MODELS,
    init_repo,
    kill_group_quietly,
    make_fake_bins,
    make_fake_codex_home,
    pid_alive,
    wait_for,
)

PROVIDERS = [
    "codex",
    pytest.param(
        "gemini", marks=pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
    ),
]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A repo, fake worker CLIs and a fake HOME with a keychain canary."""
    repo = init_repo(tmp_path / "repo")
    bins = make_fake_bins(tmp_path / "bin")
    home = tmp_path / "home"
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / "Library" / "Keychains" / "canary").write_text("secret", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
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
    started_groups: list[int] = []
    yield repo, runner, home, started_groups
    for pgid in started_groups:
        kill_group_quietly(pgid)


def _request(repo: Path, provider: str) -> InvocationRequest:
    return InvocationRequest(provider=provider, model=MODELS[provider], prompt="stop test", repo_root=str(repo))


async def _worker(repo: Path, started_groups: list[int]) -> tuple[Path, dict]:
    state_file = await asyncio.to_thread(
        wait_for, lambda: next(iter((repo / ".dobby" / "runs").glob("*/fake-worker.json")), None), 30
    )
    state = json.loads(state_file.read_text(encoding="utf-8"))
    started_groups.append(state["pgid"])
    return state_file.parent, state


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_running_run_is_registered_with_its_task_runtime_and_worker(world, provider: str) -> None:
    repo, runner, _home, started_groups = world
    task = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo, provider)))
    run_dir, state = await _worker(repo, started_groups)
    try:
        run = runner.active_run(run_dir.name)
        assert isinstance(run, ActiveRun)
        assert [active.task_id for active in runner.active_runs()] == [run_dir.name]
        assert run.task is task
        assert run.run_dir == run_dir
        assert state["pgid"] == state["pid"]
        assert run.process is not None and run.process.pid == state["pid"]
        assert run.private_root is not None and run.private_root.is_dir()
        assert ownership.holds_runtime(run.private_root) is True
        owner = json.loads((run.private_root / "owner.json").read_text(encoding="utf-8"))
        assert (owner["worker_pid"], owner["worker_pgid"]) == (state["pid"], state["pgid"])
        assert owner["run_dir"] == str(run_dir)
        # The worker can tell which run it belongs to.
        assert state["run_id"] == run_dir.name
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert runner.active_runs() == []
    assert runner.active_run(run_dir.name) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_an_mcp_cancel_writes_a_final_cancelled_result(world, provider: str) -> None:
    repo, runner, home, started_groups = world
    task = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo, provider)))
    run_dir, state = await _worker(repo, started_groups)
    private_root = runner.active_run(run_dir.name).private_root

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    result = ToolResponse.model_validate_json((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result.result_state == ResultArtifactState.FINAL
    assert result.stop_reason == StopReason.CANCELLED
    assert result.summary == CLIENT_CANCEL_REASON
    assert result.warnings == [CLIENT_CANCEL_REASON]
    assert result.duration_ms is not None
    assert not os.path.lexists(private_root)
    assert not pid_alive(state["pid"])
    await asyncio.to_thread(wait_for, lambda: not pid_alive(state["grandchild_pid"]), 5)
    assert (home / "Library" / "Keychains" / "canary").read_text(encoding="utf-8") == "secret"


@pytest.mark.asyncio
async def test_a_run_stopped_with_a_reason_reports_that_reason(world) -> None:
    repo, runner, _home, started_groups = world
    task = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo, "codex")))
    run_dir, state = await _worker(repo, started_groups)

    stopped = runner.stop_run(run_dir.name, "Dobby server stopped (SIGTERM)")
    # The group is SIGKILLed synchronously, before any await.
    assert stopped is not None and stopped.stop_reason == "Dobby server stopped (SIGTERM)"
    assert process_module._group_finished(stopped.process) is True
    await asyncio.to_thread(
        wait_for, lambda: not pid_alive(state["pid"]) and not pid_alive(state["grandchild_pid"]), 5
    )
    # A later reason never replaces the first one.
    assert runner.stop_run(run_dir.name, "second").stop_reason == "Dobby server stopped (SIGTERM)"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["summary"] == "Dobby server stopped (SIGTERM)"
    assert result["stop_reason"] == "cancelled" and result["result_state"] == "final"


def test_stopping_an_unknown_run_does_nothing(world) -> None:
    _repo, runner, _home, _groups = world
    assert runner.stop_run("no-such-run", "why") is None


@pytest.mark.asyncio
async def test_finalizing_a_stopped_run_writes_the_result_and_removes_the_runtime_once(world) -> None:
    repo, runner, home, started_groups = world
    task = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo, "codex")))
    run_dir, state = await _worker(repo, started_groups)
    run = runner.stop_run(run_dir.name, "Dobby server stopped (SIGHUP)")
    assert run is not None and run.private_root is not None

    # What shutdown does when the run's own cancel path did not finish in time.
    runner.finalize_stopped_run(run, "ignored: the run's own reason wins")

    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["summary"] == "Dobby server stopped (SIGHUP)"
    assert result["result_state"] == "final" and result["stop_reason"] == "cancelled"
    assert not os.path.lexists(run.private_root)
    assert ownership.holds_runtime(run.private_root) is False

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The run's own cancel path then finds nothing left to do but agrees.
    assert json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["summary"] == (
        "Dobby server stopped (SIGHUP)"
    )


def test_finalizing_never_replaces_a_final_result(world, tmp_path: Path) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    DobbyRunner._write_aborted_stub(spec)
    stub = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))
    stub.update(result_state="final", summary="finished normally", stop_reason="end_turn")
    spec.artifacts.result_json.write_text(json.dumps(stub), encoding="utf-8")

    finalized = runner.finalize_stopped_run(ActiveRun(spec=spec, task=None), "Dobby server stopped (SIGTERM)")

    # Already final is finished, not a lock that could not be taken.
    assert finalized is True
    assert json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))["summary"] == "finished normally"


@pytest.mark.parametrize(
    ("launched", "expected"),
    [(False, GhidraUsageMode.PRELAUNCH_FAILURE), (True, GhidraUsageMode.DIRECT_MCP)],
)
def test_finalizing_a_stopped_run_reports_the_ghidra_use_its_worker_logged(
    world, launched: bool, expected: GhidraUsageMode
) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.REVERSE_ENGINEER, _request(repo, "codex")).model_copy(
        update={"ghidra_available": True}
    )
    # Unread unless a worker launched.
    spec.artifacts.events_jsonl.write_text(
        json.dumps({"type": "tool_call", "toolCallId": "c", "title": "ghidra.decompile_function", "status": "completed"})
        + "\n",
        encoding="utf-8",
    )

    runner.finalize_stopped_run(
        ActiveRun(spec=spec, task=None, process=object() if launched else None), "Dobby server stopped (SIGTERM)"
    )

    result = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert result.reverse_engineer_details is not None and result.reverse_engineer_details.ghidra is not None
    assert result.reverse_engineer_details.ghidra.mode == expected


@pytest.mark.parametrize("existing", ["missing", "placeholder", "garbage"])
def test_finalizing_writes_a_result_where_there_is_no_final_one(world, existing: str) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    if existing == "placeholder":
        DobbyRunner._write_aborted_stub(spec)
    elif existing == "garbage":
        spec.artifacts.result_json.write_text("{", encoding="utf-8")

    runner.finalize_stopped_run(ActiveRun(spec=spec, task=None), "Cancelled by cancel_run.")

    result = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert (result.result_state, result.stop_reason, result.summary) == (
        ResultArtifactState.FINAL,
        StopReason.CANCELLED,
        "Cancelled by cancel_run.",
    )


def test_a_failed_runtime_removal_during_finalizing_is_reported(
    world, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    leftover = tmp_path / "leftover-runtime"
    leftover.mkdir()
    monkeypatch.setattr(
        runner_module, "cleanup_private_runtime", lambda path, logger=None: f"could not delete {path}"
    )

    runner.finalize_stopped_run(ActiveRun(spec=spec, task=None, private_root=leftover), "Stopped.")

    result = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert result["summary"] == f"could not delete {leftover}"
    assert result["warnings"] == ["Stopped.", f"could not delete {leftover}"]
    assert result["stop_reason"] == "cancelled"


def test_killing_worker_groups_skips_runs_without_a_live_worker(world, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    signalled: list[tuple[int, int]] = []
    monkeypatch.setattr(process_module.os, "killpg", lambda pgid, sig: signalled.append((pgid, sig)))

    class _Reaped:
        pid = 4242
        returncode = 0

    runner.kill_worker_groups([ActiveRun(spec=spec, task=None), ActiveRun(spec=spec, task=None, process=_Reaped())])

    assert signalled == []


@pytest.mark.asyncio
async def test_a_cancelled_run_that_could_not_remove_its_runtime_still_says_cancelled(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, runner, _home, started_groups = world
    monkeypatch.setattr(
        runner_module,
        "cleanup_private_runtime",
        lambda path, logger=None: f"Failed to delete private runtime containing copied credentials at {path}",
    )
    task = asyncio.create_task(runner.run(ToolName.PLAN, _request(repo, "codex")))
    run_dir, _state = await _worker(repo, started_groups)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["stop_reason"] == "cancelled" and result["result_state"] == "final"
    assert result["summary"].startswith("Failed to delete private runtime")
    assert result["warnings"][0] == CLIENT_CANCEL_REASON
    assert result["sandbox_violations"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("pid", [None, 4242])
async def test_recording_a_worker_needs_a_real_pid(world, pid: int | None) -> None:
    repo, runner, home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    run = runner._register_run(spec)
    run.private_root = private_runtime_root(spec.artifacts.run_dir.name, user_home=home, run_dir=spec.artifacts.run_dir)
    try:

        class _Process:
            pass

        process = _Process()
        if pid is not None:
            process.pid = pid  # type: ignore[attr-defined]
        runner._record_worker(spec, process)

        assert run.process is process
        owner = json.loads((run.private_root / "owner.json").read_text(encoding="utf-8"))
        assert (owner["worker_pid"], owner["worker_pgid"]) == (pid, pid)
    finally:
        runner._unregister_run(run)
        ownership.remove_private_runtime(run.private_root)


def test_recording_a_worker_for_a_run_that_is_not_registered_is_a_no_op(world) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))

    class _Process:
        pid = 4242

    runner._record_worker(spec, _Process())
    assert runner.active_runs() == []


@pytest.mark.asyncio
async def test_recording_a_worker_before_the_runtime_exists_records_only_the_run(world) -> None:
    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    run = runner._register_run(spec)
    try:

        class _Process:
            pid = 4242

        runner._record_worker(spec, _Process())
        assert (run.process.pid, run.private_root) == (4242, None)
    finally:
        runner._unregister_run(run)


def _runner_with(home: Path, usage, codex_binary: str | None = None) -> DobbyRunner:  # type: ignore[no-untyped-def]
    assets = Path(runner_module.__file__).resolve().parent / "assets"
    return DobbyRunner(
        prompts_root=assets / "prompts",
        worker_schema_path=assets / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets),
        codex_binary=codex_binary,
        usage=usage,
    )


class _Worker:
    """Stands for a launched worker: only its pid is read."""

    pid = 4242


def _register(runner: DobbyRunner, repo: Path, provider: str) -> ActiveRun:
    return runner._register_run(runner.prepare(ToolName.PLAN, _request(repo, provider)))


def _launch(runner: DobbyRunner, run: ActiveRun) -> None:
    runner._record_worker(run.spec, _Worker())


def _unregister_all(runner: DobbyRunner) -> None:
    for run in runner.active_runs():
        runner._unregister_run(run)


@pytest.mark.asyncio
async def test_runs_on_the_same_provider_overlap_once_a_worker_launches_and_runs_on_another_do_not(world) -> None:
    repo, runner, _home, _groups = world
    first = _register(runner, repo, "codex")
    try:
        other = _register(runner, repo, "gemini")
        second = _register(runner, repo, "codex")
        # Registering uses nothing: a run that fails its checks never launches.
        assert (first.concurrent, second.concurrent, other.concurrent) == (False, False, False)

        # The first worker's use falls in the second run's measurement, which is open; the first run saw no other worker.
        _launch(runner, first)
        assert (first.concurrent, second.concurrent, other.concurrent) == (False, True, False)

        # The second worker meets the first one running, and the first run's measurement is still open.
        _launch(runner, second)
        assert (first.concurrent, second.concurrent, other.concurrent) == (True, True, False)

        _launch(runner, other)
        assert (first.concurrent, second.concurrent, other.concurrent) == (True, True, False)
    finally:
        _unregister_all(runner)


@pytest.mark.asyncio
async def test_a_run_that_never_launches_a_worker_overlaps_no_one(world) -> None:
    repo, runner, _home, _groups = world
    early = _register(runner, repo, "codex")
    running = _register(runner, repo, "codex")
    try:
        _launch(runner, running)
        late = _register(runner, repo, "codex")
        # Two runs registered before and one after the worker started, and none of them ever launched.
        assert running.concurrent is False
        runner._unregister_run(early)
        runner._unregister_run(late)
        assert running.concurrent is False
        # Registered and unregistered without a launch, the same for the next worker.
        another = _register(runner, repo, "codex")
        runner._unregister_run(another)
        assert (running.concurrent, another.concurrent) == (False, False)
    finally:
        _unregister_all(runner)


@pytest.mark.asyncio
async def test_a_settled_run_no_longer_overlaps_a_launching_worker(world) -> None:
    repo, runner, _home, _groups = world
    settled = _register(runner, repo, "codex")
    try:
        _launch(runner, settled)
        settled.settled = True
        newcomer = _register(runner, repo, "codex")
        _launch(runner, newcomer)
        assert (settled.concurrent, newcomer.concurrent) == (False, False)
        # Any run still measuring overlaps the next worker.
        latest = _register(runner, repo, "codex")
        _launch(runner, latest)
        assert (settled.concurrent, newcomer.concurrent, latest.concurrent) == (False, True, True)
    finally:
        _unregister_all(runner)


@pytest.mark.asyncio
async def test_a_worker_that_ran_and_settled_before_another_launched_overlaps_only_the_one_waiting(world) -> None:
    repo, runner, _home, _groups = world
    waiting = _register(runner, repo, "codex")
    try:
        done = _register(runner, repo, "codex")
        _launch(runner, done)
        # Its use landed after the waiting run's reading, which is still open.
        assert (waiting.concurrent, done.concurrent) == (True, False)
        done.settled = True
        _launch(runner, waiting)
        # The finished worker's measurement is over, so the one launching now is not in it: the flag the waiting
        # run already carries is the only overlap, and the finished run gets none.
        assert (waiting.concurrent, done.concurrent) == (True, False)
    finally:
        _unregister_all(runner)


@pytest.mark.asyncio
async def test_measuring_a_run_settles_it_and_reports_its_overlap(world) -> None:
    repo, runner, _home, _groups = world
    run_exit = RunExit(exit_code=0, timeout_hit=False, stall_hit=False, duration_ms=1)
    first = _register(runner, repo, "codex")
    second = _register(runner, repo, "codex")
    try:
        _launch(runner, first)
        _launch(runner, second)
        usage = await runner._run_usage(first, run_exit, WorkerOutcome(worker_result=None), None, "why")
        assert (usage.concurrent_runs, usage.note, first.settled) == (True, "why", True)
        lone = await runner._run_usage(second, run_exit, WorkerOutcome(worker_result=None), None, None)
        assert lone.concurrent_runs is True
        later = _register(runner, repo, "codex")
        _launch(runner, later)
        # Both earlier runs have settled: the newcomer overlaps neither.
        assert later.concurrent is False
        assert (await runner._run_usage(later, run_exit, WorkerOutcome(worker_result=None), None, None)).concurrent_runs is False
    finally:
        _unregister_all(runner)


@pytest.mark.asyncio
async def test_a_run_starts_from_the_reading_its_check_used(world) -> None:
    repo, runner, home, _groups = world
    now = [100.0]
    usage = ProviderUsage(windows=[UsageWindow(window="5h", remaining_percent=70)])
    service = UsageService({Provider.CODEX: lambda: usage}, clock=lambda: now[0])
    measured = _runner_with(home, service)

    def spec():  # type: ignore[no-untyped-def]
        return measured.prepare(ToolName.PLAN, _request(repo, "codex"))

    unread = measured._register_run(spec())
    service.get(Provider.CODEX)
    checked = measured._register_run(spec())
    now[0] = 100.0 + USAGE_TTL_SECONDS
    stale = measured._register_run(spec())
    unmeasured = runner._register_run(runner.prepare(ToolName.PLAN, _request(repo, "codex")))
    try:
        assert unread.usage_before is None
        assert checked.usage_before == UsageReading(usage, 100.0)
        assert stale.usage_before is None
        assert unmeasured.usage_before is None
    finally:
        for run in (unread, checked, stale):
            measured._unregister_run(run)
        runner._unregister_run(unmeasured)


class _RecordingUsage:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Provider]] = []

    def reading(self, provider: Provider) -> None:
        self.calls.append(("reading", provider))

    def refresh(self, provider: Provider) -> None:
        self.calls.append(("refresh", provider))

    def forget(self, provider: Provider) -> None:
        self.calls.append(("forget", provider))


@pytest.mark.asyncio
async def test_a_worker_launch_forgets_the_reading_even_when_it_fails(world, tmp_path: Path) -> None:
    repo, _runner, home, _groups = world
    usage = _RecordingUsage()
    runner = _runner_with(home, usage, codex_binary=str(tmp_path / "no-such-codex"))

    with pytest.raises(RunnerError, match="Codex executable not found"):
        await runner.run(ToolName.PLAN, _request(repo, "codex"))

    # Nothing measures a run whose worker never started.
    assert usage.calls == [("reading", Provider.CODEX), ("forget", Provider.CODEX)]


def test_finalizing_gives_up_when_another_thread_holds_the_lock(world) -> None:
    import threading

    repo, runner, _home, _groups = world
    spec = runner.prepare(ToolName.PLAN, _request(repo, "codex"))
    DobbyRunner._write_aborted_stub(spec)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with runner._finalize_lock:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        held.wait(5)
        assert runner.finalize_stopped_run(ActiveRun(spec=spec, task=None), "Stopped.", lock_timeout=0.05) is False
        assert json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))["result_state"] == "placeholder"
    finally:
        release.set()
        holder.join(5)
    assert runner.finalize_stopped_run(ActiveRun(spec=spec, task=None), "Stopped.", lock_timeout=0.05) is True
    assert json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))["result_state"] == "final"
