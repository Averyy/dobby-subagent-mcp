import asyncio
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.models import (
    AsyncRunState,
    Completeness,
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    ResultArtifactState,
    ResolvedInvocation,
    RunArtifacts,
    RunStatus,
    StopReason,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.paths import create_run_artifacts, write_json
from dobby_subagent_mcp.finalize import blocked_response
from dobby_subagent_mcp.runner import (
    ActiveRun,
    DobbyRunner,
)
from dobby_subagent_mcp.review_agents import review_agent_assets_root


def _artifacts(repo_root: Path, task_id: str) -> RunArtifacts:
    return create_run_artifacts(repo_root, task_id=task_id)


def _spec(repo_root: Path, task_id: str) -> ResolvedInvocation:
    artifacts = _artifacts(repo_root, task_id)
    return ResolvedInvocation(provider="codex",
        tool=ToolName.REVIEW,
        request=InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="review it"),
        requested_timeout_seconds=600,
        repo_root=repo_root,
        model="gpt-5.5",
        reasoning_effort="high",
        sandbox_roots=[repo_root],
        writable_roots=[repo_root],
        advisory_read_only_roots=[],
        artifacts=artifacts,
        gitignore_updated=False,
    )


def _result(spec: ResolvedInvocation, summary: str = "finished") -> ToolResponse:
    return ToolResponse(provider="codex",
        task_id=spec.artifacts.run_dir.name,
        tool=spec.tool,
        status=RunStatus.SUCCESS,
        summary=summary,
        completeness=Completeness.FULL,
        important_facts=[],
        next_steps=[],
        files_changed=[],
        artifact_paths=spec.artifacts.as_public_dict(),
        sandbox_violations=[],
        repo_root=str(spec.repo_root),
        warnings=[],
        raw_output_available=True,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
    )


def test_a_placeholder_speaks_of_a_death_only_when_no_server_holds_the_run(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "placeholder-held").model_copy(update={"launch_warnings": ["usage is low"]})
    DobbyRunner._write_aborted_stub(spec)
    stub = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))["summary"]
    manager = BackgroundRunManager(SimpleNamespace())  # type: ignore[arg-type]
    root = paths_module.private_runtime_root("placeholder-held", run_dir=spec.artifacts.run_dir)

    # Held, as a live server holds the runtime of a run it is running.
    held = manager.get(repo_root, "placeholder-held")
    listed = manager.list(repo_root).runs[0]
    ownership.release_runtime(root)
    left = manager.get(repo_root, "placeholder-held")

    assert held.summary == listed.summary == (
        "review run placeholder-held has no result yet: a Dobby server is still running it, but not as a background "
        "run of this one, so wait_run does not wait for it here. Call get_run again later."
    )
    # What was found before the run stays; the placeholder's own text goes.
    assert held.warnings == ["usage is low"]
    assert left.summary == (
        "Run directory exists, but only a placeholder result artifact is available; no final result was written."
    )
    assert left.warnings == [
        stub,
        "usage is low",
        "Result artifact is still a placeholder; Dobby did not persist a final ToolResponse.",
    ]
    assert "if no server is still running it, Dobby was cancelled or killed" in stub
    for lookup in (held, left):
        assert (lookup.state, lookup.result_state) == (AsyncRunState.UNKNOWN, ResultArtifactState.PLACEHOLDER)
        assert lookup.result is None and lookup.stop_reason is None


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_all_stale_returns_first_artifact_lookup(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = await manager.wait(
        repo_root, task_id=None, task_ids=["ghost-a", "ghost-b"], timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.NOT_FOUND
    assert lookup.task_id == "ghost-a"
    assert lookup.pending_task_ids == ["ghost-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("task_ids", [["alone"], ["first", "second"]])
async def test_a_returning_wait_ends_its_event_forwarders_even_inside_a_stuck_sink(
    tmp_path: Path, task_ids: list[str]
) -> None:
    """No forwarder outlives its wait_run call, not even one blocked on a client that stopped reading."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    release = {tid: asyncio.Event() for tid in task_ids}
    in_sink = {tid: asyncio.Event() for tid in task_ids}
    cancelled_in_sink: list[str] = []

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            name = resolved.artifacts.run_dir.name
            entry = manager._entries[manager._key(repo_root, name)]
            while not entry.subscribers:
                await asyncio.sleep(0)
            await event_sink({"type": name}, 1)
            await release[name].wait()
            return _result(resolved, summary=name)

    async def stuck_sink(event: dict, count: int, task_id: str) -> None:
        in_sink[task_id].set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_in_sink.append(task_id)
            raise

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    for tid in task_ids:
        manager.start(_spec(repo_root, tid))
    runs = [entry.task for entry in manager._entries.values()]
    try:
        waiter = asyncio.create_task(
            manager.wait(repo_root, task_id=None, task_ids=task_ids, timeout_seconds=60, event_sink=stuck_sink)
        )
        for entered in in_sink.values():
            await asyncio.wait_for(entered.wait(), timeout=30)
        release[task_ids[0]].set()
        lookup = await waiter
        # Read before anything else runs: only wait_run itself can have ended them.
        ended_by_wait = sorted(cancelled_in_sink)
    finally:
        for event in release.values():
            event.set()
        await asyncio.gather(*runs)

    assert lookup.result is not None and lookup.result.summary == task_ids[0]
    assert ended_by_wait == sorted(task_ids)


@pytest.mark.asyncio
async def test_a_failed_run_whose_result_cannot_be_written_still_answers_lookups(tmp_path: Path) -> None:
    """A worker that planted a directory at result.json must not make every later lookup raise."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "unwritable")
    spec.artifacts.result_json.unlink(missing_ok=True)
    (spec.artifacts.result_json / "occupied").mkdir(parents=True)

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            raise RuntimeError("worker sabotaged its run")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)
    waited = await manager.wait(repo_root, task_id="unwritable", task_ids=None, timeout_seconds=30)
    looked_up = manager.get(repo_root, "unwritable")

    for lookup in (waited, looked_up):
        assert lookup.result is not None
        assert lookup.result.summary.startswith("Could not write result.json: ")
        assert "Background run failed: worker sabotaged its run" in lookup.result.warnings


@pytest.mark.parametrize("launched", [False, True])
def test_a_run_that_raises_reports_a_prelaunch_failure_only_if_its_worker_never_started(
    tmp_path: Path, launched: bool
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "re-raised").model_copy(update={"tool": ToolName.REVERSE_ENGINEER, "ghidra_available": True})
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    run = ActiveRun(spec=spec, task=None, process=object() if launched else None)
    runtime = SimpleNamespace(private_root=tmp_path / "gone-private", scratch_root=tmp_path / "gone-scratch")

    runner._release_runtime(run, spec, runtime, None, failure=OSError("disk full"), cancelled=False)  # type: ignore[arg-type]

    persisted = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted.summary == "OSError: disk full"
    assert persisted.reverse_engineer_details is not None
    expected = GhidraUsageMode.NO_ACTIVITY if launched else GhidraUsageMode.PRELAUNCH_FAILURE
    assert persisted.reverse_engineer_details.ghidra.mode == expected


def test_background_run_manager_treats_traversal_task_id_as_not_found(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = manager.get(repo_root, "../../outside")

    assert lookup.state == AsyncRunState.NOT_FOUND
    assert lookup.summary.startswith("Run not found")
    assert lookup.result is None


@pytest.mark.asyncio
async def test_waiting_on_every_live_run_ignores_finished_runs_and_other_repositories(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    other_root = tmp_path / "other"
    other_root.mkdir()
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            if resolved.repo_root == other_root:
                await release.wait()
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(_spec(repo_root, "done-here"))
    manager.start(_spec(other_root, "live-elsewhere"))
    try:
        finished = await manager.wait(repo_root, task_id="done-here", task_ids=None, timeout_seconds=30)
        assert finished.state == AsyncRunState.FINISHED

        lookup = await manager.wait(repo_root, task_id=None, task_ids=None, timeout_seconds=0.05)

        assert lookup.state == AsyncRunState.NOT_FOUND
        assert "No live background runs" in lookup.summary
    finally:
        release.set()
        await manager.wait(other_root, task_id="live-elsewhere", task_ids=None, timeout_seconds=30)


@pytest.mark.asyncio
@pytest.mark.parametrize("left_behind", ["nothing", "placeholder", "final_error"])
async def test_a_cancelled_background_run_keeps_only_a_cancel_the_runner_recorded(
    tmp_path: Path, left_behind: str
) -> None:
    """Only a final cancelled result is the runner's own account of the cancel;
    anything else on disk is replaced by the background cancellation."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "cancelled-early")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            if left_behind != "nothing":
                written = blocked_response(
                    resolved,
                    "Run did not complete." if left_behind == "placeholder" else "RuntimeError: boom",
                    stop_reason=StopReason.CANCELLED if left_behind == "placeholder" else StopReason.ERROR,
                    placeholder=left_behind == "placeholder",
                )
                write_json(resolved.artifacts.result_json, written.model_dump(mode="json", by_alias=True))
            raise asyncio.CancelledError()

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)
    lookup = await manager.wait(repo_root, task_id="cancelled-early", task_ids=None, timeout_seconds=30)

    assert lookup.result is not None
    assert lookup.result.summary == "Background run was cancelled before completion."
    assert lookup.result.stop_reason == StopReason.CANCELLED
    assert lookup.result.result_state == ResultArtifactState.FINAL
    persisted = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted.summary == "Background run was cancelled before completion."


# ------------------------------------------------------------------ continue_run follow-ups

_SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"


def _follow_up(spec: ResolvedInvocation, parent: str = "parent-run") -> ResolvedInvocation:
    from dobby_subagent_mcp.models import FollowUp

    return spec.model_copy(update={"follow_up": FollowUp(parent_task_id=parent, session_id=_SESSION)})


@pytest.mark.asyncio
async def test_every_lookup_of_a_running_run_names_its_provider(tmp_path: Path) -> None:
    """The provider is known from the start, so a run still going names it as the start_run handle did."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    gemini = _spec(repo_root, "gemini-run").model_copy(update={"provider": Provider.GEMINI})
    codex = _spec(repo_root, "codex-run")
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await release.wait()
            return _result(resolved).model_copy(update={"provider": resolved.provider})

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    assert manager.start(gemini).provider == Provider.GEMINI
    assert manager.start(codex).provider == Provider.CODEX

    assert manager.get(repo_root, "gemini-run").provider == Provider.GEMINI
    assert manager.get(repo_root, "codex-run").provider == Provider.CODEX
    single = await manager.wait(repo_root, task_id="gemini-run", task_ids=None, timeout_seconds=0.01)
    assert (single.state, single.provider) == (AsyncRunState.RUNNING, Provider.GEMINI)
    # A wait on several runs describes the first one still running.
    multi = await manager.wait(repo_root, task_id=None, task_ids=["gemini-run", "codex-run"], timeout_seconds=0.01)
    assert (multi.state, multi.task_id, multi.provider) == (AsyncRunState.RUNNING, "gemini-run", Provider.GEMINI)
    multi = await manager.wait(repo_root, task_id=None, task_ids=["codex-run", "gemini-run"], timeout_seconds=0.01)
    assert (multi.task_id, multi.provider) == ("codex-run", Provider.CODEX)
    assert {run.task_id: run.provider for run in manager.list(repo_root).runs} == {
        "gemini-run": Provider.GEMINI,
        "codex-run": Provider.CODEX,
    }

    release.set()
    done = await manager.wait(repo_root, task_id="gemini-run", task_ids=None, timeout_seconds=5)
    assert (done.state, done.provider) == (AsyncRunState.FINISHED, Provider.GEMINI)
    await manager.wait(repo_root, task_id="codex-run", task_ids=None, timeout_seconds=5)


@pytest.mark.parametrize("placeholder", [True, False])
def test_a_run_without_a_final_result_still_names_its_parent(tmp_path: Path, placeholder: bool) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _follow_up(_spec(repo_root, "stub-task"), parent="p1")
    write_json(spec.artifacts.request_json, {"task_id": "stub-task", "parent_task_id": "p1"})
    if placeholder:
        DobbyRunner._write_aborted_stub(spec)
    manager = BackgroundRunManager(object())  # type: ignore[arg-type]

    lookup = manager.get(repo_root, "stub-task")

    assert (lookup.state, lookup.parent_task_id, lookup.continuable_until) == (AsyncRunState.UNKNOWN, "p1", None)


# ------------------------------------------------------------------ cancel_run


def _real_runner(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DobbyRunner:
    from stop_harness import make_fake_bins, make_fake_codex_home

    bins = make_fake_bins(tmp_path / "bin")
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", "60")
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
        codex_binary=str(bins["codex"]),
    )


@pytest.mark.asyncio
async def test_cancel_run_of_a_run_that_has_not_started_yet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dobby_subagent_mcp.background_runs import CANCEL_RUN_REASON

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    runner = _real_runner(repo_root, tmp_path, monkeypatch)
    manager = BackgroundRunManager(runner)
    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="gpt-fake", prompt="p", repo_root=str(repo_root))
    )
    handle = manager.start(spec)

    # No await between: the background task never got to run.
    lookup = await manager.cancel(repo_root, handle.task_id)

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.stop_reason == StopReason.CANCELLED
    assert lookup.summary == CANCEL_RUN_REASON
    assert json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))["result_state"] == "final"
