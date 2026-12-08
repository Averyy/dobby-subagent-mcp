import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import dobby_subagent_mcp.background_runs as background_runs_module
from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.errors import RunnerError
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
    WorktreeIsolation,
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


@pytest.mark.asyncio
async def test_background_run_manager_returns_finished_result_for_live_entry(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "live-task")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            return _result(resolved, summary="live result")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    handle = manager.start(spec)

    assert handle.state == AsyncRunState.RUNNING
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    lookup = manager.get(repo_root, spec.artifacts.run_dir.name)

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "live result"
    assert lookup.status == RunStatus.SUCCESS
    assert lookup.result_state == ResultArtifactState.FINAL


@pytest.mark.asyncio
async def test_an_isolated_build_is_tracked_under_the_callers_checkout(tmp_path: Path) -> None:
    """Every lookup names the caller's checkout, never the worktree the worker runs in."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    worktree = repo_root / ".dobby" / "worktrees" / "iso-task"
    worktree.mkdir(parents=True)
    spec = _spec(repo_root, "iso-task").model_copy(
        update={
            "repo_root": worktree,
            "isolation": WorktreeIsolation(
                caller_root=repo_root,
                worktree=worktree,
                branch="dobby/iso-task",
                start_point="HEAD",
                start_commit="0" * 40,
            ),
        }
    )
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await release.wait()
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    handle = manager.start(spec)
    try:
        assert handle.repo_root == str(repo_root)
        assert manager.get(repo_root, "iso-task").state == AsyncRunState.RUNNING
        assert manager.get(worktree, "iso-task").state == AsyncRunState.NOT_FOUND
        waited = await manager.wait(repo_root, task_id=None, task_ids=None, timeout_seconds=0.05)
        assert waited.state == AsyncRunState.RUNNING and waited.pending_task_ids == ["iso-task"]
    finally:
        release.set()
        await manager.wait(repo_root, task_id="iso-task", task_ids=None, timeout_seconds=30)


@pytest.mark.asyncio
async def test_starting_new_run_prunes_finished_entries(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]

    first = _spec(repo_root, "first-task")
    manager.start(first)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    # run_resolved persists result.json before the task completes; the fake
    # runner doesn't, so write it here to model production.
    write_json(first.artifacts.result_json, _result(first).model_dump(mode="json"))

    first_key = manager._key(repo_root, first.artifacts.run_dir.name)
    # Still retained immediately after completion so a post-done get() serves
    # the result from memory.
    assert first_key in manager._entries

    # Starting new work prunes the finished entry so its ToolResponse isn't
    # retained for the server's lifetime; the result stays resolvable via the
    # persisted artifacts.
    manager.start(_spec(repo_root, "second-task"))
    assert first_key not in manager._entries
    assert manager.get(repo_root, first.artifacts.run_dir.name).state == AsyncRunState.FINISHED


def test_background_run_manager_can_recover_result_from_artifacts(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "artifact-task")
    result = _result(spec, summary="artifact result")
    write_json(spec.artifacts.result_json, result.model_dump(mode="json"))

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = manager.get(repo_root, spec.artifacts.run_dir.name)

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "artifact result"
    assert lookup.result_state == ResultArtifactState.FINAL


def test_background_run_manager_treats_placeholder_result_as_unknown(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "placeholder-task")
    placeholder = _result(spec, summary="placeholder only").model_copy(
        update={"result_state": ResultArtifactState.PLACEHOLDER}
    )
    write_json(spec.artifacts.result_json, placeholder.model_dump(mode="json"))

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = manager.get(repo_root, spec.artifacts.run_dir.name)

    assert lookup.state == AsyncRunState.UNKNOWN
    assert lookup.result is None
    assert lookup.status is None
    assert lookup.result_state == ResultArtifactState.PLACEHOLDER
    assert "placeholder result artifact" in lookup.summary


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
async def test_background_run_manager_wait_returns_finished_result(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "wait-finish")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(0.05)
            return _result(resolved, summary="waited result")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)

    lookup = await manager.wait(
        repo_root, task_id=spec.artifacts.run_dir.name, task_ids=None, timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "waited result"


@pytest.mark.asyncio
async def test_background_run_manager_wait_returns_running_on_timeout(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "wait-timeout")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(5)
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)

    lookup = await manager.wait(
        repo_root, task_id=spec.artifacts.run_dir.name, task_ids=None, timeout_seconds=0.05
    )

    assert lookup.state == AsyncRunState.RUNNING
    assert lookup.result is None
    assert "still active" in lookup.summary
    assert "Keep calling wait_run" in lookup.summary
    assert lookup.pending_task_ids == [spec.artifacts.run_dir.name]


@pytest.mark.asyncio
async def test_background_run_manager_wait_finds_entry_on_case_insensitive_fs(tmp_path: Path) -> None:
    repo_root = tmp_path / "Repo"
    repo_root.mkdir()
    case_variant = Path(str(repo_root).replace("Repo", "repo", 1))
    if not case_variant.exists() or case_variant.stat().st_ino != repo_root.stat().st_ino:
        pytest.skip("Requires a case-insensitive filesystem (e.g., default macOS APFS)")

    spec = _spec(repo_root, "case-mismatch")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(0.05)
            return _result(resolved, summary="case-insensitive waited")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)

    lookup = await manager.wait(
        case_variant, task_id=spec.artifacts.run_dir.name, task_ids=None, timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "case-insensitive waited"


@pytest.mark.asyncio
async def test_background_run_manager_wait_falls_back_to_artifacts(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "wait-artifact")
    write_json(spec.artifacts.result_json, _result(spec, summary="on disk").model_dump(mode="json"))

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = await manager.wait(
        repo_root, task_id=spec.artifacts.run_dir.name, task_ids=None, timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "on disk"


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_returns_first_to_finish(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    fast = _spec(repo_root, "fast")
    slow = _spec(repo_root, "slow")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            delay = 0.02 if resolved.artifacts.run_dir.name == "fast" else 5.0
            await asyncio.sleep(delay)
            return _result(resolved, summary=resolved.artifacts.run_dir.name)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(fast)
    manager.start(slow)

    lookup = await manager.wait(
        repo_root, task_id=None, task_ids=["slow", "fast"], timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "fast"
    assert lookup.pending_task_ids == ["slow"]


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_timeout_reports_all_pending(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    a = _spec(repo_root, "alpha")
    b = _spec(repo_root, "beta")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(5)
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(a)
    manager.start(b)

    lookup = await manager.wait(
        repo_root, task_id=None, task_ids=["alpha", "beta"], timeout_seconds=0.05
    )

    assert lookup.state == AsyncRunState.RUNNING
    assert lookup.result is None
    assert set(lookup.pending_task_ids) == {"alpha", "beta"}
    assert "Keep calling wait_run" in lookup.summary
    assert "pending_task_ids" in lookup.summary


@pytest.mark.asyncio
async def test_background_run_manager_wait_all_live_defaults_to_running_runs(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    fast = _spec(repo_root, "only-fast")
    slow = _spec(repo_root, "only-slow")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            delay = 0.02 if "fast" in resolved.artifacts.run_dir.name else 5.0
            await asyncio.sleep(delay)
            return _result(resolved, summary=resolved.artifacts.run_dir.name)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(fast)
    manager.start(slow)

    lookup = await manager.wait(repo_root, task_id=None, task_ids=None, timeout_seconds=5)

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "only-fast"
    assert lookup.pending_task_ids == ["only-slow"]


@pytest.mark.asyncio
async def test_background_run_manager_wait_all_live_returns_not_found_when_empty(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = await manager.wait(repo_root, task_id=None, task_ids=None, timeout_seconds=5)

    assert lookup.state == AsyncRunState.NOT_FOUND
    assert "No live background runs" in lookup.summary


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_skips_stale_ids_for_live_finished(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    # "stale" is never started, so it has no registry entry and no artifact directory.
    live = _spec(repo_root, "live-fast")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(0.02)
            return _result(resolved, summary="finished live")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(live)

    lookup = await manager.wait(
        repo_root, task_id=None, task_ids=["stale", "live-fast"], timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "finished live"
    assert lookup.pending_task_ids == ["stale"]


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_stale_with_artifact_wins_over_live_running(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    stale = _spec(repo_root, "stale-finished")
    write_json(
        stale.artifacts.result_json, _result(stale, summary="on disk winner").model_dump(mode="json")
    )
    live = _spec(repo_root, "live-slow")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(5)
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(live)

    lookup = await manager.wait(
        repo_root,
        task_id=None,
        task_ids=["live-slow", "stale-finished"],
        timeout_seconds=5,
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "on disk winner"
    assert lookup.pending_task_ids == ["live-slow"]


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_timeout_excludes_stale_from_pending(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    # "stale" has no entry and no artifacts. live-a is running.
    live_a = _spec(repo_root, "live-a")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(5)
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(live_a)

    lookup = await manager.wait(
        repo_root, task_id=None, task_ids=["stale", "live-a"], timeout_seconds=0.05
    )

    assert lookup.state == AsyncRunState.RUNNING
    assert lookup.pending_task_ids == ["live-a"]
    assert "stale" not in lookup.pending_task_ids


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
async def test_background_run_manager_wait_dedupes_repeated_task_ids(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "dup-task")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(0.02)
            return _result(resolved, summary="dup-result")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)

    lookup = await manager.wait(
        repo_root, task_id=None, task_ids=["dup-task", "dup-task"], timeout_seconds=5
    )

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.result is not None
    assert lookup.result.summary == "dup-result"
    assert lookup.pending_task_ids == []


@pytest.mark.asyncio
async def test_background_run_manager_wait_survives_waiter_cancellation(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "shielded")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(0.2)
            return _result(resolved, summary="survived")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)

    waiter = asyncio.create_task(
        manager.wait(repo_root, task_id="shielded", task_ids=None, timeout_seconds=5)
    )
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    follow_up = await manager.wait(
        repo_root, task_id="shielded", task_ids=None, timeout_seconds=5
    )
    assert follow_up.state == AsyncRunState.FINISHED
    assert follow_up.result is not None
    assert follow_up.result.summary == "survived"


@pytest.mark.asyncio
async def test_background_run_manager_wait_multi_survives_waiter_cancellation(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    a = _spec(repo_root, "multi-a")
    b = _spec(repo_root, "multi-b")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await asyncio.sleep(0.2)
            return _result(resolved, summary=resolved.artifacts.run_dir.name)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(a)
    manager.start(b)

    waiter = asyncio.create_task(
        manager.wait(
            repo_root, task_id=None, task_ids=["multi-a", "multi-b"], timeout_seconds=5
        )
    )
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    follow_up = await manager.wait(
        repo_root, task_id=None, task_ids=["multi-a", "multi-b"], timeout_seconds=5
    )
    assert follow_up.state == AsyncRunState.FINISHED
    assert follow_up.result is not None
    assert follow_up.result.summary in {"multi-a", "multi-b"}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_sink", [False, True])
async def test_wait_subscribes_to_live_events_only_while_it_has_a_sink_to_feed(tmp_path: Path, with_sink: bool) -> None:
    """A waiter with nowhere to send events takes no subscription, and a waiter
    that times out drops its subscription even though the run goes on."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "subscribed")
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await release.wait()
            return _result(resolved)

    async def sink(event: dict, count: int, task_id: str) -> None:
        raise AssertionError("the run emits no events")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)
    entry = manager._entries[manager._key(repo_root, "subscribed")]
    try:
        waiter = asyncio.create_task(
            manager.wait(
                repo_root,
                task_id="subscribed",
                task_ids=None,
                timeout_seconds=0.2,
                event_sink=sink if with_sink else None,
            )
        )
        await asyncio.sleep(0.05)
        subscribed_while_waiting = len(entry.subscribers)
        lookup = await waiter
        # Checked while the run is still going: finishing it clears every subscriber anyway.
        subscribed_after_returning = len(entry.subscribers)
    finally:
        release.set()
        await entry.task

    assert lookup.state == AsyncRunState.RUNNING
    assert subscribed_while_waiting == (1 if with_sink else 0)
    assert subscribed_after_returning == 0


@pytest.mark.asyncio
async def test_wait_on_several_runs_forwards_each_runs_events_under_its_task_id(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subscribed = asyncio.Event()
    finish = {"first": asyncio.Event(), "second": asyncio.Event()}

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            name = resolved.artifacts.run_dir.name
            await subscribed.wait()
            await event_sink({"type": name}, 1)
            await finish[name].wait()
            return _result(resolved, summary=name)

    received: list[tuple[dict, int, str]] = []

    async def sink(event: dict, count: int, task_id: str) -> None:
        received.append((event, count, task_id))

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(_spec(repo_root, "first"))
    manager.start(_spec(repo_root, "second"))
    try:
        waiter = asyncio.create_task(
            manager.wait(repo_root, task_id=None, task_ids=["first", "second"], timeout_seconds=5, event_sink=sink)
        )
        await asyncio.sleep(0.05)
        subscribed.set()
        for _ in range(200):
            if len(received) == 2:
                break
            await asyncio.sleep(0.01)
        finish["first"].set()
        lookup = await waiter
    finally:
        for event in finish.values():
            event.set()
        await asyncio.gather(*(entry.task for entry in manager._entries.values()))

    assert sorted(received, key=lambda item: item[2]) == [
        ({"type": "first"}, 1, "first"),
        ({"type": "second"}, 1, "second"),
    ]
    assert lookup.result is not None and lookup.result.summary == "first"
    assert lookup.pending_task_ids == ["second"]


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
async def test_a_timed_out_wait_on_several_runs_lets_go_of_every_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callers re-poll wait_run for as long as runs go on, so each timed-out call
    must release what it attached to them rather than pile up on the runs."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await release.wait()
            return _result(resolved)

    shields: list[asyncio.Future] = []
    real_shield = asyncio.shield

    def recording_shield(awaitable):  # type: ignore[no-untyped-def]
        outer = real_shield(awaitable)
        shields.append(outer)
        return outer

    monkeypatch.setattr(background_runs_module.asyncio, "shield", recording_shield)
    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(_spec(repo_root, "first"))
    manager.start(_spec(repo_root, "second"))
    runs = [entry.task for entry in manager._entries.values()]
    try:
        lookup = await manager.wait(repo_root, task_id=None, task_ids=["first", "second"], timeout_seconds=0.01)
        still_attached = [outer for outer in shields if not outer.done()]
    finally:
        release.set()
        await asyncio.gather(*runs)

    assert lookup.state == AsyncRunState.RUNNING
    assert lookup.pending_task_ids == ["first", "second"]
    assert len(shields) == 2
    assert still_attached == []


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker_launched", "expected_mode"),
    [
        # No runner artifact: the run failed before the worker could start.
        (None, GhidraUsageMode.PRELAUNCH_FAILURE),
        # The runner recorded a failure after the worker started.
        (True, GhidraUsageMode.NO_ACTIVITY),
        # ...or before.
        (False, GhidraUsageMode.PRELAUNCH_FAILURE),
    ],
)
async def test_a_failed_background_reverse_engineer_run_keeps_the_runners_ghidra_report(
    tmp_path: Path, worker_launched: bool | None, expected_mode: GhidraUsageMode
) -> None:
    """Only the runner knows whether the worker started; the background response must not overrule it."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "re-failed").model_copy(
        update={"tool": ToolName.REVERSE_ENGINEER, "ghidra_available": True}
    )

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            if worker_launched is not None:
                failed = blocked_response(
                    resolved,
                    "RuntimeError: bridge exploded",
                    stop_reason=StopReason.ERROR,
                    launched=worker_launched,
                )
                write_json(resolved.artifacts.result_json, failed.model_dump(mode="json", by_alias=True))
            raise RuntimeError("bridge exploded")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)
    lookup = await manager.wait(repo_root, task_id="re-failed", task_ids=None, timeout_seconds=30)

    assert lookup.result is not None and lookup.result.summary == "Background run failed: bridge exploded"
    details = lookup.result.reverse_engineer_details
    assert details is not None and details.ghidra.mode == expected_mode
    persisted = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted.reverse_engineer_details == details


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


@pytest.mark.parametrize(
    ("launched", "expected"),
    [(False, GhidraUsageMode.PRELAUNCH_FAILURE), (True, GhidraUsageMode.DIRECT_MCP)],
)
def test_a_cancelled_run_reports_the_ghidra_use_its_worker_logged(
    tmp_path: Path, launched: bool, expected: GhidraUsageMode
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "re-cancelled").model_copy(
        update={"tool": ToolName.REVERSE_ENGINEER, "ghidra_available": True}
    )
    # What the worker logged before the cancel. Unread unless it launched.
    spec.artifacts.events_jsonl.write_text(
        json.dumps({"type": "tool_call", "toolCallId": "c1", "title": "ghidra.decompile_function", "status": "completed"})
        + "\n",
        encoding="utf-8",
    )
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    run = ActiveRun(spec=spec, task=None, process=object() if launched else None)
    runtime = SimpleNamespace(private_root=tmp_path / "gone-private", scratch_root=tmp_path / "gone-scratch")

    runner._release_runtime(run, spec, runtime, None, failure=None, cancelled=True)  # type: ignore[arg-type]

    persisted = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted.stop_reason == StopReason.CANCELLED
    assert persisted.result_state == ResultArtifactState.FINAL
    assert persisted.reverse_engineer_details is not None
    assert persisted.reverse_engineer_details.ghidra.mode == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["cli_refused", "cli_timed_out", "snapshot_timed_out"])
async def test_a_run_stopped_before_its_worker_launched_reports_a_prelaunch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """A refused or timed-out CLI check and a timed-out baseline snapshot all end
    the run before the worker starts, so Ghidra could not have run."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    async def check_cli(*_args, **_kwargs) -> None:
        if stop == "cli_refused":
            raise RunnerError("codex-cli 0.169.0 is too old; Dobby needs 0.170.0 or newer")
        if stop == "cli_timed_out":
            raise asyncio.TimeoutError

    async def baseline_snapshot(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise asyncio.TimeoutError

    async def never_launched(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("the worker must not launch")

    monkeypatch.setattr("dobby_subagent_mcp.backends.codex.worker.ensure_codex_ready", check_cli)
    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", baseline_snapshot)
    monkeypatch.setattr("dobby_subagent_mcp.runner._create_process_with_deadline", never_launched)
    spec = runner.prepare(
        ToolName.REVERSE_ENGINEER,
        InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="inspect", repo_root=str(repo_root)),
    ).model_copy(update={"ghidra_available": True})

    response = await runner.run_resolved(spec)

    assert response.stop_reason == (StopReason.ERROR if stop == "cli_refused" else StopReason.TIMEOUT)
    assert response.reverse_engineer_details is not None
    assert response.reverse_engineer_details.ghidra.mode == GhidraUsageMode.PRELAUNCH_FAILURE
    persisted = ToolResponse.model_validate_json(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted.reverse_engineer_details == response.reverse_engineer_details


@pytest.mark.asyncio
async def test_an_uncancellable_wait_with_no_time_left_never_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the clock exactly at the deadline, cancel_run's wait gives up at once instead of polling a zero timeout."""
    release = asyncio.Event()
    run = asyncio.create_task(release.wait())
    loop = asyncio.get_running_loop()
    real_time = loop.time
    frozen = real_time()
    frozen_reads: list[float] = []

    def clock() -> float:
        # The wait's first two reads (its deadline, then the time left) see
        # one instant; everything else, the event loop included, runs on real time.
        if sys._getframe(1).f_code.co_name == "_wait_uncancelled" and len(frozen_reads) < 2:
            frozen_reads.append(frozen)
            return frozen
        return real_time()

    monkeypatch.setattr(loop, "time", clock)
    real_wait = asyncio.wait
    waits: list[float | None] = []

    async def recording_wait(fs, *, timeout=None, **kwargs):  # type: ignore[no-untyped-def]
        waits.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    monkeypatch.setattr(background_runs_module.asyncio, "wait", recording_wait)
    try:
        await background_runs_module._wait_uncancelled(run, 0.0)
        still_running = not run.done()
    finally:
        release.set()
        await run

    assert len(frozen_reads) == 2
    assert waits == []
    assert still_running


@pytest.mark.asyncio
async def test_background_run_manager_wait_rejects_conflicting_inputs(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await manager.wait(repo_root, task_id="x", task_ids=["y"], timeout_seconds=1)
    with pytest.raises(ValueError):
        await manager.wait(repo_root, task_id=None, task_ids=[], timeout_seconds=1)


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


def test_background_run_manager_ignores_symlinked_runs_root_when_listing(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    artifacts_root = repo_root / ".dobby"
    artifacts_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "escaped-task").mkdir()
    (artifacts_root / "runs").symlink_to(outside, target_is_directory=True)

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    listing = manager.list(repo_root, limit=10)

    assert listing.repo_root == str(repo_root)
    assert listing.runs == []


def test_background_run_manager_lists_recent_runs(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    first = _spec(repo_root, "task-one")
    second = _spec(repo_root, "task-two")
    write_json(first.artifacts.result_json, _result(first, summary="first").model_dump(mode="json"))
    write_json(second.artifacts.result_json, _result(second, summary="second").model_dump(mode="json"))

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    listing = manager.list(repo_root, limit=10)

    assert listing.repo_root == str(repo_root)
    assert {run.task_id for run in listing.runs} == {"task-one", "task-two"}


def test_listing_shows_only_real_run_directories_newest_first(tmp_path: Path) -> None:
    """A stray file or a symlink in the runs directory is not a run, however recent."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    specs = [_spec(repo_root, name) for name in ("oldest", "middle", "newest")]
    for spec in specs:
        write_json(spec.artifacts.result_json, _result(spec).model_dump(mode="json"))
    runs_root = specs[0].artifacts.run_dir.parent
    outside = tmp_path / "outside-run"
    outside.mkdir()
    (runs_root / "linked").symlink_to(outside, target_is_directory=True)
    (runs_root / "notes.txt").write_text("not a run\n", encoding="utf-8")
    now = time.time()
    for age, spec in zip((300, 200, 100), specs, strict=True):
        os.utime(spec.artifacts.run_dir, (now - age, now - age))
    for newer in (outside, runs_root / "notes.txt"):
        os.utime(newer, (now, now))

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:  # pragma: no cover
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]

    assert [run.task_id for run in manager.list(repo_root, limit=10).runs] == ["newest", "middle", "oldest"]
    assert [run.task_id for run in manager.list(repo_root, limit=2).runs] == ["newest", "middle"]


def test_listing_orders_runs_by_when_they_started_not_when_they_last_wrote(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    specs = {name: _spec(repo_root, name) for name in ("early", "late", "starting")}
    now = time.time()
    # "early" finished last, so its directory is the newest; "starting" has no
    # request.json yet, and goes by its directory.
    for name, started, written in (("early", 300, 1), ("late", 100, 90), ("starting", None, 200)):
        spec = specs[name]
        write_json(spec.artifacts.result_json, _result(spec).model_dump(mode="json"))
        if started is not None:
            write_json(spec.artifacts.request_json, {})
            os.utime(spec.artifacts.request_json, (now - started, now - started))
        os.utime(spec.artifacts.run_dir, (now - written, now - written))

    listed = BackgroundRunManager(SimpleNamespace()).list(repo_root).runs  # type: ignore[arg-type]

    assert [run.task_id for run in listed] == ["late", "starting", "early"]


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


@pytest.mark.asyncio
async def test_background_failure_keeps_the_runner_cleanup_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start_run must not discard "credentials still on disk" reporting.

    run_resolved persists the real cause and its cleanup warnings before the
    exception reaches the background manager. Overwriting result.json with the
    thinner background response dropped exactly that, on the path where the
    artifact is the only record a caller ever sees.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    manager = BackgroundRunManager(runner)

    leak = (
        "Failed to delete private runtime containing copied credentials and "
        "session data at /tmp/private-runtime: resource busy"
    )

    async def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("codex exploded")

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", boom)
    monkeypatch.setattr(
        "dobby_subagent_mcp.runner.cleanup_private_runtime",
        lambda path, logger=None: leak,
    )

    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="inspect", repo_root=str(repo_root))
    )
    handle = manager.start(spec)
    await manager.wait(repo_root, None, [handle.task_id], 30.0)

    persisted = json.loads(
        (repo_root / ".dobby" / "runs" / handle.task_id / "result.json").read_text(
            encoding="utf-8"
        )
    )

    assert persisted["status"] == "error"
    assert any(leak in warning for warning in persisted["warnings"])
    assert any("codex exploded" in warning for warning in persisted["warnings"])


@pytest.mark.asyncio
async def test_cancelled_background_run_does_not_report_the_pre_run_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stub written before a run starts is not a finding.

    run_resolved seeds result.json with a placeholder and the cancel path
    deliberately leaves it, so folding any error artifact in reported "Dobby was
    cancelled or killed … the normal completion path would have overwritten
    this file" as a warning on a final result.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    manager = BackgroundRunManager(runner)

    async def cancel_mid_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise asyncio.CancelledError()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", cancel_mid_run)

    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="inspect", repo_root=str(repo_root))
    )
    handle = manager.start(spec)
    await manager.wait(repo_root, None, [handle.task_id], 30.0)

    persisted = json.loads(
        (repo_root / ".dobby" / "runs" / handle.task_id / "result.json").read_text(
            encoding="utf-8"
        )
    )

    assert not any(
        "cancelled or killed" in warning for warning in persisted["warnings"]
    ), persisted["warnings"]
    assert not any(
        "would have overwritten this file" in warning
        for warning in persisted["warnings"]
    )


@pytest.mark.asyncio
async def test_background_failure_reports_the_cause_once_and_keeps_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two layers word the same exception differently, so dedupe missed it."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    manager = BackgroundRunManager(runner)

    async def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("codex exploded")

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", boom)

    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="inspect", repo_root=str(repo_root))
    )
    handle = manager.start(spec)
    await manager.wait(repo_root, None, [handle.task_id], 30.0)

    persisted = json.loads(
        (repo_root / ".dobby" / "runs" / handle.task_id / "result.json").read_text(
            encoding="utf-8"
        )
    )

    mentions = [w for w in persisted["warnings"] if "codex exploded" in w]
    assert len(mentions) == 1, persisted["warnings"]
    assert persisted["duration_ms"] is not None


# ------------------------------------------------------------------ continue_run follow-ups

_SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"


def _follow_up(spec: ResolvedInvocation, parent: str = "parent-run") -> ResolvedInvocation:
    from dobby_subagent_mcp.models import FollowUp

    return spec.model_copy(update={"follow_up": FollowUp(parent_task_id=parent, session_id=_SESSION)})


def _keep_session(spec: ResolvedInvocation, tmp_path: Path, *, created: float | None = None) -> None:
    from dobby_subagent_mcp import retained_sessions

    home = tmp_path / f"runtime-{spec.artifacts.run_dir.name}" / "codex-home"
    rollout = home / "sessions" / f"rollout-x-{_SESSION}.jsonl"
    rollout.parent.mkdir(parents=True)
    rollout.write_text("{}\n", encoding="utf-8")
    clock = time.time if created is None else (lambda: created)
    assert retained_sessions.retain(spec, _SESSION, home, clock=clock) is None


@pytest.mark.asyncio
async def test_a_follow_ups_handle_and_lookups_name_the_run_it_continued(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _follow_up(_spec(repo_root, "follow-task"))
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await release.wait()
            return _result(resolved).model_copy(update={"parent_task_id": resolved.parent_task_id})

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    handle = manager.start(spec)

    assert handle.parent_task_id == "parent-run"
    assert handle.summary.startswith(
        "Started follow-up review run follow-task continuing parent-run. Call wait_run(task_id='follow-task')"
    )
    running = manager.get(repo_root, "follow-task")
    assert (running.state, running.parent_task_id, running.continuable_until) == (
        AsyncRunState.RUNNING, "parent-run", None
    )
    timed_out = await manager.wait(repo_root, task_id="follow-task", task_ids=None, timeout_seconds=0.01)
    assert (timed_out.state, timed_out.parent_task_id) == (AsyncRunState.RUNNING, "parent-run")
    release.set()
    finished = await manager.wait(repo_root, task_id="follow-task", task_ids=None, timeout_seconds=5)
    assert (finished.state, finished.parent_task_id) == (AsyncRunState.FINISHED, "parent-run")
    assert manager.is_running(repo_root, "follow-task") is False


@pytest.mark.asyncio
async def test_a_new_runs_handle_continues_nothing(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            await release.wait()
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    handle = manager.start(_spec(repo_root, "new-task"))

    assert handle.parent_task_id is None
    assert handle.summary.startswith("Started background review run new-task. ")
    assert manager.is_running(repo_root, "new-task") is True
    assert manager.is_running(repo_root, "other") is False
    release.set()
    await manager.wait(repo_root, task_id="new-task", task_ids=None, timeout_seconds=5)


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


@pytest.mark.parametrize(
    ("in_result", "in_request", "expected"),
    [
        ("from-result", "from-request", "from-result"),
        (None, "from-request", "from-request"),
        (None, None, None),
        (None, 42, None),
        (None, "", None),
    ],
)
def test_a_finished_runs_parent_comes_from_its_result_then_its_request(
    tmp_path: Path, in_result: str | None, in_request: object, expected: str | None
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "done-task")
    write_json(spec.artifacts.result_json, _result(spec).model_copy(update={"parent_task_id": in_result}).model_dump(mode="json"))
    write_json(spec.artifacts.request_json, {"task_id": "done-task", "parent_task_id": in_request})
    manager = BackgroundRunManager(object())  # type: ignore[arg-type]

    assert manager.get(repo_root, "done-task").parent_task_id == expected
    assert manager.list(repo_root).runs[0].parent_task_id == expected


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


@pytest.mark.parametrize("store", ["none", "kept", "expired"])
def test_continuable_until_is_read_live_from_the_kept_session(tmp_path: Path, store: str) -> None:
    from dobby_subagent_mcp import retained_sessions
    from dobby_subagent_mcp.models import RETAINED_SESSION_TTL_SECONDS

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "kept-task")
    # Never read from result.json: a value there is ignored.
    write_json(spec.artifacts.result_json, {**_result(spec).model_dump(mode="json"), "continuable_until": "forged"})
    created = time.time() - (RETAINED_SESSION_TTL_SECONDS + 5 if store == "expired" else 0)
    if store != "none":
        _keep_session(spec, tmp_path, created=created)
    manager = BackgroundRunManager(object())  # type: ignore[arg-type]

    lookup = manager.get(repo_root, "kept-task")
    listed = manager.list(repo_root).runs[0]

    expected = retained_sessions.utc_iso(created + RETAINED_SESSION_TTL_SECONDS) if store == "kept" else None
    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.continuable_until == listed.continuable_until == expected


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
async def test_cancel_run_stops_a_running_background_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from stop_harness import init_repo, kill_group_quietly, pid_alive, wait_for

    from dobby_subagent_mcp.background_runs import CANCEL_RUN_REASON

    repo_root = init_repo(tmp_path / "repo")
    runner = _real_runner(repo_root, tmp_path, monkeypatch)
    manager = BackgroundRunManager(runner)
    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="gpt-fake", prompt="p", repo_root=str(repo_root))
    )
    handle = manager.start(spec)
    state_file = await asyncio.to_thread(wait_for, lambda: next(iter(spec.artifacts.run_dir.glob("fake-worker.json")), None), 30)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    private_root = runner.active_run(handle.task_id).private_root
    try:
        started = time.monotonic()
        lookup = await manager.cancel(repo_root, handle.task_id)
        assert time.monotonic() - started < 5

        assert lookup.state == AsyncRunState.FINISHED
        assert lookup.task_id == handle.task_id
        assert lookup.stop_reason == StopReason.CANCELLED
        assert lookup.status == RunStatus.ERROR
        assert lookup.result_state == ResultArtifactState.FINAL
        assert lookup.summary == CANCEL_RUN_REASON
        assert lookup.result is not None and lookup.result.summary == CANCEL_RUN_REASON
        persisted = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))
        assert persisted["summary"] == CANCEL_RUN_REASON and persisted["result_state"] == "final"
        assert not private_root.exists()
        assert not pid_alive(state["pid"])
        await asyncio.to_thread(wait_for, lambda: not pid_alive(state["grandchild_pid"]), 5)
        assert runner.active_runs() == []
        # The same shape get_run gives for the finished run.
        assert manager.get(repo_root, handle.task_id).model_dump() == lookup.model_dump()
    finally:
        kill_group_quietly(state["pgid"])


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


@pytest.mark.asyncio
async def test_cancel_run_of_an_unknown_run_cancels_nothing(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    class FakeRunner:
        pass

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    lookup = await manager.cancel(repo_root, "no-such-run")

    assert lookup.state == AsyncRunState.NOT_FOUND
    assert lookup.task_id == "no-such-run"
    assert lookup.warnings[-1] == (
        "cancel_run: run no-such-run is not a live background run of this server; nothing was cancelled."
    )


@pytest.mark.asyncio
async def test_cancel_run_of_a_finished_run_cancels_nothing(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    spec = _spec(repo_root, "done-task")

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            return _result(resolved, summary="all done")

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(spec)
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    lookup = await manager.cancel(repo_root, "done-task")

    assert lookup.state == AsyncRunState.FINISHED
    assert lookup.summary == "all done" and lookup.status == RunStatus.SUCCESS
    assert lookup.warnings == [
        "cancel_run: run done-task had already finished; nothing was cancelled."
    ]


@pytest.mark.asyncio
async def test_pending_runs_lists_only_unfinished_background_runs(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            if resolved.artifacts.run_dir.name == "slow":
                await release.wait()
            return _result(resolved)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    slow, quick = _spec(repo_root, "slow"), _spec(repo_root, "quick")
    manager.start(slow)
    manager.start(quick)
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    pending = manager.pending_runs()

    assert [run.task_id for run in pending] == ["slow"]
    assert pending[0].spec is slow and pending[0].task is not None and not pending[0].task.done()
    release.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cancelled", [True, False])
async def test_cancel_run_cleans_up_a_run_that_ignores_its_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caller_cancelled: bool
) -> None:
    """Even a cancelled cancel_run leaves a final cancelled result behind."""
    import dobby_subagent_mcp.background_runs as background_module

    monkeypatch.setattr(background_module, "_CANCEL_RUN_WAIT_SECONDS", 0.3)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    runner = _real_runner(repo_root, tmp_path, monkeypatch)
    release = asyncio.Event()

    async def stubborn(resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
        return _result(resolved, summary="late")

    monkeypatch.setattr(runner, "run_resolved", stubborn)
    manager = BackgroundRunManager(runner)
    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="gpt-fake", prompt="p", repo_root=str(repo_root))
    )
    handle = manager.start(spec)
    await asyncio.sleep(0)

    cancelling = asyncio.create_task(manager.cancel(repo_root, handle.task_id))
    try:
        if caller_cancelled:
            await asyncio.sleep(0.05)
            cancelling.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelling
        else:
            lookup = await cancelling
            assert lookup.state == AsyncRunState.FINISHED and lookup.summary == "Cancelled by cancel_run."
        persisted = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))
        assert (persisted["result_state"], persisted["stop_reason"]) == ("final", "cancelled")
        assert persisted["summary"] == "Cancelled by cancel_run."
    finally:
        release.set()
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_wait_on_several_runs_with_one_already_finished_leaves_only_the_others_pending(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    release = asyncio.Event()

    class FakeRunner:
        async def run_resolved(self, resolved: ResolvedInvocation, *, event_sink=None) -> ToolResponse:
            name = resolved.artifacts.run_dir.name
            if name == "slow":
                await release.wait()
            return _result(resolved, summary=name)

    manager = BackgroundRunManager(FakeRunner())  # type: ignore[arg-type]
    manager.start(_spec(repo_root, "quick"))
    manager.start(_spec(repo_root, "slow"))
    quick, slow = (manager._entries[manager._key(repo_root, name)] for name in ("quick", "slow"))
    try:
        await quick.task
        lookup = await manager.wait(repo_root, task_id=None, task_ids=["quick", "slow"], timeout_seconds=5)
    finally:
        release.set()
        await slow.task

    assert lookup.result is not None and lookup.result.summary == "quick"
    assert lookup.pending_task_ids == ["slow"]
