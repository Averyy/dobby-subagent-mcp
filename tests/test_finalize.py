"""The shared finalizer: one set of rules for turning any backend's outcome into a response.

These drive ``finalize_run`` directly with synthetic outcomes, so each rule is
pinned on both sides without a worker process, and both providers are held to
the same rule where they used to drift.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dobby_subagent_mcp.backends.base import ReviewVerdict, RunExit, WorkerOutcome
from dobby_subagent_mcp.finalize import (
    finalize_run,
    protected_paths_changed_warning,
    timeout_warning,
)
from dobby_subagent_mcp.models import (
    Completeness,
    InvocationRequest,
    Provider,
    RepoSnapshot,
    ResolvedInvocation,
    ReviewAgent,
    ReviewDetails,
    RunStatus,
    StopReason,
    ToolName,
    WorkerResult,
)
from dobby_subagent_mcp.paths import create_run_artifacts

GUARD = "not attributable to the worker; its sandbox blocks writes"


def _spec(tmp_path: Path, tool: ToolName = ToolName.PLAN, provider: Provider = Provider.CODEX, **request) -> ResolvedInvocation:
    return ResolvedInvocation(
        tool=tool,
        request=InvocationRequest(repo_root=str(tmp_path), provider=provider, model="m", prompt="p", **request),
        requested_timeout_seconds=600,
        requested_review_agents=list(request.get("agents", [])),
        repo_root=tmp_path,
        provider=provider,
        model="m",
        reasoning_effort="medium",
        artifacts=create_run_artifacts(tmp_path),
    )


def _worker(**overrides) -> WorkerResult:
    fields = dict(
        summary="worker summary",
        completeness=Completeness.FULL,
        important_facts=["fact"],
        next_steps=[],
        files_changed=[],
        warnings=[],
    )
    fields.update(overrides)
    return WorkerResult(**fields)


def _run(exit_code: int | None = 0, *, timeout: bool = False) -> RunExit:
    return RunExit(exit_code=exit_code, timeout_hit=timeout, stall_hit=False, duration_ms=5)


def _review(*, usable: bool, all_completed: bool = True) -> ReviewVerdict:
    return ReviewVerdict(
        details=ReviewDetails(),
        usable=usable,
        all_completed=all_completed,
        warnings=("lens warning",),
        failure="review fan-out failed",
        reported_paths=(),
    )


def _snapshot(head: str | None = "abc", **fingerprints: str) -> RepoSnapshot:
    return RepoSnapshot(head_commit=head, dirty_files=list(fingerprints), path_fingerprints=fingerprints)


async def _finalize(spec, outcome, *, run=None, baseline=None, after=..., guard=GUARD):
    baseline = baseline or _snapshot()
    return await finalize_run(
        spec,
        run or _run(),
        outcome,
        write_guard=guard,
        baseline=baseline,
        after=baseline if after is ... else after,
        baseline_dirty_contents={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("changed", "overflow"), [(10, ""), (12, " (+2 more)")])
async def test_external_changes_name_the_backend_guard_and_count_the_rest(
    tmp_path: Path, changed: int, overflow: str
) -> None:
    after = _snapshot(None, **{f"f{index}.txt": "new" for index in range(changed)})

    response = await _finalize(_spec(tmp_path), WorkerOutcome(worker_result=_worker()), baseline=_snapshot(None), after=after)

    assert response.status == RunStatus.SUCCESS
    expected = ", ".join(f"f{index}.txt" for index in range(10))
    assert (
        f"External worktree changes observed during the run ({GUARD}). Affected paths: {expected}{overflow}"
        in response.warnings
    )


@pytest.mark.asyncio
async def test_a_mutating_worker_is_taken_at_its_word_only_outside_the_repository(tmp_path: Path) -> None:
    """The snapshot sees every change inside the repository, so an in-repo path the
    worker claims but the snapshot did not see change is not listed. A write to
    an extra writable root is invisible to the snapshot and is."""
    response = await _finalize(
        _spec(tmp_path, ToolName.BUILD),
        WorkerOutcome(worker_result=_worker(files_changed=["claimed.txt", "/elsewhere/notes.txt", "real.txt"])),
        baseline=_snapshot(),
        after=_snapshot(**{"real.txt": "new"}),
    )

    assert response.files_changed == ["real.txt", "/elsewhere/notes.txt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", list(Provider))
async def test_the_timeout_leads_the_errors_ahead_of_a_failed_review(tmp_path: Path, provider: Provider) -> None:
    """Both providers rank a run's failures the same way: how it ended, then its result, then its evidence."""
    spec = _spec(tmp_path, ToolName.REVIEW, provider, agents=[ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS])
    outcome = WorkerOutcome(
        worker_result=_worker(completeness=Completeness.BLOCKED),
        error="parent result unusable",
        stop_reason=StopReason.ERROR,
        review=_review(usable=False),
    )

    response = await _finalize(spec, outcome, run=_run(-15, timeout=True))

    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.TIMEOUT
    assert response.summary == timeout_warning(spec)
    # Every error reason is reported as a warning too, in precedence order.
    errors = [timeout_warning(spec), "parent result unusable", "review fan-out failed"]
    assert [warning for warning in response.warnings if warning in errors] == errors
    # None of them is a sandbox problem, so none is reported as a violation.
    assert response.sandbox_violations == []


def _protected(**fingerprints: str) -> RepoSnapshot:
    return RepoSnapshot(head_commit="abc", protected_paths={".git/hooks": "h", ".claude": "c", **fingerprints})


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [ToolName.BUILD, ToolName.REVERSE_ENGINEER])
async def test_a_danger_run_only_warns_about_a_changed_protected_path(tmp_path: Path, tool: ToolName) -> None:
    response = await _finalize(
        _spec(tmp_path, tool, danger=True),
        WorkerOutcome(worker_result=_worker()),
        baseline=_protected(),
        after=_protected(**{".claude": "edited"}),
    )

    assert response.status == RunStatus.SUCCESS
    assert response.stop_reason == StopReason.END_TURN
    assert response.sandbox_violations == []
    assert protected_paths_changed_warning([".claude"]) in response.warnings
