"""The shared finalizer: one set of rules for turning any backend's outcome into a response.

These drive ``finalize_run`` directly with synthetic outcomes, so each rule is
pinned on both sides without a worker process, and both providers are held to
the same rule where they used to drift.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from dobby_subagent_mcp.backends.base import ReviewVerdict, RunExit, WorkerOutcome
from dobby_subagent_mcp.finalize import (
    HISTORY_CHANGED_ERROR,
    MUTATION_UNVERIFIED_ERROR,
    SNAPSHOT_INCOMPLETE_WARNING,
    blocked_response,
    finalize_run,
    protected_paths_changed_during_read_only_warning,
    protected_paths_changed_error,
    protected_paths_changed_warning,
    protected_paths_incomplete_warning,
    resolve_summary,
    timeout_warning,
)
from dobby_subagent_mcp.models import (
    Completeness,
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    RepoSnapshot,
    ResolvedInvocation,
    ReviewAgent,
    ReviewDetails,
    RunUsage,
    RunStatus,
    StopReason,
    TokenUsage,
    ToolName,
    WorkerResult,
    WorktreeIsolation,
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
@pytest.mark.parametrize("provider", list(Provider))
@pytest.mark.parametrize(("after_head", "violated"), [("abc", False), ("def", True), (None, True)])
async def test_a_mutating_run_must_leave_head_where_it_found_it(
    tmp_path: Path, provider: Provider, after_head: str | None, violated: bool
) -> None:
    """A HEAD that vanished (a deleted ref) is a history change too, for both providers."""
    response = await _finalize(
        _spec(tmp_path, ToolName.BUILD, provider), WorkerOutcome(worker_result=_worker()), after=_snapshot(after_head)
    )

    assert (response.status == RunStatus.ERROR) is violated
    assert (response.sandbox_violations == [HISTORY_CHANGED_ERROR]) is violated
    assert response.stop_reason == (StopReason.SANDBOX_VIOLATION if violated else StopReason.END_TURN)


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "failed"), [(ToolName.BUILD, True), (ToolName.PLAN, False)])
async def test_an_unverifiable_snapshot_fails_only_a_mutating_run(tmp_path: Path, tool: ToolName, failed: bool) -> None:
    response = await _finalize(_spec(tmp_path, tool), WorkerOutcome(worker_result=_worker()), after=None)

    assert SNAPSHOT_INCOMPLETE_WARNING in response.warnings
    assert (response.status == RunStatus.ERROR) is failed
    if failed:
        assert response.summary == MUTATION_UNVERIFIED_ERROR
        assert response.stop_reason == StopReason.ERROR
    else:
        assert response.completeness == Completeness.PARTIAL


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
async def test_a_read_only_worker_that_claims_an_observed_change_violated_its_sandbox(tmp_path: Path) -> None:
    after = _snapshot(None, **{"claimed.txt": "new"})

    response = await _finalize(
        _spec(tmp_path),
        WorkerOutcome(worker_result=_worker(files_changed=["claimed.txt"])),
        baseline=_snapshot(None),
        after=after,
    )

    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.SANDBOX_VIOLATION
    assert response.sandbox_violations == [
        "Read-only tool reported worktree changes the wrapper also observed: claimed.txt"
    ]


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


def _isolated_spec(tmp_path: Path) -> ResolvedInvocation:
    """A build whose worker runs in a worktree inside the caller's checkout, ``tmp_path``."""
    worktree = tmp_path / ".dobby" / "worktrees" / "task"
    return _spec(tmp_path, ToolName.BUILD).model_copy(
        update={
            "repo_root": worktree,
            "isolation": WorktreeIsolation(
                caller_root=tmp_path,
                worktree=worktree,
                branch="dobby/task",
                start_point="HEAD",
                start_commit="c" * 40,
            ),
        }
    )


@pytest.mark.asyncio
async def test_an_isolated_build_reports_the_callers_checkout_and_its_worktree(tmp_path: Path) -> None:
    spec = _isolated_spec(tmp_path)
    worktree = spec.repo_root
    worktree.mkdir(parents=True)

    response = await _finalize(spec, WorkerOutcome(worker_result=_worker(files_changed=["/elsewhere/notes.txt"])))

    assert response.repo_root == str(tmp_path)
    assert response.files_changed == ["/elsewhere/notes.txt"]
    assert response.isolation is not None
    assert response.isolation.model_dump() == {
        "worktree_path": str(worktree), "branch": "dobby/task", "start_commit": "c" * 40,
    }
    blocked = blocked_response(spec, "stopped", stop_reason=StopReason.CANCELLED)
    assert blocked.repo_root == str(tmp_path) and blocked.isolation == response.isolation

    worktree.rmdir()
    gone = await _finalize(spec, WorkerOutcome(worker_result=_worker()))
    assert gone.isolation is not None
    assert (gone.isolation.worktree_path, gone.isolation.branch) == (None, None)


@pytest.mark.asyncio
async def test_a_build_without_isolation_reports_none(tmp_path: Path) -> None:
    spec = _spec(tmp_path, ToolName.BUILD)

    response = await _finalize(spec, WorkerOutcome(worker_result=_worker()))

    assert response.isolation is None and response.repo_root == str(tmp_path)
    assert blocked_response(spec, "stopped", stop_reason=StopReason.CANCELLED).isolation is None


@pytest.mark.parametrize(
    ("ghidra_available", "launched", "configured", "mode"),
    [
        (False, False, False, GhidraUsageMode.NOT_CONFIGURED),
        (False, True, False, GhidraUsageMode.NOT_CONFIGURED),
        (True, False, True, GhidraUsageMode.PRELAUNCH_FAILURE),
        (True, True, True, GhidraUsageMode.NO_ACTIVITY),
    ],
)
def test_a_reverse_engineer_run_without_a_worker_result_reports_whether_ghidra_was_configured(
    tmp_path: Path, ghidra_available: bool, launched: bool, configured: bool, mode: GhidraUsageMode
) -> None:
    spec = _spec(tmp_path, ToolName.REVERSE_ENGINEER).model_copy(update={"ghidra_available": ghidra_available})
    spec.artifacts.events_jsonl.write_text("", encoding="utf-8")

    response = blocked_response(spec, "failed", stop_reason=StopReason.ERROR, launched=launched)

    assert response.reverse_engineer_details is not None
    ghidra = response.reverse_engineer_details.ghidra
    assert (ghidra.configured, ghidra.mode) == (configured, mode)
    assert ghidra.mcp_calls == [] and ghidra.helper_calls == []
    assert blocked_response(_spec(tmp_path), "failed", stop_reason=StopReason.ERROR).reverse_engineer_details is None


def _ghidra_call(title: str, status: str = "completed") -> list[dict[str, object]]:
    return [
        {"type": "tool_call", "toolCallId": title, "title": title, "kind": "other", "status": "pending"},
        {"type": "tool_call_update", "toolCallId": title, "status": status},
    ]


def test_a_stopped_reverse_engineer_run_reports_the_ghidra_use_its_events_logged(tmp_path: Path) -> None:
    spec = _spec(tmp_path, ToolName.REVERSE_ENGINEER).model_copy(update={"ghidra_available": True})
    events = [*_ghidra_call("ghidra.list_instances"), *_ghidra_call("ghidra.decompile_function")]
    # A line the worker never finished is skipped, not fatal.
    spec.artifacts.events_jsonl.write_text(
        "".join(json.dumps(event) + "\n" for event in events) + "[1]\n" + '{"type": "tool_c',
        encoding="utf-8",
    )

    response = blocked_response(spec, "stopped", stop_reason=StopReason.CANCELLED, launched=True)

    assert response.reverse_engineer_details is not None
    ghidra = response.reverse_engineer_details.ghidra
    assert ghidra.mode == GhidraUsageMode.DIRECT_MCP
    assert ghidra.mcp_calls == ["list_instances", "decompile_function"]


@pytest.mark.parametrize("planted", ["fifo", "symlink", "missing", "swapped-run-dir"])
def test_a_planted_or_missing_events_log_reads_as_no_activity(tmp_path: Path, planted: str) -> None:
    """A mutating worker can write its run directory: a FIFO there must not block, a link is not followed,
    and a run directory swapped for a link to another is not read."""
    spec = _spec(tmp_path, ToolName.REVERSE_ENGINEER).model_copy(update={"ghidra_available": True})
    events_log = spec.artifacts.events_jsonl
    logged = "".join(json.dumps(event) + "\n" for event in _ghidra_call("ghidra.decompile_function")).encode()
    writer: int | None = None
    if planted == "fifo":
        os.mkfifo(events_log)
        # A writer still holding it, with Ghidra calls already in the pipe.
        writer = os.open(events_log, os.O_RDWR | os.O_NONBLOCK)
        os.write(writer, logged)
    elif planted == "symlink":
        target = tmp_path / "elsewhere.jsonl"
        target.write_bytes(logged)
        events_log.symlink_to(target)
    elif planted == "swapped-run-dir":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / events_log.name).write_bytes(logged)
        run_dir = spec.artifacts.run_dir
        run_dir.rename(tmp_path / "moved-run-dir")
        run_dir.symlink_to(elsewhere, target_is_directory=True)

    try:
        response = blocked_response(spec, "stopped", stop_reason=StopReason.CANCELLED, launched=True)
    finally:
        if writer is not None:
            os.close(writer)

    assert response.reverse_engineer_details is not None
    assert response.reverse_engineer_details.ghidra.mode == GhidraUsageMode.NO_ACTIVITY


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_warning"),
    [
        (None, "Codex parent exited with status 1 after delivering independently verified child review results"),
        ("agy exited with status 1", "The coordinating parent failed after reviewers delivered: agy exited with status 1"),
    ],
)
async def test_a_failed_parent_keeps_verified_review_findings_as_partial_success(
    tmp_path: Path, error: str | None, expected_warning: str
) -> None:
    spec = _spec(tmp_path, ToolName.REVIEW, agents=[ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS])
    # A provider that names the failure also reports the stop it ended with.
    stop = StopReason.ERROR if error is not None else None
    outcome = WorkerOutcome(worker_result=_worker(), error=error, stop_reason=stop, review=_review(usable=True))

    response = await _finalize(spec, outcome, run=_run(1))

    assert response.status == RunStatus.SUCCESS
    assert response.completeness == Completeness.PARTIAL
    assert response.stop_reason == StopReason.ERROR
    matching = [warning for warning in response.warnings if "parent" in warning]
    assert len(matching) == 1 and matching[0].startswith(expected_warning)


@pytest.mark.asyncio
async def test_an_incomplete_verified_review_is_never_reported_as_full(tmp_path: Path) -> None:
    spec = _spec(tmp_path, ToolName.REVIEW, agents=[ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS])
    outcome = WorkerOutcome(worker_result=_worker(), review=_review(usable=True, all_completed=False))

    response = await _finalize(spec, outcome)

    assert response.status == RunStatus.SUCCESS
    assert response.completeness == Completeness.PARTIAL
    assert "lens warning" in response.warnings


@pytest.mark.asyncio
@pytest.mark.parametrize(("recovered", "completeness"), [(False, Completeness.FULL), (True, Completeness.PARTIAL)])
async def test_only_a_result_rebuilt_from_evidence_loses_full_coverage(
    tmp_path: Path, recovered: bool, completeness: Completeness
) -> None:
    """A delivered result keeps the worker's own completeness unless the backend says it recovered it."""
    outcome = (
        WorkerOutcome(worker_result=_worker(), recovered=True) if recovered else WorkerOutcome(worker_result=_worker())
    )

    response = await _finalize(_spec(tmp_path), outcome)

    assert response.status == RunStatus.SUCCESS
    assert response.completeness == completeness


@pytest.mark.asyncio
async def test_a_nonzero_exit_without_a_reason_falls_back_to_what_the_worker_printed(tmp_path: Path) -> None:
    outcome = WorkerOutcome(worker_result=None, fallback_summary="first stderr line")

    response = await _finalize(_spec(tmp_path), outcome, run=_run(1))

    assert response.status == RunStatus.ERROR
    assert response.stop_reason == StopReason.ERROR
    assert response.summary == "first stderr line"
    assert response.completeness == Completeness.BLOCKED


@pytest.mark.asyncio
async def test_a_provider_stop_reason_survives_unless_dobby_stopped_the_run(tmp_path: Path) -> None:
    outcome = WorkerOutcome(worker_result=None, error="agy ended with status CANCELED", stop_reason=StopReason.CANCELLED)

    finished = await _finalize(_spec(tmp_path), outcome)
    timed_out = await _finalize(_spec(tmp_path), outcome, run=_run(-15, timeout=True))

    assert (finished.stop_reason, finished.summary) == (StopReason.CANCELLED, "agy ended with status CANCELED")
    assert timed_out.stop_reason == StopReason.TIMEOUT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        WorkerOutcome(worker_result=_worker()),
        WorkerOutcome(worker_result=None, error="boom"),
        WorkerOutcome(worker_result=_worker(completeness=Completeness.PARTIAL)),
    ],
)
async def test_cost_is_reported_as_it_is_and_never_judges_the_run(tmp_path: Path, outcome: WorkerOutcome) -> None:
    run_usage = RunUsage(
        tokens=TokenUsage(input_tokens=5, cached_input_tokens=1, output_tokens=2, reasoning_tokens=None),
        tokens_complete=False,
        note="Codex reports no usage limits for this sign-in.",
        concurrent_runs=True,
    )
    spec = _spec(tmp_path)

    with_usage = await finalize_run(
        spec, _run(), outcome, write_guard=GUARD, baseline=_snapshot(), after=_snapshot(), baseline_dirty_contents={},
        run_usage=run_usage,
    )
    without = await _finalize(spec, outcome)

    assert with_usage.run_usage == run_usage and without.run_usage is None
    assert with_usage.model_dump(exclude={"run_usage", "duration_ms"}) == without.model_dump(exclude={"run_usage", "duration_ms"})


def test_a_run_without_a_worker_result_has_no_cost(tmp_path: Path) -> None:
    assert blocked_response(_spec(tmp_path), "stopped", stop_reason=StopReason.CANCELLED).run_usage is None


@pytest.mark.asyncio
async def test_repeated_warnings_are_reported_once(tmp_path: Path) -> None:
    outcome = WorkerOutcome(worker_result=_worker(warnings=["same", "same"]), warnings=("same",))

    response = await _finalize(_spec(tmp_path), outcome)

    assert response.warnings == ["same"]


def _protected(**fingerprints: str) -> RepoSnapshot:
    return RepoSnapshot(head_commit="abc", protected_paths={".git/hooks": "h", ".claude": "c", **fingerprints})


def test_the_protected_path_messages_name_the_paths_and_the_hazard() -> None:
    assert protected_paths_changed_error([".git/hooks", "/elsewhere/.claude"]) == (
        "Files that make git, Codex, Claude Code or Gemini CLI run code outside any sandbox changed during the "
        "run: .git/hooks, /elsewhere/.claude. Inspect them before running git, Codex, Claude Code or Gemini CLI "
        "in that repository. A change you made yourself during the run, such as Claude Code saving an approval "
        "to .claude/settings.local.json, also triggers this."
    )
    assert protected_paths_changed_warning([".mcp.json"]) == (
        "Files that make git, Codex, Claude Code or Gemini CLI run code outside any sandbox changed during this "
        "danger=true run, which allows it: .mcp.json. Inspect them before running git, Codex, Claude Code or "
        "Gemini CLI in that repository."
    )
    assert protected_paths_incomplete_warning([".agents"]) == (
        "Dobby compared only the first 10000 entries of .agents; a change past them would go unnoticed."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [ToolName.BUILD, ToolName.VALIDATE, ToolName.REVERSE_ENGINEER])
@pytest.mark.parametrize("provider", list(Provider))
async def test_a_changed_protected_path_fails_a_mutating_run_that_is_not_danger(
    tmp_path: Path, tool: ToolName, provider: Provider
) -> None:
    """Who changed it cannot be told, and the worker could write the repository."""
    message = protected_paths_changed_error([".git/hooks", ".mcp.json"])

    response = await _finalize(
        _spec(tmp_path, tool, provider),
        WorkerOutcome(worker_result=_worker()),
        baseline=_protected(),
        after=_protected(**{".git/hooks": "planted", ".mcp.json": "new"}),
    )

    assert response.status == RunStatus.ERROR
    assert response.completeness == Completeness.BLOCKED
    assert response.summary == message
    assert response.stop_reason == StopReason.SANDBOX_VIOLATION
    assert response.sandbox_violations == [message]
    assert message in response.warnings


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [ToolName.PLAN, ToolName.RESEARCH, ToolName.BRAINSTORM, ToolName.REVIEW])
@pytest.mark.parametrize("provider", list(Provider))
async def test_a_read_only_run_only_warns_about_a_changed_protected_path(
    tmp_path: Path, tool: ToolName, provider: Provider
) -> None:
    """Its sandbox lets the worker write nothing there, so the change is almost surely the user's own."""
    response = await _finalize(
        _spec(tmp_path, tool, provider),
        WorkerOutcome(worker_result=_worker()),
        baseline=_protected(),
        after=_protected(**{".claude": "approval saved", ".mcp.json": "new"}),
    )

    assert response.status == RunStatus.SUCCESS
    assert response.completeness == Completeness.FULL
    assert response.stop_reason == StopReason.END_TURN
    assert response.sandbox_violations == []
    assert response.warnings == [protected_paths_changed_during_read_only_warning([".claude", ".mcp.json"])]


def test_the_read_only_warning_says_whose_change_it_most_likely_is() -> None:
    assert protected_paths_changed_during_read_only_warning([".claude"]) == (
        "Files that make git, Codex, Claude Code or Gemini CLI run code outside any sandbox changed during this "
        "read-only run, whose sandbox let the worker write none of them, so the change is most likely yours, "
        "such as Claude Code saving an approval to .claude/settings.local.json: .claude. Inspect them before "
        "running git, Codex, Claude Code or Gemini CLI in that repository if you did not make it."
    )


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


@pytest.mark.asyncio
async def test_unchanged_protected_paths_pass_quietly(tmp_path: Path) -> None:
    response = await _finalize(
        _spec(tmp_path, ToolName.BUILD), WorkerOutcome(worker_result=_worker()), baseline=_protected(), after=_protected()
    )

    assert response.status == RunStatus.SUCCESS
    assert response.warnings == []


@pytest.mark.asyncio
async def test_a_protected_path_only_one_snapshot_has_is_a_change(tmp_path: Path) -> None:
    """The git directories moved: a rewritten `.git` file names new ones and drops the old."""
    after = RepoSnapshot(head_commit="abc", protected_paths={".git/hooks": "h", "/evil/.git/config": "x"})

    response = await _finalize(
        _spec(tmp_path, ToolName.BUILD), WorkerOutcome(worker_result=_worker()), baseline=_protected(), after=after
    )

    assert response.sandbox_violations == [protected_paths_changed_error([".claude", "/evil/.git/config"])]


@pytest.mark.asyncio
async def test_a_changed_protected_path_leads_the_summary_even_of_a_run_that_timed_out(tmp_path: Path) -> None:
    """It is the one failure that outlives the run, so it leads; the stop reason still says how the run ended."""
    spec = _spec(tmp_path, ToolName.BUILD)
    message = protected_paths_changed_error([".git/hooks"])

    after = _protected(**{".git/hooks": "planted"}).model_copy(update={"head_commit": "def"})

    response = await _finalize(
        spec, WorkerOutcome(worker_result=_worker()), run=_run(-15, timeout=True), baseline=_protected(), after=after
    )

    assert response.summary == message
    assert response.stop_reason == StopReason.TIMEOUT
    assert response.sandbox_violations == [message, HISTORY_CHANGED_ERROR]
    assert [w for w in response.warnings if w in (message, timeout_warning(spec), HISTORY_CHANGED_ERROR)] == [
        message,
        timeout_warning(spec),
        HISTORY_CHANGED_ERROR,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "status"), [(ToolName.BUILD, RunStatus.ERROR), (ToolName.PLAN, RunStatus.SUCCESS)])
async def test_without_a_post_run_snapshot_protected_paths_are_left_to_the_unverified_handling(
    tmp_path: Path, tool: ToolName, status: RunStatus
) -> None:
    response = await _finalize(
        _spec(tmp_path, tool), WorkerOutcome(worker_result=_worker()), baseline=_protected(), after=None
    )

    assert response.status == status
    assert response.sandbox_violations == []
    assert SNAPSHOT_INCOMPLETE_WARNING in response.warnings
    assert not any("Files that make git" in warning for warning in response.warnings)


@pytest.mark.asyncio
async def test_a_protected_tree_too_large_to_walk_whole_is_reported_once(tmp_path: Path) -> None:
    baseline = _protected().model_copy(update={"incomplete_protected_paths": [".agents"]})
    after = _protected().model_copy(update={"incomplete_protected_paths": [".agents", ".claude"]})

    response = await _finalize(
        _spec(tmp_path, ToolName.BUILD), WorkerOutcome(worker_result=_worker()), baseline=baseline, after=after
    )

    assert response.status == RunStatus.SUCCESS
    assert response.warnings == [protected_paths_incomplete_warning([".agents", ".claude"])]


def test_summary_prefers_the_named_root_cause_then_errors_then_the_worker() -> None:
    outcome = WorkerOutcome(worker_result=_worker(summary="  worker  "), fallback_summary="fallback")

    assert resolve_summary(outcome, []) == "worker"
    assert resolve_summary(outcome, ["first", "second"]) == "first"
    assert resolve_summary(WorkerOutcome(worker_result=_worker(), lead_summary="root"), ["first"]) == "root"
    assert resolve_summary(WorkerOutcome(worker_result=None, fallback_summary="fallback"), []) == "fallback"
