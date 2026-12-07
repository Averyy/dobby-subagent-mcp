"""Turn a backend's outcome into the run's ``ToolResponse``, the same way for every provider.

The backend reports what the worker said (``WorkerOutcome``). This module
decides what the run *was*: it attributes repository changes, checks git
history and the files that make git, Codex, Claude Code or Gemini CLI run code,
ranks the ways a run can end (a changed protected file, stall, timeout, exit
status, an unusable result, failed review evidence, another sandbox
violation), and builds the response with its completeness, review details and
diffs.
"""

from __future__ import annotations

import asyncio

from dobby_subagent_mcp.backends.base import RunExit, WorkerOutcome
from dobby_subagent_mcp.collections_util import _merge_preserving_order
from dobby_subagent_mcp.models import (
    MUTATING_TOOLS,
    READ_ONLY_TOOLS,
    Completeness,
    Provider,
    RepoSnapshot,
    ResolvedInvocation,
    ResultArtifactState,
    RunUsage,
    RunStatus,
    StopReason,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.repo_state import (
    PROTECTED_TREE_MAX_ENTRIES,
    _changed_protected_paths,
    _changed_status_files,
    _file_diffs_for_run,
    _path_is_within_repo,
)
from dobby_subagent_mcp.reverse_engineer_details import (
    reverse_engineer_details_for_run,
    reverse_engineer_failure_details,
)
from dobby_subagent_mcp.review_common import rerun_lens_next_steps, review_details_for_spec
from dobby_subagent_mcp.review_scope import omitted_patches_warning
from dobby_subagent_mcp.worktrees import current_isolation_details


SNAPSHOT_INCOMPLETE_WARNING = "Post-run repo snapshot timed out; repo change verification may be incomplete"
MUTATION_UNVERIFIED_ERROR = "Post-run repo snapshot timed out; mutating tool results could not be fully verified"
HISTORY_CHANGED_ERROR = "Mutating tool changed git history or references, which Dobby does not allow"
_EXTERNAL_CHANGE_PREVIEW = 10


def protected_paths_changed_error(paths: list[str]) -> str:
    """A run that is not ``danger`` changed files that make git, Codex, Claude Code or Gemini CLI run code."""
    return (
        f"Files that make git, Codex, Claude Code or Gemini CLI run code outside any sandbox changed during the "
        f"run: {', '.join(paths)}. Inspect them before running git, Codex, Claude Code or Gemini CLI in that "
        "repository. A change you made yourself during the run, such as Claude Code saving an approval to "
        ".claude/settings.local.json, also triggers this."
    )


def protected_paths_changed_warning(paths: list[str]) -> str:
    """A ``danger`` run changed them, which its full access allows."""
    return (
        f"Files that make git, Codex, Claude Code or Gemini CLI run code outside any sandbox changed during "
        f"this danger=true run, which allows it: {', '.join(paths)}. Inspect them before running git, Codex, "
        "Claude Code or Gemini CLI in that repository."
    )


def protected_paths_changed_during_read_only_warning(paths: list[str]) -> str:
    """A read-only run's sandbox writes nowhere in the repository, so the change was almost surely someone else's."""
    return (
        f"Files that make git, Codex, Claude Code or Gemini CLI run code outside any sandbox changed during this "
        f"read-only run, whose sandbox let the worker write none of them, so the change is most likely yours, "
        f"such as Claude Code saving an approval to .claude/settings.local.json: {', '.join(paths)}. Inspect "
        "them before running git, Codex, Claude Code or Gemini CLI in that repository if you did not make it."
    )


def protected_paths_incomplete_warning(paths: list[str]) -> str:
    return (
        f"Dobby compared only the first {PROTECTED_TREE_MAX_ENTRIES} entries of {', '.join(paths)}; "
        "a change past them would go unnoticed."
    )


def provider_label(spec: ResolvedInvocation) -> str:
    return "Gemini" if spec.provider == Provider.GEMINI else "Codex"


def timeout_warning(spec: ResolvedInvocation) -> str:
    return f"{provider_label(spec)} run timed out after {spec.request.timeout_seconds} seconds"


def with_runtime_cleanup_failure(response: ToolResponse, issue: str) -> ToolResponse:
    """Fail a finished run whose private runtime, with copied credentials, could not be deleted."""
    return with_run_failure(response, issue)


def with_run_failure(response: ToolResponse, issue: str) -> ToolResponse:
    """Fail a finished run for ``issue``, which becomes its summary; the old summary follows it in the warnings."""
    return response.model_copy(
        update={
            "status": RunStatus.ERROR,
            "summary": issue,
            "completeness": Completeness.BLOCKED,
            "warnings": _merge_preserving_order([issue, response.summary], response.warnings),
            "stop_reason": StopReason.ERROR,
        }
    )


def blocked_response(
    spec: ResolvedInvocation,
    summary: str,
    *,
    stop_reason: StopReason,
    duration_ms: int | None = None,
    sandbox_violation: bool = False,
    launched: bool = False,
    placeholder: bool = False,
) -> ToolResponse:
    """The response for a run that produced no worker result.

    ``sandbox_violation`` records ``summary`` as one: true only for a
    sandbox or permission problem, never an arbitrary internal error, or
    ``sandbox_violations`` would mean nothing to anyone acting on it.
    ``launched`` says a worker started before the run failed or was
    stopped, so its ``events.jsonl`` shows what it did.
    """
    return ToolResponse(
        task_id=spec.artifacts.run_dir.name,
        tool=spec.tool,
        status=RunStatus.ERROR,
        summary=summary,
        completeness=Completeness.BLOCKED,
        artifact_paths=spec.artifacts.as_public_dict(),
        sandbox_violations=[summary] if sandbox_violation else [],
        repo_root=str(spec.caller_root),
        exit_code=None,
        duration_ms=duration_ms,
        warnings=[summary],
        raw_output_available=False,
        provider=spec.provider,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        result_state=ResultArtifactState.PLACEHOLDER if placeholder else ResultArtifactState.FINAL,
        stop_reason=stop_reason,
        review_details=review_details_for_spec(spec),
        reverse_engineer_details=reverse_engineer_failure_details(spec, launched=launched),
        isolation=current_isolation_details(spec),
        parent_task_id=spec.parent_task_id,
    )


class _Verdict:
    """Status, stop reason, errors and warnings, accumulated in precedence order.

    The first error reason recorded becomes the summary, so the order of the
    checks below is the order in which a run's failures are reported.
    """

    def __init__(self, outcome: WorkerOutcome, io_warnings: tuple[str, ...]) -> None:
        worker = outcome.worker_result
        self.status = RunStatus.SUCCESS
        self.stop_reason = outcome.stop_reason
        self.errors: list[str] = []
        self.warnings = [*(worker.warnings if worker is not None else []), *outcome.warnings, *io_warnings]
        self.sandbox_violations = list(outcome.sandbox_violations)
        # Full coverage is no longer true even though the run succeeded.
        self.partial = outcome.recovered

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def fail(self, message: str | None = None, *, stop: StopReason | None = None, violation: bool = False) -> None:
        """Make the run an error; ``message`` is its reason, also reported as a warning."""
        self.status = RunStatus.ERROR
        if message is not None:
            self.errors.append(message)
            self.warnings.append(message)
            if violation:
                self.sandbox_violations.append(message)
        if self.stop_reason is None:
            self.stop_reason = stop


def _review_survives_timeout(spec: ResolvedInvocation, outcome: WorkerOutcome) -> bool:
    """A timed-out review keeps its findings when they are real and, if orchestrated, verified."""
    worker = outcome.worker_result
    return (
        spec.tool == ToolName.REVIEW
        and worker is not None
        and worker.completeness != Completeness.BLOCKED
        and (outcome.review is None or outcome.review.usable)
    )


def _judge_ending(verdict: _Verdict, spec: ResolvedInvocation, run: RunExit, outcome: WorkerOutcome) -> None:
    """How the worker ended: stalled, timed out, exited badly, or left an unusable result."""
    usable_review = outcome.review is not None and outcome.review.usable
    if outcome.stall_message is not None:
        verdict.stop_reason = StopReason.STALL
        verdict.fail(outcome.stall_message)
    elif run.timeout_hit:
        verdict.stop_reason = StopReason.TIMEOUT
        if _review_survives_timeout(spec, outcome):
            verdict.warn(timeout_warning(spec))
            verdict.partial = True
        else:
            verdict.fail(timeout_warning(spec))
    elif run.exit_code != 0 and outcome.error is None:
        verdict.stop_reason = StopReason.ERROR
        if usable_review:
            verdict.warn(
                f"{provider_label(spec)} parent exited with status {run.exit_code} after delivering "
                "independently verified child review results; returning partial coverage."
            )
            verdict.partial = True
        else:
            # No reason of its own: the summary falls back to what the worker printed.
            verdict.fail()
    if outcome.error is not None:
        if usable_review:
            verdict.warn(f"The coordinating parent failed after reviewers delivered: {outcome.error}")
            verdict.partial = True
        else:
            verdict.fail(outcome.error, stop=StopReason.ERROR)


def _judge_review(verdict: _Verdict, outcome: WorkerOutcome) -> None:
    review = outcome.review
    if review is None:
        return
    verdict.warnings.extend(review.warnings)
    if not review.usable:
        verdict.fail(review.failure)
    elif not review.all_completed:
        verdict.partial = True


def _judge_review_scope(verdict: _Verdict, spec: ResolvedInvocation) -> None:
    """A review with base whose diff left patches out says which: the reviewer read those files itself."""
    if spec.review_scope is None:
        return
    warning = omitted_patches_warning(spec.review_scope)
    if warning is not None:
        verdict.warn(warning)


def _judge_read_only_changes(verdict: _Verdict, detected: list[str], reported: list[str], write_guard: str) -> None:
    """Changes during a read-only run are the worker's only when it also claimed them.

    The worker's sandbox blocks its writes, so an observed change it did not
    report is someone else's (the user editing in another terminal): a
    warning. One it did report means it tried to bypass read-only: an error.
    """
    if not detected:
        return
    attributable = [path for path in detected if path in reported]
    if attributable:
        verdict.fail(
            "Read-only tool reported worktree changes the wrapper also observed: " + ", ".join(attributable),
            stop=StopReason.SANDBOX_VIOLATION,
            violation=True,
        )
        return
    overflow = (
        f" (+{len(detected) - _EXTERNAL_CHANGE_PREVIEW} more)" if len(detected) > _EXTERNAL_CHANGE_PREVIEW else ""
    )
    verdict.warn(
        f"External worktree changes observed during the run ({write_guard}). Affected paths: "
        f"{', '.join(detected[:_EXTERNAL_CHANGE_PREVIEW])}{overflow}"
    )


def _judge_protected_paths(
    verdict: _Verdict, spec: ResolvedInvocation, baseline: RepoSnapshot, after: RepoSnapshot | None
) -> None:
    """Files that make git, Codex, Claude Code or Gemini CLI run code must be as a mutating run found them.

    Judged first, for every tool: it is the one failure that leaves a hazard
    behind the run, which the next git command in the repository could set
    off, so it leads the summary. Who changed them cannot be told, so a
    change the user made during a mutating run counts too. A ``danger`` run
    has full access by design and only warns. So does a read-only run: both
    providers deny it every write in the repository and each root (Codex's
    ``-s read-only``, agy's ``write_file`` denials), so a change is almost
    surely the user's own, such as Claude Code saving an approval during a
    long review. Without a post-run snapshot there is nothing to compare;
    that is reported as unverified elsewhere.
    """
    if after is None:
        return
    incomplete = _merge_preserving_order(baseline.incomplete_protected_paths, after.incomplete_protected_paths)
    if incomplete:
        verdict.warn(protected_paths_incomplete_warning(incomplete))
    changed = _changed_protected_paths(baseline, after)
    if not changed:
        return
    if spec.request.danger:
        verdict.warn(protected_paths_changed_warning(changed))
    elif spec.tool in READ_ONLY_TOOLS:
        verdict.warn(protected_paths_changed_during_read_only_warning(changed))
    else:
        verdict.fail(protected_paths_changed_error(changed), stop=StopReason.SANDBOX_VIOLATION, violation=True)


def _judge_history(verdict: _Verdict, baseline: RepoSnapshot, after: RepoSnapshot | None) -> None:
    """A mutating run must be verified, and must leave HEAD where it found it."""
    if after is None:
        verdict.fail(MUTATION_UNVERIFIED_ERROR, stop=StopReason.ERROR)
    elif after.head_commit != baseline.head_commit:
        verdict.fail(HISTORY_CHANGED_ERROR, stop=StopReason.SANDBOX_VIOLATION, violation=True)


def resolve_summary(outcome: WorkerOutcome, errors: list[str]) -> str:
    """The root cause the backend names, else the first error reason, else the worker's own summary."""
    if outcome.lead_summary:
        return outcome.lead_summary
    if errors:
        return errors[0]
    worker = outcome.worker_result
    if worker is not None and worker.summary.strip():
        return worker.summary.strip()
    return outcome.fallback_summary


def _completeness(verdict: _Verdict, outcome: WorkerOutcome) -> Completeness:
    worker = outcome.worker_result
    if verdict.status == RunStatus.ERROR or worker is None:
        return Completeness.BLOCKED
    if verdict.partial and worker.completeness == Completeness.FULL:
        return Completeness.PARTIAL
    return worker.completeness


async def finalize_run(
    spec: ResolvedInvocation,
    run: RunExit,
    outcome: WorkerOutcome,
    *,
    write_guard: str,
    baseline: RepoSnapshot,
    after: RepoSnapshot | None,
    baseline_dirty_contents: dict[str, str | None],
    run_usage: RunUsage | None = None,
) -> ToolResponse:
    """The response for a run whose worker ran. ``after`` is None when the post-run snapshot timed out.

    ``run_usage`` is reported as it is: nothing here judges the run by it.
    """
    mutating = spec.tool in MUTATING_TOOLS
    worker = outcome.worker_result
    detected = _changed_status_files(baseline, baseline if after is None else after)
    reported = _merge_preserving_order(
        worker.files_changed if worker is not None else [],
        list(outcome.review.reported_paths) if outcome.review is not None else [],
    )

    verdict = _Verdict(outcome, run.io_warnings)
    if after is None:
        verdict.warn(SNAPSHOT_INCOMPLETE_WARNING)
        verdict.partial = True
    files_changed = list(detected)
    if mutating:
        # Writes the worker reports outside the repository (extra writable
        # roots) are invisible to the snapshot, so they are taken on its word.
        files_changed = _merge_preserving_order(
            files_changed,
            [path for path in reported if path not in detected and not _path_is_within_repo(path, spec.repo_root)],
        )
    else:
        unobserved = [path for path in reported if path not in detected]
        if unobserved:
            # A no-repo run compares nothing, so nothing was "not observed": it was not looked for.
            claim = (
                "Worker reported file changes in a read-only run, and Dobby does not check files without a repository: "
                if spec.no_repo
                else "Worker reported file changes that wrapper did not observe: "
            )
            verdict.warn(claim + ", ".join(unobserved))

    _judge_protected_paths(verdict, spec, baseline, after)
    _judge_ending(verdict, spec, run, outcome)
    _judge_review(verdict, outcome)
    _judge_review_scope(verdict, spec)
    if mutating:
        _judge_history(verdict, baseline, after)
    else:
        _judge_read_only_changes(verdict, detected, reported, write_guard)

    if verdict.stop_reason is None:
        if verdict.status == RunStatus.ERROR:
            verdict.stop_reason = StopReason.ERROR
        elif worker is not None and worker.refused:
            verdict.stop_reason = StopReason.REFUSAL
        else:
            verdict.stop_reason = StopReason.END_TURN

    details = (
        outcome.review.details if outcome.review is not None else review_details_for_spec(spec, worker_result=worker)
    )
    warnings = _merge_preserving_order(verdict.warnings, [])
    # Diff reconstruction shells out to ``git show`` and reads files off disk,
    # so it runs in a thread rather than holding up other runs' streaming.
    file_diffs = await asyncio.to_thread(
        _file_diffs_for_run,
        tool=spec.tool,
        repo_root=spec.repo_root,
        files_changed=files_changed,
        baseline_head=baseline.head_commit,
        baseline_dirty_contents=baseline_dirty_contents,
        worker_result=worker,
        warnings=warnings,
    )
    return ToolResponse(
        task_id=spec.artifacts.run_dir.name,
        tool=spec.tool,
        status=verdict.status,
        summary=resolve_summary(outcome, verdict.errors),
        completeness=_completeness(verdict, outcome),
        important_facts=worker.important_facts if worker is not None else [],
        next_steps=_merge_preserving_order(
            worker.next_steps if worker is not None else [], rerun_lens_next_steps(details)
        ),
        files_changed=files_changed,
        file_diffs=file_diffs,
        artifact_paths=spec.artifacts.as_public_dict(),
        sandbox_violations=verdict.sandbox_violations,
        # The caller's checkout even for an isolated build, whose worktree
        # ``isolation`` names: lookups take the caller's root.
        repo_root=str(spec.caller_root),
        exit_code=run.exit_code,
        duration_ms=run.duration_ms,
        warnings=warnings,
        raw_output_available=True,
        provider=spec.provider,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        stop_reason=verdict.stop_reason,
        review_details=details,
        reverse_engineer_details=reverse_engineer_details_for_run(spec, events=outcome.events),
        run_usage=run_usage,
        isolation=current_isolation_details(spec),
        parent_task_id=spec.parent_task_id,
    )
