"""Review result handling shared by the Codex and Gemini backends."""

from __future__ import annotations

import json
from typing import Protocol

from dobby_subagent_mcp.collections_util import _merge_preserving_order
from dobby_subagent_mcp.models import (
    Provider,
    ResolvedInvocation,
    ReviewAgentExecutionStatus,
    ReviewDetails,
    ReviewExecutionEvidence,
    ReviewExecutionManifest,
    ReviewOrchestrationProtocol,
    ToolName,
    WorkerResult,
)
from dobby_subagent_mcp.review_agents import review_uses_orchestrator, selected_review_agents


class ReviewCoverage(Protocol):
    """The verified lens counts an orchestrated review reports in ``review_details``."""

    @property
    def execution_evidence(self) -> ReviewExecutionEvidence | None: ...

    @property
    def manifest(self) -> ReviewExecutionManifest | None: ...

    @property
    def manifest_validated(self) -> bool: ...

    @property
    def all_completed(self) -> bool: ...

    @property
    def completed_count(self) -> int: ...

    @property
    def partial_count(self) -> int: ...

    @property
    def blocked_count(self) -> int: ...

    @property
    def failed_count(self) -> int: ...


def is_orchestrated_review(spec: ResolvedInvocation) -> bool:
    return spec.tool == ToolName.REVIEW and review_uses_orchestrator(spec.request.agents)


def review_details_for_spec(
    spec: ResolvedInvocation,
    *,
    worker_result: WorkerResult | None = None,
    coverage: ReviewCoverage | None = None,
) -> ReviewDetails | None:
    """``review_details`` for a review run; None for every other tool.

    Without ``coverage`` an orchestrated review reports no verified evidence
    and zero lenses, which is what every run that never reached its review
    evidence (a preflight failure, a timeout, a cancelled run) must say.
    """
    if spec.tool != ToolName.REVIEW:
        return None
    requested = list(spec.requested_review_agents)
    effective = selected_review_agents(spec.request.agents)
    if not review_uses_orchestrator(spec.request.agents):
        return ReviewDetails(
            requested_review_agents=requested,
            effective_review_agents=effective,
            execution_evidence=ReviewExecutionEvidence.DIRECT_PARENT if worker_result is not None else None,
            scope=spec.review_scope,
        )
    return ReviewDetails(
        requested_review_agents=requested,
        effective_review_agents=effective,
        orchestration_protocol=(
            ReviewOrchestrationProtocol.AGY_SUBAGENTS
            if spec.provider == Provider.GEMINI
            else ReviewOrchestrationProtocol.MULTI_AGENT_V2
        ),
        execution_evidence=coverage.execution_evidence if coverage is not None else None,
        execution_manifest=coverage.manifest if coverage is not None else None,
        manifest_validated=coverage.manifest_validated if coverage is not None else False,
        coverage_complete=coverage.all_completed if coverage is not None else False,
        completed_agents=coverage.completed_count if coverage is not None else 0,
        partial_agents=coverage.partial_count if coverage is not None else 0,
        blocked_agents=coverage.blocked_count if coverage is not None else 0,
        failed_agents=coverage.failed_count if coverage is not None else 0,
        scope=spec.review_scope,
    )


def rerun_lens_next_steps(review_details: ReviewDetails | None) -> list[str]:
    """Name each lens that delivered nothing and how to re-run it alone.

    A multi-agent review that loses a lens (a child that tried to collaborate,
    never delivered, or failed an evidence check) still returns the other
    lenses' verified findings, but the caller otherwise has to work out which
    lens is missing. A single-lens review takes the direct path, which has no
    child orchestration to fail, so it is the cheapest recovery. The advice is
    deliberately a next step rather than an automatic retry: folding a second
    run's findings into a manifest that vouches for one run would blur what
    the evidence actually verified.
    """
    manifest = review_details.execution_manifest if review_details is not None else None
    if review_details is None or manifest is None:
        return []
    unusable = {ReviewAgentExecutionStatus.FAILED, ReviewAgentExecutionStatus.BLOCKED}
    # A review with base re-runs over the same change only with the same base.
    same_base = ", with the same `base`" if review_details.scope is not None else ""
    return [
        f"The `{agent.review_agent.value}` lens returned no usable result. Re-run it on its "
        f'own with `review` and `agents=["{agent.review_agent.value}"]`{same_base}; a single-lens '
        "review runs directly, without multi-agent orchestration."
        for agent in manifest.agents
        if agent.status in unusable
    ]


def child_reported_mutations(payload: str) -> tuple[tuple[str, ...], bool]:
    """Extract mutation claims even when the review payload is unusable.

    Review children must return empty mutation fields. Retaining claimed paths
    separately lets the outer snapshot attribute an observed write to the
    worker instead of erasing the evidence during verified reconstruction.
    """
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        return (), False
    if not isinstance(decoded, dict):
        return (), False
    paths: list[str] = []
    files_changed = decoded.get("files_changed")
    if isinstance(files_changed, list):
        paths.extend(path for path in files_changed if isinstance(path, str) and path)
    file_diffs = decoded.get("file_diffs")
    has_file_diffs = isinstance(file_diffs, list) and bool(file_diffs)
    if isinstance(file_diffs, list):
        paths.extend(
            file_diff["path"]
            for file_diff in file_diffs
            if isinstance(file_diff, dict)
            and isinstance(file_diff.get("path"), str)
            and file_diff["path"]
        )
    return tuple(_merge_preserving_order([], paths)), has_file_diffs


def result_with_verified_assignment_attestation(
    result: WorkerResult,
    expected_digest: str | None,
) -> WorkerResult | None:
    """The result with its ``Dobby assignment <digest>: `` prefix removed; None unless it carries exactly that."""
    if expected_digest is None:
        return None
    prefix = f"Dobby assignment {expected_digest}: "
    if not result.summary.startswith(prefix):
        return None
    summary = result.summary[len(prefix) :].strip()
    if not summary:
        return None
    return result.model_copy(update={"summary": summary})
