"""The Codex provider steps: private runtime, launch, and reading a finished ``codex exec`` run."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path

from dobby_subagent_mcp.acp_events import map_stream, salvage_worker_result
from dobby_subagent_mcp.backends.base import (
    LaunchPlan,
    ReviewVerdict,
    RunExit,
    SessionData,
    WorkerOutcome,
    WriteRoots,
)
from dobby_subagent_mcp.backends.codex.command import (
    CONNECTORS_OFF_OVERRIDES,
    _mcp_disable_overrides,
    build_codex_command,
    codex_write_roots,
    repository_roots,
)
from dobby_subagent_mcp.backends.codex.diagnostics import (
    _augment_codex_error,
    _codex_project_trust_warning,
    _collect_sandbox_violations,
    _first_codex_stdout_error,
    _first_meaningful_output_line,
    _stall_diagnostics,
)
from dobby_subagent_mcp.backends.codex.events import codex_session_id, map_codex_chunk
from dobby_subagent_mcp.backends.codex.rollouts import (
    ReviewRolloutEvidence,
    _quarantined_review_worker_result,
    _review_execution_diagnostics,
    _review_rollout_evidence,
    _salvaged_review_worker_result_from_rollouts,
    _verified_review_worker_result_from_rollouts,
)
from dobby_subagent_mcp.backends.codex.runtime import (
    MINIMUM_CODEX_VERSION,
    ChildRuntimeContext,
    _prepare_child_runtime,
    ensure_codex_ready,
    list_codex_mcp_servers,
)
from dobby_subagent_mcp.backends.codex.tokens import rollout_paths, run_tokens
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.logging_utils import get_logger
from dobby_subagent_mcp.models import RunArtifacts, ResolvedInvocation, WorkerResult
from dobby_subagent_mcp.paths import MESSAGE_MAX_BYTES, read_run_artifact
from dobby_subagent_mcp.prompts import RenderedPrompt
from dobby_subagent_mcp.result_contract import _strict_worker_result, write_salvage_last_message
from dobby_subagent_mcp.retained_sessions import CODEX_SESSION_ENTRIES
from dobby_subagent_mcp.review_common import is_orchestrated_review, review_details_for_spec
from dobby_subagent_mcp.safeguards import TOOL_MCP_SERVERS, child_environment


_STALL_THRESHOLD_SECONDS = 180.0
_STALL_THRESHOLD_HIGH_EFFORT_SECONDS = 300.0
# The schema the runner records as the run's output-schema.json.
_PACKAGED_WORKER_SCHEMA = Path(__file__).resolve().parents[2] / "assets" / "schemas" / "worker-output.schema.json"
# Codex's --output-schema reads this copy in the run's private runtime, which
# no sandboxed command can write, rather than the record in the repository's
# .dobby/runs/<task id>/, which a concurrent mutating worker in the same
# repository could rewrite between Dobby writing it and Codex reading it.
_PRIVATE_SCHEMA_NAME = "output-schema.json"


def stall_threshold_for_effort(effort: str | None) -> float:
    # Levels come from live catalogs, so one Dobby has never heard of gets the
    # longer allowance: killing a deep run early is the costlier mistake.
    if effort in (None, "minimal", "low", "medium"):
        return _STALL_THRESHOLD_SECONDS
    return _STALL_THRESHOLD_HIGH_EFFORT_SECONDS


def load_worker_result(artifacts: RunArtifacts, *, allow_missing: bool) -> WorkerResult | None:
    """Codex's structured answer from ``last_message.txt``.

    ``allow_missing`` (a run that exited badly or timed out) turns a missing,
    empty or invalid answer into None; otherwise each is a RunnerError. An
    artifact that cannot be read safely (not a regular file, over the cap, or
    in a replaced run directory) is always a RunnerError: only a worker
    tampering with its run directory leaves one.
    """
    read = read_run_artifact(artifacts, artifacts.last_message_txt, max_bytes=MESSAGE_MAX_BYTES)
    if read.issue is not None:
        raise RunnerError(f"Codex's last message artifact could not be read: {read.issue}")
    if read.data is None:
        if allow_missing:
            return None
        raise RunnerError("Codex completed without writing the last message artifact")

    try:
        raw_last_message = read.data.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        if allow_missing:
            return None
        raise RunnerError("Codex completed with structured output that is not UTF-8") from exc
    if not raw_last_message:
        if allow_missing:
            return None
        raise RunnerError("Codex completed with an empty last message artifact")

    try:
        json.loads(raw_last_message)
    except json.JSONDecodeError as exc:
        if allow_missing:
            return None
        raise RunnerError("Codex completed with non-JSON structured output") from exc

    worker_result = _strict_worker_result(raw_last_message)
    if worker_result is None:
        if allow_missing:
            return None
        raise RunnerError("Codex completed with invalid structured output")
    return worker_result


def summary_hints(
    stdout: str, stderr: str, run: RunExit, explain: Callable[[str], str] = _augment_codex_error
) -> tuple[str | None, str]:
    """(lead summary, fallback summary) for a Codex run.

    A genuine top-level Codex failure (a ``{"type":"error"}`` or
    ``{"type":"turn.failed"}`` event on stdout) is the root cause of a hard
    failure and leads the summary ahead of derived diagnostics such as a
    review's "0/N subagents" — those describe the symptom and send callers
    chasing the wrong problem. Stalls and timeouts carry their own, more
    specific reasons. The fallback, used when there is neither an error
    reason nor a worker summary, prefers that same event over the often
    noisy stderr trace. ``explain`` adds what to do about an error it knows.
    """
    codex_error = _first_codex_stdout_error(stdout)
    augmented = explain(codex_error) if codex_error else None
    lead = augmented if not run.interrupted and run.exit_code not in (0, None) else None
    if augmented:
        return lead, augmented
    if run.timeout_hit:
        return lead, "Codex run timed out before returning structured output"
    for source in (stderr, stdout):
        first_line = _first_meaningful_output_line(source)
        if first_line:
            return lead, first_line
    if run.exit_code is not None:
        return lead, f"Codex exited with status {run.exit_code}"
    return lead, "Codex run failed before producing output"


class CodexWorker:
    prompt_name = "Codex"
    io_label = "Codex"
    write_guard = "not attributable to codex; codex's read-only sandbox blocks writes"
    uses_codex_sign_in = True
    minimum_version = MINIMUM_CODEX_VERSION
    version_needed_for: str | None = None

    def __init__(self, binary: str, review_agents_root: Path, worker_schema_path: Path = _PACKAGED_WORKER_SCHEMA) -> None:
        self.binary = binary
        self.review_agents_root = review_agents_root
        self.worker_schema_path = worker_schema_path
        self.logger = get_logger("runner")
        # The rollouts already in the runtime when the worker launched, which
        # its token count leaves out. A worker object serves one run.
        self._preexisting_rollouts: frozenset[Path] = frozenset()

    def check_platform(self) -> None:
        return None

    def prepare_runtime(self, spec: ResolvedInvocation) -> ChildRuntimeContext:
        # A no-repo run works in an empty directory of its own runtime.
        return _prepare_child_runtime(spec.artifacts, workspace=spec.no_repo, copy_sign_in=self.uses_codex_sign_in)

    def provider_overrides(self, runtime: ChildRuntimeContext) -> Sequence[str]:
        """The ``-c`` values that choose the run's model provider; none leaves it to the user's config."""
        return ()

    def explain_error(self, message: str) -> str:
        return _augment_codex_error(message)

    async def check_cli(self, spec: ResolvedInvocation, runtime: ChildRuntimeContext, deadline: float) -> None:
        # A config Dobby cannot read or parse fails the run here, before the
        # baseline snapshot, rather than at launch: Codex could start MCP
        # servers from it that Dobby could not turn off. The user's own file,
        # not the private copy launch reads, so an error names a file they can
        # fix; the copy differs only in rewritten paths.
        _mcp_disable_overrides(repository_roots(spec), home_config_path=None, allowed=TOOL_MCP_SERVERS[spec.tool])
        # From the private scratch directory: never the repository. With the
        # child's environment, so `codex login status` and `codex mcp list`
        # read the private CODEX_HOME the run will use.
        env = child_environment(os.environ, overrides=runtime.env_overrides)
        await ensure_codex_ready(
            self.binary,
            runtime.scratch_root,
            env,
            deadline,
            home_config_path=runtime.home_config_path,
            needs_sign_in=self.uses_codex_sign_in,
            minimum_version=self.minimum_version,
            needed_for=self.version_needed_for,
        )
        # The servers of every config layer, for launch to turn off. Listed
        # with the run's own overrides, so the servers Dobby already turns
        # off are not contacted for their OAuth status.
        known = _mcp_disable_overrides(
            repository_roots(spec), home_config_path=runtime.home_config_path, allowed=TOOL_MCP_SERVERS[spec.tool]
        )
        runtime.listed_mcp_servers.update(
            await list_codex_mcp_servers(
                self.binary, runtime.scratch_root, env, deadline, [*known, *CONNECTORS_OFF_OVERRIDES]
            )
        )

    def session_data(self, spec: ResolvedInvocation, runtime: ChildRuntimeContext, session_id: str) -> SessionData:
        # The session's rollouts and index, in the private CODEX_HOME.
        return SessionData(root=runtime.codex_home, entries=CODEX_SESSION_ENTRIES)

    def check_restored_session(self, spec: ResolvedInvocation, runtime: ChildRuntimeContext, session_id: str) -> None:
        # `codex exec fork` itself refuses a session it cannot find ("Session not found").
        return None

    def hold_session_workspace(self, spec: ResolvedInvocation, runtime: ChildRuntimeContext) -> None:
        # A fork runs under this run's own -C and roots; nothing of the continued run's directories is needed.
        return None

    def release_session_workspace(self) -> None:
        return None

    def write_roots(self, spec: ResolvedInvocation, runtime: ChildRuntimeContext) -> WriteRoots:
        # From the private config copy launch reads, so the roots are the ones the profile grants.
        return codex_write_roots(spec, runtime.home_config_path)

    def worker_prompt(self, spec: ResolvedInvocation, runtime: ChildRuntimeContext, rendered: RenderedPrompt) -> str:
        return rendered.text

    def launch(
        self, spec: ResolvedInvocation, runtime: ChildRuntimeContext, rendered: RenderedPrompt, prompt_text: str
    ) -> LaunchPlan:
        schema_path = runtime.private_root / _PRIVATE_SCHEMA_NAME
        try:
            write_private_text(schema_path, self.worker_schema_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise RunnerError(f"Could not prepare the private copy of the output schema at {schema_path}: {exc}") from exc
        command = build_codex_command(
            spec,
            self.binary,
            schema_path,
            self.review_agents_root,
            runtime.home_config_path,
            # The assignments the prompt embedded, delivered to each child
            # through its own agent definition in the private runtime so the
            # parent cannot decide what a reviewer reviews.
            review_assignments=rendered.review_subagent_assignments,
            review_agent_config_dir=runtime.codex_home / "dobby-agents",
            scratch_root=runtime.scratch_root,
            listed_mcp_servers=runtime.listed_mcp_servers,
            # A continue_run follow-up forks the continued run's session,
            # which the runner restored into this run's private home.
            fork_session_id=spec.follow_up.session_id if spec.follow_up is not None else None,
            provider_overrides=self.provider_overrides(runtime),
        )
        # Sessions this worker did not start, such as ones copied in for it to
        # continue, never count toward its tokens. The fork's own totals start
        # from the continued session's, which run_tokens takes off.
        self._preexisting_rollouts = frozenset(rollout_paths(runtime.codex_home))
        return LaunchPlan(
            argv=command.argv,
            # Codex runs in the repository; ``-C`` says so too.
            cwd=spec.repo_root,
            env=child_environment(os.environ, overrides=runtime.env_overrides),
            stdin=prompt_text.encode("utf-8"),
            chunk_mapper=map_codex_chunk,
            stall_threshold_seconds=stall_threshold_for_effort(spec.reasoning_effort),
            missing_binary_message=f"Codex executable not found: {self.binary}",
        )

    async def read_outcome(
        self,
        spec: ResolvedInvocation,
        runtime: ChildRuntimeContext,
        rendered: RenderedPrompt,
        run: RunExit,
        stdout: str,
        stderr: str,
    ) -> WorkerOutcome:
        evidence = (
            await asyncio.to_thread(
                _review_rollout_evidence,
                runtime.codex_home,
                spec.request.agents,
                # The exact strings the prompt embedded, not a second
                # derivation of them: each child attests a SHA-256 digest of
                # its assignment, and validation compares against these.
                rendered.review_subagent_messages,
                allow_truncated_tail=run.timeout_hit or run.exit_code not in (0, None),
            )
            if is_orchestrated_review(spec)
            else None
        )
        error: str | None = None
        try:
            worker = load_worker_result(spec.artifacts, allow_missing=run.exit_code != 0 or run.timeout_hit)
        except RunnerError as exc:
            worker = None
            error = str(exc)
        events = map_stream(map_codex_chunk, stdout)
        salvaged = None
        if worker is None and evidence is not None:
            salvaged = _salvaged_review_worker_result_from_rollouts(evidence)
        recovered = salvaged is not None
        if worker is None and evidence is None and run.interrupted:
            salvaged = salvage_worker_result(events, self.prompt_name)
        if salvaged is not None:
            worker, error = salvaged, None
            write_salvage_last_message(spec.artifacts, salvaged)
        review = None
        if evidence is not None:
            worker, review = self._review_verdict(spec, worker, evidence, recovered=recovered)
        lead, fallback = summary_hints(stdout, stderr, run, self.explain_error)
        trust_warning = _codex_project_trust_warning(stderr)
        tokens, tokens_complete = await asyncio.to_thread(
            run_tokens,
            runtime.codex_home,
            stdout,
            skip=self._preexisting_rollouts,
            orchestrated=is_orchestrated_review(spec),
            # A fork's running totals start from the continued session's.
            continued_session=spec.follow_up.session_id if spec.follow_up is not None else None,
        )
        return WorkerOutcome(
            worker_result=worker,
            error=error,
            sandbox_violations=tuple(_collect_sandbox_violations(stdout)),
            warnings=(trust_warning,) if trust_warning is not None else (),
            review=review,
            recovered=recovered,
            stall_message=(
                _stall_diagnostics(stderr, stdout, stall_threshold_for_effort(spec.reasoning_effort))
                if run.stall_hit
                else None
            ),
            lead_summary=lead,
            fallback_summary=fallback,
            events=tuple(events),
            tokens=tokens,
            tokens_complete=tokens_complete,
            session_id=codex_session_id(stdout),
        )

    def _review_verdict(
        self,
        spec: ResolvedInvocation,
        worker: WorkerResult | None,
        evidence: ReviewRolloutEvidence,
        *,
        recovered: bool,
    ) -> tuple[WorkerResult, ReviewVerdict]:
        """Replace the parent's account of an orchestrated review with what the rollouts prove.

        The parent only orchestrates. Its answer is not evidence, so the
        result and the per-lens manifest are both rebuilt from the exact
        terminal child results the rollout validator correlated.
        """
        diagnostics = _review_execution_diagnostics(spec.request.agents, evidence)
        if evidence.collected and not evidence.validation_issues:
            if not recovered:
                # A recovered result was already rebuilt from these rollouts.
                worker = _verified_review_worker_result_from_rollouts(evidence)
        else:
            # Global rollout failures break the evidence chain for every child.
            # Do not leak parent-authored or partially parsed child prose
            # through fields callers may consume even when status=error. Log
            # first: the rollouts that prove the cause are deleted with the
            # private runtime moments from now, so this is the only durable
            # record beyond the response itself.
            self.logger.warning(
                "Review evidence chain failed globally for %s: %s",
                spec.artifacts.run_dir.name,
                "; ".join(evidence.validation_issues) or "rollout evidence was not collected",
            )
            worker = _quarantined_review_worker_result()
        assert worker is not None  # a recovered result exists whenever ``recovered`` is set
        return worker, ReviewVerdict(
            details=review_details_for_spec(spec, worker_result=worker, coverage=diagnostics),
            usable=diagnostics.manifest_validated and diagnostics.usable_count > 0,
            all_completed=diagnostics.all_completed,
            warnings=tuple(diagnostics.warnings),
            failure=diagnostics.failure_summary(),
            reported_paths=tuple(
                path for agent in evidence.agents for path in agent.reported_mutation_paths
            ),
        )
