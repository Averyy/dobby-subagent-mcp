from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import os
import subprocess
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, TypeVar

from dobby_subagent_mcp import claude_cli, deepseek, no_repo_runs, ownership, paths, retained_sessions, run_records
from dobby_subagent_mcp.backends.base import (
    LaunchPlan,
    PrivateRuntime,
    RunExit,
    WorkerBackend,
    WorkerOutcome,
    WriteRoots,
)
from dobby_subagent_mcp.backends.claude.worker import ClaudeWorker
from dobby_subagent_mcp.backends.codex.events import map_codex_chunk
from dobby_subagent_mcp.backends.codex.deepseek_worker import DeepSeekWorker
from dobby_subagent_mcp.backends.codex.worker import CodexWorker
from dobby_subagent_mcp.backends.gemini.command import expressible
from dobby_subagent_mcp.backends.gemini.runtime import user_mcp_servers
from dobby_subagent_mcp.backends.gemini.worker import GeminiWorker
from dobby_subagent_mcp.binaries import worker_binary
from dobby_subagent_mcp.collections_util import _merge_preserving_order
from dobby_subagent_mcp.errors import InvocationValidationError, RunnerError, UnreadableConfigError
from dobby_subagent_mcp.finalize import (
    blocked_response,
    finalize_run,
    timeout_warning,
    with_run_failure,
    with_runtime_cleanup_failure,
)
from dobby_subagent_mcp.gitignore import ensure_dobby_ignored
from dobby_subagent_mcp.leftovers import stop_leftovers
from dobby_subagent_mcp.logging_utils import get_logger
from dobby_subagent_mcp.ownership import cleanup_private_runtime, cleanup_scratch_root
from dobby_subagent_mcp.models import (
    DANGER_TOOLS,
    ISOLATION_TOOLS,
    MUTATING_TOOLS,
    NO_REPO,
    ONE_LENS_PROVIDERS,
    READ_ONLY_TOOLS,
    RUN_ID_ENV,
    FollowUp,
    InvocationRequest,
    Isolation,
    Provider,
    RepoRef,
    RepoSnapshot,
    ResolvedInvocation,
    ResultArtifactState,
    ReviewScope,
    RunArtifacts,
    RunUsage,
    StopReason,
    TokenUsage,
    ToolName,
    ToolResponse,
    WorktreeIsolation,
    default_reasoning_effort,
)
from dobby_subagent_mcp.paths import (
    LOG_MAX_BYTES,
    RESULT_MAX_BYTES,
    PathResolutionError,
    RunDirectoryError,
    create_run_artifacts,
    create_run_log,
    ghidra_helper_root,
    mcp_server_is_enabled,
    read_run_artifact,
    resolve_extra_roots,
    resolve_repo_root,
    reverse_engineer_default_writable_roots,
    write_run_artifact,
    write_run_artifact_json,
)
from dobby_subagent_mcp.process import (
    _POST_TIMEOUT_TERMINATE_GRACE_SECONDS,
    _ask_process_group_to_stop,
    _backstop_kill_process_group,
    _backstop_terminate_process,
    _create_process_with_deadline,
    _kill_process_group,
    _seconds_remaining,
    _shielded_terminate_process,
    _terminate_process,
)
from dobby_subagent_mcp.prompts import PromptLoader, ReviewScopeDelivery
from dobby_subagent_mcp.repo_state import (
    _capture_pre_run_contents,
    _capture_repo_snapshot_with_deadline,
    _snapshot_uses_metadata,
)
from dobby_subagent_mcp.review_agents import review_uses_orchestrator, selected_review_agents
from dobby_subagent_mcp.review_scope import (
    capture_review_scope_with_deadline,
    finish_review_scope,
    resolve_review_scope,
    write_review_scope,
)
from dobby_subagent_mcp.run_usage import window_usage
from dobby_subagent_mcp.safeguards import TOOL_MCP_SERVERS, ensure_not_recursive, mcp_servers_for_tool
from dobby_subagent_mcp.usage import USAGE_AFTER_RUN_WAIT_SECONDS, UsageReading, UsageService
from dobby_subagent_mcp.worktrees import (
    WorktreeRemoval,
    branch_name,
    create_worktree,
    isolation_overlap,
    remove_worktree,
    removal_isolation_details,
    resolve_start_commit,
    review_next_step,
    unverified_warning,
    worktree_path,
)


_POST_TIMEOUT_IO_DRAIN_SECONDS = 1.0
# Live progress events waiting for a slow MCP client. Beyond this many, new
# notifications are dropped; events.jsonl and stdout.log still get everything.
_EVENT_SINK_QUEUE_MAXSIZE = 1024
# How often to notice that the direct child exited while a descendant still
# holds its pipes. A normal exit, which closes them, completes the wait
# immediately and is never delayed by this.
_CHILD_EXIT_POLL_INTERVAL_SECONDS = 0.25
_ORPHANED_GROUP_GRACE_SECONDS = 0.25
_STALL_CHECK_INTERVAL_SECONDS = 15.0
_POST_RUN_SNAPSHOT_MIN_BUDGET_SECONDS = 20.0
_LOGGER = get_logger("runner")
_T = TypeVar("_T")


CLIENT_CANCEL_REASON = (
    "Cancelled before completion: the MCP client cancelled the request or disconnected."
)


@dataclass(frozen=True)
class CheckedRequest:
    """What ``DobbyRunner.check_request`` found out about a request before anything exists for it.

    Nothing here is created or written: the repository, the extra roots,
    and the commits that ``isolation`` and ``base`` name, which git has to
    resolve and so may take a while. For a no-repo run there is no
    repository: ``repo_root`` is ``NO_REPO``, and the files it may read are
    resolved here too.
    """

    repo_root: RepoRef
    extra_roots: list[Path]
    start_commit: str | None
    review_scope: ReviewScope | None
    named_files: tuple[Path, ...] = ()


@dataclass
class ActiveRun:
    """A run in progress: what shutdown and cancel_run need to stop it and clean up after it."""

    spec: ResolvedInvocation
    task: asyncio.Task | None
    started: float = field(default_factory=time.monotonic)
    private_root: Path | None = None
    backend: WorkerBackend | None = None
    # The worker's asyncio process, started in its own session.
    process: object | None = None
    stop_grace_seconds: float = 0.0
    # Why Dobby is stopping the run; the first reason given wins.
    stop_reason: str | None = None
    # The provider's usage as the run's check read it, which its usage measurement compares
    # with a reading taken after the worker exits; None when there was none.
    usage_before: UsageReading | None = None
    # Another run on the same provider that launched its worker overlapped
    # this one's measurement; a run that never launched used nothing.
    concurrent: bool = False
    # The run's measurement is over: a run registered later no longer overlaps it.
    settled: bool = False
    # ``(st_dev, st_ino)`` of an isolated build's worktree once Dobby created
    # it, so only that directory is ever handed to git for removal.
    worktree_identity: tuple[int, int] | None = None
    # Whether the processes the worker left outside its group were stopped, or there were none.
    leftovers_stopped: bool = False
    # The worker's own session, once its output named one: what continue_run
    # can continue after the run.
    session_id: str | None = None
    # Gemini only: the conversation's token total when the run ended, kept with its session.
    session_usage: TokenUsage | None = None

    @property
    def task_id(self) -> str:
        return self.spec.artifacts.run_dir.name

    @property
    def run_dir(self) -> Path:
        return self.spec.artifacts.run_dir


class DobbyRunner:
    def __init__(
        self,
        prompts_root: Path,
        worker_schema_path: Path,
        review_agents_root: Path,
        codex_binary: str | None = None,
        agy_binary: str | None = None,
        claude_binary: str | None = None,
        usage: UsageService | None = None,
    ):
        self.prompts = PromptLoader(prompts_root)
        self.worker_schema_path = worker_schema_path.resolve()
        self.review_agents_root = review_agents_root.resolve()
        self.codex_binary = codex_binary or worker_binary(Provider.CODEX)
        self.agy_binary = agy_binary or worker_binary(Provider.GEMINI)
        self.claude_binary = claude_binary or worker_binary(Provider.CLAUDE)
        self.logger = get_logger("runner")
        # Every run in progress, direct or background, by task id. Read by a
        # shutdown watchdog thread, so guarded by a lock. Taken before the
        # usage service's own lock, never after it.
        self._active: dict[str, ActiveRun] = {}
        self._active_lock = threading.Lock()
        self._finalize_lock = threading.Lock()
        # The server's usage readings, for each run's usage; without it no
        # run measures what it used of its provider's limits.
        self._usage = usage

    # ------------------------------------------------------------ registry
    def active_runs(self) -> list[ActiveRun]:
        with self._active_lock:
            return list(self._active.values())

    def active_run(self, task_id: str) -> ActiveRun | None:
        with self._active_lock:
            return self._active.get(task_id)

    def stop_run(self, task_id: str, reason: str) -> ActiveRun | None:
        """Record why a run is being stopped and stop its worker group now; None when not running."""
        run = self.active_run(task_id)
        if run is not None:
            self.stop_runs([run], reason)
        return run

    def stop_runs(self, runs: list[ActiveRun], reason: str) -> None:
        """Record why, and SIGKILL each run's worker group, or SIGTERM it when its worker has a stop grace.

        The run's own cancel path then kills what outlives the grace, or ``finalize_stopped_run`` if that is sooner.
        """
        for run in runs:
            if run.stop_reason is None:
                run.stop_reason = reason
            if run.process is not None and run.stop_grace_seconds:
                _ask_process_group_to_stop(run.process)
        self.kill_worker_groups([run for run in runs if not run.stop_grace_seconds])

    def kill_worker_groups(self, runs: list[ActiveRun]) -> None:
        """SIGKILL each run's worker group, synchronously; never a reaped or already killed one."""
        for run in runs:
            if run.process is not None:
                _backstop_kill_process_group(run.process)

    def finalize_stopped_run(self, run: ActiveRun, reason: str, *, lock_timeout: float = -1) -> bool:
        """Leave a stopped run as a clean cancel would: runtime removed, final cancelled result.

        Idempotent and synchronous, for shutdown (also from its watchdog
        thread) and cancel_run after the run's own cancel path had its
        chance. A final result already written is never replaced. False when
        the lock could not be taken within ``lock_timeout``.
        """
        if not self._finalize_lock.acquire(timeout=lock_timeout):
            return False
        try:
            cleanup_issue = None
            # Before the runtime they may be writing in goes, and while a
            # client that stops waiting for the server can still kill it.
            self.kill_worker_groups([run])
            leftover_issue = self._stop_leftovers_now(run)
            if run.backend is not None:
                with suppress(OSError):
                    run.backend.release_session_workspace()
            if run.private_root is not None:
                cleanup_issue = cleanup_private_runtime(run.private_root, self.logger)
            if _result_is_final(run.spec.artifacts):
                return True
            self._write_cancelled_artifact(
                run.spec,
                run.started,
                run.stop_reason or reason,
                [issue for issue in (leftover_issue, cleanup_issue) if issue is not None],
                launched=run.process is not None,
                summary=cleanup_issue,
            )
            return True
        finally:
            self._finalize_lock.release()

    def _stop_leftovers_now(self, run: ActiveRun) -> str | None:
        """SIGKILL what a stopped or failed run's worker left outside its group; the warning, or None.

        Synchronous, for the paths that cannot await. Nothing to do once
        ``_launch`` did it for a worker that ended by itself.
        """
        worker = getattr(run.process, "pid", None)
        if run.leftovers_stopped or run.private_root is None or not isinstance(worker, int):
            return None
        run.leftovers_stopped = True
        return stop_leftovers(run.private_root, killed_group=worker, grace=0)

    def _register_run(self, spec: ResolvedInvocation) -> ActiveRun:
        run = ActiveRun(spec=spec, task=asyncio.current_task())
        with self._active_lock:
            if self._usage is not None:
                # The reading the run's check just used; it never loads.
                run.usage_before = self._usage.reading(spec.provider)
            # Registering flags nothing: a run uses its provider's limits only
            # once its worker launches (_record_worker), and one that fails
            # its checks first never does.
            self._active[run.task_id] = run
        return run

    def _unregister_run(self, run: ActiveRun) -> None:
        with self._active_lock:
            if self._active.get(run.task_id) is run:
                del self._active[run.task_id]

    def _record_worker(self, spec: ResolvedInvocation, process, stop_grace_seconds: float) -> None:  # type: ignore[no-untyped-def]
        run = self.active_run(spec.artifacts.run_dir.name)
        if run is None:
            return
        with self._active_lock:
            run.stop_grace_seconds = stop_grace_seconds
            run.process = process
            for other in self._active.values():
                if other is run or other.spec.provider != spec.provider or other.settled:
                    continue
                # This worker's use falls in the measurement of every run on
                # its provider that is still measuring, launched or not.
                other.concurrent = True
                # And a worker already running there falls in this one's.
                if other.process is not None:
                    run.concurrent = True
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int):
            return
        # Started with start_new_session, so the worker leads its own group.
        ownership.record_worker(run.private_root, pid, pid)

    # ------------------------------------------------------------ running
    def prepare(
        self,
        tool: ToolName,
        request: InvocationRequest,
        *,
        warnings: Sequence[str] = (),
        follow_up: FollowUp | None = None,
        checked: CheckedRequest | None = None,
    ) -> ResolvedInvocation:
        """Resolve a request; ``warnings``, found before the run, go into every response it persists.

        ``follow_up`` makes the run a continue_run follow-up of a finished
        run, continuing that run's kept session: a fork for Codex, a resumed
        conversation for Gemini. Everything else is resolved exactly as for a
        new run. ``checked`` is the request's
        ``check_request``, when the caller already ran it (off the event
        loop); it is run here otherwise.
        """
        ensure_not_recursive()
        return self._resolve(tool, request, follow_up=follow_up, checked=checked).model_copy(
            update={"launch_warnings": list(warnings)}
        )

    async def prepare_async(
        self,
        tool: ToolName,
        request: InvocationRequest,
        *,
        warnings: Sequence[str] = (),
        follow_up: FollowUp | None = None,
    ) -> ResolvedInvocation:
        """``prepare`` for the event loop: git's lookups run in a thread, and only they.

        Resolving ``base`` and ``start_point`` can take seconds on a large
        history, and the loop must keep streaming other runs meanwhile. They
        create nothing, so a cancel during them leaves nothing behind. The
        run's directory is created afterwards without yielding to the loop,
        so a cancel never lands between its creation and the run's first
        artifact.
        """
        ensure_not_recursive()
        checked = await asyncio.to_thread(self.check_request, tool, request, follow_up=follow_up)
        return self.prepare(tool, request, warnings=warnings, follow_up=follow_up, checked=checked)

    async def run(
        self,
        tool: ToolName,
        request: InvocationRequest,
        *,
        event_sink: EventSink | None = None,
        warnings: Sequence[str] = (),
    ) -> ToolResponse:
        spec = await self.prepare_async(tool, request, warnings=warnings)
        return await self.run_resolved(spec, event_sink=event_sink)

    async def run_resolved(
        self,
        spec: ResolvedInvocation,
        *,
        event_sink: EventSink | None = None,
    ) -> ToolResponse:
        run = self._register_run(spec)
        try:
            return await self._run_registered(run, spec, event_sink=event_sink)
        finally:
            self._unregister_run(run)
            if spec.no_repo:
                # Old records go even on a server that never restarts.
                no_repo_runs.sweep_in_background()
            else:
                run_records.sweep_in_background(spec.artifacts.run_dir.parent)

    def _backend(self, provider: Provider) -> WorkerBackend:
        if provider == Provider.GEMINI:
            return GeminiWorker(self.agy_binary, self.worker_schema_path, self.review_agents_root)
        if provider == Provider.CLAUDE:
            return ClaudeWorker(self.claude_binary, self.worker_schema_path)
        worker = DeepSeekWorker if provider == Provider.DEEPSEEK else CodexWorker
        return worker(self.codex_binary, self.review_agents_root, self.worker_schema_path)

    async def _run_registered(
        self,
        run: ActiveRun,
        spec: ResolvedInvocation,
        *,
        event_sink: EventSink | None = None,
    ) -> ToolResponse:
        started = run.started
        try:
            self._persist_request(spec)
        except RunDirectoryError as exc:
            # Replaced before the run began: launch nothing.
            return _persist(spec, self._preflight_response(spec, started, str(exc), as_sandbox_violation=False))
        # Write a placeholder result.json so an externally-killed run always
        # leaves an artifact behind. The normal path overwrites this on
        # completion (success or handled failure); if Dobby is cancelled or
        # killed before that happens, this stub remains as the record of
        # what the caller can still see.
        self._write_aborted_stub(spec)
        backend = run.backend = self._backend(spec.provider)
        try:
            backend.check_platform()
        except RunnerError as exc:
            return _persist(spec, self._preflight_response(spec, started, str(exc), as_sandbox_violation=False))
        try:
            runtime = backend.prepare_runtime(spec)
        except RunnerError as exc:
            # A user config Dobby cannot read safely is a setup problem, not a sandbox one.
            return _persist(
                spec,
                self._preflight_response(
                    spec, started, str(exc), as_sandbox_violation=not isinstance(exc, UnreadableConfigError)
                ),
            )
        run.private_root = runtime.private_root

        response: ToolResponse | None = None
        failure: BaseException | None = None
        cancelled = False
        try:
            response = _persist(spec, await self._check_cli_and_run(backend, spec, runtime, started, event_sink, run))
            # Before the runtime goes: the session lives in it.
            response = await self._keep_session(run, backend, spec, runtime, response)
        except asyncio.CancelledError:
            # The aborted stub describes cancellation accurately on its own,
            # but a cleanup failure during cancellation still has to surface.
            cancelled = True
            raise
        except Exception as exc:
            # Remember why, so the persisted artifact reports the real cause
            # instead of the aborted stub's "cancelled or killed".
            failure = exc
            raise
        finally:
            backend.release_session_workspace()
            response = self._release_runtime(run, spec, runtime, response, failure=failure, cancelled=cancelled)
        assert response is not None
        return response

    async def _keep_session(
        self,
        run: ActiveRun,
        backend: WorkerBackend,
        spec: ResolvedInvocation,
        runtime: PrivateRuntime,
        response: ToolResponse,
    ) -> ToolResponse:
        """Keep a finished run's worker session for continue_run; the response, with a warning if that failed.

        Only the session data moves, out of the private runtime that
        ``_release_runtime`` removes next: where it is and what it holds is
        the backend's to say. An ineligible run keeps nothing and gets no
        warning. A cancel arriving meanwhile waits for the move, then drops
        what it kept: a cancelled run is never continued.
        """
        session_id = run.session_id
        if session_id is None or retained_sessions.retention_refusal(spec, response, session_id) is not None:
            return response
        data = backend.session_data(spec, runtime, session_id)
        issue = await _in_thread_to_completion(
            lambda: retained_sessions.retain_and_sweep(
                spec,
                session_id,
                data.source,
                entries=data.entries,
                prefix=data.prefix,
                required=data.required,
                usage=run.session_usage,
                logger=self.logger,
            ),
            on_cancel=lambda: retained_sessions.discard(spec.artifacts.run_dir.name),
        )
        if issue is None:
            return response
        return _persist(
            spec, response.model_copy(update={"warnings": _merge_preserving_order(response.warnings, [issue])})
        )

    def _release_runtime(
        self,
        run: ActiveRun,
        spec: ResolvedInvocation,
        runtime: PrivateRuntime,
        response: ToolResponse | None,
        *,
        failure: BaseException | None,
        cancelled: bool,
    ) -> ToolResponse | None:
        """Remove the run's private runtime on every exit path, and report what could not be removed."""
        leftover_issue = self._stop_leftovers_now(run)
        # The child's scratch tree (TMPDIR and caches) can reach hundreds of
        # MB per run. Unlike the rest of the private runtime it holds no
        # credentials, so a failed delete is a warning rather than a
        # run-failing error.
        scratch_issue = cleanup_scratch_root(runtime.scratch_root, self.logger)
        cleanup_issue = cleanup_private_runtime(runtime.private_root, self.logger)
        cleanup_warnings = [issue for issue in (leftover_issue, scratch_issue, cleanup_issue) if issue is not None]
        if failure is not None:
            # The run raised. Replace the aborted stub, which claims Dobby was
            # cancelled or killed, with the actual cause plus any cleanup
            # issues that would otherwise only reach the log. This runs even
            # when a response object exists, because the caller receives the
            # exception rather than that response.
            self._write_failure_artifact(
                spec,
                run.started,
                f"{type(failure).__name__}: {failure}",
                cleanup_warnings,
                launched=run.process is not None,
            )
        elif cancelled:
            # A cancel Dobby controls (the MCP client's, cancel_run's, a
            # server stop's) leaves a final result naming why, so the
            # placeholder only ever means an uncontrolled death. A
            # private-runtime deletion failure means copied credentials and
            # session data are still on disk; README promises that is
            # reported, so it leads the summary.
            self._write_cancelled_artifact(
                spec,
                run.started,
                run.stop_reason or CLIENT_CANCEL_REASON,
                cleanup_warnings,
                launched=run.process is not None,
                summary=cleanup_issue,
            )
        elif response is not None and cleanup_warnings:
            if scratch_issue is not None:
                response = response.model_copy(
                    update={"warnings": _merge_preserving_order(response.warnings, [scratch_issue])}
                )
            if cleanup_issue is not None:
                response = with_runtime_cleanup_failure(response, cleanup_issue)
            # Rewrite the persisted artifact so a later get_run sees the same
            # warnings the caller just received, and the caller learns if it could not.
            response = _persist(spec, response)
        return response

    async def _check_cli_and_run(
        self,
        backend: WorkerBackend,
        spec: ResolvedInvocation,
        runtime: PrivateRuntime,
        started: float,
        event_sink: EventSink | None,
        active_run: ActiveRun,
    ) -> ToolResponse:
        deadline = started + spec.request.timeout_seconds
        if spec.isolation is None:
            return await self._checked_run(backend, spec, runtime, started, deadline, event_sink, active_run)
        return await self._run_isolated(
            spec.isolation, backend, spec, runtime, started, deadline, event_sink, active_run
        )

    async def _run_isolated(
        self,
        isolation: WorktreeIsolation,
        backend: WorkerBackend,
        spec: ResolvedInvocation,
        runtime: PrivateRuntime,
        started: float,
        deadline: float,
        event_sink: EventSink | None,
        active_run: ActiveRun,
    ) -> ToolResponse:
        """An isolated build: create its worktree first, and remove it again if the worker never starts.

        The worktree comes before the CLI check, which reads its
        ``.codex/config.toml``. A cancel keeps it, as a run whose worker
        started does: only ``_settle_worktree`` removes one after that.
        """
        try:
            identity = await asyncio.to_thread(create_worktree, isolation, timeout=_seconds_remaining(deadline))
        except (asyncio.TimeoutError, subprocess.TimeoutExpired):
            return self._timeout_response(spec, started)
        except RunnerError as exc:
            return self._preflight_response(spec, started, str(exc), as_sandbox_violation=False)
        run = self.active_run(spec.artifacts.run_dir.name)
        if run is not None:
            run.worktree_identity = identity
        try:
            response = await self._checked_run(backend, spec, runtime, started, deadline, event_sink, active_run)
        except Exception:
            if not self._worker_launched(spec):
                removal = await asyncio.to_thread(remove_worktree, isolation, identity)
                if removal.issue is not None:
                    self.logger.warning("%s", removal.issue)
            raise
        if self._worker_launched(spec):
            return response
        removal = await asyncio.to_thread(remove_worktree, isolation, identity)
        return _with_worktree_removal(spec, response, removal)

    def _worker_launched(self, spec: ResolvedInvocation) -> bool:
        run = self.active_run(spec.artifacts.run_dir.name)
        return run is not None and run.process is not None

    async def _settle_worktree(
        self, spec: ResolvedInvocation, response: ToolResponse, after: RepoSnapshot | None
    ) -> ToolResponse:
        """Keep an isolated build's worktree and branch when they hold its changes, else remove both.

        Without a post-run snapshot nothing says whether they do, so they are
        kept. Paths outside the worktree, which an extra root's writes
        report absolute, are not changes in it.
        """
        isolation = spec.isolation
        if isolation is None:
            return response
        if after is None:
            return response.model_copy(
                update={"warnings": _merge_preserving_order(response.warnings, [unverified_warning(isolation)])}
            )
        if any(not os.path.isabs(path) for path in response.files_changed):
            return response.model_copy(
                update={"next_steps": _merge_preserving_order(response.next_steps, [review_next_step(isolation)])}
            )
        run = self.active_run(spec.artifacts.run_dir.name)
        identity = run.worktree_identity if run is not None else None
        removal = await asyncio.to_thread(remove_worktree, isolation, identity)
        return _with_worktree_removal(spec, response, removal)

    async def _checked_run(
        self,
        backend: WorkerBackend,
        spec: ResolvedInvocation,
        runtime: PrivateRuntime,
        started: float,
        deadline: float,
        event_sink: EventSink | None,
        active_run: ActiveRun,
    ) -> ToolResponse:
        try:
            await backend.check_cli(spec, runtime, deadline)
        except asyncio.TimeoutError:
            return self._timeout_response(spec, started)
        except RunnerError as exc:
            # The CLI is missing, too old, or lacks a feature: not a sandbox problem.
            return self._preflight_response(spec, started, str(exc), as_sandbox_violation=False)
        if spec.follow_up is not None:
            # The continued run's session goes into this run's own new private
            # runtime, where the worker finds it: `codex exec fork` in its
            # CODEX_HOME, `agy --conversation` in its HOME. A store that is
            # gone, expired or unusable stops the run: never a cold start.
            follow_up = spec.follow_up
            data = backend.session_data(spec, runtime, follow_up.session_id)
            try:
                await _in_thread_to_completion(
                    lambda: retained_sessions.restore(follow_up.parent_task_id, spec.caller_root, data.root)
                )
                backend.check_restored_session(spec, runtime, follow_up.session_id)
                await _in_thread_to_completion(lambda: backend.hold_session_workspace(spec, runtime))
            except RunnerError as exc:
                return self._preflight_response(spec, started, str(exc), as_sandbox_violation=False)
        return await self._run_worker(
            backend, spec, runtime, started, deadline, event_sink=event_sink, active_run=active_run
        )

    async def _run_worker(
        self,
        backend: WorkerBackend,
        spec: ResolvedInvocation,
        runtime: PrivateRuntime,
        started: float,
        deadline: float,
        *,
        event_sink: EventSink | None,
        active_run: ActiveRun,
    ) -> ToolResponse:
        mutating = spec.tool in MUTATING_TOOLS
        use_metadata_fingerprints = _snapshot_uses_metadata(spec.tool)
        # The provider's own: Codex adds the user's writable roots and /tmp.
        write_roots = backend.write_roots(spec, runtime)
        overlap = isolation_overlap(spec, [*write_roots.roots, *write_roots.temp_roots])
        if overlap is not None:
            return self._preflight_response(spec, started, overlap, as_sandbox_violation=False)
        try:
            # A no-repo run has no repository to watch: its tools are
            # read-only, and the sandbox is what keeps anything from changing.
            baseline = RepoSnapshot() if spec.no_repo else await _capture_repo_snapshot_with_deadline(
                spec.repo_root,
                deadline,
                include_head=mutating,
                use_metadata_fingerprints=use_metadata_fingerprints,
                protected_roots=write_roots.roots,
                temp_roots=write_roots.temp_roots,
            )
        except asyncio.TimeoutError:
            return self._timeout_response(spec, started)
        # Reading file contents is blocking I/O. With many dirty files at
        # baseline this could hold the event loop long enough to delay
        # streaming events for OTHER concurrent runs, so push it to a thread.
        baseline_dirty_contents = (
            await asyncio.to_thread(_capture_pre_run_contents, spec.repo_root, baseline.dirty_files)
            if mutating
            else {}
        )
        review_scope: ReviewScopeDelivery | None = None
        if spec.review_scope is not None:
            # Within the run's budget, in a helper killed at its deadline. The
            # file lives in the private runtime, which no sandboxed worker can write.
            try:
                collected = await capture_review_scope_with_deadline(spec.repo_root, spec.review_scope, deadline)
                summary, document = finish_review_scope(spec.review_scope, collected)
                spec = spec.model_copy(update={"review_scope": summary})
                scope_file = write_review_scope(runtime.private_root, spec.artifacts, document)
            except asyncio.TimeoutError:
                return self._timeout_response(spec, started)
            except RunnerError as exc:
                # Nothing to review, too much, or git could not list it: no worker is launched.
                return self._preflight_response(spec, started, str(exc), as_sandbox_violation=False)
            review_scope = ReviewScopeDelivery(summary, scope_file.path, scope_file.sha256)

        rendered = (
            self.prompts.render_follow_up(
                tool=spec.tool,
                request=spec.request,
                repo_root=spec.repo_root,
                sandbox_roots=spec.sandbox_roots,
                advisory_read_only_roots=spec.advisory_read_only_roots,
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                parent_task_id=spec.follow_up.parent_task_id,
                worker_name=backend.prompt_name,
                fetchaller_available=spec.fetchaller_available,
                ghidra_available=spec.ghidra_available,
            )
            if spec.follow_up is not None
            else self.prompts.render_prompt(
                tool=spec.tool,
                request=spec.request,
                repo_root=spec.repo_root,
                sandbox_roots=spec.sandbox_roots,
                advisory_read_only_roots=spec.advisory_read_only_roots,
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                fetchaller_available=spec.fetchaller_available,
                ghidra_available=spec.ghidra_available,
                worker_name=backend.prompt_name,
                provider=spec.provider,
                # Only Codex mounts the helper: agy's shell has no network, so it
                # could not reach the bridge socket anyway.
                ghidra_helper_root=(
                    ghidra_helper_root(spec.sandbox_roots)
                    if spec.provider.runs_codex and spec.ghidra_available
                    else None
                ),
                review_scope=review_scope,
                isolation=spec.isolation,
            )
        )
        prompt_text = backend.worker_prompt(spec, runtime, rendered)
        try:
            write_run_artifact(spec.artifacts, spec.artifacts.prompt_txt, prompt_text.encode("utf-8"))
            write_run_artifact(spec.artifacts, spec.artifacts.output_schema_json, self.worker_schema_path.read_bytes())
        except RunDirectoryError as exc:
            return self._preflight_response(spec, started, str(exc), as_sandbox_violation=False)
        plan = backend.launch(spec, runtime, rendered, prompt_text)
        run_exit = await self._launch(spec, plan, started, deadline, io_label=backend.io_label, event_sink=event_sink)
        # Started now, so the reading overlaps reading the run and verifying it.
        usage_after, note = self._start_usage_reading(active_run, spec)

        # Off the loop: the logs can be hundreds of MB.
        stdout, stderr, read_issues = await asyncio.to_thread(_read_worker_logs, spec.artifacts)
        if read_issues:
            run_exit = dataclasses.replace(run_exit, io_warnings=(*run_exit.io_warnings, *read_issues))
        outcome = await backend.read_outcome(spec, runtime, rendered, run_exit, stdout, stderr)
        # What continue_run will continue, if the run is kept.
        active_run.session_id = outcome.session_id
        active_run.session_usage = outcome.session_usage
        after = RepoSnapshot() if spec.no_repo else await _post_run_snapshot(
            spec, deadline, write_roots, include_head=mutating, use_metadata=use_metadata_fingerprints
        )
        run_usage = await self._run_usage(active_run, run_exit, outcome, usage_after, note)
        response = await finalize_run(
            spec,
            run_exit,
            outcome,
            write_guard=backend.write_guard,
            baseline=baseline,
            after=after,
            baseline_dirty_contents=baseline_dirty_contents,
            run_usage=run_usage,
        )
        return await self._settle_worktree(spec, response, after)

    def _start_usage_reading(
        self, active_run: ActiveRun, spec: ResolvedInvocation
    ) -> tuple[asyncio.Task | None, str | None]:
        """(the post-run usage reading, started; or why the run's use of its limits is not measured).

        Measured only against a good reading from just before the run, the
        one its check used.
        """
        name = spec.provider.label
        if spec.provider == Provider.DEEPSEEK:
            return None, f"{name} is prepaid and has no usage windows; cost_usd estimates what the run cost."
        before = active_run.usage_before
        if self._usage is None or before is None:
            return None, f"Dobby had no reading of {name}'s usage from just before the run."
        if before.usage is None:
            return None, f"{name} reports no usage limits for this sign-in."
        if before.usage.error is not None:
            return None, f"Dobby could not read {name}'s usage before the run ({before.usage.error})."
        return asyncio.create_task(asyncio.to_thread(self._usage.refresh, spec.provider)), None

    async def _run_usage(
        self,
        active_run: ActiveRun,
        run_exit: RunExit,
        outcome: WorkerOutcome,
        usage_after: asyncio.Task | None,
        note: str | None,
    ) -> RunUsage:
        """What the run used. Only this waits for the post-run reading, and never for long.

        A reading still going when the wait ends finishes on its own and
        refreshes the cache; a cancel never waits for it.
        """
        name = active_run.spec.provider.label
        windows = None
        if usage_after is not None:
            done, _pending = await asyncio.wait({usage_after}, timeout=USAGE_AFTER_RUN_WAIT_SECONDS)
            after = usage_after.result() if done else None
            if not done:
                note = (
                    f"{name}'s usage reading after the run took longer than {USAGE_AFTER_RUN_WAIT_SECONDS:g} seconds."
                )
            elif after is None:
                note = f"{name} reported no usage limits after the run."
            elif after.error is not None:
                note = f"Dobby could not read {name}'s usage after the run ({after.error})."
            else:
                # The reading started only after a good one from before the run.
                before = active_run.usage_before.usage  # type: ignore[union-attr]
                windows = window_usage(before, after, datetime.now(timezone.utc))  # type: ignore[arg-type]
        with self._active_lock:
            # Settled together with the read, so a run registered from now on
            # is not counted as overlapping this measurement.
            concurrent = active_run.concurrent
            active_run.settled = True
        cost = (
            deepseek.estimated_cost_usd(outcome.tokens, datetime.now(timezone.utc))
            if active_run.spec.provider == Provider.DEEPSEEK and outcome.tokens is not None
            else None
        )
        return RunUsage(
            tokens=outcome.tokens,
            cost_usd=cost,
            # A worker Dobby stopped never reports its last request.
            tokens_complete=outcome.tokens_complete and not run_exit.interrupted,
            windows=windows,
            note=note,
            concurrent_runs=concurrent,
        )

    async def _launch(
        self,
        spec: ResolvedInvocation,
        plan: LaunchPlan,
        started: float,
        deadline: float,
        *,
        io_label: str,
        event_sink: EventSink | None,
    ) -> RunExit:
        """Run the worker to its end, streaming its output into the run's logs and events."""
        env = {**plan.env, RUN_ID_ENV: spec.artifacts.run_dir.name}
        # Read when the worker times out before the helper reports them;
        # ``timeout_hit`` is set on every path that reaches the return.
        exit_code: int | None = None
        stall_hit = False
        io_report = _ProcessIoReport()
        stop_grace = max(_POST_TIMEOUT_TERMINATE_GRACE_SECONDS, plan.stop_grace_seconds)
        process = None
        # Created before the worker starts, through the run directory, so a
        # worker that replaces that directory cannot redirect them.
        stdout_log, stderr_log, events_log = _create_run_logs(spec.artifacts)
        try:
            # The worker runs in its own session, so a descendant that
            # inherits its stdout/stderr (an MCP server, a background shell
            # command) cannot hold the run open after it exits: the
            # returncode poll, grace period, and group kill apply.
            process = await _create_process_with_deadline(plan.argv, plan.cwd, env, deadline, start_new_session=True)
            self._record_worker(spec, process, plan.stop_grace_seconds)
            exit_code, timeout_hit, stall_hit = await _execute_process_with_streaming_logs(
                process,
                plan.stdin,
                spec.artifacts.stdout_log,
                spec.artifacts.stderr_log,
                _seconds_remaining(deadline),
                stall_threshold_seconds=plan.stall_threshold_seconds,
                events_jsonl=spec.artifacts.events_jsonl,
                created_logs=(stdout_log, stderr_log, events_log),
                event_sink=event_sink,
                chunk_mapper=plan.chunk_mapper,
                kill_process_group=True,
                stop_grace_seconds=stop_grace,
                io_report=io_report,
            )
        except FileNotFoundError as exc:
            raise RunnerError(plan.missing_binary_message) from exc
        except asyncio.CancelledError:
            # Backstop: the streaming helper stops the group itself on cancel;
            # this covers a cancel that lands before it starts. Shielded so
            # the escalation is not itself cancelled.
            if process is not None:
                await _backstop_terminate_process(process, stop_grace)
            raise
        except asyncio.TimeoutError:
            timeout_hit = True
            if process is not None:
                await _backstop_terminate_process(process, stop_grace)
        finally:
            # Kills the session's group only if nothing above stopped it and
            # the worker was never reaped: a reaped worker's pid may by now
            # lead an unrelated group.
            if process is not None:
                _backstop_kill_process_group(process)
            if self._usage is not None:
                # The cached reading counts none of what this worker used, so
                # a later run must not measure from it.
                self._usage.forget(spec.provider)
            # The streaming helper closes them; a worker that never started never got that far.
            for log in (stdout_log, stderr_log, events_log):
                _close_log(log)
        run, worker = self.active_run(spec.artifacts.run_dir.name), getattr(process, "pid", None)
        if run is not None and run.private_root is not None and isinstance(worker, int):
            # Before the snapshot of the repository that follows, which would
            # miss what a leftover writes after it.
            stop = functools.partial(stop_leftovers, run.private_root, killed_group=worker)
            io_report.leftovers = await _in_thread_to_completion(stop)
            run.leftovers_stopped = True
        return RunExit(
            exit_code=exit_code,
            timeout_hit=timeout_hit,
            stall_hit=stall_hit,
            duration_ms=int((time.monotonic() - started) * 1000),
            io_warnings=tuple(io_report.warnings(io_label)),
        )

    # ------------------------------------------------------------ results without a worker
    def _write_failure_artifact(
        self,
        spec: ResolvedInvocation,
        started: float,
        issue: str,
        cleanup_warnings: list[str],
        *,
        launched: bool,
    ) -> None:
        """Persist the real cause of an abnormal exit over the aborted stub.

        The exception may come after the worker ran (while finalizing, say),
        so only a run whose worker never started reports a prelaunch failure.
        """
        failed = blocked_response(
            spec,
            issue,
            stop_reason=StopReason.ERROR,
            duration_ms=_elapsed_ms(started),
            launched=launched,
        )
        _persist(
            spec,
            failed.model_copy(update={"warnings": _merge_preserving_order(failed.warnings, cleanup_warnings)}),
        )

    def _write_cancelled_artifact(
        self,
        spec: ResolvedInvocation,
        started: float,
        reason: str,
        cleanup_warnings: list[str],
        *,
        launched: bool,
        summary: str | None = None,
    ) -> None:
        """Persist a final ``stop_reason: cancelled`` result over the aborted stub."""
        cancelled = blocked_response(
            spec,
            summary or reason,
            stop_reason=StopReason.CANCELLED,
            duration_ms=_elapsed_ms(started),
            launched=launched,
        ).model_copy(update={"warnings": _merge_preserving_order([reason], cleanup_warnings)})
        _persist(spec, cancelled)

    @staticmethod
    def _preflight_response(
        spec: ResolvedInvocation,
        started: float,
        issue: str,
        *,
        as_sandbox_violation: bool,
    ) -> ToolResponse:
        return blocked_response(
            spec,
            issue,
            stop_reason=StopReason.ERROR,
            duration_ms=_elapsed_ms(started),
            # Each caller decides: a runtime the sandbox could not be built
            # for is a violation; a replaced run directory, an unreadable
            # user config or a CLI check is not.
            sandbox_violation=as_sandbox_violation,
        )

    @staticmethod
    def _write_aborted_stub(spec: ResolvedInvocation) -> None:
        stub_summary = (
            "Run did not complete. Dobby writes this placeholder when a run starts and replaces it when the run "
            "ends: if no server is still running it, Dobby was cancelled or killed before the worker returned a "
            "result."
        )
        _persist(spec, blocked_response(spec, stub_summary, stop_reason=StopReason.CANCELLED, placeholder=True))

    @staticmethod
    def _timeout_response(spec: ResolvedInvocation, started: float) -> ToolResponse:
        """A run whose deadline passed before its worker launched (CLI check or baseline snapshot)."""
        return blocked_response(
            spec,
            timeout_warning(spec),
            stop_reason=StopReason.TIMEOUT,
            duration_ms=_elapsed_ms(started),
        )

    # ------------------------------------------------------------ resolution
    def check_request(
        self, tool: ToolName, request: InvocationRequest, *, follow_up: FollowUp | None = None
    ) -> CheckedRequest:
        """Refuse a request that cannot run, and look up what it names, before anything exists for it.

        Reads and runs git, and may block on it, but creates and writes
        nothing, so a refusal leaves no run directory behind and ``prepare_async``
        can run it in a thread.
        """
        if request.no_repo:
            _refuse_what_needs_a_repository(tool, request)
        if tool != ToolName.REVIEW and request.agents:
            raise InvocationValidationError("agents is only supported when tool=review")
        if request.base is not None and tool != ToolName.REVIEW:
            raise InvocationValidationError("base is only supported when tool=review")
        if request.provider is None or not request.model:
            raise InvocationValidationError("provider and model are required")
        if request.danger and tool not in DANGER_TOOLS:
            raise InvocationValidationError(
                f"danger is only supported for build and reverse_engineer, not {tool.value}"
            )
        if request.danger and not request.provider.runs_codex:
            raise InvocationValidationError(f"danger is not supported with provider={request.provider.value}")
        if request.provider in ONE_LENS_PROVIDERS and review_uses_orchestrator(request.agents):
            raise InvocationValidationError(
                f"provider={request.provider.value} reviews with one lens at most. Pass one entry in agents, run one "
                "review per lens, or use provider codex or gemini for a multi-lens review."
            )
        if request.isolation == Isolation.WORKTREE and tool not in ISOLATION_TOOLS:
            raise InvocationValidationError(f"isolation is only supported for build, not {tool.value}")
        if request.start_point is not None and request.isolation == Isolation.NONE:
            raise InvocationValidationError("start_point is only used with isolation=worktree")
        # continue_run inherits only what a kept session allows, so none of
        # these can reach here from it; refused all the same.
        if follow_up is not None:
            if tool == ToolName.REVIEW and review_uses_orchestrator(request.agents):
                raise InvocationValidationError("A multi-agent review cannot be a follow-up")
            if request.danger:
                raise InvocationValidationError("A follow-up never runs with danger=true")
            if request.isolation != Isolation.NONE:
                raise InvocationValidationError("A follow-up never runs in an isolated worktree")
        if request.no_repo:
            if follow_up is not None:
                # What the continued run could read first, by itself.
                with _inherited_from(follow_up):
                    _check_named_paths(request.provider, follow_up.inherited_files, request.extra_roots)
            return _check_named_paths(request.provider, request.files, request.extra_roots)
        repo_root = resolve_repo_root(request.repo_root)
        # continue_run takes no extra roots: a follow-up's are all inherited.
        with _inherited_from(follow_up):
            # Relative extra roots stay relative to the caller's checkout, so
            # the overlap check refuses them for an isolated build.
            extra_roots = resolve_extra_roots(repo_root, request.extra_roots)
            # A danger run has full access whatever its roots are.
            if tool in MUTATING_TOOLS and not request.danger:
                _refuse_writable_private_base(extra_roots)
        start_commit = (
            resolve_start_commit(repo_root, request.start_point) if request.isolation == Isolation.WORKTREE else None
        )
        # Before the run directory exists: a base that names no commit leaves no run behind.
        review_scope = (
            resolve_review_scope(repo_root, request.base, request.files) if request.base is not None else None
        )
        return CheckedRequest(
            repo_root=repo_root, extra_roots=extra_roots, start_commit=start_commit, review_scope=review_scope
        )

    def _resolve(
        self,
        tool: ToolName,
        request: InvocationRequest,
        *,
        follow_up: FollowUp | None = None,
        checked: CheckedRequest | None = None,
    ) -> ResolvedInvocation:
        if checked is None:
            checked = self.check_request(tool, request, follow_up=follow_up)
        # None for a no-repo run, which no repository's files or config reach.
        repo_root = None if checked.repo_root == NO_REPO else checked.repo_root
        extra_roots = checked.extra_roots
        start_commit = checked.start_commit
        review_scope = checked.review_scope
        if repo_root is not None and tool in MUTATING_TOOLS:
            ensure_dobby_ignored(repo_root)
        # Always where lookups find them: the caller's checkout, or the no-repo runs' records.
        artifacts = no_repo_runs.create_record() if repo_root is None else create_run_artifacts(repo_root)
        isolation: WorktreeIsolation | None = None
        # Where the worker works: the caller's checkout, an isolated build's
        # worktree, or a no-repo run's empty private directory.
        work_root = no_repo_runs.work_dir(artifacts.run_dir.name) if repo_root is None else repo_root
        if repo_root is None:
            # Resolved, so the prompt, the permission rules, request.json and a
            # kept session all name the same paths, and no "~" reaches a worker
            # whose HOME is private.
            request = request.model_copy(
                update={
                    "files": [str(path) for path in checked.named_files],
                    "extra_roots": [str(path) for path in extra_roots],
                }
            )
        if start_commit is not None:
            task_id = artifacts.run_dir.name
            work_root = worktree_path(repo_root, task_id)
            isolation = WorktreeIsolation(
                caller_root=repo_root,
                worktree=work_root,
                branch=branch_name(task_id),
                start_point=request.start_point or "HEAD",
                start_commit=start_commit,
            )
        # A no-repo run's worker directory is empty and goes with its runtime: no root.
        sandbox_roots = [] if repo_root is None else [work_root]
        writable_roots = [] if repo_root is None else [work_root]
        advisory_read_only_roots: list[Path] = []
        # Each role keeps only the MCP servers TOOL_MCP_SERVERS lists; both
        # backends turn every other configured server off. Review's list is
        # empty, which also makes recursive Dobby prevention independent of
        # server names, wrapper commands, or inherited env.
        if not request.provider.runs_codex:
            configured = user_mcp_servers() if request.provider == Provider.GEMINI else claude_cli.user_mcp_servers()
            integrations = mcp_servers_for_tool(tool, configured)
            fetchaller_available = "fetchaller" in integrations
            ghidra_available = "ghidra" in integrations
        else:
            allowed = TOOL_MCP_SERVERS[tool]
            fetchaller_available = "fetchaller" in allowed and mcp_server_is_enabled("fetchaller", repo_root=repo_root)
            ghidra_available = "ghidra" in allowed and mcp_server_is_enabled("ghidra", repo_root=repo_root)

        if tool == ToolName.REVERSE_ENGINEER and request.provider.runs_codex:
            # From the user's own Codex config only: the repository's can be
            # written by a worker, and must never widen a sandbox.
            for root in reverse_engineer_default_writable_roots():
                if root not in sandbox_roots:
                    sandbox_roots.append(root)
                if root not in writable_roots:
                    writable_roots.append(root)

        for root in extra_roots:
            if tool in READ_ONLY_TOOLS:
                if repo_root is None or not root.is_relative_to(repo_root):
                    if root not in advisory_read_only_roots:
                        advisory_read_only_roots.append(root)
                    continue
                if root not in sandbox_roots:
                    sandbox_roots.append(root)
                continue
            if root not in sandbox_roots:
                sandbox_roots.append(root)
            if root not in writable_roots:
                writable_roots.append(root)

        if (
            tool == ToolName.REVIEW
            and review_uses_orchestrator(request.agents)
            and request.provider == Provider.CODEX
        ):
            # The parent only launches, waits, and emits a manifest. Reviewer
            # reasoning is configured independently in _review_agent_overrides.
            reasoning_effort = "low"
        else:
            reasoning_effort = request.reasoning_effort or default_reasoning_effort(tool, request.provider)

        return ResolvedInvocation(
            tool=tool,
            request=request,
            requested_timeout_seconds=request.timeout_seconds,
            requested_review_agents=list(request.agents) if tool == ToolName.REVIEW else [],
            repo_root=work_root,
            provider=request.provider,
            model=request.model,
            reasoning_effort=reasoning_effort,
            sandbox_roots=sandbox_roots,
            writable_roots=writable_roots,
            advisory_read_only_roots=advisory_read_only_roots,
            fetchaller_available=fetchaller_available,
            ghidra_available=ghidra_available,
            artifacts=artifacts,
            review_scope=review_scope,
            isolation=isolation,
            follow_up=follow_up,
        )

    def _persist_request(self, spec: ResolvedInvocation) -> None:
        payload = {
            "task_id": spec.artifacts.run_dir.name,
            "tool": spec.tool.value,
            # The run this one continued, for a continue_run follow-up.
            "parent_task_id": spec.parent_task_id,
            "request": {
                **spec.request.model_dump(mode="json"),
                "timeout_seconds": spec.requested_timeout_seconds,
            },
            "resolved": {
                # The caller's checkout; an isolated build's worktree is under isolation.
                "repo_root": str(spec.caller_root),
                "model": spec.model,
                "reasoning_effort": spec.reasoning_effort,
                "provider": spec.provider.value,
                "effective_timeout_seconds": spec.request.timeout_seconds,
                "requested_review_agents": [agent.value for agent in spec.requested_review_agents],
                "effective_review_agents": [agent.value for agent in selected_review_agents(spec.request.agents)],
                "sandbox_roots": [str(path) for path in spec.sandbox_roots],
                "writable_roots": [str(path) for path in spec.writable_roots],
                "advisory_read_only_roots": [str(path) for path in spec.advisory_read_only_roots],
                "fetchaller_available": spec.fetchaller_available,
                "ghidra_available": spec.ghidra_available,
                # The commits a review with base covers, before the run lists the change.
                "review_scope": (
                    spec.review_scope.model_dump(mode="json") if spec.review_scope is not None else None
                ),
                "isolation": (
                    {
                        "worktree": str(spec.isolation.worktree),
                        "branch": spec.isolation.branch,
                        "start_point": spec.isolation.start_point,
                        "start_commit": spec.isolation.start_commit,
                    }
                    if spec.isolation is not None
                    else None
                ),
            },
        }
        write_run_artifact_json(spec.artifacts, spec.artifacts.request_json, payload)


def _refuse_what_needs_a_repository(tool: ToolName, request: InvocationRequest) -> None:
    """The refusals only ``repo_root="no-repo"`` adds.

    danger, isolation and start_point need no rule of their own: every tool a
    no-repo run allows refuses them.
    """
    if tool not in READ_ONLY_TOOLS:
        raise InvocationValidationError(
            f'repo_root="{NO_REPO}" runs only plan, research, brainstorm and review, which are read-only; '
            f"{tool.value} needs a git repository."
        )
    if request.base is not None:
        raise InvocationValidationError(
            f'base needs git history, and repo_root="{NO_REPO}" has none; omit it and name what to review in files '
            "or extra_roots."
        )


def _refuse_writable_private_base(extra_roots: Sequence[Path]) -> None:
    """Refuse a writable extra root that reaches Dobby's private runtime base.

    A worker could then rewrite what Dobby reads back from there: a no-repo
    run's ``result.json``, which ``get_run`` returns as written, a kept
    session, or another run's runtime.
    """
    for root in extra_roots:
        base = paths.private_base_overlapping(root)
        if base is not None:
            raise PathResolutionError(
                f"Extra root {root} holds, or lies inside, {base}, where Dobby keeps its private runtimes, kept "
                "sessions and run records, which a worker could then rewrite; name a narrower directory."
            )


@contextmanager
def _inherited_from(follow_up: FollowUp | None) -> Iterator[None]:
    """Say of a path refused inside that a follow-up inherits it: the caller of continue_run never passed it."""
    try:
        yield
    except PathResolutionError as exc:
        if follow_up is None:
            raise
        reason = f"a path its follow-up inherits is no longer usable. Restore it, or start a new run. {exc}"
        raise PathResolutionError(retained_sessions.cannot_continue(follow_up.parent_task_id, reason)) from None


def _check_named_paths(provider: Provider, files: Sequence[str], extra_roots: Sequence[str]) -> CheckedRequest:
    """A no-repo run's files and extra roots, resolved; nothing of any repository is looked up."""
    files, extra_roots = no_repo_runs.resolve_named_paths(files, extra_roots)
    if provider == Provider.GEMINI:
        for path in (*files, *extra_roots):
            if not expressible(path):
                raise PathResolutionError(
                    f"agy permission rules cannot express a path with parentheses or a newline: {str(path)!r}. "
                    "Rename it, or use provider codex."
                )
            # Every Gemini run denies the system temp directories, which agy's
            # sandbox otherwise reads and writes, and a denial beats a grant.
            if paths.is_inside_temp(path):
                raise PathResolutionError(
                    f"A Gemini no-repo run cannot read {path}: it is in a system temp directory, and granting it "
                    "would open that whole directory to the run. Copy it elsewhere, or use provider codex."
                )
    return CheckedRequest(
        repo_root=NO_REPO,
        extra_roots=extra_roots,
        start_commit=None,
        review_scope=None,
        named_files=tuple(files),
    )


def _persist(spec: ResolvedInvocation, response: ToolResponse) -> ToolResponse:
    """Write ``response`` as the run's result.json and return it.

    A run directory that was replaced is never written into: the response
    returned instead fails the run for that reason. A result.json that
    cannot be written (a full disk, a directory a worker put there) fails
    the run too, but the caller still gets everything the response holds,
    its file changes and diffs included, and the failed response is written
    in its place where the disk allows. The run's launch warnings are added
    first, so the caller and a later get_run both see them.
    """
    response = response.model_copy(
        update={"warnings": _merge_preserving_order(response.warnings, spec.launch_warnings)}
    )
    try:
        write_run_artifact_json(
            spec.artifacts, spec.artifacts.result_json, response.model_dump(mode="json", by_alias=True)
        )
    except RunDirectoryError as exc:
        _LOGGER.warning("%s", exc)
        return with_run_failure(response, str(exc))
    except OSError as exc:
        _LOGGER.warning("Could not write %s: %s", spec.artifacts.result_json, exc)
        failed = with_run_failure(response, f"Could not write result.json: {exc}")
        with suppress(OSError):
            write_run_artifact_json(
                spec.artifacts, spec.artifacts.result_json, failed.model_dump(mode="json", by_alias=True)
            )
        return failed
    return response


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _with_worktree_removal(spec: ResolvedInvocation, response: ToolResponse, removal: WorktreeRemoval) -> ToolResponse:
    """``response`` once Dobby tried to remove the run's worktree and branch; the warning says what it could not.

    ``isolation`` names what is left, the worktree and the branch each on
    its own account.
    """
    update: dict[str, object] = {"isolation": removal_isolation_details(spec, removal)}
    if removal.issue is not None:
        update["warnings"] = _merge_preserving_order(response.warnings, [removal.issue])
    return response.model_copy(update=update)


async def _in_thread_to_completion(
    function: Callable[[], _T], *, on_cancel: Callable[[], object] | None = None
) -> _T:
    """``function()`` in a thread, which a cancel never abandons half done.

    A thread cannot be stopped, and the runtime it works in is removed as
    soon as the run unwinds. So a cancel waits for the thread to finish (each
    re-delivered cancel too), runs ``on_cancel``, and is then re-raised as
    the same object. The work is local file-system work, quick and bounded.
    """
    future = asyncio.ensure_future(asyncio.to_thread(function))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError as cancel:
        while not future.done():
            try:
                await asyncio.wait({future})
            except asyncio.CancelledError:
                pass
        # Retrieved, so asyncio never logs it: the cancel is what the caller sees.
        with suppress(asyncio.CancelledError):
            future.exception()
        if on_cancel is not None:
            on_cancel()
        raise cancel


async def _post_run_snapshot(
    spec: ResolvedInvocation,
    deadline: float,
    write_roots: WriteRoots,
    *,
    include_head: bool,
    use_metadata: bool,
) -> RepoSnapshot | None:
    """The repository after the run; None when even the minimum post-run budget ran out.

    Verification gets at least the minimum budget even when the run used up
    its own deadline, since a timed-out run's changes still need checking.
    Its protected paths cover the same roots as the baseline's.
    """
    try:
        return await _capture_repo_snapshot_with_deadline(
            spec.repo_root,
            max(deadline, time.monotonic() + _POST_RUN_SNAPSHOT_MIN_BUDGET_SECONDS),
            include_head=include_head,
            use_metadata_fingerprints=use_metadata,
            protected_roots=write_roots.roots,
            temp_roots=write_roots.temp_roots,
        )
    except asyncio.TimeoutError:
        return None


class _ProcessIoReport:
    """What draining a worker's output pipes revealed, for the response."""

    def __init__(self) -> None:
        # True when stdout/stderr stayed open past the bounded drain after
        # Dobby killed the worker's process group: some descendant left the
        # group (for example with setsid) and still held them.
        self.pipes_held_after_group_kill = False
        # Failures of the stdin/stdout/stderr copy tasks, e.g. a disk-full
        # OSError writing stdout.log. A dead pump stops reading its pipe, so
        # without this the run would only look like a stall.
        self.pump_errors: list[str] = []
        # What Dobby did about the processes that left the group, or None when it found none.
        self.leftovers: str | None = None

    def warnings(self, worker: str) -> list[str]:
        """Response warnings describing what the drain revealed."""
        warnings = [
            f"Dobby stopped copying the worker's {failure}; its logs and results may be incomplete."
            for failure in self.pump_errors
        ]
        if self.leftovers is not None:
            warnings.append(self.leftovers)
        elif self.pipes_held_after_group_kill:
            warnings.append(
                f"{worker}'s output pipes were still held open after Dobby killed its process group: a "
                "descendant process left the group (for example with setsid) and may still be running."
            )
        return warnings


class _StreamActivityTracker:
    def __init__(self) -> None:
        self.last_activity = time.monotonic()

    def bump(self) -> None:
        self.last_activity = time.monotonic()


EventSink = Callable[[dict, int], Awaitable[None]]


class _EventEmitter:
    """Map worker stdout chunks to ACP-shaped events and record every one.

    ``feed_sync`` parses complete JSONL events from each chunk, maps them, and
    appends them to ``events.jsonl`` synchronously, so that file is the full
    durable history whatever happens to live delivery. With
    ``live_queue_maxsize`` set it also queues each ``(event, count)`` pair for
    the live-notification task; when that bounded queue is full the
    notification is dropped, never the ``events.jsonl`` line.
    """

    def __init__(
        self,
        events_jsonl: Path | BinaryIO,
        chunk_mapper=None,
        *,
        live_queue_maxsize: int | None = None,
    ) -> None:
        self._map_chunk = chunk_mapper or map_codex_chunk
        self.events_jsonl = events_jsonl
        self._carryover = b""
        self._handle: BinaryIO | None = None
        self._count = 0
        self.live_closed = False
        self.live_queue: asyncio.Queue[tuple[dict, int] | None] | None = (
            asyncio.Queue(maxsize=live_queue_maxsize) if live_queue_maxsize is not None else None
        )

    def __enter__(self) -> "_EventEmitter":
        self._handle = _open_log(self.events_jsonl)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is not None:
            try:
                self._handle.flush()
            except OSError:
                pass
            self._handle.close()
            self._handle = None

    def reset_carryover(self) -> None:
        """Forget any partial line, after a chunk could not be mapped."""
        self._carryover = b""

    def feed_sync(self, chunk: bytes) -> list[dict]:
        """Map, record, and (when live) queue the events in ``chunk``; return them."""
        events, self._carryover = self._map_chunk(chunk, carryover=self._carryover)
        for event in events:
            self._count += 1
            line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
            if self._handle is not None:
                try:
                    self._handle.write(line)
                    self._handle.flush()
                except OSError:
                    # If the log file is gone we keep the in-memory pipeline
                    # going; the durable artifact is best-effort too.
                    pass
            if self.live_queue is not None and not self.live_closed:
                with suppress(asyncio.QueueFull):
                    # A client this far behind misses the notification; the
                    # event is already in events.jsonl.
                    self.live_queue.put_nowait((event, self._count))
        return events

    def close_live(self) -> None:
        """End live delivery once the queued events are delivered.

        The sentinel may not fit a full queue; the consumer then stops when it
        finds the queue empty with ``live_closed`` set.
        """
        self.live_closed = True
        if self.live_queue is not None:
            with suppress(asyncio.QueueFull):
                self.live_queue.put_nowait(None)


async def _exited_with_pipes_at_eof(
    process,  # type: ignore[no-untyped-def]
    pipe_tasks: tuple[asyncio.Task, ...],
) -> int:
    """The worker's exit status, once it has exited and ``pipe_tasks`` have read its pipes to EOF.

    ``Process.wait()`` alone does not say the pipes closed: on Python 3.12 it
    returns only once they have, but since CPython gh-119710 (in 3.13.16 and
    3.14.8, not in 3.13.13 or 3.14.4) it returns as soon as the process
    exits, while a descendant may still hold them. The pumps that read the
    pipes finish only at EOF, whichever Python runs. Waiting on them never
    cancels them; they belong to the caller.
    """
    returncode = await process.wait()
    if pipe_tasks:
        await asyncio.wait(pipe_tasks)
    return returncode


async def _wait_for_process(
    process,  # type: ignore[no-untyped-def]
    timeout: float,
    *,
    kill_process_group: bool,
    pipe_tasks: tuple[asyncio.Task, ...],
) -> bool:
    """Wait for the worker; return True when the wait was abandoned with a pipe still open.

    ``False`` means the worker exited and ``pipe_tasks``, the pumps reading
    its stdout and stderr, reached EOF, so draining them cannot hang.
    ``True`` means a descendant still held a pipe after the worker exited:
    after Dobby killed the session's process group, or, for a worker not
    started in its own session, once a brief grace had passed.
    """
    deadline = time.monotonic() + timeout
    wait_task = asyncio.create_task(_exited_with_pipes_at_eof(process, pipe_tasks))
    try:
        while not wait_task.done():
            if getattr(process, "returncode", None) is not None:
                # The direct child exited, but a descendant still holds
                # stdout or stderr open. Allow a brief grace period, then
                # kill the session's process group. Without one, nothing
                # Dobby can do will close the pipe.
                remaining = max(0.0, deadline - time.monotonic())
                grace = min(_ORPHANED_GROUP_GRACE_SECONDS, remaining)
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(wait_task), timeout=grace)
                if not wait_task.done() and kill_process_group:
                    _kill_process_group(process)
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(
                            asyncio.shield(wait_task),
                            timeout=_POST_TIMEOUT_IO_DRAIN_SECONDS,
                        )
                return not wait_task.done()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            step = min(_CHILD_EXIT_POLL_INTERVAL_SECONDS, remaining)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(wait_task), timeout=step)
        wait_task.result()
        return False
    finally:
        if not wait_task.done():
            wait_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await wait_task


async def _execute_process_with_streaming_logs(
    process,
    stdin_payload: bytes,
    stdout_log: Path,
    stderr_log: Path,
    timeout: float,
    stall_threshold_seconds: float | None = None,
    *,
    events_jsonl: Path | None = None,
    created_logs: tuple[BinaryIO, BinaryIO, BinaryIO] | None = None,
    event_sink: EventSink | None = None,
    chunk_mapper=None,
    kill_process_group: bool,
    stop_grace_seconds: float = _POST_TIMEOUT_TERMINATE_GRACE_SECONDS,
    io_report: _ProcessIoReport | None = None,
) -> tuple[int | None, bool, bool]:
    """Stream a started worker's output into its logs; ``(exit_code, timeout_hit, stall_hit)``.

    ``created_logs`` are the stdout, stderr and events logs a run creates
    through its run directory before its worker starts, and are written in
    place of the paths. Without them the paths are created here.
    """
    run_deadline = time.monotonic() + timeout
    timeout_flag: list[bool] = [False]
    stall_flag: list[bool] = [False]
    tracker = _StreamActivityTracker()
    emitter = (
        _EventEmitter(
            created_logs[2] if created_logs is not None else events_jsonl,
            chunk_mapper,
            live_queue_maxsize=_EVENT_SINK_QUEUE_MAXSIZE if event_sink is not None else None,
        )
        if events_jsonl is not None
        else None
    )
    with ExitStack() as logs:
        stdout_handle = _open_log(created_logs[0] if created_logs is not None else stdout_log)
        logs.callback(_close_log, stdout_handle)
        stderr_handle = _open_log(created_logs[1] if created_logs is not None else stderr_log)
        logs.callback(_close_log, stderr_handle)
        if emitter is not None:
            emitter.__enter__()
        # The stdout pump maps events and writes events.jsonl itself, then
        # queues live notifications for this task, so a slow event sink never
        # stops it reading: asyncio pauses a pipe whose reader falls behind,
        # and a paused pipe never reaches EOF.
        sink_task: asyncio.Task | None = None
        sink_drained = False
        if emitter is not None and event_sink is not None:
            sink_task = asyncio.create_task(_deliver_live_events(emitter, event_sink))
        try:
            stdin_task = asyncio.create_task(_write_process_stdin(process.stdin, stdin_payload))
            stdout_task = asyncio.create_task(
                _pump_process_stream(process.stdout, stdout_handle, tracker, emitter)
            )
            stderr_task = asyncio.create_task(_pump_process_stream(process.stderr, stderr_handle, tracker))
            stall_task = asyncio.create_task(
                _monitor_process_stall(
                    process,
                    tracker,
                    stall_threshold_seconds,
                    stall_flag,
                    timeout_flag=timeout_flag,
                    kill_process_group=kill_process_group,
                )
            )
            cleanup_timeout: float | None = None
            # Only a wait that completed proves the pipes reached EOF; one
            # that raised must not leave the drain below unbounded.
            wait_abandoned = True
            try:
                wait_abandoned = await _wait_for_process(
                    process,
                    timeout,
                    kill_process_group=kill_process_group,
                    pipe_tasks=(stdout_task, stderr_task),
                )
            except asyncio.TimeoutError:
                cleanup_timeout = _POST_TIMEOUT_IO_DRAIN_SECONDS
                if stall_flag[0]:
                    # The stall fired first and owns the run's ending: let its
                    # kill escalation finish rather than restart it with a
                    # fresh grace. asyncio.wait, not ``await stall_task``: a
                    # caller's cancel would be forwarded into the monitor,
                    # which ends normally on CancelledError and so would
                    # swallow it. Here the cancel propagates (the same object)
                    # and the finally below reaps the process, shielded.
                    await asyncio.wait({stall_task})
                else:
                    # Record the timeout and stop the stall monitor before the
                    # (possibly slow) kill escalation, or a stall noticed
                    # during it would be reported instead of the timeout.
                    timeout_flag[0] = True
                    stall_task.cancel()
                    await _terminate_process(
                        process,
                        timeout=stop_grace_seconds,
                        kill_process_group=kill_process_group,
                    )
            except asyncio.CancelledError:
                cleanup_timeout = _POST_TIMEOUT_IO_DRAIN_SECONDS
                raise
            finally:
                stall_task.cancel()
                # Reap the child (and its session group when started in one)
                # before draining and closing its pipes. Shielded so the kill
                # escalation survives a level-triggered cancel scope; a cancel
                # it caught is re-raised only after the bounded drains below.
                pending_cancel: asyncio.CancelledError | None = None
                if getattr(process, "returncode", None) is None or kill_process_group:
                    try:
                        await _shielded_terminate_process(
                            process,
                            timeout=stop_grace_seconds,
                            kill_process_group=kill_process_group,
                        )
                    except asyncio.CancelledError as exc:
                        # Only reachable while the run is already unwinding
                        # (a cancelled or failed wait); finish the drains,
                        # bounded, so no pump outlives its log file.
                        pending_cancel = exc
                        cleanup_timeout = _POST_TIMEOUT_IO_DRAIN_SECONDS
                if (stall_flag[0] or wait_abandoned) and cleanup_timeout is None:
                    # Once the session group is dead, anything still holding
                    # the pipes left the group (setsid) and will not be
                    # killed by us, so an unbounded drain could wait forever.
                    # A wait that completed saw the pipes reach EOF, so its
                    # drain stays unbounded however slow the event sink is.
                    cleanup_timeout = _POST_TIMEOUT_IO_DRAIN_SECONDS
                io_tasks = [stdin_task, stdout_task, stderr_task, stall_task]
                try:
                    drained = await _gather_process_io_tasks(io_tasks, timeout=cleanup_timeout)
                except asyncio.CancelledError:
                    # A re-delivered (level-triggered) cancel cut the drain
                    # short: close our pipe ends, as after any abandoned
                    # drain. The cancelled gather already waited for every
                    # pump to finish, so the log files close after them.
                    _close_process_pipes(process)
                    raise
                if not drained:
                    _close_process_pipes(process)
                    if kill_process_group and io_report is not None:
                        io_report.pipes_held_after_group_kill = True
                if io_report is not None:
                    io_report.pump_errors.extend(
                        _process_io_failures(
                            {"stdin": stdin_task, "stdout": stdout_task, "stderr": stderr_task}
                        )
                    )
                if sink_task is not None:
                    # Every event is already in events.jsonl; this only bounds
                    # live delivery. A clean exit may use what remains of the
                    # run's deadline (a wedged progress client must not hold
                    # the run past timeout_seconds); any other ending
                    # (timeout, stall, cancel, abandoned wait) gets the short
                    # post-timeout drain.
                    sink_drained = True
                    await _drain_event_sink(sink_task, _live_delivery_timeout(cleanup_timeout, run_deadline))
                if pending_cancel is not None:
                    raise pending_cancel
        finally:
            try:
                if sink_task is not None and not sink_drained:
                    # A cancelled unwind that never reached the drain above:
                    # cancel the sink and wait (bounded, through re-delivered
                    # cancels) for it to end before events.jsonl closes. After
                    # that drain the sink is finished or already abandoned.
                    await _drain_event_sink(sink_task, 0.0)
            finally:
                # The drain re-raises a re-delivered cancel; close regardless.
                if emitter is not None:
                    emitter.__exit__(None, None, None)
    return process.returncode, timeout_flag[0], stall_flag[0]


async def _monitor_process_stall(
    process,  # type: ignore[no-untyped-def]
    tracker: _StreamActivityTracker,
    threshold_seconds: float | None,
    stall_flag: list[bool],
    *,
    timeout_flag: list[bool],
    kill_process_group: bool,
) -> None:
    """Kill the worker once its output has been silent for ``threshold_seconds``; None never does."""
    if threshold_seconds is None:
        return
    try:
        while True:
            await asyncio.sleep(_STALL_CHECK_INTERVAL_SECONDS)
            if getattr(process, "returncode", None) is not None or timeout_flag[0]:
                # A recorded timeout owns the run's ending; it is never a stall.
                return
            idle = time.monotonic() - tracker.last_activity
            if idle >= threshold_seconds:
                stall_flag[0] = True
                await _terminate_process(
                    process,
                    timeout=_POST_TIMEOUT_TERMINATE_GRACE_SECONDS,
                    kill_process_group=kill_process_group,
                )
                return
    except asyncio.CancelledError:
        return


async def _gather_process_io_tasks(tasks: list[asyncio.Task], timeout: float | None) -> bool:
    """Wait for the I/O tasks; return False when they had to be cancelled."""
    if timeout is None:
        await asyncio.gather(*tasks, return_exceptions=True)
        return True
    try:
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        for task in tasks:
            task.cancel()
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=0.1,
            )
        return False
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        raise
    return True


def _process_io_failures(tasks: dict[str, asyncio.Task]) -> list[str]:
    """Describe each finished I/O task that raised, for the response."""
    failures: list[str] = []
    for name, task in tasks.items():
        if not task.done() or task.cancelled():
            continue
        exc = task.exception()
        if exc is not None:
            failures.append(f"{name} ({type(exc).__name__}: {exc})")
    return failures


def _close_process_pipes(process) -> None:  # type: ignore[no-untyped-def]
    """Close our ends of a worker's pipes after an abandoned drain.

    asyncio's ``Process`` exposes no public close, and leaving the pipe
    transports open keeps reading (and buffering) whatever an escaped
    descendant writes until the transport is garbage collected. Closing the
    subprocess transport closes every pipe end we hold (and kills the direct
    child should it somehow still be alive).
    """
    transport = getattr(process, "_transport", None)
    close = getattr(transport, "close", None)
    if callable(close):
        with suppress(Exception):
            close()


async def _write_process_stdin(stdin, payload: bytes) -> None:  # type: ignore[no-untyped-def]
    if stdin is None:
        return
    try:
        stdin.write(payload)
        await stdin.drain()
        stdin.close()
        wait_closed = getattr(stdin, "wait_closed", None)
        if callable(wait_closed):
            await wait_closed()
    except (BrokenPipeError, ConnectionResetError):
        return


async def _pump_process_stream(
    stream,  # type: ignore[no-untyped-def]
    handle: BinaryIO,
    tracker: _StreamActivityTracker | None = None,
    emitter: _EventEmitter | None = None,
) -> None:
    """Copy a pipe to its log as fast as it delivers, never awaiting a consumer.

    With an ``emitter``, each chunk is also mapped and written to
    ``events.jsonl`` synchronously, and live delivery is closed however the
    pump ends. A mapper failure skips that chunk's events, never the log copy.
    A log write failure stops the copy but not the reading: the pipe is
    drained to EOF and the failure is raised then.
    """
    write_failure: OSError | None = None
    try:
        if stream is None:
            return
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                break
            if write_failure is None:
                # A failed log write (a full disk) must not stop the pipe
                # being read: an unread pipe blocks the worker until timeout.
                # Copying stops at the first failure; reading and mapping go on.
                try:
                    handle.write(chunk)
                    handle.flush()
                except OSError as exc:
                    write_failure = exc
            if tracker is not None:
                tracker.bump()
            if emitter is not None:
                _feed_emitter(emitter, chunk)
    finally:
        if emitter is not None:
            emitter.close_live()
    if write_failure is not None:
        # Raised only at EOF, so the drain is complete and the failure
        # surfaces as a pump error warning.
        raise write_failure


def _feed_emitter(emitter: _EventEmitter, chunk: bytes) -> None:
    """Map ``chunk``; a mapper failure drops only that chunk's events.

    The partial line carried into the failed chunk is discarded with it, so
    later chunks are mapped from a clean line boundary.
    """
    try:
        emitter.feed_sync(chunk)
    except Exception:
        emitter.reset_carryover()


def _live_delivery_timeout(cleanup_timeout: float | None, run_deadline: float) -> float:
    """Bound live event delivery after the worker's I/O has ended.

    A clean exit (``cleanup_timeout`` is None) may use what remains of the
    run's deadline, so a wedged progress client cannot hold the run past
    ``timeout_seconds``; any other ending gets ``cleanup_timeout``. The short
    post-timeout drain is the floor either way.
    """
    if cleanup_timeout is None:
        return max(run_deadline - time.monotonic(), _POST_TIMEOUT_IO_DRAIN_SECONDS)
    return cleanup_timeout


async def _deliver_live_events(emitter: _EventEmitter, sink: EventSink) -> None:
    """Forward queued events to the live sink, in order, until delivery closes.

    Never touches ``events.jsonl``. Sink errors (e.g. a disconnected client)
    are swallowed: live progress is best-effort and must not break the run.
    """
    queue = emitter.live_queue
    if queue is None:
        return
    while not (emitter.live_closed and queue.empty()):
        item = await queue.get()
        if item is None:
            return
        event, count = item
        try:
            await sink(event, count)
        except Exception:
            pass


async def _drain_event_sink(sink_task: asyncio.Task, timeout: float) -> None:
    """Let the live-event task finish within ``timeout``, then cancel it.

    Every wait is bounded: a task that ignores its cancellation is abandoned
    after ``_POST_TIMEOUT_IO_DRAIN_SECONDS``. Re-delivered (level-triggered)
    cancels never cut the wait short; they cancel the task, the wait goes on,
    and the first caught cancellation is re-raised, as the same object, once
    it ends: anyio recognises its own cancel scope's cancellation by the
    message it was delivered with, so a fresh bare ``CancelledError`` would
    escape ``move_on_after`` and the MCP request scope. Any failure of the task is retrieved so asyncio does not
    log it, and never aborts the run.
    """
    deadline = time.monotonic() + timeout
    sink_cancelled = False
    caller_cancel: asyncio.CancelledError | None = None
    while not sink_task.done():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if sink_cancelled:
                break
            sink_task.cancel()
            sink_cancelled = True
            deadline = time.monotonic() + _POST_TIMEOUT_IO_DRAIN_SECONDS
            continue
        try:
            # asyncio.wait never cancels the task it waits on.
            await asyncio.wait({sink_task}, timeout=remaining)
        except asyncio.CancelledError as exc:
            if caller_cancel is None:
                caller_cancel = exc
            if not sink_cancelled:
                sink_task.cancel()
                sink_cancelled = True
                deadline = time.monotonic() + _POST_TIMEOUT_IO_DRAIN_SECONDS
    if sink_task.done() and not sink_task.cancelled():
        sink_task.exception()
    if caller_cancel is not None:
        raise caller_cancel


def _open_log(path: Path | BinaryIO) -> BinaryIO:
    """Create a worker log, which must not exist yet; a log already created is used as it is.

    The run directory is new for every run, so anything already at ``path``
    was put there by a worker that can write the repository: a FIFO, whose
    open would block the server, or a link to a file elsewhere, which Dobby
    would overwrite. Neither is opened. A run's own logs are created before
    its worker starts, through the run directory (``paths.create_run_log``).
    """
    if not isinstance(path, Path):
        return path
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except FileExistsError:
        raise RunnerError(f"{path} already existed before Dobby created it; Dobby did not open it.") from None
    return os.fdopen(fd, "wb")


def _create_run_logs(artifacts: RunArtifacts) -> tuple[BinaryIO, BinaryIO, BinaryIO]:
    """A run's stdout, stderr and events logs, created through its run directory; all or none."""
    created: list[BinaryIO] = []
    try:
        for path in (artifacts.stdout_log, artifacts.stderr_log, artifacts.events_jsonl):
            created.append(create_run_log(artifacts, path))
    except BaseException:
        for handle in created:
            _close_log(handle)
        raise
    stdout_log, stderr_log, events_log = created
    return stdout_log, stderr_log, events_log


def _close_log(handle: BinaryIO) -> None:
    """Close a worker log; a failure here only repeats a write failure the pump already reported."""
    with suppress(OSError):
        handle.close()


def _result_is_final(artifacts: RunArtifacts) -> bool:
    """Whether ``result.json`` holds a final result (not the placeholder, missing, or unreadable)."""
    read = read_run_artifact(artifacts, artifacts.result_json, max_bytes=RESULT_MAX_BYTES)
    if read.data is None:
        return False
    try:
        result = ToolResponse.model_validate_json(read.data)
    except ValueError:
        return False
    return result.result_state == ResultArtifactState.FINAL


def _read_worker_logs(artifacts: RunArtifacts) -> tuple[str, str, list[str]]:
    """(stdout, stderr, why either was not read whole) after the worker ran.

    The worker could have replaced either log: anything but a regular file in
    the run directory Dobby created reads as empty, and a log over the cap
    keeps only its end.
    """
    texts: list[str] = []
    issues: list[str] = []
    for path in (artifacts.stdout_log, artifacts.stderr_log):
        read = read_run_artifact(artifacts, path, max_bytes=LOG_MAX_BYTES, keep_tail=True)
        if read.issue is not None and read.issue not in issues:
            issues.append(read.issue)
        texts.append(read.data.decode("utf-8", errors="replace") if read.data is not None else "")
    return texts[0], texts[1], issues
