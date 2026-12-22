from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from dobby_subagent_mcp import ownership, paths, retained_sessions
from dobby_subagent_mcp.finalize import blocked_response
from dobby_subagent_mcp.models import (
    NO_REPO,
    NO_REPO_RECORD_TTL_SECONDS,
    AsyncRunHandle,
    AsyncRunState,
    Provider,
    RepoRef,
    ResolvedInvocation,
    ResultArtifactState,
    ReverseEngineerDetails,
    RunArtifacts,
    RunListResponse,
    RunLookupResponse,
    RunStatus,
    RunSummary,
    StopReason,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.paths import (
    MESSAGE_MAX_BYTES,
    RESULT_MAX_BYTES,
    PathResolutionError,
    read_run_artifact,
    run_artifacts_for_task,
    run_artifacts_in,
    runs_root_for_repo,
)
from dobby_subagent_mcp.runner import ActiveRun, DobbyRunner, _persist


WaitRunSink = Callable[[dict, int, str], Awaitable[None]]
CANCEL_RUN_REASON = "Cancelled by cancel_run."
# How long cancel_run lets the run's own cancel path finish (its worker is
# already killed or asked to exit) before it writes the result and removes the runtime itself.
_CANCEL_RUN_WAIT_SECONDS = 5.0


@dataclass
class BackgroundRunEntry:
    spec: ResolvedInvocation
    task: asyncio.Task[ToolResponse]
    subscribers: list["asyncio.Queue"] = field(default_factory=list)


class BackgroundRunManager:
    def __init__(self, runner: DobbyRunner):
        self._runner = runner
        self._entries: dict[tuple[object, str], BackgroundRunEntry] = {}

    def start(self, spec: ResolvedInvocation) -> AsyncRunHandle:
        self._prune_finished_entries()
        task_id = spec.artifacts.run_dir.name
        # The caller's checkout, which every lookup names, even for an
        # isolated build whose worker runs in a worktree.
        key = self._key(spec.caller_root, task_id)

        # Sink resolves the entry from the manager registry at call time,
        # avoiding the chicken-and-egg between entry, task, and sink. The
        # task can't run before the synchronous code below registers the
        # entry under ``key``, so the lookup is always populated when the
        # sink fires.
        async def broadcast_sink(event: dict, count: int) -> None:
            entry = self._entries.get(key)
            if entry is None:
                return
            for queue in list(entry.subscribers):
                try:
                    queue.put_nowait((event, count))
                except asyncio.QueueFull:
                    # Drop on full queue rather than blocking the run; the
                    # subscriber can fall back to events.jsonl for the missed
                    # events.
                    pass

        task = asyncio.create_task(
            self._run_in_background(spec, event_sink=broadcast_sink),
            name=f"dobby:{spec.tool.value}:{task_id}",
        )
        entry = BackgroundRunEntry(spec=spec, task=task)
        self._entries[key] = entry
        task.add_done_callback(lambda _t, _e=entry: self._notify_subscribers_done(_e))
        started = (
            f"Started follow-up {spec.tool.value} run {task_id} continuing {spec.parent_task_id}. "
            if spec.parent_task_id is not None
            else f"Started background {spec.tool.value} run {task_id}. "
        )
        return AsyncRunHandle(
            task_id=task_id,
            tool=spec.tool,
            state=AsyncRunState.RUNNING,
            summary=(
                f"{started}"
                f"Call wait_run(task_id='{task_id}') to block until it finishes, or "
                f"get_run(task_id='{task_id}') for a non-blocking peek. This run is "
                "managed only by the dobby wait_run/get_run/list_runs tools."
            ),
            repo_root=str(spec.caller_root),
            artifact_paths=spec.artifacts.as_public_dict(),
            provider=spec.provider,
            model=spec.model,
            reasoning_effort=spec.reasoning_effort,
            parent_task_id=spec.parent_task_id,
        )

    def is_running(self, repo_root: RepoRef, task_id: str) -> bool:
        """Whether ``task_id`` is a background run of this server that has not finished."""
        entry = self._entries.get(self._key(repo_root, task_id))
        return entry is not None and not entry.task.done()

    def get(self, repo_root: RepoRef, task_id: str) -> RunLookupResponse:
        key = self._key(repo_root, task_id)
        entry = self._entries.get(key)
        if entry is not None:
            if not entry.task.done():
                return RunLookupResponse(
                    task_id=task_id,
                    state=AsyncRunState.RUNNING,
                    summary=(
                        f"{entry.spec.tool.value} run {task_id} is still running. "
                        f"Call wait_run(task_id='{task_id}') to block until it finishes, or "
                        "get_run again later for another non-blocking check."
                    ),
                    repo_root=str(repo_root),
                    provider=entry.spec.provider,
                    tool=entry.spec.tool,
                    artifact_paths=entry.spec.artifacts.as_public_dict(),
                    parent_task_id=entry.spec.parent_task_id,
                )
            with suppress(asyncio.CancelledError):
                return self._lookup_from_result(
                    repo_root, entry.spec.tool, entry.task.result(), artifacts=entry.spec.artifacts
                )

        return self._lookup_from_artifacts(repo_root, task_id)

    async def wait(
        self,
        repo_root: RepoRef,
        task_id: str | None,
        task_ids: list[str] | None,
        timeout_seconds: float,
        *,
        event_sink: WaitRunSink | None = None,
    ) -> RunLookupResponse:
        if task_id is not None and task_ids is not None:
            raise ValueError("Pass either task_id or task_ids, not both.")
        if task_ids is not None and len(task_ids) == 0:
            raise ValueError("task_ids must be non-empty; omit the param to wait on all live runs.")

        if task_id is not None:
            ids: list[str] = [task_id]
        elif task_ids is not None:
            seen: set[str] = set()
            ids = []
            for tid in task_ids:
                if tid not in seen:
                    seen.add(tid)
                    ids.append(tid)
        else:
            ids = self._live_task_ids_for_repo(repo_root)
            if not ids:
                where = "among this user's no-repo runs" if repo_root == NO_REPO else "for this repo"
                return RunLookupResponse(
                    task_id="",
                    state=AsyncRunState.NOT_FOUND,
                    summary=(
                        f"No live background runs found {where}. After a server "
                        "restart, runs survive only as artifacts, not live tasks — call "
                        "list_runs to see recent runs and get_run(task_id=...) to fetch "
                        "one by id."
                    ),
                    repo_root=str(repo_root),
                )

        if len(ids) == 1:
            return await self._wait_single(repo_root, ids[0], timeout_seconds, event_sink=event_sink)
        return await self._wait_multi(repo_root, ids, timeout_seconds, event_sink=event_sink)

    async def _wait_single(
        self,
        repo_root: RepoRef,
        task_id: str,
        timeout_seconds: float,
        *,
        event_sink: WaitRunSink | None = None,
    ) -> RunLookupResponse:
        entry = self._entries.get(self._key(repo_root, task_id))
        if entry is None:
            return self._lookup_from_artifacts(repo_root, task_id)

        forward_task: asyncio.Task | None = None
        subscriber_queue: asyncio.Queue | None = None
        if event_sink is not None and not entry.task.done():
            subscriber_queue = asyncio.Queue(maxsize=1024)
            entry.subscribers.append(subscriber_queue)
            forward_task = asyncio.create_task(
                _forward_events_until_done(subscriber_queue, event_sink, task_id),
                name=f"dobby-wait-forward:{task_id}",
            )

        try:
            if not entry.task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(entry.task), timeout=timeout_seconds)
                except asyncio.TimeoutError:
                    return RunLookupResponse(
                        task_id=task_id,
                        state=AsyncRunState.RUNNING,
                        summary=(
                            f"{entry.spec.tool.value} run is still active after waiting "
                            f"{timeout_seconds:.0f}s. Keep calling wait_run with the same task_id "
                            "until state is finished (the background task is shielded, so nothing "
                            "is lost by re-calling)."
                        ),
                        repo_root=str(repo_root),
                        provider=entry.spec.provider,
                        tool=entry.spec.tool,
                        artifact_paths=entry.spec.artifacts.as_public_dict(),
                        pending_task_ids=[task_id],
                        parent_task_id=entry.spec.parent_task_id,
                    )

            with suppress(asyncio.CancelledError):
                return self._lookup_from_result(
                    repo_root, entry.spec.tool, entry.task.result(), artifacts=entry.spec.artifacts
                )
            return self._lookup_from_artifacts(repo_root, task_id)
        finally:
            if subscriber_queue is not None and subscriber_queue in entry.subscribers:
                entry.subscribers.remove(subscriber_queue)
                with suppress(asyncio.QueueFull):
                    subscriber_queue.put_nowait(None)
            if forward_task is not None and not forward_task.done():
                forward_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await forward_task

    async def _wait_multi(
        self,
        repo_root: RepoRef,
        task_ids: list[str],
        timeout_seconds: float,
        *,
        event_sink: WaitRunSink | None = None,
    ) -> RunLookupResponse:
        still_running: dict[str, BackgroundRunEntry] = {}
        for tid in task_ids:
            entry = self._entries.get(self._key(repo_root, tid))
            if entry is None:
                continue
            if entry.task.done():
                with suppress(asyncio.CancelledError):
                    lookup = self._lookup_from_result(
                        repo_root, entry.spec.tool, entry.task.result(), artifacts=entry.spec.artifacts
                    )
                    return lookup.model_copy(
                        update={"pending_task_ids": [t for t in task_ids if t != tid]}
                    )
            else:
                still_running[tid] = entry

        for tid in task_ids:
            if tid in still_running:
                continue
            artifact_lookup = self._lookup_from_artifacts(repo_root, tid)
            if artifact_lookup.state == AsyncRunState.FINISHED:
                return artifact_lookup.model_copy(
                    update={"pending_task_ids": [t for t in task_ids if t != tid]}
                )

        if not still_running:
            tid = task_ids[0]
            return self._lookup_from_artifacts(repo_root, tid).model_copy(
                update={"pending_task_ids": [t for t in task_ids if t != tid]}
            )

        forward_tasks: list[asyncio.Task] = []
        subscriber_queues: list[tuple[BackgroundRunEntry, asyncio.Queue]] = []
        if event_sink is not None:
            for tid, run_entry in still_running.items():
                queue: asyncio.Queue = asyncio.Queue(maxsize=1024)
                run_entry.subscribers.append(queue)
                subscriber_queues.append((run_entry, queue))
                forward_tasks.append(
                    asyncio.create_task(
                        _forward_events_until_done(queue, event_sink, tid),
                        name=f"dobby-wait-forward:{tid}",
                    )
                )

        shielded = {asyncio.shield(entry.task): tid for tid, entry in still_running.items()}
        try:
            done, _ = await asyncio.wait(
                shielded.keys(),
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for fut in shielded:
                if not fut.done():
                    fut.cancel()
            for run_entry, queue in subscriber_queues:
                if queue in run_entry.subscribers:
                    run_entry.subscribers.remove(queue)
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(None)
            for forward_task in forward_tasks:
                if not forward_task.done():
                    forward_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await forward_task

        if done:
            winning_future = next(iter(done))
            winning_id = shielded[winning_future]
            entry = still_running[winning_id]
            with suppress(asyncio.CancelledError):
                lookup = self._lookup_from_result(
                    repo_root, entry.spec.tool, entry.task.result(), artifacts=entry.spec.artifacts
                )
                return lookup.model_copy(
                    update={"pending_task_ids": [t for t in task_ids if t != winning_id]}
                )
            return self._lookup_from_artifacts(repo_root, winning_id).model_copy(
                update={"pending_task_ids": [t for t in task_ids if t != winning_id]}
            )

        primary = next(iter(still_running))
        primary_entry = still_running[primary]
        return RunLookupResponse(
            task_id=primary,
            state=AsyncRunState.RUNNING,
            summary=(
                f"{len(still_running)} of {len(task_ids)} runs still active after waiting "
                f"{timeout_seconds:.0f}s. Keep calling wait_run with "
                "task_ids=pending_task_ids until one finishes (background tasks are shielded, "
                "so nothing is lost by re-calling). Or use get_run per id for a non-blocking peek."
            ),
            repo_root=str(repo_root),
            provider=primary_entry.spec.provider,
            tool=primary_entry.spec.tool,
            artifact_paths=primary_entry.spec.artifacts.as_public_dict(),
            pending_task_ids=list(still_running.keys()),
            parent_task_id=primary_entry.spec.parent_task_id,
        )

    async def cancel(self, repo_root: RepoRef, task_id: str) -> RunLookupResponse:
        """Stop a background run this server started, and return it as get_run would.

        The worker group is SIGKILLed at once, or asked to exit first when
        the worker has a stop grace. The run's task is cancelled and given a
        bounded, uncancellable wait to write its final cancelled result and
        remove its private runtime; whatever it did not finish is then done
        here. Unknown and finished runs are a no-op with a warning.
        """
        entry = self._entries.get(self._key(repo_root, task_id))
        if entry is None or entry.task.done():
            lookup = self.get(repo_root, task_id)
            note = (
                f"cancel_run: run {task_id} had already finished; nothing was cancelled."
                if entry is not None
                else f"cancel_run: run {task_id} is not a live background run of this server; nothing was cancelled."
            )
            return lookup.model_copy(update={"warnings": [*lookup.warnings, note]})
        run = self._runner.stop_run(task_id, CANCEL_RUN_REASON) or ActiveRun(
            spec=entry.spec, task=entry.task, stop_reason=CANCEL_RUN_REASON
        )
        entry.task.cancel()
        caller_cancel: asyncio.CancelledError | None = None
        try:
            await _wait_uncancelled(entry.task, _CANCEL_RUN_WAIT_SECONDS)
        except asyncio.CancelledError as exc:
            caller_cancel = exc
        # Synchronous, so a cancelled cancel_run still leaves the run clean.
        self._runner.finalize_stopped_run(run, CANCEL_RUN_REASON)
        if caller_cancel is not None:
            raise caller_cancel
        # The final result is on disk now, even if the task is still unwinding.
        return self._lookup_from_artifacts(repo_root, task_id)

    def pending_runs(self) -> list[ActiveRun]:
        """Every background run whose task has not finished, for shutdown.

        Includes a run whose task has not started yet and so is not in the
        runner's registry.
        """
        return [
            ActiveRun(spec=entry.spec, task=entry.task)
            for entry in self._entries.values()
            if not entry.task.done()
        ]

    def _live_task_ids_for_repo(self, repo_root: RepoRef) -> list[str]:
        target = self._repo_key(repo_root)
        return [
            entry.spec.artifacts.run_dir.name
            for (root, _task_id), entry in self._entries.items()
            if root == target and not entry.task.done()
        ]

    def list(self, repo_root: RepoRef, limit: int = 10) -> RunListResponse:
        try:
            runs_root = runs_root_for_repo(repo_root)
        except PathResolutionError:
            return RunListResponse(repo_root=str(repo_root), runs=[])
        if not runs_root.exists():
            return RunListResponse(repo_root=str(repo_root), runs=[])

        def _started(run_dir: Path) -> float:
            # request.json is written once, as the run starts. The directory's
            # own time moves with every later write, the final result's too,
            # and serves only a run that has no request.json yet.
            for path in (run_artifacts_in(run_dir).request_json, run_dir):
                with suppress(OSError):
                    return path.lstat().st_mtime
            # Run dir deleted/renamed concurrently; sort it last instead of
            # raising out of list_runs.
            return 0.0

        run_dirs = sorted(
            (path for path in runs_root.iterdir() if path.is_dir() and not path.is_symlink()),
            key=_started,
            reverse=True,
        )
        runs: list[RunSummary] = []
        for run_dir in run_dirs[:limit]:
            lookup = self.get(repo_root, run_dir.name)
            runs.append(
                RunSummary(
                    task_id=lookup.task_id,
                    state=lookup.state,
                    summary=lookup.summary,
                    repo_root=lookup.repo_root,
                    tool=lookup.tool,
                    provider=lookup.provider,
                    status=lookup.status,
                    result_state=lookup.result_state,
                    stop_reason=lookup.stop_reason,
                    parent_task_id=lookup.parent_task_id,
                    continuable_until=lookup.continuable_until,
                )
            )
        return RunListResponse(repo_root=str(repo_root), runs=runs)

    async def _run_in_background(
        self,
        spec: ResolvedInvocation,
        *,
        event_sink=None,
    ) -> ToolResponse:
        try:
            return await self._runner.run_resolved(spec, event_sink=event_sink)
        except asyncio.CancelledError:
            persisted, _issue = self._load_result(spec.artifacts)
            if (
                persisted is not None
                and persisted.result_state == ResultArtifactState.FINAL
                and persisted.stop_reason == StopReason.CANCELLED
            ):
                # The runner already recorded why it stopped (cancel_run, a
                # server stop) and any cleanup failure; keep its words.
                return persisted
            response = self._with_persisted_failure_detail(
                spec,
                self._background_failure_response(
                    spec,
                    "Background run was cancelled before completion.",
                    stop_reason=StopReason.CANCELLED,
                ),
            )
            return _persist(spec, response)
        except Exception as exc:
            response = self._with_persisted_failure_detail(
                spec,
                self._background_failure_response(
                    spec,
                    f"Background run failed: {exc}",
                    stop_reason=StopReason.ERROR,
                ),
            )
            return _persist(spec, response)

    @staticmethod
    def _notify_subscribers_done(entry: BackgroundRunEntry) -> None:
        for queue in list(entry.subscribers):
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        entry.subscribers.clear()

    def _prune_finished_entries(self) -> None:
        # Bound memory: a finished BackgroundRunEntry retains its ToolResponse
        # (which can carry multi-MB file_diffs) for the server's lifetime.
        # Drop finished entries opportunistically when new work starts.
        # result.json is persisted before a task completes, so later
        # get()/list()/wait() resolve via _lookup_from_artifacts, and in-flight
        # waiters hold their own reference to the entry until they finish.
        # Runs are kept until the next start() so an immediate post-completion
        # get()/wait() still serves the result straight from memory.
        stale = [key for key, entry in self._entries.items() if entry.task.done()]
        for key in stale:
            del self._entries[key]

    def _lookup_from_artifacts(self, repo_root: RepoRef, task_id: str) -> RunLookupResponse:
        try:
            artifacts = run_artifacts_for_task(repo_root, task_id)
        except PathResolutionError:
            return RunLookupResponse(
                task_id=task_id,
                state=AsyncRunState.NOT_FOUND,
                summary=(
                    "Run not found: could not resolve a run directory among this user's no-repo runs. Check the "
                    "task_id; a repository's run is looked up with that repository as repo_root."
                    if repo_root == NO_REPO
                    else f"Run not found: could not resolve a runs directory for repo_root "
                    f"{repo_root}. Lookups are keyed by repo_root + task_id; check the "
                    "repo_root matches the one the run was started with."
                ),
                repo_root=str(repo_root),
            )
        if not artifacts.run_dir.exists():
            return RunLookupResponse(
                task_id=task_id,
                state=AsyncRunState.NOT_FOUND,
                summary=(
                    f"Run {task_id} not found among this user's no-repo runs, whose records are kept "
                    f"{NO_REPO_RECORD_TTL_SECONDS // 86_400} days. Call list_runs with repo_root=\"{NO_REPO}\" to see "
                    "them; a repository's run is looked up with that repository as repo_root."
                    if repo_root == NO_REPO
                    else f"Run {task_id} not found under this repo. Lookups are keyed by "
                    "repo_root + task_id — call list_runs to see recent runs for this "
                    "repo, or check the repo_root matches the one the run was started with."
                ),
                repo_root=str(repo_root),
            )

        result, issue = self._load_result(artifacts)
        if result is not None:
            if result.result_state == ResultArtifactState.PLACEHOLDER:
                # The placeholder is there from the start of a run, so it says
                # nothing about a death while a server still holds the run.
                if ownership.runtime_is_held(paths.private_runtime_base() / task_id):
                    summary = (
                        f"{result.tool.value} run {task_id} has no result yet: a Dobby server is still running it, "
                        "but not as a background run of this one, so wait_run does not wait for it here. Call "
                        "get_run again later."
                    )
                    # What was found before the run, without the placeholder's own text.
                    warnings = [warning for warning in result.warnings if warning != result.summary]
                else:
                    summary = (
                        "Run directory exists, but only a placeholder result artifact is available; no final result "
                        "was written."
                    )
                    warnings = [
                        *result.warnings,
                        "Result artifact is still a placeholder; Dobby did not persist a final ToolResponse.",
                    ]
                return RunLookupResponse(
                    task_id=task_id,
                    state=AsyncRunState.UNKNOWN,
                    summary=summary,
                    repo_root=str(repo_root),
                    tool=result.tool,
                    provider=result.provider,
                    result_state=result.result_state,
                    artifact_paths=result.artifact_paths,
                    warnings=warnings,
                    parent_task_id=self._parent_task_id(result, artifacts),
                )
            return self._lookup_from_result(repo_root, result.tool, result, artifacts=artifacts)

        request = self._load_request(artifacts)
        return RunLookupResponse(
            task_id=task_id,
            state=AsyncRunState.UNKNOWN,
            summary="Run directory exists, but no readable result is available yet.",
            repo_root=str(repo_root),
            tool=self._request_tool(request),
            provider=self._request_provider(request),
            artifact_paths=artifacts.as_public_dict(),
            warnings=["Result artifact is missing or unreadable.", *([issue] if issue is not None else [])],
            parent_task_id=self._request_parent_task_id(request),
        )

    def _lookup_from_result(
        self, repo_root: RepoRef, tool: ToolName, result: ToolResponse, *, artifacts: RunArtifacts | None = None
    ) -> RunLookupResponse:
        """A finished run; ``artifacts``, when known, supply ``parent_task_id`` from request.json if the result lacks it."""
        return RunLookupResponse(
            task_id=result.task_id,
            state=AsyncRunState.FINISHED,
            summary=result.summary,
            repo_root=str(repo_root),
            tool=tool,
            provider=result.provider,
            status=result.status,
            result_state=result.result_state,
            stop_reason=result.stop_reason,
            artifact_paths=result.artifact_paths,
            result=result,
            warnings=list(result.warnings),
            parent_task_id=self._parent_task_id(result, artifacts),
            # Read live from the kept session, never from result.json.
            continuable_until=retained_sessions.continuable_until(result.task_id, repo_root),
        )

    @classmethod
    def _parent_task_id(cls, result: ToolResponse, artifacts: RunArtifacts | None) -> str | None:
        if result.parent_task_id is not None or artifacts is None:
            return result.parent_task_id
        return cls._request_parent_task_id(cls._load_request(artifacts))

    @staticmethod
    def _request_parent_task_id(request: dict) -> str | None:
        value = request.get("parent_task_id")
        return value if isinstance(value, str) and value else None

    @staticmethod
    def _with_persisted_failure_detail(
        spec: ResolvedInvocation,
        response: ToolResponse,
    ) -> ToolResponse:
        """Fold the runner's own failure artifact into the background response.

        ``run_resolved`` persists the real cause and any runtime-cleanup
        warnings — including a private runtime with copied credentials that
        could not be deleted — before the exception reaches here. Overwriting
        result.json with the thinner background response would discard exactly
        that, and on the start_run path the artifact is the only record a
        caller ever sees.
        """
        # Never followed, waited on or read past the cap: the worker may have planted it.
        read = read_run_artifact(spec.artifacts, spec.artifacts.result_json, max_bytes=RESULT_MAX_BYTES)
        if read.data is None:
            return response
        try:
            persisted = json.loads(read.data)
        except (ValueError, RecursionError):
            return response
        if (
            not isinstance(persisted, dict)
            or persisted.get("status") != RunStatus.ERROR.value
        ):
            return response
        if persisted.get("result_state") == ResultArtifactState.PLACEHOLDER.value:
            # run_resolved seeds this stub before the run starts and the cancel
            # path deliberately leaves it. Folding it in reported "Dobby was
            # cancelled or killed … the normal completion path would have
            # overwritten this file" as a warning on a final result.
            return response

        carried: list[str] = []
        summary = persisted.get("summary")
        if isinstance(summary, str) and summary.strip():
            carried.append(summary.strip())
        for warning in persisted.get("warnings") or []:
            if isinstance(warning, str) and warning.strip():
                carried.append(warning.strip())

        # The runner's artifact is authoritative for a failed run: it names the
        # exception type and carries any runtime-cleanup warnings. This layer's
        # only warning is a restatement of its own summary, worded differently
        # ("Background run failed: X" vs "RuntimeError: X"), so keeping both
        # reported the same exception twice on every failure. Take the runner's
        # and let this layer's phrasing survive as the summary.
        merged: list[str] = []
        for entry in carried:
            if entry not in merged:
                merged.append(entry)

        update: dict = {}
        if merged != list(response.warnings):
            update["warnings"] = merged
        # Carry measurements the runner recorded; rebuilding the response from
        # scratch discarded them.
        duration = persisted.get("duration_ms")
        if isinstance(duration, int) and response.duration_ms in (None, 0):
            update["duration_ms"] = duration
        # Only the runner knows whether the worker started, and so whether
        # Ghidra could have run; this layer assumes it never did.
        details = persisted.get("reverse_engineer_details")
        if details is not None:
            with suppress(ValidationError):
                update["reverse_engineer_details"] = ReverseEngineerDetails.model_validate(details)
        if not update:
            return response
        return response.model_copy(update=update)

    @staticmethod
    def _background_failure_response(
        spec: ResolvedInvocation,
        summary: str,
        *,
        stop_reason: StopReason = StopReason.ERROR,
    ) -> ToolResponse:
        return blocked_response(spec, summary, stop_reason=stop_reason)

    @staticmethod
    def _repo_key(repo_root: RepoRef) -> object:
        if repo_root == NO_REPO:
            # Every no-repo run is in one list. A repository's key is an inode
            # pair or an absolute path, which this is neither of.
            return NO_REPO
        resolved = repo_root.resolve()
        try:
            stat = resolved.stat()
        except OSError:
            return str(resolved)
        return (stat.st_dev, stat.st_ino)

    @staticmethod
    def _key(repo_root: RepoRef, task_id: str) -> tuple[object, str]:
        return (BackgroundRunManager._repo_key(repo_root), task_id)

    @staticmethod
    def _load_result(artifacts: RunArtifacts) -> tuple[ToolResponse | None, str | None]:
        """The run's ``result.json``, and why it could not be read safely when that is the reason it is None."""
        read = read_run_artifact(artifacts, artifacts.result_json, max_bytes=RESULT_MAX_BYTES)
        if read.data is None:
            return None, read.issue
        try:
            return ToolResponse.model_validate_json(read.data), None
        except ValueError:
            return None, None

    @staticmethod
    def _load_request(artifacts: RunArtifacts) -> dict:
        read = read_run_artifact(artifacts, artifacts.request_json, max_bytes=MESSAGE_MAX_BYTES)
        if read.data is None:
            return {}
        try:
            payload = json.loads(read.data)
        except (ValueError, RecursionError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _request_provider(request: dict) -> Provider | None:
        resolved = request.get("resolved")
        raw = resolved.get("provider") if isinstance(resolved, dict) else None
        if not isinstance(raw, str):
            return None
        with suppress(ValueError):
            return Provider(raw)
        return None

    @staticmethod
    def _request_tool(request: dict) -> ToolName | None:
        raw_tool = request.get("tool")
        if not isinstance(raw_tool, str):
            return None
        with suppress(ValueError):
            return ToolName(raw_tool)
        return None


async def _wait_uncancelled(task: asyncio.Task, timeout: float) -> None:
    """Wait up to ``timeout`` for ``task`` without ever cancelling it, even if the waiter is cancelled.

    A cancel of the waiter is re-raised only after the wait, so a cancelled
    cancel_run still finishes cleaning up the run it stopped.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    caller_cancel: asyncio.CancelledError | None = None
    while not task.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError as exc:
            caller_cancel = caller_cancel or exc
    if caller_cancel is not None:
        raise caller_cancel


async def _forward_events_until_done(
    queue: "asyncio.Queue",
    sink: WaitRunSink,
    task_id: str,
) -> None:
    """Pull (event, count) tuples off ``queue`` and forward them to ``sink``.

    Stops when a ``None`` sentinel arrives (run finished or wait_run unsubscribed)
    or the surrounding task is cancelled. Sink errors are swallowed so a
    flaky client cannot kill the forwarder mid-run.
    """
    try:
        while True:
            payload = await queue.get()
            if payload is None:
                return
            event, count = payload
            try:
                await sink(event, count, task_id)
            except Exception:
                pass
    except asyncio.CancelledError:
        return
