"""The Claude provider steps: private runtime, launch, and reading a finished ``claude -p`` run."""

from __future__ import annotations

import asyncio
from pathlib import Path

from dobby_subagent_mcp import claude_cli
from dobby_subagent_mcp.acp_events import map_stream, salvage_worker_result
from dobby_subagent_mcp.backends.base import LaunchPlan, RunExit, SessionData, WorkerOutcome, WriteRoots
from dobby_subagent_mcp.backends.claude.command import (
    build_claude_command,
    claude_prompt,
    shared_temp_roots,
    worker_environment,
)
from dobby_subagent_mcp.backends.claude.events import map_claude_chunk
from dobby_subagent_mcp.backends.claude.results import read_claude_outcome
from dobby_subagent_mcp.backends.claude.runtime import (
    ClaudeRuntime,
    check_transcript,
    collect_transcript,
    ensure_claude_ready,
    missing_sandbox_folders,
    prepare_claude_runtime,
)
from dobby_subagent_mcp.git_commands import git_worktrees
from dobby_subagent_mcp.models import ResolvedInvocation
from dobby_subagent_mcp.prompts import RenderedPrompt
from dobby_subagent_mcp.result_contract import write_salvage_last_message
from dobby_subagent_mcp.safeguards import child_environment, mcp_servers_for_tool

_STOP_GRACE_SECONDS = 3.0


class ClaudeWorker:
    """One run's worker. Claude is silent for as long as a tool call runs, so only the deadline ends a quiet run."""

    prompt_name = "Claude"
    io_label = "claude"
    write_guard = "not attributable to claude; its sandbox and permission rules block repo writes"

    def __init__(self, binary: str, worker_schema_path: Path) -> None:
        self.binary = binary
        self.worker_schema_path = worker_schema_path
        self._traces: tuple[str, tuple[Path, ...]] | None = None

    def check_platform(self) -> None:
        return None

    def prepare_runtime(self, spec: ResolvedInvocation) -> ClaudeRuntime:
        return prepare_claude_runtime(spec.artifacts)

    async def check_cli(self, spec: ResolvedInvocation, runtime: ClaudeRuntime, deadline: float) -> None:
        env = child_environment(claude_cli.environment())
        runtime.sign_in.update(await ensure_claude_ready(self.binary, runtime.workspace, env, deadline))

    def session_data(self, spec: ResolvedInvocation, runtime: ClaudeRuntime, session_id: str) -> SessionData:
        transcript = runtime.transcript(session_id).name
        return SessionData(root=runtime.session_dir, entries=(transcript,), required=(transcript,))

    def check_restored_session(self, spec: ResolvedInvocation, runtime: ClaudeRuntime, session_id: str) -> None:
        check_transcript(runtime.transcript(session_id))

    def hold_session_workspace(self, spec: ResolvedInvocation, runtime: ClaudeRuntime) -> None:
        return None

    def release_session_workspace(self) -> None:
        if self._traces is not None:
            session_id, sandbox_folders = self._traces
            self._traces = None
            claude_cli.remove_run_traces(session_id, sandbox_folders)

    def write_roots(self, spec: ResolvedInvocation, runtime: ClaudeRuntime) -> WriteRoots:
        return WriteRoots(roots=tuple(spec.writable_roots), temp_roots=shared_temp_roots())

    def worker_prompt(self, spec: ResolvedInvocation, runtime: ClaudeRuntime, rendered: RenderedPrompt) -> str:
        return claude_prompt(rendered.text, spec)

    def launch(
        self, spec: ResolvedInvocation, runtime: ClaudeRuntime, rendered: RenderedPrompt, prompt_text: str
    ) -> LaunchPlan:
        main_checkout = () if spec.no_repo else git_worktrees(spec.repo_root)[:1]
        self._traces = (runtime.session_id, missing_sandbox_folders({spec.repo_root, *main_checkout}))
        return LaunchPlan(
            argv=build_claude_command(
                spec,
                self.binary,
                runtime,
                self.worker_schema_path.read_text(encoding="utf-8"),
                mcp_servers_for_tool(spec.tool, claude_cli.user_mcp_servers()),
            ),
            cwd=spec.repo_root,
            env=child_environment(worker_environment(spec, runtime)),
            stdin=prompt_text.encode("utf-8"),
            chunk_mapper=map_claude_chunk,
            stall_threshold_seconds=None,
            missing_binary_message=f"Claude Code not found: {self.binary}",
            stop_grace_seconds=_STOP_GRACE_SECONDS,
        )

    async def read_outcome(
        self,
        spec: ResolvedInvocation,
        runtime: ClaudeRuntime,
        rendered: RenderedPrompt,
        run: RunExit,
        stdout: str,
        stderr: str,
    ) -> WorkerOutcome:
        kept = await asyncio.to_thread(collect_transcript, runtime)
        outcome = read_claude_outcome(
            stdout,
            stderr,
            run.exit_code,
            interrupted=run.interrupted,
            model=spec.model,
            session_id=runtime.session_id,
        )
        events = map_stream(map_claude_chunk, stdout)
        worker = outcome.worker_result
        if worker is None and run.interrupted:
            worker = salvage_worker_result(events, self.prompt_name)
        if worker is not None:
            write_salvage_last_message(spec.artifacts, worker)
        return WorkerOutcome(
            worker_result=worker,
            error=outcome.error,
            sandbox_violations=outcome.denied,
            warnings=outcome.warnings,
            events=tuple(events),
            tokens=outcome.tokens,
            tokens_complete=outcome.tokens is not None,
            session_id=runtime.session_id if kept and outcome.started else None,
        )
