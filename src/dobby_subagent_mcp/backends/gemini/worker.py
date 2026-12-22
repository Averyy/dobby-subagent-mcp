"""The Gemini provider steps: private ``HOME``, launch, and reading a finished ``agy`` run."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from dobby_subagent_mcp.acp_events import map_stream, salvage_worker_result
from dobby_subagent_mcp.backends.base import LaunchPlan, RunExit, SessionData, WorkerOutcome, WriteRoots
from dobby_subagent_mcp.backends.gemini.command import (
    build_gemini_command,
    gemini_prompt,
    stdin_payload,
)
from dobby_subagent_mcp.backends.gemini.events import map_gemini_chunk
from dobby_subagent_mcp.backends.gemini.results import ContinuedConversation, read_outcome
from dobby_subagent_mcp.backends.gemini.review import (
    ReviewEvidence,
    collect_review_evidence,
    parent_prompt,
    review_verdict,
    review_worker_result,
    write_lens_agents,
)
from dobby_subagent_mcp.backends.gemini.runtime import (
    CONVERSATION_JOURNAL_SUFFIXES,
    CONVERSATIONS_DIRNAME,
    GeminiRuntime,
    agy_environment,
    check_conversation_database,
    ensure_agy_ready,
    ensure_gemini_platform,
    prepare_gemini_runtime,
    user_mcp_servers,
)
from dobby_subagent_mcp.models import ResolvedInvocation, TokenUsage
from dobby_subagent_mcp.ownership import HeldWorkspace, hold_workspace, release_workspace
from dobby_subagent_mcp.prompts import RenderedPrompt
from dobby_subagent_mcp.result_contract import write_salvage_last_message
from dobby_subagent_mcp.review_agents import selected_review_agent_definitions
from dobby_subagent_mcp.review_common import is_orchestrated_review
from dobby_subagent_mcp.run_usage import add_tokens
from dobby_subagent_mcp.safeguards import child_environment, mcp_servers_for_tool, without_secret_variables


def review_tokens(parent: TokenUsage | None, evidence: ReviewEvidence) -> tuple[TokenUsage | None, bool]:
    """(the parent's tokens plus each started reviewer's, whether all of them were counted).

    agy's result reports only the parent's own calls; each reviewer's come
    from its transcript. A lens that never started used nothing.
    """
    started = [lens.tokens for lens in evidence.lenses if lens.conversation_ids]
    counted = [tokens for tokens in (parent, *started) if tokens is not None]
    return add_tokens(counted), parent is not None and None not in started


class GeminiWorker:
    prompt_name = "Gemini"
    io_label = "agy"
    write_guard = "not attributable to agy; agy's permission rules block repo writes"

    def __init__(self, binary: str, worker_schema_path: Path, review_agents_root: Path) -> None:
        self.binary = binary
        self.worker_schema_path = worker_schema_path
        self.review_agents_root = review_agents_root
        # A follow-up's conversation workspace, held while it runs.
        self._workspace: HeldWorkspace | None = None

    def check_platform(self) -> None:
        # Before anything is created for the run: off macOS there is no agy
        # sandbox to prepare a runtime for.
        ensure_gemini_platform()

    def prepare_runtime(self, spec: ResolvedInvocation) -> GeminiRuntime:
        return prepare_gemini_runtime(
            spec.artifacts,
            mcp_servers_for_tool(spec.tool, user_mcp_servers()),
            conversation_task_id=spec.follow_up.workspace_task_id if spec.follow_up is not None else None,
        )

    async def check_cli(self, spec: ResolvedInvocation, runtime: GeminiRuntime, deadline: float) -> None:
        await ensure_agy_ready(
            self.binary,
            runtime.workspace,
            child_environment(without_secret_variables(os.environ)),
            deadline,
            # Resuming a conversation needs a newer agy than every other run does.
            **({"follow_up": True} if spec.follow_up is not None else {}),
        )

    def session_data(self, spec: ResolvedInvocation, runtime: GeminiRuntime, session_id: str) -> SessionData:
        # The one file the conversation is in, and the journals a run that left them would need.
        database = runtime.conversation_database(session_id).name
        return SessionData(
            root=runtime.state_root,
            entries=(database, *(database + suffix for suffix in CONVERSATION_JOURNAL_SUFFIXES)),
            prefix=(CONVERSATIONS_DIRNAME,),
            required=(database,),
        )

    def check_restored_session(self, spec: ResolvedInvocation, runtime: GeminiRuntime, session_id: str) -> None:
        # agy resumes a conversation it cannot find as a new one, without a word.
        check_conversation_database(runtime.conversation_database(session_id))

    def hold_session_workspace(self, spec: ResolvedInvocation, runtime: GeminiRuntime) -> None:
        # A resumed conversation runs its commands in the first run's workspace,
        # which went with that run's runtime: without it, no command starts.
        if runtime.conversation_workspace is not None:
            self._workspace = hold_workspace(runtime.private_root.parent, spec.follow_up.workspace_task_id)

    def release_session_workspace(self) -> None:
        workspace, self._workspace = self._workspace, None
        if workspace is not None:
            release_workspace(workspace)

    def write_roots(self, spec: ResolvedInvocation, runtime: GeminiRuntime) -> WriteRoots:
        # The scratch root aside, which holds no repository; the system temp
        # roots are denied.
        return WriteRoots(roots=tuple(spec.writable_roots))

    def worker_prompt(self, spec: ResolvedInvocation, runtime: GeminiRuntime, rendered: RenderedPrompt) -> str:
        orchestrated = is_orchestrated_review(spec)
        if orchestrated:
            # Each lens gets its own agent definition with its assignment
            # inlined; the parent is told only which lenses to start.
            write_lens_agents(
                runtime.home,
                spec.request.agents,
                rendered.review_subagent_assignments,
                self.review_agents_root,
                self.worker_schema_path.read_text(encoding="utf-8"),
                no_repo=spec.no_repo,
            )
            base_prompt = parent_prompt(
                selected_review_agent_definitions(spec.request.agents), None if spec.no_repo else spec.repo_root
            )
        else:
            base_prompt = rendered.text
        return gemini_prompt(base_prompt, spec, subagents=orchestrated)

    def launch(
        self, spec: ResolvedInvocation, runtime: GeminiRuntime, rendered: RenderedPrompt, prompt_text: str
    ) -> LaunchPlan:
        command = build_gemini_command(
            spec,
            self.binary,
            runtime,
            # From Dobby's own asset, never read back from the repository.
            self.worker_schema_path.read_text(encoding="utf-8"),
            tuple(mcp_servers_for_tool(spec.tool, user_mcp_servers())),
        )
        return LaunchPlan(
            argv=command.argv,
            # Never the repository: agy starts a workspace's MCP servers
            # outside its sandbox.
            cwd=runtime.agy_directory,
            # agy's shell sees its whole environment, so credentials are
            # dropped before Dobby's own overrides and recursion guard.
            env=agy_environment(
                runtime,
                child_environment(without_secret_variables(os.environ), overrides=command.env_overrides),
            ),
            stdin=stdin_payload(prompt_text),
            chunk_mapper=map_gemini_chunk,
            # agy is silent for as long as a tool call runs, so silence says
            # nothing about a stall. The run deadline still applies.
            stall_threshold_seconds=None,
            missing_binary_message=f"Antigravity CLI not found: {self.binary}",
        )

    async def read_outcome(
        self,
        spec: ResolvedInvocation,
        runtime: GeminiRuntime,
        rendered: RenderedPrompt,
        run: RunExit,
        stdout: str,
        stderr: str,
    ) -> WorkerOutcome:
        follow_up = spec.follow_up
        outcome = read_outcome(
            stdout,
            stderr,
            run.exit_code,
            interrupted=run.interrupted,
            continued=(
                ContinuedConversation(follow_up.session_id, follow_up.parent_usage) if follow_up is not None else None
            ),
        )
        events = map_stream(map_gemini_chunk, stdout)
        worker = outcome.worker_result
        review = None
        # Without a result event (a run stopped before it) nothing is counted.
        tokens, tokens_complete = outcome.tokens, outcome.tokens is not None
        if worker is None and run.interrupted:
            # Dobby stopped the run before its result: what the stream shows.
            worker = salvage_worker_result(events, "Gemini")
        if is_orchestrated_review(spec):
            evidence = await asyncio.to_thread(
                collect_review_evidence,
                stdout,
                runtime.home,
                spec.request.agents,
                rendered.review_subagent_assignments,
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                # Dobby stopped the run, so a child may exist on disk whose
                # identity never reached stdout.
                interrupted=run.interrupted,
            )
            # The parent's own answer is not evidence; only verified children are.
            worker = review_worker_result(evidence)
            review = review_verdict(evidence, spec.requested_review_agents, scope=spec.review_scope)
            tokens, tokens_complete = review_tokens(outcome.tokens, evidence)
        if worker is not None:
            # agy writes no last_message.txt of its own.
            write_salvage_last_message(spec.artifacts, worker)
        denied = outcome.denied_actions if worker is not None else ()
        return WorkerOutcome(
            worker_result=worker,
            error=outcome.error,
            stop_reason=outcome.stop_reason,
            sandbox_violations=outcome.sandbox_violations,
            warnings=("agy denied permission for: " + ", ".join(denied),) if denied else (),
            review=review,
            events=tuple(events),
            tokens=tokens,
            tokens_complete=tokens_complete,
            # Only a conversation agy finished a turn of and exited cleanly from is whole on disk.
            session_id=(
                outcome.conversation_id
                if outcome.result_seen and run.exit_code == 0 and not run.interrupted
                else None
            ),
            session_usage=outcome.conversation_tokens,
        )
