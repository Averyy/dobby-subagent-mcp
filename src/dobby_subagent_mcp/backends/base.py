"""The steps every worker backend provides, and what it reports back to the runner.

A backend prepares its private runtime, checks its CLI, turns the rendered
prompt into a launch, and reads the finished run into a ``WorkerOutcome``.
Everything after that — repository verification, stop reasons, completeness,
the response itself — is shared, in ``dobby_subagent_mcp.finalize``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from dobby_subagent_mcp.models import ResolvedInvocation, ReviewDetails, StopReason, TokenUsage, WorkerResult
from dobby_subagent_mcp.prompts import RenderedPrompt


ChunkMapper = Callable[..., tuple[list[dict[str, Any]], bytes]]


class PrivateRuntime(Protocol):
    """The per-run directory a backend creates outside the repository."""

    @property
    def private_root(self) -> Path: ...

    @property
    def scratch_root(self) -> Path: ...


class WriteRoots(NamedTuple):
    """Where a run's worker can write, as the protected-path snapshots compare it."""

    # Each root whose protected names, git metadata and git code paths are compared.
    roots: tuple[Path, ...]
    # Other directories the worker can write, such as the /tmp Codex grants:
    # only git's hooks directories, config files and template directories
    # inside them are compared.
    temp_roots: tuple[Path, ...] = ()


class SessionData(NamedTuple):
    """Where a finished run's worker session sits in its private runtime, for continue_run to keep.

    A kept store's ``data/`` mirrors ``root``: a follow-up restores it into a
    new runtime's ``root``. ``entries`` are the names kept, each inside
    ``root`` joined with ``prefix``, the directories between the two (an agy
    conversation lives in ``conversations/``). ``required`` are entries whose
    absence is a failure to keep the session, not a run with nothing to keep.
    """

    root: Path
    entries: tuple[str, ...]
    prefix: tuple[str, ...] = ()
    required: tuple[str, ...] = ()

    @property
    def source(self) -> Path:
        """The directory that holds ``entries`` when the run ends."""
        return self.root.joinpath(*self.prefix)


@dataclass(frozen=True)
class LaunchPlan:
    """How to start the worker process for one run."""

    argv: list[str]
    cwd: Path
    env: dict[str, str]
    stdin: bytes
    chunk_mapper: ChunkMapper
    # None turns stall detection off; the run deadline still applies.
    stall_threshold_seconds: float | None
    # Raised as a RunnerError when argv[0] does not exist.
    missing_binary_message: str
    stop_grace_seconds: float = 0.0


@dataclass(frozen=True)
class RunExit:
    """How the worker process ended."""

    exit_code: int | None
    timeout_hit: bool
    stall_hit: bool
    duration_ms: int
    # What draining the worker's pipes revealed (pump failures, escaped descendants).
    io_warnings: tuple[str, ...] = ()

    @property
    def interrupted(self) -> bool:
        """Dobby stopped the worker itself, on a timeout or a stall."""
        return self.timeout_hit or self.stall_hit


@dataclass(frozen=True)
class ReviewVerdict:
    """What an orchestrated review's independent evidence proved."""

    details: ReviewDetails
    # The evidence chain held and at least one lens delivered usable findings.
    usable: bool
    all_completed: bool
    warnings: tuple[str, ...]
    # The error reason when the review is not usable.
    failure: str
    # Paths review children claimed to change; children must change nothing.
    reported_paths: tuple[str, ...]


@dataclass(frozen=True)
class WorkerOutcome:
    """A backend's reading of one finished run, before repository verification."""

    worker_result: WorkerResult | None
    # Why the output cannot stand as a result. A verified orchestrated review
    # survives it as a warning; anything else is an error.
    error: str | None = None
    # The stop reason the provider itself reported with ``error``.
    stop_reason: StopReason | None = None
    sandbox_violations: tuple[str, ...] = ()
    # Provider diagnostics that never fail a run on their own.
    warnings: tuple[str, ...] = ()
    review: ReviewVerdict | None = None
    # The result was rebuilt from evidence rather than delivered: never full.
    recovered: bool = False
    # Set when the run stalled: the stall's error reason.
    stall_message: str | None = None
    # A root-cause failure that leads the summary ahead of every error reason.
    lead_summary: str | None = None
    # The summary when there is no error reason and no worker summary.
    fallback_summary: str = field(default="The worker failed before producing output")
    # The run's ACP progress events, mapped from its whole stream: what the
    # shared readers (salvage, Ghidra activity) see of the run.
    events: tuple[dict[str, Any], ...] = ()
    # Tokens the run's model calls used, a review's reviewers included; None
    # when the provider reported none. Informational: nothing judges by it.
    tokens: TokenUsage | None = None
    # Every session the run started was counted, so ``tokens`` is not a lower bound.
    tokens_complete: bool = False
    # The worker's own session that continue_run can continue: a validated
    # Codex thread id, or an agy conversation id of a run that exited cleanly
    # with a result. None when the worker never reported one.
    session_id: str | None = None
    # Gemini only: the conversation's token total when this run ended, which a
    # follow-up takes off its own, since agy reports the whole conversation's.
    session_usage: TokenUsage | None = None


class WorkerBackend(Protocol):
    """One provider's steps. The runner calls them in this order."""

    # How the prompt and the response name the worker.
    prompt_name: str
    io_label: str
    # Why a read-only run cannot have made the changes the wrapper observed.
    write_guard: str

    def check_platform(self) -> None: ...

    def prepare_runtime(self, spec: ResolvedInvocation) -> PrivateRuntime: ...

    async def check_cli(self, spec: ResolvedInvocation, runtime: Any, deadline: float) -> None: ...

    def write_roots(self, spec: ResolvedInvocation, runtime: Any) -> WriteRoots:
        """Where the worker will be able to write, for both protected-path snapshots."""
        ...

    def worker_prompt(self, spec: ResolvedInvocation, runtime: Any, rendered: RenderedPrompt) -> str: ...

    def launch(
        self, spec: ResolvedInvocation, runtime: Any, rendered: RenderedPrompt, prompt_text: str
    ) -> LaunchPlan: ...

    async def read_outcome(
        self,
        spec: ResolvedInvocation,
        runtime: Any,
        rendered: RenderedPrompt,
        run: RunExit,
        stdout: str,
        stderr: str,
    ) -> WorkerOutcome: ...

    def session_data(self, spec: ResolvedInvocation, runtime: Any, session_id: str) -> SessionData:
        """Where the session ``session_id`` is in the runtime, to keep it and to restore it."""
        ...

    def check_restored_session(self, spec: ResolvedInvocation, runtime: Any, session_id: str) -> None:
        """Raise a ``RunnerError`` unless the restored session is usable, before the worker launches."""
        ...

    def hold_session_workspace(self, spec: ResolvedInvocation, runtime: Any) -> None:
        """Before a follow-up launches, put back and hold what its session expects outside the runtime.

        Raises ``RunnerError``. Called in a thread: it may wait for a lock.
        """
        ...

    def release_session_workspace(self) -> None:
        """Give up what ``hold_session_workspace`` holds and what the run left outside its runtime.

        Nothing when there is nothing, so a second call is harmless: a run stopped by force may get one from
        another thread.
        """
        ...
