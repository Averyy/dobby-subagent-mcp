from __future__ import annotations

from enum import Enum
from pathlib import Path
import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolName(str, Enum):
    PLAN = "plan"
    RESEARCH = "research"
    BRAINSTORM = "brainstorm"
    BUILD = "build"
    VALIDATE = "validate"
    REVIEW = "review"
    REVERSE_ENGINEER = "reverse_engineer"


class Provider(str, Enum):
    """What runs a task. Callers must choose; there is no default."""

    CODEX = "codex"
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"
    CLAUDE = "claude"

    @property
    def label(self) -> str:
        return {"codex": "Codex", "gemini": "Gemini", "deepseek": "DeepSeek", "claude": "Claude"}[self.value]

    @property
    def runs_codex(self) -> bool:
        """Whether the Codex CLI runs this provider's workers."""
        return self.cli == "codex"

    @property
    def cli(self) -> str:
        """The command that runs this provider's workers."""
        return {"gemini": "agy", "claude": "claude"}.get(self.value, "codex")


class RunStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"


class AsyncRunState(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    UNKNOWN = "unknown"
    NOT_FOUND = "not_found"


class ResultArtifactState(str, Enum):
    PLACEHOLDER = "placeholder"
    FINAL = "final"


class StopReason(str, Enum):
    """Why a Dobby run ended.

    The first three values are ACP's `StopReason` values of the same names.
    The rest are Dobby-specific extensions for failure modes ACP doesn't
    model (the worker was killed by the wrapper, hit a sandbox block, etc.),
    so a future ACP bridge can pass the overlapping cases through unchanged.
    """

    END_TURN = "end_turn"
    REFUSAL = "refusal"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    STALL = "stall"
    SANDBOX_VIOLATION = "sandbox_violation"
    ERROR = "error"


class Completeness(str, Enum):
    FULL = "full"
    PARTIAL = "partial"
    BLOCKED = "blocked"


class ReviewAgent(str, Enum):
    GENERALIST = "generalist"
    SECURITY = "security"
    PERFORMANCE = "performance"
    ARCHITECTURE = "architecture"
    CORRECTNESS = "correctness"
    UX = "ux"
    REGRESSION = "regression"


class ReviewAgentExecutionStatus(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    FAILED = "failed"


class ReviewOrchestrationProtocol(str, Enum):
    MULTI_AGENT_V2 = "multi_agent_v2"
    AGY_SUBAGENTS = "agy_subagents"


class ReviewExecutionEvidence(str, Enum):
    DIRECT_PARENT = "direct_parent"
    CODEX_SESSION_ROLLOUTS = "codex_session_rollouts"
    AGY_TRANSCRIPTS = "agy_transcripts"


class Isolation(str, Enum):
    """Where a build's worker runs: the caller's checkout, or a new git worktree of it."""

    NONE = "none"
    WORKTREE = "worktree"


SUPPORTED_REVIEW_AGENT_VALUES = tuple(agent.value for agent in ReviewAgent)
SUPPORTED_REVIEW_AGENTS_TEXT = ", ".join(SUPPORTED_REVIEW_AGENT_VALUES)


def parse_review_agents_input(value: object) -> list[ReviewAgent] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(
            f"Review agents must be a list. Supported agents: {SUPPORTED_REVIEW_AGENTS_TEXT}."
        )

    parsed: list[ReviewAgent] = []
    invalid: list[str] = []
    for raw_agent in value:
        if isinstance(raw_agent, ReviewAgent):
            parsed.append(raw_agent)
            continue
        if not isinstance(raw_agent, str):
            invalid.append(repr(raw_agent))
            continue

        cleaned = raw_agent.strip()
        if not cleaned:
            invalid.append("<empty>")
            continue
        try:
            parsed.append(ReviewAgent(cleaned))
        except ValueError:
            invalid.append(cleaned)

    if invalid:
        message = (
            f"Unsupported review agents: {', '.join(invalid)}. "
            f"Supported agents: {SUPPORTED_REVIEW_AGENTS_TEXT}."
        )
        raise ValueError(message)

    return parsed


# The effort defaults, for a call that omits reasoning_effort. Model and
# provider deliberately have none. Review runs at `high`, as OpenAI advises for
# reviewer and security agents.
DEFAULT_REASONING_EFFORT = "medium"
REVIEW_REASONING_EFFORT = "high"


PROVIDER_REASONING_EFFORTS = {Provider.DEEPSEEK: "high"}
ONE_LENS_PROVIDERS = frozenset({Provider.DEEPSEEK, Provider.CLAUDE})


def default_reasoning_effort(tool: ToolName, provider: Provider | None = None) -> str:
    """The effort of a call that omits it: the provider's own default when it has one, else the tool's."""
    if provider in PROVIDER_REASONING_EFFORTS:
        return PROVIDER_REASONING_EFFORTS[provider]
    return REVIEW_REASONING_EFFORT if tool == ToolName.REVIEW else DEFAULT_REASONING_EFFORT


DEFAULT_TIMEOUT_SECONDS = 600
# Floor for any explicit timeout. The prompt-side exploration tiers assume
# budgets below this are unreachable, and the README restates the bound, so
# a drifted copy would either resurrect dead prompt tiers or make the docs
# lie about what validates.
MIN_TIMEOUT_SECONDS = 300
DEFAULT_TOOL_TIMEOUT_SECONDS: dict["ToolName", int] = {}  # populated after ToolName definition
DOBBY_DIRNAME = ".dobby"
# Run directories are ``<repo_root>/.dobby/runs/<task id>``.
RUNS_DIRNAME = "runs"
# How long a run directory is kept after the last write into it.
RUN_RECORD_TTL_SECONDS = 30 * 86_400
DOBBY_GITIGNORE_ENTRY = ".dobby/"
RECURSION_GUARD_ENV = "DOBBY_ACTIVE"
# A usage window with less than this much left refuses the provider's premium
# model unless the caller sets allow_premium.
PREMIUM_USAGE_PERCENT = 10
# Set in every worker's environment to the run's task id.
RUN_ID_ENV = "DOBBY_RUN_ID"
READ_ONLY_TOOLS = frozenset({ToolName.PLAN, ToolName.RESEARCH, ToolName.BRAINSTORM, ToolName.REVIEW})
MUTATING_TOOLS = frozenset({ToolName.BUILD, ToolName.VALIDATE, ToolName.REVERSE_ENGINEER})
# Sandboxing is the default. `danger=True` selects codex's
# `danger-full-access` sandbox, so this value is a security boundary and
# the tool signatures that expose it must not drift from the model.
DEFAULT_DANGER = False
# The only tools that may run unsandboxed. Every other tool rejects
# `danger=true` rather than silently running sandboxed, or, through
# `start_run(tool="validate")`, unsandboxed.
DANGER_TOOLS = frozenset({ToolName.BUILD, ToolName.REVERSE_ENGINEER})
# The only tools that may run in an isolated worktree; every other tool
# rejects `isolation`, directly or through `start_run`.
ISOLATION_TOOLS = frozenset({ToolName.BUILD})
# Isolated worktrees are ``<repo_root>/.dobby/worktrees/<task id>``.
WORKTREES_DIRNAME = "worktrees"
# The one repo_root value that is not a path, which a caller picks on purpose:
# a read-only run on files in no repository. Dobby never infers or defaults it.
NO_REPO: Final = "no-repo"
# A run's caller root: the top level of a git worktree, or ``NO_REPO``.
RepoRef = Path | Literal["no-repo"]
# ``<private runtime base>/.no-repo-runs/<task id>/``: the records of a no-repo
# run, which has no ``.dobby/runs`` to hold them. Like the kept sessions'
# directories below, a name no task id can take.
NO_REPO_RUNS_DIRNAME = ".no-repo-runs"
# How long a no-repo run's records are kept after the last write into them.
NO_REPO_RECORD_TTL_SECONDS = 7 * 86_400
DEFAULT_REVIEW_AGENTS = (ReviewAgent.GENERALIST,)
DEFAULT_TOOL_TIMEOUT_SECONDS.update({
    ToolName.PLAN: 600,
    ToolName.RESEARCH: 1200,
    ToolName.BRAINSTORM: 600,
    ToolName.BUILD: 1200,
    ToolName.VALIDATE: 600,
    ToolName.REVIEW: 600,
    ToolName.REVERSE_ENGINEER: 1800,
})
# Budget for a multi-agent (v2 orchestrated) review whichever entry point
# launches it. `review` and `start_run` resolve an omitted timeout through the
# same helper, so a drifted copy in either tool would silently give one entry
# point a different budget for identical work.
MULTI_AGENT_REVIEW_TIMEOUT_SECONDS = 1200
# How long `wait_run` blocks before returning a still-running lookup. This is
# published in the tool schema and restated in its prose and the README, so a
# drifted copy changes how long every omitted-timeout wait blocks with nothing
# failing.
DEFAULT_WAIT_RUN_TIMEOUT_SECONDS = 540
# Upper clamp on `wait_run` blocking, chosen to match Claude Code's
# MCP_TOOL_TIMEOUT default (100_000_000 ms). Raising it past a client's
# tools/call ceiling makes long waits die client-side; lowering it silently
# caps them server-side, so the clamp, the tool prose, and the README must
# agree.
MAX_WAIT_RUN_TIMEOUT_SECONDS = 100_000
# The longest `base` a review accepts: git's own ref names are far shorter,
# and a revision expression longer than this is no ref a caller types.
REVIEW_BASE_MAX_LENGTH = 255
# How long a finished run's session is kept for continue_run, from the
# moment the run ended. The continue_run description, the server instructions
# and the README interpolate it rather than restate it.
RETAINED_SESSION_TTL_SECONDS = 86_400
# ``<private runtime base>/.sessions/<task id>/``: where a Codex run's session
# data is kept. A name no task id can take (``private_runtime_root`` refuses
# it), so the runtime sweep never mistakes the directory for a runtime.
RETAINED_SESSIONS_DIRNAME = ".sessions"
# The same for a Gemini run, apart: a server from before Gemini runs could be
# continued sweeps ``.sessions`` and removes a store whose record it cannot
# read. Its runtime sweep leaves a directory without a lock file alone.
GEMINI_SESSIONS_DIRNAME = ".gemini-sessions"
DEEPSEEK_SESSIONS_DIRNAME = ".deepseek-sessions"
CLAUDE_SESSIONS_DIRNAME = ".claude-sessions"
# And for a no-repo run of any provider, apart: its record has a field of its
# own, which a server from before no-repo runs cannot read, and such a server
# must never meet it among the stores it sweeps.
NO_REPO_SESSIONS_DIRNAME = ".no-repo-sessions"
# A store larger than this is not kept: real rollouts are a few MB.
RETAINED_SESSION_MAX_BYTES = 512 * 1024 * 1024
# A worker's session id: a Codex thread id as `thread.started` reports it, or an
# agy conversation id as its `init` event does, both lowercase UUIDs.
# `codex exec fork` also takes a thread name, so only this shape is ever passed.
SESSION_ID_PATTERN = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
PARENT_TASK_ID_DESCRIPTION = "For a continue_run follow-up, the task_id of the run it continued; null otherwise."
CONTINUABLE_UNTIL_DESCRIPTION = (
    "Until when (ISO 8601 UTC) continue_run can continue this finished run; null when it cannot (still running, "
    "never kept, expired, or not eligible)."
)


class InvocationRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    # The caller's git worktree, as an absolute path, or ``NO_REPO``. Required:
    # Dobby never infers a repository from its own working directory or the prompt.
    repo_root: str = Field(..., min_length=1)
    files: list[str] = Field(default_factory=list)
    important_context: str | None = None
    timeout_seconds: int = Field(default=DEFAULT_TIMEOUT_SECONDS, ge=MIN_TIMEOUT_SECONDS)
    extra_roots: list[str] = Field(default_factory=list)
    provider: Provider | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    agents: list[ReviewAgent] = Field(default_factory=list)
    danger: bool = DEFAULT_DANGER
    # review only: a git revision; the review covers what changed from the
    # merge base of it and HEAD to the working tree.
    base: str | None = None
    isolation: Isolation = Isolation.NONE
    # A revision for git, which reaches it only after --end-of-options.
    start_point: str | None = None

    @field_validator("base")
    @classmethod
    def check_base(cls, value: str | None) -> str | None:
        """A git revision as the caller typed it, refused before it can reach git as anything but a revision."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("base must not be empty; omit it to review the whole repository")
        if cleaned.startswith("-"):
            raise ValueError("base must not start with '-'")
        if any(character.isspace() or not character.isprintable() for character in cleaned):
            raise ValueError("base must not contain whitespace or control characters")
        if len(cleaned) > REVIEW_BASE_MAX_LENGTH:
            raise ValueError(f"base must be at most {REVIEW_BASE_MAX_LENGTH} characters")
        return cleaned

    @field_validator("start_point")
    @classmethod
    def check_start_point(cls, value: str | None) -> str | None:
        """Strip it; empty means none. NUL, whitespace and a leading ``-`` name no revision Dobby passes to git."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if "\0" in cleaned:
            raise ValueError("start_point must not contain a NUL character")
        if cleaned.startswith("-"):
            raise ValueError("start_point must not start with '-'")
        if any(character.isspace() for character in cleaned):
            raise ValueError("start_point must not contain whitespace")
        return cleaned

    @field_validator("files", "extra_roots")
    @classmethod
    def strip_empty_items(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item and item.strip()]
        return cleaned

    @field_validator("agents", mode="before")
    @classmethod
    def parse_agents(cls, value: object) -> list[ReviewAgent]:
        parsed = parse_review_agents_input(value)
        return [] if parsed is None else parsed

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty")
        return cleaned

    @property
    def no_repo(self) -> bool:
        """Whether the caller asked for a run on files in no repository."""
        return self.repo_root == NO_REPO


class FileDiff(BaseModel):
    """A single file change captured for a Dobby run.

    Field names mirror ACP's `diff` content shape: `path` is absolute, and
    `old_text`/`new_text` are `None` for new and deleted files respectively.
    Serialized with camelCase aliases (`oldText`/`newText`) so downstream
    ACP consumers can pass the payload through unchanged.
    """

    model_config = ConfigDict(populate_by_name=True)

    path: str
    old_text: str | None = Field(default=None, alias="oldText")
    new_text: str | None = Field(default=None, alias="newText")
    truncated: bool = False


class ReviewAgentExecution(BaseModel):
    review_agent: ReviewAgent = Field(
        description="Canonical review lens represented by this task."
    )
    task_name: str = Field(
        ...,
        min_length=1,
        description="Deterministic task name independently correlated with session rollout or transcript evidence.",
    )
    status: ReviewAgentExecutionStatus = Field(
        description="Verified child coverage status; blocked and failed are not usable coverage."
    )
    summary: str = Field(
        ...,
        min_length=1,
        description="Short child-result or failure summary reconstructed from verified evidence.",
    )


class ReviewExecutionManifest(BaseModel):
    protocol: ReviewOrchestrationProtocol = Field(
        description="Orchestration protocol used for the review."
    )
    agents: list[ReviewAgentExecution] = Field(
        description="One ordered entry per requested review lens, including failed or blocked tasks."
    )


class WorkerResult(BaseModel):
    summary: str = Field(..., min_length=1)
    completeness: Completeness
    important_facts: list[str]
    next_steps: list[str]
    files_changed: list[str]
    warnings: list[str]
    refused: bool = False
    file_diffs: list[FileDiff] = Field(default_factory=list)


class ReviewScope(BaseModel):
    """What a review with ``base`` covered: every change from ``merge_base`` to the working tree."""

    base: str = Field(description="The base the caller passed, as given.")
    base_commit: str = Field(description="The commit base named when the run started.")
    merge_base: str = Field(description="The merge base of base and HEAD, the commit the review covers changes from.")
    head_commit: str = Field(description="HEAD when the run started.")
    paths: list[str] = Field(
        default_factory=list,
        description="The paths files narrowed the review to, relative to repo_root; empty for the whole change.",
    )
    changed_files: int | None = Field(
        default=None, ge=0, description="Changed files the review covered, untracked ones included; null before Dobby listed them."
    )
    untracked_files: int | None = Field(
        default=None, ge=0, description="How many of them are untracked, listed by name and read by the reviewer."
    )
    diff_bytes: int | None = Field(default=None, ge=0, description="Size of the diff Dobby gave the reviewers.")
    omitted_patches: list[str] = Field(
        default_factory=list,
        description="Changed files whose patch the diff left out to stay within Dobby's limits; the reviewer read them directly.",
    )


class ReviewDetails(BaseModel):
    requested_review_agents: list[ReviewAgent] = Field(
        default_factory=list,
        description="Raw review lenses supplied by the caller before defaulting and normalization.",
    )
    effective_review_agents: list[ReviewAgent] = Field(
        default_factory=list,
        description="Normalized review lenses actually executed.",
    )
    orchestration_protocol: ReviewOrchestrationProtocol | None = Field(
        default=None,
        description="Multi-agent protocol, or null for a direct zero/one-lens review.",
    )
    execution_evidence: ReviewExecutionEvidence | None = Field(
        default=None,
        description="Evidence source used to establish execution; private Codex session rollouts or agy transcripts are required for verified multi-agent fan-out.",
    )
    execution_manifest: ReviewExecutionManifest | None = Field(
        default=None,
        description="Per-lens execution state reconstructed from verified evidence.",
    )
    manifest_validated: bool = Field(
        default=False,
        description="Integrity signal only: true means the manifest matches evidence, not that every lens completed.",
    )
    coverage_complete: bool | None = Field(
        default=None,
        description="For orchestrated reviews, true only when every selected lens completed; null for direct review.",
    )
    completed_agents: int | None = Field(
        default=None, ge=0, description="Verified completed lens count."
    )
    partial_agents: int | None = Field(
        default=None, ge=0, description="Verified partial lens count."
    )
    blocked_agents: int | None = Field(
        default=None, ge=0, description="Verified blocked lens count."
    )
    failed_agents: int | None = Field(
        default=None, ge=0, description="Verified failed lens count."
    )
    scope: ReviewScope | None = Field(
        default=None,
        description="review with base only: the change the review covered, and which patches its diff left out.",
    )


class GhidraUsageMode(str, Enum):
    NOT_CONFIGURED = "not_configured"
    PRELAUNCH_FAILURE = "prelaunch_failure"
    NO_ACTIVITY = "no_activity"
    STARTUP_ONLY = "startup_only"
    DIRECT_MCP = "direct_mcp"
    HELPER_FALLBACK = "helper_fallback"


class GhidraDetails(BaseModel):
    configured: bool
    mode: GhidraUsageMode
    summary: str
    mcp_calls: list[str] = Field(default_factory=list)
    helper_calls: list[str] = Field(default_factory=list)


class ReverseEngineerDetails(BaseModel):
    ghidra: GhidraDetails | None = None


class TokenUsage(BaseModel):
    input_tokens: int = Field(
        ge=0, description="Every input token the run's model calls sent, those read from the prompt cache included."
    )
    cached_input_tokens: int = Field(ge=0, description="The part of input_tokens read from the provider's prompt cache.")
    output_tokens: int = Field(ge=0, description="Every output token, reasoning included.")
    reasoning_tokens: int | None = Field(
        default=None,
        ge=0,
        description=(
            "The part of output_tokens spent reasoning. Null unless reported for every session counted; agy reports "
            "none for a multi-agent review's reviewers."
        ),
    )


class RunUsageWindow(BaseModel):
    window: str = Field(description="The limit's window: `5h`, `weekly`, or its length.")
    used_percent: int | None = Field(
        default=None,
        description=(
            "Percentage points of this window the run used: what was left before it minus what was left after. "
            "Subscriptions report whole percents, so a short run often shows 0. Null when the window reset during "
            "the run, or when the earlier reading did not include this window."
        ),
    )
    remaining_percent: int = Field(ge=0, le=100, description="How much of the window was left after the run.")
    resets_at: str | None = Field(
        default=None, description="When the window resets, ISO 8601 UTC; null when the provider gives no time."
    )


class RunUsage(BaseModel):
    """What a run used: its share of a subscription's limits, its tokens, and for DeepSeek what they cost."""

    windows: list[RunUsageWindow] | None = Field(
        default=None,
        description=(
            "How much of each of the provider's usage windows the run used: the main figure on a subscription. It "
            "compares Dobby's reading before the run, at most a minute old, with a fresh one taken right after it. "
            "Null when not measured; note says why. The readings are account-wide, so other use of the same account "
            "in that time counts too."
        ),
    )
    note: str | None = Field(
        default=None,
        description=(
            "Why windows is null: the provider is prepaid (DeepSeek), it reports no limits for this sign-in (an "
            "API key), a reading failed or took too long, or Dobby had no reading from just before the run."
        ),
    )
    concurrent_runs: bool = Field(
        default=False,
        description=(
            "True when another run on the same provider in this Dobby server overlapped this one's measurement, so "
            "used_percent includes its use. Only a run that started its worker counts: one that failed its checks "
            "first used nothing. Use of the account elsewhere, such as another Dobby server or your own Codex, "
            "agy or Claude Code sessions, is not detected."
        ),
    )
    tokens: TokenUsage | None = Field(
        default=None,
        description=(
            "Tokens the run used, to size it rather than to bill it: a multi-agent review's reviewers included and a "
            "continue_run follow-up's own use only, never the continued run's; null when the provider reported none, "
            "or when a follow-up's inherited total could not be taken off."
        ),
    )
    cost_usd: float | None = Field(
        default=None,
        description=(
            "DeepSeek only: what tokens cost in US dollars, estimated from DeepSeek's list prices at the time "
            "the run ended; a lower bound while tokens_complete is false. Null for every other provider."
        ),
    )
    tokens_complete: bool = Field(
        default=False,
        description=(
            "False when part of the run could not be counted, so tokens is a lower bound: a run stopped on timeout "
            "or stall, whose last request is never reported; a session or reviewer whose usage could not be read; "
            "or a Gemini or Claude run stopped before its CLI's final result."
        ),
    )


class IsolationDetails(BaseModel):
    worktree_path: str | None = Field(
        description=(
            "Absolute path of the worktree the worker ran in, holding its changes uncommitted; null when Dobby "
            "removed it because the run changed nothing or never started."
        )
    )
    branch: str | None = Field(
        description=(
            "dobby/<task_id>, checked out in the worktree; null when Dobby deleted it. It is still named, with a null "
            "worktree_path, when Dobby removed the worktree but could not delete the branch (a warning says why)."
        )
    )
    start_commit: str = Field(description="The commit the worktree and branch started from.")


class ToolResponse(BaseModel):
    task_id: str = Field(
        description=(
            "Run id, also the name of the run's directory: under .dobby/runs, or for repo_root `no-repo` under "
            ".no-repo-runs in Dobby's private cache directory."
        )
    )
    tool: ToolName
    status: RunStatus
    summary: str = Field(description="The result in brief, or the reason the run failed.")
    completeness: Completeness = Field(description="full, partial, or blocked when there is no usable result.")
    important_facts: list[str] = Field(default_factory=list, description="Findings and evidence.")
    next_steps: list[str] = Field(default_factory=list, description="Suggested follow-up actions.")
    files_changed: list[str] = Field(default_factory=list, description="Files changed during this run.")
    file_diffs: list[FileDiff] = Field(
        default_factory=list, description="One diff per changed file; always empty for read-only tools."
    )
    artifact_paths: dict[str, str] = Field(description="Absolute paths of the run's files, in its run directory.")
    sandbox_violations: list[str] = Field(
        default_factory=list, description="Sandbox or permission problems the run hit, such as denied actions."
    )
    repo_root: str = Field(description="The caller's repository, or `no-repo` for a run on files in no repository.")
    exit_code: int | None = Field(default=None, description="The worker's exit code; null when it never ran.")
    duration_ms: int | None = None
    warnings: list[str] = Field(default_factory=list, description="Caveats that reduce confidence in the result.")
    raw_output_available: bool = Field(
        default=True, description="Whether the worker ran, so stdout.log and stderr.log hold its output."
    )
    provider: Provider
    model: str
    reasoning_effort: str = Field(
        description="Effort in effect; a Codex multi-agent review reports its coordinator's `low`."
    )
    result_state: ResultArtifactState = Field(
        default=ResultArtifactState.FINAL,
        description="final, or placeholder for the stub written at start (left only if the server died).",
    )
    stop_reason: StopReason | None = Field(
        default=None,
        description=(
            "Why the run ended: end_turn, refusal, cancelled, timeout, stall (Codex and DeepSeek only), "
            "sandbox_violation or error."
        ),
    )
    review_details: ReviewDetails | None = Field(
        default=None, description="review only: requested and effective lenses, evidence, and coverage."
    )
    reverse_engineer_details: ReverseEngineerDetails | None = Field(
        default=None, description="reverse_engineer only: whether and how Ghidra was used."
    )
    run_usage: RunUsage | None = Field(
        default=None,
        description=(
            "What the run used: how much of each of a subscription's usage windows it took and the tokens behind "
            "that, or for DeepSeek, which is prepaid, the tokens and their estimated price in cost_usd. Null "
            "when Dobby did not finish reading a launched worker: the run failed before launch, was cancelled, or "
            "failed inside Dobby."
        ),
    )
    isolation: IsolationDetails | None = Field(
        default=None,
        description="build with isolation `worktree` only: where the worker ran and how to take its changes.",
    )
    parent_task_id: str | None = Field(default=None, description=PARENT_TASK_ID_DESCRIPTION)


class AsyncRunHandle(BaseModel):
    task_id: str
    tool: ToolName
    state: AsyncRunState
    summary: str
    repo_root: str = Field(description="The caller's repository, or `no-repo`; pass it back to look the run up.")
    artifact_paths: dict[str, str]
    provider: Provider
    model: str
    reasoning_effort: str
    parent_task_id: str | None = Field(default=None, description=PARENT_TASK_ID_DESCRIPTION)


class RunLookupResponse(BaseModel):
    task_id: str
    state: AsyncRunState = Field(
        description=(
            "running (live in this server), finished (final result available), unknown (no readable final "
            "result, including a run another server is still running, as the summary then says), or not_found."
        )
    )
    summary: str
    repo_root: str = Field(description="The caller's repository, or `no-repo`.")
    provider: Provider | None = None
    tool: ToolName | None = None
    status: RunStatus | None = None
    result_state: ResultArtifactState | None = None
    stop_reason: StopReason | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    result: ToolResponse | None = Field(default=None, description="The final ToolResponse once finished.")
    warnings: list[str] = Field(default_factory=list)
    pending_task_ids: list[str] = Field(
        default_factory=list,
        description="wait_run only: runs still unfinished; pass them back as task_ids until this is empty.",
    )
    parent_task_id: str | None = Field(default=None, description=PARENT_TASK_ID_DESCRIPTION)
    continuable_until: str | None = Field(default=None, description=CONTINUABLE_UNTIL_DESCRIPTION)


class RunSummary(BaseModel):
    task_id: str
    state: AsyncRunState
    summary: str
    repo_root: str
    provider: Provider | None = None
    tool: ToolName | None = None
    status: RunStatus | None = None
    result_state: ResultArtifactState | None = None
    stop_reason: StopReason | None = None
    parent_task_id: str | None = Field(default=None, description=PARENT_TASK_ID_DESCRIPTION)
    continuable_until: str | None = Field(default=None, description=CONTINUABLE_UNTIL_DESCRIPTION)


class RunListResponse(BaseModel):
    repo_root: str
    runs: list[RunSummary] = Field(default_factory=list)


class ModelInfo(BaseModel):
    model: str = Field(description="The value to pass as model.")
    reasoning_efforts: list[str] = Field(description="The reasoning_effort values this model accepts.")
    description: str = Field(
        default="", description="What the model is for, when the provider or its maker says; else its name."
    )
    premium: bool = Field(
        default=False,
        description=(
            "The provider's most capable model, which spends its usage limits fastest. Refused while any of "
            f"the provider's usage windows has under {PREMIUM_USAGE_PERCENT}% left, unless the call sets "
            "allow_premium; a continue_run follow-up keeps its run's model and is never refused for it."
        ),
    )


class UsageWindow(BaseModel):
    window: str = Field(description="The limit's window: `5h`, `weekly`, or its length.")
    remaining_percent: int = Field(ge=0, le=100, description="How much of the limit is left.")
    resets_at: str | None = Field(
        default=None, description="When the window resets, ISO 8601 UTC; null when the provider gives no time."
    )
    model_line: str | None = Field(
        default=None,
        description=(
            "Claude only: the one line of models this window limits, such as `fable`, on top of the others; null "
            "when it limits every model."
        ),
    )


class ProviderUsage(BaseModel):
    windows: list[UsageWindow] = Field(default_factory=list)
    balance: str | None = Field(
        default=None, description="DeepSeek only: the prepaid balance left, such as `20.00 USD`."
    )
    limit_reached: bool = Field(
        default=False,
        description=(
            "A limit, or DeepSeek's balance, is used up: Dobby refuses this provider's runs until it resets or "
            "is topped up."
        ),
    )
    error: str | None = Field(
        default=None, description="Why the usage could not be read; runs then go ahead unchecked."
    )


class ProviderModels(BaseModel):
    provider: Provider
    suggested_model: str | None = Field(
        default=None,
        description=(
            "The model in the user's own CLI settings, else the catalog's first, or for claude Claude Code's own "
            "default; never an older model, and never the premium one while another is offered."
        ),
    )
    models: list[ModelInfo] = Field(default_factory=list)
    default_reasoning_effort: str | None = Field(
        default=None,
        description=(
            "What every tool uses for this provider when a call omits reasoning_effort; null when the "
            "response's top-level defaults apply."
        ),
    )
    error: str | None = Field(default=None, description="Why this provider's catalog could not be read.")
    update_hint: str | None = Field(
        default=None,
        description=(
            "Why a newer model may be missing from models, such as an installed CLI too old for it; tell the "
            "user. Null when nothing suggests one is."
        ),
    )
    usage: ProviderUsage | None = Field(
        default=None,
        description=(
            "The provider's remaining usage limits, read within the last minute; null when it reports none, "
            "as for a CLI signed in with an API key, or Claude Code with CLAUDE_CODE_OAUTH_TOKEN. DeepSeek has a balance instead of windows."
        ),
    )


class ModelListResponse(BaseModel):
    default_reasoning_effort: str = Field(description="Used when a call to any tool but review omits reasoning_effort.")
    review_default_reasoning_effort: str = Field(description="Used when a review call omits reasoning_effort.")
    providers: list[ProviderModels]


class RunArtifacts(BaseModel):
    run_dir: Path
    request_json: Path
    prompt_txt: Path
    stdout_log: Path
    stderr_log: Path
    last_message_txt: Path
    result_json: Path
    output_schema_json: Path
    events_jsonl: Path
    # ``(st_dev, st_ino)`` of the run directory Dobby created, so a write
    # after the worker ran can refuse a directory the worker swapped in. None
    # for a run looked up by task id, which Dobby only reads.
    run_dir_identity: tuple[int, int] | None = None

    def as_public_dict(self) -> dict[str, str]:
        return {
            "run_dir": str(self.run_dir),
            "request_json": str(self.request_json),
            "prompt_txt": str(self.prompt_txt),
            "stdout_log": str(self.stdout_log),
            "stderr_log": str(self.stderr_log),
            "last_message_txt": str(self.last_message_txt),
            "result_json": str(self.result_json),
            "output_schema_json": str(self.output_schema_json),
            "events_jsonl": str(self.events_jsonl),
        }


class WorktreeIsolation(BaseModel):
    """An isolated build: the worker runs in ``worktree``, a new git worktree of ``caller_root``."""

    # The caller's checkout: the run's records, lookups and response live here.
    caller_root: Path
    # ``<caller_root>/.dobby/worktrees/<task id>``, the run's ``repo_root``.
    worktree: Path
    # ``dobby/<task id>``, checked out in ``worktree``.
    branch: str
    # What the caller asked for, ``HEAD`` when it named nothing.
    start_point: str
    # The full commit id ``start_point`` named when the run was resolved.
    start_commit: str


class FollowUp(BaseModel):
    """What a continue_run follow-up continues: the finished run and its worker session."""

    model_config = ConfigDict(extra="forbid")

    parent_task_id: str = Field(..., min_length=1)
    # A Codex thread id, an agy conversation id or a Claude session id.
    session_id: str
    # Gemini only: the conversation's token total when the continued run ended.
    # agy reports a resumed conversation's usage for the whole conversation, so
    # the follow-up's own use is what is left after taking this off.
    parent_usage: TokenUsage | None = None
    # Gemini only: the run that started the conversation. agy runs a resumed
    # conversation's commands in that run's workspace directory, so the
    # follow-up puts it back and works there.
    workspace_task_id: str | None = None
    # No-repo runs only: the files in the follow-up's request that came from
    # the continued run, so that refusing one says the caller never passed it.
    inherited_files: list[str] = Field(default_factory=list)

    @field_validator("session_id")
    @classmethod
    def require_uuid(cls, value: str) -> str:
        # `codex exec fork` also resolves a thread name, so anything but a
        # Codex thread id could pick another session.
        if not SESSION_ID_PATTERN.fullmatch(value):
            raise ValueError("session_id must be a lowercase Codex thread id, agy conversation id or Claude session id")
        return value


class ResolvedInvocation(BaseModel):
    tool: ToolName
    request: InvocationRequest
    requested_timeout_seconds: int
    requested_review_agents: list[ReviewAgent] = Field(default_factory=list)
    repo_root: Path
    provider: Provider
    model: str
    reasoning_effort: str
    sandbox_roots: list[Path] = Field(default_factory=list)
    writable_roots: list[Path] = Field(default_factory=list)
    advisory_read_only_roots: list[Path] = Field(default_factory=list)
    fetchaller_available: bool = False
    ghidra_available: bool = False
    artifacts: RunArtifacts
    # Found before the run started, such as a usage limit running low; every
    # response the run persists carries them.
    launch_warnings: list[str] = Field(default_factory=list)
    # A review with base: the commits it covers, resolved before the run;
    # the run fills in the counts once Dobby has listed the change.
    review_scope: ReviewScope | None = None
    # Set for a build with isolation `worktree`: ``repo_root`` is then the
    # worktree, and ``caller_root`` the caller's checkout.
    isolation: WorktreeIsolation | None = None
    # Set for a continue_run follow-up: the run it continues and that run's session.
    follow_up: FollowUp | None = None

    @property
    def no_repo(self) -> bool:
        """A run on files in no repository: ``repo_root`` is an empty private directory."""
        return self.request.no_repo

    @property
    def caller_root(self) -> RepoRef:
        """What the caller named, which lookups and every response carry.

        The repository's checkout, which holds the run's records: ``repo_root``
        unless the run is isolated. For a no-repo run it is the string
        ``NO_REPO``, not a path, so joining a path onto it raises rather than
        acting on a directory relative to the server's.
        """
        if self.no_repo:
            return NO_REPO
        return self.isolation.caller_root if self.isolation is not None else self.repo_root

    @property
    def named_files(self) -> list[Path]:
        """The files a no-repo run may read, resolved. A repository run's ``files`` are hints, never grants."""
        return [Path(item) for item in self.request.files] if self.no_repo else []

    @property
    def parent_task_id(self) -> str | None:
        return self.follow_up.parent_task_id if self.follow_up is not None else None


class RepoSnapshot(BaseModel):
    head_commit: str | None = None
    dirty_files: list[str] = Field(default_factory=list)
    path_fingerprints: dict[str, str | None] = Field(default_factory=dict)
    # Metadata fingerprints of the files that make git, Codex, Claude Code or
    # Gemini CLI run code outside any sandbox (``repo_state._protected_paths``), by path
    # relative to the repository root, or absolute outside it.
    protected_paths: dict[str, str] = Field(default_factory=dict)
    # Protected paths too large to walk whole; a change past the bound is unseen.
    incomplete_protected_paths: list[str] = Field(default_factory=list)
