from __future__ import annotations

import asyncio
import json
from functools import wraps
from pathlib import Path
from typing import Annotated

from mcp import types as mcp_types
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AfterValidator, BeforeValidator, Field, ValidationError, WithJsonSchema

from dobby_subagent_mcp._version import __version__
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.binaries import worker_binary
from dobby_subagent_mcp.catalog import (
    STARTUP_CATALOG_TIMEOUT_SECONDS,
    CatalogError,
    CatalogService,
    is_premium,
    load_claude_catalog,
    load_codex_catalog,
    load_deepseek_catalog,
    load_gemini_catalog,
)
from dobby_subagent_mcp.models import (
    AsyncRunHandle,
    DEFAULT_DANGER,
    DEFAULT_REASONING_EFFORT,
    PROVIDER_REASONING_EFFORTS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    DEFAULT_WAIT_RUN_TIMEOUT_SECONDS,
    InvocationRequest,
    Isolation,
    Provider,
    MAX_WAIT_RUN_TIMEOUT_SECONDS,
    MIN_TIMEOUT_SECONDS,
    MULTI_AGENT_REVIEW_TIMEOUT_SECONDS,
    NO_REPO,
    NO_REPO_RECORD_TTL_SECONDS,
    RETAINED_SESSION_TTL_SECONDS,
    FollowUp,
    ModelInfo,
    ModelListResponse,
    ProviderModels,
    REVIEW_REASONING_EFFORT,
    SUPPORTED_REVIEW_AGENTS_TEXT,
    ReviewAgent,
    RunListResponse,
    RunLookupResponse,
    ToolName,
    ToolResponse,
    default_reasoning_effort,
    parse_review_agents_input,
)
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import retained_sessions
from dobby_subagent_mcp.ownership import start_startup_sweep
from dobby_subagent_mcp.paths import PathResolutionError, resolve_caller_root
from dobby_subagent_mcp.review_agents import review_agent_assets_root, review_uses_orchestrator
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.runner import DobbyRunner
from dobby_subagent_mcp.usage import (
    LOW_USAGE_PERCENT,
    PREMIUM_USAGE_PERCENT,
    UsageService,
    load_claude_usage,
    load_codex_usage,
    load_deepseek_usage,
    load_gemini_usage,
)
from dobby_subagent_mcp.shutdown import serve_stdio


def _report_input_errors(handler):
    """Keep anticipated caller errors visible on every supported SDK 2.x.

    SDK 2.3 hides unexpected exceptions. Translate only our known input-error
    types into its public ToolError; programming errors retain SDK handling.
    wraps preserves the signature and annotations used to publish tool schemas.
    """
    @wraps(handler)
    async def wrapped(*args, **kwargs):
        try:
            return await handler(*args, **kwargs)
        except (InvocationValidationError, PathResolutionError, ValidationError) as exc:
            raise ToolError(str(exc)) from exc

    return wrapped


def _restore_json_pre_parsed_text(value: object) -> object:
    """Normalise free-text arguments the SDK may have transformed.

    ``FuncMetadata.pre_parse_json`` JSON-decodes any string argument whose
    annotation is not *exactly* ``str`` (python-sdk #3055, present in 1.x and
    2.x). ``ImportantContextParam`` therefore annotates plain ``str`` so the
    pre-parse is skipped and the caller's text arrives byte for byte; see the
    note there. This validator handles what is left: an explicit ``null`` from
    a client following the advertised nullable schema, and a client that sends
    a real JSON object instead of a string.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


# The annotation must stay exactly ``str``. ``pre_parse_json`` rewrites any
# string argument whose annotation is not ``str`` — so ``str | None`` would
# silently turn important_context='{"n": 1e3, "d": 1, "d": 2}' into
# '{"n": 1000.0, "d": 2}' (whitespace collapsed, duplicate key dropped, number
# reformatted, \uXXXX unescaped) and important_context='null' into no argument
# at all. ``WithJsonSchema`` keeps the published wire contract nullable, and
# the ``BeforeValidator`` above maps an explicit null back to "". Callers still
# see the empty string as "no context": ``_request_from_params`` restores None.
ImportantContextParam = Annotated[
    str,
    BeforeValidator(_restore_json_pre_parsed_text),
    WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "null"}]}),
    # Pydantic would otherwise publish the internal "" default. The advertised
    # wire contract must not change just because the annotation did.
    Field(
        json_schema_extra={"default": None},
        description=(
            "Background the worker should treat as high priority: constraints, decisions, prior findings. "
            "Delivered verbatim."
        ),
    ),
]

# Exactly ``str`` for the same reason as ImportantContextParam: the SDK's
# pre-parse would turn base="1234567", an all-digit short commit id, into an
# int and base="null" into no argument. Published as a nullable string;
# ``_request_from_params`` maps the "" default back to None.
BaseParam = Annotated[
    str,
    BeforeValidator(_restore_json_pre_parsed_text),
    WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "null"}]}),
    Field(
        json_schema_extra={"default": None},
        description=(
            "Review only what changed. A git revision in this repository, such as `origin/main`, a branch, a tag "
            "or a commit; Dobby resolves it locally and never fetches. The review covers every change from the "
            "merge base of `base` and HEAD to the working tree: commits, staged, unstaged and untracked files. "
            "Pass `HEAD` to review uncommitted changes only. With `files`, only changes under those paths, which "
            "must be inside repo_root. Dobby lists the changed files and computes a bounded diff itself and gives "
            "them to every reviewer; review_details.scope reports what was covered and which patches were left "
            "out. Only for `review`, or `start_run` with tool `review`; omit it to review the whole repository. "
            f"Not with repo_root `{NO_REPO}`, which has no git history."
        ),
    ),
]

# Every one of these keeps its plain annotation inside Annotated, so the SDK's
# JSON pre-parse treats it exactly as before; only the published schema gains
# a description.
PromptParam = Annotated[
    str,
    Field(description="The task, with one concrete outcome. Make separate calls for unrelated asks."),
]

FilesParam = Annotated[
    list[str] | None,
    Field(
        description=(
            "Files to start from, absolute or relative to repo_root. The worker widens scope only when they are "
            f"not enough; omit for a repository-wide task. With repo_root `{NO_REPO}`, absolute paths of existing "
            "regular files (put folders in extra_roots): Gemini can read only these and extra_roots, none of "
            "which may be in a system temp directory, while Codex's read-only sandbox (DeepSeek's too) and "
            "Claude's shell read whatever they read in a repository run, so there they focus the work and do not "
            "confine it."
        )
    ),
]

ExtraRootsParam = Annotated[
    list[str] | None,
    Field(
        description=(
            "Extra directories the run needs, absolute or relative to repo_root (a relative one must stay inside "
            "it). Read-only tools may read them; build, validate and reverse_engineer may also write them, so "
            "without danger none may hold or lie inside Dobby's private cache directory. With repo_root "
            f"`{NO_REPO}`, absolute paths of existing directories, only ever read."
        )
    ),
]

def _timeout_text(default: str) -> str:
    return (
        f"Run budget in seconds, at least {MIN_TIMEOUT_SECONDS}. Omit it for {default}; a short timeout kills "
        "the run, and Dobby returns as soon as the worker finishes."
    )


TimeoutParam = Annotated[int, Field(description=_timeout_text("the tool default"))]
OptionalTimeoutParam = Annotated[
    int | None,
    Field(
        description=_timeout_text(
            f"the tool default ({MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds for a multi-agent review)"
        )
    ),
]

DangerParam = Annotated[
    bool,
    Field(
        description=(
            "Codex and DeepSeek only, for build and reverse_engineer only: run without a sandbox "
            "(danger-full-access). "
            "Rejected for every other tool and with provider gemini or claude."
        )
    ),
]

IsolationParam = Annotated[
    Isolation,
    Field(
        description=(
            "build only (start_run: tool build). `worktree` runs the worker in a new git worktree, "
            "<repo_root>/.dobby/worktrees/<task_id>, on a new branch dobby/<task_id> at start_point, instead of in "
            "repo_root, which the worker then cannot write. The worktree holds committed files only: uncommitted "
            "changes and ignored files such as .venv and node_modules are not in it, and Git LFS files are "
            "pointers. Dobby leaves the worker's changes uncommitted there; review them, commit in the worktree, "
            "merge the branch, then remove both (see `isolation` in the result). A run that changes nothing leaves "
            "no worktree. `none` edits repo_root itself."
        )
    ),
]

# Plain ``str`` for the reason ImportantContextParam is: any other annotation
# makes the SDK JSON-decode the argument, so an all-digit short commit id such
# as "1234567" would arrive as a number. The published schema stays nullable.
StartPointParam = Annotated[
    str,
    BeforeValidator(_restore_json_pre_parsed_text),
    WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "null"}]}),
    Field(
        json_schema_extra={"default": None},
        description=(
            "With isolation `worktree` only: the commit the worktree starts from, any revision git rev-parse "
            "accepts (branch, tag or commit). Default: repo_root's HEAD."
        ),
    ),
]

TaskIdParam = Annotated[str, Field(description="A task_id returned by start_run or continue_run, or listed by list_runs.")]

ContinuedTaskIdParam = Annotated[
    str,
    Field(
        description=(
            "The finished run to continue: a task_id returned by a worker tool, start_run or continue_run, or "
            "listed by list_runs."
        )
    ),
]

FollowUpPromptParam = Annotated[
    str,
    Field(
        description=(
            "The follow-up, with one concrete outcome. The worker still has the continued run's task, findings "
            "and context."
        )
    ),
]

FollowUpTimeoutParam = Annotated[
    int | None,
    Field(
        description=(
            f"Run budget in seconds, at least {MIN_TIMEOUT_SECONDS}. Omit it for the continued run's tool default; "
            "a short timeout kills the run, and Dobby returns as soon as the worker finishes."
        )
    ),
]

FollowUpReasoningEffortParam = Annotated[
    str | None,
    Field(
        description=(
            "Optional; defaults to the continued run's effort. Must be a level its model accepts (see list_models)."
        )
    ),
]

CONTINUE_RUN_DESCRIPTION = (
    "Continue a finished run with a follow-up prompt. The worker picks up its own earlier session "
    "with the context it already has, instead of starting cold. Starts a new background run and returns its AsyncRunHandle "
    "at once; block with wait_run(task_id=...), peek with get_run, stop with cancel_run. The follow-up keeps the "
    "continued run's tool, provider, model, extra roots, review lens and MCP servers, and is never refused for its "
    "model under low usage, even a premium one. It gets the same sandbox and "
    "protections, recomputed for the repository as it is now, and its parent_task_id names the continued run. A "
    f"run's session is kept for {RETAINED_SESSION_TTL_SECONDS // 3600} hours after the run ends (get_run and "
    "list_runs show continuable_until). Any Dobby server can continue it, any number of times. Each follow-up "
    "starts from that run's own session, so follow-ups of the same run never see each other. These runs cannot be "
    "continued: one still running (or left unfinished by a server that died), one that was cancelled, a multi-agent review, a danger=true run, "
    "a run that ended in sandbox_violation, an isolated build (isolation='worktree'), and a Gemini run that ended on "
    "a timeout or never reported its conversation (a Gemini follow-up needs agy 1.5.25 or newer). A follow-up to build, validate or reverse_engineer sees the "
    "working tree as it is now, the earlier edits included, and its files_changed lists only its own changes. "
    f"A `{NO_REPO}` run is continued with repo_root `{NO_REPO}`; its follow-up keeps the run's files as well as its "
    "extra roots, adds any new files, and is refused if one of the inherited paths is gone."
)


ReviewAgentsParam = Annotated[
    list[ReviewAgent] | None,
    BeforeValidator(parse_review_agents_input),
    Field(
        description=(
            "Review lenses to run. Only used for `review`, or for `start_run` when `tool` is `review`. "
            f"Supported values: {SUPPORTED_REVIEW_AGENTS_TEXT}."
        ),
        examples=[
            ["correctness"],
            ["correctness", "regression", "architecture"],
        ],
    ),
]

# Optional in the published schema on purpose: a missing choice is rejected by
# Dobby with the live options in the message, which a schema error cannot carry.
ProviderParam = Annotated[
    str | None,
    Field(
        description=(
            "REQUIRED. What runs the task: "
            + ", ".join(f"`{p.value}`" for p in Provider)
            + " (`deepseek` is DeepSeek's model in the Codex CLI, `claude` is Claude Code). Any of them works from "
            "any client. There is no default. Call list_models to see current options."
        ),
        examples=[p.value for p in Provider],
    ),
]

ModelParam = Annotated[
    str | None,
    Field(
        description=(
            "REQUIRED. A model ID from the chosen provider's live catalog (for gemini, the model family without "
            "an effort suffix). There is no default. Call list_models for current IDs, the suggested one, and "
            "what each is for. Use the suggested model for most work, builds, reviews and plans included, and a "
            "faster, cheaper one for routine edits. The suggested model is never the premium one while another "
            "is offered. The premium model (marked in "
            "list_models) spends usage fastest: pick it only for the hardest work (tracing a bug across "
            "services, a security review, deep research) or after a cheaper model fell short, never because a "
            "brief asks for the best or strongest. While any of the provider's usage windows has under "
            f"{PREMIUM_USAGE_PERCENT}% left, the premium model is refused unless allow_premium is set. Only the "
            "newest models are offered."
        )
    ),
]

AllowPremiumParam = Annotated[
    bool,
    Field(
        description=(
            "Run the provider's premium model (marked in list_models) even though one of its usage windows has "
            f"under {PREMIUM_USAGE_PERCENT}% left. Set it only when the user asked for that model or a cheaper "
            "model already fell short on this task; otherwise pick a model that is not premium. Has no effect "
            "on other models or with more usage left."
        )
    ),
]

ReasoningEffortParam = Annotated[
    str | None,
    Field(
        description=(
            f"Optional reasoning effort; defaults to `{REVIEW_REASONING_EFFORT}` for review and "
            f"`{DEFAULT_REASONING_EFFORT}` for every other tool, and to "
            f"`{PROVIDER_REASONING_EFFORTS[Provider.DEEPSEEK]}` for every tool with deepseek. Each model lists the levels "
            "it accepts (see list_models). Higher levels reason longer, so they are slower and use more quota. "
            "Following the model makers' guidance: `low` for quick, well-scoped tasks; `medium` for "
            "everyday work, balancing speed and depth; `high` for multi-step work, tracing logic across files, "
            "and reviews or security checks (Google's own default for Gemini Neon and Hydrogen); `xhigh` for "
            "hard problems where `high` falls short; `max` (Codex, DeepSeek, Claude) for the single hardest task, "
            "which most tasks do not need."
        )
    ),
]


def _validate_repo_root_param(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("repo_root must not be empty")
    # Exactly this spelling: anything else is a path, so nobody runs without a repository by accident.
    if normalized != NO_REPO and not Path(normalized).expanduser().is_absolute():
        raise ValueError(f'repo_root must be an absolute path (or "{NO_REPO}")')
    return normalized


RepoRootParam = Annotated[
    str,
    AfterValidator(_validate_repo_root_param),
    Field(
        description=(
            "Absolute path to the top level of the target git worktree, not a directory inside it. "
            "Always pass the caller's active repository root; Dobby deliberately has no implicit repo fallback. "
            "Only for plan, research, brainstorm or review of files outside any repository, pass exactly "
            f"`{NO_REPO}` and name them in files or extra_roots (and use `{NO_REPO}` again to look the run up or "
            "continue it). Never use it for work inside a repository. Any other folder that is not a git "
            "repository is refused: build, validate and reverse_engineer need one, so copy the files into a scratch "
            "git repository, or run `git init` in the folder only if the user wants that."
        )
    ),
]


IgnoredRepoRootParam = Annotated[
    str | None,
    Field(
        description=(
            "Optional and ignored. Model catalogs do not depend on a repository; this is accepted only so "
            "callers that pass repo_root to every Dobby tool are not rejected."
        )
    ),
]


def _assets_root() -> Path:
    return Path(__file__).resolve().parent / "assets"


def _effective_start_run_timeout(
    tool: ToolName,
    timeout_seconds: int | None,
    agents: list[ReviewAgent] | None,
) -> int:
    if timeout_seconds is not None:
        return timeout_seconds
    if tool == ToolName.REVIEW and review_uses_orchestrator(agents):
        return MULTI_AGENT_REVIEW_TIMEOUT_SECONDS
    return DEFAULT_TOOL_TIMEOUT_SECONDS[tool]


# What a mutating tool may not write without danger=true, for every provider:
# Codex's per-run permission profile, agy's deny rules and Claude's sandbox and
# deny rules keep these read-only.
_PROTECTED_PATHS_PHRASE = (
    "git metadata (with git's hooks and template directories, included config files and other worktrees' .git, "
    "wherever they are), .dobby and agent configuration (.codex, .agents, .claude, .gemini, .mcp.json) stay read-only"
)


def _recommended_timeout_phrase(tool: ToolName) -> str:
    """Render a tool's default budget for its published description.

    The number is interpolated from DEFAULT_TOOL_TIMEOUT_SECONDS so the tool
    prose cannot restate a stale value.
    """
    seconds = DEFAULT_TOOL_TIMEOUT_SECONDS[tool]
    if seconds % 60 == 0:
        return f"Recommended timeout: {seconds // 60} minutes ({seconds}s)."
    return f"Recommended timeout: {seconds} seconds."


def _reject_unknown_tool_arguments(server: MCPServer) -> None:
    """Make a misspelled argument an error instead of a silent default.

    The SDK builds each tool's argument model with Pydantic's default
    ``extra="ignore"`` (python-sdk #3067), so a caller who writes ``file=[...]``
    instead of ``files=[...]`` has it dropped and unknowingly gets a whole-repo
    run. Dobby's arguments materially change scope, cost, and permissions, so
    an unknown name should fail loudly. Also republishes each tool's input
    schema so ``additionalProperties: false`` is visible to clients rather than
    only enforced server-side.
    """
    for tool in server._tool_manager.list_tools():
        arg_model = tool.fn_metadata.arg_model
        if arg_model.model_config.get("extra") == "forbid":
            continue
        arg_model.model_config["extra"] = "forbid"
        arg_model.model_rebuild(force=True)
        tool.parameters = arg_model.model_json_schema(by_alias=True)


def create_catalogs() -> CatalogService:
    return CatalogService(
        {
            Provider.CODEX: lambda: load_codex_catalog(worker_binary(Provider.CODEX)),
            Provider.GEMINI: lambda: load_gemini_catalog(worker_binary(Provider.GEMINI)),
            Provider.DEEPSEEK: load_deepseek_catalog,
            Provider.CLAUDE: lambda: load_claude_catalog(worker_binary(Provider.CLAUDE)),
        }
    )


def create_usage() -> UsageService:
    return UsageService(
        {
            Provider.CODEX: lambda: load_codex_usage(worker_binary(Provider.CODEX)),
            Provider.GEMINI: lambda: load_gemini_usage(worker_binary(Provider.GEMINI)),
            Provider.DEEPSEEK: load_deepseek_usage,
            Provider.CLAUDE: lambda: load_claude_usage(worker_binary(Provider.CLAUDE)),
        }
    )


def create_runner(usage: UsageService | None = None) -> DobbyRunner:
    """The runner; with ``usage``, each run's ``run_usage`` also measures its share of the provider's limits."""
    assets_root = _assets_root()
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
        codex_binary=worker_binary(Provider.CODEX),
        agy_binary=worker_binary(Provider.GEMINI),
        claude_binary=worker_binary(Provider.CLAUDE),
        usage=usage,
    )


def _request_from_params(
    *,
    tool: ToolName,
    prompt: str,
    repo_root: str,
    files: list[str] | None = None,
    important_context: ImportantContextParam = "",
    # No default on purpose: every tool passes its own resolved budget, so a
    # fallback here would be unreachable in production yet free to drift.
    timeout_seconds: int,
    extra_roots: list[str] | None = None,
    catalogs: CatalogService,
    provider: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    agents: list[ReviewAgent] | None = None,
    danger: bool = DEFAULT_DANGER,
    base: BaseParam = "",
    isolation: Isolation = Isolation.NONE,
    start_point: StartPointParam = "",
) -> InvocationRequest:
    chosen_provider, chosen_model, chosen_effort = catalogs.choose(
        provider, model, reasoning_effort, default_effort=default_reasoning_effort(tool)
    )
    return InvocationRequest(
        prompt=prompt,
        repo_root=repo_root,
        files=files or [],
        important_context=important_context or None,
        timeout_seconds=timeout_seconds,
        extra_roots=extra_roots or [],
        provider=chosen_provider,
        model=chosen_model,
        # Left unset when the caller did not pass one, so request.json records
        # what was asked and the runner applies the single default.
        reasoning_effort=chosen_effort if reasoning_effort else None,
        agents=agents or [],
        danger=danger,
        # "" is the parameter's stand-in for omitted (see BaseParam).
        base=base or None,
        isolation=isolation,
        # "" is the parameter's stand-in for an omitted or null start_point.
        start_point=start_point or None,
    )


def _progress_token_from_ctx(ctx: Context | None) -> str | int | None:
    if ctx is None or ctx._request_context is None:
        return None
    # MCP SDK 2.x: request `_meta` is a `RequestParamsMeta` TypedDict keyed by
    # the snake_case protocol field, not a model with a camelCase attribute.
    meta = ctx.request_context.meta
    if meta is None:
        return None
    token = meta.get("progress_token")
    if token is None:
        return None
    return token


def _build_event_sink(ctx: Context | None):
    """Return an async sink that forwards ACP events as MCP progress notifications.

    Returns ``None`` when there is no caller-side progressToken, which keeps
    runs silent for clients that never asked for streaming. The full
    structured event lives in ``_meta.acpEvent`` on each notification; the
    short ``message`` field carries a human-readable summary so even clients
    that ignore ``_meta`` see something useful.
    """
    progress_token = _progress_token_from_ctx(ctx)
    if progress_token is None or ctx is None:
        return None

    session = ctx.request_context.session

    async def sink(event: dict, count: int) -> None:
        message = event.get("title") or event.get("type")
        params = mcp_types.ProgressNotificationParams(
            progress_token=progress_token,
            progress=float(count),
            message=message if isinstance(message, str) else None,
            _meta={"acpEvent": event},
        )
        await session.send_notification(mcp_types.ProgressNotification(params=params))

    return sink


def _build_wait_event_sink(ctx: Context | None):
    """Sink for ``wait_run`` — same shape as the worker sink, but tagged per task.

    MCP requires ``progress`` to be strictly monotonic per ``progressToken``.
    A single ``wait_run`` may forward events from multiple background runs,
    each with its own per-run counter starting at 1, so we maintain a
    wait-run-level counter that increments across every event regardless of
    which task it came from.
    """
    progress_token = _progress_token_from_ctx(ctx)
    if progress_token is None or ctx is None:
        return None

    session = ctx.request_context.session
    counter = [0]

    async def sink(event: dict, count: int, task_id: str) -> None:
        counter[0] += 1
        message = event.get("title") or event.get("type")
        params = mcp_types.ProgressNotificationParams(
            progress_token=progress_token,
            progress=float(counter[0]),
            message=message if isinstance(message, str) else None,
            _meta={
                "acpEvent": event,
                "taskId": task_id,
                "perTaskCount": count,
            },
        )
        await session.send_notification(mcp_types.ProgressNotification(params=params))

    return sink


def _non_premium_models(catalogs: CatalogService, provider: Provider) -> list[str]:
    """What a premium request refused for low usage can use instead; empty when the catalog is unreadable."""
    try:
        return catalogs.get(provider).non_premium_models()
    except CatalogError:
        return []


def _list_models(
    catalogs: CatalogService, usage: UsageService, providers: tuple[Provider, ...]
) -> ModelListResponse:
    listed = []
    for provider in providers:
        remaining = usage.get(provider)
        try:
            catalog = catalogs.get(provider)
        except CatalogError as exc:
            listed.append(ProviderModels(provider=provider, error=str(exc), usage=remaining))
            continue
        listed.append(
            ProviderModels(
                provider=provider,
                suggested_model=catalog.suggested_model,
                models=[
                    ModelInfo(
                        model=o.model,
                        reasoning_efforts=list(o.efforts),
                        description=o.purpose or o.description,
                        premium=is_premium(provider, o),
                    )
                    for o in catalog.models
                ],
                default_reasoning_effort=PROVIDER_REASONING_EFFORTS.get(provider),
                update_hint=catalog.update_hint,
                usage=remaining,
            )
        )
    return ModelListResponse(
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        review_default_reasoning_effort=REVIEW_REASONING_EFFORT,
        providers=listed,
    )


def create_server(
    *,
    catalogs: CatalogService | None = None,
    usage: UsageService | None = None,
    advertise_catalog: bool = False,
) -> MCPServer:
    """Build the server.

    ``advertise_catalog`` reads the live catalogs now, concurrently and for at
    most ``STARTUP_CATALOG_TIMEOUT_SECONDS``, so the options appear in the
    server instructions. It runs worker CLIs, so only ``main`` asks for it.
    """
    return _build_server(catalogs=catalogs, usage=usage, advertise_catalog=advertise_catalog)[0]


def _build_server(
    *,
    catalogs: CatalogService | None = None,
    usage: UsageService | None = None,
    advertise_catalog: bool,
) -> tuple[MCPServer, DobbyRunner, BackgroundRunManager]:
    """The server, with the runner and background-run manager that shutdown needs to stop its runs."""
    catalogs = catalogs or create_catalogs()
    # Before the runner, which reads it to measure each run's usage.
    usage = usage or create_usage()
    runner = create_runner(usage)
    options = (
        " Model options when this server started (list_models is current):\n"
        + catalogs.describe_at_startup(STARTUP_CATALOG_TIMEOUT_SECONDS)
        if advertise_catalog
        else ""
    )
    background_runs = BackgroundRunManager(runner)
    server = MCPServer(
        "dobby-subagent-mcp",
        version=__version__,
        instructions=(
            "Delegate one scoped task to a worker: Codex (codex exec), Gemini (Antigravity agy, macOS only), "
            "DeepSeek (its API through codex exec, needs DEEPSEEK_API_KEY) or Claude (claude -p), and get a structured "
            "result. Every provider works from every client, your own brand included: your built-in subagents are "
            "usually simpler for that brand, so use Dobby for its sandbox, a separate worktree or a result to compare "
            "with another provider's. Every worker call and start_run must name provider and model, from list_models; "
            "neither has a default. Pass the absolute path of the "
            "top level of the caller's active git worktree as repo_root on every call except list_models; Dobby "
            "never guesses it. For plan, research, brainstorm or review of files outside a "
            f'repository, pass repo_root="{NO_REPO}" and name them in files or extra_roots; those runs are '
            f"read-only, are looked up with repo_root=\"{NO_REPO}\" in one list shared by all of them, and their "
            f"records are kept {NO_REPO_RECORD_TTL_SECONDS // 86_400} days. Any other folder that is not a git "
            "repository is refused (for work that changes files, copy them into a scratch git repository; run git "
            "init in the user's folder only if they want that). "
            "Use each tool's default timeout_seconds or longer: a short timeout kills the run. Review is direct "
            "with zero or one lens; two or more canonical lenses fan out to one subagent each (codex and gemini "
            "only). Multi-agent start_run defaults to "
            f"{MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds when timeout_seconds is omitted. For long review, "
            "research, build, validate or reverse_engineer work, prefer start_run plus wait_run, and wait for "
            "each start_run to return its task_id before looking that run up; independent start_run calls may "
            "run in parallel. wait_run returns when the first run finishes or its own timeout_seconds elapses; "
            "re-call it as wait_run(task_ids=<the returned pending_task_ids>) until that list is empty. To keep "
            "working instead of blocking, a Claude Code caller can schedule get_run polls with /loop or "
            "ScheduleWakeup. get_run and list_runs peek without blocking and recover task ids after a "
            "caller-side timeout. cancel_run(repo_root, task_id) stops a background run. "
            "A running run accepts no further input. Once a run "
            "has finished, continue_run(repo_root, task_id, prompt) starts a background follow-up in its session "
            f"within {RETAINED_SESSION_TTL_SECONDS // 3600} hours. In "
            "multi-agent review_details, manifest_validated proves the evidence is intact and coverage_complete "
            "proves every lens completed; each reviewer gets its scope from Dobby, not from the parent. "
            "list_models shows each provider's remaining usage limits; a run whose limit is used "
            f"up is refused, and one under {LOW_USAGE_PERCENT}% left carries a warning. "
            "Each catalog marks its premium model, which spends usage fastest: use the suggested model for "
            "most work, a faster, cheaper one for routine edits, and the premium one only for the hardest work. "
            f"While any usage window of its provider has under {PREMIUM_USAGE_PERCENT}% left, a premium run is "
            "refused unless allow_premium is set; a continue_run follow-up keeps its run's model and is never "
            "refused for it. "
            "Every worker response's run_usage reports how much of each usage window the run took, in whole "
            "percents, and the tokens behind it. DeepSeek is prepaid per token: list_models shows its balance, and "
            "run_usage.cost_usd estimates each run's price. "
            "Pass base to review (a git ref such as origin/main, or HEAD for uncommitted changes only) to review "
            "only what changed; every reviewer gets the changed files and a bounded diff from Dobby. "
            # Read-only tools only: two mutating runs in one worktree would
            # each report the other's edits as their own.
            "For a second opinion, start_run the same plan, research, brainstorm or review task once per "
            "provider you want, each with a model from its own catalog, then wait_run(task_ids=[their task_ids]) until "
            "pending_task_ids is empty and compare the results; it spends each provider's usage. "
            "build (and start_run with tool build) accepts isolation='worktree' to work on a new branch in its "
            "own git worktree instead of the caller's checkout; the result's isolation names the worktree and "
            "branch holding the uncommitted changes."
        )
        + options,
    )

    async def _launchable(
        *, allow_premium: bool = False, follow_up: bool = False, **params
    ) -> tuple[InvocationRequest, list[str]]:
        """The caller's request and warnings about its provider's usage.

        Refused when a limit is used up, or when usage is low and the request
        names the premium model without allow_premium. A follow-up keeps the
        model of the run it continues, so it is never refused for that.
        """
        request = await asyncio.to_thread(_request_from_params, catalogs=catalogs, **params)

        def check() -> list[str]:
            provider, model = request.provider, request.model
            if follow_up or provider is None or model is None or not catalogs.is_premium(provider, model):
                return usage.check(request.provider, model=model)
            return usage.check(
                provider,
                model=model,
                premium_model=model,
                alternatives=_non_premium_models(catalogs, provider),
                allow_premium=allow_premium,
            )

        return request, await asyncio.to_thread(check)

    @server.tool(
        name="plan",
        structured_output=True,
        description=(
            "Break down a task and propose a scoped plan. Read-only. "
            f"{_recommended_timeout_phrase(ToolName.PLAN)}"
        ),
    )
    @_report_input_errors
    async def plan(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: TimeoutParam = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.PLAN],
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        ctx: Context | None = None,
    ) -> ToolResponse:
        request, usage_warnings = await _launchable(
            tool=ToolName.PLAN,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
        )
        return await runner.run(ToolName.PLAN, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="research",
        structured_output=True,
        description=(
            "Investigate code, docs and context, and report findings with evidence. Read-only; uses the "
            "fetchaller MCP server for web research when it is configured. "
            f"{_recommended_timeout_phrase(ToolName.RESEARCH)}"
        ),
    )
    @_report_input_errors
    async def research(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: TimeoutParam = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.RESEARCH],
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        ctx: Context | None = None,
    ) -> ToolResponse:
        request, usage_warnings = await _launchable(
            tool=ToolName.RESEARCH,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
        )
        return await runner.run(ToolName.RESEARCH, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="brainstorm",
        structured_output=True,
        description=(
            "Evaluate an idea, scope an MVP, and recommend whether it is worth building. Read-only; uses the "
            "fetchaller MCP server for outside evidence when it is configured. "
            f"{_recommended_timeout_phrase(ToolName.BRAINSTORM)}"
        ),
    )
    @_report_input_errors
    async def brainstorm(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: TimeoutParam = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.BRAINSTORM],
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        ctx: Context | None = None,
    ) -> ToolResponse:
        request, usage_warnings = await _launchable(
            tool=ToolName.BRAINSTORM,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
        )
        return await runner.run(ToolName.BRAINSTORM, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="build",
        structured_output=True,
        description=(
            "Implement a change, run focused verification, and report the changed files with diffs. "
            f"Workspace-write, but {_PROTECTED_PATHS_PHRASE}; commits are forbidden. "
            "isolation='worktree' works on a new branch in a git worktree under .dobby/worktrees instead of "
            "repo_root and leaves the changes there uncommitted for you to review and merge. "
            f"{_recommended_timeout_phrase(ToolName.BUILD)}"
        ),
    )
    @_report_input_errors
    async def build(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: TimeoutParam = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.BUILD],
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        danger: DangerParam = DEFAULT_DANGER,
        isolation: IsolationParam = Isolation.NONE,
        start_point: StartPointParam = "",
        ctx: Context | None = None,
    ) -> ToolResponse:
        request, usage_warnings = await _launchable(
            tool=ToolName.BUILD,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
            danger=danger,
            isolation=isolation,
            start_point=start_point,
        )
        return await runner.run(ToolName.BUILD, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="validate",
        structured_output=True,
        description=(
            "Run the repository's existing build, test or lint commands and report the results. "
            f"Workspace-write so tools can write their outputs, but {_PROTECTED_PATHS_PHRASE}; source edits and "
            "commits are forbidden. "
            f"{_recommended_timeout_phrase(ToolName.VALIDATE)}"
        ),
    )
    @_report_input_errors
    async def validate(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: TimeoutParam = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.VALIDATE],
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        ctx: Context | None = None,
    ) -> ToolResponse:
        request, usage_warnings = await _launchable(
            tool=ToolName.VALIDATE,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
        )
        return await runner.run(ToolName.VALIDATE, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="review",
        structured_output=True,
        description=(
            "Review code, read-only. Zero or one lens reviews directly; two or more canonical lenses fan out "
            "to one specialist subagent per lens (Codex multi-agent v2 or Gemini agy subagents; deepseek and claude "
            "take one lens at most), each given its scope by Dobby through its own private agent definition rather "
            "than by the orchestrating parent. "
            "Dobby builds each lens's manifest entry from private Codex session rollouts or agy transcripts "
            "it verifies itself, and returns only verified child findings. In review_details, "
            "manifest_validated proves the evidence is intact and coverage_complete proves every selected lens "
            f"completed. Defaults to {DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.REVIEW]} seconds, "
            f"or {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds for multi-agent review, "
            "when timeout_seconds is omitted. Pass base (a git ref such as origin/main, or HEAD for uncommitted "
            "changes only) to review only what changed: Dobby lists the changed files and computes a bounded diff "
            "itself, and every reviewer reads them first."
        ),
    )
    @_report_input_errors
    async def review(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: OptionalTimeoutParam = None,
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        agents: ReviewAgentsParam = None,
        base: BaseParam = "",
        ctx: Context | None = None,
    ) -> ToolResponse:
        # Same default as start_run: a multi-agent fan-out through the same
        # orchestrator needs the same budget whichever entry point launched it.
        request, usage_warnings = await _launchable(
            tool=ToolName.REVIEW,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=_effective_start_run_timeout(
                ToolName.REVIEW, timeout_seconds, agents
            ),
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
            agents=agents,
            base=base,
        )
        return await runner.run(ToolName.REVIEW, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="reverse_engineer",
        structured_output=True,
        description=(
            "Investigate binaries with reverse-engineering tooling, using the Ghidra MCP server when it is "
            "configured; reverse_engineer_details.ghidra reports what was used. "
            f"Workspace-write, but {_PROTECTED_PATHS_PHRASE}. "
            f"{_recommended_timeout_phrase(ToolName.REVERSE_ENGINEER)}"
        ),
    )
    @_report_input_errors
    async def reverse_engineer(
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: TimeoutParam = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.REVERSE_ENGINEER],
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        danger: DangerParam = DEFAULT_DANGER,
        ctx: Context | None = None,
    ) -> ToolResponse:
        request, usage_warnings = await _launchable(
            tool=ToolName.REVERSE_ENGINEER,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
            danger=danger,
        )
        return await runner.run(ToolName.REVERSE_ENGINEER, request, event_sink=_build_event_sink(ctx), warnings=usage_warnings)

    @server.tool(
        name="start_run",
        structured_output=True,
        description=(
            "Start any worker tool in the background, with that tool's parameters, and return at once with a "
            "task_id (an AsyncRunHandle). Wait for this call to return before looking the run up; independent "
            "start_run calls may run in parallel. Then use wait_run(task_id=...) for one run or "
            "wait_run(task_ids=[...]) to be woken by whichever finishes first, get_run or list_runs for a "
            "non-blocking peek, and cancel_run to stop it. An omitted timeout_seconds means the tool's own "
            f"default. Multi-agent review defaults to {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds. "
            "For a second opinion from another provider, start the same plan, research, brainstorm or review "
            "task once with each provider and pass their task_ids to wait_run. With tool review, base reviews only "
            "what changed from a git ref such as origin/main, or uncommitted changes with HEAD."
        ),
    )
    @_report_input_errors
    async def start_run(
        tool: Annotated[ToolName, Field(description="The worker tool to run in the background.")],
        prompt: PromptParam,
        repo_root: RepoRootParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: OptionalTimeoutParam = None,
        extra_roots: ExtraRootsParam = None,
        provider: ProviderParam = None,
        model: ModelParam = None,
        reasoning_effort: ReasoningEffortParam = None,
        allow_premium: AllowPremiumParam = False,
        agents: ReviewAgentsParam = None,
        danger: DangerParam = DEFAULT_DANGER,
        base: BaseParam = "",
        isolation: IsolationParam = Isolation.NONE,
        start_point: StartPointParam = "",
        ctx: Context | None = None,
    ) -> AsyncRunHandle:
        effective_timeout_seconds = _effective_start_run_timeout(
            tool,
            timeout_seconds,
            agents,
        )
        request, usage_warnings = await _launchable(
            tool=tool,
            provider=provider,
            prompt=prompt,
            repo_root=repo_root,
            files=files,
            important_context=important_context,
            timeout_seconds=effective_timeout_seconds,
            extra_roots=extra_roots,
            model=model,
            reasoning_effort=reasoning_effort,
            allow_premium=allow_premium,
            agents=agents,
            danger=danger,
            base=base,
            isolation=isolation,
            start_point=start_point,
        )
        spec = await runner.prepare_async(tool, request, warnings=usage_warnings)
        return background_runs.start(spec)

    @server.tool(name="continue_run", structured_output=True, description=CONTINUE_RUN_DESCRIPTION)
    @_report_input_errors
    async def continue_run(
        repo_root: RepoRootParam,
        task_id: ContinuedTaskIdParam,
        prompt: FollowUpPromptParam,
        files: FilesParam = None,
        important_context: ImportantContextParam = "",
        timeout_seconds: FollowUpTimeoutParam = None,
        reasoning_effort: FollowUpReasoningEffortParam = None,
        ctx: Context | None = None,
    ) -> AsyncRunHandle:
        resolved_repo_root = resolve_caller_root(repo_root)
        active = runner.active_run(task_id)
        running = background_runs.is_running(resolved_repo_root, task_id) or (
            # A run of the other kind, repository or no-repo, is never visible here.
            active is not None and active.spec.no_repo == (resolved_repo_root == NO_REPO)
        )
        try:
            record = await asyncio.to_thread(
                retained_sessions.load_or_explain, task_id, resolved_repo_root, running=running
            )
        except retained_sessions.NotContinuable as exc:
            raise InvocationValidationError(str(exc)) from None
        # Opportunistic, off the loop: expired stores go even on a server that never restarts.
        await asyncio.to_thread(retained_sessions.sweep_quietly)
        # Only what the kept session records is inherited; everything else,
        # the sandbox, protections and MCP servers included, is resolved again.
        request, usage_warnings = await _launchable(
            tool=record.tool,
            provider=record.provider.value,
            model=record.model,
            reasoning_effort=reasoning_effort or record.reasoning_effort,
            follow_up=True,
            prompt=prompt,
            repo_root=repo_root,
            # A no-repo run's files are what it was allowed to read, so its
            # follow-up reads them again; a repository run's were only hints.
            files=files if record.files is None else [*record.files, *(files or [])],
            important_context=important_context,
            timeout_seconds=(
                timeout_seconds if timeout_seconds is not None else DEFAULT_TOOL_TIMEOUT_SECONDS[record.tool]
            ),
            extra_roots=record.extra_roots,
            agents=record.agents,
            danger=False,
        )
        spec = await runner.prepare_async(
            record.tool,
            request,
            warnings=usage_warnings,
            follow_up=FollowUp(
                parent_task_id=task_id,
                session_id=record.session_id,
                parent_usage=record.usage,
                workspace_task_id=record.workspace_task_id,
                inherited_files=record.files or [],
            ),
        )
        return background_runs.start(spec)

    @server.tool(
        name="list_models",
        structured_output=True,
        description=(
            "List each provider's models, their reasoning efforts and the suggested model, read live from "
            "`codex debug models`, `agy models`, DeepSeek's API and Claude Code, and cached for 10 minutes. Only the "
            "newest models are offered; "
            "each model's description says what it is for, and update_hint says when the installed CLI may be too old "
            "for a newer one. usage gives each provider's remaining 5-hour and "
            "weekly limits, or DeepSeek's prepaid balance, read within the last minute; Dobby refuses a run on a "
            "provider whose limit or balance is used up, so choose one with room. Each model's premium flag marks the provider's most capable model, "
            f"which spends usage fastest and is refused while any window has under {PREMIUM_USAGE_PERCENT}% left "
            "unless the call sets allow_premium. Use list_models to choose provider and model for a worker tool or start_run. A "
            "provider whose catalog cannot be read reports why in error."
        ),
    )
    @_report_input_errors
    async def list_models(
        provider: Annotated[
            str | None,
            Field(description="`codex`, `gemini`, `deepseek` or `claude` to list one provider; omit for all."),
        ] = None,
        repo_root: IgnoredRepoRootParam = None,
    ) -> ModelListResponse:
        wanted = catalogs.providers
        if provider:
            wanted = (catalogs.resolve_provider(provider, show_options=False),)
        return await asyncio.to_thread(_list_models, catalogs, usage, wanted)

    @server.tool(
        name="get_run",
        structured_output=True,
        description=(
            "Non-blocking: return a run's state (running, finished, unknown or not_found) and, once finished, "
            "its final ToolResponse in result. Reads .dobby/runs when the run is not live in this server, so it "
            "also recovers results after a blocking call timed out or the server restarted. A run another server "
            "is still running is unknown, and its summary says so. parent_task_id names the run a continue_run "
            "follow-up continued, and continuable_until says until when continue_run can "
            f"continue a finished run (null when it cannot). repo_root `{NO_REPO}` reads the records of no-repo "
            f"runs, kept {NO_REPO_RECORD_TTL_SECONDS // 86_400} days in Dobby's private cache directory."
        ),
    )
    @_report_input_errors
    async def get_run(
        task_id: TaskIdParam,
        repo_root: RepoRootParam,
        ctx: Context | None = None,
    ) -> RunLookupResponse:
        resolved_repo_root = resolve_caller_root(repo_root)
        return background_runs.get(resolved_repo_root, task_id)

    @server.tool(
        name="wait_run",
        structured_output=True,
        description=(
            "Call after start_run to block until a background run finishes. Pass task_id for one run, "
            "task_ids=[...] to return when the FIRST of several finishes, or neither to wait on every run "
            "live for the repo when called. Returns the get_run shape: on completion, state finished with "
            "the run's final ToolResponse in result and pending_task_ids naming the others still running; on "
            "timeout, state running with pending_task_ids, so call wait_run(task_ids=pending_task_ids) again "
            "until it is empty. A run not live in this server is answered from its artifacts at once. Runs "
            "are shielded from the waiter, so a cancelled or timed-out wait loses nothing. "
            f"Default {DEFAULT_WAIT_RUN_TIMEOUT_SECONDS}s ({DEFAULT_WAIT_RUN_TIMEOUT_SECONDS // 60} min); "
            f"clamped to [1, {MAX_WAIT_RUN_TIMEOUT_SECONDS:_}s / ~{MAX_WAIT_RUN_TIMEOUT_SECONDS / 3600:.1f}h], "
            "matching Claude Code's MCP_TOOL_TIMEOUT default. Keep timeout_seconds below your MCP client's "
            "tools/call ceiling: Claude Code's is ~28h; Codex CLI's is 300s unless "
            "[mcp_servers.<id>].tool_timeout_sec raises it; other clients vary."
        ),
    )
    @_report_input_errors
    async def wait_run(
        repo_root: RepoRootParam,
        task_id: Annotated[str | None, Field(description="One run to wait for.")] = None,
        task_ids: Annotated[
            list[str] | None,
            Field(description="Several runs; returns when the first finishes. Not with task_id, and not empty."),
        ] = None,
        timeout_seconds: Annotated[
            int,
            Field(
                description=(
                    f"Seconds to block before returning a running lookup; clamped to 1 to "
                    f"{MAX_WAIT_RUN_TIMEOUT_SECONDS}."
                )
            ),
        ] = DEFAULT_WAIT_RUN_TIMEOUT_SECONDS,
        ctx: Context | None = None,
    ) -> RunLookupResponse:
        resolved_repo_root = resolve_caller_root(repo_root)
        clamped = max(1, min(int(timeout_seconds), MAX_WAIT_RUN_TIMEOUT_SECONDS))
        return await background_runs.wait(
            resolved_repo_root,
            task_id=task_id,
            task_ids=task_ids,
            timeout_seconds=clamped,
            event_sink=_build_wait_event_sink(ctx),
        )

    @server.tool(
        name="cancel_run",
        structured_output=True,
        description=(
            "Cancel a background run this server started with start_run or continue_run: stops its worker and "
            "everything the worker started, writes a final result with status error and stop_reason cancelled, removes "
            "its private runtime, and returns the run as get_run would. Cancelling an unknown or already "
            "finished run changes nothing and says so in warnings."
        ),
    )
    @_report_input_errors
    async def cancel_run(
        task_id: Annotated[str, Field(description="The task_id start_run or continue_run returned for the run to stop.")],
        repo_root: RepoRootParam,
        ctx: Context | None = None,
    ) -> RunLookupResponse:
        resolved_repo_root = resolve_caller_root(repo_root)
        return await background_runs.cancel(resolved_repo_root, task_id)

    @server.tool(
        name="list_runs",
        structured_output=True,
        description=(
            "List a repository's most recent runs from .dobby/runs (kept 30 days), newest start first, with each run's task_id, "
            "provider, tool, state, status, stop_reason, summary, parent_task_id (the run a follow-up continued) "
            "and continuable_until (until when continue_run can continue it). Use it to recover a task_id after "
            f"a caller-side timeout. repo_root `{NO_REPO}` lists no-repo runs: every one of this user, from any "
            f"client or session, in one list, kept {NO_REPO_RECORD_TTL_SECONDS // 86_400} days."
        ),
    )
    @_report_input_errors
    async def list_runs(
        repo_root: RepoRootParam,
        limit: Annotated[int, Field(description="How many runs to return.")] = 10,
        ctx: Context | None = None,
    ) -> RunListResponse:
        resolved_repo_root = resolve_caller_root(repo_root)
        return background_runs.list(resolved_repo_root, limit=limit)

    _reject_unknown_tool_arguments(server)
    return server, runner, background_runs


app = create_server()


def main() -> None:
    # Orphans of servers that died without cleaning up, in the background so
    # initialize never waits for it.
    start_startup_sweep(paths_module.private_runtime_base())
    server, runner, background_runs = _build_server(advertise_catalog=True)
    serve_stdio(server, runner, background_runs)


if __name__ == "__main__":
    main()
