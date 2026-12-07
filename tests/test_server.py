import asyncio
from pathlib import Path
import subprocess

import pytest
from pydantic import ValidationError
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dobby_subagent_mcp import __version__
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.catalog import Catalog, CatalogService, ModelOption
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import DEFAULT_TOOL_TIMEOUT_SECONDS, InvocationRequest, Provider, ReviewAgent, ToolName
from conftest import static_catalogs
from dobby_subagent_mcp.server import (
    _effective_start_run_timeout,
    _report_input_errors,
    _request_from_params,
    create_runner,
    create_server,
)


def test_server_exposes_exactly_fourteen_tools() -> None:
    server = create_server()
    tools = sorted(server._tool_manager.list_tools(), key=lambda tool: tool.name)
    tool_names = [tool.name for tool in tools]

    assert tool_names == [
        "brainstorm",
        "build",
        "cancel_run",
        "continue_run",
        "get_run",
        "list_models",
        "list_runs",
        "plan",
        "research",
        "reverse_engineer",
        "review",
        "start_run",
        "validate",
        "wait_run",
    ]
    assert all(tool.description for tool in tools)
    assert all(tool.output_schema for tool in tools)


def test_continue_run_takes_only_the_follow_up_and_inherits_the_rest() -> None:
    """A follow-up may change neither its tool, provider, model, roots, lenses nor sandbox."""
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    schema = tools["continue_run"].parameters

    assert set(schema["properties"]) == {
        "repo_root", "task_id", "prompt", "files", "important_context", "timeout_seconds", "reasoning_effort",
    }
    assert set(schema["required"]) == {"repo_root", "task_id", "prompt"}
    assert schema["additionalProperties"] is False
    for absent in ("danger", "provider", "model", "tool", "agents", "extra_roots"):
        assert absent not in schema["properties"], absent
    assert schema["properties"]["timeout_seconds"].get("default") is None
    assert tools["continue_run"].output_schema == tools["start_run"].output_schema


def test_server_advertises_dobby_distribution_version() -> None:
    server = create_server()

    assert __version__ != "0.0.0+unknown"
    assert server.version == __version__


def test_review_and_start_run_document_supported_review_agents() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    expected_agents = [agent.value for agent in ReviewAgent]

    for tool_name in ("review", "start_run"):
        schema = tools[tool_name].parameters
        agents_schema = schema["properties"]["agents"]

        assert schema["$defs"]["ReviewAgent"]["enum"] == expected_agents
        assert agents_schema["description"].startswith("Review lenses to run.")
        assert "Supported values: generalist, security, performance, architecture, correctness, ux, regression." in agents_schema["description"]
        assert agents_schema["examples"] == [
            ["correctness"],
            ["correctness", "regression", "architecture"],
        ]

    review_output = tools["review"].output_schema
    assert review_output is not None
    review_details = review_output["$defs"]["ReviewDetails"]["properties"]
    assert "Integrity signal only" in review_details["manifest_validated"]["description"]
    assert "every selected lens completed" in review_details["coverage_complete"]["description"]
    assert "Verified completed lens count" in review_details["completed_agents"]["description"]


def test_every_tool_requires_repo_root() -> None:
    server = create_server()

    for tool in server._tool_manager.list_tools():
        if tool.name == "list_models":
            # Reads the worker CLIs' catalogs; it touches no repository, so it
            # accepts repo_root but neither requires nor uses it.
            assert "repo_root" not in tool.parameters.get("required", [])
            assert "ignored" in tool.parameters["properties"]["repo_root"]["description"]
            continue
        assert "repo_root" in tool.parameters["required"], tool.name
        repo_root_schema = tool.parameters["properties"]["repo_root"]
        assert repo_root_schema["type"] == "string"
        assert "Always pass the caller's active repository root" in repo_root_schema["description"]


@pytest.mark.asyncio
async def test_tool_boundary_rejects_missing_repo_root_before_creating_artifacts(
    tmp_path: Path,
) -> None:
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]

    with pytest.raises(ToolError, match=r"repo_root\s+Field required"):
        await plan_tool.run({"prompt": "plan it"}, Context())
    assert not (tmp_path / ".dobby").exists()


@pytest.mark.asyncio
async def test_tool_boundary_rejects_relative_repo_root() -> None:
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]

    with pytest.raises(ToolError, match="repo_root must be an absolute path"):
        await plan_tool.run({"prompt": "plan it", "repo_root": "../wrong-repo"}, Context())


def test_create_runner_prefers_explicit_codex_binary_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CODEX_BINARY", "/tmp/custom-codex")

    runner = server_module.create_runner()

    assert runner.codex_binary == "/tmp/custom-codex"
    assert runner.prompts.prompts_root.exists()
    assert runner.worker_schema_path.exists()
    assert runner.review_agents_root.exists()


def test_create_runner_uses_packaged_assets() -> None:
    runner = server_module.create_runner()
    # Resolve against the imported package rather than the source tree so this
    # also holds when the tests run against an installed wheel.
    assets_root = Path(server_module.__file__).resolve().parent / "assets"

    assert runner.prompts.prompts_root == assets_root / "prompts"
    assert runner.worker_schema_path == assets_root / "schemas" / "worker-output.schema.json"
    assert runner.review_agents_root == assets_root / "codex_agents"


def test_review_tool_defaults_multi_agent_to_the_same_budget_as_start_run() -> None:
    """review(agents=[a, b]) must not get half the budget start_run gives it.

    The two entry points drive the same orchestrator over the same work, so a
    hardcoded 600s default on the direct tool silently halved multi-agent
    reviews launched that way.
    """
    assert _effective_start_run_timeout(
        ToolName.REVIEW,
        None,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    ) == 1200

    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]
    timeout_schema = review_tool.parameters["properties"]["timeout_seconds"]
    # No pinned 600: the tool resolves the default through the shared helper.
    assert timeout_schema.get("default") is None


def test_start_run_defaults_multi_agent_review_to_twenty_minutes() -> None:
    assert _effective_start_run_timeout(
        ToolName.REVIEW,
        None,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    ) == 1200
    assert _effective_start_run_timeout(
        ToolName.REVIEW,
        None,
        [ReviewAgent.CORRECTNESS],
    ) == DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.REVIEW]
    assert _effective_start_run_timeout(
        ToolName.REVIEW,
        777,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    ) == 777


@pytest.mark.asyncio
async def test_review_tool_boundary_rejects_invalid_agents(tmp_path: Path) -> None:
    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]

    with pytest.raises(ToolError, match="Unsupported review agents: bogus"):
        await review_tool.run(
            {"prompt": "review it", "repo_root": str(tmp_path), "agents": ["bogus"]},
            Context(),
        )


@pytest.mark.asyncio
async def test_start_run_tool_boundary_rejects_agents_for_non_review_tools(tmp_path: Path) -> None:
    server = create_server()
    start_run_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["start_run"]

    with pytest.raises(ToolError, match="agents is only supported when tool=review"):
        await start_run_tool.run(
            {
                "tool": "plan",
                "prompt": "plan it",
                "repo_root": str(tmp_path),
                "provider": "codex",
                "model": "test-model",
                "agents": ["security"],
            },
            Context(),
        )


@pytest.mark.parametrize("tool", list(ToolName))
def test_danger_is_accepted_only_for_build_and_reverse_engineer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: ToolName
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    request = InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo), danger=True)

    if tool in (ToolName.BUILD, ToolName.REVERSE_ENGINEER):
        assert create_runner().prepare(tool, request).request.danger is True
    else:
        with pytest.raises(InvocationValidationError, match="danger is only supported for build and reverse_engineer"):
            create_runner().prepare(tool, request)
        assert not (repo / ".dobby").exists()


@pytest.mark.asyncio
async def test_start_run_rejects_danger_for_a_tool_that_cannot_use_it(tmp_path: Path) -> None:
    server = create_server()
    start_run_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["start_run"]

    with pytest.raises(ToolError, match="danger is only supported for build and reverse_engineer"):
        await start_run_tool.run(
            {
                "tool": "validate",
                "prompt": "check it",
                "repo_root": str(tmp_path),
                "provider": "codex",
                "model": "test-model",
                "danger": True,
            },
            Context(),
        )


@pytest.mark.parametrize("tool", [ToolName.BUILD, ToolName.VALIDATE])
def test_gemini_still_rejects_danger(tmp_path: Path, tool: ToolName) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    request = InvocationRequest(provider="gemini", model="gemini-test", prompt="p", repo_root=str(repo), danger=True)

    with pytest.raises(InvocationValidationError, match="danger is"):
        create_runner().prepare(tool, request)
    assert not (repo / ".dobby").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    ["plan", "research", "brainstorm", "build", "validate", "review",
     "reverse_engineer", "start_run", "get_run", "wait_run", "list_runs", "cancel_run", "continue_run"],
)
async def test_every_tool_preserves_repo_validation_errors(name: str, tmp_path: Path) -> None:
    server = create_server()
    tool = {tool.name: tool for tool in server._tool_manager.list_tools()}[name]
    # Mutation runs put pytest's basetemp inside a real git worktree, so an
    # existing tmp_path may itself be a valid repo. A missing path always fails
    # before a worker can launch, regardless of the test runner's directory.
    arguments = {"repo_root": str(tmp_path / "missing")}
    if name in {tool.value for tool in ToolName} or name == "start_run":
        arguments["prompt"] = "inspect"
    if name == "start_run":
        arguments["tool"] = "plan"
    if "prompt" in arguments:
        arguments.update(provider="codex", model="test-model")
    if name in {"get_run", "cancel_run", "continue_run"}:
        arguments["task_id"] = "missing"
    if name == "continue_run":
        arguments["prompt"] = "follow up"

    with pytest.raises(ToolError, match="Repo root does not exist"):
        await tool.run(arguments, Context())
    assert not (tmp_path / ".dobby").exists()


@pytest.mark.asyncio
async def test_tool_boundary_preserves_request_model_validation_errors(tmp_path: Path) -> None:
    server = create_server()
    plan = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]
    with pytest.raises(ToolError, match="reasoning_effort"):
        await plan.run(
            {"prompt": "inspect", "repo_root": str(tmp_path), "provider": "codex", "model": "test-model",
             "reasoning_effort": "bogus"},
            Context(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
async def test_input_error_adapter_leaves_programming_errors_to_the_sdk(error_type) -> None:
    error = error_type("unexpected internal failure")

    @_report_input_errors
    async def fail():
        raise error

    with pytest.raises(error_type) as caught:
        await fail()
    assert caught.value is error


@pytest.mark.parametrize(
    "raw",
    [
        # Controls. These survive even the buggy annotation — a top-level
        # scalar is skipped by pre_parse_json outright (`true` included, since
        # bool is a subclass of int), and these containers happen to round-trip
        # through json.dumps unchanged. They must keep passing.
        '{"ticket": "ABC-1"}',
        "[1, 2, 3]",
        "plain prose",
        "42",
        "true",
        '{"deep": {"tab": "a\\tb"}}',
        # Discriminators. Each is corrupted by a decode/re-encode round trip,
        # so each fails if the annotation ever stops being exactly `str`.
        '{\n  "pretty": true\n}',  # layout collapsed onto one line
        '{"n": 1e3}',  # 1e3 reformatted to 1000.0
        '{"d": 1, "d": 2}',  # duplicate key silently dropped
        '{"accent": "caf\\u00e9"}',  # \uXXXX unescaped to a literal é
        "null",  # decodes to None, i.e. the argument vanishes entirely
    ],
)
def test_important_context_reaches_the_worker_byte_for_byte(raw: str) -> None:
    """Context text must arrive exactly as the caller wrote it.

    ``FuncMetadata.pre_parse_json`` JSON-decodes any string argument whose
    annotation is not exactly ``str`` (python-sdk #3055). Under an optional
    ``str | None`` annotation that silently rewrote the caller's text —
    collapsing layout, reformatting numbers, dropping duplicate keys,
    unescaping ``\\uXXXX`` — and turned the literal text ``null`` into no
    argument at all. ``ImportantContextParam`` annotates plain ``str`` so the
    pre-parse never fires.
    """
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]
    metadata = plan_tool.fn_metadata

    pre_parsed = metadata.pre_parse_json(
        {"prompt": "do it", "repo_root": "/tmp/repo", "important_context": raw}
    )
    arguments = metadata.arg_model.model_validate(pre_parsed)

    assert arguments.important_context == raw


def test_absent_important_context_is_none_not_empty_string() -> None:
    """The empty-string default must not reach the worker as context.

    ``ImportantContextParam`` defaults to "" so its annotation can stay exactly
    ``str``; downstream still expects ``None`` when the caller passed nothing,
    including when a client sends an explicit ``null``.
    """
    assert (
        _request_from_params(
            catalogs=static_catalogs(), tool=ToolName.PLAN, provider="codex", model="test-model",
            prompt="p", repo_root="/tmp/repo", timeout_seconds=600
        ).important_context
        is None
    )
    assert (
        _request_from_params(
            catalogs=static_catalogs(), tool=ToolName.PLAN, provider="codex", model="test-model",
            prompt="p", repo_root="/tmp/repo", timeout_seconds=600, important_context=""
        ).important_context
        is None
    )
    assert (
        _request_from_params(
            catalogs=static_catalogs(), tool=ToolName.PLAN, provider="codex", model="test-model",
            prompt="p",
            repo_root="/tmp/repo",
            timeout_seconds=600,
            important_context="ticket ABC-1",
        ).important_context
        == "ticket ABC-1"
    )


def test_an_omitted_effort_is_checked_against_the_tools_own_default() -> None:
    """Review defaults to `high`, so a model without it needs an explicit effort there."""
    catalogs = CatalogService(
        {Provider.CODEX: lambda: Catalog(Provider.CODEX, (ModelOption("m", ("low", "medium"), ""),), "m")}
    )

    def request(tool: ToolName, effort: str | None = None) -> InvocationRequest:
        return _request_from_params(
            catalogs=catalogs, tool=tool, provider="codex", model="m", reasoning_effort=effort,
            prompt="p", repo_root="/tmp/repo", timeout_seconds=600,
        )

    with pytest.raises(InvocationValidationError, match=r"`high` \(the default\). Supported: `low`, `medium`"):
        request(ToolName.REVIEW)
    # Left unset so request.json records what was asked; the runner applies the default.
    assert request(ToolName.PLAN).reasoning_effort is None
    assert request(ToolName.REVIEW, "medium").reasoning_effort == "medium"


def test_explicit_null_important_context_is_accepted_over_the_wire() -> None:
    """The published schema is nullable, so an explicit null must validate."""
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]
    metadata = plan_tool.fn_metadata

    pre_parsed = metadata.pre_parse_json(
        {"prompt": "do it", "repo_root": "/tmp/repo", "important_context": None}
    )
    arguments = metadata.arg_model.model_validate(pre_parsed)

    assert arguments.important_context == ""


def test_important_context_schema_is_still_a_nullable_string() -> None:
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]

    schema = plan_tool.parameters["properties"]["important_context"]

    assert schema["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert schema["default"] is None


def test_misspelled_tool_argument_is_rejected_not_silently_dropped() -> None:
    """A typo must not silently change the scope of a run.

    The SDK builds argument models with Pydantic's default extra="ignore"
    (python-sdk #3067), so `file=[...]` instead of `files=[...]` was dropped and
    the caller unknowingly got a whole-repo run instead of a scoped one.
    """
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]
    arg_model = plan_tool.fn_metadata.arg_model

    with pytest.raises(ValidationError) as excinfo:
        arg_model.model_validate(
            {"prompt": "review it", "repo_root": "/tmp/repo", "file": ["a.py"]}
        )
    assert "file" in str(excinfo.value)

    # The correctly spelled argument still works.
    parsed = arg_model.model_validate(
        {"prompt": "review it", "repo_root": "/tmp/repo", "files": ["a.py"]}
    )
    assert parsed.files == ["a.py"]


def test_every_tool_publishes_that_it_rejects_unknown_arguments() -> None:
    server = create_server()

    for tool in server._tool_manager.list_tools():
        assert tool.fn_metadata.arg_model.model_config["extra"] == "forbid", tool.name
        # Clients see the constraint rather than only hitting it server-side.
        assert tool.parameters.get("additionalProperties") is False, tool.name
        # Hardening must not disturb the published argument surface.
        assert "repo_root" in tool.parameters["properties"], tool.name
        assert "ctx" not in tool.parameters["properties"], tool.name


def test_hardening_republishes_each_argument_under_the_name_clients_send() -> None:
    """The SDK stores an argument that shadows a BaseModel method under another
    field name (``json`` becomes ``field_json``, aliased back to ``json``). None
    of Dobby's arguments does today; the republished schema must still name such
    an argument as the SDK published it, gaining only ``additionalProperties``."""
    server = MCPServer("probe")

    @server.tool()
    def probe(json: str, repo_root: str) -> str:
        return json

    (tool,) = server._tool_manager.list_tools()
    published = dict(tool.parameters)

    server_module._reject_unknown_tool_arguments(server)

    assert tool.parameters == {**published, "additionalProperties": False}
    assert set(tool.parameters["properties"]) == {"json", "repo_root"}


def test_get_logger_does_not_reset_an_explicitly_configured_level() -> None:
    """Fetching a logger must not silently turn debug logging back off.

    get_logger() runs at runner construction, so a configure_logging(DEBUG) that
    got reset to INFO on the next lookup made debug output impossible to keep on.
    """
    import logging

    from dobby_subagent_mcp.logging_utils import configure_logging, get_logger

    root = logging.getLogger("dobby_subagent_mcp")
    original_level = root.level
    try:
        configure_logging(logging.DEBUG)
        assert root.level == logging.DEBUG

        get_logger("runner")
        assert root.level == logging.DEBUG, "get_logger reset the configured level"

        # An explicit call still changes it.
        configure_logging(logging.WARNING)
        assert root.level == logging.WARNING
    finally:
        root.setLevel(original_level)


def test_configure_logging_keeps_a_level_set_before_any_handler_exists() -> None:
    """Installing the handler must not overwrite an already chosen level.

    Keying the INFO default on "no handler yet" clobbered a level set directly
    on the logger before anything fetched one.
    """
    import logging

    from dobby_subagent_mcp.logging_utils import get_logger

    root = logging.getLogger("dobby_subagent_mcp")
    original_level = root.level
    original_handlers = list(root.handlers)
    try:
        for handler in original_handlers:
            root.removeHandler(handler)
        root.setLevel(logging.DEBUG)

        get_logger("runner")

        assert root.level == logging.DEBUG
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in original_handlers:
            root.addHandler(handler)
        root.setLevel(original_level)


def test_progress_token_is_read_with_the_sdk_2x_snake_case_key() -> None:
    """SDK 2.x request _meta is a TypedDict keyed progress_token, not a model.

    Reading progressToken instead returns None for every client and silently
    disables streaming progress. Nothing else in the suite executes this path,
    so without this the rename is invisible.
    """
    from types import SimpleNamespace

    from dobby_subagent_mcp.server import _progress_token_from_ctx

    ctx = SimpleNamespace(
        _request_context=object(),
        request_context=SimpleNamespace(meta={"progress_token": "tok-1"}),
    )
    assert _progress_token_from_ctx(ctx) == "tok-1"

    # A camelCase-only meta must not be mistaken for a token.
    camel = SimpleNamespace(
        _request_context=object(),
        request_context=SimpleNamespace(meta={"progressToken": "tok-1"}),
    )
    assert _progress_token_from_ctx(camel) is None

    assert _progress_token_from_ctx(None) is None
    absent = SimpleNamespace(
        _request_context=object(), request_context=SimpleNamespace(meta=None)
    )
    assert _progress_token_from_ctx(absent) is None


def test_event_sink_is_built_only_when_the_caller_asked_for_progress() -> None:
    from types import SimpleNamespace

    from dobby_subagent_mcp.server import _build_event_sink

    assert _build_event_sink(None) is None
    no_token = SimpleNamespace(
        _request_context=object(), request_context=SimpleNamespace(meta=None)
    )
    assert _build_event_sink(no_token) is None

    sent: list = []

    class _Session:
        async def send_notification(self, notification):  # type: ignore[no-untyped-def]
            sent.append(notification)

    with_token = SimpleNamespace(
        _request_context=object(),
        request_context=SimpleNamespace(
            meta={"progress_token": "tok-2"}, session=_Session()
        ),
    )
    sink = _build_event_sink(with_token)
    assert sink is not None

    asyncio.run(sink({"type": "tool_call", "title": "rg TODO"}, 1))

    assert len(sent) == 1
    params = sent[0].params
    assert params.progress_token == "tok-2"
    assert params.progress == 1.0
    assert params.message == "rg TODO"
    # _meta.acpEvent is a client-visible contract.
    assert params.meta["acpEvent"] == {"type": "tool_call", "title": "rg TODO"}


def test_readme_restates_the_published_defaults() -> None:
    """README.md hand-restates the default table and budgets; they must match the code."""
    from dobby_subagent_mcp.models import (
        DEFAULT_REASONING_EFFORT,
        DEFAULT_WAIT_RUN_TIMEOUT_SECONDS,
        REVIEW_REASONING_EFFORT,
        MAX_WAIT_RUN_TIMEOUT_SECONDS,
        MIN_TIMEOUT_SECONDS,
        MULTI_AGENT_REVIEW_TIMEOUT_SECONDS,
        READ_ONLY_TOOLS,
        Provider,
    )

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    def sandbox_cell(tool: ToolName) -> str:
        return "read-only" if tool in READ_ONLY_TOOLS else "workspace-write"

    for tool in ToolName:
        budget = f"{DEFAULT_TOOL_TIMEOUT_SECONDS[tool]}s"
        if tool == ToolName.REVIEW:
            budget += f" direct, {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS}s multi-agent"
        row = f"| `{tool.value}` | {budget} | {sandbox_cell(tool)} |"
        assert row in readme, row

    assert f"use `timeout_seconds={MULTI_AGENT_REVIEW_TIMEOUT_SECONDS}` for multi-agent review" in readme
    assert f"normally with `timeout_seconds={MULTI_AGENT_REVIEW_TIMEOUT_SECONDS}`" in readme
    assert f"multi-agent review automatically uses {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds" in readme
    assert f"default {DEFAULT_WAIT_RUN_TIMEOUT_SECONDS}s / {DEFAULT_WAIT_RUN_TIMEOUT_SECONDS // 60} min" in readme
    assert f"clamped to `[1, {MAX_WAIT_RUN_TIMEOUT_SECONDS:_}]`" in readme
    assert f"capped at {MAX_WAIT_RUN_TIMEOUT_SECONDS:_}s" in readme
    assert f"must be at least {MIN_TIMEOUT_SECONDS}s" in readme
    assert "`generalist` (default)" in readme

    # Provider and model are the caller's choice; only effort has a default.
    assert "`provider` and `model` are required and have no default" in readme
    assert (
        f"`reasoning_effort` is optional and defaults to `{REVIEW_REASONING_EFFORT}` for `review`, as OpenAI "
        f"recommends for reviewer agents, and `{DEFAULT_REASONING_EFFORT}` for every other tool"
    ) in readme
    for provider in Provider:
        assert f"`{provider.value}`" in readme


def test_worker_choice_schema_carries_no_hardcoded_model_list() -> None:
    """The catalogs are live, so the schema must not freeze model or effort names."""
    from dobby_subagent_mcp.server import ModelParam, ProviderParam, ReasoningEffortParam
    from pydantic import TypeAdapter

    model_schema = TypeAdapter(ModelParam).json_schema()
    effort_schema = TypeAdapter(ReasoningEffortParam).json_schema()
    provider_schema = TypeAdapter(ProviderParam).json_schema()

    assert "examples" not in model_schema and "enum" not in str(model_schema)
    assert "examples" not in effort_schema and "enum" not in str(effort_schema)
    assert "gpt-" not in model_schema["description"]
    assert "list_models" in model_schema["description"]
    assert provider_schema["examples"] == ["codex", "gemini"]


def test_server_and_model_descriptions_cover_both_providers() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}

    assert "Gemini" in server.instructions and "Codex" in server.instructions
    assert "agy" in tools["review"].description and "Codex" in tools["review"].description
    # The orchestrating parent reports no manifest; Dobby builds it from the evidence.
    assert "Dobby builds each lens's manifest entry from" in tools["review"].description

    review_output = tools["review"].output_schema
    assert review_output is not None
    exec_desc = review_output["$defs"]["ReviewAgentExecution"]["properties"]["task_name"]["description"]
    evidence_desc = review_output["$defs"]["ReviewDetails"]["properties"]["execution_evidence"]["description"]
    assert "Codex task name" not in exec_desc
    assert "transcript" in exec_desc
    assert "agy transcripts" in evidence_desc and "Codex session rollouts" in evidence_desc


def test_cancel_run_is_documented_where_callers_look() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    description = tools["cancel_run"].description

    assert "cancel_run" in server.instructions
    assert "stop_reason" in description and "cancelled" in description
    assert "get_run" in description
    assert set(tools["cancel_run"].parameters["required"]) == {"repo_root", "task_id"}
    assert tools["cancel_run"].output_schema == tools["get_run"].output_schema
    root = Path(__file__).resolve().parents[1]
    for document in ("README.md", "llms.txt", "AGENTS.md"):
        text = (root / document).read_text(encoding="utf-8")
        assert "cancel_run" in text, document
        assert "no background-run cancellation tool" not in text, document


def test_only_build_and_start_run_take_isolation_and_a_start_point() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}

    for name in ("build", "start_run"):
        parameters = tools[name].parameters
        isolation = parameters["properties"]["isolation"]
        assert isolation["default"] == "none"
        assert parameters["$defs"][isolation["$ref"].rsplit("/", 1)[-1]]["enum"] == ["none", "worktree"]
        assert "build only" in isolation["description"]
        start_point = parameters["properties"]["start_point"]
        assert start_point["anyOf"] == [{"type": "string"}, {"type": "null"}]
        assert start_point["default"] is None
        assert "isolation" not in parameters.get("required", [])
        assert "start_point" not in parameters.get("required", [])
    for name, tool in tools.items():
        if name in ("build", "start_run"):
            continue
        assert "isolation" not in tool.parameters["properties"], name
        assert "start_point" not in tool.parameters["properties"], name
    for name in ("validate", "reverse_engineer"):
        with pytest.raises(ValidationError):
            tools[name].fn_metadata.arg_model.model_validate(
                {"prompt": "p", "repo_root": "/tmp/repo", "isolation": "worktree"}
            )
        with pytest.raises(ValidationError):
            tools[name].fn_metadata.arg_model.model_validate(
                {"prompt": "p", "repo_root": "/tmp/repo", "start_point": "main"}
            )


@pytest.mark.parametrize("name", ["build", "start_run"])
@pytest.mark.parametrize(("sent", "received"), [("1234567", "1234567"), (None, ""), ("main", "main")])
def test_a_start_point_arrives_as_the_text_sent(name: str, sent: str | None, received: str) -> None:
    """An all-digit short commit id must stay text: the SDK would JSON-decode it under any annotation but `str`."""
    server = create_server()
    metadata = {tool.name: tool for tool in server._tool_manager.list_tools()}[name].fn_metadata
    arguments = {"prompt": "p", "repo_root": "/tmp/repo", "isolation": "worktree", "start_point": sent}
    if name == "start_run":
        arguments["tool"] = "build"

    parsed = metadata.arg_model.model_validate(metadata.pre_parse_json(arguments))

    assert parsed.start_point == received
    assert parsed.isolation.value == "worktree"


def test_isolation_and_a_start_point_reach_the_request() -> None:
    def request(**extra) -> InvocationRequest:
        return _request_from_params(
            catalogs=static_catalogs(), tool=ToolName.BUILD, provider="codex", model="test-model",
            prompt="p", repo_root="/tmp/repo", timeout_seconds=1200, **extra,
        )

    assert (request().isolation.value, request().start_point) == ("none", None)
    assert request(start_point="").start_point is None
    isolated = request(isolation="worktree", start_point="1234567")
    assert (isolated.isolation.value, isolated.start_point) == ("worktree", "1234567")


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["validate", "reverse_engineer", "plan", "review"])
async def test_start_run_rejects_isolation_for_a_tool_that_cannot_use_it(tmp_path: Path, tool: str) -> None:
    server = create_server()
    start_run_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["start_run"]

    with pytest.raises(ToolError, match=f"isolation is only supported for build, not {tool}"):
        await start_run_tool.run(
            {
                "tool": tool,
                "prompt": "do it",
                "repo_root": str(tmp_path),
                "provider": "codex",
                "model": "test-model",
                "isolation": "worktree",
            },
            Context(),
        )
    assert not (tmp_path / ".dobby").exists()


def test_isolation_is_documented_where_callers_look() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}

    assert "isolation='worktree'" in server.instructions
    assert "isolation='worktree'" in tools["build"].description
    assert "isolation" in tools["build"].output_schema["properties"]
    root = Path(__file__).resolve().parents[1]
    for document in ("README.md", "llms.txt", "AGENTS.md"):
        text = (root / document).read_text(encoding="utf-8")
        assert "isolation" in text, document
        assert ".dobby/worktrees" in text, document
    for document in ("README.md", "llms.txt"):
        text = (root / document).read_text(encoding="utf-8")
        assert "start_point" in text, document
        assert "git update-ref -d" in text, document


def test_continue_run_is_documented_where_callers_look() -> None:
    from dobby_subagent_mcp.models import RETAINED_SESSION_TTL_SECONDS

    hours = RETAINED_SESSION_TTL_SECONDS // 3600
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    llms = (root / "llms.txt").read_text(encoding="utf-8")
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")

    assert (
        "| `continue_run` | Continue a finished Codex or Gemini run with a follow-up prompt in its own worker session, "
        "in the background. |"
    ) in readme
    assert "### Follow-ups" in readme and readme.index("### Follow-ups") < readme.index("## Results")
    assert f"within {hours} hours, then `wait_run`" in readme
    assert f"for {hours} hours after the run ends" in readme
    assert "A Dobby run takes no further input once started" not in readme
    assert "A run takes no further input once started" not in llms
    for document in (readme, llms, agents):
        assert "continue_run" in document and "continuable_until" in document
        assert "codex exec fork" in document or "`fork <" in document
        # Gemini runs are continued too, on agy 1.5.25 or newer, and nothing says they are not.
        assert "--conversation" in document and "1.5.25" in document
        assert "cannot be continued yet" not in document


@pytest.mark.asyncio
async def test_cancel_run_tool_reports_an_unknown_run_without_failing(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    server = create_server()
    cancel = {tool.name: tool for tool in server._tool_manager.list_tools()}["cancel_run"]

    lookup = await cancel.run({"repo_root": str(repo), "task_id": "nope"}, Context())

    assert lookup.state.value == "not_found"
    assert "nothing was cancelled" in lookup.warnings[-1]


def test_main_sweeps_then_serves_with_its_own_runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from dobby_subagent_mcp import paths as paths_module

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(paths_module, "private_runtime_base", lambda user_home=None: tmp_path / "base")
    monkeypatch.setattr(server_module, "start_startup_sweep", lambda base: calls.append(("sweep", base)))

    def serve(server, runner, background_runs) -> None:  # type: ignore[no-untyped-def]
        calls.append(("serve", (server, runner, background_runs)))

    monkeypatch.setattr(server_module, "serve_stdio", serve)

    server_module.main()

    assert calls[0] == ("sweep", tmp_path / "base")
    assert calls[1][0] == "serve"
    served, runner, background_runs = calls[1][1]  # type: ignore[misc]
    assert background_runs._runner is runner
    assert "cancel_run" in {tool.name for tool in served._tool_manager.list_tools()}


@pytest.mark.parametrize(
    ("provider", "variable", "name", "fallback"),
    [
        (Provider.CODEX, "CODEX_BINARY", "codex", "/opt/homebrew/bin/codex"),
        (Provider.GEMINI, "AGY_BINARY", "agy", ".local/bin/agy"),
    ],
)
def test_each_worker_cli_is_found_by_override_then_path_then_install_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Provider, variable: str, name: str, fallback: str
) -> None:
    from dobby_subagent_mcp import binaries

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(binaries.shutil, "which", lambda candidate: None)
    assert binaries.worker_binary(provider).endswith(fallback)

    monkeypatch.setattr(binaries.shutil, "which", lambda candidate: f"/found/{candidate}")
    assert binaries.worker_binary(provider) == f"/found/{name}"

    monkeypatch.setenv(variable, "/explicit/cli")
    assert binaries.worker_binary(provider) == "/explicit/cli"


# ------------------------------------------------------------ review with base


def _committed_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a"], check=True
    )
    return repo


def test_base_is_published_on_review_and_start_run_only() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}

    for name in ("review", "start_run"):
        schema = tools[name].parameters["properties"]["base"]
        assert schema["anyOf"] == [{"type": "string"}, {"type": "null"}]
        assert schema["default"] is None
        assert "base" not in tools[name].parameters["required"]
        description = schema["description"]
        assert description.startswith("Review only what changed. A git revision in this repository")
        assert "Dobby resolves it locally and never fetches" in description
        assert "commits, staged, unstaged and untracked files" in description
        assert "Pass `HEAD` to review uncommitted changes only." in description
        assert "review_details.scope" in description
        assert "omit it to review the whole repository" in description
    assert "Pass base (a git ref such as origin/main, or HEAD for uncommitted changes only)" in tools["review"].description
    assert "With tool review, base reviews only what changed" in tools["start_run"].description
    for name, tool in tools.items():
        if name not in ("review", "start_run"):
            assert "base" not in tool.parameters["properties"], name
    assert "Pass base to review (a git ref such as origin/main, or HEAD for uncommitted changes only)" in (
        server.instructions
    )


def test_plan_has_no_base_argument() -> None:
    server = create_server()
    plan_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]

    with pytest.raises(ValidationError) as excinfo:
        plan_tool.fn_metadata.arg_model.model_validate({"prompt": "p", "repo_root": "/tmp/repo", "base": "HEAD"})
    assert "base" in str(excinfo.value)


@pytest.mark.parametrize("raw", ["1234567", "null", "main"])
def test_base_text_reaches_the_request_unparsed(raw: str) -> None:
    """An all-digit short commit id must stay text: a JSON pre-parse would make it an int."""
    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]
    metadata = review_tool.fn_metadata

    arguments = metadata.arg_model.model_validate(
        metadata.pre_parse_json({"prompt": "p", "repo_root": "/tmp/repo", "base": raw})
    )

    assert arguments.base == raw
    request = _request_from_params(
        catalogs=static_catalogs(), tool=ToolName.REVIEW, provider="codex", model="test-model",
        prompt="p", repo_root="/tmp/repo", timeout_seconds=600, base=arguments.base,
    )
    assert request.base == raw


def test_a_null_or_omitted_base_reviews_the_whole_repository() -> None:
    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]
    metadata = review_tool.fn_metadata

    explicit_null = metadata.arg_model.model_validate(
        metadata.pre_parse_json({"prompt": "p", "repo_root": "/tmp/repo", "base": None})
    )
    omitted = metadata.arg_model.model_validate({"prompt": "p", "repo_root": "/tmp/repo"})

    assert explicit_null.base == omitted.base == ""
    request = _request_from_params(
        catalogs=static_catalogs(), tool=ToolName.REVIEW, provider="codex", model="test-model",
        prompt="p", repo_root="/tmp/repo", timeout_seconds=600, base=explicit_null.base,
    )
    assert request.base is None


@pytest.mark.asyncio
async def test_start_run_refuses_base_for_any_tool_but_review(tmp_path: Path) -> None:
    server = create_server()
    start_run_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["start_run"]

    with pytest.raises(ToolError, match="base is only supported when tool=review"):
        await start_run_tool.run(
            {
                "tool": "plan",
                "prompt": "plan it",
                # Refused before the repository is looked at.
                "repo_root": str(tmp_path / "missing"),
                "provider": "codex",
                "model": "test-model",
                "base": "HEAD",
            },
            Context(),
        )
    assert not (tmp_path / "missing").exists()


@pytest.mark.asyncio
async def test_start_run_review_with_base_resolves_its_scope_before_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dobby_subagent_mcp import background_runs as background_runs_module
    from dobby_subagent_mcp.models import AsyncRunHandle, AsyncRunState

    repo = _committed_repo(tmp_path)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    started: list = []

    def start(self, spec):  # type: ignore[no-untyped-def]
        # No worker: only what prepare resolved.
        started.append(spec)
        return AsyncRunHandle(
            task_id=spec.artifacts.run_dir.name, tool=spec.tool, state=AsyncRunState.RUNNING, summary="started",
            repo_root=str(spec.repo_root), artifact_paths={}, provider=spec.provider, model=spec.model,
            reasoning_effort=spec.reasoning_effort,
        )

    monkeypatch.setattr(background_runs_module.BackgroundRunManager, "start", start)
    server = create_server()
    start_run_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["start_run"]

    await start_run_tool.run(
        {
            "tool": "review", "prompt": "review it", "repo_root": str(repo), "provider": "codex",
            "model": "test-model", "base": "HEAD", "files": ["a.txt"],
        },
        Context(),
    )

    [spec] = started
    assert spec.request.base == "HEAD"
    assert spec.review_scope is not None
    assert (spec.review_scope.base_commit, spec.review_scope.merge_base, spec.review_scope.head_commit) == (
        head, head, head,
    )
    assert spec.review_scope.paths == ["a.txt"]


@pytest.mark.asyncio
async def test_an_unknown_base_is_a_tool_error_that_leaves_no_run(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]

    with pytest.raises(ToolError, match=r"base `no-such-ref` does not name a commit in "):
        await review_tool.run(
            {"prompt": "review it", "repo_root": str(repo), "provider": "codex", "model": "test-model",
             "base": "no-such-ref"},
            Context(),
        )
    assert not (repo / ".dobby").exists()


@pytest.mark.asyncio
async def test_an_invalid_base_is_a_tool_error(tmp_path: Path) -> None:
    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]

    with pytest.raises(ToolError, match="base must not start with '-'"):
        await review_tool.run(
            {"prompt": "review it", "repo_root": str(tmp_path / "missing"), "provider": "codex",
             "model": "test-model", "base": "--output=/tmp/x"},
            Context(),
        )


# ------------------------------------------------------------ second opinion


def _section(text: str, heading: str) -> str:
    """``heading``'s section of a markdown document, up to the next heading of its level or above."""
    assert heading in text, heading
    start = text.index(heading)
    ends = [index for index in (text.find("\n## ", start + 1), text.find("\n### ", start + 1)) if index != -1]
    return text[start : min(ends)] if ends else text[start:]


def test_second_opinion_pattern_is_documented_where_callers_look() -> None:
    from dobby_subagent_mcp.models import MUTATING_TOOLS, READ_ONLY_TOOLS

    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    read_only = [tool.value for tool in ToolName if tool in READ_ONLY_TOOLS]
    plain = ", ".join(read_only[:-1]) + " or " + read_only[-1]
    backticked = ", ".join(f"`{name}`" for name in read_only[:-1]) + f" or `{read_only[-1]}`"

    assert (
        f"For a second opinion, start_run the same {plain} task once per provider, each with a model from its own "
        "catalog, then wait_run(task_ids=[both task_ids]) until pending_task_ids is empty and compare the two "
        "results; it spends both providers' usage, and gemini runs only on macOS."
    ) in server.instructions
    assert (
        f"For a second opinion from the other provider, start the same {plain} task once with each provider and "
        "pass both task_ids to wait_run."
    ) in tools["start_run"].description

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    heading = "### Second opinion from the other provider"
    section = _section(readme, heading)
    assert readme.index("### Background runs") < readme.index(heading) < readme.index("\n## Results")
    assert backticked in section
    for needed in ("pending_task_ids", "list_models", "macOS", "manifest_validated", "coverage_complete"):
        assert needed in section, needed
    for tool in MUTATING_TOOLS:
        assert f"`{tool.value}`" in section, tool
    assert "danger=true" not in section
    assert (
        f"- For a second opinion, `start_run` the same {backticked} task on `codex` and on `gemini`, each with its "
        "own model, then `wait_run(task_ids=[...])` until `pending_task_ids` is empty, and compare. It spends both "
        "providers' usage; Gemini needs macOS."
    ) in readme

    llms = (root / "llms.txt").read_text(encoding="utf-8")
    patterns = _section(llms, "## Call patterns")
    bullet = next(line for line in patterns.splitlines() if line.startswith("- Second opinion:"))
    assert patterns.index("- Several runs:") < patterns.index(bullet)
    assert backticked in bullet and "`base`" in bullet and "macOS" in bullet
    assert bullet.endswith("Not for mutating tools: two in one worktree each report the other's edits.")

    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    assert (
        f"- For a second opinion, `start_run` the same {plain} task once per provider, each with a model from its "
        "own catalog, then `wait_run(task_ids=[...])` until `pending_task_ids` is empty and compare. It spends both "
        "providers' usage, Gemini needs macOS, and two mutating runs must never share a worktree."
    ) in _section(agents, "## Calling the Dobby MCP tools")


def test_llms_txt_names_the_released_version() -> None:
    llms = (Path(__file__).resolve().parents[1] / "llms.txt").read_text(encoding="utf-8")

    assert f"version {__version__}" in llms


def test_a_folder_that_is_not_a_repository_is_explained_wherever_repo_root_is() -> None:
    """A caller who passes a plain folder is told what to do before and after it fails."""
    root = Path(__file__).resolve().parents[1]
    server = create_server()
    plan = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"]

    assert "git init" in (root / "README.md").read_text(encoding="utf-8")
    assert "git init" in (root / "llms.txt").read_text(encoding="utf-8")
    assert "git init" in server.instructions
    assert "git init" in plan.parameters["properties"]["repo_root"]["description"]
    # And that the read-only tools can read it without one, only on purpose.
    assert 'repo_root="no-repo"' in (root / "README.md").read_text(encoding="utf-8")
    assert 'repo_root="no-repo"' in (root / "llms.txt").read_text(encoding="utf-8")
    assert 'repo_root="no-repo"' in (root / "AGENTS.md").read_text(encoding="utf-8")
    assert 'pass repo_root="no-repo" and name them in files or extra_roots' in server.instructions
    description = plan.parameters["properties"]["repo_root"]["description"]
    assert "pass exactly `no-repo`" in description and "Never use it for work inside a repository." in description


def test_no_repo_is_described_wherever_its_rules_differ() -> None:
    tools = {tool.name: tool for tool in create_server()._tool_manager.list_tools()}
    properties = tools["start_run"].parameters["properties"]

    assert "for Codex they focus the work and do not confine it" in properties["files"]["description"]
    assert "repo_root `no-repo`, absolute paths of existing directories" in properties["extra_roots"]["description"]
    assert "Not with repo_root `no-repo`" in properties["base"]["description"]
    assert "keeps the run's files as well as its extra roots" in tools["continue_run"].description
    assert "every one of this user" in tools["list_runs"].description
    assert "kept 7 days" in tools["get_run"].description and "kept 7 days" in tools["list_runs"].description
