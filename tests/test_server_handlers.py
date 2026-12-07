"""The tool handler bodies and the progress-notification sinks.

Every `@server.tool` body was uncovered: the suite inspected the registered
schemas but never ran a handler. That left the tool-name dispatch, the event
sink wiring, and the `repo_root` resolution in the run-lookup tools untested,
which is how a fix to `_build_event_sink` shipped with no regression test.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.models import (
    AsyncRunHandle,
    RunListResponse,
    RunLookupResponse,
    ToolName,
    ToolResponse,
)


def _response(tool: ToolName) -> ToolResponse:
    return ToolResponse(provider="codex",
        task_id="t1",
        tool=tool,
        status="success",
        summary="ok",
        completeness="full",
        model="m",
        reasoning_effort="high",
        artifact_paths={},
        repo_root="/tmp/repo",
    )


class _RecordingRunner:
    """Stands in for DobbyRunner so a handler can be driven without codex."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run(self, tool, request, *, event_sink=None, warnings=()):
        self.calls.append({"tool": tool, "request": request, "event_sink": event_sink, "warnings": list(warnings)})
        return _response(tool)

    async def prepare_async(self, tool, request, *, warnings=(), follow_up=None):
        self.calls.append(
            {"tool": tool, "request": request, "prepared": True, "warnings": list(warnings), "follow_up": follow_up}
        )
        return {"tool": tool, "request": request}

    def active_run(self, task_id):
        return None


class _RecordingBackground:
    def __init__(self, runner):
        self.runner = runner
        self.calls: list[tuple[str, tuple, dict]] = []

    def start(self, spec):
        self.calls.append(("start", (spec,), {}))
        return AsyncRunHandle(provider="codex",
            task_id="bg1",
            tool=spec["tool"],
            state="running",
            summary="started",
            repo_root="/tmp/repo",
            artifact_paths={},
            model="m",
            reasoning_effort="high",
        )

    def get(self, repo_root, task_id):
        self.calls.append(("get", (repo_root, task_id), {}))
        return RunLookupResponse(task_id=task_id, state="finished", summary="s",
                                 repo_root=str(repo_root), artifact_paths={})

    async def wait(self, repo_root, *, task_id, task_ids, timeout_seconds, event_sink):
        self.calls.append(("wait", (repo_root,), {
            "task_id": task_id, "task_ids": task_ids,
            "timeout_seconds": timeout_seconds, "event_sink": event_sink}))
        return RunLookupResponse(task_id=task_id or "x", state="finished", summary="s",
                                 repo_root=str(repo_root), artifact_paths={})

    def list(self, repo_root, *, limit):
        self.calls.append(("list", (repo_root,), {"limit": limit}))
        return RunListResponse(repo_root=str(repo_root), runs=[])

    def is_running(self, repo_root, task_id):
        return False


@pytest.fixture
def wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    runner = _RecordingRunner()
    background: dict[str, _RecordingBackground] = {}

    monkeypatch.setattr(server_module, "create_runner", lambda usage=None: runner)

    def fake_bg(r):
        background["obj"] = _RecordingBackground(r)
        return background["obj"]

    monkeypatch.setattr(server_module, "BackgroundRunManager", fake_bg)
    server = server_module.create_server()
    tools = {t.name: t for t in server._tool_manager.list_tools()}
    return server, tools, runner, background["obj"], repo


@pytest.mark.parametrize(
    "tool_name, expected",
    [
        ("plan", ToolName.PLAN),
        ("research", ToolName.RESEARCH),
        ("brainstorm", ToolName.BRAINSTORM),
        ("build", ToolName.BUILD),
        ("validate", ToolName.VALIDATE),
        ("review", ToolName.REVIEW),
        ("reverse_engineer", ToolName.REVERSE_ENGINEER),
    ],
)
@pytest.mark.asyncio
async def test_each_tool_dispatches_its_own_tool_name(
    wired, tool_name: str, expected: ToolName
) -> None:
    """A copy-paste slip in any handler would route work to the wrong tool.

    The tools differ in sandbox mode, default timeout, and prompt, so a
    mis-wired name is a real behaviour change rather than a label mistake.
    """
    from mcp.server.mcpserver import Context

    _server, tools, runner, _bg, repo = wired
    await tools[tool_name].run(
        {"prompt": "do it", "repo_root": str(repo), "provider": "codex", "model": "test-model"}, Context()
    )

    assert [c["tool"] for c in runner.calls] == [expected]
    assert runner.calls[0]["request"].prompt == "do it"
    # No progressToken in this Context, so streaming stays off.
    assert runner.calls[0]["event_sink"] is None


@pytest.mark.asyncio
async def test_tool_arguments_reach_the_invocation_request(wired) -> None:
    from mcp.server.mcpserver import Context

    _server, tools, runner, _bg, repo = wired
    await tools["build"].run(
        {
            "prompt": "p",
            "repo_root": str(repo),
            "files": ["a.py", "b.py"],
            "important_context": '{"ticket": "ABC-1"}',
            "timeout_seconds": 900,
            "provider": "codex",
            "model": "gpt-x",
            "reasoning_effort": "low",
        },
        Context(),
    )

    request = runner.calls[0]["request"]
    assert request.files == ["a.py", "b.py"]
    assert request.important_context == '{"ticket": "ABC-1"}'
    assert request.timeout_seconds == 900
    assert request.model == "gpt-x"
    assert request.reasoning_effort == "low"


@pytest.mark.asyncio
async def test_start_run_prepares_then_hands_off_to_the_background_manager(wired) -> None:
    from mcp.server.mcpserver import Context

    _server, tools, runner, bg, repo = wired
    handle = await tools["start_run"].run(
        {"tool": "review", "prompt": "look", "repo_root": str(repo), "provider": "codex", "model": "test-model",
         "agents": ["security", "correctness"]},
        Context(),
    )

    assert runner.calls[0]["prepared"] is True
    assert runner.calls[0]["tool"] == ToolName.REVIEW
    # Multi-agent review takes the 1200s default rather than review's own.
    assert runner.calls[0]["request"].timeout_seconds == 1200
    assert bg.calls[0][0] == "start"
    assert handle.task_id == "bg1"


_SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"


def _kept_session(repo: Path, task_id: str, **fields) -> None:
    """A continue_run store for ``task_id``, as ``retained_sessions.retain`` writes one."""
    import json
    import time

    from dobby_subagent_mcp import paths as paths_module
    from dobby_subagent_mcp.models import RETAINED_SESSIONS_DIRNAME

    store = paths_module.private_runtime_base() / RETAINED_SESSIONS_DIRNAME / task_id
    (store / "data" / "sessions").mkdir(parents=True)
    (store / ".lock").write_text("", encoding="utf-8")
    record = {
        "format": 1, "task_id": task_id, "provider": "codex", "tool": "review", "model": "gpt-x",
        "reasoning_effort": "low", "session_id": _SESSION, "repo_root": str(repo.resolve()),
        "extra_roots": [], "agents": ["security"], "created_at": time.time(), "expires_at": time.time() + 3600,
    }
    record.update(fields)
    (store / "session.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.asyncio
async def test_continue_run_prepares_the_inherited_request_as_a_follow_up(wired) -> None:
    from mcp.server.mcpserver import Context

    from dobby_subagent_mcp.models import FollowUp, ReviewAgent

    _server, tools, runner, bg, repo = wired
    _kept_session(repo, "parent-1")

    handle = await tools["continue_run"].run(
        {"repo_root": str(repo), "task_id": "parent-1", "prompt": "now fix it", "files": ["a.py"]}, Context()
    )

    assert handle.task_id == "bg1" and [c[0] for c in bg.calls] == ["start"]
    (call,) = runner.calls
    assert call["prepared"] is True and call["tool"] == ToolName.REVIEW
    assert call["follow_up"] == FollowUp(parent_task_id="parent-1", session_id=_SESSION)
    request = call["request"]
    assert (request.provider.value, request.model, request.reasoning_effort) == ("codex", "gpt-x", "low")
    assert request.agents == [ReviewAgent.SECURITY] and request.extra_roots == [] and request.danger is False
    assert (request.prompt, request.files, request.timeout_seconds) == ("now fix it", ["a.py"], 600)


@pytest.mark.asyncio
async def test_continue_run_overrides_only_what_the_caller_passed(wired) -> None:
    from mcp.server.mcpserver import Context

    _server, tools, runner, _bg, repo = wired
    _kept_session(repo, "parent-1", tool="build", agents=[])

    await tools["continue_run"].run(
        {"repo_root": str(repo), "task_id": "parent-1", "prompt": "p", "timeout_seconds": 900,
         "reasoning_effort": "high"},
        Context(),
    )

    request = runner.calls[0]["request"]
    assert (runner.calls[0]["tool"], request.timeout_seconds, request.reasoning_effort) == (ToolName.BUILD, 900, "high")


@pytest.mark.asyncio
@pytest.mark.parametrize("live_in", ["background", "runner"])
async def test_continue_run_asks_both_registries_whether_the_run_is_live(wired, live_in: str) -> None:
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver.exceptions import ToolError

    _server, tools, runner, bg, repo = wired
    if live_in == "background":
        bg.is_running = lambda repo_root, task_id: task_id == "live"
    else:
        live = SimpleNamespace(spec=SimpleNamespace(no_repo=False))
        runner.active_run = lambda task_id: live if task_id == "live" else None

    with pytest.raises(ToolError, match="Run live is still running"):
        await tools["continue_run"].run({"repo_root": str(repo), "task_id": "live", "prompt": "p"}, Context())
    assert runner.calls == [] and bg.calls == []


def test_continue_run_publishes_its_retention_and_floor_from_the_constants() -> None:
    from dobby_subagent_mcp.models import MIN_TIMEOUT_SECONDS, RETAINED_SESSION_TTL_SECONDS

    server = server_module.create_server()
    tool = {t.name: t for t in server._tool_manager.list_tools()}["continue_run"]
    hours = RETAINED_SESSION_TTL_SECONDS // 3600

    assert f"A run's session is kept for {hours} hours after the run ends" in tool.description
    assert tool.parameters["properties"]["timeout_seconds"].get("default") is None
    assert f"at least {MIN_TIMEOUT_SECONDS}" in tool.parameters["properties"]["timeout_seconds"]["description"]
    assert "continued run's tool default" in tool.parameters["properties"]["timeout_seconds"]["description"]
    assert "continued run's effort" in tool.parameters["properties"]["reasoning_effort"]["description"]
    assert "continue_run" in tool.parameters["properties"]["task_id"]["description"]
    # Gemini runs are continued as Codex's are, and the refusals name what is not.
    assert tool.description.startswith("Continue a finished Codex or Gemini run with a follow-up prompt.")
    assert "a Gemini run, one still running" not in tool.description
    assert "a Gemini run that ended on a timeout or never reported its conversation" in tool.description
    assert "needs agy 1.5.25 or newer" in tool.description
    assert "Runs accept no further input once started" not in server.instructions
    assert (
        "A running run accepts no further input. Once a run has finished, continue_run(repo_root, task_id, "
        f"prompt) starts a background follow-up in its session within {hours} hours."
    ) in server.instructions


@pytest.mark.asyncio
async def test_run_lookup_tools_resolve_repo_root_before_delegating(wired) -> None:
    from mcp.server.mcpserver import Context

    _server, tools, _runner, bg, repo = wired

    await tools["get_run"].run({"task_id": "abc", "repo_root": str(repo)}, Context())
    await tools["list_runs"].run({"repo_root": str(repo), "limit": 3}, Context())
    await tools["wait_run"].run(
        {"repo_root": str(repo), "task_id": "abc", "timeout_seconds": 5}, Context()
    )

    kinds = [c[0] for c in bg.calls]
    assert kinds == ["get", "list", "wait"]
    for call in bg.calls:
        # A resolved Path, not the raw string the caller passed.
        assert isinstance(call[1][0], Path)
        assert call[1][0] == repo.resolve()
    assert bg.calls[1][2]["limit"] == 3
    assert bg.calls[2][2]["timeout_seconds"] == 5


@pytest.mark.parametrize(
    "requested, clamped",
    [(0, 1), (-5, 1), (5, 5), (100_000, 100_000), (999_999, 100_000)],
)
@pytest.mark.asyncio
async def test_wait_run_clamps_its_timeout(wired, requested: int, clamped: int) -> None:
    """The documented clamp is [1, 100_000]; both ends must hold."""
    from mcp.server.mcpserver import Context

    _server, tools, _runner, bg, repo = wired
    await tools["wait_run"].run(
        {"repo_root": str(repo), "timeout_seconds": requested}, Context()
    )
    assert bg.calls[0][2]["timeout_seconds"] == clamped


# --------------------------------------------------------------- event sinks
class _FakeSession:
    def __init__(self):
        self.sent: list[Any] = []

    async def send_notification(self, notification):
        self.sent.append(notification)


class _FakeRequestContext:
    def __init__(self, meta, session):
        self.meta = meta
        self.session = session


class _FakeCtx:
    def __init__(self, meta, session):
        self._request_context = _FakeRequestContext(meta, session)

    @property
    def request_context(self):
        return self._request_context


@pytest.mark.parametrize("meta", [None, {}, {"progress_token": None}])
def test_no_progress_token_means_no_sink(meta) -> None:
    """Runs stay silent for clients that never asked for streaming."""
    ctx = _FakeCtx(meta, _FakeSession())
    assert server_module._build_event_sink(ctx) is None
    assert server_module._build_wait_event_sink(ctx) is None


def test_absent_context_means_no_sink() -> None:
    assert server_module._build_event_sink(None) is None
    assert server_module._build_wait_event_sink(None) is None


@pytest.mark.asyncio
async def test_worker_sink_payload_shape() -> None:
    """`_meta.acpEvent` and the caller's token are a client-visible contract."""
    session = _FakeSession()
    sink = server_module._build_event_sink(
        _FakeCtx({"progress_token": "tok-1"}, session)
    )
    assert sink is not None

    await sink({"type": "tool_call", "title": "ls -la"}, 1)
    await sink({"type": "agent_message_chunk"}, 2)

    params = [n.params for n in session.sent]
    assert [p.progress_token for p in params] == ["tok-1", "tok-1"]
    assert [p.progress for p in params] == [1.0, 2.0]
    # `title` is preferred as the human-readable message, else `type`.
    assert [p.message for p in params] == ["ls -la", "agent_message_chunk"]
    assert params[0].meta == {"acpEvent": {"type": "tool_call", "title": "ls -la"}}


@pytest.mark.asyncio
async def test_worker_sink_message_is_none_for_a_non_string_title() -> None:
    session = _FakeSession()
    sink = server_module._build_event_sink(
        _FakeCtx({"progress_token": 7}, session)
    )
    await sink({"title": 42}, 1)
    assert session.sent[0].params.message is None
    # An integer progressToken is legal on the wire and must pass through.
    assert session.sent[0].params.progress_token == 7


@pytest.mark.asyncio
async def test_wait_sink_counter_is_monotonic_across_tasks() -> None:
    """MCP requires strictly increasing `progress` per token.

    A single wait_run forwards events from several background runs, each with
    its own per-run counter restarting at 1, so the wait-level counter must
    keep climbing while `perTaskCount` preserves the per-run number.
    """
    session = _FakeSession()
    sink = server_module._build_wait_event_sink(
        _FakeCtx({"progress_token": "tok-2"}, session)
    )
    assert sink is not None

    await sink({"type": "a"}, 1, "task-A")
    await sink({"type": "b"}, 1, "task-B")   # per-task counter restarts...
    await sink({"type": "c"}, 2, "task-A")

    params = [n.params for n in session.sent]
    progress = [p.progress for p in params]
    assert progress == [1.0, 2.0, 3.0]       # ...wait-level counter does not
    assert progress == sorted(progress)
    assert len(set(progress)) == len(progress)
    assert [p.meta["taskId"] for p in params] == ["task-A", "task-B", "task-A"]
    assert [p.meta["perTaskCount"] for p in params] == [1, 1, 2]
    assert params[0].meta["acpEvent"] == {"type": "a"}


@pytest.mark.asyncio
async def test_wait_sink_message_prefers_the_title_then_the_type() -> None:
    """The wait sink's human-readable message follows the same rule as the worker sink's."""
    session = _FakeSession()
    sink = server_module._build_wait_event_sink(_FakeCtx({"progress_token": "tok-4"}, session))
    assert sink is not None

    await sink({"type": "tool_call", "title": "ls -la"}, 1, "task-A")
    await sink({"type": "agent_message_chunk"}, 2, "task-A")

    assert [n.params.message for n in session.sent] == ["ls -la", "agent_message_chunk"]


@pytest.mark.asyncio
async def test_wait_sink_message_is_none_for_a_non_string_title() -> None:
    """The wait sink normalises its message exactly like the worker sink.

    Both build the same field independently, so covering only one leaves the
    other free to send a stringified non-string where the protocol expects
    either a string or nothing.
    """
    session = _FakeSession()
    sink = server_module._build_wait_event_sink(
        _FakeCtx({"progress_token": "tok-3"}, session)
    )

    await sink({"title": 42}, 1, "task-A")
    await sink({}, 2, "task-A")

    assert [n.params.message for n in session.sent] == [None, None]


# ------------------------------------------------------ sandboxing defaults
def test_every_tool_publishes_danger_false_by_default() -> None:
    """`danger` selects codex's `danger-full-access` sandbox.

    The default lives in five places — the model field and four tool
    signatures — and only the model one was pinned, so a drift in any tool
    signature removed sandboxing from that tool with the whole suite green.
    Asserting on the *published schema* covers every site at once, whatever
    the Python default is spelled as.
    """
    from dobby_subagent_mcp.models import DEFAULT_DANGER
    from dobby_subagent_mcp.server import create_server

    assert DEFAULT_DANGER is False

    server = create_server()
    exposing = {
        tool.name: tool.parameters["properties"]["danger"]
        for tool in server._tool_manager.list_tools()
        if "danger" in tool.parameters.get("properties", {})
    }

    # `build` and `reverse_engineer` expose it, plus `start_run` which can
    # launch either. `validate` deliberately does not: it is a mutating tool
    # that still never offers an unsandboxed mode.
    assert set(exposing) == {"build", "reverse_engineer", "start_run"}
    for name, schema in exposing.items():
        assert schema.get("default") is False, f"{name} publishes danger={schema.get('default')!r}"
        assert schema.get("type") == "boolean", name


@pytest.mark.asyncio
async def test_omitting_danger_keeps_every_mutating_tool_sandboxed(wired) -> None:
    """The published default must survive into the resolved request."""
    _server, tools, runner, _bg, repo = wired

    from mcp.server.mcpserver import Context

    for name in ("build", "reverse_engineer"):
        runner.calls.clear()
        await tools[name].run({"provider": "codex", "model": "test-model", "prompt": "p", "repo_root": str(repo)}, Context())
        assert runner.calls[0]["request"].danger is False, name

    # validate never offers the flag, so its request must still be sandboxed.
    runner.calls.clear()
    await tools["validate"].run({"provider": "codex", "model": "test-model", "prompt": "p", "repo_root": str(repo)}, Context())
    assert runner.calls[0]["request"].danger is False


# ------------------------------------------------------- timeout defaults
def test_every_tool_publishes_its_own_timeout_default() -> None:
    """Each direct tool's published timeout must be its own budget.

    The per-tool default is written once in DEFAULT_TOOL_TIMEOUT_SECONDS but
    referenced by ToolName key in every tool signature, so `research` quietly
    inheriting plan's 600s was a one-token drift the whole suite missed.
    Asserting the *published schema* (and pinning the dict itself, the way
    DEFAULT_DANGER pins False) covers every signature at once, however the
    default is spelled.
    """
    from dobby_subagent_mcp.models import (
        DEFAULT_TOOL_TIMEOUT_SECONDS,
        MULTI_AGENT_REVIEW_TIMEOUT_SECONDS,
    )

    assert DEFAULT_TOOL_TIMEOUT_SECONDS == {
        ToolName.PLAN: 600,
        ToolName.RESEARCH: 1200,
        ToolName.BRAINSTORM: 600,
        ToolName.BUILD: 1200,
        ToolName.VALIDATE: 600,
        ToolName.REVIEW: 600,
        ToolName.REVERSE_ENGINEER: 1800,
    }
    assert MULTI_AGENT_REVIEW_TIMEOUT_SECONDS == 1200

    server = server_module.create_server()
    tools = {t.name: t for t in server._tool_manager.list_tools()}

    for name in ("plan", "research", "brainstorm", "build", "validate", "reverse_engineer"):
        expected = DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName(name)]
        schema = tools[name].parameters["properties"]["timeout_seconds"]
        assert schema.get("default") == expected, (name, schema.get("default"))
        # The description interpolates the same constant; a re-hardcoded stale
        # phrase must fail here even though the schema default is right.
        assert f"({expected}s)" in tools[name].description, name

    # review and start_run publish no fixed default: an omitted timeout is
    # resolved by _effective_start_run_timeout to the tool's default or the
    # multi-agent budget.
    for name in ("review", "start_run"):
        schema = tools[name].parameters["properties"]["timeout_seconds"]
        assert schema.get("default") is None, name

    assert (
        f"Defaults to {DEFAULT_TOOL_TIMEOUT_SECONDS[ToolName.REVIEW]} seconds, "
        f"or {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds for multi-agent review"
    ) in tools["review"].description
    assert (
        f"Multi-agent review defaults to {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds" in tools["start_run"].description
    )
    assert f"Multi-agent start_run defaults to {MULTI_AGENT_REVIEW_TIMEOUT_SECONDS} seconds" in server.instructions


def test_wait_run_publishes_its_default_and_clamp() -> None:
    """wait_run's blocking budget is a client-visible contract.

    The 540s default lived only in the signature and its prose; flipping it to
    60 left the whole suite green while every omitted-timeout wait_run changed
    behaviour. The clamp bound is also restated in prose, which must not drift
    from the value the handler enforces.
    """
    from dobby_subagent_mcp.models import (
        DEFAULT_WAIT_RUN_TIMEOUT_SECONDS,
        MAX_WAIT_RUN_TIMEOUT_SECONDS,
    )

    assert DEFAULT_WAIT_RUN_TIMEOUT_SECONDS == 540
    assert MAX_WAIT_RUN_TIMEOUT_SECONDS == 100_000

    server = server_module.create_server()
    tools = {t.name: t for t in server._tool_manager.list_tools()}
    schema = tools["wait_run"].parameters["properties"]["timeout_seconds"]
    assert schema.get("default") == DEFAULT_WAIT_RUN_TIMEOUT_SECONDS

    description = tools["wait_run"].description
    assert f"Default {DEFAULT_WAIT_RUN_TIMEOUT_SECONDS}s" in description
    assert f"{MAX_WAIT_RUN_TIMEOUT_SECONDS:_}s" in description


@pytest.mark.asyncio
async def test_omitting_wait_run_timeout_uses_the_published_default(wired) -> None:
    """The schema default must be what actually reaches the wait."""
    from mcp.server.mcpserver import Context

    _server, tools, _runner, bg, repo = wired
    await tools["wait_run"].run({"repo_root": str(repo)}, Context())
    assert bg.calls[0][2]["timeout_seconds"] == 540
