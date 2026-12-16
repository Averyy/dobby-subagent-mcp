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
from dobby_subagent_mcp.catalog import Catalog, CatalogService, ModelOption
from dobby_subagent_mcp.models import (
    AsyncRunHandle,
    Provider,
    ProviderUsage,
    RunListResponse,
    RunLookupResponse,
    ToolName,
    ToolResponse,
    UsageWindow,
)
from dobby_subagent_mcp.usage import UsageService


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
    return _wire(tmp_path, monkeypatch)


def _wire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


@pytest.mark.asyncio
async def test_low_usage_refuses_the_premium_model_unless_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under 10% left, a premium request is refused naming the cheaper model; allow_premium runs it anyway."""
    from mcp.server.mcpserver import Context

    options = tuple(ModelOption(m, ("medium",), m) for m in ("gpt-6.2-sol", "gpt-6.2-astra"))
    monkeypatch.setattr(
        server_module,
        "create_catalogs",
        lambda: CatalogService({Provider.CODEX: lambda: Catalog(Provider.CODEX, options, "gpt-6.2-sol")}),
    )
    low = ProviderUsage(windows=[UsageWindow(window="5h", remaining_percent=8), UsageWindow(window="weekly", remaining_percent=60)])
    monkeypatch.setattr(server_module, "create_usage", lambda: UsageService({Provider.CODEX: lambda: low}))
    _server, tools, runner, _bg, repo = _wire(tmp_path, monkeypatch)
    call = {"provider": "codex", "prompt": "p", "repo_root": str(repo)}

    with pytest.raises(Exception) as refused:
        await tools["build"].run({**call, "model": "gpt-6.2-astra"}, Context())
    assert "gpt-6.2-sol" in str(refused.value)
    assert runner.calls == []

    await tools["build"].run({**call, "model": "gpt-6.2-astra", "allow_premium": True}, Context())
    await tools["build"].run({**call, "model": "gpt-6.2-sol"}, Context())
    assert [c["request"].model for c in runner.calls] == ["gpt-6.2-astra", "gpt-6.2-sol"]
    assert any("allow_premium" in w for w in runner.calls[0]["warnings"])
    assert not any("allow_premium" in w for w in runner.calls[1]["warnings"])

    # start_run is checked the same way, and hands off through prepare_async (the fake runner has no blocking prepare).
    with pytest.raises(Exception, match="premium model"):
        await tools["start_run"].run({**call, "tool": "build", "model": "gpt-6.2-astra"}, Context())
    await tools["start_run"].run({**call, "tool": "build", "model": "gpt-6.2-sol"}, Context())
    assert runner.calls[-1]["prepared"] and runner.calls[-1]["request"].model == "gpt-6.2-sol"

    listed = await tools["list_models"].run({"provider": "codex"}, Context())
    assert {m.model: m.premium for m in listed.providers[0].models} == {"gpt-6.2-sol": False, "gpt-6.2-astra": True}

    # continue_run takes no allow_premium, so a follow-up of a premium run must never be refused for its model.
    record = SimpleNamespace(
        tool=ToolName.BUILD, provider=Provider.CODEX, model="gpt-6.2-astra", reasoning_effort="medium",
        session_id="01a23fbb-30f2-7521-92ee-7886ceb2d80f", extra_roots=[], agents=[], usage=None, workspace_task_id=None, files=None,
    )
    monkeypatch.setattr(server_module.retained_sessions, "load_or_explain", lambda *_a, **_k: record)
    monkeypatch.setattr(server_module.retained_sessions, "sweep_quietly", lambda: None)
    await tools["continue_run"].run({"repo_root": str(repo), "task_id": "t0", "prompt": "more"}, Context())
    assert runner.calls[-1]["follow_up"] is not None
    assert runner.calls[-1]["request"].model == "gpt-6.2-astra"
