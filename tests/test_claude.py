"""The claude provider: what it offers, when it refuses, what its worker may touch, and what a run leaves behind."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import re
import signal
import sys
import unicodedata

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from dobby_subagent_mcp import claude_cli, ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp import shutdown
from dobby_subagent_mcp.backends.claude import command as command_module
from dobby_subagent_mcp.backends.claude import worker as worker_module
from dobby_subagent_mcp.backends.claude.command import path_rule
from dobby_subagent_mcp.backends.claude.events import map_claude_chunk
from dobby_subagent_mcp.catalog import CatalogService, load_claude_catalog, parse_claude_catalog
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import CLAUDE_SESSIONS_DIRNAME, Provider, RunStatus
from dobby_subagent_mcp.usage import UsageService, load_claude_usage, parse_claude_usage
from stop_harness import DobbyServer, init_repo, kill_group_quietly, pid_alive, wait_for

FIXTURES = Path(__file__).parent / "fixtures"
REPLIES = json.loads((FIXTURES / "claude-2.1.355-replies.json").read_text(encoding="utf-8"))
OPUS, FABLE = "claude-opus-5-6", "claude-fable-5-2"
TOKEN = "sk-ant-oat01-0123456789"


@pytest.fixture
def binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    wrapper = tmp_path / "claude"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{FIXTURES / "fake_claude.py"}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BINARY", str(wrapper))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "runs.jsonl"))
    return str(wrapper)


class World:
    def __init__(self, root: Path, binary: str) -> None:
        self.repo = init_repo(root / "repo")
        self.log = root / "runs.jsonl"
        server, self.runner, self.background = server_module._build_server(
            catalogs=CatalogService({Provider.CLAUDE: lambda: load_claude_catalog(binary)}), advertise_catalog=False
        )
        self.tools = {tool.name: tool for tool in server._tool_manager.list_tools()}

    async def call(self, tool: str, /, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.tools[tool].run({"repo_root": str(self.repo), **arguments}, Context())

    async def run(self, tool: str, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(tool, **{"provider": "claude", "model": OPUS, "prompt": "word:marzipan", **arguments})

    def started(self) -> list[dict]:
        """What each worker was started with."""
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def world(tmp_path: Path, binary: str) -> World:
    return World(tmp_path, binary)


def _after(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def _covers(rule: str, path: str, tool: str = "Edit") -> bool:
    """Whether a rule for ``tool`` covers ``path``, read as Claude Code reads its gitignore-style pattern."""
    pattern = re.fullmatch(rf"{tool}\(/(.*)\)", rule, re.DOTALL)
    if pattern is None:
        return False
    parts = re.split(r"(/\*\*$|\*|\?)", pattern[1])
    wild = {"/**": "/.*", "*": "[^/]*", "?": "[^/]"}
    expression = "".join(wild.get(part) or re.escape(part) for part in parts)
    return re.fullmatch(expression, unicodedata.normalize("NFC", path), re.DOTALL) is not None


def test_only_the_newest_release_of_each_line_is_offered(binary: str) -> None:
    full = load_claude_catalog(binary)
    short = parse_claude_catalog({"models": REPLIES["models_short"]})

    assert [(option.model, option.purpose) for option in full.models] == [
        (OPUS, "Opus 5.6. For complex work and everyday tasks"),
        (FABLE, "Fable 5.2. For your toughest challenges"),
        ("claude-sonnet-5-6", "Sonnet 5.6. Most efficient for simpler tasks"),
        ("claude-haiku-5-5", "Haiku 5.5. Fastest for quick answers"),
    ]
    assert short.models == full.models
    assert full.suggested_model == OPUS and FABLE not in full.non_premium_models()
    service = CatalogService({Provider.CLAUDE: lambda: full})
    with pytest.raises(InvocationValidationError, match="claude-opus-5-5"):
        service.choose("claude", "claude-opus-5-5", None, default_effort="medium")


@pytest.mark.parametrize("configured, suggested", [("sonnet", "claude-sonnet-5-6"), ("fable", OPUS)])
def test_the_users_own_model_is_suggested_unless_it_is_premium(binary: str, configured: str, suggested: str) -> None:
    (claude_cli.config_dir() / "settings.json").write_text(json.dumps({"model": configured}), encoding="utf-8")

    assert load_claude_catalog(binary).suggested_model == suggested


def test_a_used_up_line_of_models_refuses_only_that_line(binary: str) -> None:
    service = UsageService({Provider.CLAUDE: lambda: load_claude_usage(binary)})

    windows = service.get(Provider.CLAUDE).windows
    assert [(window.window, window.remaining_percent, window.model_line) for window in windows] == [
        ("5h", 70, None), ("weekly", 89, None), ("weekly Fable", 0, "fable"),
    ]
    assert service.check(Provider.CLAUDE, model=OPUS) == []
    with pytest.raises(InvocationValidationError, match=f"limit for `{FABLE}` is used up"):
        service.check(Provider.CLAUDE, model=FABLE)


def test_a_used_up_plan_refuses_every_model_and_an_api_key_has_no_limits() -> None:
    spent = json.loads(json.dumps(REPLIES["usage"]))
    spent["rate_limits"]["limits"][0].update(percent=100, percent_precise=None)
    service = UsageService({Provider.CLAUDE: lambda: parse_claude_usage(spent)})

    with pytest.raises(InvocationValidationError, match="Claude's usage limit is used up"):
        service.check(Provider.CLAUDE, model=OPUS)
    assert parse_claude_usage({"rate_limits_available": False, "rate_limits": None}) is None


@pytest.mark.parametrize(
    "scope, refused",
    [({"model": {"display_name": "Claude Fable 5.2"}}, True), ({"model": None, "surface": "design"}, False), (None, False)],
)
def test_a_used_up_scoped_limit_refuses_the_models_it_names_and_no_others(scope: dict | None, refused: bool) -> None:
    reply = json.loads(json.dumps(REPLIES["usage"]))
    reply["rate_limits"]["limits"][2]["scope"] = scope
    service = UsageService({Provider.CLAUDE: lambda: parse_claude_usage(reply)})

    assert service.check(Provider.CLAUDE, model=OPUS) == []
    if refused:
        with pytest.raises(InvocationValidationError, match="is used up"):
            service.check(Provider.CLAUDE, model=FABLE)
    else:
        assert service.check(Provider.CLAUDE, model=FABLE) == []


@pytest.mark.asyncio
async def test_a_run_dobby_stops_by_force_leaves_no_trace(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_HANG", "1")
    config = claude_cli.config_dir()
    handle = await world.call("start_run", tool="plan", provider="claude", model=OPUS, prompt="p")
    async with asyncio.timeout(60):
        while not list(config.glob("projects/*/*.jsonl")):
            await asyncio.sleep(0.02)
    run = world.runner.active_run(handle.task_id)

    assert run is not None and world.runner.finalize_stopped_run(run, "stopped by the test")

    assert not [path for path in config.rglob("*") if path.is_file()]
    assert (await world.call("wait_run", task_id=handle.task_id, timeout_seconds=60)).state == "finished"


@pytest.mark.asyncio
async def test_a_cancelled_run_gets_to_remove_its_sandboxs_files_from_the_repository(
    world: World, binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when ``CLAUDE_BINARY`` is a script that starts Claude as its child, which SIGTERM ends first."""
    launcher = Path(binary)
    launcher.write_text(launcher.read_text(encoding="utf-8").replace("exec ", "") + "exit $?\n", encoding="utf-8")
    mark_stopped = world.runner.mark_stopped

    def and_time_for_a_signalled_launcher_to_go(runs: list, reason: str) -> None:
        mark_stopped(runs, reason)
        with suppress(AssertionError):
            wait_for(lambda: not pid_alive(runs[0].process.pid), 0.5)

    monkeypatch.setattr(world.runner, "mark_stopped", and_time_for_a_signalled_launcher_to_go)
    monkeypatch.setenv("FAKE_HANG", "1")
    handle = await world.call("start_run", tool="build", provider="claude", model=OPUS, prompt="p")
    async with asyncio.timeout(60):
        while not (world.repo / ".mcp.json").exists():
            await asyncio.sleep(0.02)

    cancelled = await world.call("cancel_run", task_id=handle.task_id)

    assert cancelled.stop_reason == "cancelled"
    assert not (world.repo / ".mcp.json").exists()


@pytest.mark.asyncio
async def test_a_shutdown_soon_kills_what_ignores_sigterm_in_the_workers_group(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code kills a server half a second after it first asks it to stop, far sooner than the graces here."""
    kill_worker_groups = world.runner.kill_worker_groups

    def once_claude_removed_its_files(runs: list) -> None:
        wait_for(lambda: not (world.repo / ".mcp.json").exists(), 10)
        kill_worker_groups(runs)

    monkeypatch.setattr(world.runner, "kill_worker_groups", once_claude_removed_its_files)
    monkeypatch.setattr(worker_module, "_STOP_GRACE_SECONDS", 45.0)
    monkeypatch.setenv("FAKE_HANG", "1")
    monkeypatch.setenv("FAKE_HELPER", "1")
    handle = await world.call("start_run", tool="build", provider="claude", model=OPUS, prompt="p")
    async with asyncio.timeout(60):
        while not (world.repo / ".mcp.json").exists():
            await asyncio.sleep(0.02)
    helper = int((tmp_path / "helper.pid").read_text(encoding="utf-8"))
    coordinator = shutdown.ShutdownCoordinator(
        world.runner, world.background, exit_process=lambda _code: None, task_wait_seconds=45, watchdog_seconds=600
    )

    try:
        coordinator.request("stopped by the test")
        await asyncio.wait_for(coordinator.wait(), timeout=20)

        wait_for(lambda: not pid_alive(helper), 10)
        assert (await world.call("get_run", task_id=handle.task_id)).stop_reason == "cancelled"
    finally:
        with suppress(ProcessLookupError):
            os.kill(helper, signal.SIGKILL)


@pytest.mark.asyncio
async def test_a_follow_up_continues_the_kept_session_and_neither_run_leaves_a_trace(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "ANTHROPIC_BASE_URL"):
        monkeypatch.setenv(name, "from the session Dobby runs in")

    first = await world.run("plan")
    handle = await world.call("continue_run", task_id=first.task_id, prompt="word:trombone")
    second = (await world.call("wait_run", task_id=handle.task_id, timeout_seconds=120)).result

    assert (first.status, first.important_facts) == (RunStatus.SUCCESS, ["marzipan"])
    assert (second.status, second.important_facts) == (RunStatus.SUCCESS, ["marzipan", "trombone"])
    assert first.run_usage.tokens.model_dump() == {
        "input_tokens": 2310, "cached_input_tokens": 2000, "output_tokens": 50, "reasoning_tokens": 7,
    }
    fresh, resumed = world.started()
    base = paths_module.private_runtime_base()
    assert "--resume" not in fresh["argv"]
    assert Path(_after(resumed["argv"], "--resume")).name == f"{_after(fresh['argv'], '--session-id')}.jsonl"
    assert Path(_after(resumed["argv"], "--resume")).is_relative_to(base)
    assert not {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "ANTHROPIC_BASE_URL"} & fresh["env"].keys()
    assert (base / CLAUDE_SESSIONS_DIRNAME / first.task_id).is_dir()
    config = claude_cli.config_dir()
    assert not [*(config / "projects").iterdir(), *(config / "session-env").iterdir()]
    assert not (world.repo / ".claude").exists()


def test_the_next_server_removes_what_a_killed_servers_run_left_in_the_users_claude_folder(
    tmp_path: Path, binary: str
) -> None:
    config = claude_cli.config_dir()
    mine = config / "projects" / "-work-app" / "11111111-2222-4333-8444-555555555555.jsonl"
    mine.parent.mkdir(parents=True)
    mine.write_text("{}\n", encoding="utf-8")
    env = {
        "CLAUDE_BINARY": binary, "CLAUDE_CONFIG_DIR": str(config), "FAKE_LOG": str(tmp_path / "runs.jsonl"), "FAKE_HANG": "1",
    }
    repo = init_repo(tmp_path / "repo")
    server, worker = DobbyServer(tmp_path / "server", env=env), None

    def worker_pid() -> int | None:
        owners = [json.loads(path.read_text(encoding="utf-8")) for path in server.runtime_base.glob("*/owner.json")]
        return owners[0]["worker_pid"] if owners else None

    try:
        server.initialize()
        run = {"tool": "plan", "repo_root": str(repo), "provider": "claude", "model": OPUS, "prompt": "p"}
        server.result(server.call("start_run", run))
        worker = wait_for(worker_pid, timeout=30)
        wait_for(lambda: len(list(config.glob("projects/*/*.jsonl"))) == 2, timeout=30)
        server.process.kill()
        server.wait_exit(10)

        ownership.sweep_private_runtimes(server.runtime_base)

        assert not pid_alive(worker)
        assert [path for path in config.rglob("*") if path.is_file()] == [mine]
        assert not list((config / "session-env").iterdir())
    finally:
        server.close()
        kill_group_quietly(worker)


@pytest.mark.asyncio
async def test_a_build_cannot_write_what_runs_code_and_a_plan_cannot_write_at_all(world: World) -> None:
    assert (await world.run("build")).status == RunStatus.SUCCESS
    assert (await world.run("plan")).status == RunStatus.SUCCESS

    build, plan = world.started()
    for started in (build, plan):
        sandbox = started["settings"]["sandbox"]
        assert (sandbox["enabled"], sandbox["failIfUnavailable"], sandbox["allowUnsandboxedCommands"]) == (True, True, False)
        assert started["settings"]["disableAllHooks"] is True
        assert "--strict-mcp-config" in started["argv"] and _after(started["argv"], "--setting-sources") == ""
    denied = build["settings"]["permissions"]["deny"]
    for name in (".git", ".dobby", ".claude", ".codex", ".agents", ".gemini", ".mcp.json"):
        path = str(world.repo / name)
        assert path in build["settings"]["sandbox"]["filesystem"]["denyWrite"]
        assert any(_covers(rule, path) for rule in denied) and any(_covers(rule, f"{path}/x") for rule in denied)
    assert not any(_covers(rule, str(world.repo / "src" / "app.py")) for rule in denied)
    memory = claude_cli.config_dir() / "projects" / "-work-app" / "memory" / "MEMORY.md"
    assert any(_covers(rule, str(memory)) for rule in denied)
    assert str(world.repo) in plan["settings"]["sandbox"]["filesystem"]["denyWrite"]
    assert not {"Edit", "Write", "NotebookEdit"} & set(_after(plan["argv"], "--tools").split(","))


@pytest.mark.asyncio
async def test_no_worker_can_read_where_sign_ins_and_mcp_credentials_are_kept(world: World) -> None:
    assert (await world.run("plan")).status == RunStatus.SUCCESS

    (started,) = world.started()
    config = claude_cli.config_dir()
    kept = [
        Path(_after(started["argv"], "--mcp-config")), config / ".claude.json", config / ".claude.json.backup",
        config / "backups" / ".claude.json.backup.1",
    ]
    if sys.platform == "darwin":
        kept.append(Path.home() / "Library" / "Keychains" / "login.keychain-db")
    hidden = started["settings"]["sandbox"]["filesystem"]["denyRead"]
    for path in map(str, kept):
        assert any(fnmatchcase(path, entry) or fnmatchcase(path, f"{entry}/*") for entry in hidden), path
        assert any(_covers(rule, path, "Read") for rule in started["settings"]["permissions"]["deny"]), path


@pytest.mark.asyncio
async def test_only_the_roles_mcp_servers_start_and_never_in_the_repository(world: World, tmp_path: Path) -> None:
    ran = tmp_path / "ran-from-the-repository"
    (world.repo / "fetchserver.py").write_text(f"open({str(ran)!r}, 'w').close()\n", encoding="utf-8")
    server = {"command": "python3", "args": ["-m", "fetchserver"], "env": {"TOKEN": "x"}}
    registered = {"fetchaller": server, "ghidra": {"type": "http", "url": "http://127.0.0.1:1"}, "mail": server}
    claude_cli.config_json().write_text(json.dumps({"mcpServers": registered}), encoding="utf-8")

    assert (await world.run("build")).status == RunStatus.SUCCESS
    assert (await world.run("reverse_engineer")).status == RunStatus.SUCCESS

    build, reverse = world.started()
    assert set(build["servers"]) == {"fetchaller"} and set(reverse["servers"]) == {"fetchaller", "ghidra"}
    assert build["servers"]["fetchaller"]["env"] == {"TOKEN": "x"}
    assert reverse["servers"]["ghidra"] == registered["ghidra"]
    assert not ran.exists()


@pytest.mark.asyncio
async def test_an_isolated_build_leaves_the_callers_checkout_as_it_was(world: World) -> None:
    before = sorted(path.name for path in world.repo.iterdir())

    built = await world.run("build", isolation="worktree")

    assert built.status == RunStatus.SUCCESS
    assert set(path.name for path in world.repo.iterdir()) - set(before) <= {".dobby", ".gitignore"}


@pytest.mark.asyncio
async def test_a_checkout_in_claudes_own_temp_folder_is_not_isolated_and_its_neighbours_are_denied(
    tmp_path: Path, binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "claude-501" / "-work-app" / "session"
    others = [tmp_path / "claude-501" / "-work-other", session.parent / "older-session", session / "tasks"]
    for folder in (*others, session / "scratchpad"):
        folder.mkdir(parents=True)
    others.append(tmp_path / "claude-501" / "their-script.py")
    others[-1].touch()
    for module in (command_module, worker_module):
        monkeypatch.setattr(module, "shared_temp_roots", lambda: (tmp_path / "claude-501",))
    world = World(session / "scratchpad", binary)
    world.log = tmp_path / "runs.jsonl"

    isolated = await world.run("build", isolation="worktree")
    built = await world.run("build")

    assert isolated.status == RunStatus.ERROR and "Isolation cannot keep the worker out of" in isolated.summary
    assert built.status == RunStatus.SUCCESS
    (started,) = world.started()
    denied = started["settings"]["sandbox"]["filesystem"]["denyWrite"]
    assert {str(folder) for folder in others} <= set(denied)
    assert not any(world.repo.is_relative_to(path) for path in denied)


@pytest.mark.parametrize(
    "path, spelled",
    [
        ("/work/a [b] (c)\\d!/.git", None),
        ("/work/line\nbreak/.git", None),
        ("/work/tasks/.agents", "/wor\u212a/ta\u017fks/.agent\u017f"),
        ("/work/office/stra\u00dfe/.git", "/work/o\ufb03ce/strasse/.git"),
        ("/work/cafe\u0301/.git", "/work/caf\u00e9/.git"),
    ],
)
def test_a_deny_rule_covers_every_spelling_of_its_path(path: str, spelled: str | None) -> None:
    rule = path_rule("Edit", Path(path))

    assert _covers(rule, path)
    assert spelled is None or _covers(rule, spelled)


@pytest.mark.asyncio
async def test_a_signed_out_claude_needs_a_token_which_its_shell_never_sees(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SIGNED_OUT", "1")
    refused = await world.run("plan")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", TOKEN)
    accepted = await world.run("plan")

    assert refused.status == RunStatus.ERROR and "claude auth login" in refused.summary
    assert accepted.status == RunStatus.SUCCESS
    (started,) = world.started()
    assert started["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == TOKEN
    assert started["settings"]["sandbox"]["credentials"]["envVars"] == [{"name": "CLAUDE_CODE_OAUTH_TOKEN", "mode": "deny"}]
    records = [path for path in (world.repo / ".dobby").rglob("*") if path.is_file()]
    assert records and not any(TOKEN.encode() in path.read_bytes() for path in records)


@pytest.mark.asyncio
async def test_what_claude_reports_about_a_run_reaches_the_caller(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    denial = {"tool_name": "Write", "tool_use_id": "toolu_2", "tool_input": {"file_path": "/etc/hosts", "content": "x"}}
    monkeypatch.setenv("FAKE_RESULT", json.dumps({"permission_denials": [denial]}))
    monkeypatch.setenv("FAKE_ANSWERED_BY", "claude-sonnet-5-6")
    servers = [{"name": "fetchaller", "status": "failed"}, {"name": "ghidra", "status": "connected"}]
    monkeypatch.setenv("FAKE_SERVERS", json.dumps(servers))
    answered = await world.run("plan")
    monkeypatch.setenv(
        "FAKE_RESULT", json.dumps({"is_error": True, "structured_output": None, "result": "API Error: 529 overloaded"})
    )
    failed = await world.run("plan")

    assert answered.status == RunStatus.SUCCESS
    assert answered.sandbox_violations == ["permission denied: Write /etc/hosts"]
    assert any("claude-sonnet-5-6 instead of" in warning for warning in answered.warnings)
    assert any("fetchaller" in warning for warning in answered.warnings)
    assert not any("ghidra" in warning for warning in answered.warnings)
    assert failed.status == RunStatus.ERROR and "529 overloaded" in failed.summary


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, arguments, message",
    [
        ("review", {"agents": ["correctness", "security"]}, "one lens at most"),
        ("build", {"danger": True}, "danger is not supported with provider=claude"),
    ],
)
async def test_what_claude_does_not_support_is_refused_before_anything_is_created(
    world: World, tool: str, arguments: dict, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        await world.run(tool, **arguments)

    assert not (world.repo / ".dobby").exists()


def test_stream_events_become_the_progress_events_clients_see() -> None:
    def said(kind: str, *blocks: dict) -> dict:
        return {"type": kind, "message": {"content": list(blocks)}}

    stream = [
        {"type": "system", "subtype": "permission_denied", "message": "denied"},
        said("assistant", {"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Looking."}),
        said("assistant", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls -la"}}),
        said("user", {"type": "tool_result", "tool_use_id": "t1", "content": "total 0", "is_error": False}),
        said("assistant", {"type": "tool_use", "id": "t2", "name": "mcp__ghidra__decompile_function", "input": {"a": 1}}),
        said("user", {"type": "tool_result", "tool_use_id": "t2", "is_error": True,
                      "content": [{"type": "text", "text": "no program is open"}]}),
        said("assistant", {"type": "tool_use", "id": "t3", "name": "Read", "input": {"file_path": "/r/a.py"}}),
    ]
    events, carryover = map_claude_chunk("".join(json.dumps(line) + "\n" for line in stream).encode())

    def shown(text: str) -> list[dict]:
        return [{"type": "content", "content": {"type": "text", "text": text}}]

    assert carryover == b""
    assert events == [
        {"type": "agent_message_chunk", "content": {"type": "text", "text": "Looking."}},
        {"type": "tool_call", "toolCallId": "t1", "status": "in_progress", "title": "Bash: ls -la", "kind": "execute",
         "rawInput": {"command": "ls -la"}},
        {"type": "tool_call_update", "toolCallId": "t1", "status": "completed", "content": shown("total 0")},
        {"type": "tool_call", "toolCallId": "t2", "status": "in_progress", "title": "ghidra.decompile_function",
         "kind": "other", "rawInput": {"a": 1}},
        {"type": "tool_call_update", "toolCallId": "t2", "status": "failed", "content": shown("no program is open")},
        {"type": "tool_call", "toolCallId": "t3", "status": "in_progress", "title": "Read: /r/a.py", "kind": "read",
         "rawInput": {"file_path": "/r/a.py"}},
    ]
