"""continue_run for Gemini runs, end to end: a real server, runner and background manager with the fake ``agy``.

The fake (``fixtures/stop_fake_worker.py``) keeps a conversation the way ``agy`` does when ``FAKE_CONVERSATION_ID``
is set: one SQLite file in ``$HOME/.gemini/antigravity-cli/conversations`` that ``agy --conversation <id>`` resumes
in place, with a ``brain/`` transcript, caches and a presence lock beside it. Its steps continue the conversation's
count and its result reports the conversation's whole usage and duration so far, as ``agy``'s does. HOME, the
private runtime base and the user's home stay in pytest's temporary tree (conftest), and every worker group a test
starts is killed afterwards. The last section drives the real stdio server.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import retained_sessions
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.backends.gemini import worker as gemini_worker_module
from dobby_subagent_mcp.models import (
    GEMINI_SESSIONS_DIRNAME,
    AsyncRunState,
    Provider,
    ResultArtifactState,
    ReviewDetails,
    StopReason,
    TokenUsage,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.paths import create_run_artifacts, write_json
from stop_harness import (
    MODELS,
    DobbyServer,
    init_repo,
    kill_group_quietly,
    make_fake_bins,
    wait_for,
    worker_state,
)

CONVERSATION = "5b1f8e0a-2c4d-4e6f-9a1b-3c5d7e9f1a2b"
DATABASE = f"{CONVERSATION}.db"
GEMINI_ONLY_ON_MACOS = pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
# What each fake turn reports, and the conversation's total after one, two and three of them.
FIRST_TURN = {"input_tokens": 3, "cache_read_tokens": 4, "output_tokens": 2, "thinking_tokens": 1}
SECOND_TURN = {"input_tokens": 10, "cache_read_tokens": 6, "output_tokens": 5, "thinking_tokens": 2}
THIRD_TURN = {"input_tokens": 100, "cache_read_tokens": 0, "output_tokens": 50, "thinking_tokens": 20}
MISSING_CONVERSATION = (
    "no kept session was found for it: agy never reported a conversation or exited without finishing its turn, or "
    "the kept session has since been removed. Start a new run."
)


def _tokens(usage: dict) -> TokenUsage:
    """``usage`` as agy reports it, as Dobby reports it: the cache reads are part of the input."""
    return TokenUsage(
        input_tokens=usage["input_tokens"] + usage["cache_read_tokens"],
        cached_input_tokens=usage["cache_read_tokens"],
        output_tokens=usage["output_tokens"],
        reasoning_tokens=usage["thinking_tokens"],
    )


def _sum(*turns: dict) -> dict:
    return {key: sum(turn[key] for turn in turns) for key in FIRST_TURN}


@dataclass
class World:
    repo: Path
    home: Path
    tools: dict
    runner: object
    background: object
    groups: list[int] = field(default_factory=list)

    async def call(self, name: str, arguments: dict):  # type: ignore[no-untyped-def]
        return await self.tools[name].run(arguments, Context())

    async def finish(self, task_id: str):  # type: ignore[no-untyped-def]
        """Wait for a background run, and remember its worker group to kill."""
        lookup = await self.call("wait_run", {"repo_root": str(self.repo), "task_id": task_id, "timeout_seconds": 120})
        state = worker_state(self.repo / ".dobby" / "runs" / task_id)
        if state is not None:
            self.groups.append(state["pgid"])
        assert lookup.state == AsyncRunState.FINISHED, lookup
        return lookup

    async def start(self, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(
            "start_run", {"repo_root": str(self.repo), "provider": "gemini", "model": "gemini-test", **arguments}
        )

    async def parent(self, **arguments: object) -> str:
        """A finished run whose conversation was kept; its task id."""
        handle = await self.start(**{"tool": "plan", "prompt": "first", **arguments})
        lookup = await self.finish(handle.task_id)
        assert lookup.status.value == "success", lookup.result
        return handle.task_id

    async def follow(self, task_id: str, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(
            "continue_run", {"repo_root": str(self.repo), "task_id": task_id, "prompt": "and then", **arguments}
        )

    async def result(self, task_id: str) -> ToolResponse:
        return (await self.call("get_run", {"repo_root": str(self.repo), "task_id": task_id})).result

    def state(self, task_id: str) -> dict | None:
        return worker_state(_run_dir(self, task_id))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bins = make_fake_bins(tmp_path / "bin")
    home = tmp_path / "user-home"
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / ".gemini" / "config").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AGY_BINARY", str(bins["agy"]))
    monkeypatch.setenv("FAKE_SILENCE", "0")
    monkeypatch.setenv("FAKE_CONVERSATION_ID", CONVERSATION)
    monkeypatch.setenv("FAKE_AGY_TURN_USAGE", json.dumps(FIRST_TURN))
    # These flows also run on Linux CI; the platform check has its own tests.
    monkeypatch.setattr(gemini_worker_module, "ensure_gemini_platform", lambda: None)
    repo = init_repo(tmp_path / "repo")
    server, runner, background = server_module._build_server(advertise_catalog=False)
    created = World(
        repo, home.resolve(), {tool.name: tool for tool in server._tool_manager.list_tools()}, runner, background
    )
    yield created
    for pgid in created.groups:
        kill_group_quietly(pgid)


def _store(task_id: str) -> Path:
    return paths_module.private_runtime_base() / GEMINI_SESSIONS_DIRNAME / task_id


def _hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _run_dir(world: World, task_id: str) -> Path:
    return world.repo / ".dobby" / "runs" / task_id


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _conversation(task_id: str) -> dict:
    """What the fake keeps in a store's conversation file."""
    connection = sqlite3.connect(_store(task_id) / "data" / "conversations" / DATABASE)
    try:
        return {key: json.loads(value) for key, value in connection.execute("SELECT key, value FROM meta")}
    finally:
        connection.close()


def _refusal(name: str, message: str) -> str:
    return f"Error executing tool {name}: {message}"


def _cannot(task_id: str, reason: str) -> str:
    return f"Run {task_id} cannot be continued: {reason}"


# ------------------------------------------------------------------ the happy path


@pytest.mark.asyncio
async def test_a_finished_gemini_run_keeps_only_its_conversation_and_says_until_when(world: World) -> None:
    parent = await world.parent()

    store = _store(parent)
    # One file, beside none of the brain, caches, presence locks or summaries the fake agy left in its HOME.
    assert sorted(path.relative_to(store).as_posix() for path in store.rglob("*")) == [
        ".lock", "data", "data/conversations", f"data/conversations/{DATABASE}", "session.json",
    ]
    assert not os.path.lexists(paths_module.private_runtime_base() / parent)
    record = _json(store / "session.json")
    assert (record["provider"], record["session_id"], record["tool"]) == ("gemini", CONVERSATION, "plan")
    # The conversation's whole usage when the run ended, which the next follow-up takes off its own.
    assert record["usage"] == _tokens(FIRST_TURN).model_dump(mode="json")
    lookup = await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})
    assert lookup.continuable_until == retained_sessions.utc_iso(record["expires_at"])
    assert lookup.result.provider == Provider.GEMINI
    assert not any(w.startswith(retained_sessions.RETENTION_ISSUE_PREFIX) for w in lookup.result.warnings)
    listed = await world.call("list_runs", {"repo_root": str(world.repo)})
    assert [(run.task_id, run.continuable_until) for run in listed.runs] == [(parent, lookup.continuable_until)]


@pytest.mark.asyncio
async def test_continue_run_resumes_the_conversation_in_a_new_background_run(world: World) -> None:
    parent = await world.parent()
    kept = _hashes(_store(parent))

    handle = await world.follow(parent, files=["README.md"], important_context="keep it short")

    assert handle.task_id != parent and handle.parent_task_id == parent
    assert handle.state == AsyncRunState.RUNNING and handle.provider == Provider.GEMINI
    assert handle.summary.startswith(
        f"Started follow-up plan run {handle.task_id} continuing {parent}. Call wait_run(task_id='{handle.task_id}')"
    )
    lookup = await world.finish(handle.task_id)
    assert lookup.status.value == "success" and lookup.parent_task_id == parent
    assert lookup.result.parent_task_id == parent

    state = world.state(handle.task_id)
    assert state["argv"][-2:] == ["--conversation", CONVERSATION]
    assert state["resume_id"] == state["conversation_id"] == CONVERSATION
    # It continued the parent's two steps, in a conversation it found in its own private HOME, and nothing else
    # of the parent's: no brain, no caches, no summaries.
    assert state["conversation_steps_before"] == 2
    assert state["agy_state_before"] == ["conversations", f"conversations/{DATABASE}"]
    assert state["home"] != world.state(parent)["home"]
    # The answer is the conversation's second turn: the fake only knows it from the file it was restored.
    assert lookup.result.summary == "fake done, turn 2"
    run_dir = _run_dir(world, handle.task_id)
    assert _json(run_dir / "result.json")["parent_task_id"] == parent
    assert _json(run_dir / "request.json")["parent_task_id"] == parent
    prompt = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert f"follow-up to your earlier turn in this session, Dobby run {parent}" in prompt
    assert "and then" in prompt and "- README.md" in prompt and "keep it short" in prompt
    assert "You are still Gemini running as a delegated worker" in prompt
    # The continued run's store is only read, however much the follow-up changed its own copy.
    assert _hashes(_store(parent)) == kept
    # The follow-up keeps its own conversation, the continued run's turn and its own in one file.
    follow_up_record = _json(_store(handle.task_id) / "session.json")
    assert (follow_up_record["provider"], follow_up_record["session_id"]) == ("gemini", CONVERSATION)
    assert _conversation(handle.task_id)["turns"] == 2 and _conversation(parent)["turns"] == 1
    parent_lookup = await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})
    assert parent_lookup.parent_task_id is None and parent_lookup.continuable_until is not None


@pytest.mark.asyncio
async def test_a_follow_ups_usage_is_its_own_not_the_conversations(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await world.parent()
    parent_usage = (await world.result(parent)).run_usage
    assert parent_usage.tokens == _tokens(FIRST_TURN) and parent_usage.tokens_complete is True

    monkeypatch.setenv("FAKE_AGY_TURN_USAGE", json.dumps(SECOND_TURN))
    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    # agy's result holds both turns; the follow-up reports what it added.
    assert _tokens(_sum(FIRST_TURN, SECOND_TURN)) != _tokens(SECOND_TURN)
    assert lookup.result.run_usage.tokens == _tokens(SECOND_TURN)
    assert lookup.result.run_usage.tokens_complete is True
    assert _json(_store(handle.task_id) / "session.json")["usage"] == _tokens(
        _sum(FIRST_TURN, SECOND_TURN)
    ).model_dump(mode="json")


@pytest.mark.asyncio
async def test_a_follow_ups_duration_is_its_own_not_the_conversations(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_TURN_SECONDS", "3600")
    parent = await world.parent()

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    # The fake's result says the conversation has run 7,200 seconds; the follow-up took a moment.
    assert _conversation(handle.task_id)["seconds"] == 7200
    assert 0 <= lookup.result.duration_ms < 120_000


@pytest.mark.asyncio
async def test_a_follow_ups_usage_never_adds_its_ancestry_again_down_a_chain(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await world.parent()
    costs = []
    previous = parent
    for turn in (SECOND_TURN, THIRD_TURN, FIRST_TURN):
        monkeypatch.setenv("FAKE_AGY_TURN_USAGE", json.dumps(turn))
        handle = await world.follow(previous)
        lookup = await world.finish(handle.task_id)
        costs.append((lookup.result.run_usage.tokens, lookup.result.run_usage.tokens_complete))
        previous = handle.task_id

    assert costs == [(_tokens(turn), True) for turn in (SECOND_TURN, THIRD_TURN, FIRST_TURN)]
    # One conversation, four turns, however many runs it took.
    assert _conversation(previous)["turns"] == 4
    assert _json(_store(previous) / "session.json")["usage"] == _tokens(
        _sum(FIRST_TURN, SECOND_TURN, THIRD_TURN, FIRST_TURN)
    ).model_dump(mode="json")


@pytest.mark.asyncio
async def test_a_follow_up_of_a_run_whose_usage_is_unknown_reports_no_tokens(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = await world.parent()
    # A run that reported no usage keeps a record without one.
    record = _json(_store(parent) / "session.json")
    del record["usage"]
    (_store(parent) / "session.json").write_text(json.dumps(record), encoding="utf-8")

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success"
    assert lookup.result.run_usage.tokens is None and lookup.result.run_usage.tokens_complete is False


@pytest.mark.asyncio
async def test_two_follow_ups_of_one_run_each_resume_the_same_untouched_conversation(world: World) -> None:
    parent = await world.parent()
    kept = _hashes(_store(parent))

    first = await world.follow(parent, prompt="one")
    second = await world.follow(parent, prompt="two")
    results = [await world.finish(first.task_id), await world.finish(second.task_id)]

    assert [result.status.value for result in results] == ["success", "success"]
    assert [result.result.summary for result in results] == ["fake done, turn 2", "fake done, turn 2"]
    states = [world.state(handle.task_id) for handle in (first, second)]
    assert [state["conversation_steps_before"] for state in states] == [2, 2]
    assert [state["resume_id"] for state in states] == [CONVERSATION, CONVERSATION]
    assert states[0]["home"] != states[1]["home"]
    # Neither saw the other's turn, and neither changed the continued run's conversation.
    assert [_conversation(handle.task_id)["turns"] for handle in (first, second)] == [2, 2]
    assert _hashes(_store(parent)) == kept


@pytest.mark.asyncio
async def test_a_follow_up_inherits_tool_provider_model_roots_lens_and_effort(world: World, tmp_path: Path) -> None:
    extra = tmp_path / "shared"
    extra.mkdir()
    parent = await world.parent(
        tool="research", model="gemini-test", extra_roots=[str(extra)], reasoning_effort="low", timeout_seconds=400
    )

    handle = await world.follow(parent)
    await world.finish(handle.task_id)

    request = _json(_run_dir(world, handle.task_id) / "request.json")
    assert request["tool"] == "research"
    assert (request["request"]["provider"], request["request"]["model"]) == ("gemini", "gemini-test")
    assert request["request"]["extra_roots"] == [str(extra)]
    assert request["request"]["danger"] is False
    assert request["resolved"]["reasoning_effort"] == "low"
    argv = world.state(handle.task_id)["argv"]
    assert argv[argv.index("--effort") + 1] == "low" and argv[argv.index("--model") + 1] == "gemini-test"
    assert handle.provider == Provider.GEMINI and handle.reasoning_effort == "low"


@pytest.mark.asyncio
async def test_a_follow_up_of_a_direct_review_keeps_its_lens(world: World) -> None:
    parent = await world.parent(tool="review", agents=["security"])

    handle = await world.follow(parent, reasoning_effort="medium", timeout_seconds=300)
    await world.finish(handle.task_id)

    request = _json(_run_dir(world, handle.task_id) / "request.json")
    assert (request["tool"], request["request"]["agents"]) == ("review", ["security"])
    assert request["resolved"]["reasoning_effort"] == "medium" and request["request"]["timeout_seconds"] == 300


@pytest.mark.asyncio
async def test_a_journal_a_run_left_goes_with_its_database_into_every_follow_up(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_WAL", "1")
    parent = await world.parent()
    assert (_store(parent) / "data" / "conversations" / f"{DATABASE}-wal").read_bytes() == b"journal"

    monkeypatch.delenv("FAKE_AGY_WAL")
    handle = await world.follow(parent)
    await world.finish(handle.task_id)

    assert world.state(handle.task_id)["agy_state_before"] == [
        "conversations", f"conversations/{DATABASE}", f"conversations/{DATABASE}-wal"
    ]


# ------------------------------------------------------------------ everything else is worked out again


def _git(world: World, *args: str) -> None:
    subprocess.run(["git", "-C", str(world.repo), *args], check=True, capture_output=True)


def _conversation_root(parent: str) -> Path:
    """Where the run that started the conversation had its private runtime, and its workspace."""
    return paths_module.private_runtime_base().resolve() / parent


async def _worker_states(world: World, *task_ids: str) -> list[dict]:
    """Each run's worker state, once its fake agy has written it; the loop keeps running meanwhile."""
    deadline = time.monotonic() + 60
    while True:
        states = [world.state(task_id) for task_id in task_ids]
        if all(states):
            world.groups.extend(state["pgid"] for state in states)
            return states
        assert time.monotonic() < deadline, "a worker never started"
        await asyncio.sleep(0.05)


# ------------------------------------------------------------------ the directory a resumed conversation runs in


@pytest.mark.asyncio
async def test_a_follow_up_can_run_commands_in_the_directory_its_conversation_runs_them_in(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """agy runs a resumed conversation's commands in the first run's workspace, which that run's cleanup removed."""
    # The first worker leaves a file in its own workspace.
    monkeypatch.setenv("FAKE_WRITES", json.dumps({"left-by-the-first-run": "x"}))
    parent = await world.parent(tool="build")
    monkeypatch.delenv("FAKE_WRITES")
    root = _conversation_root(parent)
    workspace = str(root / "workspace")
    first = world.state(parent)
    assert (first["cwd"], first["command_directory"]) == (workspace, workspace)
    assert f"write_file({workspace})" not in first["settings"]["permissions"]["deny"]
    assert not os.path.lexists(root)

    previous = parent
    for _turn in range(2):
        handle = await world.follow(previous)
        lookup = await world.finish(handle.task_id)
        assert lookup.status.value == "success", lookup.result
        state = world.state(handle.task_id)
        # It exists, empty, and is where agy itself runs: a follow-up of a follow-up uses the first run's too.
        assert (state["command_directory"], state["command_directory_entries"]) == (workspace, [])
        assert state["cwd"] == workspace
        # Never written: other follow-ups share it, and agy acts on what its workspace holds.
        assert f"write_file({workspace})" in state["settings"]["permissions"]["deny"]
        prompt = (_run_dir(world, handle.task_id) / "prompt.txt").read_text(encoding="utf-8")
        assert "your current directory is read-only" in prompt
        record = _json(_store(handle.task_id) / "session.json")
        assert record["workspace_task_id"] == parent
        # Gone again, and so is the follow-up's own runtime.
        assert not os.path.lexists(root)
        assert not os.path.lexists(paths_module.private_runtime_base() / handle.task_id)
        previous = handle.task_id
    assert _json(_store(parent) / "session.json")["workspace_task_id"] == parent
    prompt = (_run_dir(world, parent) / "prompt.txt").read_text(encoding="utf-8")
    assert "read-only in this follow-up" not in prompt and "your current directory is read-only" not in prompt


@pytest.mark.asyncio
async def test_follow_ups_running_at_once_share_the_workspace_and_the_last_one_removes_it(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await world.parent()
    root = _conversation_root(parent)
    monkeypatch.setenv("FAKE_FORK_SILENCE", "120")

    first = await world.follow(parent, prompt="one")
    second = await world.follow(parent, prompt="two")
    states = await _worker_states(world, first.task_id, second.task_id)

    assert [(state["cwd"], state["command_directory_entries"]) for state in states] == [
        (str(root / "workspace"), [])
    ] * 2

    async def stop(task_id: str) -> None:
        await world.call("cancel_run", {"repo_root": str(world.repo), "task_id": task_id})
        # cancel_run waits only so long for a run to unwind; a loaded machine can take longer.
        deadline = time.monotonic() + 60
        while world.runner.active_run(task_id) is not None:
            assert time.monotonic() < deadline, "the run never unwound"
            await asyncio.sleep(0.05)

    await stop(first.task_id)
    assert (root / "workspace").is_dir()
    await stop(second.task_id)
    assert not os.path.lexists(root)


@pytest.mark.asyncio
async def test_a_follow_up_whose_workspace_cannot_be_put_back_fails_without_starting_a_worker(world: World) -> None:
    parent = await world.parent()
    root = _conversation_root(parent)
    # As if the first run's private runtime had never been removed.
    root.mkdir()
    (root / ".lock").write_text("", encoding="utf-8")
    (root / "owner.json").write_text("{}", encoding="utf-8")

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert (lookup.status.value, lookup.stop_reason) == ("error", StopReason.ERROR)
    assert lookup.summary.startswith(f"Dobby could not put back {root / 'workspace'}")
    assert "could not remove" in lookup.summary
    assert lookup.result.sandbox_violations == [] and world.state(handle.task_id) is None
    assert (root / "owner.json").exists()
    assert not os.path.lexists(paths_module.private_runtime_base() / handle.task_id)



@pytest.mark.asyncio
async def test_a_follow_ups_permission_rules_and_mode_are_worked_out_for_the_repository_as_it_is_now(world: World) -> None:
    parent = await world.parent(tool="build")
    first = world.state(parent)["settings"]
    hooks = f"write_file({world.repo}/tools/hooks)"
    assert hooks not in first["permissions"]["deny"]

    # The repository changed since: git now runs its hooks from a directory the worker must not write.
    _git(world, "config", "core.hooksPath", "tools/hooks")
    handle = await world.follow(parent)
    await world.finish(handle.task_id)

    settings = world.state(handle.task_id)["settings"]
    assert settings["agentMode"] == "" and settings["enableTerminalSandbox"] is True
    assert settings["toolPermission"] == "proceed-in-sandbox" and settings["allowNonWorkspaceAccess"] is False
    assert hooks in settings["permissions"]["deny"]
    assert f"write_file({world.repo}/.git)" in settings["permissions"]["deny"]
    assert f"write_file({world.repo})" in settings["permissions"]["allow"]
    # Its own run's rules: the scratch directory of this run, not of the continued one.
    assert settings != first
    assert settings["permissions"]["allow"][0] != first["permissions"]["allow"][0]


@pytest.mark.asyncio
async def test_a_follow_ups_mcp_servers_are_the_roles_servers_as_the_users_config_is_now(world: World) -> None:
    config = world.home / ".gemini" / "config" / "mcp_config.json"

    def write(servers: dict) -> None:
        config.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")

    write({"fetchaller": {"command": "fetchaller-old"}, "other": {"command": "other"}})
    parent = await world.parent()
    assert set(world.state(parent)["mcp_config"]["mcpServers"]) == {"fetchaller"}
    assert "mcp(fetchaller/*)" in world.state(parent)["settings"]["permissions"]["allow"]

    # The server changed and a new one appeared since the parent ran.
    write({"fetchaller": {"command": "fetchaller-new"}, "extra": {"command": "extra"}})
    handle = await world.follow(parent)
    await world.finish(handle.task_id)

    state = world.state(handle.task_id)
    assert state["mcp_config"]["mcpServers"] == {
        "fetchaller": {"command": "fetchaller-new", "env": {"HOME": str(world.home)}}
    }
    assert "mcp(fetchaller/*)" in state["settings"]["permissions"]["allow"]
    assert "mcp(*)" not in state["settings"]["permissions"]["deny"]


@pytest.mark.asyncio
async def test_a_follow_up_to_a_role_with_no_mcp_servers_gets_none_of_the_users(world: World) -> None:
    (world.home / ".gemini" / "config" / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"fetchaller": {"command": "fetchaller"}}}), encoding="utf-8"
    )
    parent = await world.parent(tool="review", agents=["security"])
    assert world.state(parent)["mcp_config"]["mcpServers"] == {}

    handle = await world.follow(parent)
    await world.finish(handle.task_id)

    assert world.state(handle.task_id)["mcp_config"]["mcpServers"] == {}
    assert "mcp(*)" in world.state(handle.task_id)["settings"]["permissions"]["deny"]


@pytest.mark.asyncio
async def test_a_mutating_follow_up_reports_only_its_own_changes(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    (world.repo / "b.txt").write_text("v1\n", encoding="utf-8")
    _git(world, "add", "b.txt")
    _git(world, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "b")
    # agy works in an empty scratch directory, so the fake's writes name the repository by path.
    monkeypatch.setenv(
        "FAKE_WRITES", json.dumps({str(world.repo / "a.txt"): "parent\n", str(world.repo / "b.txt"): "v2\n"})
    )
    parent = await world.parent(tool="build")
    assert sorted((await world.result(parent)).files_changed) == ["a.txt", "b.txt"]

    monkeypatch.setenv("FAKE_WRITES", json.dumps({str(world.repo / "b.txt"): "v3\n"}))
    handle = await world.follow(parent)
    result = (await world.finish(handle.task_id)).result

    assert result.status.value == "success", result
    assert result.files_changed == ["b.txt"]
    assert [(diff.old_text, diff.new_text) for diff in result.file_diffs] == [("v2\n", "v3\n")]


# ------------------------------------------------------------------ hazard 1: a denial in a follow-up


@pytest.mark.asyncio
async def test_a_denial_that_ends_a_follow_up_is_a_violation_not_the_continued_runs_answer(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await world.parent()
    assert (await world.result(parent)).summary == "fake done, turn 1"

    monkeypatch.setenv("FAKE_AGY_DENY", "1")
    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    result = lookup.result
    # The conversation still holds the parent's answer as its structured_output, and agy reports it again.
    assert (result.status.value, result.stop_reason) == ("error", StopReason.SANDBOX_VIOLATION)
    assert "fake done" not in result.summary
    assert result.summary.startswith("agy ended the turn after denying a permission and returned no answer.")
    assert result.sandbox_violations == ["permission check failed: write_file denied"]
    # A violation is never built on.
    assert lookup.continuable_until is None and not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run",
        _cannot(
            handle.task_id,
            "it ended in sandbox_violation. Inspect the files it names before running a worker in this "
            "repository again.",
        ),
    )


@pytest.mark.asyncio
async def test_a_finish_call_that_fails_in_a_follow_up_is_an_error_not_the_continued_runs_answer(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finish step starts and then ends ERROR, and the result still carries the parent's structured_output."""
    parent = await world.parent()
    assert (await world.result(parent)).summary == "fake done, turn 1"

    monkeypatch.setenv("FAKE_AGY_FINISH_ERROR", "1")
    handle = await world.follow(parent)
    result = (await world.finish(handle.task_id)).result

    assert (result.status.value, result.stop_reason) == ("error", StopReason.ERROR)
    assert result.summary == "agy returned no output matching the worker schema"
    assert result.important_facts == [] and result.files_changed == []
    assert result.sandbox_violations == []


@pytest.mark.asyncio
async def test_a_fresh_run_ended_by_a_denial_is_a_violation_and_is_not_kept(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_DENY", "1")
    handle = await world.start(tool="plan", prompt="first")
    lookup = await world.finish(handle.task_id)

    assert (lookup.result.status.value, lookup.result.stop_reason) == ("error", StopReason.SANDBOX_VIOLATION)
    assert not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError, match="it ended in sandbox_violation"):
        await world.follow(handle.task_id)


# ------------------------------------------------------------------ a silent cold start


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fake", "message"),
    [
        pytest.param(
            {"FAKE_AGY_COLD_START": "1"},
            "agy resumed conversation {new} instead of " + CONVERSATION + ", so this follow-up did not continue its "
            "session",
            id="a new conversation",
        ),
        pytest.param(
            {"FAKE_AGY_STEP_RESET": "1"},
            f"agy started a new conversation instead of resuming {CONVERSATION}: its first step was step 0, so "
            "this follow-up ran without its session",
            id="the steps start over",
        ),
    ],
)
async def test_a_follow_up_that_agy_started_cold_is_an_error_never_a_success(
    world: World, monkeypatch: pytest.MonkeyPatch, fake: dict, message: str
) -> None:
    parent = await world.parent()
    for key, value in fake.items():
        monkeypatch.setenv(key, value)

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    result = lookup.result
    assert (result.status.value, result.stop_reason) == ("error", StopReason.ERROR)
    new = world.state(handle.task_id)["conversation_id"]
    assert result.summary == message.format(new=new)
    # Whatever it answered is not this session's.
    assert result.important_facts == [] and result.files_changed == []
    assert lookup.continuable_until is None and not os.path.lexists(_store(handle.task_id))
    assert result.run_usage.tokens is None and result.run_usage.tokens_complete is False


# ------------------------------------------------------------------ before launch


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing database", "damaged database", "no store"])
async def test_a_conversation_that_cannot_be_restored_fails_the_follow_up_without_starting_a_worker(
    world: World, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    parent = await world.parent()
    database = _store(parent) / "data" / "conversations" / DATABASE
    prepare = world.runner.prepare

    def prepare_then_damage(*args, **kwargs):  # type: ignore[no-untyped-def]
        spec = prepare(*args, **kwargs)
        if damage == "missing database":
            database.unlink()
        elif damage == "damaged database":
            database.write_bytes(b"this is not a database")
        else:
            retained_sessions.discard(parent)
        return spec

    monkeypatch.setattr(world.runner, "prepare", prepare_then_damage)
    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert (lookup.status.value, lookup.stop_reason) == ("error", StopReason.ERROR)
    expected = {
        "missing database": f"The restored conversation {DATABASE} cannot be opened: No such file or directory.",
        "damaged database": f"The restored conversation {DATABASE} is empty or not an SQLite database.",
        "no store": f"Dobby could not restore the session of run {parent} for this follow-up: ",
    }[damage]
    assert lookup.summary.startswith(expected)
    assert lookup.result.sandbox_violations == [] and lookup.result.parent_task_id == parent
    # Never a cold start: no agy was launched.
    assert world.state(handle.task_id) is None


@pytest.mark.asyncio
async def test_a_follow_up_needs_an_agy_new_enough_to_resume(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_VERSION", "1.5.24")
    parent = await world.parent()

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert (lookup.status.value, lookup.stop_reason) == ("error", StopReason.ERROR)
    assert lookup.summary == "agy 1.5.24 is too old; Dobby needs 1.5.25 or newer for a continue_run follow-up"
    assert lookup.result.sandbox_violations == [] and world.state(handle.task_id) is None


@pytest.mark.asyncio
async def test_a_follow_up_whose_agy_is_new_enough_launches(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_VERSION", "1.5.25")
    parent = await world.parent()
    handle = await world.follow(parent)
    assert (await world.finish(handle.task_id)).status.value == "success"


# ------------------------------------------------------------------ what is never kept


def _fabricate(
    repo: Path,
    task_id: str,
    *,
    stop_reason: StopReason = StopReason.END_TURN,
    orchestrated: bool = False,
    placeholder: bool = False,
) -> None:
    """A finished Gemini run's records with no kept session, as each kind of run leaves them."""
    artifacts = create_run_artifacts(repo, task_id=task_id)
    result = ToolResponse(
        task_id=task_id, tool=ToolName.REVIEW if orchestrated else ToolName.PLAN, status="success", summary="s",
        completeness="full", artifact_paths={}, repo_root=str(repo), provider="gemini", model="m",
        reasoning_effort="medium", stop_reason=stop_reason,
        review_details=ReviewDetails(orchestration_protocol="agy_subagents") if orchestrated else None,
        result_state=ResultArtifactState.PLACEHOLDER if placeholder else ResultArtifactState.FINAL,
    )
    write_json(artifacts.result_json, result.model_dump(mode="json"))
    write_json(
        artifacts.request_json,
        {"task_id": task_id, "tool": "plan", "request": {"danger": False}, "resolved": {"isolation": None}},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fabricated", "expected"),
    [
        ({"stop_reason": StopReason.CANCELLED}, "it was cancelled. Start a new run."),
        ({"stop_reason": StopReason.TIMEOUT},
         "it ended on a timeout, and Dobby cannot tell that agy left its conversation whole. Start a new run."),
        ({"stop_reason": StopReason.SANDBOX_VIOLATION},
         "it ended in sandbox_violation. Inspect the files it names before running a worker in this repository "
         "again."),
        ({"orchestrated": True},
         "it was a multi-agent review, whose findings come from reviewers that cannot be continued. "
         "Start a new review."),
        ({}, MISSING_CONVERSATION),
    ],
)
async def test_a_gemini_run_that_was_never_kept_is_refused_with_the_reason(
    world: World, fabricated: dict, expected: str
) -> None:
    _fabricate(world.repo, "old-run", **fabricated)

    with pytest.raises(ToolError) as caught:
        await world.follow("old-run")

    assert str(caught.value) == _refusal("continue_run", _cannot("old-run", expected))


@pytest.mark.asyncio
async def test_a_gemini_run_with_no_conversation_keeps_nothing_and_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An agy that names no conversation in its init event.
    monkeypatch.delenv("FAKE_CONVERSATION_ID")
    handle = await world.start(tool="plan", prompt="first")
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success" and lookup.continuable_until is None
    assert not os.path.lexists(_store(handle.task_id))
    assert not any(w.startswith(retained_sessions.RETENTION_ISSUE_PREFIX) for w in lookup.result.warnings)
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal("continue_run", _cannot(handle.task_id, MISSING_CONVERSATION))


@pytest.mark.asyncio
async def test_a_gemini_run_that_exited_without_a_result_keeps_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EXIT_CODE", "1")
    handle = await world.start(tool="plan", prompt="first")
    lookup = await world.finish(handle.task_id)

    assert (lookup.status.value, lookup.stop_reason) == ("error", StopReason.ERROR)
    assert lookup.continuable_until is None and not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError, match="agy never reported a conversation or exited without finishing its turn"):
        await world.follow(handle.task_id)


@pytest.mark.asyncio
async def test_an_isolated_gemini_build_keeps_nothing_and_is_refused(world: World) -> None:
    handle = await world.start(tool="build", prompt="first", isolation="worktree")
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success", lookup.result.summary
    assert lookup.result.isolation is not None and lookup.continuable_until is None
    assert not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run", _cannot(handle.task_id, "it ran in an isolated worktree. Start a new isolated build.")
    )


@pytest.mark.asyncio
async def test_a_gemini_run_whose_conversation_file_is_missing_warns_and_explains_itself_later(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An agy that reports a conversation but leaves no file for it.
    monkeypatch.setenv("FAKE_AGY_NO_DATABASE", "1")
    handle = await world.start(tool="plan", prompt="first")
    lookup = await world.finish(handle.task_id)

    warnings = [w for w in lookup.result.warnings if w.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)]
    assert lookup.status.value == "success", lookup.result.summary
    assert len(warnings) == 1 and f"{DATABASE} is missing from " in warnings[0]
    assert lookup.continuable_until is None and not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run", _cannot(handle.task_id, "Dobby could not keep its session (see that run's warnings).")
    )


# ------------------------------------------------------------------ the real stdio server (macOS, like the stop tests)


def _server(root: Path, **env: str) -> DobbyServer:
    server = DobbyServer(root / "world", env={"FAKE_SILENCE": "0", "FAKE_CONVERSATION_ID": CONVERSATION, **env})
    keychains = server.home / "Library" / "Keychains"
    keychains.mkdir(parents=True, exist_ok=True)
    (keychains / "canary").write_text("secret", encoding="utf-8")
    server.initialize()
    return server


def _gemini_arguments(repo: Path, **extra: object) -> dict:
    return {"prompt": "first", "repo_root": str(repo), "provider": "gemini", "model": MODELS["gemini"], **extra}


def _run_to_the_end(server: DobbyServer, repo: Path, task_id: str, groups: list[int]) -> dict:
    done = server.result(
        server.call("wait_run", {"repo_root": str(repo), "task_id": task_id, "timeout_seconds": 60}), timeout=90
    )
    state = worker_state(repo / ".dobby" / "runs" / task_id)
    if state is not None:
        groups.append(state["pgid"])
    return done


def _store_hashes(store: Path) -> dict[str, str]:
    return {
        str(path.relative_to(store)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(store.rglob("*"))
        if path.is_file()
    }


@GEMINI_ONLY_ON_MACOS
def test_a_gemini_run_is_continued_by_another_server_over_the_same_runtime_base(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    groups: list[int] = []
    servers: list[DobbyServer] = []
    try:
        first = _server(tmp_path)
        servers.append(first)
        parent = first.result(first.call("start_run", {"tool": "plan", **_gemini_arguments(repo)}))["task_id"]
        done = _run_to_the_end(first, repo, parent, groups)
        assert (done["state"], done["result"]["status"]) == ("finished", "success"), done
        store = first.runtime_base / ".gemini-sessions" / parent
        kept = _store_hashes(store)
        assert sorted(kept) == [".lock", f"data/conversations/{DATABASE}", "session.json"]
        first.close_stdin()
        assert first.wait_exit(timeout=10) == 0

        second = _server(tmp_path, FAKE_AGY_TURN_USAGE=json.dumps(SECOND_TURN))
        servers.append(second)
        handle = second.result(
            second.call("continue_run", {"repo_root": str(repo), "task_id": parent, "prompt": "again"})
        )
        assert (handle["parent_task_id"], handle["provider"], handle["state"]) == (parent, "gemini", "running")
        done = _run_to_the_end(second, repo, handle["task_id"], groups)

        result = done["result"]
        assert (done["state"], result["status"], result["parent_task_id"]) == ("finished", "success", parent)
        assert result["summary"] == "fake done, turn 2"
        assert result["run_usage"]["tokens"] == _tokens(SECOND_TURN).model_dump(mode="json")
        state = worker_state(repo / ".dobby" / "runs" / handle["task_id"])
        assert state["argv"][-2:] == ["--conversation", CONVERSATION]
        assert state["agy_state_before"] == ["conversations", f"conversations/{DATABASE}"]
        # The first server's run directory is put back for the second's follow-up, then removed.
        workspace = str(second.runtime_base.resolve() / parent / "workspace")
        assert (state["cwd"], state["command_directory"], state["command_directory_entries"]) == (
            workspace, workspace, []
        )
        assert not os.path.lexists(second.runtime_base / parent)
        # The continued run's store is untouched, and the follow-up's private runtime is gone, keychain link and all.
        assert _store_hashes(store) == kept
        assert not os.path.lexists(second.runtime_base / handle["task_id"])
        assert (second.home / "Library" / "Keychains" / "canary").read_text(encoding="utf-8") == "secret"
        assert _json(second.runtime_base / ".gemini-sessions" / handle["task_id"] / "session.json")["usage"] == _tokens(
            _sum(FIRST_TURN, SECOND_TURN)
        ).model_dump(mode="json")
        second.close_stdin()
        assert second.wait_exit(timeout=10) == 0
    finally:
        for server in servers:
            server.close()
        for pgid in groups:
            kill_group_quietly(pgid)


@GEMINI_ONLY_ON_MACOS
def test_a_stopped_gemini_follow_up_leaves_the_continued_conversation_as_it_was(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    groups: list[int] = []
    server = _server(tmp_path, FAKE_FORK_SILENCE="60")
    try:
        parent = server.result(server.call("start_run", {"tool": "plan", **_gemini_arguments(repo)}))["task_id"]
        _run_to_the_end(server, repo, parent, groups)
        store = server.runtime_base / ".gemini-sessions" / parent
        kept = _store_hashes(store)

        follow_up = server.result(
            server.call("continue_run", {"repo_root": str(repo), "task_id": parent, "prompt": "again"})
        )["task_id"]
        run_dir = repo / ".dobby" / "runs" / follow_up
        state = wait_for(lambda: worker_state(run_dir), 30)
        groups.append(state["pgid"])
        assert state["resume_id"] == CONVERSATION
        os.kill(server.process.pid, signal.SIGTERM)
        server.wait_exit(timeout=30)

        wait_for(lambda: not os.path.lexists(server.runtime_base / follow_up), 10)
        wait_for(lambda: not os.path.lexists(server.runtime_base / parent), 10)
        result = _json(run_dir / "result.json")
        assert (result["result_state"], result["stop_reason"]) == ("final", "cancelled")
        # A stopped follow-up keeps nothing, and the run it continued can still be continued.
        assert not os.path.lexists(server.runtime_base / ".gemini-sessions" / follow_up)
        assert _store_hashes(store) == kept
        assert (server.home / "Library" / "Keychains" / "canary").read_text(encoding="utf-8") == "secret"
    finally:
        server.close()
        for pgid in groups:
            kill_group_quietly(pgid)
