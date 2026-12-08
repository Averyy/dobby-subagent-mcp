"""continue_run for Gemini runs, end to end: a real server, runner and background manager with the fake ``agy``.

The fake (``fixtures/stop_fake_worker.py``) keeps a conversation the way ``agy`` does when ``FAKE_CONVERSATION_ID``
is set: one SQLite file in ``$HOME/.gemini/antigravity-cli/conversations`` that ``agy --conversation <id>`` resumes
in place, with a ``brain/`` transcript, caches and a presence lock beside it. Its steps continue the conversation's
count and its result reports the conversation's whole usage and duration so far, as ``agy``'s does. HOME, the
private runtime base and the user's home stay in pytest's temporary tree (conftest), and every worker group a test
starts is killed afterwards. The last section drives the real stdio server.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mcp.server.mcpserver import Context

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.backends.gemini import worker as gemini_worker_module
from dobby_subagent_mcp.models import (
    GEMINI_SESSIONS_DIRNAME,
    AsyncRunState,
    Provider,
    ToolResponse,
)
from stop_harness import (
    init_repo,
    kill_group_quietly,
    make_fake_bins,
    worker_state,
)

CONVERSATION = "5b1f8e0a-2c4d-4e6f-9a1b-3c5d7e9f1a2b"
DATABASE = f"{CONVERSATION}.db"
# What each fake turn reports, and the conversation's total after one, two and three of them.
FIRST_TURN = {"input_tokens": 3, "cache_read_tokens": 4, "output_tokens": 2, "thinking_tokens": 1}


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


# ------------------------------------------------------------------ the happy path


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


# ------------------------------------------------------------------ everything else is worked out again


# ------------------------------------------------------------------ the directory a resumed conversation runs in


# ------------------------------------------------------------------ hazard 1: a denial in a follow-up


# ------------------------------------------------------------------ a silent cold start


# ------------------------------------------------------------------ before launch


# ------------------------------------------------------------------ what is never kept


# ------------------------------------------------------------------ the real stdio server (macOS, like the stop tests)
