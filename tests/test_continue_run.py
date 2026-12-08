"""continue_run end to end, in process: a real server, runner and background manager with the fake Codex.

The fake (``fixtures/stop_fake_worker.py``) reports ``FAKE_SESSION_ID`` as its
thread and writes that rollout into its private ``CODEX_HOME``, as Codex does;
asked to ``fork`` a session whose rollout is not in its ``CODEX_HOME`` it fails
with Codex's "Session not found". Every worker group a test starts is killed
afterwards. HOME, CODEX_HOME and the private runtime base stay in pytest's
temporary tree (conftest).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mcp.server.mcpserver import Context

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.models import (
    RETAINED_SESSIONS_DIRNAME,
    AsyncRunState,
)
from stop_harness import init_repo, kill_group_quietly, make_fake_bins, make_fake_codex_home, worker_state

SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
ROLLOUT_NAME = f"rollout-2026-12-05T00-00-00-{SESSION}.jsonl"


@dataclass
class World:
    repo: Path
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
            "start_run", {"repo_root": str(self.repo), "provider": "codex", "model": "test-model", **arguments}
        )

    async def parent(self, **arguments: object) -> str:
        """A finished run whose session was kept; its task id."""
        handle = await self.start(**{"tool": "plan", "prompt": "first", **arguments})
        lookup = await self.finish(handle.task_id)
        assert lookup.status.value == "success", lookup.result
        return handle.task_id

    async def follow(self, task_id: str, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(
            "continue_run", {"repo_root": str(self.repo), "task_id": task_id, "prompt": "and then", **arguments}
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bins = make_fake_bins(tmp_path / "bin")
    monkeypatch.setenv("CODEX_BINARY", str(bins["codex"]))
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", "0")
    monkeypatch.setenv("FAKE_SESSION_ID", SESSION)
    repo = init_repo(tmp_path / "repo")
    server, runner, background = server_module._build_server(advertise_catalog=False)
    created = World(repo, {tool.name: tool for tool in server._tool_manager.list_tools()}, runner, background)
    yield created
    for pgid in created.groups:
        kill_group_quietly(pgid)


def _store(task_id: str) -> Path:
    return paths_module.private_runtime_base() / RETAINED_SESSIONS_DIRNAME / task_id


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


# ------------------------------------------------------------------ the happy path


@pytest.mark.asyncio
async def test_continue_run_forks_the_kept_session_in_a_new_background_run(world: World) -> None:
    parent = await world.parent()
    kept = _hashes(_store(parent))

    handle = await world.follow(parent, files=["README.md"], important_context="keep it short")

    assert handle.task_id != parent and handle.parent_task_id == parent
    assert handle.state == AsyncRunState.RUNNING
    assert handle.summary.startswith(
        f"Started follow-up plan run {handle.task_id} continuing {parent}. "
        f"Call wait_run(task_id='{handle.task_id}')"
    )
    lookup = await world.finish(handle.task_id)
    assert lookup.status.value == "success" and lookup.parent_task_id == parent
    assert lookup.result.parent_task_id == parent

    run_dir = _run_dir(world, handle.task_id)
    state = worker_state(run_dir)
    assert state["argv"][-3:] == ["fork", SESSION, "-"]
    assert state["fork_rollouts"] and all("/codex-home/sessions/" in path for path in state["fork_rollouts"])
    assert _json(run_dir / "result.json")["parent_task_id"] == parent
    assert _json(run_dir / "request.json")["parent_task_id"] == parent
    prompt = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert f"follow-up to your earlier turn in this session, Dobby run {parent}" in prompt
    assert "and then" in prompt and "- README.md" in prompt and "keep it short" in prompt
    # The continued run's store is only read.
    assert _hashes(_store(parent)) == kept
    # The follow-up keeps its own new thread, its ancestor's rollout with it.
    follow_up_record = _json(_store(handle.task_id) / "session.json")
    assert follow_up_record["session_id"] == state["thread_id"] != SESSION
    rollouts = sorted(path.name for path in (_store(handle.task_id) / "data" / "sessions").rglob("rollout-*"))
    assert rollouts == sorted([ROLLOUT_NAME, f"rollout-2026-12-05T00-00-00-{state['thread_id']}.jsonl"])
    parent_lookup = await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})
    assert parent_lookup.parent_task_id is None and parent_lookup.continuable_until is not None


# ------------------------------------------------------------------ refusals


# ------------------------------------------------------------------ what a follow-up can continue


# ------------------------------------------------------------------ cancellation while keeping


@pytest.mark.asyncio
async def test_a_cancel_waits_for_the_thread_then_runs_its_cleanup() -> None:
    release = threading.Event()
    finished: list[str] = []

    def slow() -> str:
        release.wait(10)
        finished.append("thread")
        return "done"

    task = asyncio.create_task(
        runner_module._in_thread_to_completion(slow, on_cancel=lambda: finished.append("cleanup"))
    )
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    # Still waiting for the thread, even though it was cancelled.
    assert not task.done() and finished == []
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished == ["thread", "cleanup"]


# ------------------------------------------------------------------ helpers
