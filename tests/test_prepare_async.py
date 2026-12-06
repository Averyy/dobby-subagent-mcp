"""``DobbyRunner.prepare_async``: git's lookups for ``base`` and ``start_point`` stay off the event loop.

Resolving a base (two ``rev-parse`` and a ``merge-base``) or a start point
can take seconds on a large history. While one runs the server must keep
streaming other runs and answering ``wait_run``, so ``prepare_async`` runs
them, and only them, in a thread. Nothing is created until they are done, so a
cancel while they run leaves no run directory behind.
"""

from __future__ import annotations

import asyncio
import dataclasses
import subprocess
import threading
from pathlib import Path

import pytest

import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import InvocationRequest, ToolName
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import DobbyRunner


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    global_config = tmp_path / "global-gitconfig"
    global_config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    (path / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "init")
    return path.resolve()


def _runner() -> DobbyRunner:
    assets_root = Path(runner_module.__file__).resolve().parent / "assets"
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )


def _request(repo: Path, **extra) -> InvocationRequest:  # type: ignore[no-untyped-def]
    return InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-test", prompt="do it", **extra)


def _runs(repo: Path) -> list[Path]:
    runs = repo / ".dobby" / "runs"
    return sorted(runs.iterdir()) if runs.is_dir() else []


class _Gate:
    """A ``check_request`` that waits for the test: where it ran, and whether it finished."""

    def __init__(self, runner: DobbyRunner, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.thread: int | None = None
        real = runner.check_request

        def gated(*args, **kwargs):  # type: ignore[no-untyped-def]
            self.thread = threading.get_ident()
            self.entered.set()
            self.release.wait(30)
            try:
                return real(*args, **kwargs)
            finally:
                self.finished.set()

        monkeypatch.setattr(runner, "check_request", gated)


@pytest.mark.asyncio
async def test_the_checks_run_in_a_thread_and_nothing_exists_until_they_are_done(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _runner()
    gate = _Gate(runner, monkeypatch)
    task = asyncio.create_task(runner.prepare_async(ToolName.PLAN, _request(repo), warnings=["careful"]))

    assert await asyncio.to_thread(gate.entered.wait, 30)
    # The loop is free while the checks are blocked, and they are not on it.
    await asyncio.sleep(0.05)
    assert not task.done()
    assert gate.thread != threading.get_ident()
    assert _runs(repo) == []

    gate.release.set()
    spec = await asyncio.wait_for(task, 30)

    assert [path.name for path in _runs(repo)] == [spec.artifacts.run_dir.name]
    assert spec.launch_warnings == ["careful"] and spec.repo_root == repo


@pytest.mark.asyncio
async def test_a_cancel_during_the_checks_leaves_no_run_directory(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner()
    gate = _Gate(runner, monkeypatch)
    task = asyncio.create_task(runner.prepare_async(ToolName.PLAN, _request(repo)))

    assert await asyncio.to_thread(gate.entered.wait, 30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The thread cannot be stopped; it finishes, and still creates nothing.
    gate.release.set()
    assert await asyncio.to_thread(gate.finished.wait, 30)
    assert _runs(repo) == []


@pytest.mark.asyncio
async def test_a_refused_request_creates_no_run_directory(repo: Path) -> None:
    runner = _runner()

    with pytest.raises(InvocationValidationError, match="base is only supported when tool=review"):
        await runner.prepare_async(ToolName.PLAN, _request(repo, base="HEAD"))
    with pytest.raises(InvocationValidationError, match="does not name a commit"):
        await runner.prepare_async(ToolName.REVIEW, _request(repo, base="no-such-branch"))

    assert _runs(repo) == []


@pytest.mark.asyncio
async def test_the_base_and_the_start_point_are_resolved_in_a_thread(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _runner()
    seen: dict[str, int] = {}
    real_scope = runner_module.resolve_review_scope
    real_start = runner_module.resolve_start_commit

    def scope(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen["scope"] = threading.get_ident()
        return real_scope(*args, **kwargs)

    def start(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen["start"] = threading.get_ident()
        return real_start(*args, **kwargs)

    monkeypatch.setattr(runner_module, "resolve_review_scope", scope)
    monkeypatch.setattr(runner_module, "resolve_start_commit", start)
    head = _git(repo, "rev-parse", "HEAD")

    reviewed = await runner.prepare_async(ToolName.REVIEW, _request(repo, base="HEAD"))
    built = await runner.prepare_async(ToolName.BUILD, _request(repo, isolation="worktree", start_point="HEAD"))

    assert set(seen) == {"scope", "start"}
    assert threading.get_ident() not in seen.values()
    assert reviewed.review_scope is not None and reviewed.review_scope.merge_base == head
    assert built.isolation is not None and built.isolation.start_commit == head


@pytest.mark.asyncio
async def test_prepare_async_resolves_what_prepare_does(repo: Path) -> None:
    runner = _runner()
    request = _request(repo, isolation="worktree")

    sync = runner.prepare(ToolName.BUILD, request, warnings=["w"])
    asynchronous = await runner.prepare_async(ToolName.BUILD, request, warnings=["w"])

    assert asynchronous.launch_warnings == sync.launch_warnings == ["w"]
    assert asynchronous.isolation is not None and sync.isolation is not None
    assert asynchronous.isolation.start_commit == sync.isolation.start_commit
    assert asynchronous.artifacts.run_dir != sync.artifacts.run_dir
    assert asynchronous.sandbox_roots == [asynchronous.isolation.worktree]


def test_a_checked_request_cannot_be_changed_after_the_check(repo: Path) -> None:
    checked = _runner().check_request(ToolName.REVIEW, _request(repo))

    with pytest.raises(dataclasses.FrozenInstanceError):
        checked.start_commit = "elsewhere"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        checked.review_scope = None  # type: ignore[misc]
    assert checked.repo_root == repo
