"""Isolated builds: a new git worktree and branch per build, which Dobby creates, keeps or removes, never commits.

Real git in temporary repositories with the user's own git config shut out,
the snapshot helper run in process, and a fake ``codex`` that writes into the
directory its ``-C`` names.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import shlex
import subprocess

import pytest
from pydantic import ValidationError

from fake_process import StreamingFake
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.models import (
    AsyncRunState,
    InvocationRequest,
    StopReason,
    ToolName,
    WorktreeIsolation,
)
from dobby_subagent_mcp.repo_state import _build_repo_snapshot
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import DobbyRunner
from dobby_subagent_mcp.worktrees import (
    branch_name,
    review_next_step,
    unverified_warning,
    worktree_path,
)


# ------------------------------------------------------------------ fixtures


@pytest.fixture(autouse=True)
def _isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The user's own git config shut out; a global config file of the test's own, initially empty."""
    global_config = tmp_path / "global-gitconfig"
    global_config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    return global_config


@pytest.fixture(autouse=True)
def snapshots(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The snapshot helper in process; ``time_out_on`` makes that call (1 is the baseline) time out."""
    control: dict = {"calls": 0, "time_out_on": None}

    async def fake_capture(
        repo_root: Path, deadline: float, *, include_head: bool, use_metadata_fingerprints: bool,
        protected_roots=(), temp_roots=(),
    ):
        _ = deadline
        control["calls"] += 1
        if control["calls"] == control["time_out_on"]:
            raise asyncio.TimeoutError
        return _build_repo_snapshot(
            repo_root,
            include_head=include_head,
            use_metadata_fingerprints=use_metadata_fingerprints,
            protected_roots=protected_roots,
            temp_roots=temp_roots,
        )

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", fake_capture)
    return control


@pytest.fixture(autouse=True)
def writable_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    codex_home = tmp_path / "codex-home"
    (codex_home / "sessions").mkdir(parents=True)
    (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (codex_home / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    return codex_home


# ------------------------------------------------------------------ helpers


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo(tmp_path: Path, name: str = "repo", *, commit: bool = True) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q")
    if commit:
        (repo / "tracked.txt").write_text("one\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "init")
    return repo.resolve()


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


def _isolation(repo: Path, task_id: str = "task1", start_commit: str | None = None) -> WorktreeIsolation:
    return WorktreeIsolation(
        caller_root=repo,
        worktree=worktree_path(repo, task_id),
        branch=branch_name(task_id),
        start_point="HEAD",
        start_commit=start_commit or _head(repo),
    )


def _runner() -> DobbyRunner:
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )


def _request(repo: Path, **extra) -> InvocationRequest:
    return InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-test", prompt="build it", **extra)


def _isolated(repo: Path, **extra) -> InvocationRequest:
    return _request(repo, isolation="worktree", **extra)


# ------------------------------------------------------------------ the git version gate


# ------------------------------------------------------------------ start points


@pytest.mark.parametrize("given", ["-main", "--output=/tmp/x", "a b", "a\tb", "a\0b"])
def test_a_start_point_that_is_no_revision_is_refused(given: str) -> None:
    with pytest.raises(ValidationError, match="start_point"):
        InvocationRequest(repo_root="/r", prompt="p", start_point=given)


# ------------------------------------------------------------------ creating the worktree


# ------------------------------------------------------------------ removing it


# ------------------------------------------------------------------ the commands it tells the caller to run


def test_the_cleanup_commands_quote_a_path_with_spaces(tmp_path: Path) -> None:
    repo = _repo(tmp_path, "My Project")
    isolation = _isolation(repo)
    worktree = str(isolation.worktree)
    assert " " in worktree
    quoted = shlex.quote(worktree)
    assert quoted != worktree

    next_step = review_next_step(isolation)
    warning = unverified_warning(isolation)

    # The commands are quoted for a shell; the prose around them names the path as it is.
    assert f"Review and commit the changes in {worktree} (git -C {quoted} add -A && git -C {quoted} commit)," in next_step
    assert f"`git worktree remove --force {quoted}` and `git update-ref -d refs/heads/{isolation.branch}`" in next_step
    assert f"Dobby kept the worktree {worktree} and branch {isolation.branch}: " in warning
    assert f"with `git worktree remove --force {quoted}` and `git update-ref -d refs/heads/{isolation.branch}`." in warning


# ------------------------------------------------------------------ the overlap check


# ------------------------------------------------------------------ runs


class _BlockingProcess(StreamingFake):
    """A worker that runs until it is stopped."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self._stopped = asyncio.Event()

    async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
        await self._stopped.wait()
        return (b"", b"")

    def terminate(self) -> None:
        self.kill()

    def kill(self) -> None:
        self.returncode = -9
        self._stopped.set()


@pytest.mark.asyncio
async def test_a_background_isolated_build_is_looked_up_by_the_callers_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    runner = _runner()
    launched = asyncio.Event()
    process = _BlockingProcess()

    async def fake_exec(*_argv, **_kwargs):  # type: ignore[no-untyped-def]
        launched.set()
        return process

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_exec)
    manager = BackgroundRunManager(runner)
    spec = runner.prepare(ToolName.BUILD, _isolated(repo))
    assert spec.isolation is not None

    handle = manager.start(spec)
    try:
        await asyncio.wait_for(launched.wait(), 60)

        assert handle.repo_root == str(repo)
        assert manager.get(repo, handle.task_id).state == AsyncRunState.RUNNING
        waited = await manager.wait(repo, None, None, 0.05)
        assert waited.state == AsyncRunState.RUNNING and waited.pending_task_ids == [handle.task_id]
        cancelled = await manager.cancel(repo, handle.task_id)
    finally:
        process.kill()

    assert cancelled.state == AsyncRunState.FINISHED and cancelled.stop_reason == StopReason.CANCELLED
    assert cancelled.result is not None and cancelled.result.repo_root == str(repo)
    # A cancel keeps the worktree, as a crash would: the caller removes it.
    assert cancelled.result.isolation is not None
    assert cancelled.result.isolation.worktree_path == str(spec.isolation.worktree)
    assert spec.isolation.worktree.is_dir()
