"""``DobbyRunner.prepare_async``: git's lookups for ``base`` and ``start_point`` stay off the event loop.

Resolving a base (two ``rev-parse`` and a ``merge-base``) or a start point
can take seconds on a large history. While one runs the server must keep
streaming other runs and answering ``wait_run``, so ``prepare_async`` runs
them, and only them, in a thread. Nothing is created until they are done, so a
cancel while they run leaves no run directory behind.
"""

from __future__ import annotations

import subprocess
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


@pytest.mark.asyncio
async def test_a_refused_request_creates_no_run_directory(repo: Path) -> None:
    runner = _runner()

    with pytest.raises(InvocationValidationError, match="base is only supported when tool=review"):
        await runner.prepare_async(ToolName.PLAN, _request(repo, base="HEAD"))
    with pytest.raises(InvocationValidationError, match="does not name a commit"):
        await runner.prepare_async(ToolName.REVIEW, _request(repo, base="no-such-branch"))

    assert _runs(repo) == []
