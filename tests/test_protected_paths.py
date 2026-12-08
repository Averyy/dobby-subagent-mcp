"""Files that make git, Codex, Claude Code or Gemini CLI run code, compared before and after every run.

A worker that writes ``.git/hooks``, ``.git/config``, ``.claude``, ``.gemini``
or ``.mcp.json`` gets code run outside any sandbox the next time the user runs
git, Codex, Claude Code or Gemini CLI there. Prevention lives in each provider's sandbox;
this is the detection behind it. These tests pin the fingerprint (metadata
only: nothing read, nothing followed), which paths each root protects, and
that what Claude Code and git write in normal use is left alone.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from dobby_subagent_mcp.models import RepoSnapshot
from dobby_subagent_mcp.repo_state import (
    _MISSING_PATH_FINGERPRINT,
    _protected_path_fingerprints,
)


@pytest.fixture(autouse=True)
def _isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # The user's own global or system git config (a template directory,
    # init hooks) must not change what these tests observe.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _committed_repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-qm", "init")
    return repo.resolve()


def _snapshot(repo: Path, *roots: Path) -> RepoSnapshot:
    protected, incomplete = _protected_path_fingerprints(repo, roots)
    return RepoSnapshot(protected_paths=protected, incomplete_protected_paths=incomplete)


def test_a_repository_protects_its_agent_configuration_and_git_metadata(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)

    snapshot = _snapshot(repo)

    assert list(snapshot.protected_paths) == [
        ".git",
        ".codex",
        ".agents",
        ".claude",
        ".gemini",
        ".mcp.json",
        ".git/hooks",
        ".git/config",
        ".git/config.worktree",
        ".git/info",
    ]
    assert snapshot.protected_paths[".claude"] == _MISSING_PATH_FINGERPRINT
    assert snapshot.protected_paths[".git/config"] != _MISSING_PATH_FINGERPRINT
    assert snapshot.incomplete_protected_paths == []
