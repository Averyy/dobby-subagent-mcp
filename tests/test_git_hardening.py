"""Dobby's own git commands run outside any sandbox and must not execute repository config."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
import stat
import subprocess

import pytest

from dobby_subagent_mcp import repo_state as repo_state_module
from dobby_subagent_mcp import git_commands
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.git_commands import git_argv, git_directories, git_metadata_paths
from dobby_subagent_mcp.paths import git_worktree_top_level


_HARDENED_PREFIX = [
    "git",
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
]


@pytest.fixture(autouse=True)
def _isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # The user's own global or system git config must not change what these
    # tests observe.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _committed_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-qm", "init")
    return repo.resolve()


def _make_index_stale(repo: Path) -> None:
    """Change tracked.txt's stat data, so a plain `git status` refreshes and rewrites the index."""
    path = repo / "tracked.txt"
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))


def _plant_repository_code(repo: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Configure an fsmonitor command and a post-index-change hook that each leave a marker."""
    fsmonitor_marker = tmp_path / "fsmonitor-ran"
    hook_marker = tmp_path / "hook-ran"
    fsmonitor = tmp_path / "fsmonitor.sh"
    fsmonitor.write_text(f"#!/bin/sh\ntouch '{fsmonitor_marker}'\nexit 1\n", encoding="utf-8")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    hook = hooks / "post-index-change"
    hook.write_text(f"#!/bin/sh\ntouch '{hook_marker}'\n", encoding="utf-8")
    for script in (fsmonitor, hook):
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    _git(repo, "config", "core.fsmonitor", str(fsmonitor))
    _git(repo, "config", "core.hooksPath", str(hooks))
    return fsmonitor_marker, hook_marker


def _index_state(repo: Path) -> tuple[bytes, int]:
    index = repo / ".git" / "index"
    return index.read_bytes(), index.stat().st_mtime_ns


def test_git_argv_puts_every_hardening_option_before_the_subcommand() -> None:
    assert git_argv(Path("/r"), "status", "-z") == [*_HARDENED_PREFIX, "-C", "/r", "status", "-z"]


def test_every_git_command_dobby_runs_is_hardened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    real_run = subprocess.run

    def recording_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if argv and argv[0] == "git":
            calls.append(list(argv))
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", recording_run)
    repo = _committed_repo(tmp_path)
    head = repo_state_module._git_head(repo)
    calls.clear()

    repo_state_module._git_status(repo)
    repo_state_module._git_head(repo)
    repo_state_module._git_show_head_contents(repo, head, "tracked.txt")
    git_worktree_top_level(repo)
    git_metadata_paths(repo)
    git_directories(repo)

    assert [call[8] for call in calls] == [
        "hash-object",
        "status",
        "rev-parse",
        "show",
        "rev-parse",
        "rev-parse",
        "rev-parse",
    ]
    for call in calls:
        assert call[:8] == [*_HARDENED_PREFIX, "-C", str(repo)], call
    assert calls[3][9:] == ["--no-textconv", f"{head}:tracked.txt"]


def test_planted_fsmonitor_and_hooks_never_run_and_no_index_lock_is_taken(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    fsmonitor_marker, hook_marker = _plant_repository_code(repo, tmp_path)
    _make_index_stale(repo)
    before = _index_state(repo)
    head = repo_state_module._git_head(repo)

    assert repo_state_module._git_status(repo) == []
    assert repo_state_module._git_show_head_contents(repo, head, "tracked.txt") == ("one\n", False)
    assert git_commands.resolve_commit(repo, "HEAD") == head
    top_level = git_worktree_top_level(repo)
    assert top_level is not None and top_level.samefile(repo)
    assert git_metadata_paths(repo) is not None

    assert not fsmonitor_marker.exists()
    assert not hook_marker.exists()
    assert _index_state(repo) == before
    assert not (repo / ".git" / "index.lock").exists()

    # Control: the same repository does run the planted code, and rewrite the
    # index, for a plain `git status`. Without it the assertions above prove nothing.
    subprocess.run(["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True)
    assert fsmonitor_marker.exists()
    assert hook_marker.exists()
    assert _index_state(repo) != before


def test_a_filter_planted_in_a_submodule_never_runs_and_a_moved_submodule_is_still_reported(tmp_path: Path) -> None:
    """A worker can rewrite a submodule's `.git` file to name a git directory whose config runs a clean filter."""
    lib = tmp_path / "lib"
    lib.mkdir()
    _git(lib, "init", "-q")
    (lib / "a.txt").write_text("hello\n", encoding="utf-8")
    _git(lib, "add", "a.txt")
    _git(lib, "commit", "-qm", "lib")
    repo = _committed_repo(tmp_path)
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "sub")
    _git(repo, "commit", "-qm", "sub")
    sub = repo / "sub"

    # What a workspace-write worker can do, all outside the top-level `.git`.
    marker = tmp_path / "filter-ran"
    evil = repo / "evilgit"
    _git(tmp_path, "-c", "protocol.file.allow=always", "clone", "-q", str(lib), str(tmp_path / "clone"))
    shutil.copytree(tmp_path / "clone" / ".git", evil)
    script = repo / "filter.sh"
    script.write_text(f"touch '{marker}'\nexec cat\n", encoding="utf-8")
    config = evil / "config"
    config.write_text(
        config.read_text(encoding="utf-8").replace("bare = false", f"bare = false\n\tworktree = {sub}")
        + f'[filter "x"]\n\tclean = sh {script}\n',
        encoding="utf-8",
    )
    (sub / ".git").unlink()
    (sub / ".git").write_text(f"gitdir: {evil}\n", encoding="utf-8")
    (sub / ".gitattributes").write_text("* filter=x\n", encoding="utf-8")
    (sub / "a.txt").write_text("HELLO\n", encoding="utf-8")

    assert "sub" not in repo_state_module._git_status(repo)
    assert not marker.exists()

    # Control: a plain `git status` does run the planted filter.
    subprocess.run(["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True)
    assert marker.exists()

    # A new commit in the submodule moves it, and that is still reported.
    _git(sub, "commit", "-qam", "moved")
    assert "sub" in repo_state_module._git_status(repo)


# --- git's hooks directory and config files (git_code_paths) ---------------


def test_code_paths_fail_closed_on_unexpected_output_failure_or_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[subprocess.CompletedProcess] = []

    def scripted(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        return replies.pop(0)

    monkeypatch.setattr(git_commands.subprocess, "run", scripted)
    for reply in (b"true\n/top\n", b"true\n/top\n.git/hooks\nextra\n", b"true\n/top\n.git/hooks"):
        replies[:] = [subprocess.CompletedProcess([], 0, reply, b"")]
        with pytest.raises(RunnerError, match="Unexpected `git rev-parse` output"):
            git_commands.git_code_paths(tmp_path)
    located = subprocess.CompletedProcess([], 0, b"true\n/top\n.git/hooks\n", b"")
    replies[:] = [located, subprocess.CompletedProcess([], 128, b"", b"fatal: bad config line 3\n")]
    with pytest.raises(RunnerError, match="Unable to read the git configuration of .*: fatal: bad config line 3"):
        git_commands.git_code_paths(tmp_path)
    for listing in (b"file:.git/config\0core.bare\nfalse", b"file:.git/config\0"):
        replies[:] = [located, subprocess.CompletedProcess([], 0, listing, b"")]
        with pytest.raises(RunnerError, match="Unexpected `git config` output"):
            git_commands.git_code_paths(tmp_path)
    replies[:] = [subprocess.CompletedProcess([], 0, b"false\n", b"")]
    assert git_commands.git_code_paths(tmp_path) is None
    replies[:] = [subprocess.CompletedProcess([], 128, b"true\n/top\n.git/hooks\n", b"")]
    assert git_commands.git_code_paths(tmp_path) is None

    def timed_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(git_commands.subprocess, "run", timed_out)
    with pytest.raises(RunnerError, match="Timed out reading the git configuration"):
        git_commands.git_code_paths(tmp_path)
