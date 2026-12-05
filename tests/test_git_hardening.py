"""Dobby's own git commands run outside any sandbox and must not execute repository config."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
import re
import stat
import subprocess

import pytest

from dobby_subagent_mcp import repo_state as repo_state_module
from dobby_subagent_mcp import git_commands
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.git_commands import git_argv, git_metadata_paths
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

    assert [call[8] for call in calls] == ["hash-object", "status", "rev-parse", "show", "rev-parse", "rev-parse"]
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


def test_an_edit_inside_a_submodule_is_reported_as_the_submodule(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    _git(lib, "init", "-q")
    (lib / "a.txt").write_text("hello\n", encoding="utf-8")
    _git(lib, "add", "a.txt")
    _git(lib, "commit", "-qm", "lib")
    repo = _committed_repo(tmp_path)
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "sub")
    _git(repo, "commit", "-qm", "sub")

    def snapshot():  # type: ignore[no-untyped-def]
        return repo_state_module._build_repo_snapshot(repo, include_head=True, use_metadata_fingerprints=False)

    untouched = snapshot()
    assert repo_state_module._changed_status_files(untouched, snapshot()) == []

    (repo / "sub" / "a.txt").write_text("HELLO, edited\n", encoding="utf-8")
    (repo / "sub" / "new.txt").write_text("added\n", encoding="utf-8")

    assert repo_state_module._changed_status_files(untouched, snapshot()) == ["sub"]


def test_a_worktree_gitattributes_cannot_make_status_run_a_filter(tmp_path: Path) -> None:
    """Config that includes a worktree file lets a worker define a filter; its `.gitattributes` assigns it."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "include.path", "../shared.gitconfig")
    marker = tmp_path / "filter-ran"
    script = repo / "filter.sh"
    script.write_text(f"touch '{marker}'\nexec cat\n", encoding="utf-8")
    # What the worker writes, all inside the worktree.
    (repo / "shared.gitconfig").write_text(f'[filter "y"]\n\tclean = sh {script}\n', encoding="utf-8")
    (repo / ".gitattributes").write_text("tracked.txt filter=y\n", encoding="utf-8")
    _make_index_stale(repo)

    status = repo_state_module._git_status(repo)

    assert not marker.exists()
    assert "tracked.txt" not in status
    assert ".gitattributes" in status

    # Control: a plain `git status` runs it.
    _make_index_stale(repo)
    subprocess.run(["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True)
    assert marker.exists()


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


def test_snapshot_git_status_creates_no_index_lock_while_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin the lock-free status on its own: the snapshot worker can be SIGKILLed mid-status."""
    repo = _committed_repo(tmp_path)
    _make_index_stale(repo)
    lock = repo / ".git" / "index.lock"
    seen_during: list[bool] = []
    real_run = subprocess.run

    def watching_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        while process.poll() is None:
            seen_during.append(lock.exists())
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", watching_run)
    before = _index_state(repo)

    repo_state_module._git_status(repo)

    monkeypatch.setattr(subprocess, "run", real_run)
    assert not any(seen_during)
    assert not lock.exists()
    assert _index_state(repo) == before


def test_git_metadata_of_a_plain_repository(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)

    assert git_metadata_paths(repo) == (repo / ".git",)


def test_git_metadata_of_a_linked_worktree_includes_the_shared_directory(tmp_path: Path) -> None:
    main = _committed_repo(tmp_path)
    worktree = tmp_path / "linked"
    _git(main, "worktree", "add", "-q", str(worktree))
    worktree = worktree.resolve()

    assert git_metadata_paths(worktree) == (
        worktree / ".git",
        main / ".git" / "worktrees" / "linked",
        main / ".git",
    )


def test_git_metadata_from_a_subdirectory_names_its_own_dot_git_entry(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    sub = repo / "sub"
    sub.mkdir()

    assert git_metadata_paths(sub) == (sub / ".git", repo / ".git")


def test_git_metadata_outside_a_worktree_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Mutation runs put tmp_path inside a real git worktree; stop git's upward
    # search here so `plain` is guaranteed not to be in a repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    plain = tmp_path / "plain"
    plain.mkdir()
    repo = _committed_repo(tmp_path)

    assert git_metadata_paths(plain) is None
    # Inside the git directory itself git succeeds but is not in a worktree.
    assert git_metadata_paths(repo / ".git") is None


def test_a_git_status_that_fails_is_reported_with_its_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As above: `plain` is guaranteed not to be in a repository, so the real
    # `git status` fails.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    plain = tmp_path / "plain"
    plain.mkdir()

    with pytest.raises(RunnerError, match=rf"^Unable to capture git status for {re.escape(str(plain))}: \S"):
        repo_state_module._git_status(plain)


def test_a_failing_attribute_or_submodule_listing_is_a_runner_error(tmp_path: Path) -> None:
    # A directory that does not exist: `git -C` fails before any repository
    # lookup, wherever pytest's temporary tree sits.
    missing = tmp_path / "missing"

    with pytest.raises(RunnerError, match=rf"^Unable to prepare git status for {re.escape(str(missing))}: \S"):
        repo_state_module._worktree_attributes_ignored(missing)
    with pytest.raises(RunnerError, match=rf"^Unable to list the submodules of {re.escape(str(missing))}: \S"):
        repo_state_module._git_submodule_paths(missing)


@pytest.mark.parametrize(("returncode", "stdout"), [(0, b""), (0, b" \n"), (1, b"4b825dc642cb6eb9a060e54bf8d69288fbee4904\n")])
def test_an_empty_tree_id_that_git_did_not_print_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: bytes
) -> None:
    """Never run status with an empty GIT_ATTR_SOURCE, nor with output from a failed command."""

    def hash_object(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(argv, returncode, stdout, b"")

    monkeypatch.setattr(subprocess, "run", hash_object)

    with pytest.raises(RunnerError, match="^Unable to prepare git status for "):
        repo_state_module._worktree_attributes_ignored(tmp_path)


def test_only_gitlinks_are_listed_as_submodules(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    head = repo_state_module._git_head(repo)
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{head},sub")

    assert repo_state_module._git_submodule_paths(repo) == ["sub"]


def test_a_submodule_fingerprint_never_follows_a_link_out_of_the_submodule(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.txt").write_text("x\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "own.txt").write_text("own\n", encoding="utf-8")
    (sub / "link").symlink_to(outside, target_is_directory=True)
    before = repo_state_module._tree_metadata_fingerprint(sub)

    (outside / "big.txt").write_text("x" * 4096, encoding="utf-8")

    assert repo_state_module._tree_metadata_fingerprint(sub) == before
    # Control: the same change to a file of its own is seen.
    (sub / "own.txt").write_text("own, grown\n", encoding="utf-8")
    assert repo_state_module._tree_metadata_fingerprint(sub) != before


def test_a_dirty_file_is_compared_by_content_not_metadata(tmp_path: Path) -> None:
    """Rewritten in place to the same size with its mtime restored: only its content shows the change."""
    repo = _committed_repo(tmp_path)
    path = repo / "tracked.txt"
    path.write_text("two\n", encoding="utf-8")

    def snapshot():  # type: ignore[no-untyped-def]
        return repo_state_module._build_repo_snapshot(repo, include_head=True, use_metadata_fingerprints=False)

    before = snapshot()
    info = path.stat()
    with path.open("r+b") as handle:
        handle.write(b"TWO\n")
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    after_info = path.stat()
    assert (after_info.st_ino, after_info.st_size, after_info.st_mtime_ns) == (
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
    )

    assert repo_state_module._changed_status_files(before, snapshot()) == ["tracked.txt"]


def test_git_metadata_fails_closed_on_unexpected_output_or_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def short_output(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(argv, 0, "true\n/only/one\n", "")

    monkeypatch.setattr(git_commands.subprocess, "run", short_output)
    with pytest.raises(RunnerError, match="Unexpected `git rev-parse` output"):
        git_metadata_paths(tmp_path)

    def timed_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(git_commands.subprocess, "run", timed_out)
    with pytest.raises(RunnerError, match="Timed out"):
        git_metadata_paths(tmp_path)
