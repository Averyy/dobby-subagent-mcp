"""Dobby's own git commands run outside any sandbox and must not execute repository config."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
import re
import stat
import subprocess

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp import repo_state as repo_state_module
from dobby_subagent_mcp import git_commands
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.git_commands import git_argv, git_directories, git_metadata_paths, resolve_commit
from dobby_subagent_mcp.models import WorktreeIsolation
from dobby_subagent_mcp.paths import git_worktree_top_level
from dobby_subagent_mcp.worktrees import (
    WorktreeRemoval,
    branch_name,
    create_worktree,
    remove_worktree,
    resolve_start_commit,
    worktree_path,
)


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


def test_resolve_commit_is_hardened_and_reads_its_revision_after_end_of_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    real_run = subprocess.run

    def recording_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(list(argv))
        return real_run(argv, *args, **kwargs)

    repo = _committed_repo(tmp_path)
    monkeypatch.setattr(subprocess, "run", recording_run)

    head = git_commands.resolve_commit(repo, "HEAD")

    assert calls == [
        [*_HARDENED_PREFIX, "-C", str(repo), "rev-parse", "--verify", "--quiet", "--end-of-options", "HEAD^{commit}"]
    ]
    assert head == repo_state_module._git_head(repo)


def test_every_git_command_an_isolated_build_runs_is_hardened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    real_run = subprocess.run

    def recording_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if argv and argv[0] == "git":
            calls.append(list(argv))
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", recording_run)
    repo = _committed_repo(tmp_path)
    calls.clear()

    commit = resolve_start_commit(repo, None)
    assert resolve_commit(repo, "HEAD") == commit
    isolation = WorktreeIsolation(
        caller_root=repo,
        worktree=worktree_path(repo, "t1"),
        branch=branch_name("t1"),
        start_point="HEAD",
        start_commit=commit,
    )
    identity = create_worktree(isolation, timeout=60)
    assert remove_worktree(isolation, identity) == WorktreeRemoval()

    assert [call[8] for call in calls] == [
        "version",
        "rev-parse",
        "rev-parse",
        "rev-parse",
        "hash-object",
        "-c",
        "worktree",
        "update-ref",
    ]
    for call in calls:
        assert call[:8] == [*_HARDENED_PREFIX, "-C", str(repo)], call
    assert calls[1][9:] == ["--verify", "--quiet", "--end-of-options", "HEAD^{commit}"]
    assert calls[5][8:] == [
        "-c",
        "worktree.useRelativePaths=false",
        "-c",
        "branch.autoSetupMerge=false",
        "worktree",
        "add",
        "--quiet",
        "-b",
        "dobby/t1",
        "--",
        str(isolation.worktree),
        commit,
    ]
    assert calls[6][8:] == ["worktree", "remove", "--force", "--", str(isolation.worktree)]
    assert calls[7][8:] == ["update-ref", "-d", "refs/heads/dobby/t1", commit]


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


def test_git_directories_are_one_directory_outside_a_linked_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As below: `plain` is guaranteed not to be in a repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo = _committed_repo(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    _git(repo, "worktree", "add", "-q", str(tmp_path / "linked"))

    assert git_directories(repo) == (repo / ".git",)
    assert git_directories(repo / "missing") is None
    assert git_directories(plain) is None
    assert git_directories((tmp_path / "linked").resolve()) == (repo / ".git" / "worktrees" / "linked", repo / ".git")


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


def test_a_dirty_file_touched_without_a_content_change_is_not_reported(tmp_path: Path) -> None:
    """Only a submodule is compared by metadata; a touched file with the same bytes is unchanged."""
    repo = _committed_repo(tmp_path)
    path = repo / "tracked.txt"
    path.write_text("two\n", encoding="utf-8")

    def snapshot():  # type: ignore[no-untyped-def]
        return repo_state_module._build_repo_snapshot(repo, include_head=True, use_metadata_fingerprints=False)

    before = snapshot()
    info = path.stat()
    path.write_text("two\n", encoding="utf-8")
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))

    assert path.stat().st_mtime_ns != info.st_mtime_ns
    assert repo_state_module._changed_status_files(before, snapshot()) == []


def test_directory_entries_are_lstat_and_never_follow_a_link(tmp_path: Path) -> None:
    directory = tmp_path / "hooks"
    directory.mkdir()
    (tmp_path / "target").write_text("#!/bin/sh\n", encoding="utf-8")
    (directory / "pre-commit").symlink_to(tmp_path / "target")
    (directory / "post-commit").symlink_to(tmp_path / "missing")

    listed = repo_state_module._directory_entries(directory, directory.lstat(), None)

    assert listed is not None
    entries, truncated = listed
    assert not truncated
    assert [name for name, _ in entries] == ["post-commit", "pre-commit"]
    for _, info in entries:
        assert info is not None and stat.S_ISLNK(info.st_mode)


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


# --- git's hooks directory and config files (git_code_paths) ---------------


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    return home


def _normalised(paths: tuple[Path, ...] | None) -> list[Path]:
    assert paths is not None
    return [Path(os.path.normpath(path)) for path in paths]


def test_the_config_lookup_leaves_out_only_the_hooks_path_override() -> None:
    assert git_commands.git_config_lookup_argv(Path("/r"), "config", "--list") == [
        "git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", "/r", "config", "--list",
    ]


def test_finding_the_code_paths_runs_no_hook_or_fsmonitor(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only `rev-parse` and `config` run, without the hooks override, and neither runs a hook."""
    repo = _committed_repo(tmp_path)
    marker = tmp_path / "ran"
    script = tmp_path / "planted.sh"
    script.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    script.chmod(0o755)
    hooks = repo / ".husky" / "_"
    hooks.mkdir(parents=True)
    for name in ("post-checkout", "pre-commit", "post-index-change", "reference-transaction"):
        shutil.copy(script, hooks / name)
    _git(repo, "config", "core.hooksPath", ".husky/_")
    _git(repo, "config", "core.fsmonitor", str(script))
    calls: list[list[str]] = []
    real_run = subprocess.run

    def recording_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(list(argv))
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(git_commands.subprocess, "run", recording_run)

    paths = _normalised(git_commands.git_code_paths(repo))

    assert paths[0] == hooks
    assert not marker.exists()
    assert [call[6] for call in calls] == ["rev-parse", "config"]
    for call in calls:
        assert call[:5] == ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C"], call


def test_code_paths_of_a_plain_repository(tmp_path: Path, home: Path) -> None:
    repo = _committed_repo(tmp_path)

    paths = git_commands.git_code_paths(repo)

    # Spelled as git opens them; the global files whether or not they exist.
    assert paths == (
        repo / ".git" / "hooks",
        repo / ".git" / "config",
        Path(os.devnull),
        home / ".config" / "git" / "config",
        home / ".gitconfig",
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (".husky/_", "{repo}/.husky/_"),
        ("../shared-hooks", "{tmp}/shared-hooks"),
        ("{repo}/abs-hooks", "{repo}/abs-hooks"),
        ("~/hooks", "{home}/hooks"),
    ],
)
def test_the_hooks_directory_honours_core_hooks_path_from_any_root_in_the_worktree(
    tmp_path: Path, home: Path, value: str, expected: str
) -> None:
    """A relative value is relative to the top of the worktree, where git runs hooks, wherever git is asked from."""
    repo = _committed_repo(tmp_path)
    (repo / "sub").mkdir()
    _git(repo, "config", "core.hooksPath", value.format(repo=repo))
    fields = {"repo": repo, "tmp": tmp_path.resolve(), "home": home}

    for root in (repo, repo / "sub"):
        assert _normalised(git_commands.git_code_paths(root))[0] == Path(expected.format(**fields)), root


def test_a_global_or_system_hooks_path_counts_too(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _committed_repo(tmp_path)
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text("[core]\n\thooksPath = .githooks\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))

    paths = _normalised(git_commands.git_code_paths(repo))

    assert paths[0] == repo / ".githooks"
    assert global_config in paths


def test_an_empty_hooks_path_has_no_hooks_directory(tmp_path: Path, home: Path) -> None:
    """git finds no hook then, and `--git-path hooks` would answer with the worktree itself."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "core.hooksPath", "")

    paths = _normalised(git_commands.git_code_paths(repo))

    assert repo not in paths
    assert repo / ".git" / "hooks" not in paths
    assert paths[0] == repo / ".git" / "config"


def test_every_config_file_an_include_names_is_found_relative_to_its_includer(tmp_path: Path, home: Path) -> None:
    repo = _committed_repo(tmp_path)
    (repo / "nested").mkdir()
    (repo / "team.inc").write_text("[include]\n\tpath = nested/more.inc\n", encoding="utf-8")
    (repo / "nested" / "more.inc").write_text("[include]\n\tpath = deeper.inc\n[x]\n\ty = 1\n", encoding="utf-8")
    (repo / "nested" / "deeper.inc").write_text("[x]\n\tz = 1\n", encoding="utf-8")
    (repo / "inactive.inc").write_text("[include]\n\tpath = inactive-nested.inc\n", encoding="utf-8")
    _git(repo, "config", "include.path", "../team.inc")
    _git(repo, "config", "includeIf.onbranch:no-such-branch.path", "../inactive.inc")
    _git(repo, "config", "--add", "include.path", "../not-there-yet.inc")
    _git(repo, "config", "--add", "include.path", "~/personal.inc")
    # Inactive, or git itself would refuse to expand them.
    for value in ("~no-such-user-dobby/x.inc", "%(prefix)/etc/x.inc", ""):
        _git(repo, "config", "--add", "includeIf.onbranch:no-such-branch.path", value)
    # Paths, but no includes: a submodule's checkout, and an includeIf key that is not `path`.
    _git(repo, "config", "submodule.vendored.path", "vendored-lib")
    _git(repo, "config", "includeIf.onbranch:no-such-branch.other", "../not-an-include.inc")

    paths = _normalised(git_commands.git_code_paths(repo))

    for expected in (
        repo / "team.inc",
        repo / "nested" / "more.inc",
        repo / "nested" / "deeper.inc",
        # Its condition does not hold now, so git does not read it, but a branch switch would.
        repo / "inactive.inc",
        repo / "inactive-nested.inc",
        repo / "not-there-yet.inc",
        home / "personal.inc",
    ):
        assert expected in paths, expected
    assert not any("no-such-user-dobby" in str(path) or "%(prefix)" in str(path) for path in paths)
    assert repo / ".git" not in paths
    assert repo / ".git" / "vendored-lib" not in paths
    assert repo / "not-an-include.inc" not in paths


def test_an_include_that_is_a_fifo_is_named_but_never_opened(tmp_path: Path, home: Path) -> None:
    repo = _committed_repo(tmp_path)
    fifo = repo / "pipe.inc"
    os.mkfifo(fifo)
    _git(repo, "config", "includeIf.onbranch:no-such-branch.path", "../pipe.inc")

    paths = call_unless_blocked(lambda: git_commands.git_code_paths(repo), fifo)

    assert fifo in _normalised(paths)  # type: ignore[arg-type]


def test_an_include_git_cannot_parse_is_named_and_not_followed(tmp_path: Path, home: Path) -> None:
    repo = _committed_repo(tmp_path)
    (repo / "broken.inc").write_text("[include\n\tpath = hidden.inc\n", encoding="utf-8")
    _git(repo, "config", "includeIf.onbranch:no-such-branch.path", "../broken.inc")

    paths = _normalised(git_commands.git_code_paths(repo))

    assert repo / "broken.inc" in paths
    assert repo / "hidden.inc" not in paths


def _include_chain(repo: Path, length: int) -> None:
    """Includes whose condition does not hold, each naming the next: Dobby reads every one itself."""
    for index in range(1, length + 1):
        (repo / f"chain{index}.inc").write_text(
            f'[includeIf "onbranch:no-such-branch"]\n\tpath = chain{index + 1}.inc\n', encoding="utf-8"
        )
    _git(repo, "config", "includeIf.onbranch:no-such-branch.path", "../chain1.inc")


@pytest.mark.parametrize(("setting", "value"), [("GIT_UNREAD_INCLUDE_MAX_FILES", 3), ("GIT_INCLUDE_MAX_DEPTH", 3)])
def test_reading_includes_git_skips_is_bounded(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch, setting: str, value: int
) -> None:
    repo = _committed_repo(tmp_path)
    monkeypatch.setattr(git_commands, setting, value)
    _include_chain(repo, 3)

    paths = _normalised(git_commands.git_code_paths(repo))
    assert repo / "chain4.inc" in paths

    (repo / "chain4.inc").write_text("[x]\n\ty = 1\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="more included files, or nests them deeper"):
        git_commands.git_code_paths(repo)


def test_code_paths_outside_a_worktree_are_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    plain = tmp_path / "plain"
    plain.mkdir()

    assert git_commands.git_code_paths(plain) is None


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


def test_an_include_or_hooks_path_set_in_the_environment_counts_too(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git lists these with origin `command line:`, so no file of theirs shows; the files they name count all the same."""
    repo = _committed_repo(tmp_path)
    tmp = tmp_path.resolve()
    (tmp / "env-chain.inc").write_text('[includeIf "onbranch:no-such-branch"]\n\tpath = env-nested.inc\n', encoding="utf-8")
    settings = {
        # Not there yet: only the directive names it.
        "include.path": str(tmp / "from-environment.inc"),
        "includeIf.onbranch:no-such-branch.path": str(tmp / "env-chain.inc"),
        # git refuses a relative include from the command line, so it names no file.
        "includeIf.onbranch:other-branch.path": "relative.inc",
        "core.hooksPath": "env-hooks",
    }
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(settings)))
    for index, (key, value) in enumerate(settings.items()):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{index}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{index}", value)
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", f"'include.path'='{tmp / 'from-parameters.inc'}'")

    paths = _normalised(git_commands.git_code_paths(repo))

    assert paths[0] == repo / "env-hooks"
    for expected in ("from-environment.inc", "env-chain.inc", "env-nested.inc", "from-parameters.inc"):
        assert tmp / expected in paths, expected
    assert all(path.is_absolute() for path in paths)
    assert not any(path.name == "relative.inc" for path in paths)


def test_git_config_in_the_environment_hides_no_config_file(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GIT_CONFIG makes `git config` alone read only that file; every other git command reads the usual ones."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "include.path", "../team.inc")
    other = tmp_path / "other.cfg"
    other.write_text("[x]\n\ty = 1\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG", str(other))

    paths = _normalised(git_commands.git_code_paths(repo))

    assert repo / ".git" / "config" in paths
    assert repo / "team.inc" in paths


def test_every_hooks_path_any_config_file_sets_counts_not_only_the_one_in_effect(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The review's repro: on `main` only the include for `release` set the hooks
    path, so it went unprotected, and a hook planted there ran after
    `git switch -c release && git commit`."""
    repo = _committed_repo(tmp_path)
    (repo / "rel.cfg").write_text("[core]\n\thooksPath = tools/release-hooks\n", encoding="utf-8")
    _git(repo, "config", "includeIf.onbranch:release.path", "../rel.cfg")
    # Nested in a file git does not read now, and behind a remote URL no remote has.
    (repo / "remote.cfg").write_text(
        "[core]\n\thooksPath = ~/remote-hooks\n[include]\n\tpath = deeper.cfg\n", encoding="utf-8"
    )
    (repo / "deeper.cfg").write_text("[core]\n\thooksPath = /abs/deeper-hooks\n", encoding="utf-8")
    _git(repo, "config", "includeIf.hasconfig:remote.*.url:https://example.invalid/**.path", "../remote.cfg")
    # Overridden by the local value, and three git would never use.
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text(
        "[core]\n\thooksPath = global-hooks\n\thooksPath =\n\thooksPath = ~no-such-user-dobby/h\n"
        "\thooksPath = %(prefix)/share/hooks\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    _git(repo, "config", "core.hooksPath", ".husky/_")

    paths = _normalised(git_commands.git_code_paths(repo))

    # The one in effect first, then every other value.
    assert paths[0] == repo / ".husky" / "_"
    for expected in (
        repo / "global-hooks",
        repo / "tools" / "release-hooks",
        home / "remote-hooks",
        Path("/abs/deeper-hooks"),
    ):
        assert expected in paths, expected
    assert repo not in paths
    assert not any("no-such-user-dobby" in str(path) or "%(prefix)" in str(path) for path in paths)
    # Control: the include does bring its hooks path into effect on the branch it names.
    _git(repo, "config", "--unset", "core.hooksPath")
    _git(repo, "switch", "-qc", "release")
    hooks = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert hooks == "tools/release-hooks"


def test_every_template_directory_counts(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`git init` and `git clone` copy a template's hooks and config into the new
    repository, and a clone runs its post-checkout hook at once."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "init.templateDir", "~/templates")
    (repo / "inactive.cfg").write_text("[init]\n\ttemplateDir = tpl\n", encoding="utf-8")
    _git(repo, "config", "includeIf.onbranch:no-such-branch.path", "../inactive.cfg")
    monkeypatch.setenv("GIT_TEMPLATE_DIR", "/abs/env-templates")

    paths = _normalised(git_commands.git_code_paths(repo))

    for expected in (home / "templates", repo / "tpl", Path("/abs/env-templates")):
        assert expected in paths, expected
    monkeypatch.setenv("GIT_TEMPLATE_DIR", "")
    assert repo not in _normalised(git_commands.git_code_paths(repo))


def test_git_worktrees_names_every_checked_out_worktree(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    _git(repo, "worktree", "add", "-q", ".worktrees/feat")
    _git(repo, "worktree", "add", "-q", str(tmp_path / "elsewhere"))
    bare = tmp_path / "bare.git"
    _git(tmp_path, "clone", "-q", "--bare", str(repo), str(bare))
    _git(bare, "worktree", "add", "-q", "--detach", str(tmp_path / "from-bare"), "HEAD")
    tmp = tmp_path.resolve()

    for asked in (repo, repo / ".worktrees" / "feat"):
        listed = git_commands.git_worktrees(asked)
        # The main worktree first, then the linked ones in git's own order.
        assert listed[0] == repo
        assert sorted(listed[1:]) == sorted([repo / ".worktrees" / "feat", tmp / "elsewhere"])
    # The bare repository has no checkout of its own.
    assert git_commands.git_worktrees(tmp / "from-bare") == (tmp / "from-bare",)


def test_git_worktrees_fails_closed_on_failure_unexpected_output_or_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[subprocess.CompletedProcess] = []
    monkeypatch.setattr(git_commands.subprocess, "run", lambda *args, **kwargs: replies.pop(0))
    for reply, detail in (
        # git before 2.36 has no -z for `worktree list`.
        (subprocess.CompletedProcess([], 129, b"", b"error: unknown switch `z'\n"), "error: unknown switch `z'"),
        (subprocess.CompletedProcess([], 0, b"HEAD abc\0worktree /x\0\0", b""), repr(b"HEAD abc\0worktree /x\0\0")),
        (subprocess.CompletedProcess([], 0, b"", b""), "b''"),
    ):
        replies[:] = [reply]
        with pytest.raises(RunnerError) as raised:
            git_commands.git_worktrees(tmp_path)
        assert str(raised.value) == f"Unable to list the worktrees of {tmp_path}: {detail}"
    replies[:] = [subprocess.CompletedProcess([], 0, b"worktree /m\0bare\0\0worktree /w\0detached\0\0", b"")]
    assert git_commands.git_worktrees(tmp_path) == (Path("/w"),)

    def timed_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(git_commands.subprocess, "run", timed_out)
    with pytest.raises(RunnerError, match="Timed out listing the worktrees"):
        git_commands.git_worktrees(tmp_path)


def test_git_worktrees_reports_a_real_git_failure_as_a_runner_error(tmp_path: Path) -> None:
    # A guaranteed missing path: mutation runs put tmp_path inside a real worktree.
    missing = tmp_path / "missing"

    with pytest.raises(RunnerError) as raised:
        git_commands.git_worktrees(missing)

    assert str(raised.value).startswith(f"Unable to list the worktrees of {missing}: ")
    assert "cannot change to" in str(raised.value)


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        ({}, ["{home}/.config/git/config", "{home}/.gitconfig"]),
        ({"XDG_CONFIG_HOME": "/xdg"}, ["/xdg/git/config", "{home}/.gitconfig"]),
        ({"GIT_CONFIG_GLOBAL": "/g/config"}, ["/g/config", "{home}/.config/git/config", "{home}/.gitconfig"]),
        ({"GIT_CONFIG_GLOBAL": "relative", "XDG_CONFIG_HOME": "also-relative"}, ["{home}/.gitconfig"]),
        ({"HOME": ""}, []),
    ],
)
def test_the_global_config_files_are_where_git_looks_for_them(
    monkeypatch: pytest.MonkeyPatch, home: Path, variables: dict[str, str], expected: list[str]
) -> None:
    monkeypatch.delenv("GIT_CONFIG_GLOBAL")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    assert git_commands._global_config_files() == [Path(path.format(home=home)) for path in expected]
