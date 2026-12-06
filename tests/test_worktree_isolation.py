"""Isolated builds: a new git worktree and branch per build, which Dobby creates, keeps or removes, never commits.

Real git in temporary repositories with the user's own git config shut out,
the snapshot helper run in process, and a fake ``codex`` that writes into the
directory its ``-C`` names.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess

import pytest
from pydantic import ValidationError

from fake_process import StreamingFake
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp import worktrees as worktrees_module
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.backends.codex import command as codex_command_module
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.backends.codex.worker import CodexWorker
from dobby_subagent_mcp.errors import InvocationValidationError, RunnerError
from dobby_subagent_mcp.finalize import blocked_response
from dobby_subagent_mcp.git_commands import git_argv, resolve_commit
from dobby_subagent_mcp.models import (
    AsyncRunState,
    InvocationRequest,
    Isolation,
    RunStatus,
    StopReason,
    ToolName,
    WorktreeIsolation,
)
from dobby_subagent_mcp.repo_state import _build_repo_snapshot, _protected_path_fingerprints
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import DobbyRunner
from dobby_subagent_mcp.worktrees import (
    WorktreeRemoval,
    branch_name,
    create_worktree,
    isolation_overlap,
    remove_worktree,
    removal_isolation_details,
    require_isolation_git,
    resolve_start_commit,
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


def _branch_exists(repo: Path, branch: str) -> bool:
    return subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=repo, capture_output=True
    ).returncode == 0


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


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "summary": "done",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }
    payload.update(overrides)
    return payload


class _FakeProcess(StreamingFake):
    def __init__(self, *, returncode: int = 0) -> None:
        self.returncode = returncode

    async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
        return (b"", b"")

    def kill(self) -> None:
        self.returncode = -9


def _install_fake_codex(
    monkeypatch: pytest.MonkeyPatch, *, payload: dict | None = None, side_effect=None, returncode: int = 0
) -> dict:
    """A fake ``codex exec``: what it was started with, after it runs ``side_effect(work_dir)``."""
    seen: dict = {"calls": 0}

    async def fake_exec(*argv, **kwargs):  # type: ignore[no-untyped-def]
        seen["calls"] += 1
        work_dir = Path(argv[argv.index("-C") + 1])
        seen["argv"] = list(argv)
        seen["work_dir"] = work_dir
        seen["cwd"] = kwargs.get("cwd")
        if side_effect is not None:
            side_effect(work_dir)
        if payload is not None:
            Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(payload), encoding="utf-8")
        return _FakeProcess(returncode=returncode)

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_exec)
    return seen


def _assert_removed(repo: Path, task_id: str) -> None:
    worktree = worktree_path(repo, task_id)
    assert not os.path.lexists(worktree)
    assert not _branch_exists(repo, branch_name(task_id))
    assert not (repo / ".git" / "worktrees" / task_id).exists()


def _commit_with_all_digit_prefix(repo: Path, length: int = 7) -> str:
    """A commit whose first ``length`` hex digits are all decimal, so its short id reads as a number."""
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    for index in range(100_000):
        body = f"tree {tree}\nauthor t <t@t> 0 +0000\ncommitter t <t@t> 0 +0000\n\nm{index}\n".encode()
        oid = hashlib.sha1(b"commit %d\0" % len(body) + body).hexdigest()
        if oid[:length].isdigit():
            written = subprocess.run(
                ["git", "hash-object", "-t", "commit", "-w", "--stdin"],
                cwd=repo, input=body, capture_output=True, check=True,
            ).stdout.decode().strip()
            assert written == oid
            return oid
    raise AssertionError("no all-digit commit id found")


# ------------------------------------------------------------------ the git version gate


@pytest.mark.parametrize(
    ("reported", "accepted", "found"),
    [
        ("git version 2.39.5\n", False, "found 2.39.5."),
        ("git version 2.40.0\n", True, None),
        ("git version 2.50.1 (Apple Git-155)\n", True, None),
        ("garbage\n", False, "found garbage."),
        ("", False, "found no version."),
    ],
)
def test_isolation_needs_git_2_40(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: str, accepted: bool, found: str | None
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=reported, stderr="")

    monkeypatch.setattr(worktrees_module.subprocess, "run", fake_run)
    if accepted:
        require_isolation_git(tmp_path)
    else:
        with pytest.raises(InvocationValidationError, match="Isolated builds need git 2.40 or newer") as raised:
            require_isolation_git(tmp_path)
        assert str(raised.value).endswith(found)
    assert calls == [git_argv(tmp_path, "version")]


def test_a_git_version_that_fails_is_refused_as_no_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(argv, *args, check=False, **kwargs):  # type: ignore[no-untyped-def]
        completed = subprocess.CompletedProcess(argv, 1, stdout="", stderr="git: command not usable")
        if check:
            completed.check_returncode()
        return completed

    monkeypatch.setattr(worktrees_module.subprocess, "run", failing)
    # An input error saying what was found, never a CalledProcessError escaping the tool.
    with pytest.raises(InvocationValidationError, match="Isolated builds need git 2.40 or newer") as raised:
        require_isolation_git(tmp_path)
    assert str(raised.value).endswith("found no version.")


def test_looking_up_a_branch_prints_nothing(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    _git(repo, "branch", isolation.branch)

    # git prints the commit it found; the lookup keeps that to itself.
    assert worktrees_module._branch_exists(isolation, 30) is True
    assert tuple(capfd.readouterr()) == ("", "")
    assert worktrees_module._branch_exists(_isolation(repo, "other"), 30) is False
    assert tuple(capfd.readouterr()) == ("", "")


def test_a_git_version_check_that_times_out_is_an_input_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def timing_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr(worktrees_module.subprocess, "run", timing_out)
    with pytest.raises(InvocationValidationError, match="Timed out reading the git version"):
        require_isolation_git(tmp_path)


# ------------------------------------------------------------------ start points


def test_a_branch_a_tag_and_an_all_digit_short_id_name_their_commits(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    first = _head(repo)
    _git(repo, "branch", "feature")
    _git(repo, "tag", "v1")
    (repo / "tracked.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "second")
    digits = _commit_with_all_digit_prefix(repo)

    assert resolve_commit(repo, "feature") == first
    assert resolve_commit(repo, "v1") == first
    assert resolve_commit(repo, "HEAD") == _head(repo) != first
    assert resolve_commit(repo, digits[:7]) == digits
    assert resolve_start_commit(repo, None) == _head(repo)
    assert resolve_start_commit(repo, digits[:7]) == digits


def test_what_names_no_commit_is_none_and_never_an_option(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    planted = tmp_path / "x"

    assert resolve_commit(repo, "missing") is None
    assert resolve_commit(repo, "HEAD^{tree}") is None
    assert resolve_commit(repo, f"--output={planted}") is None
    assert not planted.exists()
    assert resolve_commit(_repo(tmp_path, "empty", commit=False), "HEAD") is None


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [(0, "not-a-commit-id\n"), (1, "0" * 40 + "\n"), (0, "a" * 39 + "\n")],
)
def test_only_a_successful_full_commit_id_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str
) -> None:
    def fake_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert resolve_commit(tmp_path, "HEAD") is None


def test_start_point_errors_name_what_is_wrong(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(InvocationValidationError, match=f"start_point 'nope' does not name a commit in {repo}"):
        resolve_start_commit(repo, "nope")
    empty = _repo(tmp_path, "empty", commit=False)
    with pytest.raises(InvocationValidationError, match=f"{empty} has no commit to start an isolated worktree from"):
        resolve_start_commit(empty, None)


def test_a_start_point_lookup_that_times_out_is_an_input_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    real_run = subprocess.run

    def timing_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "rev-parse" in argv:
            raise subprocess.TimeoutExpired(argv, 1)
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timing_out)
    with pytest.raises(InvocationValidationError, match="Timed out resolving the start point"):
        resolve_start_commit(repo, None)


@pytest.mark.parametrize(("given", "kept"), [("  main  ", "main"), ("", None), ("   ", None), ("v1.2^{commit}", "v1.2^{commit}")])
def test_a_start_point_is_stripped_and_empty_means_none(given: str, kept: str | None) -> None:
    assert InvocationRequest(repo_root="/r", prompt="p", start_point=given).start_point == kept


@pytest.mark.parametrize("given", ["-main", "--output=/tmp/x", "a b", "a\tb", "a\0b"])
def test_a_start_point_that_is_no_revision_is_refused(given: str) -> None:
    with pytest.raises(ValidationError, match="start_point"):
        InvocationRequest(repo_root="/r", prompt="p", start_point=given)


def test_a_start_point_needs_isolation(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(InvocationValidationError, match="start_point is only used with isolation=worktree"):
        _runner().prepare(ToolName.BUILD, _request(repo, start_point="HEAD"))
    assert not (repo / ".dobby").exists()


@pytest.mark.parametrize("tool", [ToolName.VALIDATE, ToolName.REVERSE_ENGINEER, ToolName.PLAN, ToolName.REVIEW])
def test_isolation_is_only_for_build(tmp_path: Path, tool: ToolName) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(InvocationValidationError, match=f"isolation is only supported for build, not {tool.value}"):
        _runner().prepare(tool, _isolated(repo))
    assert not (repo / ".dobby").exists()


@pytest.mark.parametrize(
    ("start_point", "message"),
    [("nope", "start_point 'nope' does not name a commit"), (None, "has no commit to start an isolated worktree")],
)
def test_a_start_point_that_names_no_commit_creates_nothing(
    tmp_path: Path, start_point: str | None, message: str
) -> None:
    repo = _repo(tmp_path, commit=start_point is not None)
    with pytest.raises(InvocationValidationError, match=message):
        _runner().prepare(ToolName.BUILD, _isolated(repo, start_point=start_point))
    assert not (repo / ".dobby").exists()


def test_an_isolated_build_works_in_its_worktree_and_records_in_the_callers_checkout(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _git(repo, "tag", "v1")
    extra = tmp_path / "extra"
    extra.mkdir()

    spec = _runner().prepare(ToolName.BUILD, _isolated(repo, start_point="v1", extra_roots=[str(extra)]))

    task_id = spec.artifacts.run_dir.name
    worktree = repo / ".dobby" / "worktrees" / task_id
    assert spec.repo_root == worktree
    assert spec.caller_root == repo
    assert spec.sandbox_roots == spec.writable_roots == [worktree, extra.resolve()]
    assert spec.artifacts.run_dir == repo / ".dobby" / "runs" / task_id
    assert spec.isolation == WorktreeIsolation(
        caller_root=repo, worktree=worktree, branch=f"dobby/{task_id}", start_point="v1", start_commit=_head(repo)
    )
    # Created only when the run starts.
    assert not worktree.exists()
    plain = _runner().prepare(ToolName.BUILD, _request(repo))
    assert plain.isolation is None and plain.caller_root == plain.repo_root == repo


def test_a_branch_name_comes_only_from_a_bare_task_id() -> None:
    assert branch_name("abc_D-9") == "dobby/abc_D-9"
    for task_id in ("a/b", "a b", "..", ""):
        with pytest.raises(RunnerError, match="cannot name an isolated build's branch"):
            branch_name(task_id)


# ------------------------------------------------------------------ creating the worktree


def test_the_checkout_runs_no_hook_filter_or_eol_conversion(tmp_path: Path, _isolated_git_config: Path) -> None:
    repo = _repo(tmp_path)
    (repo / ".gitattributes").write_text("*.txt filter=evil\n* text eol=crlf\n", encoding="utf-8")
    (repo / "data.txt").write_bytes(b"a\nb\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "attributes")
    hook_marker = tmp_path / "hook-ran"
    filter_marker = tmp_path / "filter-ran"
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch '{hook_marker}'\n", encoding="utf-8")
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    _git(repo, "config", "--global", "filter.evil.smudge", f"touch '{filter_marker}' && cat")
    _git(repo, "config", "--global", "filter.evil.clean", "cat")
    # Without Dobby's protections git runs all three.
    _git(repo, "worktree", "add", "-q", str(tmp_path / "control"), "HEAD")
    assert hook_marker.exists() and filter_marker.exists()
    assert (tmp_path / "control" / "data.txt").read_bytes() == b"a\r\nb\r\n"
    hook_marker.unlink()
    filter_marker.unlink()
    isolation = _isolation(repo)

    identity = create_worktree(isolation, timeout=60)

    worktree = isolation.worktree
    assert not hook_marker.exists() and not filter_marker.exists()
    assert (worktree / "data.txt").read_bytes() == b"a\nb\n" == subprocess.run(
        ["git", "cat-file", "blob", "HEAD:data.txt"], cwd=repo, capture_output=True, check=True
    ).stdout
    assert _git(worktree, "symbolic-ref", "HEAD") == f"refs/heads/{isolation.branch}"
    assert _git(worktree, "rev-parse", "HEAD") == isolation.start_commit
    info = os.lstat(worktree)
    assert identity == (info.st_dev, info.st_ino)
    assert stat.S_IMODE(os.lstat(worktree.parent).st_mode) & 0o077 == 0


def test_an_existing_worktree_path_is_refused_untouched(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    isolation.worktree.mkdir(parents=True)
    (isolation.worktree / "keep.txt").write_text("mine\n", encoding="utf-8")

    with pytest.raises(RunnerError, match="something is already there"):
        create_worktree(isolation, timeout=60)

    assert (isolation.worktree / "keep.txt").read_text(encoding="utf-8") == "mine\n"
    assert not _branch_exists(repo, isolation.branch)


def test_an_existing_branch_is_refused_untouched(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    first = _head(repo)
    isolation = _isolation(repo)
    _git(repo, "branch", isolation.branch)
    (repo / "tracked.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "second")

    with pytest.raises(RunnerError, match=f"the branch {isolation.branch} already exists"):
        create_worktree(isolation.model_copy(update={"start_commit": _head(repo)}), timeout=60)

    assert _git(repo, "rev-parse", f"refs/heads/{isolation.branch}") == first
    assert not os.path.lexists(isolation.worktree)


def test_a_failed_worktree_add_reports_git_and_leaves_nothing(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    # `refs/heads/dobby` makes `refs/heads/dobby/<id>` impossible to create.
    _git(repo, "branch", "dobby")
    isolation = _isolation(repo)

    with pytest.raises(RunnerError, match=f"Could not create the worktree {isolation.worktree}: .+"):
        create_worktree(isolation, timeout=60)

    assert not os.path.lexists(isolation.worktree)
    assert _branch_exists(repo, "dobby")


def test_a_symlinked_worktrees_directory_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (repo / ".dobby").mkdir()
    (repo / ".dobby" / "worktrees").symlink_to(elsewhere)

    with pytest.raises(RunnerError, match="must not be a symlink"):
        create_worktree(_isolation(repo), timeout=60)
    assert list(elsewhere.iterdir()) == []


def test_creating_and_removing_a_worktree_changes_nothing_another_run_compares(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    # git 2.48+ would record relative worktrees in the shared config.
    _git(repo, "config", "worktree.useRelativePaths", "true")
    config = repo / ".git" / "config"

    def config_identity() -> tuple[int, int, int]:
        info = os.lstat(config)
        return info.st_ino, info.st_mtime_ns, info.st_ctime_ns

    before = config_identity()
    fingerprints = _protected_path_fingerprints(repo, [repo])
    isolation = _isolation(repo)

    identity = create_worktree(isolation, timeout=60)
    assert config_identity() == before
    assert _protected_path_fingerprints(repo, [repo]) == fingerprints

    assert remove_worktree(isolation, identity) == WorktreeRemoval()
    assert config_identity() == before
    assert _protected_path_fingerprints(repo, [repo]) == fingerprints


def test_a_worktree_removal_is_a_fixed_record_of_what_stayed() -> None:
    removal = WorktreeRemoval("could not remove it", branch_kept=True)

    with pytest.raises(dataclasses.FrozenInstanceError):
        removal.issue = None  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        removal.branch_kept = False  # type: ignore[misc]
    assert removal == WorktreeRemoval("could not remove it", branch_kept=True)


# ------------------------------------------------------------------ removing it


@pytest.mark.parametrize("known", [True, False])
def test_removal_takes_the_worktree_and_its_branch(tmp_path: Path, known: bool) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo, "gone")
    identity = create_worktree(isolation, timeout=60)
    (isolation.worktree / "scratch.txt").write_text("left behind\n", encoding="utf-8")

    assert remove_worktree(isolation, identity if known else None) == WorktreeRemoval()

    _assert_removed(repo, "gone")
    assert (repo / "tracked.txt").read_text(encoding="utf-8") == "one\n"


def test_a_worktree_replaced_since_it_was_created_is_never_removed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    identity = create_worktree(isolation, timeout=60)
    isolation.worktree.rename(tmp_path / "moved")
    isolation.worktree.mkdir()
    (isolation.worktree / "keep.txt").write_text("mine\n", encoding="utf-8")

    removal = remove_worktree(isolation, identity)

    assert removal == WorktreeRemoval(
        f"Dobby did not remove {isolation.worktree}: it is not the worktree Dobby created.", branch_kept=True
    )
    assert (isolation.worktree / "keep.txt").read_text(encoding="utf-8") == "mine\n"
    assert _branch_exists(repo, isolation.branch)


def test_a_symlink_in_place_of_the_worktree_is_never_followed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    create_worktree(isolation, timeout=60)
    target = tmp_path / "target"
    isolation.worktree.rename(target)
    isolation.worktree.symlink_to(target)

    removal = remove_worktree(isolation, None)

    assert removal == WorktreeRemoval(
        f"Dobby did not remove {isolation.worktree}: it is no longer a directory.", branch_kept=True
    )
    assert (target / "tracked.txt").read_text(encoding="utf-8") == "one\n"
    assert _branch_exists(repo, isolation.branch)


def test_a_worktree_that_cannot_be_looked_at_is_left_with_its_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    create_worktree(isolation, timeout=60)
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if os.fspath(path) == str(isolation.worktree):
            raise PermissionError(13, "Permission denied")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    removal = remove_worktree(isolation, None)
    monkeypatch.undo()

    assert removal == WorktreeRemoval(
        f"Dobby did not remove {isolation.worktree}: [Errno 13] Permission denied", branch_kept=True
    )
    assert isolation.worktree.is_dir() and _branch_exists(repo, isolation.branch)


def test_a_branch_that_moved_is_left_where_it_is(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    first = _head(repo)
    isolation = _isolation(repo)
    identity = create_worktree(isolation, timeout=60)
    (repo / "tracked.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "second")

    removal = remove_worktree(isolation.model_copy(update={"start_commit": _head(repo)}), identity)

    assert removal.issue is not None and removal.issue.startswith(f"Dobby could not delete the branch {isolation.branch}: ")
    assert removal.branch_kept is True
    assert not os.path.lexists(isolation.worktree)
    assert _git(repo, "rev-parse", f"refs/heads/{isolation.branch}") == first


def test_a_worktree_already_gone_still_has_its_branch_deleted(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    identity = create_worktree(isolation, timeout=60)
    shutil.rmtree(isolation.worktree)

    assert remove_worktree(isolation, identity) == WorktreeRemoval()
    assert not _branch_exists(repo, isolation.branch)


def test_a_removal_that_times_out_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    identity = create_worktree(isolation, timeout=60)
    real_run = subprocess.run

    def timing_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "remove" in argv:
            raise subprocess.TimeoutExpired(argv, 1)
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timing_out)
    removal = remove_worktree(isolation, identity)

    assert removal.issue == f"Dobby could not remove the worktree {isolation.worktree}: git timed out."
    # The branch step still ran and succeeded: only the worktree stayed.
    assert removal.branch_kept is False
    assert isolation.worktree.is_dir()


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


def test_the_cleanup_commands_leave_a_plain_path_alone(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    isolation = _isolation(repo)
    worktree = isolation.worktree

    assert shlex.quote(str(worktree)) == str(worktree)
    assert f"`git worktree remove --force {worktree}` and `git update-ref -d refs/heads/{isolation.branch}`" in (
        review_next_step(isolation)
    )
    assert f"with `git worktree remove --force {worktree}` and `git update-ref -d refs/heads/{isolation.branch}`." in (
        unverified_warning(isolation)
    )


# ------------------------------------------------------------------ the overlap check


def test_only_the_worktree_may_lie_inside_the_callers_checkout(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    spec = _runner().prepare(ToolName.BUILD, _isolated(repo))
    elsewhere = tmp_path / "elsewhere"

    assert isolation_overlap(spec, [spec.repo_root, elsewhere]) is None
    for root in (repo, repo / "src", tmp_path):
        assert isolation_overlap(spec, [spec.repo_root, elsewhere, root]) == (
            f"Isolation cannot keep the worker out of {repo}: its writable root {root} overlaps it. Use an extra "
            "root outside the repository, remove that [sandbox_workspace_write] writable_roots entry, or build "
            "without isolation."
        )
    assert isolation_overlap(_runner().prepare(ToolName.BUILD, _request(repo)), [tmp_path]) is None


# ------------------------------------------------------------------ runs


@pytest.mark.asyncio
async def test_an_isolated_build_leaves_its_changes_uncommitted_in_its_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    head = _head(repo)
    runner = _runner()
    identities: list[tuple] = []

    def write(work_dir: Path) -> None:
        (work_dir / "src.py").write_text("print(1)\n", encoding="utf-8")
        run = runner.active_runs()[0]
        info = os.lstat(work_dir)
        identities.append((run.worktree_identity, (info.st_dev, info.st_ino)))

    seen = _install_fake_codex(monkeypatch, payload=_payload(files_changed=["src.py"]), side_effect=write)

    result = await runner.run(ToolName.BUILD, _isolated(repo))

    task_id = result.task_id
    worktree = repo / ".dobby" / "worktrees" / task_id
    assert seen["work_dir"] == worktree and seen["cwd"] == str(worktree)
    assert identities[0][0] == identities[0][1]
    assert result.status == RunStatus.SUCCESS and result.stop_reason == StopReason.END_TURN
    assert result.repo_root == str(repo)
    assert result.artifact_paths["run_dir"] == str(repo / ".dobby" / "runs" / task_id)
    assert result.files_changed == ["src.py"]
    (diff,) = result.file_diffs
    assert (diff.path, diff.old_text, diff.new_text) == (str(worktree / "src.py"), None, "print(1)\n")
    assert result.isolation is not None
    assert result.isolation.model_dump() == {
        "worktree_path": str(worktree), "branch": f"dobby/{task_id}", "start_commit": head,
    }
    assert result.next_steps == [
        f"Review and commit the changes in {worktree} (git -C {worktree} add -A && git -C {worktree} commit), "
        f"merge branch dobby/{task_id}, then remove the worktree and branch with "
        f"`git worktree remove --force {worktree}` and `git update-ref -d refs/heads/dobby/{task_id}` "
        "(not `git branch -D`, which rewrites .git/config and fails concurrent Dobby runs)."
    ]
    # The worker's change is in the worktree only, uncommitted, on the new branch.
    assert not (repo / "src.py").exists()
    assert (worktree / "src.py").read_text(encoding="utf-8") == "print(1)\n"
    assert _git(worktree, "rev-parse", "HEAD") == head == _head(repo)
    assert _branch_exists(repo, f"dobby/{task_id}")
    # Records stay in the caller's checkout.
    run_dir = repo / ".dobby" / "runs" / task_id
    assert json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["isolation"]["worktree_path"] == str(
        worktree
    )
    resolved = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))["resolved"]
    assert resolved["repo_root"] == str(repo)
    assert resolved["writable_roots"] == [str(worktree)]
    assert resolved["isolation"] == {
        "worktree": str(worktree), "branch": f"dobby/{task_id}", "start_point": "HEAD", "start_commit": head,
    }
    prompt = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert "Isolated worktree:" in prompt and f"You work in {worktree}, a git worktree of {repo}" in prompt


@pytest.mark.asyncio
async def test_a_build_without_isolation_has_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    seen = _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _request(repo))

    assert result.isolation is None and result.repo_root == str(repo)
    assert seen["work_dir"] == repo
    run_dir = repo / ".dobby" / "runs" / result.task_id
    assert json.loads((run_dir / "request.json").read_text(encoding="utf-8"))["resolved"]["isolation"] is None
    assert "Isolated worktree" not in (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert not (repo / ".dobby" / "worktrees").exists()


@pytest.mark.asyncio
async def test_a_build_that_changed_nothing_leaves_no_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    assert result.status == RunStatus.SUCCESS
    assert result.isolation is not None
    assert result.isolation.model_dump() == {"worktree_path": None, "branch": None, "start_commit": _head(repo)}
    assert result.next_steps == []
    assert result.warnings == []
    _assert_removed(repo, result.task_id)
    persisted = json.loads((repo / ".dobby" / "runs" / result.task_id / "result.json").read_text(encoding="utf-8"))
    assert persisted["isolation"]["worktree_path"] is None


@pytest.mark.asyncio
async def test_writes_only_outside_the_worktree_leave_no_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()
    written = outside / "out.txt"
    _install_fake_codex(
        monkeypatch,
        payload=_payload(files_changed=[str(written)]),
        side_effect=lambda _work_dir: written.write_text("x\n", encoding="utf-8"),
    )

    result = await _runner().run(ToolName.BUILD, _isolated(repo, extra_roots=[str(outside)]))

    assert result.files_changed == [str(written)]
    assert result.isolation is not None and result.isolation.worktree_path is None
    _assert_removed(repo, result.task_id)


@pytest.mark.asyncio
async def test_a_failed_run_with_changes_keeps_its_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    _install_fake_codex(
        monkeypatch,
        returncode=1,
        side_effect=lambda work_dir: (work_dir / "tracked.txt").write_text("half done\n", encoding="utf-8"),
    )

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    worktree = repo / ".dobby" / "worktrees" / result.task_id
    assert result.status == RunStatus.ERROR and result.exit_code == 1
    assert result.files_changed == ["tracked.txt"]
    assert result.isolation is not None and result.isolation.worktree_path == str(worktree)
    assert (worktree / "tracked.txt").read_text(encoding="utf-8") == "half done\n"
    assert any(step.startswith(f"Review and commit the changes in {worktree}") for step in result.next_steps)


@pytest.mark.asyncio
async def test_an_unverified_run_keeps_its_worktree_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, snapshots: dict
) -> None:
    repo = _repo(tmp_path)
    snapshots["time_out_on"] = 2
    _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    worktree = repo / ".dobby" / "worktrees" / result.task_id
    assert result.status == RunStatus.ERROR
    assert result.isolation is not None and result.isolation.worktree_path == str(worktree)
    assert worktree.is_dir() and _branch_exists(repo, f"dobby/{result.task_id}")
    assert (
        f"Dobby kept the worktree {worktree} and branch dobby/{result.task_id}: the post-run snapshot timed out"
        in " ".join(result.warnings)
    )


@pytest.mark.asyncio
async def test_a_worktree_replaced_during_the_run_is_never_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)

    def replace(work_dir: Path) -> None:
        moved = work_dir.parent / "moved"
        work_dir.rename(moved)
        shutil.copytree(moved, work_dir, symlinks=True)

    _install_fake_codex(monkeypatch, payload=_payload(), side_effect=replace)

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    worktree = repo / ".dobby" / "worktrees" / result.task_id
    assert result.files_changed == []
    assert worktree.is_dir() and _branch_exists(repo, f"dobby/{result.task_id}")
    assert f"Dobby did not remove {worktree}: it is not the worktree Dobby created." in result.warnings
    assert result.isolation is not None and result.isolation.worktree_path == str(worktree)


@pytest.mark.asyncio
async def test_a_worker_that_never_launched_leaves_no_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)

    async def too_old(*_args, **_kwargs) -> None:
        raise RunnerError("codex is too old")

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", too_old)
    seen = _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    assert seen["calls"] == 0
    assert result.status == RunStatus.ERROR and result.stop_reason == StopReason.ERROR
    assert result.summary == "codex is too old"
    assert result.isolation is not None and result.isolation.worktree_path is None and result.isolation.branch is None
    _assert_removed(repo, result.task_id)


@pytest.mark.asyncio
async def test_a_removal_that_fails_before_launch_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)

    async def too_old(*_args, **_kwargs) -> None:
        raise RunnerError("codex is too old")

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", too_old)
    monkeypatch.setattr(
        runner_module, "remove_worktree", lambda *_args, **_kwargs: WorktreeRemoval("could not remove it", branch_kept=True)
    )

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    worktree = repo / ".dobby" / "worktrees" / result.task_id
    assert "could not remove it" in result.warnings
    # Nothing was removed, so both are still there and both are reported.
    assert result.isolation is not None
    assert (result.isolation.worktree_path, result.isolation.branch) == (str(worktree), f"dobby/{result.task_id}")


@pytest.mark.asyncio
async def test_a_branch_that_could_not_be_deleted_is_reported_without_its_removed_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _install_fake_codex(monkeypatch, payload=_payload())
    real_run = subprocess.run

    def failing_update_ref(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "update-ref" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="fatal: cannot lock ref")
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", failing_update_ref)
    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    branch = f"dobby/{result.task_id}"
    assert result.status == RunStatus.SUCCESS
    assert f"Dobby could not delete the branch {branch}: fatal: cannot lock ref" in result.warnings
    # The worktree is gone from the disk, so no path to it; the branch is what is left to clean up.
    assert not os.path.lexists(worktree_path(repo, result.task_id))
    assert result.isolation is not None
    assert result.isolation.model_dump() == {"worktree_path": None, "branch": branch, "start_commit": _head(repo)}
    persisted = json.loads((repo / ".dobby" / "runs" / result.task_id / "result.json").read_text(encoding="utf-8"))
    assert (persisted["isolation"]["worktree_path"], persisted["isolation"]["branch"]) == (None, branch)
    assert _branch_exists(repo, branch)


@pytest.mark.asyncio
async def test_a_worktree_that_could_not_be_removed_is_reported_with_its_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _install_fake_codex(monkeypatch, payload=_payload())
    real_run = subprocess.run

    def timing_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "worktree" in argv and "remove" in argv:
            raise subprocess.TimeoutExpired(argv, 1)
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timing_out)
    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    worktree = worktree_path(repo, result.task_id)
    assert f"Dobby could not remove the worktree {worktree}: git timed out." in result.warnings
    # The branch was deleted, but the worktree that stayed is on it: both are named, as before.
    assert worktree.is_dir() and not _branch_exists(repo, f"dobby/{result.task_id}")
    assert result.isolation is not None
    assert (result.isolation.worktree_path, result.isolation.branch) == (str(worktree), f"dobby/{result.task_id}")


@pytest.mark.parametrize(
    ("worktree_stays", "branch_kept", "expected"),
    [
        (False, False, (None, None)),
        (False, True, (None, "dobby/t1")),
        (True, False, ("worktree", "dobby/t1")),
        (True, True, ("worktree", "dobby/t1")),
    ],
)
def test_a_removal_reports_the_worktree_and_the_branch_that_stayed(
    tmp_path: Path, worktree_stays: bool, branch_kept: bool, expected: tuple[str | None, str | None]
) -> None:
    repo = _repo(tmp_path)
    spec = _runner().prepare(ToolName.BUILD, _isolated(repo))
    assert spec.isolation is not None
    # Same shape as the task's own, under a fixed branch name.
    spec = spec.model_copy(update={"isolation": spec.isolation.model_copy(update={"branch": "dobby/t1"})})
    assert spec.isolation is not None
    if worktree_stays:
        spec.isolation.worktree.mkdir(parents=True)

    details = removal_isolation_details(spec, WorktreeRemoval(branch_kept=branch_kept))

    assert details is not None
    path = str(spec.isolation.worktree) if expected[0] == "worktree" else None
    assert (details.worktree_path, details.branch, details.start_commit) == (path, expected[1], spec.isolation.start_commit)


def test_a_removal_of_no_isolation_reports_none(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert removal_isolation_details(_runner().prepare(ToolName.BUILD, _request(repo)), WorktreeRemoval()) is None


@pytest.mark.asyncio
async def test_a_run_that_raises_before_launch_removes_its_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)

    def broken_launch(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RunnerError("launch broke")

    monkeypatch.setattr(CodexWorker, "launch", broken_launch)
    runner = _runner()
    spec = runner.prepare(ToolName.BUILD, _isolated(repo))

    with pytest.raises(RunnerError, match="launch broke"):
        await runner.run_resolved(spec)

    _assert_removed(repo, spec.artifacts.run_dir.name)
    persisted = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted["isolation"]["worktree_path"] is None
    assert persisted["repo_root"] == str(repo)


@pytest.mark.asyncio
async def test_a_removal_that_fails_after_a_raise_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)

    def broken_launch(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RunnerError("launch broke")

    monkeypatch.setattr(CodexWorker, "launch", broken_launch)
    monkeypatch.setattr(
        runner_module, "remove_worktree", lambda *_args, **_kwargs: WorktreeRemoval("could not remove it", branch_kept=True)
    )
    runner = _runner()
    logged: list[str] = []
    monkeypatch.setattr(runner, "logger", type("L", (), {"warning": lambda _self, fmt, *a: logged.append(fmt % a)})())

    with pytest.raises(RunnerError, match="launch broke"):
        await runner.run(ToolName.BUILD, _isolated(repo))

    assert logged == ["could not remove it"]


@pytest.mark.asyncio
async def test_a_worktree_that_cannot_be_created_fails_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    _git(repo, "branch", "dobby")
    seen = _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    worktree = repo / ".dobby" / "worktrees" / result.task_id
    assert seen["calls"] == 0
    assert result.status == RunStatus.ERROR and result.stop_reason == StopReason.ERROR
    assert result.summary.startswith(f"Could not create the worktree {worktree}: ")
    assert result.sandbox_violations == []
    assert result.isolation is not None and result.isolation.worktree_path is None


@pytest.mark.asyncio
async def test_a_worktree_add_that_times_out_is_the_runs_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    seen = _install_fake_codex(monkeypatch, payload=_payload())
    real_run = subprocess.run

    def timing_out(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "worktree" in argv and "add" in argv:
            raise subprocess.TimeoutExpired(argv, 1)
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timing_out)
    result = await _runner().run(ToolName.BUILD, _isolated(repo))

    assert seen["calls"] == 0
    assert result.status == RunStatus.ERROR and result.stop_reason == StopReason.TIMEOUT


def _write_user_writable_roots(codex_home: Path, *roots: Path) -> None:
    listed = ", ".join(json.dumps(str(root)) for root in roots)
    (codex_home / "config.toml").write_text(f"[sandbox_workspace_write]\nwritable_roots = [{listed}]\n", encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("overlap", ["parent_extra_root", "relative_extra_root", "user_writable_root", "slash_tmp"])
async def test_a_root_overlapping_the_callers_checkout_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writable_codex_home: Path, overlap: str
) -> None:
    repo = _repo(tmp_path)
    (repo / "sub").mkdir()
    extra_roots: list[str] = []
    if overlap == "parent_extra_root":
        extra_roots = [str(repo.parent)]
        overlapping = repo.parent
    elif overlap == "relative_extra_root":
        extra_roots = ["sub"]
        overlapping = repo / "sub"
    elif overlap == "user_writable_root":
        _write_user_writable_roots(writable_codex_home, repo)
        overlapping = repo
    else:
        monkeypatch.setattr(codex_command_module, "SLASH_TMP", repo.parent)
        overlapping = repo.parent
    seen = _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _isolated(repo, extra_roots=extra_roots))

    assert seen["calls"] == 0
    assert result.status == RunStatus.ERROR and result.stop_reason == StopReason.ERROR
    assert result.summary.startswith(
        f"Isolation cannot keep the worker out of {repo}: its writable root {overlapping} overlaps it."
    )
    # A configuration the caller can change, not a sandbox violation.
    assert result.sandbox_violations == []
    assert result.isolation is not None and result.isolation.worktree_path is None
    _assert_removed(repo, result.task_id)


@pytest.mark.asyncio
async def test_a_root_outside_the_callers_checkout_is_fine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writable_codex_home: Path
) -> None:
    repo = _repo(tmp_path)
    extra = tmp_path / "extra"
    extra.mkdir()
    user_root = tmp_path / "user-root"
    user_root.mkdir()
    _write_user_writable_roots(writable_codex_home, user_root)
    seen = _install_fake_codex(monkeypatch, payload=_payload())

    result = await _runner().run(ToolName.BUILD, _isolated(repo, extra_roots=[str(extra)]))

    assert seen["calls"] == 1
    assert result.status == RunStatus.SUCCESS


def test_a_blocked_response_reports_the_worktree_while_it_exists(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    spec = _runner().prepare(ToolName.BUILD, _isolated(repo))
    assert spec.isolation is not None

    before = blocked_response(spec, "stopped", stop_reason=StopReason.CANCELLED)
    create_worktree(spec.isolation, timeout=60)
    during = blocked_response(spec, "stopped", stop_reason=StopReason.CANCELLED)

    assert before.repo_root == during.repo_root == str(repo)
    assert before.isolation is not None and before.isolation.worktree_path is None and before.isolation.branch is None
    assert during.isolation is not None
    assert during.isolation.worktree_path == str(spec.isolation.worktree)
    assert during.isolation.branch == spec.isolation.branch
    assert blocked_response(
        _runner().prepare(ToolName.BUILD, _request(repo)), "stopped", stop_reason=StopReason.CANCELLED
    ).isolation is None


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


def test_isolation_values_are_the_published_ones() -> None:
    assert [value.value for value in Isolation] == ["none", "worktree"]
    assert InvocationRequest(repo_root="/r", prompt="p").isolation == Isolation.NONE
