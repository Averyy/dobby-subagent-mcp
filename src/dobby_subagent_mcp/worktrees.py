"""Isolated builds: a new git worktree and branch for the worker, and their removal.

A build with isolation `worktree` runs its worker in
``<repo_root>/.dobby/worktrees/<task id>``, a git worktree of the caller's
checkout on a new branch ``dobby/<task id>``. Dobby never commits there: the
worker's changes stay uncommitted for the caller to review, and a run that
changed nothing, or never started its worker, leaves neither behind.

Every git command here goes through ``git_commands.git_argv`` with a timeout,
from a thread the runner starts. ``git worktree add`` runs with the empty tree
as ``GIT_ATTR_SOURCE`` (git 2.40 or newer, which ``require_isolation_git``
checks), so no smudge filter or eol conversion runs, and with an oid start
point and ``branch.autoSetupMerge=false``, so it writes no ``.git/config``. A
branch is only ever deleted with ``git update-ref -d`` against the commit it
started at, never ``git branch -D``, which rewrites ``.git/config``; nothing
is pruned.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess

from dobby_subagent_mcp.errors import InvocationValidationError, RunnerError
from dobby_subagent_mcp.git_commands import GIT_COMMAND_TIMEOUT_SECONDS, git_argv, resolve_commit
from dobby_subagent_mcp.models import (
    DOBBY_DIRNAME,
    WORKTREES_DIRNAME,
    IsolationDetails,
    ResolvedInvocation,
    WorktreeIsolation,
)
from dobby_subagent_mcp.paths import PathResolutionError, _ensure_safe_directory
from dobby_subagent_mcp.protected_paths import is_within
from dobby_subagent_mcp.repo_state import _worktree_attributes_ignored


# The first git that honours GIT_ATTR_SOURCE, so the checkout runs no filter.
MINIMUM_ISOLATION_GIT = (2, 40)
BRANCH_PREFIX = "dobby/"
# `git worktree remove` deletes whatever the worker left, installed
# dependencies included, which can take far longer than a lookup.
WORKTREE_REMOVE_TIMEOUT_SECONDS = 300.0
_BRANCH_NAME = re.compile(r"[A-Za-z0-9_-]+")
_GIT_VERSION = re.compile(r"git version (\d+)\.(\d+)")


def worktree_path(caller_root: Path, task_id: str) -> Path:
    """Where an isolated build's worktree goes: ``<caller_root>/.dobby/worktrees/<task_id>``."""
    return caller_root / DOBBY_DIRNAME / WORKTREES_DIRNAME / task_id


def branch_name(task_id: str) -> str:
    """``dobby/<task_id>``; the task id must be a bare name, as for a Codex permission profile."""
    if not _BRANCH_NAME.fullmatch(task_id):
        raise RunnerError(f"Run task id {task_id!r} cannot name an isolated build's branch")
    return f"{BRANCH_PREFIX}{task_id}"


def require_isolation_git(repo: Path) -> None:
    """Refuse an isolated build unless git is 2.40 or newer, which honours ``GIT_ATTR_SOURCE`` at checkout."""
    try:
        completed = subprocess.run(
            git_argv(repo, "version"),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise InvocationValidationError(f"Timed out reading the git version in {repo}") from exc
    reported = completed.stdout.strip()
    match = _GIT_VERSION.match(reported)
    if match is None or (int(match[1]), int(match[2])) < MINIMUM_ISOLATION_GIT:
        found = reported.removeprefix("git version ") or "no version"
        raise InvocationValidationError(
            "Isolated builds need git 2.40 or newer, which can check a worktree out without running filters; "
            f"found {found}."
        )


def resolve_start_commit(caller_root: Path, start_point: str | None) -> str:
    """The commit an isolated build starts from: ``start_point``, or ``caller_root``'s HEAD when it is None."""
    require_isolation_git(caller_root)
    try:
        commit = resolve_commit(caller_root, start_point or "HEAD")
    except subprocess.TimeoutExpired as exc:
        raise InvocationValidationError(f"Timed out resolving the start point of an isolated build in {caller_root}") from exc
    if commit is None:
        if start_point is None:
            raise InvocationValidationError(f"{caller_root} has no commit to start an isolated worktree from")
        raise InvocationValidationError(f"start_point '{start_point}' does not name a commit in {caller_root}")
    return commit


def _branch_ref(isolation: WorktreeIsolation) -> str:
    return f"refs/heads/{isolation.branch}"


def _branch_exists(isolation: WorktreeIsolation, timeout: float) -> bool:
    completed = subprocess.run(
        git_argv(isolation.caller_root, "rev-parse", "--verify", "--quiet", _branch_ref(isolation)),
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    return completed.returncode == 0


def create_worktree(isolation: WorktreeIsolation, *, timeout: float) -> tuple[int, int]:
    """Create the worktree and its branch at the start commit; return its ``(st_dev, st_ino)``.

    Refuses a worktree path or branch that already exists. A failed ``git
    worktree add`` is a ``RunnerError`` carrying git's message, after one
    attempt to remove whatever it left. A timeout raises
    ``subprocess.TimeoutExpired`` and removes nothing.
    """
    worktree = isolation.worktree
    try:
        _ensure_safe_directory(worktree.parent.parent, f"{DOBBY_DIRNAME} artifact directory")
        _ensure_safe_directory(worktree.parent, f"{DOBBY_DIRNAME}/{WORKTREES_DIRNAME} directory")
    except (PathResolutionError, OSError) as exc:
        raise RunnerError(f"Could not create the worktree {worktree}: {exc}") from exc
    if os.path.lexists(worktree):
        raise RunnerError(f"Could not create the worktree {worktree}: something is already there")
    if _branch_exists(isolation, min(timeout, GIT_COMMAND_TIMEOUT_SECONDS)):
        raise RunnerError(f"Could not create the worktree {worktree}: the branch {isolation.branch} already exists")
    completed = subprocess.run(
        git_argv(
            isolation.caller_root,
            # Absolute paths: relative ones would make git write
            # extensions.relativeWorktrees into the shared .git/config.
            "-c",
            "worktree.useRelativePaths=false",
            # No upstream: setting one writes branch.<name>.* there too.
            "-c",
            "branch.autoSetupMerge=false",
            "worktree",
            "add",
            "--quiet",
            "-b",
            isolation.branch,
            "--",
            str(worktree),
            isolation.start_commit,
        ),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        # No .gitattributes applies, so the checkout runs no filter.
        env=_worktree_attributes_ignored(isolation.caller_root),
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        remove_worktree(isolation, None)
        raise RunnerError(f"Could not create the worktree {worktree}: {completed.stderr.strip()}")
    try:
        info = os.lstat(worktree)
    except OSError as exc:
        raise RunnerError(f"Could not create the worktree {worktree}: {exc}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise RunnerError(f"Could not create the worktree {worktree}: git left something other than a directory")
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class WorktreeRemoval:
    """What ``remove_worktree`` did: ``issue`` says why anything stayed, and ``branch_kept`` whether the branch did.

    ``branch_kept`` is git's own word: the branch was not deleted, or Dobby
    never tried. Whether the worktree stayed is on the disk.
    """

    issue: str | None = None
    branch_kept: bool = False


def remove_worktree(
    isolation: WorktreeIsolation,
    expected_identity: tuple[int, int] | None,
    *,
    timeout: float = WORKTREE_REMOVE_TIMEOUT_SECONDS,
) -> WorktreeRemoval:
    """Remove the worktree and its branch; what could not be removed is in the result.

    The worktree is handed to git only while it is the directory Dobby
    created (``expected_identity``, when known), never through a symlink. The
    branch is deleted only while it still names the start commit. Nothing is
    pruned, and no other worktree or branch is touched.
    """
    worktree = isolation.worktree
    issues: list[str] = []
    try:
        info = os.lstat(worktree)
    except FileNotFoundError:
        info = None
    except OSError as exc:
        return WorktreeRemoval(f"Dobby did not remove {worktree}: {exc}", branch_kept=True)
    if info is not None:
        if not stat.S_ISDIR(info.st_mode):
            return WorktreeRemoval(f"Dobby did not remove {worktree}: it is no longer a directory.", branch_kept=True)
        if expected_identity is not None and (info.st_dev, info.st_ino) != expected_identity:
            return WorktreeRemoval(
                f"Dobby did not remove {worktree}: it is not the worktree Dobby created.", branch_kept=True
            )
        issues.extend(
            _git_step(
                isolation, f"remove the worktree {worktree}", timeout, "worktree", "remove", "--force", "--", str(worktree)
            )
        )
    branch_issues = _git_step(
        isolation,
        f"delete the branch {isolation.branch}",
        GIT_COMMAND_TIMEOUT_SECONDS,
        "update-ref",
        "-d",
        _branch_ref(isolation),
        isolation.start_commit,
    )
    issues.extend(branch_issues)
    return WorktreeRemoval(" ".join(issues) if issues else None, branch_kept=bool(branch_issues))


def _git_step(isolation: WorktreeIsolation, action: str, timeout: float, *args: str) -> list[str]:
    try:
        completed = subprocess.run(
            git_argv(isolation.caller_root, *args),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [f"Dobby could not {action}: git timed out."]
    if completed.returncode != 0:
        return [f"Dobby could not {action}: {completed.stderr.strip()}"]
    return []


def isolation_details(
    spec: ResolvedInvocation, *, worktree_kept: bool, branch_kept: bool
) -> IsolationDetails | None:
    """The response's ``isolation``: None for a run that is not isolated, null for what Dobby removed."""
    isolation = spec.isolation
    if isolation is None:
        return None
    return IsolationDetails(
        worktree_path=str(isolation.worktree) if worktree_kept else None,
        branch=isolation.branch if branch_kept else None,
        start_commit=isolation.start_commit,
    )


def current_isolation_details(spec: ResolvedInvocation) -> IsolationDetails | None:
    """``isolation_details`` as the disk stands: the worktree and its branch are reported while the worktree exists."""
    isolation = spec.isolation
    if isolation is None:
        return None
    kept = os.path.lexists(isolation.worktree)
    return isolation_details(spec, worktree_kept=kept, branch_kept=kept)


def removal_isolation_details(spec: ResolvedInvocation, removal: WorktreeRemoval) -> IsolationDetails | None:
    """``isolation_details`` after ``remove_worktree`` ran: what stayed is reported, and only that.

    A worktree can be gone while its branch could not be deleted (the branch
    moved, or git timed out), and the caller then needs the branch and
    not a path that no longer exists. A worktree that stayed is on its
    branch, so it brings the branch name with it.
    """
    isolation = spec.isolation
    if isolation is None:
        return None
    worktree_kept = os.path.lexists(isolation.worktree)
    return isolation_details(spec, worktree_kept=worktree_kept, branch_kept=worktree_kept or removal.branch_kept)


def isolation_overlap(spec: ResolvedInvocation, roots: Iterable[Path]) -> str | None:
    """Why the worker could still write the caller's checkout through one of ``roots``, or None.

    ``roots`` are every root the worker can write but the scratch root. The
    worktree itself lies inside the checkout and is the one root allowed to.
    """
    isolation = spec.isolation
    if isolation is None:
        return None
    caller = isolation.caller_root
    for root in roots:
        if root == spec.repo_root:
            continue
        if is_within(root, caller) or is_within(caller, root):
            return (
                f"Isolation cannot keep the worker out of {caller}: its writable root {root} overlaps it. Move the "
                "checkout out of a temp folder, use an extra root outside the repository, remove that "
                "[sandbox_workspace_write] writable_roots entry, or build without isolation."
            )
    return None


def review_next_step(isolation: WorktreeIsolation) -> str:
    """The ``next_steps`` entry of an isolated build that left changes in its worktree."""
    worktree = isolation.worktree
    quoted = shlex.quote(str(worktree))
    return (
        f"Review and commit the changes in {worktree} (git -C {quoted} add -A && git -C {quoted} commit), "
        f"merge branch {isolation.branch}, then remove the worktree and branch with "
        f"`git worktree remove --force {quoted}` and `git update-ref -d refs/heads/{isolation.branch}` "
        "(not `git branch -D`, which rewrites .git/config and fails concurrent Dobby runs)."
    )


def unverified_warning(isolation: WorktreeIsolation) -> str:
    """Why Dobby kept a worktree it could not check for changes."""
    return (
        f"Dobby kept the worktree {isolation.worktree} and branch {isolation.branch}: the post-run snapshot "
        "timed out, so it could not tell whether the run changed anything there. Review it, then remove both "
        f"with `git worktree remove --force {shlex.quote(str(isolation.worktree))}` and "
        f"`git update-ref -d refs/heads/{isolation.branch}`."
    )
