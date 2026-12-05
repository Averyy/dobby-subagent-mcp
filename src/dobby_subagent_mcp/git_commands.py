"""Every git command Dobby itself runs, and the git metadata a worker must not write.

Dobby runs git outside any sandbox, against repositories a mutating worker
could write to. Configuration planted in a repository (``core.fsmonitor``, a
hook) would otherwise run code with Dobby's own privileges during the post-run
``git status``, so each command turns both off. ``--no-optional-locks`` keeps
these read-only commands from taking ``index.lock``: a snapshot killed on
cancellation or timeout would otherwise leave a stale lock in the user's
repository.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

from dobby_subagent_mcp.errors import RunnerError


HARDENED_GIT_OPTIONS = (
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
)
GIT_COMMAND_TIMEOUT_SECONDS = 30.0


def git_argv(repo: Path, *args: str) -> list[str]:
    """argv for ``git -C <repo> <args>`` with Dobby's hardening options."""
    return ["git", *HARDENED_GIT_OPTIONS, "-C", str(repo), *args]


def git_metadata_paths(root: Path) -> tuple[Path, ...] | None:
    """The git metadata that controls ``root``'s repository, or None outside a worktree.

    Returns ``<root>/.git`` (whether or not it exists: creating it would
    redirect any git command run in ``root``), the git directory, and the
    common git directory. A linked worktree keeps the last two outside the
    worktree, which is why they are asked of git rather than assumed.
    """
    try:
        result = subprocess.run(
            git_argv(
                root,
                "rev-parse",
                "--path-format=absolute",
                "--is-inside-work-tree",
                "--git-dir",
                "--git-common-dir",
            ),
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(f"Timed out locating the git metadata of {root}") from exc
    lines = result.stdout.splitlines()
    if result.returncode != 0 or lines[:1] != ["true"]:
        return None
    if len(lines) != 3:
        raise RunnerError(f"Unexpected `git rev-parse` output for {root}: {result.stdout!r}")
    paths = [root / ".git", *(Path(line).resolve() for line in lines[1:])]
    return tuple(dict.fromkeys(paths))
