"""Every git command Dobby itself runs, and the git metadata a worker must not write.

Dobby runs git outside any sandbox, against repositories a mutating worker
could write to. Configuration planted in a repository (``core.fsmonitor``, a
hook) would otherwise run code with Dobby's own privileges during the post-run
``git status``, so each command turns both off. ``--no-optional-locks`` keeps
these read-only commands from taking ``index.lock``: a snapshot killed on
cancellation or timeout would otherwise leave a stale lock in the user's
repository.

The one exception is ``git_config_lookup_argv``, for the ``rev-parse`` and
``config`` reads that find where the user's own git runs hooks and which
config files it reads (``git_code_paths``): it leaves ``core.hooksPath``
alone, since neither command runs a hook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import stat
import subprocess

from dobby_subagent_mcp.errors import RunnerError


HARDENED_GIT_OPTIONS = (
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
)
# HARDENED_GIT_OPTIONS without the core.hooksPath override, which would hide
# the hooks directory the user's own git commands use. See
# git_config_lookup_argv.
CONFIG_LOOKUP_GIT_OPTIONS = ("--no-optional-locks", "-c", "core.fsmonitor=false")
GIT_COMMAND_TIMEOUT_SECONDS = 30.0
# Include targets git does not read now (an includeIf whose condition does
# not hold) are read for includes of their own, to git's own depth limit
# (MAX_INCLUDE_DEPTH in git's config.c) and at most this many files.
GIT_INCLUDE_MAX_DEPTH = 10
GIT_UNREAD_INCLUDE_MAX_FILES = 32
# Config keys naming a directory git runs code from: the hooks directory, and
# the template directory `git init` and `git clone` copy hooks and config from
# into a new repository, whose post-checkout hook a clone runs at once.
_HOOKS_PATH_KEY = b"core.hookspath"
_TEMPLATE_DIR_KEY = b"init.templatedir"
# The origin `git config --show-origin` gives an entry from `-c`,
# GIT_CONFIG_COUNT/GIT_CONFIG_KEY_<n> or GIT_CONFIG_PARAMETERS.
_COMMAND_LINE_ORIGIN = b"command line:"


def git_argv(repo: Path, *args: str) -> list[str]:
    """argv for ``git -C <repo> <args>`` with Dobby's hardening options."""
    return ["git", *HARDENED_GIT_OPTIONS, "-C", str(repo), *args]


def git_config_lookup_argv(repo: Path, *args: str) -> list[str]:
    """argv for a git command that must see the user's own ``core.hooksPath``.

    The one exception to ``git_argv``, for ``git rev-parse`` and
    ``git config`` reads only: neither runs a hook, so only the
    ``core.hooksPath`` override is left out. fsmonitor stays off and no
    optional lock is taken.
    """
    return ["git", *CONFIG_LOOKUP_GIT_OPTIONS, "-C", str(repo), *args]


def git_metadata_paths(root: Path) -> tuple[Path, ...] | None:
    """The git metadata that controls ``root``'s repository, or None outside a worktree.

    Returns ``<root>/.git`` (whether or not it exists: creating it would
    redirect any git command run in ``root``), the git directory, and the
    common git directory. A linked worktree keeps the last two outside the
    worktree, which is why they are asked of git rather than assumed.
    """
    directories = git_directories(root)
    if directories is None:
        return None
    return tuple(dict.fromkeys([root / ".git", *directories]))


def git_directories(root: Path) -> tuple[Path, ...] | None:
    """The git directory and the common git directory of ``root``'s worktree, or None outside one.

    One path when they are the same directory, as they are outside a linked
    worktree. ``--git-path hooks`` would answer from ``core.hooksPath``, which
    ``git_argv`` points at ``/dev/null``, so callers join names themselves.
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
    return tuple(dict.fromkeys(Path(line).resolve() for line in lines[1:]))


def git_code_paths(root: Path) -> tuple[Path, ...] | None:
    """What makes git run code for ``root``'s worktree besides its git directories, or None outside a worktree.

    The hooks directory git uses now, which ``core.hooksPath`` in any config
    scope can move into the worktree, as husky's ``.husky/_`` does (none when
    the effective value is empty: git then finds no hook), and every other
    ``core.hooksPath`` value set below, since a branch switch can bring an
    include that sets one into effect. Then every config file git reads for
    the worktree, every file an ``include.path`` or
    ``includeIf.<condition>.path`` names, whether its condition holds now or
    not, every ``init.templateDir`` value and ``GIT_TEMPLATE_DIR`` (``git
    init`` and ``git clone`` copy hooks and config from it into a new
    repository), and the user's global config files, whether or not they
    exist. A worker that could write one of these could set
    ``core.fsmonitor``, ``core.hooksPath`` or a hook for the user's next git
    command, which runs it outside any sandbox.

    A relative hooks path is relative to the worktree's top level, where git
    runs hooks. A relative template directory is taken as relative to it
    too, though git reads it from wherever ``git init`` runs. ``~`` and
    ``~user`` expand as git expands them.

    Paths are absolute but neither normalised nor resolved: they are spelled
    as git opens them, so ``os.path.realpath`` gives the file git reaches now
    and ``os.path.normpath`` the path as configured. Not covered: a path
    named through ``%(prefix)``, git's install prefix, and the includes and
    settings of a file git does not read now that git cannot parse.
    """
    located = _config_lookup(root, "rev-parse", "--is-inside-work-tree", "--show-toplevel", "--git-path", "hooks")
    lines = located.stdout.split(b"\n")
    if located.returncode != 0 or lines[:1] != [b"true"]:
        return None
    if len(lines) != 4 or lines[3]:
        raise RunnerError(f"Unexpected `git rev-parse` output for {root}: {located.stdout!r}")
    toplevel = Path(os.fsdecode(lines[1]))
    listed = _config_lookup(toplevel, "config", "--list", "--show-origin", "-z")
    if listed.returncode != 0:
        detail = listed.stderr.decode("utf-8", errors="replace").strip()
        raise RunnerError(f"Unable to read the git configuration of {root}: {detail}")
    entries = _config_entries(toplevel, listed)
    walk = _config_files(toplevel, entries)
    paths: list[Path] = []
    hooks_paths = [value for _origin, key, value in entries if key == _HOOKS_PATH_KEY]
    if not hooks_paths or hooks_paths[-1]:
        # Relative to the directory git ran in, which is root.
        paths.append(root / os.fsdecode(lines[2]))
    paths.extend(toplevel / value for value in walk.hooks_paths)
    paths.extend(walk.files)
    template_dirs = list(walk.template_dirs)
    from_environment = os.environ.get("GIT_TEMPLATE_DIR")
    if from_environment:
        # Used as set: git expands no `~` in it, and finds nothing in an empty one.
        template_dirs.append(from_environment)
    paths.extend(toplevel / value for value in template_dirs)
    paths.extend(_global_config_files())
    return tuple(dict.fromkeys(paths))


def git_worktrees(root: Path) -> tuple[Path, ...]:
    """Each worktree of the repository ``root`` is in, but a bare one, as ``git worktree list`` names it.

    The main worktree first, then each linked one, wherever it is: inside
    another (``.worktrees/feat``) or anywhere else. git keeps the list in the
    common git directory, and a relative ``core.hooksPath`` applies in each
    worktree, relative to its own top level. ``root`` must be in a worktree.
    """
    try:
        result = subprocess.run(
            git_argv(root, "worktree", "list", "--porcelain", "-z"),
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(f"Timed out listing the worktrees of {root}") from exc
    fields = result.stdout.split(b"\0")
    if result.returncode != 0 or not fields[0].startswith(b"worktree "):
        detail = result.stderr.decode("utf-8", errors="replace").strip() or repr(result.stdout[:200])
        raise RunnerError(f"Unable to list the worktrees of {root}: {detail}")
    # Each worktree by path, and whether it has a checkout.
    worktrees: dict[Path, bool] = {}
    current = Path()
    for entry in fields:
        if entry.startswith(b"worktree "):
            current = Path(os.fsdecode(entry[len(b"worktree "):]))
            worktrees[current] = True
        elif entry == b"bare":
            worktrees[current] = False
    return tuple(path for path, checked_out in worktrees.items() if checked_out)


def _config_lookup(directory: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    # GIT_CONFIG would make `git config` read that one file in place of the
    # files every other git command reads.
    environment = {name: value for name, value in os.environ.items() if name != "GIT_CONFIG"}
    try:
        return subprocess.run(
            git_config_lookup_argv(directory, *args),
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            env=environment,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(f"Timed out reading the git configuration of {directory}") from exc


def _config_entries(toplevel: Path, result: subprocess.CompletedProcess[bytes]) -> list[tuple[bytes, bytes, bytes]]:
    """``git config ... --show-origin -z`` output as ``(origin, key, value)``; a key set without ``=`` has no value."""
    fields = result.stdout.split(b"\0")
    if fields[-1] or len(fields) % 2 != 1:
        raise RunnerError(f"Unexpected `git config` output in {toplevel}: {result.stdout[:200]!r}")
    entries: list[tuple[bytes, bytes, bytes]] = []
    for index in range(0, len(fields) - 1, 2):
        key, _newline, value = fields[index + 1].partition(b"\n")
        entries.append((fields[index], key, value))
    return entries


def _is_include(key: bytes) -> bool:
    return key == b"include.path" or (key.startswith(b"includeif.") and key.endswith(b".path"))


@dataclass
class _ConfigWalk:
    """What ``_config_files`` found: the config files, and every hooks path and template directory set in them."""

    files: list[Path] = field(default_factory=list)
    # Expanded as git expands them, but neither made absolute nor resolved.
    hooks_paths: list[str] = field(default_factory=list)
    template_dirs: list[str] = field(default_factory=list)


def _config_files(toplevel: Path, entries: list[tuple[bytes, bytes, bytes]]) -> _ConfigWalk:
    """Each file ``entries`` came from, and each file their include directives name, followed to a bound.

    git lists the entries of every file it read, the includes whose
    condition holds among them. A target it did not read, because its
    condition does not hold now or it holds no entry, is read with
    ``git config --file <target> --includes`` for directives of its own, to
    ``GIT_INCLUDE_MAX_DEPTH`` levels and ``GIT_UNREAD_INCLUDE_MAX_FILES``
    files; past either the run is refused. Relative origins are relative to
    the worktree's top level, where git ran. A target that is missing or not
    a regular file is never opened. An include set with ``-c``,
    ``GIT_CONFIG_COUNT`` or ``GIT_CONFIG_PARAMETERS`` names a file only by an
    absolute path: git refuses a relative one there. Every
    ``core.hooksPath`` and ``init.templateDir`` value along the way is kept
    as well, whichever file or variable set it.
    """
    walk = _ConfigWalk()
    read: set[str] = set()
    pending: list[tuple[Path, int]] = []

    def collect(listed: list[tuple[bytes, bytes, bytes]], depth: int) -> None:
        for origin, key, value in listed:
            source: Path | None = None
            if origin.startswith(b"file:"):
                source = toplevel / os.fsdecode(origin[len(b"file:"):])
                read.add(os.path.normpath(source))
                walk.files.append(source)
            elif origin != _COMMAND_LINE_ORIGIN:
                # Standard input or a blob: no file a worker could edit.
                continue
            expanded = _expanded_path(value)
            if key == _HOOKS_PATH_KEY and expanded is not None:
                walk.hooks_paths.append(expanded)
            if key == _TEMPLATE_DIR_KEY and expanded is not None:
                walk.template_dirs.append(expanded)
            target = _include_target(source, expanded) if _is_include(key) else None
            if target is not None:
                walk.files.append(target)
                pending.append((target, depth + 1))

    collect(entries, 0)
    unread_budget = GIT_UNREAD_INCLUDE_MAX_FILES
    while pending:
        target, depth = pending.pop(0)
        normalised = os.path.normpath(target)
        if normalised in read:
            continue
        read.add(normalised)
        if not _is_regular_file(target):
            continue
        if depth > GIT_INCLUDE_MAX_DEPTH or unread_budget == 0:
            raise RunnerError(
                f"The git configuration of {toplevel} names more included files, or nests them deeper, than "
                f"Dobby follows ({GIT_UNREAD_INCLUDE_MAX_FILES} files, {GIT_INCLUDE_MAX_DEPTH} levels), so it "
                "cannot keep a worker out of all of them."
            )
        unread_budget -= 1
        nested = _config_lookup(toplevel, "config", "--file", str(target), "--includes", "--list", "--show-origin", "-z")
        if nested.returncode == 0:
            collect(_config_entries(toplevel, nested), depth)
    walk.files = list(dict.fromkeys(walk.files))
    return walk


def _expanded_path(value: bytes) -> str | None:
    """A path value as git expands it, or None when git could not, or it names git's install prefix.

    ``~`` and ``~user`` expand as git's ``interpolate_path`` expands them.
    An empty value, a user that cannot be expanded and ``%(prefix)`` are
    left out.
    """
    text = os.fsdecode(value)
    if not text or text.startswith("%(prefix)/"):
        return None
    if text.startswith("~"):
        text = os.path.expanduser(text)
        if text.startswith("~"):
            return None
    return text


def _include_target(source: Path | None, expanded: str | None) -> Path | None:
    """The file an include directive names (``_expanded_path`` of its value), as git opens it, or None.

    A relative path is relative to the directory of ``source``, the file
    holding the directive. With no ``source``, from the command line or the
    environment, only an absolute path names a file.
    """
    if expanded is None:
        return None
    if source is None:
        return Path(expanded) if os.path.isabs(expanded) else None
    return source.parent / expanded


def _is_regular_file(path: Path) -> bool:
    """Whether ``path`` leads to a regular file, by ``stat`` alone: a FIFO is never opened."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def _global_config_files() -> list[Path]:
    """Where git looks for the user's global config: ``GIT_CONFIG_GLOBAL``, the XDG file and ``~/.gitconfig``.

    Each whether or not it exists, since a worker that could create one
    would add to every repository's config.
    """
    home = os.environ.get("HOME")
    xdg = os.environ.get("XDG_CONFIG_HOME") or (os.path.join(home, ".config") if home else "")
    files = [
        os.environ.get("GIT_CONFIG_GLOBAL") or "",
        os.path.join(xdg, "git", "config") if xdg else "",
        os.path.join(home, ".gitconfig") if home else "",
    ]
    return [Path(path) for path in files if os.path.isabs(path)]


_COMMIT_ID_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def resolve_commit(repo: Path, rev: str, *, timeout: float = GIT_COMMAND_TIMEOUT_SECONDS) -> str | None:
    """The full commit id ``rev`` names in ``repo``, or None; ``rev`` reaches git only after --end-of-options."""
    completed = subprocess.run(
        git_argv(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{rev}^{{commit}}"),
        capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout, check=False,
    )
    oid = completed.stdout.strip()
    if completed.returncode != 0 or _COMMIT_ID_RE.fullmatch(oid) is None:
        return None
    return oid
