"""The repository around a run: snapshots before and after, and the diffs between them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from pydantic import ValidationError

from dobby_subagent_mcp.backends.codex.diagnostics import _first_meaningful_output_line
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import read_regular_file
from dobby_subagent_mcp.git_commands import GIT_COMMAND_TIMEOUT_SECONDS, git_argv, git_directories
from dobby_subagent_mcp.models import MUTATING_TOOLS, READ_ONLY_TOOLS, FileDiff, RepoSnapshot, ToolName, WorkerResult
from dobby_subagent_mcp.paths import public_file_label
from dobby_subagent_mcp.process import _communicate_with_deadline, _create_process_with_deadline
from dobby_subagent_mcp.protected_paths import git_paths, is_within, resolved_target, within_any


# What a worker could edit to make git, Codex, Claude Code or Gemini CLI run
# code outside any sandbox, compared before and after every run: these in the
# repository and each writable root, PROTECTED_GIT_ENTRIES in each of their
# git directories, and other worktrees' `.git`, git's hooks directories,
# config files and template directories, and symlink targets where a root
# holds them (see _protected_paths). Not `.dobby`: Dobby
# writes the run's own records there while it runs, so keeping workers out of
# it is left to the sandbox.
PROTECTED_ROOT_ENTRIES = (".codex", ".agents", ".claude", ".gemini", ".mcp.json")
PROTECTED_GIT_ENTRIES = ("hooks", "config", "config.worktree", "info")
# Entries recorded per protected path. A walk stops there and is reported
# incomplete, so a planted tree of millions of entries cannot stall a snapshot.
PROTECTED_TREE_MAX_ENTRIES = 10_000
# Written in normal use, never read as configuration, so never compared.
# Claude Code keeps its own worktrees (each a whole checkout another session
# may be editing), subagent memory, its scheduler lock and an empty folder
# its sandbox makes for every command in `.claude`; git rewrites `info/refs`
# on every repack, `git gc --auto` included. On Linux that sandbox leaves an
# empty folder in `info`, and empty files that `_is_placeholder` covers.
_UNCOMPARED_CHILDREN = {".claude": frozenset({"worktrees", "agent-memory", "scheduled_tasks.lock", ".cc-writes"})}
_UNCOMPARED_GIT_CHILDREN = {"info": frozenset({"refs", ".claude-sandbox-noreplace"})}
# Finder writes one into any folder it shows.
_FINDER_METADATA = ".DS_Store"
# A directory is listed through a descriptor that followed no link and
# waited on no FIFO, and leaks into no process started meanwhile.
_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_MISSING_PATH_FINGERPRINT = "<missing>"
_FILE_DIFF_MAX_BYTES = 2 * 1024 * 1024  # per-file content cap for diff capture
# One budget for all of a run's ``git show`` calls together; each is also
# bounded by GIT_COMMAND_TIMEOUT_SECONDS.
_FILE_DIFF_CAPTURE_BUDGET_SECONDS = 60.0
_FILE_DIFF_BINARY_SCAN_BYTES = 8192
# Hashing a file never follows a link, waits on a FIFO, or leaks the
# descriptor into a process started meanwhile.
_FINGERPRINT_OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def _worktree_attributes_ignored(repo_root: Path) -> dict[str, str]:
    """An environment for git that reads no `.gitattributes` from the worktree or index.

    A worker can write `.gitattributes`, and with it make `git status` run
    a clean filter on files it chooses: one defined in config the worker can
    also write (a repository whose config includes a file in the worktree),
    or one the user installed. ``GIT_ATTR_SOURCE`` names the empty tree for
    the repository's hash, so no attribute applies. Git before 2.40 ignores
    the variable. Content fingerprints absorb any file this reports as
    changed when an attribute would have said it was not.
    """
    env = dict(os.environ)
    try:
        empty_tree = subprocess.run(
            git_argv(repo_root, "hash-object", "-t", "tree", "--stdin"),
            input=b"",
            capture_output=True,
            check=False,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        # Never fall back to a status that would read the worktree's attributes.
        raise RunnerError(f"Timed out preparing git status for {repo_root}") from exc
    object_id = empty_tree.stdout.decode("ascii", errors="replace").strip()
    if empty_tree.returncode != 0 or not object_id:
        stderr = empty_tree.stderr.decode("utf-8", errors="replace").strip()
        raise RunnerError(f"Unable to prepare git status for {repo_root}: {stderr}")
    env["GIT_ATTR_SOURCE"] = object_id
    return env


def _git_status(repo_root: Path) -> list[str]:
    result = subprocess.run(
        # A submodule's worktree is never scanned: that runs git inside it,
        # under a git directory its worktree's `.git` file names, which a
        # worker can rewrite to one whose config runs a clean filter. A
        # submodule whose commit moved is still reported.
        git_argv(repo_root, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=dirty"),
        capture_output=True,
        text=False,
        check=False,
        env=_worktree_attributes_ignored(repo_root),
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RunnerError(f"Unable to capture git status for {repo_root}: {stderr}")

    files: list[str] = []
    entries = result.stdout.split(b"\0")
    index = 0
    while index < len(entries):
        entry = entries[index]
        if not entry:
            index += 1
            continue
        if len(entry) < 4:
            raise RunnerError(f"Unexpected git status entry for {repo_root}: {entry!r}")

        status_code = entry[:2].decode("ascii", errors="replace")
        path = entry[3:].decode("utf-8", errors="surrogateescape")

        is_rename = any(code in {"R", "C"} for code in status_code)
        # Skip ignored entries (``!!``): build artifacts and caches (.venv,
        # dist, __pycache__, .pytest_cache, ...). Snapshotting them made
        # mutating runs content-hash entire ignored trees twice per run and
        # let artifact churn leak into files_changed / file_diffs. ``git
        # status`` above no longer requests ``--ignored`` so this normally
        # never fires; it stays as a guard against inherited config that
        # re-enables ignored reporting.
        if status_code != "!!":
            files.append(path)
        index += 2 if is_rename else 1
    return files


def _git_head(repo_root: Path) -> str | None:
    result = subprocess.run(
        git_argv(repo_root, "rev-parse", "--verify", "HEAD"),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    head = result.stdout.strip()
    return head or None


def _special_file_fingerprint(metadata: os.stat_result) -> str:
    """A FIFO, socket or device, by its type and metadata: opening one can block or act."""
    digest = hashlib.sha256()
    digest.update(b"special\0")
    digest.update(
        f"{stat.S_IFMT(metadata.st_mode)}:{metadata.st_mode}:{metadata.st_ino}:{metadata.st_rdev}:"
        f"{metadata.st_size}:{metadata.st_mtime_ns}".encode("ascii")
    )
    return digest.hexdigest()


def _file_fingerprint(path: Path, metadata: os.stat_result) -> str:
    """The SHA-256 of a regular file's contents; anything else by type and metadata, never opened.

    ``metadata`` is the path's ``lstat``. A worker can leave a FIFO where a
    tracked file was, and reading one waits for a writer that never comes,
    hanging every later snapshot until its deadline. The file is opened
    without following a link or waiting on a FIFO, so one swapped in after
    the ``lstat`` is not read either.
    """
    if not stat.S_ISREG(metadata.st_mode):
        return _special_file_fingerprint(metadata)
    fd = os.open(path, _FINGERPRINT_OPEN_FLAGS)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            return _special_file_fingerprint(opened)
        digest = hashlib.sha256()
        with open(fd, "rb", closefd=False) as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _path_fingerprint(path: Path) -> str:
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode):
        digest = hashlib.sha256()
        digest.update(b"symlink\0")
        digest.update(os.readlink(path).encode("utf-8", errors="surrogateescape"))
        return digest.hexdigest()
    if stat.S_ISDIR(metadata.st_mode):
        digest = hashlib.sha256()
        digest.update(b"dir\0")
        for child in sorted(path.rglob("*")):
            relative = child.relative_to(path)
            digest.update(str(relative).encode("utf-8", errors="surrogateescape"))
            digest.update(b"\0")
            try:
                child_metadata = child.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(child_metadata.st_mode):
                digest.update(b"L\0")
                digest.update(os.readlink(child).encode("utf-8", errors="surrogateescape"))
            elif stat.S_ISDIR(child_metadata.st_mode):
                digest.update(b"D\0")
            else:
                digest.update(b"F\0")
                digest.update(_file_fingerprint(child, child_metadata).encode("ascii"))
        return digest.hexdigest()
    return _file_fingerprint(path, metadata)


def _git_submodule_paths(repo_root: Path) -> list[str]:
    """The submodules the index records (gitlinks, mode 160000), read from the index alone."""
    try:
        result = subprocess.run(
            git_argv(repo_root, "ls-files", "--stage", "-z"),
            capture_output=True,
            check=False,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(f"Timed out listing the submodules of {repo_root}") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RunnerError(f"Unable to list the submodules of {repo_root}: {stderr}")
    paths: list[str] = []
    for entry in result.stdout.split(b"\0"):
        metadata, _tab, path = entry.partition(b"\t")
        if metadata.startswith(b"160000 ") and path:
            paths.append(path.decode("utf-8", errors="surrogateescape"))
    return paths


def _entry_metadata(info: os.stat_result) -> str:
    """One entry's type, permissions, owner and inode; for anything but a directory also its size and times.

    The ctime is set by the kernel on every write, chmod, link or rename, and
    no system call sets it back, so an edit that restores a file's size and
    mtime still shows. A directory's own size and times only restate which
    entries it holds, and those are recorded one by one.
    """
    identity = f"{info.st_mode}:{info.st_uid}:{info.st_gid}:{info.st_ino}"
    if stat.S_ISDIR(info.st_mode):
        return identity
    return f"{identity}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def _directory_entries(
    directory: Path, expected: os.stat_result, limit: int | None
) -> tuple[list[tuple[str, os.stat_result | None]], bool] | None:
    """The sorted ``(name, lstat)`` of at most ``limit`` entries of ``directory``, and whether more were left.

    None when the directory cannot be listed, or is no longer the one
    ``expected`` describes (replaced, or swapped for a link, since it was
    seen). It is opened without following a link or waiting on a FIFO, and
    each entry is looked up relative to that descriptor, never followed. An
    entry removed meanwhile has no lstat.
    """
    try:
        fd = os.open(directory, _DIRECTORY_OPEN_FLAGS)
    except OSError:
        return None
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
            return None
        names: list[str] = []
        truncated = False
        with os.scandir(fd) as listing:
            for entry in listing:
                if limit is not None and len(names) >= limit:
                    truncated = True
                    break
                names.append(entry.name)
        entries: list[tuple[str, os.stat_result | None]] = []
        for name in sorted(names):
            try:
                entries.append((name, os.stat(name, dir_fd=fd, follow_symlinks=False)))
            except FileNotFoundError:
                entries.append((name, None))
        return entries, truncated
    except OSError:
        return None
    finally:
        os.close(fd)


def _is_placeholder(info: os.stat_result) -> bool:
    """An empty file, as Claude Code's Linux sandbox makes, with no second name it could be filled by later."""
    return stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1


def _tree_metadata(
    path: Path,
    *,
    skip: Callable[[str, os.stat_result | None], bool] | None = None,
    max_entries: int | None = None,
    descend: bool = True,
) -> tuple[str, bool]:
    """``(fingerprint, complete)`` of ``path`` and everything under it, by metadata alone.

    Nothing is read, nothing is followed, and no git runs. A missing path has
    its own fingerprint. ``skip`` takes an entry's path relative to ``path``
    (``.`` for ``path`` itself, which then counts as missing) with its
    metadata, and leaves it out, with everything under it; a directory that
    then holds nothing counts as missing, as it configures nothing. The walk
    lists at most ``max_entries`` entries below ``path``, skipped ones
    included, in a fixed order, and past that stops and is incomplete; with
    ``descend`` False only ``path`` itself is recorded.
    """
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return _MISSING_PATH_FINGERPRINT, True
    if skip is not None and skip(".", info):
        return _MISSING_PATH_FINGERPRINT, True
    digest = hashlib.sha256(b"tree-metadata\0")

    def add(relative: str, entry: os.stat_result | None) -> None:
        digest.update(relative.encode("utf-8", errors="surrogateescape") + b"\0")
        # Removed while the tree was walked: that alone is a change.
        digest.update((b"gone" if entry is None else _entry_metadata(entry).encode("ascii")) + b"\0")

    add(".", info)
    remaining = max_entries
    compared = 0
    pending = [("", info)] if descend and stat.S_ISDIR(info.st_mode) else []
    while pending:
        relative, expected = pending.pop()
        listed = _directory_entries(path / relative, expected, remaining)
        if listed is None:
            digest.update(relative.encode("utf-8", errors="surrogateescape") + b"\0unlistable\0")
            continue
        entries, truncated = listed
        if remaining is not None:
            remaining -= len(entries)
        subdirectories: list[tuple[str, os.stat_result]] = []
        for name, entry in entries:
            child = f"{relative}/{name}" if relative else name
            if skip is not None and skip(child, entry):
                continue
            add(child, entry)
            compared += 1
            if entry is None:
                continue
            if stat.S_ISDIR(entry.st_mode):
                subdirectories.append((child, entry))
        if truncated:
            digest.update(b"\0truncated\0")
            return digest.hexdigest(), False
        if skip is not None and not compared:
            return _MISSING_PATH_FINGERPRINT, True
        # Popped in name order, each directory's tree before the next's.
        pending.extend(reversed(subdirectories))
    return digest.hexdigest(), True


def _tree_metadata_fingerprint(path: Path) -> str:
    """A submodule's worktree compared by each entry's name and metadata (``_entry_metadata``), never its content.

    Nothing inside is opened or followed, and no git runs there.
    """
    return _tree_metadata(path)[0]


@dataclass(frozen=True)
class _ProtectedPath:
    path: Path
    # What is never compared, for ``_tree_metadata``.
    skip: Callable[[str, os.stat_result | None], bool]
    # False to record the path alone, never what is under it.
    descend: bool = True


def _uncompared(
    children: frozenset[str] = frozenset(), *, placeholders: bool = False
) -> Callable[[str, os.stat_result | None], bool]:
    """Finder's ``.DS_Store`` at any depth, ``children`` directly under the protected path, and sandbox placeholders.

    Claude Code's Linux sandbox keeps those in the repository while a command
    runs, another session's command included, and an empty ``config.worktree``
    in each git directory for good. One in place of the protected path itself
    configures nothing. Under it one can (with ``core.sparseCheckout`` on, an
    empty ``info/sparse-checkout`` empties the checkout), so there they are
    left out only with ``placeholders``.
    """

    def skip(relative: str, entry: os.stat_result | None) -> bool:
        if relative in children or relative.rpartition("/")[2] == _FINDER_METADATA:
            return True
        return (placeholders or relative == ".") and entry is not None and _is_placeholder(entry)

    return skip


def _protected_paths(
    repo_root: Path, roots: Sequence[Path], temp_roots: Sequence[Path] = ()
) -> dict[str, _ProtectedPath]:
    """Everything a worker could edit to make git, Codex, Claude Code or Gemini CLI run code, by label.

    For the repository and each other root: its ``.git`` entry (only the
    entry: a repository's own git directory changes in normal use), the
    ``PROTECTED_ROOT_ENTRIES``, and, when it is in a git worktree, the
    ``PROTECTED_GIT_ENTRIES`` of its git directory and common git directory,
    which a linked worktree keeps outside it. Then, outside those, the
    ``.git`` entry of every other worktree of the repositories a root
    holds, and git's hooks directories, config files and template
    directories (``protected_paths.git_paths``), where a root or one of
    ``temp_roots`` reaches them (one that holds a whole root is left to the
    launch, which refuses it), and where any of these leads through a
    symlink inside one, compared there too. On a case-insensitive volume the
    lstat of ``.claude`` finds a ``.CLAUDE`` too. A label is the path
    relative to the repository root, or the absolute path outside it.
    """
    all_roots = list(dict.fromkeys([repo_root, *roots]))
    write_roots = [*all_roots, *temp_roots]
    protected: dict[Path, _ProtectedPath] = {}
    for root in all_roots:
        protected.setdefault(root / ".git", _ProtectedPath(root / ".git", _uncompared(), descend=False))
        for name in PROTECTED_ROOT_ENTRIES:
            skip = _uncompared(_UNCOMPARED_CHILDREN.get(name, frozenset()), placeholders=name == ".claude")
            protected.setdefault(root / name, _ProtectedPath(root / name, skip))
        for git_dir in git_directories(root) or ():
            for name in PROTECTED_GIT_ENTRIES:
                skip = _uncompared(_UNCOMPARED_GIT_CHILDREN.get(name, frozenset()))
                protected.setdefault(git_dir / name, _ProtectedPath(git_dir / name, skip))
    walked = [path for path, entry in protected.items() if entry.descend]
    found = git_paths(all_roots, write_roots)
    for path in found.worktree_entries:
        if not within_any(path, walked):
            protected.setdefault(path, _ProtectedPath(path, _uncompared(), descend=False))
    for path in found.code:
        if not within_any(path, walked) and not any(is_within(root, path) for root in write_roots):
            protected.setdefault(path, _ProtectedPath(path, _uncompared()))
    walked = [path for path, entry in protected.items() if entry.descend]
    for path, entry in list(protected.items()):
        target = resolved_target(path, write_roots)
        if target is not None and not within_any(target, walked):
            protected.setdefault(target, replace(entry, path=target))
    return {public_file_label(path, repo_root): entry for path, entry in protected.items()}


def _protected_path_fingerprints(
    repo_root: Path, roots: Sequence[Path], temp_roots: Sequence[Path] = ()
) -> tuple[dict[str, str], list[str]]:
    """``(fingerprint by label, labels whose walk stopped at its bound)`` for ``_protected_paths``."""
    fingerprints: dict[str, str] = {}
    incomplete: list[str] = []
    for label, protected in _protected_paths(repo_root, roots, temp_roots).items():
        fingerprint, complete = _tree_metadata(
            protected.path,
            skip=protected.skip,
            max_entries=PROTECTED_TREE_MAX_ENTRIES,
            descend=protected.descend,
        )
        fingerprints[label] = fingerprint
        if not complete:
            incomplete.append(label)
    return fingerprints, incomplete


def _repo_path_fingerprint(repo_root: Path, path: str) -> str | None:
    candidate = repo_root / path
    if candidate.exists() or candidate.is_symlink():
        return _path_fingerprint(candidate)
    return _MISSING_PATH_FINGERPRINT


def _repo_path_metadata_fingerprint(repo_root: Path, path: str) -> str | None:
    candidate = repo_root / path
    if not (candidate.exists() or candidate.is_symlink()):
        return _MISSING_PATH_FINGERPRINT

    stat_result = candidate.lstat()
    if candidate.is_symlink():
        kind = "symlink"
        target = os.readlink(candidate)
    elif candidate.is_dir():
        kind = "dir"
        target = ""
    elif candidate.is_file():
        kind = "file"
        target = ""
    else:
        kind = "other"
        target = ""

    # Opaque: only ever compared with another fingerprint built here.
    return json.dumps(
        {
            "kind": kind,
            "size": stat_result.st_size,
            "mtime_ns": stat_result.st_mtime_ns,
            "mode": stat_result.st_mode,
            "target": target,
        }
    )


def _path_is_within_repo(path: str, repo_root: Path) -> bool:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
    else:
        resolved = (repo_root / candidate).resolve(strict=False)
    try:
        resolved.relative_to(repo_root)
    except ValueError:
        return False
    return True


def _snapshot_uses_metadata(tool: ToolName) -> bool:
    return tool in READ_ONLY_TOOLS


def _build_repo_snapshot(
    repo_root: Path,
    *,
    include_head: bool,
    use_metadata_fingerprints: bool,
    protected_roots: Sequence[Path] = (),
    temp_roots: Sequence[Path] = (),
) -> RepoSnapshot:
    """The repository's state, with the protected paths of it and of each of ``protected_roots``.

    Inside ``temp_roots``, other directories the worker can write, only git's
    code paths are compared.
    """
    protected_paths, incomplete_protected_paths = _protected_path_fingerprints(repo_root, protected_roots, temp_roots)
    status = _git_status(repo_root)
    # `git status` never looks inside a submodule (see `_git_status`), so
    # every submodule is a candidate and is compared by the metadata of
    # everything under it, which runs no git there.
    submodules = _git_submodule_paths(repo_root)
    dirty_files = [
        public_file_label(repo_root / path, repo_root)
        for path in [*status, *(path for path in submodules if path not in status)]
        if not _is_wrapper_managed(path)
    ]
    fingerprint_fn = _repo_path_metadata_fingerprint if use_metadata_fingerprints else _repo_path_fingerprint
    submodule_labels = {public_file_label(repo_root / path, repo_root) for path in submodules}
    path_fingerprints = {
        path: _tree_metadata_fingerprint(repo_root / path) if path in submodule_labels else fingerprint_fn(repo_root, path)
        for path in dirty_files
    }
    return RepoSnapshot(
        head_commit=_git_head(repo_root) if include_head else None,
        dirty_files=dirty_files,
        path_fingerprints=path_fingerprints,
        protected_paths=protected_paths,
        incomplete_protected_paths=incomplete_protected_paths,
    )


async def _capture_repo_snapshot_with_deadline(
    repo_root: Path,
    deadline: float,
    *,
    include_head: bool,
    use_metadata_fingerprints: bool,
    protected_roots: Sequence[Path] = (),
    temp_roots: Sequence[Path] = (),
) -> RepoSnapshot:
    """``_build_repo_snapshot`` in the helper process, killed with its git commands at ``deadline``."""
    # Isolated mode (-I), started outside the repository: with -m, Python
    # otherwise puts its working directory first on sys.path, so a module a
    # worker wrote into the repository (a `pydantic.py`, a `json.py`) would
    # be imported and run here, outside any sandbox. -I also ignores
    # PYTHON* variables and the user site directory.
    argv = [
        sys.executable,
        "-I",
        "-m",
        "dobby_subagent_mcp.snapshot_worker",
        "--repo-root",
        str(repo_root),
    ]
    if include_head:
        argv.append("--include-head")
    if use_metadata_fingerprints:
        argv.append("--use-metadata-fingerprints")
    for root in protected_roots:
        argv.extend(["--protected-root", str(root)])
    for root in temp_roots:
        argv.extend(["--temp-root", str(root)])

    process = await _create_process_with_deadline(
        argv,
        Path(os.sep),
        os.environ.copy(),
        deadline,
        # Its own session, so a timeout or cancel also kills the git commands
        # the worker runs: SIGTERM ends the Python worker at once, and an
        # in-flight ``git status`` would otherwise run on, reparented.
        start_new_session=True,
    )
    stdout_bytes, stderr_bytes = await _communicate_with_deadline(process, deadline, kill_process_group=True)

    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if process.returncode != 0:
        detail = _first_meaningful_output_line(stderr_text) or _first_meaningful_output_line(stdout_text) or (
            f"Snapshot helper exited with status {process.returncode}"
        )
        raise RunnerError(f"Unable to capture repo snapshot for {repo_root}: {detail}")
    try:
        payload = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise RunnerError(f"Snapshot helper returned invalid JSON for {repo_root}") from exc
    try:
        return RepoSnapshot.model_validate(payload)
    except ValidationError as exc:
        raise RunnerError(f"Snapshot helper returned an invalid repo snapshot for {repo_root}") from exc


def _is_wrapper_managed(path: str) -> bool:
    if path.startswith(".dobby/"):
        return True
    return False


def _changed_status_files(before: RepoSnapshot, after: RepoSnapshot) -> list[str]:
    changed: list[str] = []
    for path in [*after.dirty_files, *before.dirty_files]:
        if path in changed:
            continue
        if before.path_fingerprints.get(path) != after.path_fingerprints.get(path):
            changed.append(path)
    return changed


def _changed_protected_paths(before: RepoSnapshot, after: RepoSnapshot) -> list[str]:
    """Protected paths whose fingerprint differs, or that only one snapshot has.

    A path only one side has means the git directories moved: a worktree's
    ``.git`` file or ``commondir`` was rewritten, or a root became or stopped
    being a repository.
    """
    labels = dict.fromkeys([*before.protected_paths, *after.protected_paths])
    return [label for label in labels if before.protected_paths.get(label) != after.protected_paths.get(label)]


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:_FILE_DIFF_BINARY_SCAN_BYTES]


def _capture_pre_run_contents(repo_root: Path, dirty_files: list[str]) -> dict[str, str | None]:
    """Read pre-run contents of files that were already dirty at baseline.

    Files that were dirty before the run started lose their pre-run state once
    codex modifies them again, so we read them off disk before launching the
    worker. Files clean at baseline keep `git show HEAD:path` as their oldText
    source. Stores ``None`` for files we cannot represent as text (binary,
    over the size cap, or unreadable).
    """
    captured: dict[str, str | None] = {}
    for relative_path in dirty_files:
        if relative_path.startswith("/"):
            # Absolute paths land here when the dirty file is outside repo_root
            # (extra writable roots). We don't capture those for diffs — the
            # worker is expected to keep mutations inside the repo.
            continue
        read = read_regular_file(repo_root / relative_path, max_bytes=_FILE_DIFF_MAX_BYTES)
        if read.too_large:
            captured[relative_path] = None
            continue
        if read.data is None:
            # Missing, a symlink, or not a regular file.
            continue
        if _looks_binary(read.data):
            captured[relative_path] = None
            continue
        captured[relative_path] = read.data.decode("utf-8", errors="replace")
    return captured


def _git_show_head_contents(
    repo_root: Path,
    head: str | None,
    relative_path: str,
    *,
    timeout: float = GIT_COMMAND_TIMEOUT_SECONDS,
) -> tuple[str | None, bool]:
    """Return (text, truncated) for the file's contents at the baseline HEAD.

    Returns ``(None, False)`` for paths not tracked at HEAD (new files), and
    ``(None, True)`` when the file is too large or binary at HEAD.
    """
    if head is None:
        return (None, False)
    try:
        result = subprocess.run(
            # No textconv: a driver named in repository config would run here.
            git_argv(repo_root, "show", "--no-textconv", f"{head}:{relative_path}"),
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # Runs in a worker thread that cancellation cannot reach, so it is
        # bounded here. Leave the diff out rather than guess at a baseline.
        return (None, True)
    except (OSError, ValueError):
        return (None, False)
    if result.returncode != 0:
        # Untracked at HEAD (or path resolution failed). Treat as new file.
        return (None, False)
    data = result.stdout
    if len(data) > _FILE_DIFF_MAX_BYTES or _looks_binary(data):
        return (None, True)
    return (data.decode("utf-8", errors="replace"), False)


def _read_post_run_text(repo_root: Path, relative_path: str) -> tuple[str | None, bool]:
    """Return (text, truncated) for the file's contents on disk after the run.

    Returns ``(None, False)`` for files that no longer exist (deleted), and
    ``(None, True)`` for binary files or files over the size cap.
    """
    # The worker could have left anything here: never follow it, wait on it,
    # or read more than the cap.
    read = read_regular_file(repo_root / relative_path, max_bytes=_FILE_DIFF_MAX_BYTES)
    if read.data is None:
        # Deleted, or a symlink, FIFO, directory or oversized file.
        return (None, read.issue is not None)
    if _looks_binary(read.data):
        return (None, True)
    return (read.data.decode("utf-8", errors="replace"), False)


def _file_diffs_for_run(
    *,
    tool: ToolName,
    repo_root: Path,
    files_changed: list[str],
    baseline_head: str | None,
    baseline_dirty_contents: dict[str, str | None],
    worker_result: WorkerResult | None,
    warnings: list[str] | None = None,
    budget_seconds: float = _FILE_DIFF_CAPTURE_BUDGET_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> list[FileDiff]:
    """Compute structured file diffs for a completed mutating run.

    For files that were dirty at baseline, ``baseline_dirty_contents`` carries
    their pre-run state. For files clean at baseline, the pre-run state is
    recovered from the baseline HEAD via ``git show``. New files have
    ``old_text=None``; deleted files have ``new_text=None``. Binary files,
    files over the size cap, and unreadable files surface as
    ``truncated=True`` with both texts ``None``.

    Read-only tools and runs with no detected changes return an empty list,
    even if the worker reported diffs (worker reports merge in only when the
    wrapper observed a real change).

    The whole capture shares one budget: each ``git show`` gets what is left
    of it (at most the per-command bound), and once it is spent the remaining
    files get no diff and a warning is appended to ``warnings``.
    """
    if tool not in MUTATING_TOOLS or not files_changed:
        return []
    deadline = clock() + budget_seconds
    worker_diff_index: dict[str, FileDiff] = {}
    if worker_result is not None:
        for entry in worker_result.file_diffs:
            worker_diff_index.setdefault(entry.path, entry)

    diffs: list[FileDiff] = []
    skipped: list[str] = []
    for relative_path in files_changed:
        # files_changed may include absolute paths when worker mutates outside
        # the repo root via extra writable roots. Skip those — diffing
        # arbitrary external files is out of scope for the snapshot model.
        if relative_path.startswith("/"):
            continue
        remaining = deadline - clock()
        if remaining <= 0:
            skipped.append(relative_path)
            continue

        if relative_path in baseline_dirty_contents:
            old_text = baseline_dirty_contents[relative_path]
            old_truncated = old_text is None
        else:
            old_text, old_truncated = _git_show_head_contents(
                repo_root, baseline_head, relative_path, timeout=min(GIT_COMMAND_TIMEOUT_SECONDS, remaining)
            )

        new_text, new_truncated = _read_post_run_text(repo_root, relative_path)
        truncated = old_truncated or new_truncated

        # Worker-supplied diff fills gaps the wrapper couldn't capture (e.g.
        # the worker stashed pre-edit contents before applying a patch). We
        # only consult the worker when the wrapper's own value is None — but
        # we accept it regardless of the truncation flag, since a worker that
        # took a snippet before mutating the file may have text the wrapper
        # cannot recover from disk anymore.
        full_path = str((repo_root / relative_path).resolve())
        worker_entry = worker_diff_index.get(relative_path) or worker_diff_index.get(full_path)
        if worker_entry is not None:
            if old_text is None and worker_entry.old_text is not None:
                old_text = worker_entry.old_text
            if new_text is None and worker_entry.new_text is not None:
                new_text = worker_entry.new_text

        diffs.append(
            FileDiff(
                path=full_path,
                old_text=old_text,
                new_text=new_text,
                truncated=truncated,
            )
        )
    if skipped and warnings is not None:
        overflow = f" (+{len(skipped) - 10} more)" if len(skipped) > 10 else ""
        warnings.append(
            f"File diff capture stopped after its {budget_seconds:g} s budget; no diff for {len(skipped)} changed "
            f"files: {', '.join(skipped[:10])}{overflow}"
        )
    return diffs
