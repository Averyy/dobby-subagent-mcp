from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import tempfile
import tomllib
import uuid
from contextlib import suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import CONFIG_MAX_BYTES, FileRead, read_regular_file
from dobby_subagent_mcp.git_commands import GIT_COMMAND_TIMEOUT_SECONDS, git_argv
from dobby_subagent_mcp.models import (
    DEEPSEEK_SESSIONS_DIRNAME,
    CLAUDE_SESSIONS_DIRNAME,
    DOBBY_DIRNAME,
    GEMINI_SESSIONS_DIRNAME,
    NO_REPO,
    NO_REPO_RUNS_DIRNAME,
    NO_REPO_SESSIONS_DIRNAME,
    RETAINED_SESSIONS_DIRNAME,
    RUNS_DIRNAME,
    RepoRef,
    RunArtifacts,
)
from dobby_subagent_mcp.protected_paths import is_within


class PathResolutionError(ValueError):
    pass


_MACOS_GHIDRA_SOCKET_SCAN_ROOTS = (Path("/var/folders"), Path("/private/var/folders"))
_MACOS_GHIDRA_SOCKET_SCAN_PATTERNS = ("*/*/T/ghidra-mcp-{user}", "*/*/*/T/ghidra-mcp-{user}")
_GHIDRA_BRIDGE_SCRIPT = "bridge_mcp_ghidra.py"


# What to do about a folder that is not a git repository. no-repo comes first,
# and `git init` only on the user's say-so: it changes their folder.
_RUN_OUTSIDE_A_WORKTREE = (
    "For plan, research, brainstorm or review of files that are in no repository, pass "
    f'repo_root="{NO_REPO}" and name them in files or extra_roots. build, validate and reverse_engineer need a git '
    "repository: copy the files into a scratch git repository and pass that, or run `git init` in that folder only "
    "if the user wants it to become one."
)
# For get_run, wait_run, list_runs, cancel_run and continue_run, which name no files.
_LOOKUP_OUTSIDE_A_WORKTREE = (
    f'A run started with repo_root="{NO_REPO}" is looked up, cancelled and continued with repo_root="{NO_REPO}"; '
    "a repository's run with the top level of that repository."
)


def resolve_repo_root(value: str, *, outside_a_worktree: str = _RUN_OUTSIDE_A_WORKTREE) -> Path:
    """The caller's repository: the top level of a git worktree, named by an absolute path.

    A subdirectory is refused rather than widened to its top level. Git
    reports paths from the top level, so change detection would look in the
    wrong place, and the worktree's ``.git`` and the top level's
    ``.codex/config.toml`` would sit outside what Dobby protects and reads.
    """
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise PathResolutionError(f"repo_root must be an absolute path: {value}")
    repo_root = candidate.resolve()
    if not repo_root.exists():
        raise PathResolutionError(f"Repo root does not exist: {repo_root}")
    if not repo_root.is_dir():
        raise PathResolutionError(f"Repo root is not a directory: {repo_root}")
    top_level = git_worktree_top_level(repo_root)
    if top_level is None:
        raise PathResolutionError(f"Repo root is not inside a git worktree: {repo_root}. {outside_a_worktree}")
    try:
        same = os.path.samefile(top_level, repo_root)
    except OSError:
        same = False
    if not same:
        raise PathResolutionError(
            f"repo_root must be the top level of its git worktree, {top_level}, not a directory inside it: {repo_root}"
        )
    # Git's spelling, not the caller's: on a case-insensitive file system
    # the caller's may differ in case, and paths Dobby derives from the
    # root (permission rules, git metadata, artifacts) must all agree.
    return top_level


def resolve_caller_root(value: str) -> RepoRef:
    """What a lookup or follow-up names: ``NO_REPO`` exactly, else ``resolve_repo_root``."""
    if value == NO_REPO:
        return NO_REPO
    return resolve_repo_root(value, outside_a_worktree=_LOOKUP_OUTSIDE_A_WORKTREE)


def resolve_extra_roots(repo_root: Path, extra_roots: list[str]) -> list[Path]:
    resolved: list[Path] = []
    for item in extra_roots:
        raw = Path(item).expanduser()
        if raw.is_absolute():
            path = raw.resolve()
        else:
            path = (repo_root / raw).resolve()
            try:
                path.relative_to(repo_root.resolve())
            except ValueError as exc:
                raise PathResolutionError(
                    f"Relative extra root resolves outside the base directory through symlinks: {raw}"
                ) from exc
        if not path.exists():
            raise PathResolutionError(f"Extra root does not exist: {path}")
        if not path.is_dir():
            raise PathResolutionError(f"Extra root is not a directory: {path}")
        if path not in resolved:
            resolved.append(path)
    return resolved


def mcp_server_is_enabled(server_name: str, *, repo_root: Path | None = None) -> bool:
    """Whether Codex would start ``server_name``: the user's config, then the repository's over it.

    Only an availability hint for the prompt. It never widens a sandbox, so
    the repository's config may take part; one Dobby cannot read safely is
    left out here, and the Codex run refuses it before launch.
    """
    config = _merged_mcp_server_config(server_name, repo_root=repo_root)
    if config is None:
        return False
    enabled = config.get("enabled")
    if isinstance(enabled, bool):
        return enabled
    return True


def reverse_engineer_default_writable_roots() -> list[Path]:
    """Writable roots a Codex ``reverse_engineer`` run adds: the Ghidra helper and live socket directories.

    The helper comes only from the user's own ``$CODEX_HOME/config.toml``.
    A repository's ``.codex/config.toml`` is never consulted, trusted project
    or not: a worker can write it, so its ``helper_dir`` or bridge path would
    let a worker choose a directory outside the repository for a later run
    to write.
    """
    roots: list[Path] = []
    seen: set[Path] = set()
    ghidra_config = _server_config(_user_codex_config(), "ghidra") or {}
    for candidate in _mcp_server_path_candidates(ghidra_config):
        if candidate in seen:
            continue
        seen.add(candidate)
        roots.append(candidate)
    for candidate in _ghidra_socket_runtime_roots():
        if candidate in seen:
            continue
        seen.add(candidate)
        roots.append(candidate)
    return roots


def ghidra_helper_root(roots: list[Path]) -> Path | None:
    """The first of ``roots`` holding the Ghidra bridge helper script, if any."""
    for root in roots:
        if (root / _GHIDRA_BRIDGE_SCRIPT).is_file():
            return root
    return None


def _ghidra_socket_runtime_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[Path] = set()

    xdg_runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime_dir:
        candidate = Path(xdg_runtime_dir).expanduser() / "ghidra-mcp"
        if looks_like_live_ghidra_socket_dir(candidate):
            resolved = candidate.resolve()
            roots.append(resolved)
            seen.add(resolved)

    user = os.environ.get("USER", "unknown")
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        candidate = Path(tmpdir).expanduser() / f"ghidra-mcp-{user}"
        if looks_like_live_ghidra_socket_dir(candidate):
            resolved = candidate.resolve()
            if resolved not in seen:
                roots.append(resolved)
                seen.add(resolved)

    for scan_root in _MACOS_GHIDRA_SOCKET_SCAN_ROOTS:
        for pattern in _MACOS_GHIDRA_SOCKET_SCAN_PATTERNS:
            for candidate in sorted(scan_root.glob(pattern.format(user=user))):
                if not looks_like_live_ghidra_socket_dir(candidate):
                    continue
                resolved = candidate.resolve()
                if resolved in seen:
                    continue
                roots.append(resolved)
                seen.add(resolved)

    fallback = Path(f"/tmp/ghidra-mcp-{user}")
    if looks_like_live_ghidra_socket_dir(fallback):
        resolved = fallback.resolve()
        if resolved not in seen:
            roots.append(resolved)

    return roots


def looks_like_live_ghidra_socket_dir(path: Path) -> bool:
    """Whether ``path`` is a directory holding a Ghidra bridge socket; False when it cannot be read."""
    try:
        return path.is_dir() and any(path.glob("*.sock"))
    except OSError:
        return False


def user_codex_config_path() -> Path:
    """``$CODEX_HOME/config.toml``: the user's own Codex config."""
    return Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser() / "config.toml"


def read_user_config(path: Path) -> FileRead:
    """Read one of the user's own config files, following a symlink to it.

    No worker can write these, and a dotfiles setup commonly links them. What
    the link reaches must still be a regular file within ``CONFIG_MAX_BYTES``,
    so a FIFO or device there cannot block the read or exhaust memory.
    """
    return read_regular_file(path, max_bytes=CONFIG_MAX_BYTES, follow_symlinks=True)


def repo_codex_config_path(repo_root: Path) -> Path:
    return repo_root / ".codex" / "config.toml"


def read_repo_codex_config(repo_root: Path) -> FileRead:
    """Read the repository's ``.codex/config.toml``, never through a symlink at ``.codex`` or the file.

    A worker that can write the repository could plant either link, and it
    could point at a file the worker can keep editing even where Codex
    protects ``.codex/`` itself. Only a regular file within
    ``CONFIG_MAX_BYTES`` is read; anything else is reported, never followed
    or waited on.
    """
    directory = repo_root / ".codex"
    try:
        # Not O_DIRECTORY: with O_NOFOLLOW macOS reports a symlink as ENOTDIR.
        dir_fd = os.open(directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except (FileNotFoundError, NotADirectoryError):
        return FileRead(None)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return FileRead(None, f"{directory} is a symbolic link; Dobby did not follow it.")
        return FileRead(None, f"{directory} could not be opened: {exc.strerror or exc}")
    try:
        # A .codex that is not a directory holds no config.toml, as Codex
        # sees it: opening a name under it fails with ENOTDIR, read as missing.
        return read_regular_file(
            "config.toml",
            max_bytes=CONFIG_MAX_BYTES,
            dir_fd=dir_fd,
            label=str(repo_codex_config_path(repo_root)),
        )
    finally:
        os.close(dir_fd)


def parse_toml_config(read: FileRead, label: str) -> tuple[dict[str, object] | None, str | None]:
    """``(payload, issue)`` for a config file read as ``read``.

    Both are None when the file is missing. ``issue`` says why a file that
    exists cannot be used: it could not be read safely, or it is not UTF-8
    TOML.
    """
    if read.data is None:
        return None, read.issue
    try:
        return tomllib.loads(read.data.decode("utf-8")), None
    except UnicodeDecodeError:
        return None, f"{label} is not valid UTF-8."
    except tomllib.TOMLDecodeError as exc:
        return None, f"{label} is not valid TOML: {exc}."


def _user_codex_config() -> dict[str, object] | None:
    path = user_codex_config_path()
    return parse_toml_config(read_user_config(path), str(path))[0]


def _repo_codex_config(repo_root: Path) -> dict[str, object] | None:
    return parse_toml_config(read_repo_codex_config(repo_root), str(repo_codex_config_path(repo_root)))[0]


def _merged_mcp_server_config(server_name: str, *, repo_root: Path | None = None) -> dict[object, object] | None:
    merged: dict[object, object] | None = None
    payloads = [_user_codex_config(), _repo_codex_config(repo_root) if repo_root is not None else None]
    for payload in payloads:
        server_config = _server_config(payload, server_name)
        if server_config is None:
            continue
        merged = dict(server_config) if merged is None else {**merged, **server_config}
    return merged


def _server_config(payload: dict[str, object] | None, server_name: str) -> dict[object, object] | None:
    servers = payload.get("mcp_servers") if payload is not None else None
    if not isinstance(servers, dict):
        return None
    server_config = servers.get(server_name)
    return server_config if isinstance(server_config, dict) else None


def _mcp_server_path_candidates(server_config: dict[object, object]) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    helper_dir = server_config.get("helper_dir")
    if isinstance(helper_dir, str):
        candidate = _existing_helper_root_from_hint(helper_dir)
        if candidate is not None and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)

    values: list[str] = []

    command = server_config.get("command")
    if isinstance(command, str):
        values.append(command)

    args = server_config.get("args")
    if isinstance(args, list):
        values.extend(item for item in args if isinstance(item, str))

    for value in values:
        candidate = _existing_bridge_root_from_config_value(value)
        if candidate is not None and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)

    return candidates


def _existing_helper_root_from_hint(value: str) -> Path | None:
    if not value.startswith(("/", "~/")):
        return None

    path = Path(value).expanduser()
    if not path.exists():
        return None
    resolved = path.resolve()
    return resolved if resolved.is_dir() else resolved.parent


def _existing_bridge_root_from_config_value(value: str) -> Path | None:
    if not value.startswith(("/", "~/")):
        return None

    path = Path(value).expanduser()
    if not path.exists():
        return None

    resolved = path.resolve()
    if resolved.is_dir():
        return resolved if (resolved / _GHIDRA_BRIDGE_SCRIPT).exists() else None
    if resolved.name != _GHIDRA_BRIDGE_SCRIPT:
        return None
    return resolved.parent


def create_run_artifacts(repo_root: Path, task_id: str | None = None) -> RunArtifacts:
    run_id = _validate_task_id(task_id or uuid.uuid4().hex)
    artifacts_root = _ensure_safe_directory(
        repo_root / DOBBY_DIRNAME,
        f"{DOBBY_DIRNAME} artifact directory",
    )
    runs_root = _ensure_safe_directory(artifacts_root / RUNS_DIRNAME, f"{DOBBY_DIRNAME}/{RUNS_DIRNAME} directory")
    run_dir = _ensure_safe_directory(runs_root / run_id, f"{DOBBY_DIRNAME} run directory")
    # Taken while it is the directory just made: every later write into the
    # run directory checks it still is.
    metadata = os.lstat(run_dir)
    if not stat.S_ISDIR(metadata.st_mode):
        raise PathResolutionError(f"{DOBBY_DIRNAME} run directory is not a directory: {run_dir}")
    return run_artifacts_in(run_dir, identity=(metadata.st_dev, metadata.st_ino))


def run_artifacts_for_task(repo_root: RepoRef, task_id: str) -> RunArtifacts:
    run_id = _validate_task_id(task_id)
    run_dir = _validate_optional_directory(
        runs_root_for_repo(repo_root) / run_id,
        f"{DOBBY_DIRNAME} run directory",
    )
    return run_artifacts_in(run_dir)


def run_artifacts_in(run_dir: Path, *, identity: tuple[int, int] | None = None) -> RunArtifacts:
    """The artifact paths of the run directory ``run_dir``; ``identity`` as ``RunArtifacts`` records it."""
    return RunArtifacts(
        run_dir=run_dir,
        request_json=run_dir / "request.json",
        prompt_txt=run_dir / "prompt.txt",
        stdout_log=run_dir / "stdout.log",
        stderr_log=run_dir / "stderr.log",
        last_message_txt=run_dir / "last_message.txt",
        result_json=run_dir / "result.json",
        output_schema_json=run_dir / "output-schema.json",
        events_jsonl=run_dir / "events.jsonl",
        run_dir_identity=identity,
    )


def runs_root_for_repo(repo_root: RepoRef) -> Path:
    """The directory holding a caller root's run directories: ``.dobby/runs``, or the no-repo runs' records."""
    if repo_root == NO_REPO:
        return _validate_optional_directory(
            private_runtime_base() / NO_REPO_RUNS_DIRNAME, "no-repo run records directory"
        )
    artifacts_root = _validate_optional_directory(
        repo_root / DOBBY_DIRNAME,
        f"{DOBBY_DIRNAME} artifact directory",
    )
    return _validate_optional_directory(artifacts_root / RUNS_DIRNAME, f"{DOBBY_DIRNAME}/{RUNS_DIRNAME} directory")


# A mutating worker can write its run directory, so every read of a run
# artifact is bounded. Each cap is far above what a real run writes.
# Worker logs: the largest seen in real runs were 62 MB (stdout.log) and 32 MB
# (stderr.log), and events.jsonl is mapped from stdout. Past the cap only the
# end is read, where the result and the final errors are.
LOG_MAX_BYTES = 256 * 1024 * 1024
# result.json carries file diffs, up to 2 MiB a side per file; the largest
# seen was 11.5 MB. A truncated JSON document is useless, so past the cap it
# is unreadable.
RESULT_MAX_BYTES = 256 * 1024 * 1024
# last_message.txt is one model reply, bounded by the model's output-token
# limit to well under 1 MiB (the largest seen was 58 KB); request.json is the
# caller's request (the largest seen was 16 KB).
MESSAGE_MAX_BYTES = 16 * 1024 * 1024


class RunDirectoryError(RunnerError):
    """The run directory is no longer the real directory Dobby created, so nothing goes into it."""


def open_run_directory(run_dir: Path, identity: tuple[int, int] | None = None) -> int:
    """A descriptor for ``run_dir`` while it is still the real directory Dobby created.

    A worker that can write the repository can replace its run directory, for
    example with a symlink to a directory outside the repository. The run
    directory itself is never followed, and with ``identity`` a different
    directory (one moved into its place, or reached through a replaced
    parent) is refused. Reads and writes then go through the descriptor, so
    a later swap cannot redirect them.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(run_dir, flags)
    except OSError as exc:
        raise RunDirectoryError(
            f"Run directory {run_dir} is no longer a real directory ({exc.strerror or exc}); "
            "Dobby did not read or write it. A worker may have replaced it."
        ) from None
    try:
        metadata = os.fstat(fd)
        if identity is not None and (metadata.st_dev, metadata.st_ino) != identity:
            raise RunDirectoryError(
                f"Run directory {run_dir} is not the directory Dobby created for the run; "
                "Dobby did not read or write it. A worker may have replaced it."
            )
    except BaseException:
        os.close(fd)
        raise
    return fd


def create_run_log(artifacts: RunArtifacts, path: Path) -> BinaryIO:
    """Create one of a run's logs, which must not exist yet, in the directory Dobby created.

    Called before the worker starts. Anything already at ``path`` was put
    there by a worker that can write the repository (a FIFO, whose open
    would block the server, or a link to a file elsewhere), so it is never
    opened. Raises ``RunDirectoryError`` when the run directory was replaced.
    """
    name = _artifact_name(artifacts, path)
    dir_fd = open_run_directory(artifacts.run_dir, artifacts.run_dir_identity)
    try:
        fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=dir_fd
        )
    except FileExistsError:
        raise RunnerError(f"{path} already existed before Dobby created it; Dobby did not open it.") from None
    finally:
        os.close(dir_fd)
    return os.fdopen(fd, "wb")


def read_run_artifact(
    artifacts: RunArtifacts, path: Path, *, max_bytes: int, keep_tail: bool = False
) -> FileRead:
    """Read one of a run's artifacts as ``read_regular_file`` does, only from the directory Dobby created."""
    name = _artifact_name(artifacts, path)
    try:
        dir_fd = open_run_directory(artifacts.run_dir, artifacts.run_dir_identity)
    except RunDirectoryError as exc:
        return FileRead(None, str(exc))
    try:
        return read_regular_file(name, max_bytes=max_bytes, keep_tail=keep_tail, dir_fd=dir_fd, label=str(path))
    finally:
        os.close(dir_fd)


def write_run_artifact(artifacts: RunArtifacts, path: Path, data: bytes) -> None:
    """Replace one of a run's artifacts atomically, only in the directory Dobby created.

    Raises ``RunDirectoryError``, writing nothing, when the run directory was
    replaced. The data goes to a new file that is renamed over ``path``, so
    whatever a worker left there (a symlink, a FIFO, a hard link to another
    file) is replaced, never opened.
    """
    name = _artifact_name(artifacts, path)
    dir_fd = open_run_directory(artifacts.run_dir, artifacts.run_dir_identity)
    try:
        temp_name = f".{name}.{uuid.uuid4().hex}.tmp"
        fd = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=dir_fd,
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(temp_name, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)


def write_run_artifact_json(artifacts: RunArtifacts, path: Path, payload: object) -> None:
    """``write_run_artifact`` for a JSON artifact, formatted as ``write_json`` formats it."""
    write_run_artifact(artifacts, path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _artifact_name(artifacts: RunArtifacts, path: Path) -> str:
    if path.parent != artifacts.run_dir:
        raise ValueError(f"{path} is not an artifact of the run directory {artifacts.run_dir}")
    return path.name


def private_runtime_base(user_home: Path | None = None) -> Path:
    """Where every run's private runtime lives, for both providers.

    A per-user cache directory, never system temp: ``agy``'s sandbox can read
    and write system temp, and a runtime holds copied credentials and the
    session records Dobby verifies reviews from.
    """
    home = user_home if user_home is not None else Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "dobby"
    configured = os.environ.get("XDG_CACHE_HOME", "")
    # The XDG spec says a relative value is invalid and must be ignored.
    cache = Path(configured) if os.path.isabs(configured) else home / ".cache"
    return cache / "dobby"


def private_base_overlapping(path: Path) -> Path | None:
    """The private runtime base when ``path``, resolved, holds it or lies inside it; else None.

    Under it are runtimes with copied credentials, kept sessions and no-repo
    runs' records, so no worker may be handed such a path. Compared as a
    case-insensitive volume compares names.
    """
    base = private_runtime_base().resolve()
    return base if is_within(path, base) or is_within(base, path) else None


def system_temp_roots() -> tuple[Path, ...]:
    """The resolved ``tempfile.gettempdir()``, ``/private/tmp`` and ``/tmp``.

    Both spellings of ``/tmp`` are kept: on macOS one is a symlink to the
    other, and a path rule may be matched before or after resolution.
    """
    return tuple(dict.fromkeys((Path(tempfile.gettempdir()).resolve(), Path("/private/tmp"), Path("/tmp"))))


def is_inside_temp(path: Path) -> bool:
    resolved = path.resolve()
    roots = {root.resolve() for root in system_temp_roots()}
    return any(resolved == root or root in resolved.parents for root in roots)


def _open_private_runtime_base_nofollow(base: Path) -> int:
    try:
        return os.open(base, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RunnerError(f"Private runtime base must not be a symlink: {base}") from None
        raise


def _open_private_runtime_base(base: Path) -> int:
    """Open the runtime base without following a symlink, creating it if missing.

    Validation and ``fchmod`` then act on this descriptor, so the base cannot
    be swapped for a symlink between the check and the use. Not
    ``O_DIRECTORY``: with ``O_NOFOLLOW`` macOS reports a symlink as ENOTDIR.
    """
    try:
        fd = _open_private_runtime_base_nofollow(base)
    except FileNotFoundError:
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        # A symlink swapped in after mkdir is refused just the same.
        fd = _open_private_runtime_base_nofollow(base)
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISDIR(metadata.st_mode):
            raise RunnerError(f"Private runtime base is not a directory: {base}")
        if hasattr(os, "geteuid") and metadata.st_uid != os.geteuid():
            raise RunnerError(
                f"Private runtime base must be owned by uid {os.geteuid()}; found uid {metadata.st_uid}: {base}"
            )
        os.fchmod(fd, 0o700)
    except BaseException:
        os.close(fd)
        raise
    return fd


def private_runtime_root(task_id: str, *, user_home: Path | None = None, run_dir: Path | None = None) -> Path:
    """Create ``<base>/<task_id>``, mode 0700, for one run, and claim it. An existing one is never adopted.

    The claim (an exclusive lock held for the run, and ``owner.json`` naming
    ``run_dir``) is made right after the directory exists, so a server that
    dies at any later point leaves a runtime the next startup sweep can
    recognise as an orphan.
    """
    from dobby_subagent_mcp import ownership

    run_id = _validate_task_id(task_id)
    if run_id in (
        RETAINED_SESSIONS_DIRNAME,
        GEMINI_SESSIONS_DIRNAME,
        DEEPSEEK_SESSIONS_DIRNAME,
        CLAUDE_SESSIONS_DIRNAME,
        NO_REPO_SESSIONS_DIRNAME,
        NO_REPO_RUNS_DIRNAME,
    ):
        # Where finished runs' sessions and no-repo runs' records are kept; never a runtime.
        raise RunnerError(f"Run task id {task_id!r} is reserved for kept sessions and run records")
    base = private_runtime_base(user_home)
    if is_inside_temp(base):
        raise RunnerError(
            f"Private runtime base {base} is inside a system temp directory, which agy's sandbox can read and write"
        )
    root = base / run_id
    base_fd = _open_private_runtime_base(base)
    try:
        try:
            os.mkdir(run_id, 0o700, dir_fd=base_fd)
        except FileExistsError:
            raise RunnerError(
                f"Private runtime directory already exists and is never adopted: {root}"
            ) from None
        # mkdir's mode is filtered through the umask; set it outright.
        os.chmod(run_id, 0o700, dir_fd=base_fd)
        try:
            root_fd = os.open(run_id, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=base_fd)
            try:
                ownership.claim_runtime(root_fd, root, task_id=run_id, run_dir=run_dir)
            finally:
                os.close(root_fd)
        except OSError as exc:
            ownership.remove_private_runtime(root)
            raise RunnerError(f"Could not claim the private runtime {root}: {exc}") from exc
    finally:
        os.close(base_fd)
    return root


def git_worktree_top_level(path: Path) -> Path | None:
    """The top level of the git worktree ``path`` is in; None outside one (a bare repository, ``.git`` itself)."""
    try:
        result = subprocess.run(
            git_argv(path, "rev-parse", "--show-toplevel"),
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        # A check that cannot finish is not proof of a worktree.
        return None
    top_level = result.stdout.strip()
    if result.returncode != 0 or not top_level:
        return None
    return Path(top_level)


def write_json(path: Path, payload: object) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, temp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        raise


def public_file_label(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _ensure_safe_directory(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise PathResolutionError(f"{label} must not be a symlink: {path}")
    if path.exists():
        if not path.is_dir():
            raise PathResolutionError(f"{label} is not a directory: {path}")
        return path
    # 0700: the dobby namespace and per-task runtime dirs hold mirrored
    # auth.json / config.toml that can embed API keys. Keep them owner-only so
    # other local users can't read secrets on multi-user machines.
    path.mkdir(mode=0o700)
    return path


def _validate_optional_directory(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise PathResolutionError(f"{label} must not be a symlink: {path}")
    if path.exists() and not path.is_dir():
        raise PathResolutionError(f"{label} is not a directory: {path}")
    return path


def is_task_id(value: str) -> bool:
    """Whether ``value`` can name a run in the private runtime base: one safe path segment without a leading dot.

    Dobby's task ids never start with one, which keeps the base's own
    directories and every temporary file out of reach.
    """
    try:
        _validate_task_id(value)
    except PathResolutionError:
        return False
    return not value.startswith(".")


def _validate_task_id(task_id: str) -> str:
    posix = PurePosixPath(task_id)
    windows = PureWindowsPath(task_id)
    if (
        not task_id
        or posix.is_absolute()
        or windows.is_absolute()
        or len(posix.parts) != 1
        or len(windows.parts) != 1
        or posix.parts[0] in {".", ".."}
    ):
        raise PathResolutionError(f"Run task id must be a single safe path segment: {task_id!r}")
    return task_id
