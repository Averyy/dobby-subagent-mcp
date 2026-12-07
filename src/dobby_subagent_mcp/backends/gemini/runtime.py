"""The private per-run ``HOME`` for an ``agy`` worker, and readiness checks.

Mirrors the private ``CODEX_HOME``: the worker sees only configuration Dobby
wrote for this run. ``agy`` has no config-directory override, so the whole
``HOME`` is replaced. Sign-in lives in the macOS keychain, which is found
through ``HOME``, so the keychain directory is linked in.

The runtime is ``<private runtime base>/<task id>``, shared with Codex and
outside the system temp directories, which ``agy``'s terminal sandbox could
otherwise read and write. Its ``scratch`` directory is the worker's only
writable place outside granted roots: its ``TMPDIR`` and per-run package
caches.

``agy`` runs in its empty ``workspace``. A conversation keeps the workspace of
the run that started it and runs its commands there even when resumed, so a
follow-up runs in that directory, put back for it (``ownership.hold_workspace``).
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import stat
import sys

from dobby_subagent_mcp.binaries import ensure_minimum_version
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.models import RunArtifacts
from dobby_subagent_mcp.ownership import WORKSPACE_DIRNAME, remove_private_runtime
from dobby_subagent_mcp.paths import private_runtime_root, read_user_config
from dobby_subagent_mcp.safeguards import looks_like_dobby_server


MINIMUM_AGY_VERSION = (1, 5, 24)
# A continue_run follow-up resumes a conversation with ``--conversation``, which
# was probed on 1.5.25, the first version it was verified on.
FOLLOW_UP_MINIMUM_AGY_VERSION = (1, 5, 25)
# agy keeps a conversation in one SQLite file, ``<id>.db``, in the
# ``conversations`` directory of its state directory in the private HOME.
CONVERSATIONS_DIRNAME = "conversations"
CONVERSATION_DATABASE_SUFFIX = ".db"
# SQLite's journals, which a database left open by a crash would need; a clean exit leaves none.
CONVERSATION_JOURNAL_SUFFIXES = ("-wal", "-journal")
_SQLITE_HEADER = b"SQLite format 3\x00"
# Per-run package caches inside the scratch directory, as (variable, name).
# A worker may fill these freely: nothing it writes reaches a cache that is
# used outside this run. They start empty and shell commands have no network,
# so builds rely on an environment that is already synced.
_SCRATCH_CACHES = (
    ("UV_CACHE_DIR", "uv"),
    ("XDG_CACHE_HOME", "xdg"),
    ("npm_config_cache", "npm"),
    ("GOMODCACHE", "go-mod"),
    ("GOCACHE", "go-build"),
    ("CARGO_HOME", "cargo"),
)


@dataclass(frozen=True)
class GeminiRuntime:
    private_root: Path
    home: Path
    workspace: Path
    settings_path: Path
    # The output schema agy reads, a private copy of the run record's.
    output_schema_path: Path
    scratch_root: Path
    user_home: Path
    # TMPDIR/TMP/TEMP and the per-run caches, every one inside scratch_root.
    scratch_env: dict[str, str]
    # A follow-up's: the workspace of the run that started its conversation.
    conversation_workspace: Path | None = None

    @property
    def agy_directory(self) -> Path:
        """Where ``agy`` runs: for a follow-up, where its conversation runs commands."""
        return self.conversation_workspace or self.workspace

    @property
    def state_root(self) -> Path:
        """agy's state directory in the private HOME: its conversations, brain and caches."""
        return self.home / ".gemini" / "antigravity-cli"

    def conversation_database(self, conversation_id: str) -> Path:
        return self.state_root / CONVERSATIONS_DIRNAME / f"{conversation_id}{CONVERSATION_DATABASE_SUFFIX}"


def user_mcp_config_path(user_home: Path | None = None) -> Path:
    return (user_home or Path.home()) / ".gemini" / "config" / "mcp_config.json"


def user_mcp_servers(user_home: Path | None = None) -> dict[str, dict]:
    """The user's ``agy`` MCP servers, with every Dobby registration removed.

    Runs on the event loop as a run is prepared, so the file is read only as
    a regular file within the config cap (a symlink to it is followed): a
    FIFO there cannot block the server.
    """
    read = read_user_config(user_mcp_config_path(user_home))
    if read.data is None:
        return {}
    try:
        payload = json.loads(read.data.decode("utf-8"))
        servers = payload["mcpServers"]
        items = servers.items()
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return {}
    return {
        name: config
        for name, config in items
        if isinstance(config, dict) and not looks_like_dobby_server(name, config)
    }


def _with_real_home(servers: dict[str, dict], user_home: Path) -> dict[str, dict]:
    """Point each local MCP server back at the user's real ``HOME``.

    agy starts MCP servers with its own environment, whose ``HOME`` is the
    private one, where a server's own configuration and credentials are not.
    Only a server that starts a process (``command``) gets an environment, and
    a ``HOME`` the user set for it is kept.
    """
    adjusted: dict[str, dict] = {}
    for name, config in servers.items():
        env = config.get("env", {})
        if "command" in config and isinstance(env, dict) and "HOME" not in env:
            config = {**config, "env": {**env, "HOME": str(user_home)}}
        adjusted[name] = config
    return adjusted


def _remove_private_root(root: Path) -> bool:
    """Remove a private runtime without following its keychain link; True when it is gone."""
    return remove_private_runtime(root) is None


def _with_cleanup_failure(message: str, root: Path, removed: bool) -> str:
    if removed:
        return message
    return f"{message}; the partially created private runtime at {root} could not be fully removed"


def _prepare_scratch(scratch: Path) -> dict[str, str]:
    """Create the scratch tree and return the environment that points the worker at it."""
    tmp = scratch / "tmp"
    tmp.mkdir(parents=True, mode=0o700)
    env = {"TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp)}
    for variable, name in _SCRATCH_CACHES:
        cache = scratch / "cache" / name
        cache.mkdir(parents=True, mode=0o700)
        env[variable] = str(cache)
    return env


def ensure_gemini_platform() -> None:
    if sys.platform != "darwin":
        raise RunnerError("The gemini provider is only supported on macOS")


def prepare_gemini_runtime(
    artifacts: RunArtifacts,
    mcp_servers: dict[str, dict],
    user_home: Path | None = None,
    *,
    conversation_task_id: str | None = None,
) -> GeminiRuntime:
    """Create the run's private runtime. ``conversation_task_id`` names the run that started a follow-up's conversation."""
    user_home = (user_home or Path.home()).resolve()
    try:
        root = private_runtime_root(artifacts.run_dir.name, user_home=user_home, run_dir=artifacts.run_dir)
    except OSError as exc:
        raise RunnerError(f"Could not prepare the private Gemini runtime: {exc}") from exc
    try:
        home = root / "home"
        workspace = root / WORKSPACE_DIRNAME
        for directory in (home, workspace, home / ".gemini" / "config", home / ".gemini" / "antigravity-cli",
                          home / "Library"):
            # The root was just created empty (runtimes are never adopted),
            # so none of these exists yet.
            directory.mkdir(parents=True, mode=0o700)
        (home / "Library" / "Keychains").symlink_to(user_home / "Library" / "Keychains")
        config = home / ".gemini" / "config" / "mcp_config.json"
        write_private_text(config, json.dumps({"mcpServers": _with_real_home(mcp_servers, user_home)}, indent=2))
        scratch = root / "scratch"
        scratch_env = _prepare_scratch(scratch)
    except RunnerError as exc:
        if not _remove_private_root(root):
            raise RunnerError(_with_cleanup_failure(str(exc), root, removed=False)) from exc
        raise
    except Exception as exc:
        removed = _remove_private_root(root)
        raise RunnerError(
            _with_cleanup_failure(f"Could not prepare the private Gemini runtime at {root}: {exc}", root, removed)
        ) from exc
    return GeminiRuntime(
        private_root=root,
        home=home,
        workspace=workspace,
        settings_path=root / "settings.json",
        output_schema_path=root / "output-schema.json",
        scratch_root=scratch,
        user_home=user_home,
        scratch_env=scratch_env,
        conversation_workspace=(
            root.parent / conversation_task_id / WORKSPACE_DIRNAME if conversation_task_id is not None else None
        ),
    )


def check_conversation_database(path: Path) -> None:
    """Raise a ``RunnerError`` unless ``path`` is a regular, non-empty SQLite file; reads only its header.

    Opened without following a link or waiting on a FIFO. A restored
    conversation that is missing or damaged would start a follow-up cold, so
    it stops the run before launch instead.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        reason = "it is a symbolic link" if exc.errno == errno.ELOOP else (exc.strerror or str(exc))
        raise RunnerError(f"The restored conversation {path.name} cannot be opened: {reason}.") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RunnerError(f"The restored conversation {path.name} is not a regular file.")
        if os.read(fd, len(_SQLITE_HEADER)) != _SQLITE_HEADER:
            raise RunnerError(f"The restored conversation {path.name} is empty or not an SQLite database.")
    except OSError as exc:
        raise RunnerError(f"The restored conversation {path.name} cannot be read: {exc.strerror or exc}.") from None
    finally:
        os.close(fd)


async def ensure_agy_ready(
    binary: str, cwd: Path, env: dict[str, str], deadline: float, *, follow_up: bool = False
) -> None:
    await ensure_minimum_version(
        binary,
        minimum=FOLLOW_UP_MINIMUM_AGY_VERSION if follow_up else MINIMUM_AGY_VERSION,
        needed_for="a continue_run follow-up" if follow_up else None,
        product="agy",
        missing_message=f"Antigravity CLI not found: {binary}. Set AGY_BINARY or install `agy`.",
        cwd=cwd,
        env=env,
        deadline=deadline,
    )


def agy_environment(runtime: GeminiRuntime, base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    # An inherited virtualenv points outside the sandbox and breaks `uv run`.
    env.pop("VIRTUAL_ENV", None)
    env["HOME"] = str(runtime.home)
    return env
