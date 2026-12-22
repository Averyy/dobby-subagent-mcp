"""What the catalog, the usage reading and the worker share about Claude Code: its environment, config and requests.

docs/internals/claude-code.md says why each setting is what it is.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import uuid

from dobby_subagent_mcp.fsutil import read_regular_file
from dobby_subagent_mcp.safeguards import looks_like_dobby_server, without_secret_variables

CONFIG_DIR_VARIABLE = "CLAUDE_CONFIG_DIR"
SIGN_IN_VARIABLES = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")
CONFIG_JSON_MAX_BYTES = 32 * 1024 * 1024
_TRACE_DIRNAMES = ("session-env", "file-history", "tasks", "todos")
_MCP_LOGS = Path("~/Library/Caches/claude-cli-nodejs")
PROBE_ARGUMENTS = (
    "-p", "--safe-mode", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
    "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
)
_CONTROL_REQUESTS = {
    "initialize": {"subtype": "initialize"},
    "get_usage": {"subtype": "get_usage", "skip_behaviors": True},
}


def config_dir() -> Path:
    configured = os.environ.get(CONFIG_DIR_VARIABLE)
    return Path(configured).expanduser() if configured else Path.home() / ".claude"


def config_json() -> Path:
    """The file that holds the user's own MCP servers."""
    return (config_dir() if os.environ.get(CONFIG_DIR_VARIABLE) else Path.home()) / ".claude.json"


def environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """``env`` without credentials or any variable of a Claude session Dobby was started from."""
    kept = without_secret_variables(os.environ if env is None else env)
    return {
        name: value
        for name, value in kept.items()
        if name == CONFIG_DIR_VARIABLE or not name.startswith(("CLAUDE", "ANTHROPIC"))
    }


def control_requests(*subtypes: str) -> bytes:
    """Requests of Claude Code's SDK protocol, one JSON line each; none of them calls a model."""
    return b"".join(
        json.dumps({"type": "control_request", "request_id": subtype, "request": _CONTROL_REQUESTS[subtype]}).encode()
        + b"\n"
        for subtype in subtypes
    )


def control_reply_id(message: dict) -> object:
    response = message.get("response")
    if message.get("type") != "control_response" or not isinstance(response, dict):
        return None
    return response.get("request_id")


def user_mcp_servers() -> dict[str, dict]:
    """The MCP servers of the user's own Claude Code config, without any Dobby registration."""
    read = read_regular_file(config_json(), max_bytes=CONFIG_JSON_MAX_BYTES, follow_symlinks=True)
    if read.data is None:
        return {}
    try:
        servers = json.loads(read.data)["mcpServers"].items()
    except (ValueError, KeyError, TypeError, AttributeError):
        return {}
    return {
        name: config
        for name, config in servers
        if isinstance(config, dict) and not looks_like_dobby_server(name, config)
    }


def run_session_id(task_id: str) -> str:
    """The session id of the run ``task_id``: the same UUID, so a later server can find what a killed one left."""
    return str(uuid.UUID(task_id))


def remove_if_empty(directory: Path) -> None:
    with suppress(OSError):
        directory.rmdir()


def remove_run_traces(session_id: str, sandbox_folders: Iterable[Path] = ()) -> None:
    """Remove what Claude Code kept about a run in the user's config directory, by its exact session id.

    Its MCP logs too when the run had a folder of its own: their folder is named after that one, so it holds the
    task id. Then its project folder and each of ``sandbox_folders``, which the run itself made, when they are empty.
    """
    config = config_dir()
    in_projects = list((config / "projects").glob(f"*/{session_id}*"))
    logs = _MCP_LOGS.expanduser().glob(f"*{session_id.replace('-', '')}*")
    for path in (*in_projects, *(config / name / session_id for name in _TRACE_DIRNAMES), *logs):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            with suppress(OSError):
                path.unlink()
    for directory in (*{path.parent for path in in_projects}, *sandbox_folders):
        remove_if_empty(directory)
