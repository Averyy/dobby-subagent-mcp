from __future__ import annotations

import os
from collections.abc import Mapping

from dobby_subagent_mcp.models import RECURSION_GUARD_ENV, ToolName


class RecursionGuardError(RuntimeError):
    pass


# The MCP servers each role may use, for every provider. MCP servers run
# outside the worker's sandbox, so any other server could act for a role
# that is meant to be read-only; every configured server not listed here is
# turned off.
TOOL_MCP_SERVERS: dict[ToolName, tuple[str, ...]] = {
    ToolName.PLAN: ("fetchaller",),
    ToolName.RESEARCH: ("fetchaller",),
    ToolName.BRAINSTORM: ("fetchaller",),
    ToolName.BUILD: ("fetchaller",),
    ToolName.VALIDATE: (),
    ToolName.REVIEW: (),
    ToolName.REVERSE_ENGINEER: ("fetchaller", "ghidra"),
}


def mcp_servers_for_tool(tool: ToolName, configured: dict[str, dict]) -> dict[str, dict]:
    """Only the integrations this role uses. MCP servers run outside the sandbox."""
    return {name: configured[name] for name in TOOL_MCP_SERVERS[tool] if name in configured}


# A variable whose name, upper-cased, contains one of these is treated as a
# credential and never reaches a Gemini worker's shell.
_SECRET_NAME_FRAGMENTS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "COOKIE")
_SECRET_NAME_PREFIXES = ("AWS_", "AZURE_", "GCP_", "GOOGLE_APPLICATION_CREDENTIALS")
# Agent sockets: a shell holding one can sign or decrypt as the user.
_SECRET_NAMES = frozenset({"SSH_AUTH_SOCK", "GPG_AGENT_INFO"})
# Fragments of Dobby's current and former package names. An MCP server whose
# name, command, URL or arguments contain one is Dobby itself, and a worker
# that could call it would recurse.
_DOBBY_SERVER_TOKENS = ("dobby-subagent", "dobby_subagent", "codex-dobby", "codex_dobby")
_DOBBY_SERVER_LOCATION_KEYS = ("command", "url", "serverUrl")


def ensure_not_recursive(env: Mapping[str, str] | None = None) -> None:
    current_env = env or os.environ
    if current_env.get(RECURSION_GUARD_ENV):
        raise RecursionGuardError(
            "dobby-subagent-mcp refused to run because it is already running inside a Dobby worker process"
        )


def looks_like_dobby_server(name: str, config: object) -> bool:
    """Whether an MCP server registration (Codex TOML or ``agy`` JSON) launches Dobby."""
    fragments = [name]
    if isinstance(config, dict):
        fragments.extend(str(config[key]) for key in _DOBBY_SERVER_LOCATION_KEYS if config.get(key) is not None)
        arguments = config.get("args")
        if isinstance(arguments, list):
            fragments.extend(str(item) for item in arguments)
    haystack = " ".join(fragments).lower()
    return any(token in haystack for token in _DOBBY_SERVER_TOKENS)


def is_secret_variable(name: str) -> bool:
    """Whether an environment variable looks like a credential, by name alone (case-insensitive)."""
    upper = name.upper()
    return (
        upper in _SECRET_NAMES
        or upper.startswith(_SECRET_NAME_PREFIXES)
        or any(fragment in upper for fragment in _SECRET_NAME_FRAGMENTS)
    )


def without_secret_variables(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` minus every variable :func:`is_secret_variable` names.

    For the Gemini worker, whose shell sees its whole environment. The Codex
    worker keeps its environment, since Codex needs its own credentials;
    ``command.SECRET_FILTER_OVERRIDE`` keeps them out of its shell commands.
    """
    return {name: value for name, value in env.items() if not is_secret_variable(name)}


def child_environment(
    env: Mapping[str, str] | None = None,
    *,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    # Only a missing env means the server's own: an empty one (everything
    # filtered out) must stay empty.
    child_env = dict(os.environ if env is None else env)
    child_env[RECURSION_GUARD_ENV] = "1"
    if overrides:
        child_env.update(overrides)
    return child_env
