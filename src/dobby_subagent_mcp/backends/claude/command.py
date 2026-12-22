"""The settings, tools and argv of one ``claude -p`` run, and what its prompt says about them.

docs/internals/claude-code.md has the probes behind each rule.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

from dobby_subagent_mcp import claude_cli
from dobby_subagent_mcp.backends.claude.runtime import ClaudeRuntime
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.models import DOBBY_DIRNAME, READ_ONLY_TOOLS, ResolvedInvocation
from dobby_subagent_mcp.protected_paths import is_within, within_any, worker_protected_paths
from dobby_subagent_mcp.review_scope import SCOPE_DIRNAME
from dobby_subagent_mcp.safeguards import TOOL_MCP_SERVERS

_READ_TOOLS = ("Bash", "Read", "Glob", "Grep")
_EDIT_TOOLS = ("Edit", "Write", "NotebookEdit")
_WEB_SERVER = "fetchaller"
_BELOW = "/**"
_START_ELSEWHERE = 'cd "$0" && exec "$@"'
_MOST_FILES_DENIED = 500
_RESPELLED = re.compile(r"ffi|ffl|ff|fi|fl|ss|st|[^\x00-\x7f]", re.IGNORECASE)
_ONE_CHARACTER = re.compile(r"[sk;`?\[\]\\(){}!\s]", re.IGNORECASE)
_WORKER_SWITCHES = {
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING": "1",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
    "DISABLE_AUTOUPDATER": "1",
    "ENABLE_TOOL_SEARCH": "false",
}


def path_rule(tool: str, path: Path, tail: str = "") -> str:
    """A permission rule for ``path`` followed by ``tail``, a pattern such as ``_BELOW``.

    Every character with a meaning in a rule, or that APFS also spells another way, becomes a wildcard, so the
    rule always covers the path itself and every spelling of it. Claude Code compares composed characters.
    """
    pattern = _ONE_CHARACTER.sub("?", _RESPELLED.sub("*", unicodedata.normalize("NFC", str(path))))
    return f"{tool}(/{pattern}{tail})"


def shared_temp_roots() -> tuple[Path, ...]:
    """Claude Code's own temp directories, which its sandbox lets every shell command write, whatever the settings say."""
    temp = Path(os.path.realpath("/tmp"))
    return temp / "claude", temp / f"claude-{os.getuid()}"


def _other_sessions(granted: Iterable[Path]) -> list[str]:
    """The folders and files the user's other Claude sessions keep in those directories.

    A granted root in there stays writable, so there only what lies beside the way to it is denied. Links are left
    out, since the sandbox denies where one leads, and ``cwd-*`` files last for one command. The files are capped:
    macOS takes the whole sandbox profile as one argument.
    """
    shared = shared_temp_roots()
    held = [root for root in (Path(os.path.realpath(path)) for path in granted) if within_any(root, shared)]
    denied: list[str] = []
    files: list[str] = []
    on_the_way = list(shared)
    while on_the_way:
        folders: list[Path] = []
        try:
            with os.scandir(on_the_way.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        folders.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False) and not entry.name.startswith("cwd-"):
                        files.append(entry.path)
        except OSError:
            continue
        for folder in folders:
            if within_any(folder, held):
                continue
            if any(is_within(root, folder) for root in held):
                on_the_way.append(folder)
            else:
                denied.append(str(folder))
    if sys.platform == "darwin":
        denied += [f"{root}/-*" for root in shared if not any(is_within(path, root) for path in held)]
    return denied + files[:_MOST_FILES_DENIED]


def _claude_config(roots: Iterable[Path]) -> list[Path]:
    """The user's Claude Code config, whose memory files its edit tools may otherwise write in every mode.

    With a writable root in the config directory, only the memory there, so the rest of that root stays writable.
    """
    config = claude_cli.config_dir()
    places = dict.fromkeys((config, Path(os.path.realpath(config))))
    if any(within_any(Path(os.path.realpath(root)), places) for root in roots):
        places = [place / name for place in places for name in ("projects", "agent-memory")]
    return [*places, claude_cli.config_json()]


def _unreadable(runtime: ClaudeRuntime) -> tuple[list[str], list[str]]:
    """What holds a sign-in or an MCP server's credentials, copies included: sandbox paths, then permission rules."""
    config = claude_cli.config_dir()
    files = [runtime.mcp_config_path, claude_cli.config_json(), config / ".credentials.json"]
    folders = [config / "backups"]
    if sys.platform == "darwin":
        folders.append(Path.home() / "Library" / "Keychains")
    paths = [*map(str, files), *(f"{path}*" for path in files), *map(str, folders)]
    rules = [path_rule("Read", path, tail) for path in files for tail in ("", "*")]
    return paths, rules + [path_rule("Read", path, tail) for path in folders for tail in ("", _BELOW)]


def worker_tools(spec: ResolvedInvocation, servers: Iterable[str]) -> tuple[str, ...]:
    tools = _READ_TOOLS if spec.tool in READ_ONLY_TOOLS else _READ_TOOLS + _EDIT_TOOLS
    if _WEB_SERVER in TOOL_MCP_SERVERS[spec.tool] and _WEB_SERVER not in servers:
        tools += ("WebSearch",)
    return tools


def build_claude_settings(
    spec: ResolvedInvocation, runtime: ClaudeRuntime, servers: Iterable[str], tools: Iterable[str]
) -> dict[str, object]:
    roots = list(dict.fromkeys([*spec.sandbox_roots, *spec.writable_roots, *spec.advisory_read_only_roots]))
    allow = ["Bash", *(tool for tool in tools if tool == "WebSearch"), *(f"mcp__{name}" for name in servers)]
    allow += [path_rule("Read", path) for path in spec.named_files]
    if spec.review_scope is not None:
        allow.append(path_rule("Read", runtime.private_root / SCOPE_DIRNAME, _BELOW))
    unreadable, deny = _unreadable(runtime)
    if spec.tool in READ_ONLY_TOOLS:
        unwritable = [spec.repo_root, *roots]
    else:
        reachable = [*spec.writable_roots, *shared_temp_roots()]
        config = _claude_config(spec.writable_roots)
        unwritable = [*worker_protected_paths(spec, reachable), *config, *spec.advisory_read_only_roots]
        deny += [path_rule("Edit", path, tail) for path in unwritable for tail in ("", _BELOW)]
    sandbox: dict[str, object] = {
        "enabled": True,
        "failIfUnavailable": True,
        "autoAllowBashIfSandboxed": True,
        "allowUnsandboxedCommands": False,
        "filesystem": {
            "allowWrite": [str(runtime.scratch_root)],
            "denyWrite": [*map(str, dict.fromkeys(unwritable)), *_other_sessions([spec.repo_root, *roots])],
            "denyRead": unreadable,
        },
    }
    if runtime.sign_in:
        sandbox["credentials"] = {"envVars": [{"name": name, "mode": "deny"} for name in runtime.sign_in]}
    return {
        "disableAllHooks": True,
        "sandbox": sandbox,
        "permissions": {
            "allow": allow,
            "deny": deny,
            "additionalDirectories": [str(path) for path in roots if path != spec.repo_root],
        },
    }


def _claude_schema(schema: str) -> str:
    """Dobby's output schema without ``$schema``: Claude Code refuses a dialect it has not loaded."""
    return json.dumps({key: value for key, value in json.loads(schema).items() if key != "$schema"})


def _started_in(directory: Path, server: dict) -> dict:
    """``server``, started in ``directory``: Claude Code itself starts it in the repository, outside any sandbox.

    There ``python -m`` would import the repository's own files.
    """
    if not isinstance(server.get("command"), str):
        return server
    started = ["-c", _START_ELSEWHERE, str(directory), server["command"], *(server.get("args") or [])]
    return {**server, "command": "/bin/sh", "args": started}


def build_claude_command(
    spec: ResolvedInvocation, binary: str, runtime: ClaudeRuntime, output_schema: str, servers: dict[str, dict]
) -> list[str]:
    tools = worker_tools(spec, servers)
    settings = build_claude_settings(spec, runtime, servers, tools)
    write_private_text(runtime.settings_path, json.dumps(settings, indent=2))
    started = {name: _started_in(runtime.workspace, server) for name, server in servers.items()}
    write_private_text(runtime.mcp_config_path, json.dumps({"mcpServers": started}, indent=2))
    argv = [
        binary,
        "-p",
        "--model", spec.model,
        "--effort", spec.reasoning_effort,
        "--output-format", "stream-json",
        "--verbose",
        "--json-schema", _claude_schema(output_schema),
        "--setting-sources", "",
        "--settings", str(runtime.settings_path),
        "--strict-mcp-config",
        "--mcp-config", str(runtime.mcp_config_path),
        "--disable-slash-commands",
        "--tools", ",".join(tools),
        "--permission-mode", "dontAsk" if spec.tool in READ_ONLY_TOOLS else "acceptEdits",
        "--permission-prompts", "none",
        "--session-id", runtime.session_id,
    ]
    if spec.follow_up is not None:
        argv += ["--resume", str(runtime.transcript(spec.follow_up.session_id)), "--fork-session"]
    return argv


def worker_environment(spec: ResolvedInvocation, runtime: ClaudeRuntime) -> dict[str, str]:
    """The run's environment, without Dobby's own virtualenv, which would break ``uv run`` in the repository."""
    env = claude_cli.environment()
    env.pop("VIRTUAL_ENV", None)
    longest_command = str(spec.request.timeout_seconds * 1000)
    return {
        **env,
        **runtime.scratch_env,
        **_WORKER_SWITCHES,
        "BASH_DEFAULT_TIMEOUT_MS": longest_command,
        "BASH_MAX_TIMEOUT_MS": longest_command,
        "CLAUDE_CODE_TMPDIR": str(runtime.claude_temp),
        "CLAUDE_ENV_FILE": str(runtime.shell_env_path),
        **runtime.sign_in,
    }


def claude_prompt(rendered: str, spec: ResolvedInvocation) -> str:
    if spec.no_repo:
        where = [
            "- Your current directory is an empty private scratch directory. There is no repository.",
            "- Use the absolute paths in the relevant files and the advisory read-only roots listed above.",
        ]
    else:
        where = [
            f"- Your current directory is {spec.repo_root}, the working root.",
            "- Repository instruction files are not loaded for you. Read AGENTS.md, CLAUDE.md or README.md at the "
            "repository root first when they exist.",
        ]
    lines = [
        "Worker environment:",
        *where,
        "- Nobody can approve a permission request, so a denied tool call stays denied: do not retry it another way, "
        "and report it if it limits the result.",
        "- Shell commands have no network access. Run them in the foreground.",
        "- Put temporary files in $TMPDIR, your private scratch directory. mktemp needs a path there, such as "
        "mktemp \"$TMPDIR/name.XXXXXX\".",
    ]
    if spec.follow_up is not None:
        lines.append(
            "- Long outputs that the earlier run saved to files are gone: run the command again if you need one."
        )
    if spec.tool in READ_ONLY_TOOLS:
        lines.append("- Nothing but $TMPDIR is writable.")
    else:
        lines += [
            "- The repository's git metadata is read-only: read history with git, but do not stage, stash, commit or "
            "edit anything under .git, another worktree's .git, git's hooks directory (wherever core.hooksPath puts "
            "it), git's template directory or a file git's config includes.",
            f"- {DOBBY_DIRNAME}/, .codex/, .agents/, .claude/, .gemini/ and .mcp.json are read-only.",
            "- Claude Code also refuses edits to files that other programs run or take settings from, such as .npmrc, "
            ".envrc, .gitmodules, .pre-commit-config.yaml, .vscode/, .husky/, .cargo/ and .devcontainer/. If the task "
            "needs one changed, do the rest and give the exact change in your result.",
        ]
    return rendered.rstrip() + "\n\n" + "\n".join(lines) + "\n"
