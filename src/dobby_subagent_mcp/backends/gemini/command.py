"""Permissions, settings and argv for one ``agy`` worker run.

The repository is never the workspace: ``agy`` starts MCP servers declared by
its workspace outside the sandbox, even for an untrusted folder. The workspace
is an empty directory and the repository is reachable only through the rules
written here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path

from dobby_subagent_mcp.backends.gemini.runtime import GeminiRuntime
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.git_commands import git_metadata_paths
from dobby_subagent_mcp.models import DOBBY_DIRNAME, READ_ONLY_TOOLS, ResolvedInvocation, ToolName
from dobby_subagent_mcp.paths import system_temp_roots
from dobby_subagent_mcp.safeguards import TOOL_MCP_SERVERS


# Deny every Gemini worker reads and writes in the system temp roots, which
# agy's terminal sandbox otherwise allows: other programs' files live there.
# The worker's TMPDIR is its private scratch directory instead. Set this to
# False to turn the denial off if a toolchain proves unable to work without
# system temp.
DENY_SYSTEM_TEMP_ROOTS = True
# Real toolchain installs, read-only, as (environment variable or None, path
# under the user's home). HOME is private, so tools are pointed back at them.
# Never a cache: every cache is per run, in the scratch directory (see the
# runtime), so nothing a worker writes is used outside its run. Credential
# files that live beside some installs (for example
# ~/.cargo/credentials.toml) are deliberately outside these paths.
_READ_TOOLCHAINS = (
    ("GIT_CONFIG_GLOBAL", ".gitconfig"),
)
_BUILD_TOOLCHAINS = (
    ("UV_PYTHON_INSTALL_DIR", ".local/share/uv/python"),
    ("RUSTUP_HOME", ".rustup"),
    (None, ".cargo/bin"),
)
# Repository directories Codex loads agent configuration from. Mutating runs
# may not write them; see _agent_config_denials.
AGENT_CONFIG_DIRNAMES = (".codex", ".agents")


@dataclass(frozen=True)
class GeminiCommand:
    argv: list[str]
    env_overrides: dict[str, str]


def mcp_servers_for_tool(tool: ToolName, configured: dict[str, dict]) -> dict[str, dict]:
    """Only the integrations this role uses. MCP servers run outside the sandbox."""
    return {name: configured[name] for name in TOOL_MCP_SERVERS[tool] if name in configured}


def _rule(action: str, path: Path) -> str:
    text = str(path)
    if any(character in text for character in "()\n"):
        raise RunnerError(f"agy permission rules cannot express this path: {text!r}")
    return f"{action}({text})"


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _git_metadata_denials(spec: ResolvedInvocation) -> list[str]:
    """Deny writing the git metadata of every writable root that is a git worktree.

    Dobby runs git in the repository after the worker, outside any sandbox,
    so a worker that could edit ``.git/config`` or a hook could run code
    there. Linked worktrees keep their git directories outside the worktree,
    so the paths come from git, not from ``<root>/.git`` alone.
    """
    denied: list[Path] = []
    for root in spec.writable_roots:
        metadata = git_metadata_paths(root)
        if metadata is None:
            if root == spec.repo_root:
                raise RunnerError(
                    f"Could not locate the git metadata of the repository {root}; refusing to grant writes"
                )
            continue
        denied.extend(metadata)
    return [_rule("write_file", path) for path in dict.fromkeys(denied)]


def _run_artifact_denials(spec: ResolvedInvocation) -> list[str]:
    """Deny writing ``.dobby`` in the repository and every writable root.

    Run directories live there, and Dobby reads them back after a run:
    ``get_run`` returns another run's ``result.json`` as written, so a worker
    that could edit it could forge that run's verified result.
    """
    roots = dict.fromkeys([spec.repo_root, *spec.writable_roots])
    return [_rule("write_file", root / DOBBY_DIRNAME) for root in roots]


def _agent_config_denials(spec: ResolvedInvocation) -> list[str]:
    """Deny writing ``.codex`` and ``.agents`` in the repository and every writable root.

    Codex loads a repository's ``.codex/config.toml``, whose MCP servers it
    starts outside its sandbox, and its ``.agents/``. Codex keeps both
    read-only for its own workers, but a later Codex run in the same
    repository would trust what a Gemini worker planted there, such as an
    allowlisted server name redefined to run a shell. Denied whether or not
    the directory exists yet, as ``.dobby`` is.
    """
    roots = dict.fromkeys([spec.repo_root, *spec.writable_roots])
    return [_rule("write_file", root / name) for root in roots for name in AGENT_CONFIG_DIRNAMES]


def _system_temp_denials(granted: Iterable[Path]) -> list[str]:
    """Deny reads and writes in each system temp root that holds no granted root.

    A temp root that holds a granted root (a repository checked out under
    temp, as pytest's ``tmp_path`` is) cannot be denied without denying that
    root too, so it is left out.
    """
    if not DENY_SYSTEM_TEMP_ROOTS:
        return []
    granted_resolved = [root.resolve() for root in granted]
    rules: list[str] = []
    for temp_root in system_temp_roots():
        resolved = temp_root.resolve()
        if any(_within(root, resolved) for root in granted_resolved):
            continue
        rules.extend([_rule("read_file", temp_root), _rule("write_file", temp_root)])
    return rules


def build_gemini_settings(
    spec: ResolvedInvocation,
    runtime: GeminiRuntime,
    mcp_server_names: tuple[str, ...],
) -> tuple[dict[str, object], dict[str, str]]:
    read_only = spec.tool in READ_ONLY_TOOLS
    # The private scratch directory holds the worker's TMPDIR and per-run caches.
    allow: list[str] = [_rule("write_file", runtime.scratch_root)]
    deny: list[str] = []
    env: dict[str, str] = dict(runtime.scratch_env)
    granted = [runtime.scratch_root, *spec.sandbox_roots, *spec.writable_roots, *spec.advisory_read_only_roots]
    if read_only:
        for root in dict.fromkeys([*spec.sandbox_roots, *spec.advisory_read_only_roots]):
            allow.append(_rule("read_file", root))
            deny.append(_rule("write_file", root))
        toolchains = _READ_TOOLCHAINS
    else:
        allow.extend(_rule("write_file", root) for root in spec.writable_roots)
        allow.extend(_rule("read_file", root) for root in spec.advisory_read_only_roots)
        deny.extend(_git_metadata_denials(spec))
        deny.extend(_run_artifact_denials(spec))
        deny.extend(_agent_config_denials(spec))
        toolchains = _READ_TOOLCHAINS + _BUILD_TOOLCHAINS
    for variable, relative in toolchains:
        path = runtime.user_home / relative
        if not path.exists():
            continue
        allow.append(_rule("read_file", path))
        if variable is not None:
            env[variable] = str(path)
    deny.extend(_system_temp_denials(granted))
    if mcp_server_names:
        allow.extend(f"mcp({name}/*)" for name in mcp_server_names)
    else:
        deny.append("mcp(*)")
    settings: dict[str, object] = {
        "agentMode": "",
        "enableTerminalSandbox": True,
        "toolPermission": "proceed-in-sandbox",
        "artifactReviewPolicy": "always-proceed",
        "allowNonWorkspaceAccess": False,
        "permissions": {"allow": allow, "deny": deny},
    }
    return settings, env


def build_gemini_command(
    spec: ResolvedInvocation,
    binary: str,
    runtime: GeminiRuntime,
    schema_path: Path,
    mcp_server_names: tuple[str, ...],
) -> GeminiCommand:
    settings, env = build_gemini_settings(spec, runtime, mcp_server_names)
    write_private_text(runtime.settings_path, json.dumps(settings, indent=2))
    argv = [
        binary,
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--model", spec.model,
        "--effort", spec.reasoning_effort,
        "--json-schema", str(schema_path),
        "--settings", str(runtime.settings_path),
    ]
    return GeminiCommand(argv=argv, env_overrides=env)


def gemini_prompt(rendered: str, spec: ResolvedInvocation, *, subagents: bool) -> str:
    lines = [
        "Worker environment:",
        f"- Your current directory is an empty scratch directory, not the repository. The repository is at "
        f"{spec.repo_root}. Use absolute paths, and `cd` or `git -C` into it for commands.",
        "- Repository instruction files are not loaded for you. Read AGENTS.md, CLAUDE.md or README.md at the "
        "repository root first when they exist.",
        "- Only the roots listed above are accessible. A denied tool call can end your turn with no answer, so "
        "do not try paths outside them and never ask to bypass the sandbox.",
        "- Shell commands have no network access.",
        "- Put temporary files in $TMPDIR, your private scratch directory. The system temp directories are "
        "not accessible.",
    ]
    if spec.tool not in READ_ONLY_TOOLS:
        lines.append(
            "- The repository's git metadata is read-only: read history with git, but do not stage, stash, "
            "commit or edit anything under .git."
        )
        lines.append(f"- {DOBBY_DIRNAME}/ holds Dobby's run records and is read-only.")
        lines.append("- .codex/ and .agents/ hold agent configuration and are read-only.")
    if not subagents:
        lines.append("- Do not use subagents.")
    return rendered.rstrip() + "\n\n" + "\n".join(lines) + "\n"


def stdin_payload(prompt: str) -> bytes:
    return (json.dumps({"event": "user", "message": {"content": prompt}}) + "\n").encode("utf-8")
