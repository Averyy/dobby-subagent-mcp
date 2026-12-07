"""Permissions, settings and argv for one ``agy`` worker run.

The repository is never the workspace: ``agy`` starts MCP servers declared by
its workspace outside the sandbox, even for an untrusted folder. The workspace
is an empty directory and the repository is reachable only through the rules
written here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path

from dobby_subagent_mcp.backends.gemini.runtime import GeminiRuntime
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.git_commands import git_metadata_paths
from dobby_subagent_mcp.models import DOBBY_DIRNAME, READ_ONLY_TOOLS, ResolvedInvocation, ToolName
from dobby_subagent_mcp.paths import system_temp_roots
from dobby_subagent_mcp.protected_paths import (
    folded_parts,
    git_paths,
    refuse_paths_holding_a_root,
    resolved_target,
    within_any,
)
from dobby_subagent_mcp.review_scope import SCOPE_DIRNAME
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
# Repository paths agents load configuration from and act on outside any
# sandbox: Codex starts the MCP servers of .codex/config.toml and reads
# .agents/; Claude Code runs the hooks of .claude/settings.json and starts the
# project MCP servers of .mcp.json; Gemini CLI does both from
# .gemini/settings.json once the folder is trusted. Mutating runs may not
# write them; see _agent_config_paths.
AGENT_CONFIG_NAMES = (".codex", ".agents", ".claude", ".gemini", ".mcp.json")
# Single non-ASCII code points a case-insensitive APFS volume treats as ASCII
# text, by that text. Unicode's full case folding maps LATIN SMALL LETTER
# LONG S and KELVIN SIGN onto one letter, and the sharp s and the Latin
# ligatures onto two or three; GREEK QUESTION MARK and GREEK VARIA decompose
# canonically to `;` and a backtick, and APFS ignores normalisation too. A
# probe on macOS 26 compared each of the 154,935 assigned code points (by
# inode) with every printable ASCII character, every two- and three-letter
# sequence (full case folding never yields more than three) and the empty
# string, and found exactly these, and no code point the volume ignores.
_FOLDED_SPELLINGS: dict[str, tuple[str, ...]] = {
    "s": ("\u017f",),
    "k": ("\u212a",),
    "ss": ("\u00df", "\u1e9e"),
    "st": ("\ufb05", "\ufb06"),
    "ff": ("\ufb00",),
    "fi": ("\ufb01",),
    "fl": ("\ufb02",),
    "ffi": ("\ufb03",),
    "ffl": ("\ufb04",),
    ";": ("\u037e",),
    "`": ("\u1fef",),
}
_FOLDS = {character: text for text, characters in _FOLDED_SPELLINGS.items() for character in characters}
# The most write_file denials of protected paths one run may carry. A normal
# run needs 488 per writable root; a writable root nested inside another
# multiplies that by the spellings of every component between them.
MAX_PROTECTED_PATH_RULES = 4096


@dataclass(frozen=True)
class GeminiCommand:
    argv: list[str]
    env_overrides: dict[str, str]


def mcp_servers_for_tool(tool: ToolName, configured: dict[str, dict]) -> dict[str, dict]:
    """Only the integrations this role uses. MCP servers run outside the sandbox."""
    return {name: configured[name] for name in TOOL_MCP_SERVERS[tool] if name in configured}


def expressible(path: Path) -> bool:
    """Whether an agy permission rule can name ``path``: ``action(path)`` has no way to quote one."""
    return not any(character in str(path) for character in "()\n")


def _rule(action: str, path: Path) -> str:
    if not expressible(path):
        raise RunnerError(f"agy permission rules cannot express this path: {str(path)!r}")
    return f"{action}({path})"


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _git_metadata_paths(spec: ResolvedInvocation) -> list[Path]:
    """The git metadata of every writable root: ``<root>/.git``, and a worktree's git directories.

    Dobby runs git in the repository after the worker, outside any sandbox,
    so a worker that could edit ``.git/config`` or a hook could run code
    there. Linked worktrees keep their git directories outside the worktree,
    so the paths come from git, not from ``<root>/.git`` alone. A root that
    is no git worktree keeps ``<root>/.git`` denied too: a ``.git/config``
    planted there would run in the user's next git command in it.
    """
    denied: list[Path] = []
    for root in spec.writable_roots:
        metadata = git_metadata_paths(root)
        if metadata is None and root == spec.repo_root:
            raise RunnerError(f"Could not locate the git metadata of the repository {root}; refusing to grant writes")
        denied.extend(metadata or (root / ".git",))
    return denied


def _run_artifact_paths(spec: ResolvedInvocation) -> list[Path]:
    """``.dobby`` in the repository and every writable root.

    Run directories live there, and Dobby reads them back after a run:
    ``get_run`` returns another run's ``result.json`` as written, so a worker
    that could edit it could forge that run's verified result.
    """
    roots = dict.fromkeys([spec.repo_root, *spec.writable_roots])
    return [root / DOBBY_DIRNAME for root in roots]


def _agent_config_paths(spec: ResolvedInvocation) -> list[Path]:
    """Each of AGENT_CONFIG_NAMES in the repository and every writable root.

    Codex keeps ``.codex`` and ``.agents`` read-only for its own workers, but
    a later Codex run in the same repository would trust what a Gemini worker
    planted there, such as an allowlisted server name redefined to run a
    shell; Claude Code and Gemini CLI would run a planted hook or MCP server
    the same way. Denied whether or not the path exists yet, as ``.dobby`` is.
    """
    roots = dict.fromkeys([spec.repo_root, *spec.writable_roots])
    return [root / name for root in roots for name in AGENT_CONFIG_NAMES]


def _folded_ascii(text: str) -> str | None:
    """``text`` as a case-insensitive volume folds it, or None when that would not be ASCII."""
    folded: list[str] = []
    for character in text:
        if character.isascii():
            folded.append(character.lower())
        elif character in _FOLDS:
            folded.append(_FOLDS[character])
        else:
            return None
    return "".join(folded)


def _spell(folded: str) -> Iterator[str]:
    """Every string a case-insensitive APFS volume folds to ``folded``, lower-case ASCII, in a fixed order.

    Each position takes the letter in either case, or any character of
    ``_FOLDED_SPELLINGS`` whose text starts there, which consumes all of
    that text: ``ss`` is ``ss``, ``sS``, ``ſs`` ... or ``ß``. Depth first,
    with a stack rather than recursion, so a path of any length is spelled
    lazily, one spelling at a time.
    """
    # (spelling so far, how much of `folded` it covers), the next to extend last.
    stack = [("", 0)]
    while stack:
        prefix, position = stack.pop()
        if position == len(folded):
            yield prefix
            continue
        rest = folded[position:]
        starts = [(character, 1) for character in dict.fromkeys((rest[0], rest[0].upper()))]
        starts.extend(
            (character, len(text))
            for text, characters in _FOLDED_SPELLINGS.items()
            if rest.startswith(text)
            for character in characters
        )
        stack.extend((prefix + start, position + consumed) for start, consumed in reversed(starts))


def _spellings(text: str) -> Iterator[str] | None:
    """Every spelling of ``text`` a case-insensitive APFS volume treats as the same name, ``text`` first.

    None when ``text`` holds a non-ASCII character outside ``_FOLDS``:
    Unicode case folding and normalisation give those spellings this does
    not enumerate.
    """
    folded = _folded_ascii(text)
    if folded is None:
        return None
    return _with_own_first(text, _spell(folded))


def _with_own_first(text: str, spellings: Iterator[str]) -> Iterator[str]:
    yield text
    yield from (spelling for spelling in spellings if spelling != text)


def _protected_path_denials(denied: Iterable[Path], write_roots: Iterable[Path]) -> list[str]:
    """Deny writing each of ``denied`` in every spelling a write-allowed root lets through.

    agy's file tools match permission rules case-sensitively and without
    globs, while a macOS volume is usually case-insensitive: a rule for
    ``<repo>/.git`` does not stop its file tool writing ``<repo>/.Git/hooks``,
    which is the real hook directory. agy resolves ``..`` and symlinks first,
    and denies a path no allow rule matches, so only the components below a
    write-allowed root can be respelled. Each denied path inside such a root
    is therefore denied in every spelling of those components. One under
    another denied path in the same root needs none: every spelling of it
    lies under a denied spelling of that path. A path outside every
    write-allowed root, such as a linked worktree's git directory, keeps its
    one exact rule. The shell sandbox gets the same rules, which it already
    applies case-insensitively.
    """
    exact = list(dict.fromkeys(denied))
    # (write-allowed root, the denied path inside it, the spellings of the part below the root)
    expansions: list[tuple[Path, Path, Iterator[str]]] = []
    for root in dict.fromkeys(write_roots):
        folded_root = folded_parts(root)
        tails: dict[tuple[str, ...], tuple[str, ...]] = {}
        for path in exact:
            folded = folded_parts(path)
            if folded[: len(folded_root)] == folded_root:
                tails.setdefault(folded[len(folded_root):], path.parts[len(root.parts):])
        for folded_tail, tail in tails.items():
            if any(folded_tail[:index] in tails for index in range(len(folded_tail))):
                continue
            spellings = _spellings("/".join(tail))
            if spellings is None:
                raise RunnerError(
                    f"agy permission rules cannot cover every spelling of {root.joinpath(*tail)}: "
                    f"a name below the writable root {root} holds a non-ASCII character Dobby cannot respell"
                )
            expansions.append((root, root.joinpath(*tail), spellings))
    rules = dict.fromkeys(_rule("write_file", path) for path in exact)
    for root, path, spellings in expansions:
        for spelling in spellings:
            rules[_rule("write_file", root / spelling)] = None
            if len(rules) > MAX_PROTECTED_PATH_RULES:
                raise RunnerError(
                    "Protecting every letter-case spelling of git metadata, .dobby, agent configuration and "
                    f"git's hooks and config in this run's writable roots would take more than "
                    f"{MAX_PROTECTED_PATH_RULES} agy permission rules, so Dobby did not start the run. Each "
                    "letter below a writable root doubles them: a writable root nested inside another, or a "
                    "protected path deep inside one (a hooks directory, an included config file, or another "
                    "worktree's .git, such as .worktrees/feat/.git), multiplies them. Drop nested or surplus "
                    f"extra_roots, or keep such paths near the root. The limit was reached at {path}."
                )
    return list(rules)


def _protected_paths(spec: ResolvedInvocation, write_roots: list[Path]) -> list[Path]:
    """Every path a mutating worker must not write, before ``_protected_path_denials`` respells them.

    The fixed ones (git metadata, ``.dobby``, agent configuration), then
    other worktrees' ``.git`` entries and git's hooks directories, config
    files and template directories where a writable root reaches them
    (``protected_paths.git_paths``), then where any of these leads through
    a symlink inside a writable root: agy resolves links before it matches a
    rule, so a rule for ``<repo>/.claude`` alone does not stop a write to
    the ``cfg/claude`` it links to.
    """
    fixed = [*_git_metadata_paths(spec), *_run_artifact_paths(spec), *_agent_config_paths(spec)]
    found = git_paths(spec.writable_roots, write_roots)
    code = [path for path in found.code if not within_any(path, fixed)]
    refuse_paths_holding_a_root(code, write_roots)
    entries = [path for path in found.worktree_entries if not within_any(path, fixed)]
    protected = [*fixed, *entries, *code]
    targets = [resolved_target(path, write_roots) for path in protected]
    return list(dict.fromkeys([*protected, *(target for target in targets if target is not None)]))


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
    # Not a no-repo run's named files: one in a system temp directory is refused
    # before the run, and a single file never lifts a whole directory's denial.
    granted = [
        runtime.scratch_root,
        *spec.sandbox_roots,
        *spec.writable_roots,
        *spec.advisory_read_only_roots,
    ]
    if read_only:
        for path in dict.fromkeys([*spec.sandbox_roots, *spec.advisory_read_only_roots, *spec.named_files]):
            allow.append(_rule("read_file", path))
            deny.append(_rule("write_file", path))
        toolchains = _READ_TOOLCHAINS
    else:
        allow.extend(_rule("write_file", root) for root in spec.writable_roots)
        allow.extend(_rule("read_file", root) for root in spec.advisory_read_only_roots)
        # The scratch root holds no protected path, but every write-allowed
        # root is checked rather than assuming so.
        write_roots = [runtime.scratch_root, *spec.writable_roots]
        deny.extend(_protected_path_denials(_protected_paths(spec, write_roots), write_roots))
        toolchains = _READ_TOOLCHAINS + _BUILD_TOOLCHAINS
    for variable, relative in toolchains:
        path = runtime.user_home / relative
        if not path.exists():
            continue
        allow.append(_rule("read_file", path))
        if variable is not None:
            env[variable] = str(path)
    if spec.review_scope is not None:
        # A review with base reads Dobby's scope file: the one path inside
        # the private runtime a worker may read, and never write.
        scope_directory = runtime.private_root / SCOPE_DIRNAME
        allow.append(_rule("read_file", scope_directory))
        deny.append(_rule("write_file", scope_directory))
    if runtime.conversation_workspace is not None:
        # agy's workspace for this follow-up, which other follow-ups of the
        # conversation share and agy loads configuration from: never written.
        deny.append(_rule("write_file", runtime.conversation_workspace))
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
    output_schema: str,
    mcp_server_names: tuple[str, ...],
) -> GeminiCommand:
    settings, env = build_gemini_settings(spec, runtime, mcp_server_names)
    write_private_text(runtime.settings_path, json.dumps(settings, indent=2))
    # agy reads its own private copy. The run record's copy lies in the
    # repository's .dobby/, which a worker's rules only deny, and only for a
    # mutating run; the private root is outside every write-allowed root.
    write_private_text(runtime.output_schema_path, output_schema)
    argv = [
        binary,
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--model", spec.model,
        "--effort", spec.reasoning_effort,
        "--json-schema", str(runtime.output_schema_path),
        "--settings", str(runtime.settings_path),
    ]
    if spec.follow_up is not None:
        # A continue_run follow-up resumes the conversation the runner restored
        # into this run's own private HOME; everything above is this run's,
        # worked out again as for a new one. agy resumes in place, so only
        # that private copy changes.
        argv += ["--conversation", spec.follow_up.session_id]
    return GeminiCommand(argv=argv, env_overrides=env)


def gemini_prompt(rendered: str, spec: ResolvedInvocation, *, subagents: bool) -> str:
    if spec.no_repo:
        where = [
            "- Your current directory is an empty private scratch directory. There is no repository.",
            "- Use the absolute paths in the relevant files and the advisory read-only roots listed above.",
            "- Only those files and folders are accessible, and listing or searching the folder that holds a named "
            "file is denied, so do not try. A denied tool call can end your turn with no answer, so do not try other "
            "paths and never ask to bypass the sandbox.",
        ]
    else:
        where = [
            f"- Your current directory is an empty scratch directory, not the repository. The repository is at "
            f"{spec.repo_root}. Use absolute paths, and `cd` or `git -C` into it for commands.",
            "- Repository instruction files are not loaded for you. Read AGENTS.md, CLAUDE.md or README.md at the "
            "repository root first when they exist.",
            "- Only the roots listed above are accessible. A denied tool call can end your turn with no answer, so "
            "do not try paths outside them and never ask to bypass the sandbox.",
        ]
    lines = [
        "Worker environment:",
        *where,
        "- Shell commands have no network access.",
        "- Put temporary files in $TMPDIR, your private scratch directory. The system temp directories are "
        "not accessible.",
    ]
    if spec.follow_up is not None:
        lines.append(
            "- In this follow-up your current directory is read-only, and the temporary directory of an earlier "
            "turn is gone: use $TMPDIR."
        )
    if spec.tool not in READ_ONLY_TOOLS:
        lines.append(
            "- The repository's git metadata is read-only: read history with git, but do not stage, stash, "
            "commit or edit anything under .git, another worktree's .git, git's hooks directory (wherever "
            "core.hooksPath puts it), git's template directory or a file git's config includes."
        )
        lines.append(f"- {DOBBY_DIRNAME}/ holds Dobby's run records and is read-only.")
        lines.append(
            "- .codex/, .agents/, .claude/, .gemini/ and .mcp.json hold agent configuration and are read-only."
        )
    if not subagents:
        lines.append("- Do not use subagents.")
    return rendered.rstrip() + "\n\n" + "\n".join(lines) + "\n"


def stdin_payload(prompt: str) -> bytes:
    return (json.dumps({"event": "user", "message": {"content": prompt}}) + "\n").encode("utf-8")
