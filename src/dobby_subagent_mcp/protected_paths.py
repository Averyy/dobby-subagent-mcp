"""Protected paths beyond the fixed names each backend lists: git's hooks and config, worktrees, link targets.

git runs hooks from the directory ``core.hooksPath`` names and reads every
config file an include names, and either can lie in a writable root (husky
keeps its hooks in ``.husky/_``, which git ignores). Another worktree of the
repository can lie in one too (``.worktrees/feat``), with its own ``.git``
file and its own copy of a relative hooks path. A protected path that is a
symlink, or lies below one, reaches a file elsewhere: agy matches its rules
after resolving links, and detection compares what it finds at the path. The
Codex profile, the Gemini and Claude rules and detection all add what this
finds, when the run starts or the snapshot is taken: a worker that re-points a link
afterwards is left to detection, which compares the path as configured.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import os
from pathlib import Path
from typing import NamedTuple
import unicodedata

from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.git_commands import git_code_paths as _git_code_paths
from dobby_subagent_mcp.git_commands import git_metadata_paths, git_worktrees
from dobby_subagent_mcp.models import DOBBY_DIRNAME, ResolvedInvocation

# Repository paths agents load configuration from and act on outside any
# sandbox: Codex starts the MCP servers of .codex/config.toml and reads
# .agents/; Claude Code runs the hooks of .claude/settings.json and starts the
# project MCP servers of .mcp.json; Gemini CLI does both from
# .gemini/settings.json once the folder is trusted. Mutating runs may not
# write them; see _agent_config_paths.
AGENT_CONFIG_NAMES = (".codex", ".agents", ".claude", ".gemini", ".mcp.json")


def folded_parts(path: Path) -> tuple[str, ...]:
    """``path``'s components as a case- and normalisation-insensitive file system compares them."""
    return tuple(unicodedata.normalize("NFC", part).casefold() for part in path.parts)


def is_within(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or lies below it, compared as a case-insensitive volume compares names.

    On a case-sensitive volume this can call two distinct paths one, which
    only ever protects more.
    """
    folded_root = folded_parts(root)
    return folded_parts(path)[: len(folded_root)] == folded_root


def within_any(path: Path, roots: Iterable[Path]) -> bool:
    return any(is_within(path, root) for root in roots)


def resolved_target(path: Path, write_roots: Sequence[Path]) -> Path | None:
    """Where ``path`` leads through symlinks in any component, when that is elsewhere inside one of ``write_roots``.

    ``os.path.realpath`` only ``lstat``s and reads links: nothing is opened,
    so a FIFO cannot block it, and a link loop ends it. A missing final
    component is kept as named, so a path not created yet below a linked
    directory resolves too.
    """
    target = Path(os.path.realpath(path))
    if target == Path(os.path.normpath(path)) or not within_any(target, write_roots):
        return None
    return target


class GitPaths(NamedTuple):
    """What ``git_paths`` found inside the writable roots."""

    # The `.git` entry of each worktree of the repositories: a linked
    # worktree's `.git` file names its git directory, so rewriting it points
    # the user's next git command there at config a worker wrote. A main
    # worktree's is its whole git directory, so detection compares only the
    # entry itself.
    worktree_entries: list[Path]
    # git's hooks directories, config files and template directories.
    code: list[Path]


def git_paths(git_roots: Iterable[Path], write_roots: Sequence[Path]) -> GitPaths:
    """What git reads or runs for each of ``git_roots`` in a worktree, and for every other worktree of its repository.

    For each root and each worktree ``git worktree list`` names for it: the
    worktree's ``.git`` entry and ``git_commands.git_code_paths``, which
    resolves a relative hooks path against that worktree's own top level.
    Each as configured and as it resolves now, kept when it lies inside one
    of ``write_roots``.

    Another worktree inside the ``.dobby`` of one of ``write_roots``, as
    configured or as it resolves, is left out: its ``.git`` entry and code
    paths alike. Those are Dobby's isolated builds (``.dobby/worktrees/<task
    id>``), which Dobby creates and removes while other runs in the
    repository are going on, so comparing them would fail those runs. Every
    provider keeps ``.dobby`` read-only for every worker without ``danger``,
    so no such worker can reach them. Each of ``git_roots`` is looked up
    whatever it is, so an isolated run keeps its own worktree protected.
    """
    entries: list[Path] = []
    code: list[Path] = []
    looked_up: set[str] = set()
    dobby_directories = [root / DOBBY_DIRNAME for root in write_roots]

    def reached(path: Path) -> list[Path]:
        candidates = (Path(os.path.normpath(path)), Path(os.path.realpath(path)))
        return [candidate for candidate in candidates if within_any(candidate, write_roots)]

    def isolated_build(worktree: Path) -> bool:
        candidates = (Path(os.path.normpath(worktree)), Path(os.path.realpath(worktree)))
        return any(within_any(candidate, dobby_directories) for candidate in candidates)

    def look_up(directory: Path) -> bool:
        looked_up.add(os.path.realpath(directory))
        found = _git_code_paths(directory)
        for path in found or ():
            code.extend(reached(path))
        return found is not None

    for root in dict.fromkeys(git_roots):
        if not look_up(root):
            continue
        for worktree in git_worktrees(root):
            if isolated_build(worktree):
                continue
            entries.extend(reached(worktree / ".git"))
            if os.path.realpath(worktree) not in looked_up:
                look_up(worktree)
    return GitPaths(worktree_entries=list(dict.fromkeys(entries)), code=list(dict.fromkeys(code)))


def refuse_paths_holding_a_root(paths: Iterable[Path], write_roots: Sequence[Path]) -> None:
    """Refuse a run in which a path to protect holds a whole writable root, such as ``core.hooksPath = .``.

    No rule could keep a worker out of it without taking away the root.
    """
    for path in paths:
        for root in write_roots:
            if is_within(root, path):
                raise RunnerError(
                    f"git runs code from {path} (a hooks directory, config file or template directory), which "
                    f"holds the writable root {root}: a worker could plant code there that git would run outside "
                    "any sandbox, so Dobby did not start the run. Move core.hooksPath, init.templateDir or the "
                    "include out of the root, or drop the root."
                )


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
    a later Codex run in the same repository would trust what another worker
    planted there, such as an allowlisted server name redefined to run a
    shell; Claude Code and Gemini CLI would run a planted hook or MCP server
    the same way. Denied whether or not the path exists yet, as ``.dobby`` is.
    """
    roots = dict.fromkeys([spec.repo_root, *spec.writable_roots])
    return [root / name for root in roots for name in AGENT_CONFIG_NAMES]


def worker_protected_paths(spec: ResolvedInvocation, write_roots: list[Path]) -> list[Path]:
    """Every path a mutating Gemini or Claude worker must not write, for its backend's own deny rules.

    The fixed ones (git metadata, ``.dobby``, agent configuration), then
    other worktrees' ``.git`` entries and git's hooks directories, config
    files and template directories where a writable root reaches them
    (``git_paths``), then where any of these leads through
    a symlink inside a writable root: links are resolved before a rule is
    matched, so a rule for ``<repo>/.claude`` alone does not stop a write to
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
