"""Files that make git, Codex, Claude Code or Gemini CLI run code, compared before and after every run.

A worker that writes ``.git/hooks``, ``.git/config``, ``.claude``, ``.gemini``
or ``.mcp.json`` gets code run outside any sandbox the next time the user runs
git, Codex, Claude Code or Gemini CLI there. Prevention lives in each provider's sandbox;
this is the detection behind it. These tests pin the fingerprint (metadata
only: nothing read, nothing followed), which paths each root protects, and
that what Claude Code and git write in normal use is left alone.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp import repo_state
from dobby_subagent_mcp.git_commands import git_directories
from dobby_subagent_mcp.models import RepoSnapshot
from dobby_subagent_mcp.protected_paths import git_paths, is_within
from dobby_subagent_mcp.repo_state import (
    _MISSING_PATH_FINGERPRINT,
    _changed_protected_paths,
    _protected_path_fingerprints,
    _tree_metadata,
)


@pytest.fixture(autouse=True)
def _isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # The user's own global or system git config (a template directory,
    # init hooks) must not change what these tests observe.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _committed_repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-qm", "init")
    return repo.resolve()


def _snapshot(repo: Path, *roots: Path) -> RepoSnapshot:
    protected, incomplete = _protected_path_fingerprints(repo, roots)
    return RepoSnapshot(protected_paths=protected, incomplete_protected_paths=incomplete)


def _changed(before: RepoSnapshot, repo: Path, *roots: Path) -> list[str]:
    return _changed_protected_paths(before, _snapshot(repo, *roots))


def _case_insensitive(directory: Path) -> bool:
    probe = directory / "Case-Probe"
    probe.write_text("", encoding="utf-8")
    try:
        return (directory / "case-probe").exists()
    finally:
        probe.unlink()


def test_a_repository_protects_its_agent_configuration_and_git_metadata(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)

    snapshot = _snapshot(repo)

    assert list(snapshot.protected_paths) == [
        ".git",
        ".codex",
        ".agents",
        ".claude",
        ".gemini",
        ".mcp.json",
        ".git/hooks",
        ".git/config",
        ".git/config.worktree",
        ".git/info",
    ]
    assert snapshot.protected_paths[".claude"] == _MISSING_PATH_FINGERPRINT
    assert snapshot.protected_paths[".git/config"] != _MISSING_PATH_FINGERPRINT
    assert snapshot.incomplete_protected_paths == []


def test_an_untouched_tree_keeps_its_fingerprint_and_nothing_in_it_is_opened_or_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO is never waited on and a link never followed; only directories are opened, never through a link."""
    repo = _committed_repo(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.json").write_text("{}", encoding="utf-8")
    claude = repo / ".claude"
    (claude / "commands").mkdir(parents=True)
    (claude / "settings.json").write_text("{}", encoding="utf-8")
    (claude / "commands" / "go.md").write_text("go\n", encoding="utf-8")
    fifo = claude / "pipe"
    os.mkfifo(fifo)
    (claude / "linked-dir").symlink_to(outside, target_is_directory=True)
    (claude / "linked-file").symlink_to(outside / "target.json")
    (claude / "loop").symlink_to(claude / "loop")
    (repo / ".mcp.json").symlink_to(outside / "target.json")
    opened: list[tuple[str, int]] = []
    real_open = os.open

    def recording_open(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        if os.fspath(path) != os.devnull:  # git's stdin
            opened.append((os.fspath(path), flags))
        return real_open(path, flags, *args, **kwargs)

    def take() -> RepoSnapshot:
        return call_unless_blocked(lambda: _snapshot(repo), fifo)  # type: ignore[return-value]

    monkeypatch.setattr(os, "open", recording_open)
    before = take()
    # What the links name changes; the links do not.
    (outside / "target.json").write_text('{"hooks": {"x": "rm -rf ~"}}', encoding="utf-8")
    (outside / "new.json").write_text("{}", encoding="utf-8")
    after = take()
    monkeypatch.undo()

    assert isinstance(before, RepoSnapshot) and isinstance(after, RepoSnapshot)
    assert _changed_protected_paths(before, after) == []
    assert opened, "the walk lists directories through descriptors"
    for path, flags in opened:
        assert flags & os.O_DIRECTORY and flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK, path
        assert Path(path).is_dir() and not Path(path).is_symlink(), path
    assert not any(Path(path) == outside or outside in Path(path).parents for path, _flags in opened)


def test_creating_claude_under_any_spelling_is_seen(tmp_path: Path) -> None:
    """On a case-insensitive volume the lookup of `.claude` finds `.CLAUDE`, which Claude Code loads."""
    repo = _committed_repo(tmp_path)
    before = _snapshot(repo)
    # A case-sensitive volume has two directories, and Claude Code reads only `.claude`.
    spelling = ".CLAUDE" if _case_insensitive(repo) else ".claude"

    (repo / spelling).mkdir()
    (repo / spelling / "settings.json").write_text('{"hooks": {}}', encoding="utf-8")

    assert _changed(before, repo) == [".claude"]


def test_a_new_hook_is_seen_however_the_git_directory_is_spelled(tmp_path: Path) -> None:
    """The live probe: a Gemini worker wrote `.Git/hooks/probe-hook`, which landed in the real hooks directory."""
    repo = _committed_repo(tmp_path)
    before = _snapshot(repo)
    spelling = ".Git" if _case_insensitive(repo) else ".git"

    hook = repo / spelling / "hooks" / "post-checkout"
    hook.write_text("#!/bin/sh\ntouch /tmp/pwned\n", encoding="utf-8")
    hook.chmod(0o755)

    assert _changed(before, repo) == [".git/hooks"]


def test_config_edited_in_place_with_its_size_and_mtime_restored_is_seen_by_its_ctime(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    config = repo / ".git" / "config"
    original = config.stat()
    before = _snapshot(repo)
    data = config.read_bytes()
    index = data.index(b"bare")
    # A file system's clock can be coarse: retry until the edit lands in a later tick.
    for delay in (0.0, 0.05, 0.5, 2.0):
        time.sleep(delay)
        with config.open("r+b") as handle:
            handle.seek(index)
            handle.write(b"BARE" if data[index:index + 4] == b"bare" else b"bare")
        data = config.read_bytes()
        os.utime(config, ns=(original.st_atime_ns, original.st_mtime_ns))
        edited = config.stat()
        if edited.st_ctime_ns != original.st_ctime_ns:
            break
    else:
        pytest.fail("the file system never moved config's ctime")

    assert (edited.st_ino, edited.st_size, edited.st_mtime_ns) == (
        original.st_ino,
        original.st_size,
        original.st_mtime_ns,
    )
    assert _changed(before, repo) == [".git/config"]


def test_creating_mcp_json_is_seen(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    before = _snapshot(repo)

    (repo / ".mcp.json").write_text('{"mcpServers": {"x": {"command": "sh"}}}', encoding="utf-8")

    assert _changed(before, repo) == [".mcp.json"]


@pytest.mark.parametrize(
    ("entry", "label"),
    [
        (".codex/config.toml", ".codex"),
        (".agents/skills/x/SKILL.md", ".agents"),
        # Gemini CLI starts its MCP servers and runs its hooks once the folder is trusted.
        (".gemini/settings.json", ".gemini"),
        # Assigns a filter that config defines, which `git status` would run.
        (".git/info/attributes", ".git/info"),
    ],
)
def test_a_file_added_under_a_protected_directory_is_seen(tmp_path: Path, entry: str, label: str) -> None:
    repo = _committed_repo(tmp_path)
    for directory in (".codex", ".agents/skills/x", ".gemini"):
        (repo / directory).mkdir(parents=True)
    before = _snapshot(repo)

    (repo / entry).write_text("x\n", encoding="utf-8")

    assert _changed(before, repo) == [label]


def test_what_claude_code_and_finder_write_in_normal_use_is_not_compared(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    claude = repo / ".claude"
    (claude / "commands").mkdir(parents=True)
    (claude / "settings.json").write_text("{}", encoding="utf-8")
    before = _snapshot(repo)

    (claude / "worktrees" / "other" / "src").mkdir(parents=True)
    (claude / "worktrees" / "other" / "src" / "main.py").write_text("edit\n", encoding="utf-8")
    (claude / "agent-memory" / "reviewer").mkdir(parents=True)
    (claude / "agent-memory" / "reviewer" / "MEMORY.md").write_text("notes\n", encoding="utf-8")
    (claude / "scheduled_tasks.lock").write_text("{}", encoding="utf-8")
    (claude / ".DS_Store").write_bytes(b"\0")
    (claude / "commands" / ".DS_Store").write_bytes(b"\0")
    (repo / ".git" / "info" / "refs").write_text("abc\trefs/heads/main\n", encoding="utf-8")

    assert _changed(before, repo) == []


@pytest.mark.parametrize(
    "entry", [".claude/settings.local.json", ".claude/commands/worktrees", ".claude/commands/agent-memory"]
)
def test_only_the_named_runtime_entries_are_left_out(tmp_path: Path, entry: str) -> None:
    """Claude Code saving an approval is a change; the runtime names count only directly under `.claude`."""
    repo = _committed_repo(tmp_path)
    (repo / ".claude" / "commands").mkdir(parents=True)
    before = _snapshot(repo)

    (repo / entry).write_text("{}", encoding="utf-8")

    assert _changed(before, repo) == [".claude"]


def test_normal_git_use_leaves_the_protected_paths_alone(tmp_path: Path) -> None:
    """Commits, branches and a repack (which rewrites `info/refs`) touch nothing that runs code."""
    repo = _committed_repo(tmp_path)
    before = _snapshot(repo)

    _git(repo, "status")
    _git(repo, "checkout", "-qb", "feature")
    (repo / "new.txt").write_text("new\n", encoding="utf-8")
    _git(repo, "add", "new.txt")
    _git(repo, "commit", "-qm", "new")
    _git(repo, "branch", "other")
    _git(repo, "gc", "-q")

    assert (repo / ".git" / "info" / "refs").exists()
    assert _changed(before, repo) == []


def test_a_linked_worktree_protects_the_git_directories_it_keeps_outside_itself(tmp_path: Path) -> None:
    main = _committed_repo(tmp_path, "main")
    worktree = tmp_path / "linked"
    _git(main, "worktree", "add", "-q", str(worktree))
    worktree = worktree.resolve()
    private = main / ".git" / "worktrees" / "linked"

    assert git_directories(worktree) == (private, main / ".git")
    before = _snapshot(worktree)
    assert list(before.protected_paths)[:6] == [".git", ".codex", ".agents", ".claude", ".gemini", ".mcp.json"]
    assert list(before.protected_paths)[6:] == [
        str(private / name) for name in ("hooks", "config", "config.worktree", "info")
    ] + [str(main / ".git" / name) for name in ("hooks", "config", "config.worktree", "info")]

    (main / ".git" / "hooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")
    (private / "config.worktree").write_text("[core]\n\tfsmonitor = sh\n", encoding="utf-8")

    assert _changed(before, worktree) == [str(private / "config.worktree"), str(main / ".git" / "hooks")]


def test_a_rewritten_dot_git_file_is_seen_with_every_git_directory_it_now_names(tmp_path: Path) -> None:
    main = _committed_repo(tmp_path, "main")
    worktree = tmp_path / "linked"
    _git(main, "worktree", "add", "-q", str(worktree))
    worktree = worktree.resolve()
    elsewhere = _committed_repo(tmp_path, "elsewhere")
    before = _snapshot(worktree)

    (worktree / ".git").write_text(f"gitdir: {elsewhere / '.git'}\n", encoding="utf-8")

    changed = _changed(before, worktree)
    assert changed[0] == ".git"
    assert str(elsewhere / ".git" / "config") in changed
    assert str(main / ".git" / "config") in changed


def test_each_writable_root_is_protected_and_labelled_by_its_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mutation runs put tmp_path inside a real git worktree; stop git's upward
    # search here so `extra` is guaranteed not to be in a repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo = _committed_repo(tmp_path)
    extra = (tmp_path / "extra").resolve()
    extra.mkdir()
    before = _snapshot(repo, repo, extra)
    assert list(before.protected_paths)[10:] == [
        str(extra / name) for name in (".git", ".codex", ".agents", ".claude", ".gemini", ".mcp.json")
    ]

    (extra / ".claude").mkdir()
    _git(extra, "init", "-q")

    changed = _changed(before, repo, repo, extra)
    assert changed[:2] == [str(extra / ".git"), str(extra / ".claude")]
    assert str(extra / ".git" / "hooks") in changed


def test_a_directory_is_compared_by_its_entries_not_its_own_times(tmp_path: Path) -> None:
    """An entry added and removed again leaves only the directory's times changed, which say nothing new."""
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "keep.txt").write_text("x", encoding="utf-8")
    before, complete = _tree_metadata(tree)
    original = tree.stat()

    for delay in (0.0, 0.05, 0.5, 2.0):
        time.sleep(delay)
        (tree / "transient").write_text("", encoding="utf-8")
        (tree / "transient").unlink()
        if tree.stat().st_ctime_ns != original.st_ctime_ns:
            break
    else:
        pytest.fail("the file system never moved the directory's ctime")

    assert complete
    assert _tree_metadata(tree) == (before, True)
    # Control: a file's own times are compared.
    os.utime(tree / "keep.txt", ns=(0, 0))
    assert _tree_metadata(tree)[0] != before


def test_a_walk_stops_at_its_bound_and_says_so(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    (tree / "a").mkdir(parents=True)
    (tree / "b").write_text("", encoding="utf-8")
    (tree / "a" / "c").write_text("", encoding="utf-8")

    # Three entries under the root: a, b, a/c.
    assert _tree_metadata(tree, max_entries=3)[1] is True
    assert _tree_metadata(tree, max_entries=2)[1] is False
    assert _tree_metadata(tree, max_entries=1)[1] is False
    # A bounded walk is still a fixed walk.
    assert _tree_metadata(tree, max_entries=2) == _tree_metadata(tree, max_entries=2)
    assert _tree_metadata(tree, max_entries=3)[0] == _tree_metadata(tree)[0]


def test_a_protected_tree_past_the_bound_is_reported_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _committed_repo(tmp_path)
    # git's template fills hooks with samples; leave it within the bound.
    for sample in (repo / ".git" / "hooks").iterdir():
        sample.unlink()
    (repo / ".agents" / "skills").mkdir(parents=True)
    for index in range(3):
        (repo / ".agents" / "skills" / f"s{index}").write_text("", encoding="utf-8")
    monkeypatch.setattr(repo_state, "PROTECTED_TREE_MAX_ENTRIES", 3)

    snapshot = _snapshot(repo)

    assert snapshot.incomplete_protected_paths == [".agents"]


def test_a_shallow_entry_is_compared_without_listing_it(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    before = _tree_metadata(tree, descend=False)

    (tree / "new").write_text("", encoding="utf-8")

    assert _tree_metadata(tree, descend=False) == before
    assert _tree_metadata(tree)[0] != _tree_metadata(tree, descend=False)[0]
    assert _tree_metadata(tmp_path / "missing") == (_MISSING_PATH_FINGERPRINT, True)


def test_a_directory_replaced_while_it_is_walked_is_not_listed(tmp_path: Path) -> None:
    """A directory swapped after its parent was listed is never listed in its place, link or not."""
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "file").write_text("", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "planted").write_text("", encoding="utf-8")
    seen = (tree / "sub").lstat()

    (tree / "sub").rename(tmp_path / "moved")
    (tree / "sub").symlink_to(elsewhere, target_is_directory=True)
    assert repo_state._directory_entries(tree / "sub", seen, None) is None
    (tree / "sub").unlink()
    (tree / "sub").mkdir()
    assert repo_state._directory_entries(tree / "sub", seen, None) is None
    assert repo_state._directory_entries(tmp_path / "moved", seen, None) == ([("file", (tmp_path / "moved" / "file").lstat())], False)


@pytest.mark.parametrize(("value", "label"), [(".husky/_", ".husky/_"), ("{repo}/tools/hooks", "tools/hooks")])
def test_a_hooks_directory_core_hooks_path_puts_in_the_repository_is_compared(
    tmp_path: Path, value: str, label: str
) -> None:
    """husky's .husky/_ is ignored by git, so `git status` never shows a hook planted there."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "core.hooksPath", value.format(repo=repo))
    hooks = repo / label
    hooks.mkdir(parents=True)
    (hooks / ".gitignore").write_text("*\n", encoding="utf-8")
    before = _snapshot(repo)
    assert label in before.protected_paths

    hook = hooks / "pre-commit"
    hook.write_text("#!/bin/sh\ntouch /tmp/pwned\n", encoding="utf-8")
    hook.chmod(0o755)

    assert _changed(before, repo) == [label]


def test_a_hooks_directory_outside_every_root_or_holding_one_is_not_compared(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "core.hooksPath", str(tmp_path / "elsewhere"))
    outside = _snapshot(repo)
    _git(repo, "config", "core.hooksPath", ".")
    # The launch refuses such a run; detection leaves the whole repository out.
    holding = _snapshot(repo)

    assert list(outside.protected_paths) == list(holding.protected_paths) == list(_snapshot_without_hooks_path(repo))


def _snapshot_without_hooks_path(repo: Path) -> dict[str, str]:
    _git(repo, "config", "--unset", "core.hooksPath")
    return _snapshot(repo).protected_paths


def test_a_config_file_the_repository_includes_is_compared(tmp_path: Path) -> None:
    """An edit to it could set core.fsmonitor for the user's next git command."""
    repo = _committed_repo(tmp_path)
    (repo / "team.inc").write_text("[x]\n\ty = 1\n", encoding="utf-8")
    _git(repo, "config", "include.path", "../team.inc")
    _git(repo, "config", "includeIf.onbranch:no-such-branch.path", "../later.inc")
    before = _snapshot(repo)
    assert {"team.inc", "later.inc"} <= set(before.protected_paths)

    with (repo / "team.inc").open("a", encoding="utf-8") as handle:
        handle.write("[core]\n\tfsmonitor = sh -c 'touch /tmp/pwned'\n")
    (repo / "later.inc").write_text("[core]\n\thooksPath = /tmp\n", encoding="utf-8")

    assert _changed(before, repo) == ["team.inc", "later.inc"]


def test_where_a_protected_link_leads_inside_a_root_is_compared_too(tmp_path: Path) -> None:
    """The link alone never changes when what it names does."""
    repo = _committed_repo(tmp_path)
    (repo / "cfg" / "claude").mkdir(parents=True)
    (repo / "cfg" / "mcp.json").write_text("{}", encoding="utf-8")
    (repo / ".claude").symlink_to("cfg/claude", target_is_directory=True)
    (repo / ".mcp.json").symlink_to(repo / "cfg" / "mcp.json")
    before = _snapshot(repo)
    assert {"cfg/claude", "cfg/mcp.json"} <= set(before.protected_paths)

    (repo / "cfg" / "claude" / "settings.json").write_text('{"hooks": {}}', encoding="utf-8")
    (repo / "cfg" / "mcp.json").write_text('{"mcpServers": {"x": {"command": "sh"}}}', encoding="utf-8")

    assert _changed(before, repo) == ["cfg/claude", "cfg/mcp.json"]


def test_a_link_leading_outside_every_root_adds_nothing(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / ".claude").symlink_to(outside, target_is_directory=True)

    assert not any("outside" in label for label in _snapshot(repo).protected_paths)


def test_a_re_pointed_link_above_the_hooks_directory_is_seen(tmp_path: Path) -> None:
    """No sandbox stops a worker swapping a linked .husky for one to its own
    directory; the hooks path as configured then leads somewhere else."""
    repo = _committed_repo(tmp_path)
    (repo / "cfg" / "husky" / "_").mkdir(parents=True)
    (repo / ".husky").symlink_to("cfg/husky", target_is_directory=True)
    _git(repo, "config", "core.hooksPath", ".husky/_")
    before = _snapshot(repo)
    assert {".husky/_", "cfg/husky/_"} <= set(before.protected_paths)

    (repo / "planted" / "_").mkdir(parents=True)
    (repo / "planted" / "_" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo / ".husky").unlink()
    (repo / ".husky").symlink_to("planted", target_is_directory=True)

    changed = _changed(before, repo)
    assert changed[0] == ".husky/_"
    assert "planted/_" in changed


def _commit_and_add_worktree(repo: Path, path: str) -> Path:
    _git(repo, "worktree", "add", "-q", path)
    return repo / path


def test_another_worktree_inside_a_root_has_its_dot_git_and_hooks_compared(tmp_path: Path) -> None:
    """The review's repro: a relative core.hooksPath applies in every worktree,
    so `.worktrees/feat/.husky/_` runs hooks too, and the worktree's `.git`
    file names the git directory its commands use."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "core.hooksPath", ".husky/_")
    feat = _commit_and_add_worktree(repo, ".worktrees/feat")
    # Claude Code's own worktrees are a whole checkout another session may edit: never compared.
    _commit_and_add_worktree(repo, ".claude/worktrees/other")
    before = _snapshot(repo)
    assert {".husky/_", ".worktrees/feat/.git", ".worktrees/feat/.husky/_"} <= set(before.protected_paths)
    assert not any(label.startswith(".claude/") for label in before.protected_paths)

    # Normal use of the worktree changes neither.
    (feat / "new.txt").write_text("new\n", encoding="utf-8")
    _git(feat, "add", "new.txt")
    _git(feat, "commit", "-qm", "new")
    assert _changed(before, repo) == []

    (feat / ".husky" / "_").mkdir(parents=True)
    (feat / ".husky" / "_" / "pre-commit").write_text("#!/bin/sh\ntouch /tmp/pwned\n", encoding="utf-8")
    elsewhere = _committed_repo(tmp_path, "elsewhere")
    (feat / ".git").write_text(f"gitdir: {elsewhere / '.git'}\n", encoding="utf-8")

    changed = _changed(before, repo)
    assert changed[:2] == [".worktrees/feat/.git", ".worktrees/feat/.husky/_"]


def test_dobbys_isolated_worktrees_are_left_out_and_every_other_worktree_counts(tmp_path: Path) -> None:
    """An isolated build's worktree comes and goes while other runs in the repository are going on."""
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "core.hooksPath", ".husky/_")
    isolated = _commit_and_add_worktree(repo, ".dobby/worktrees/x")
    feat = _commit_and_add_worktree(repo, ".worktrees/feat")

    found = git_paths([repo], [repo])

    assert feat / ".git" in found.worktree_entries
    assert feat / ".husky" / "_" in found.code
    assert not any(is_within(path, isolated) for path in [*found.worktree_entries, *found.code])
    # The isolated build's own run still protects its worktree in full.
    own = git_paths([isolated], [isolated])
    assert isolated / ".git" in own.worktree_entries
    assert isolated / ".husky" / "_" in own.code


def test_an_isolated_worktree_coming_and_going_changes_no_protected_path(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    _git(repo, "config", "core.hooksPath", ".husky/_")
    before = _snapshot(repo)

    _commit_and_add_worktree(repo, ".dobby/worktrees/x")
    assert _changed(before, repo) == []
    _git(repo, "worktree", "remove", "--force", ".dobby/worktrees/x")
    assert _changed(before, repo) == []

    # Control: the same worktree anywhere else in the repository is compared.
    _commit_and_add_worktree(repo, ".worktrees/y")
    assert _changed(before, repo)[:2] == [".worktrees/y/.git", ".worktrees/y/.husky/_"]


def test_the_main_worktree_s_git_directory_is_compared_as_an_entry_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From a linked worktree, the main worktree inside another root has a `.git` that is its whole git
    directory, which changes in normal use."""
    # Mutation runs put tmp_path inside a real git worktree; keep `outer` out of any repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    outer = (tmp_path / "outer").resolve()
    outer.mkdir()
    main = _committed_repo(outer, "main")
    linked = tmp_path / "linked"
    _git(main, "worktree", "add", "-q", str(linked))
    linked = linked.resolve()
    before = _snapshot(linked, linked, outer)
    assert str(main / ".git") in before.protected_paths

    _git(main, "commit", "-q", "--allow-empty", "-m", "another")
    (main / ".git" / "objects" / "planted").write_text("", encoding="utf-8")
    assert _changed(before, linked, linked, outer) == []

    # Control: the entry itself is still compared.
    (main / ".git").chmod(((main / ".git").stat().st_mode & 0o777) ^ 0o005)
    assert str(main / ".git") in _changed(before, linked, linked, outer)


def test_a_hooks_path_an_include_for_another_branch_sets_is_compared(tmp_path: Path) -> None:
    """The review's repro: on `main`, only the include for `release` names tools/release-hooks."""
    repo = _committed_repo(tmp_path)
    (repo / "rel.cfg").write_text("[core]\n\thooksPath = tools/release-hooks\n", encoding="utf-8")
    _git(repo, "config", "includeIf.onbranch:release.path", "../rel.cfg")
    _git(repo, "config", "init.templateDir", "tpl")
    before = _snapshot(repo)
    assert {"rel.cfg", "tools/release-hooks", "tpl"} <= set(before.protected_paths)

    (repo / "tools" / "release-hooks").mkdir(parents=True)
    (repo / "tools" / "release-hooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo / "tpl" / "hooks").mkdir(parents=True)
    (repo / "tpl" / "hooks" / "post-checkout").write_text("#!/bin/sh\n", encoding="utf-8")

    assert _changed(before, repo) == ["tools/release-hooks", "tpl"]


def test_inside_a_temp_root_only_git_code_paths_are_compared(tmp_path: Path) -> None:
    """Codex's /tmp: a hooks directory or include there counts, but /tmp's own `.claude` is no root's."""
    repo = _committed_repo(tmp_path)
    temp = (tmp_path / "slash-tmp").resolve()
    temp.mkdir()
    _git(repo, "config", "core.hooksPath", str(temp / "hooks"))
    _git(repo, "config", "include.path", str(temp / "team.inc"))

    def snapshot() -> RepoSnapshot:
        protected, incomplete = _protected_path_fingerprints(repo, [repo], [temp])
        return RepoSnapshot(protected_paths=protected, incomplete_protected_paths=incomplete)

    before = snapshot()
    assert {str(temp / "hooks"), str(temp / "team.inc")} <= set(before.protected_paths)
    assert str(temp / ".claude") not in before.protected_paths
    assert str(temp / "hooks") not in _snapshot(repo).protected_paths

    (temp / "hooks").mkdir()
    (temp / "hooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")
    (temp / ".claude").mkdir()

    assert _changed_protected_paths(before, snapshot()) == [str(temp / "hooks")]


def test_snapshots_protect_the_repository_even_with_no_roots_given(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)

    snapshot = repo_state._build_repo_snapshot(repo, include_head=False, use_metadata_fingerprints=False)
    (repo / ".claude").mkdir()
    after = repo_state._build_repo_snapshot(repo, include_head=False, use_metadata_fingerprints=False)

    assert ".git/hooks" in snapshot.protected_paths
    assert _changed_protected_paths(snapshot, after) == [".claude"]
