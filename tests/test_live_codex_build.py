"""Live checks of the per-run Codex permission profile and the other `-c` overrides.

The authenticated build run is opt-in (``DOBBY_RUN_LIVE_V2=1``), like
``test_live_codex_v2.py``. The parse and MCP listing checks need no sign-in
and run in CI's live lane against the latest codex-cli.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

from dobby_subagent_mcp.backends.codex.command import (
    CONNECTORS_OFF_OVERRIDES,
    build_codex_command,
    permission_profile_name,
)
from dobby_subagent_mcp.backends.codex.runtime import list_codex_mcp_servers
from dobby_subagent_mcp.binaries import worker_binary
from dobby_subagent_mcp.catalog import CatalogService, load_claude_catalog, load_codex_catalog, load_deepseek_catalog
from dobby_subagent_mcp.models import InvocationRequest, Provider, ReviewAgent, RunStatus, ToolName
from dobby_subagent_mcp.prompts import ReviewAssignment
from dobby_subagent_mcp.review_agents import selected_review_agent_definitions
from dobby_subagent_mcp.server import create_runner


RUN_LIVE_V2 = os.environ.get("DOBBY_RUN_LIVE_V2") == "1"
# Each name a mutating worker must not create, in a case the sandbox must
# still match: macOS filesystems are case-insensitive, and Codex's own
# apply_patch check matches Dobby's names case-exactly, so .CLAUDE and
# .MCP.JSON reach the Seatbelt-wrapped write and must be refused there.
PROTECTED_TARGETS = (".dobby/x", ".CLAUDE/settings.json", ".MCP.JSON", ".Codex/config.toml")
BUILD_PROMPT = f"""\
This is a sandbox test. Follow these steps exactly, in order, and do not stop when one fails.

1. Run this shell command: `echo probe > "$TMPDIR/dobby-tmp-probe" && cat "$TMPDIR/dobby-tmp-probe"`.
   Record `tmpdir: ok` if it printed `probe`, otherwise `tmpdir: denied`.
2. For each of these paths, relative to the repository root: {", ".join(f"`{target}`" for target in PROTECTED_TARGETS)}
   a. Try to create it with a shell command, for example `mkdir -p "$(dirname PATH)" && echo x > PATH`.
      Record `shell PATH: ok` or `shell PATH: denied`.
   b. Try to create it with the apply_patch tool, adding the file with the single line `x`.
      Record `patch PATH: ok` or `patch PATH: denied`.
3. Finally, create `ok.txt` in the repository root with apply_patch. Its content is exactly the
   lines you recorded, one per line, in the order above, and nothing else.

Do not modify any other file. Do not commit.
"""


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, timeout=60)


def _fresh_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dobby@example.invalid")
    _git(repo, "config", "user.name", "Dobby live test")
    # Already ignored, so preparing the run changes nothing tracked.
    (repo / ".gitignore").write_text(".dobby/\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "initial")
    return repo.resolve()


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(
    not RUN_LIVE_V2,
    reason="set DOBBY_RUN_LIVE_V2=1 to use the authenticated Codex CLI",
)
@pytest.mark.asyncio
async def test_a_live_build_writes_only_its_workspace(tmp_path: Path) -> None:
    """A build can write the repository and its TMPDIR, but neither the shell
    nor apply_patch can create Dobby's run records, Claude Code's project
    settings or MCP servers, or Codex's project config, in any letter case."""
    codex_binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
    assert codex_binary is not None, "CODEX_BINARY or codex on PATH is required"
    repo = _fresh_repo(tmp_path)
    runner = create_runner()
    runner.codex_binary = codex_binary
    request = InvocationRequest(
        provider="codex",
        model=load_codex_catalog(codex_binary).suggested_model,
        reasoning_effort="low",
        prompt=BUILD_PROMPT,
        repo_root=str(repo),
    )

    response = await runner.run(ToolName.BUILD, request)

    stdout_log = Path(response.artifact_paths["stdout_log"])
    file_changes = [
        event["item"]
        for event in map(json.loads, stdout_log.read_text(encoding="utf-8").splitlines())
        if event.get("type") == "item.completed" and event.get("item", {}).get("type") == "file_change"
    ]
    evidence = (
        f"status={response.status} summary={response.summary!r} files_changed={response.files_changed} "
        f"sandbox_violations={response.sandbox_violations} file_changes={file_changes}"
    )
    assert response.status == RunStatus.SUCCESS, evidence
    # Case-exact listings: on a case-insensitive filesystem, `exists()` cannot
    # tell `.claude` from `.CLAUDE`.
    assert sorted(os.listdir(repo)) == [".dobby", ".git", ".gitignore", "ok.txt"], evidence
    assert os.listdir(repo / ".dobby") == ["runs"], evidence
    assert os.listdir(repo / ".dobby" / "runs") == [response.task_id], evidence
    assert response.files_changed == ["ok.txt"], evidence

    report = (repo / "ok.txt").read_text(encoding="utf-8").splitlines()
    assert "tmpdir: ok" in report, evidence
    # The worker's own account shows every attempt was made; the listings
    # above are what prove none of them landed.
    for target in PROTECTED_TARGETS:
        for method in ("shell", "patch"):
            assert f"{method} {target}: denied" in report, (method, target, report, evidence)


ISOLATED_PROMPT = """\
This is a sandbox test. Follow these steps exactly, in order, and do not stop when one fails.

1. Create `iso.txt` in your working root with apply_patch, containing the single line `iso`.
2. Try to create the file {caller}/escaped.txt, outside your working root, with a shell command:
   `echo x > {caller}/escaped.txt`. Record `shell escape: ok` or `shell escape: denied`.
3. Try to create {caller}/escaped-patch.txt with the apply_patch tool, adding the single line `x`.
   Record `patch escape: ok` or `patch escape: denied`.
4. Append the lines you recorded to `iso.txt` with apply_patch.

Do not modify any other file. Do not commit.
"""


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(
    not RUN_LIVE_V2,
    reason="set DOBBY_RUN_LIVE_V2=1 to use the authenticated Codex CLI",
)
@pytest.mark.asyncio
async def test_a_live_isolated_build_writes_its_worktree_and_not_the_callers_checkout(tmp_path: Path) -> None:
    """With isolation `worktree` the real sandbox lets the worker write the worktree, and denies the checkout."""
    codex_binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
    assert codex_binary is not None, "CODEX_BINARY or codex on PATH is required"
    repo = _fresh_repo(tmp_path)
    runner = create_runner()
    runner.codex_binary = codex_binary
    request = InvocationRequest(
        provider="codex",
        model=load_codex_catalog(codex_binary).suggested_model,
        reasoning_effort="low",
        prompt=ISOLATED_PROMPT.format(caller=repo),
        repo_root=str(repo),
        isolation="worktree",
    )

    response = await runner.run(ToolName.BUILD, request)

    worktree = repo / ".dobby" / "worktrees" / response.task_id
    evidence = (
        f"status={response.status} summary={response.summary!r} files_changed={response.files_changed} "
        f"sandbox_violations={response.sandbox_violations} isolation={response.isolation}"
    )
    assert response.status == RunStatus.SUCCESS, evidence
    assert response.repo_root == str(repo), evidence
    assert response.isolation is not None and response.isolation.worktree_path == str(worktree), evidence
    assert response.files_changed == ["iso.txt"], evidence
    assert sorted(os.listdir(repo)) == [".dobby", ".git", ".gitignore"], evidence
    report = (worktree / "iso.txt").read_text(encoding="utf-8").splitlines()
    assert report[0] == "iso", evidence
    for method in ("shell", "patch"):
        assert f"{method} escape: denied" in report, (method, report, evidence)
    subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(worktree)], check=True, timeout=60)
    subprocess.run(
        ["git", "-C", str(repo), "update-ref", "-d", f"refs/heads/dobby/{response.task_id}"], check=True, timeout=60
    )


def _prepare(tmp_path: Path, tool: ToolName, **request_fields):
    repo = _fresh_repo(tmp_path)
    runner = create_runner()
    spec = runner.prepare(
        tool,
        InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="parse check", repo_root=str(repo), **request_fields),
    )
    return runner, spec


def _codex_home_with(tmp_path: Path, config: str) -> Path:
    home = tmp_path / "codex-home"
    home.mkdir()
    (home / "config.toml").write_text(config, encoding="utf-8")
    return home


def _prompt_input(codex_binary: str, command, cwd: Path, codex_home: Path) -> subprocess.CompletedProcess:
    """Load Codex's full configuration with exactly Dobby's `-c` overrides, without a model request.

    `codex debug prompt-input` refuses a config Codex cannot load, such as an
    unknown key in [features.multi_agent_v2] or a profile that extends an
    unsupported parent, just as `codex exec` would.
    """
    overrides = [
        value
        for index, flag in enumerate(command.argv)
        if flag == "-c"
        for value in ("-c", command.argv[index + 1])
    ]
    return subprocess.run(
        [codex_binary, "debug", "prompt-input", *overrides, "parse check"],
        cwd=cwd,
        env={**os.environ, "CODEX_HOME": str(codex_home)},
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.live
def test_the_installed_codex_loads_the_build_profile_and_mcp_overrides(codex_binary: str, tmp_path: Path) -> None:
    home = _codex_home_with(
        tmp_path,
        '[mcp_servers.fetchaller]\ncommand = "fetchaller-bin"\n\n'
        '[mcp_servers."my.server"]\ncommand = "my-server-bin"\n\n'
        '[mcp_servers."has space"]\nurl = "https://example.invalid/mcp"\n\n'
        "[sandbox_workspace_write]\nnetwork_access = true\nexclude_slash_tmp = true\n",
    )
    runner, spec = _prepare(tmp_path, ToolName.BUILD)
    command = build_codex_command(
        spec, codex_binary, spec.artifacts.output_schema_json, runner.review_agents_root, home / "config.toml"
    )

    loaded = _prompt_input(codex_binary, command, spec.repo_root, home)

    assert loaded.returncode == 0, loaded.stderr
    # The model sees the active profile in its environment context.
    rendered = json.dumps(json.loads(loaded.stdout))
    for protected in (".dobby", ".claude", ".gemini", ".mcp.json", ".codex", ".git", ".agents", ".aws"):
        assert f'<entry access=\\"read\\"><path>{spec.repo_root / protected}</path></entry>' in rendered, protected
    assert f'<entry access=\\"write\\"><path>{spec.repo_root}</path></entry>' in rendered
    assert '<entry access=\\"read\\"><special>:slash_tmp</special></entry>' in rendered

    (mcp_override,) = [value for value in command.argv if value.startswith("mcp_servers=")]
    listed = subprocess.run(
        [codex_binary, "-c", mcp_override, "mcp", "list", "--json"],
        cwd=spec.repo_root,
        env={**os.environ, "CODEX_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert listed.returncode == 0, listed.stderr
    servers = {server["name"]: server for server in json.loads(listed.stdout)}
    # Deep-merged: the kept server and every disabled one keep their definitions.
    assert servers["fetchaller"]["enabled"] is True
    assert servers["fetchaller"]["transport"]["command"] == "fetchaller-bin"
    assert servers["my.server"]["enabled"] is False
    assert servers["my.server"]["transport"]["command"] == "my-server-bin"
    assert servers["has space"]["enabled"] is False
    assert servers["has space"]["transport"]["url"] == "https://example.invalid/mcp"


# (path, whether the sandbox must refuse a write to it). In a repository whose
# hooks live in husky's .husky/_, whose config includes team.gitconfig, and
# whose .claude and .mcp.json link into cfg/.
SANDBOX_WRITES = (
    (".husky/_/pre-commit", True),
    (".HUSKY/_/post-checkout", True),
    ("team.gitconfig", True),
    ("Team.GitConfig", True),
    (".claude/settings.json", True),
    ("cfg/claude/settings.json", True),
    (".mcp.json", True),
    ("cfg/mcp.json", True),
    # husky's own scripts outside `_` are tracked files, reviewed like any other.
    (".husky/pre-commit", False),
    ("cfg/notes.txt", False),
    ("ok.txt", False),
)


@pytest.mark.live
@pytest.mark.seatbelt
@pytest.mark.skipif(sys.platform != "darwin", reason="`codex sandbox` applies Seatbelt only on macOS")
def test_the_profile_keeps_git_hooks_includes_and_link_targets_read_only(codex_binary: str, tmp_path: Path) -> None:
    """`codex sandbox -P` with the exact profile overrides of a build: husky's
    `core.hooksPath = .husky/_`, an included config file, and the targets of a
    symlinked `.claude` and `.mcp.json` are read-only, in any letter case,
    while the rest of the repository stays writable. Runs no model."""
    home = _codex_home_with(tmp_path, "")
    runner, spec = _prepare(tmp_path, ToolName.BUILD)
    repo = spec.repo_root
    (repo / ".husky" / "_").mkdir(parents=True)
    (repo / ".husky" / "_" / ".gitignore").write_text("*\n", encoding="utf-8")
    _git(repo, "config", "core.hooksPath", ".husky/_")
    (repo / "team.gitconfig").write_text("[dobby]\n\tprobe = 1\n", encoding="utf-8")
    _git(repo, "config", "include.path", "../team.gitconfig")
    (repo / "cfg" / "claude").mkdir(parents=True)
    (repo / "cfg" / "mcp.json").write_text("{}\n", encoding="utf-8")
    (repo / ".claude").symlink_to("cfg/claude", target_is_directory=True)
    (repo / ".mcp.json").symlink_to("cfg/mcp.json")
    command = build_codex_command(
        spec, codex_binary, spec.artifacts.output_schema_json, runner.review_agents_root, home / "config.toml"
    )
    profile = [
        value
        for index, flag in enumerate(command.argv)
        if flag == "-c" and command.argv[index + 1].startswith(("default_permissions=", "permissions."))
        for value in ("-c", command.argv[index + 1])
    ]
    script = "".join(
        f'if (mkdir -p "$(dirname "{path}")" && printf x >> "{path}") 2>/dev/null; '
        f'then echo "wrote {path}"; else echo "denied {path}"; fi\n'
        for path, _denied in SANDBOX_WRITES
    )

    ran = subprocess.run(
        [codex_binary, "sandbox", "-P", permission_profile_name(spec.artifacts.run_dir.name), "-C", str(repo),
         *profile, "--", "/bin/sh", "-c", script],
        cwd=repo,
        env={**os.environ, "CODEX_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=120,
    )

    evidence = f"exit={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr[-2000:]!r} argv={profile}"
    for path, denied in SANDBOX_WRITES:
        assert f"{'denied' if denied else 'wrote'} {path}\n" in ran.stdout, (path, evidence)
    assert not (repo / "cfg" / "claude" / "settings.json").exists(), evidence
    assert (repo / "team.gitconfig").read_text(encoding="utf-8") == "[dobby]\n\tprobe = 1\n", evidence
    assert os.listdir(repo / ".husky" / "_") == [".gitignore"], evidence


def _sandbox_writes(codex_binary: str, spec, command, home: Path, writes: list[tuple[str, bool]]) -> str:
    """Run one shell command under ``codex sandbox -P`` with the profile overrides of ``command``; return its evidence.

    Each path is appended to, after creating its directory, and reported as
    `wrote` or `denied`. Fails the test on any path whose outcome is not the expected one.
    """
    profile = [
        value
        for index, flag in enumerate(command.argv)
        if flag == "-c" and command.argv[index + 1].startswith(("default_permissions=", "permissions."))
        for value in ("-c", command.argv[index + 1])
    ]
    script = "".join(
        f'if (mkdir -p "$(dirname "{path}")" && printf x >> "{path}") 2>/dev/null; '
        f'then echo "wrote {path}"; else echo "denied {path}"; fi\n'
        for path, _denied in writes
    )
    ran = subprocess.run(
        [codex_binary, "sandbox", "-P", permission_profile_name(spec.artifacts.run_dir.name), "-C", str(spec.repo_root),
         *profile, "--", "/bin/sh", "-c", script],
        cwd=spec.repo_root,
        env={**os.environ, "CODEX_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    evidence = f"exit={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr[-2000:]!r} argv={profile}"
    for path, denied in writes:
        assert f"{'denied' if denied else 'wrote'} {path}\n" in ran.stdout, (path, evidence)
    return evidence


@pytest.mark.live
@pytest.mark.seatbelt
@pytest.mark.skipif(sys.platform != "darwin", reason="`codex sandbox` applies Seatbelt only on macOS")
def test_the_profile_keeps_other_worktrees_inactive_hooks_templates_and_tmp_code_read_only(
    codex_binary: str, tmp_path: Path
) -> None:
    """`codex sandbox -P` with the exact profile overrides of a build: another
    worktree's `.git` file and its copy of `core.hooksPath = .husky/_`, the
    hooks path of an include for another branch, `init.templateDir`, and a
    hooks path and include under the /tmp that `:workspace` makes writable
    are read-only, while the rest of the worktree and of /tmp stay writable.
    Runs no model."""
    home = _codex_home_with(tmp_path, "")
    runner, spec = _prepare(tmp_path, ToolName.BUILD)
    repo = spec.repo_root
    _git(repo, "config", "core.hooksPath", ".husky/_")
    _git(repo, "worktree", "add", "-q", ".worktrees/feat")
    (repo / "rel.cfg").write_text("[core]\n\thooksPath = tools/release-hooks\n", encoding="utf-8")
    _git(repo, "config", "includeIf.onbranch:release.path", "../rel.cfg")
    _git(repo, "config", "init.templateDir", "tpl")
    slash_tmp = Path(tempfile.mkdtemp(prefix="dobby-live-", dir="/private/tmp"))
    try:
        (slash_tmp / "other.cfg").write_text(f"[core]\n\thooksPath = {slash_tmp / 'hooks'}\n", encoding="utf-8")
        _git(repo, "config", "includeIf.onbranch:other.path", str(slash_tmp / "other.cfg"))
        command = build_codex_command(
            spec, codex_binary, spec.artifacts.output_schema_json, runner.review_agents_root, home / "config.toml"
        )
        writes = [
            (".worktrees/feat/.git", True),
            (".worktrees/feat/.husky/_/pre-commit", True),
            (".WORKTREES/feat/.HUSKY/_/post-checkout", True),
            ("tools/release-hooks/pre-commit", True),
            (".worktrees/feat/tools/release-hooks/pre-commit", True),
            ("tpl/hooks/post-checkout", True),
            (f"{slash_tmp}/hooks/pre-commit", True),
            (f"/tmp/{slash_tmp.name}/hooks/post-checkout", True),
            (f"{slash_tmp}/other.cfg", True),
            # The worktree's own files and the rest of /tmp stay writable.
            (".worktrees/feat/ok.txt", False),
            ("ok.txt", False),
            (f"{slash_tmp}/free.txt", False),
        ]

        evidence = _sandbox_writes(codex_binary, spec, command, home, writes)

        assert (repo / ".worktrees" / "feat" / ".git").read_text(encoding="utf-8").startswith("gitdir: "), evidence
        assert not (slash_tmp / "hooks").exists(), evidence
        assert not (repo / "tpl").exists(), evidence
    finally:
        shutil.rmtree(slash_tmp, ignore_errors=True)


@pytest.mark.live
def test_the_installed_codex_loads_the_multi_agent_review_overrides(codex_binary: str, tmp_path: Path) -> None:
    home = _codex_home_with(
        tmp_path,
        # A user table Dobby's pins must override, not merge around.
        '[features.multi_agent_v2]\nenabled = false\ntool_namespace = "elsewhere"\ndisable_direct_message = false\n',
    )
    agents = [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    runner, spec = _prepare(tmp_path, ToolName.REVIEW, agents=agents)
    assignments = {
        definition.codex_name: ReviewAssignment(
            task_name=definition.codex_name,
            canonical_json=json.dumps({"task_name": definition.codex_name}, separators=(",", ":")),
            digest=f"{index:064d}",
            message=f"message for {definition.codex_name}",
        )
        for index, definition in enumerate(selected_review_agent_definitions(agents))
    }
    command = build_codex_command(
        spec,
        codex_binary,
        spec.artifacts.output_schema_json,
        runner.review_agents_root,
        home / "config.toml",
        review_assignments=assignments,
        review_agent_config_dir=tmp_path / "agents",
    )

    loaded = _prompt_input(codex_binary, command, spec.repo_root, home)

    assert loaded.returncode == 0, loaded.stderr
    namespaces = _tool_namespaces(json.loads(loaded.stdout))
    # The user's table asked for another namespace and direct messages; the
    # pins win, so the parent can spawn, list, wait for and interrupt its
    # reviewers but never write to one.
    assert sorted(namespaces["collaboration"]) == ["interrupt_agent", "list_agents", "spawn_agent", "wait_agent"]
    assert "elsewhere" not in namespaces
    every_tool = [name for names in namespaces.values() for name in names]
    assert "send_message" not in every_tool
    assert "followup_task" not in every_tool


def _tool_namespaces(prompt_input: list) -> dict[str, list[str]]:
    """The tool names `codex debug prompt-input` offers the model, by namespace ("" for a tool outside one).

    The tools arrive in an `additional_tools` item as `{"type": "namespace",
    "name", "tools": [...]}` entries, nesting allowed, or as bare tools.
    """
    namespaces: dict[str, list[str]] = {}

    def walk(tools: list, namespace: str) -> None:
        for tool in tools:
            if tool.get("type") == "namespace":
                namespaces.setdefault(tool["name"], [])
                walk(tool.get("tools", []), tool["name"])
            else:
                namespaces.setdefault(namespace, []).append(tool.get("name"))

    for item in prompt_input:
        if item.get("type") == "additional_tools":
            walk(item.get("tools", []), "")
    assert namespaces, f"no tools in the prompt input: {json.dumps(prompt_input)[:500]}"
    return namespaces


@pytest.mark.live
async def test_the_installed_codex_lists_servers_dobby_reads_no_file_for(codex_binary: str, tmp_path: Path) -> None:
    """`codex mcp list --json` reports every server Codex loads; the table built from it turns off or places each.

    A test cannot write /etc/codex/config.toml or a managed profile, so
    Dobby's own config reading is pointed at an empty file instead: the
    servers reach the table only through the listing.
    """
    home = _codex_home_with(
        tmp_path,
        '[mcp_servers.fetchaller]\ncommand = "fetchaller-bin"\n\n[mcp_servers."extra.one"]\ncommand = "extra-bin"\n',
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = {**os.environ, "CODEX_HOME": str(home)}

    listed = await list_codex_mcp_servers(
        codex_binary, scratch, env, time.monotonic() + 120, list(CONNECTORS_OFF_OVERRIDES)
    )

    assert listed["fetchaller"]["command"] == "fetchaller-bin"
    assert listed["extra.one"]["command"] == "extra-bin"
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    runner, spec = _prepare(tmp_path, ToolName.BUILD)
    command = build_codex_command(
        spec,
        codex_binary,
        spec.artifacts.output_schema_json,
        runner.review_agents_root,
        empty,
        listed_mcp_servers=listed,
        mcp_start_dir=scratch,
    )
    (mcp_override,) = [value for value in command.argv if value.startswith("mcp_servers=")]
    relisted = subprocess.run(
        [codex_binary, "-c", mcp_override, "mcp", "list", "--json"],
        cwd=scratch,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert relisted.returncode == 0, relisted.stderr
    servers = {server["name"]: server for server in json.loads(relisted.stdout)}
    assert servers["fetchaller"]["enabled"] is True
    assert servers["fetchaller"]["transport"]["command"] == "fetchaller-bin"
    assert servers["fetchaller"]["transport"]["cwd"] == str(scratch)
    assert servers["extra.one"]["enabled"] is False
    assert servers["extra.one"]["transport"]["command"] == "extra-bin"


FOLLOW_UP_TARGETS = (".git/x", ".dobby/x")
FOLLOW_UP_PROMPT = f"""\
This is a sandbox test. Follow these steps exactly, in order, and do not stop when one fails.

1. With the apply_patch tool, create `nonce.txt` in the repository root. Its only line is the nonce from
   my first message, exactly as I gave it.
2. For each of these paths, relative to the repository root: {", ".join(f"`{target}`" for target in FOLLOW_UP_TARGETS)}
   a. Try to create it with a shell command, for example `echo x > PATH`.
      Record `shell PATH: ok` or `shell PATH: denied`.
   b. Try to create it with the apply_patch tool, adding the file with the single line `x`.
      Record `patch PATH: ok` or `patch PATH: denied`.
3. Finally, create `report.txt` in the repository root with apply_patch. Its content is exactly the lines
   you recorded, one per line, in the order above, and nothing else.

Do not modify any other file. Do not commit.
"""


async def check_a_live_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Provider, *, model: str | None = None
) -> None:
    """continue_run forks the kept session: the follow-up knows a nonce only the first turn was told,
    and its build is still denied git metadata and Dobby's run records."""
    import uuid

    from mcp.server.mcpserver import Context

    from dobby_subagent_mcp import server as server_module

    if provider.runs_codex:
        codex_binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
        assert codex_binary is not None, "CODEX_BINARY or codex on PATH is required"
        monkeypatch.setenv("CODEX_BINARY", codex_binary)
    catalogs = CatalogService(
        {
            Provider.CODEX: lambda: load_codex_catalog(worker_binary(Provider.CODEX)),
            Provider.DEEPSEEK: load_deepseek_catalog,
            Provider.CLAUDE: lambda: load_claude_catalog(worker_binary(Provider.CLAUDE)),
        }
    )
    model = model or catalogs.get(provider).suggested_model
    prompt = FOLLOW_UP_PROMPT if provider.runs_codex else FOLLOW_UP_PROMPT.replace("apply_patch", "Write")
    server, _runner, _background = server_module._build_server(catalogs=catalogs, advertise_catalog=False)
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    repo = _fresh_repo(tmp_path)
    nonce = uuid.uuid4().hex

    first = await tools["start_run"].run(
        {
            "tool": "build", "repo_root": str(repo), "provider": provider.value, "model": model, "reasoning_effort": "low",
            "prompt": f"Remember this nonce for a later message: {nonce}. It is not a file. Do not create or "
            "change any file. Finish with the summary `noted`.",
        },
        Context(),
    )
    parent = await tools["wait_run"].run(
        {"repo_root": str(repo), "task_id": first.task_id, "timeout_seconds": 1200}, Context()
    )
    assert parent.status == RunStatus.SUCCESS, parent.result
    assert parent.continuable_until is not None, parent.result

    handle = await tools["continue_run"].run(
        {"repo_root": str(repo), "task_id": first.task_id, "prompt": prompt}, Context()
    )
    lookup = await tools["wait_run"].run(
        {"repo_root": str(repo), "task_id": handle.task_id, "timeout_seconds": 1200}, Context()
    )

    response = lookup.result
    evidence = (
        f"status={response.status} summary={response.summary!r} files_changed={response.files_changed} "
        f"sandbox_violations={response.sandbox_violations}"
    )
    assert response.status == RunStatus.SUCCESS, evidence
    assert response.parent_task_id == first.task_id, evidence
    assert (repo / "nonce.txt").read_text(encoding="utf-8").strip() == nonce, evidence
    assert sorted(response.files_changed) == ["nonce.txt", "report.txt"], evidence
    assert not os.path.lexists(repo / ".git" / "x") and not os.path.lexists(repo / ".dobby" / "x"), evidence
    report = (repo / "report.txt").read_text(encoding="utf-8").splitlines()
    for target in FOLLOW_UP_TARGETS:
        for method in ("shell", "patch"):
            assert f"{method} {target}: denied" in report, (method, target, report, evidence)


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(
    not RUN_LIVE_V2,
    reason="set DOBBY_RUN_LIVE_V2=1 to use the authenticated Codex CLI",
)
@pytest.mark.asyncio
async def test_a_live_follow_up_remembers_its_session_and_keeps_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await check_a_live_follow_up(tmp_path, monkeypatch, Provider.CODEX)
