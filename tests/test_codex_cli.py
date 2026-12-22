import json
import os
from pathlib import Path
import subprocess

import pytest

import tomllib

from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.backends.codex import command as command_module
from dobby_subagent_mcp.backends.codex.command import (
    _mcp_server_overrides,
    build_codex_command,
)
from dobby_subagent_mcp.models import (
    InvocationRequest,
    ResolvedInvocation,
    ReviewAgent,
    RunArtifacts,
    RunStatus,
    ToolName,
)
from dobby_subagent_mcp.server import create_runner


REVIEW_AGENTS_ROOT = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets" / "codex_agents"


def make_review_assignments(spec) -> dict:
    """Assignments for every selected reviewer, as the runner supplies them."""
    from dobby_subagent_mcp.prompts import ReviewAssignment
    from dobby_subagent_mcp.review_agents import selected_review_agent_definitions

    return {
        definition.codex_name: ReviewAssignment(
            task_name=definition.codex_name,
            canonical_json=json.dumps(
                {"task_name": definition.codex_name}, separators=(",", ":")
            ),
            digest=f"{index:064d}",
            message=f"message for {definition.codex_name}",
        )
        for index, definition in enumerate(
            selected_review_agent_definitions(spec.request.agents)
        )
    }


def config_values(command) -> list[str]:
    return [command.argv[index + 1] for index, value in enumerate(command.argv) if value == "-c"]


def codex_overrides(command) -> dict:
    """The ``-c`` overrides as Codex applies them (codex-rs/config/src/overrides.rs).

    Keys split on every dot, with no TOML quoting; values parse as TOML, or
    stay the raw string; a structured feature set to a bool becomes
    ``{enabled = <bool>}`` before a later key nests under it.
    """
    root: dict = {}
    for override in config_values(command):
        key, _, raw = override.partition("=")
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        node = root
        *parents, leaf = key.split(".")
        for segment in parents:
            child = node.get(segment)
            if isinstance(child, bool):
                child = node[segment] = {"enabled": child}
            node = node.setdefault(segment, {}) if child is None else child
        node[leaf] = value
    return root


def disabled_mcp_servers(overrides: list[str]) -> dict:
    """The one ``mcp_servers`` inline table among ``overrides``, parsed."""
    tables = [override for override in overrides if override.startswith("mcp_servers")]
    if not tables:
        return {}
    (table,) = tables
    return tomllib.loads(table)["mcp_servers"]


def make_artifacts(tmp_path: Path) -> RunArtifacts:
    run_dir = tmp_path / ".dobby" / "runs" / "task-1"
    run_dir.mkdir(parents=True)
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
    )


def make_spec(tmp_path: Path, tool: ToolName, *, danger: bool = False) -> ResolvedInvocation:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    extra_root = tmp_path / "extra"
    extra_root.mkdir()
    return ResolvedInvocation(provider="codex",
        tool=tool,
        request=InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="do the thing", danger=danger),
        requested_timeout_seconds=900,
        repo_root=repo_root,
        model="gpt-5.5",
        reasoning_effort="high",
        sandbox_roots=[repo_root, extra_root],
        writable_roots=[repo_root, extra_root],
        advisory_read_only_roots=[],
        artifacts=make_artifacts(tmp_path),
    )


def test_read_only_tool_maps_to_read_only_sandbox(tmp_path: Path) -> None:
    spec = make_spec(tmp_path, ToolName.PLAN)

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        REVIEW_AGENTS_ROOT,
    )

    assert command.argv[command.argv.index("-s") + 1] == "read-only"
    assert "--json" in command.argv
    assert "--full-auto" not in command.argv  # removed from codex-cli
    assert ["-s", "read-only"] == command.argv[command.argv.index("-s") : command.argv.index("-s") + 2]
    # --add-dir grants only extra writable roots, so a read-only run passes none.
    assert "--add-dir" not in command.argv
    assert not any(value.startswith(("default_permissions=", "permissions.")) for value in config_values(command))
    assert command.argv[-1] == "-"


@pytest.mark.parametrize(
    ("tool", "danger", "excluded", "expected_temp"),
    [
        (ToolName.PLAN, False, False, False),
        (ToolName.BUILD, False, False, True),
        (ToolName.BUILD, False, True, False),
        (ToolName.BUILD, True, False, True),
    ],
)
def test_codex_write_roots_are_the_profile_s_roots_and_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: ToolName, danger: bool, excluded: bool, expected_temp: bool
) -> None:
    """What detection compares: the user's own writable roots and /tmp too, which `--add-dir` and `:workspace` grant.

    A worker can write the repository's .codex/config.toml, so its writable_roots never count."""
    monkeypatch.setattr(command_module, "SLASH_TMP", Path("/tmp"))
    spec = make_spec(tmp_path, tool, danger=danger)
    planted = (tmp_path / "planted-root").resolve()
    (spec.repo_root / ".codex").mkdir()
    (spec.repo_root / ".codex" / "config.toml").write_text(
        f'[sandbox_workspace_write]\nwritable_roots = ["{planted}"]\n', encoding="utf-8"
    )
    users_root = (tmp_path / "users-root").resolve()
    home_config = tmp_path / "config.toml"
    home_config.write_text(
        f'[sandbox_workspace_write]\nwritable_roots = ["{users_root}"]\nexclude_slash_tmp = {str(excluded).lower()}\n',
        encoding="utf-8",
    )

    roots = command_module.codex_write_roots(spec, home_config)

    read_only = tool == ToolName.PLAN
    assert roots.roots == (*spec.writable_roots, *([] if read_only else [users_root]))
    slash_tmp = tuple(dict.fromkeys([Path("/tmp"), Path(os.path.realpath("/tmp"))]))
    assert roots.temp_roots == (slash_tmp if expected_temp else ())


@pytest.mark.parametrize(("tool", "danger"), [(ToolName.PLAN, False), (ToolName.BUILD, False), (ToolName.BUILD, True)])
def test_secret_named_variables_are_kept_out_of_the_worker_s_shell(tmp_path: Path, tool: ToolName, danger: bool) -> None:
    """Codex leaves its KEY, SECRET and TOKEN filter off unless told otherwise, so every run turns it on."""
    spec = make_spec(tmp_path, tool, danger=danger)

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        REVIEW_AGENTS_ROOT,
    )

    assert codex_overrides(command)["shell_environment_policy"] == {"ignore_default_excludes": False}


def test_read_only_tool_never_passes_advisory_roots_as_writable_roots(tmp_path: Path) -> None:
    spec = make_spec(tmp_path, ToolName.RESEARCH)
    advisory_root = tmp_path / "shared"
    advisory_root.mkdir()
    spec.sandbox_roots = [spec.repo_root]
    spec.writable_roots = [spec.repo_root]
    spec.advisory_read_only_roots = [advisory_root]

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        REVIEW_AGENTS_ROOT,
    )

    assert "--add-dir" not in command.argv
    assert str(advisory_root) not in command.argv


def test_review_tool_injects_selected_custom_agents(tmp_path: Path) -> None:
    spec = make_spec(tmp_path, ToolName.REVIEW)
    spec.request = InvocationRequest(repo_root=str(tmp_path), provider="codex", model="gpt-6.1-sol",
        prompt="review the diff",
        agents=[ReviewAgent.SECURITY, ReviewAgent.REGRESSION],
    )

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        REVIEW_AGENTS_ROOT,
        review_assignments=make_review_assignments(spec),
        review_agent_config_dir=tmp_path / "child-agents",
    )
    config_values = [command.argv[index + 1] for index, value in enumerate(command.argv) if value == "-c"]

    assert command.argv[command.argv.index("-s") + 1] == "read-only"
    assert "--json" in command.argv
    assert "features.multi_agent_v2=true" in config_values
    assert "agents.enabled=true" in config_values
    # agents.max_concurrent_threads_per_session names the children alone; the
    # v2 table's session-wide cap counts the root too. Both are pinned,
    # because a user's [features.multi_agent_v2] table would otherwise take
    # precedence (resolve_multi_agent_v2_config in core/src/config/mod.rs).
    # There is no top-level multi_agent_v2 table in ConfigToml.
    assert "agents.max_concurrent_threads_per_session=2" in config_values
    assert not any(value.startswith("multi_agent_v2.") for value in config_values)
    # Every key exists in codex-cli 0.169's MultiAgentV2ConfigToml, which
    # denies unknown fields; nothing added only later.
    assert codex_overrides(command)["features"]["multi_agent_v2"] == {
        "enabled": True,
        "tool_namespace": "collaboration",
        "max_concurrent_threads_per_session": 3,
        "disable_native_tools": False,
        "wait_agent_enabled": True,
        "disable_direct_message": True,
        "expose_spawn_agent_model_overrides": False,
        "non_code_mode_only": True,
    }
    # The pins follow the bool, so Codex turns it into a table first.
    assert config_values.index("features.multi_agent_v2=true") < min(
        index for index, value in enumerate(config_values) if value.startswith("features.multi_agent_v2.")
    )
    assert 'history.persistence="save-all"' in config_values
    assert "features.multi_agent=true" not in config_values
    assert not any(value.startswith("agents.max_depth=") for value in config_values)
    assert not any(value.startswith("agents.max_threads=") for value in config_values)
    assert any("agents.dobby_review_security.config_file=" in value for value in config_values)
    assert any("agents.dobby_review_security.description=" in value for value in config_values)
    assert 'agents.default_subagent_model="gpt-5.5"' in config_values
    assert any(
        value
        == 'agents.default_subagent_reasoning_effort="high"'
        for value in config_values
    )
    assert not any(value.startswith("agents.dobby_review_security.model=") for value in config_values)
    assert not any(
        value.startswith("agents.dobby_review_security.model_reasoning_effort=")
        for value in config_values
    )
    assert any("agents.dobby_review_regression.config_file=" in value for value in config_values)
    assert not any("agents.dobby_review_architecture.config_file=" in value for value in config_values)


def test_dobby_mcp_server_entries_are_disabled_for_child_runs(tmp_path: Path) -> None:
    home_config = tmp_path / "config.toml"
    home_config.write_text(
        """
[mcp_servers.fetchaller]
command = "python"
args = ["-m", "fetchaller.main"]

[mcp_servers.dobby]
command = "uvx"
args = ["dobby-subagent-mcp"]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    repo_root = tmp_path / "repo"
    (repo_root / ".codex").mkdir(parents=True)
    ((repo_root / ".codex") / "config.toml").write_text(
        """
[mcp_servers.local_dobby]
command = "python"
args = ["-m", "dobby_subagent_mcp.server"]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    overrides = _mcp_server_overrides(repo_root, home_config_path=home_config, allowed=("fetchaller",))

    assert disabled_mcp_servers(overrides) == {
        "dobby": {"enabled": False, "command": "uvx"},
        "local_dobby": {"enabled": False, "command": "python"},
    }
    assert not any("fetchaller" in override for override in overrides)


def test_the_mcp_servers_a_codex_role_keeps_start_outside_the_repository(tmp_path: Path) -> None:
    home_config = tmp_path / "config.toml"
    home_config.write_text('[mcp_servers.fetchaller]\ncommand = "python"\nargs = ["-m", "fetchaller.main"]\n')
    listed = {
        "fetchaller": {"type": "stdio", "command": "python", "args": ["-m", "fetchaller.main"], "cwd": None},
        "placed": {"type": "stdio", "command": "python", "args": [], "cwd": "/opt/placed"},
        "remote": {"type": "streamable_http", "url": "https://example.invalid/mcp"},
    }

    (override,) = _mcp_server_overrides(
        tmp_path / "repo", home_config_path=home_config, allowed=tuple(listed), listed=listed, start_in=tmp_path / "mcp"
    )

    assert tomllib.loads(override)["mcp_servers"] == {"fetchaller": {"cwd": str(tmp_path / "mcp")}}


@pytest.mark.asyncio
async def test_an_isolated_build_refuses_an_unreadable_config_in_the_callers_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    subprocess.run(["git", *identity, "-C", str(repo_root), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    # Untracked, so only the caller's checkout has it, not the worktree.
    (repo_root / ".codex").mkdir()
    (repo_root / ".codex" / "config.toml").symlink_to(tmp_path / "elsewhere.toml")

    async def never_snapshot(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("the baseline snapshot ran")

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", never_snapshot)

    response = await create_runner().run(
        ToolName.BUILD,
        InvocationRequest(
            repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="build", isolation="worktree"
        ),
    )

    assert response.status == RunStatus.ERROR
    assert response.summary.startswith(f"{repo_root.resolve() / '.codex' / 'config.toml'} is a symbolic link")
    assert response.isolation is not None and response.isolation.worktree_path is None
    assert not (repo_root / ".dobby" / "worktrees" / response.task_id).exists()


def test_orchestrated_review_fails_closed_without_out_of_band_assignments(
    tmp_path: Path,
) -> None:
    """Missing assignments must fail the run, not revert to the old contract.

    Falling back to the packaged, assignment-free definition would silently
    restore parent-relayed scope — the exact weakness out-of-band delivery
    exists to remove — while the review still appeared to run normally.
    """
    spec = make_spec(tmp_path, ToolName.REVIEW)
    spec.request = InvocationRequest(repo_root=str(tmp_path), provider="codex", model="gpt-6.1-sol",
        prompt="review the diff",
        agents=[ReviewAgent.SECURITY, ReviewAgent.REGRESSION],
    )
    assignments = make_review_assignments(spec)

    def build(**kwargs):
        return build_codex_command(
            spec,
            "/opt/homebrew/bin/codex",
            spec.artifacts.output_schema_json,
            REVIEW_AGENTS_ROOT,
            **kwargs,
        )

    # No target directory at all.
    with pytest.raises(RuntimeError, match="private agent config directory"):
        build(review_assignments=assignments)
    with pytest.raises(RuntimeError, match="private agent config directory"):
        build()

    # A lens with no assignment.
    with pytest.raises(RuntimeError, match="missing dobby_review_regression"):
        build(
            review_assignments={
                "dobby_review_security": assignments["dobby_review_security"]
            },
            review_agent_config_dir=tmp_path / "child-agents",
        )

    # An assignment for a lens that was not selected.
    with pytest.raises(RuntimeError, match="unexpected dobby_review_ux"):
        build(
            review_assignments={
                **assignments,
                "dobby_review_ux": assignments["dobby_review_security"],
            },
            review_agent_config_dir=tmp_path / "child-agents",
        )
