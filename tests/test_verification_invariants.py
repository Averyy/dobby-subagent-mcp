"""Guarantees about the commands Dobby builds and the results it accepts."""

from pathlib import Path
import subprocess


from dobby_subagent_mcp.backends.codex.command import build_codex_command
from dobby_subagent_mcp.models import (
    InvocationRequest,
    ToolName,
)
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)

ASSETS = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"


def _runner(spawn_root: Path) -> DobbyRunner:
    return DobbyRunner(
        prompts_root=ASSETS / "prompts",
        worker_schema_path=ASSETS / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(ASSETS),
    )


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


# ------------------------------------------------------------- sandbox roots
def test_repo_root_is_not_passed_as_an_extra_add_dir(tmp_path: Path) -> None:
    """Kills `if extra_root != spec.repo_root:` -> `==`.

    The repo root is already the sandbox cwd. Inverting this both drops the
    genuinely extra writable roots and re-adds the repo, so the child's
    writable set stops matching what Dobby resolved.
    """
    repo = _git_repo(tmp_path)
    extra = tmp_path / "extra"
    extra.mkdir()
    runner = _runner(repo)
    spec = runner._resolve(
        ToolName.BUILD,
        InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="build", extra_roots=[str(extra)]),
    )

    command = build_codex_command(
        spec,
        "/opt/homebrew/bin/codex",
        spec.artifacts.output_schema_json,
        review_agent_assets_root(ASSETS),
    )
    added = [
        command.argv[i + 1]
        for i, token in enumerate(command.argv)
        if token == "--add-dir"
    ]

    assert str(spec.repo_root) not in added
    assert str(extra.resolve()) in added


# ------------------------------------------------------- MCP disable overrides
def test_every_configured_mcp_server_is_disabled_for_review(tmp_path: Path) -> None:
    """Kills `not isinstance(server_name, str) or server_name in seen` -> `and`.

    Review runs must disable every inherited MCP server. With `and`, a name
    already seen is emitted again rather than skipped, so the dedupe that keeps
    the override list bounded stops working.
    """
    from dobby_subagent_mcp.backends.codex.command import _mcp_disable_overrides

    home = tmp_path / "config.toml"
    home.write_text(
        "[mcp_servers.fetchaller]\ncommand = 'x'\n"
        "[mcp_servers.ghidra]\ncommand = 'y'\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    # The repo-level config redeclares `fetchaller`. Overrides are collected
    # from both files, so this is what actually exercises the `seen` dedupe;
    # two distinct names in a single file never reach it.
    (repo / ".codex").mkdir(parents=True)
    (repo / ".codex" / "config.toml").write_text(
        "[mcp_servers.fetchaller]\ncommand = 'z'\n", encoding="utf-8"
    )

    overrides = _mcp_disable_overrides(repo, home_config_path=home, allowed=())

    # Exactly one entry per server, the first config's: no duplicates.
    assert overrides == [
        'mcp_servers={"fetchaller"={enabled=false,command="x"},"ghidra"={enabled=false,command="y"}}'
    ]
