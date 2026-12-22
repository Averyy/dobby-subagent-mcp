"""Live Claude runs. Opt in with ``DOBBY_RUN_LIVE_CLAUDE=1``; they spend a little of the plan, on Haiku."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from mcp.server.mcpserver import Context

from dobby_subagent_mcp import claude_cli
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.binaries import worker_binary
from dobby_subagent_mcp.catalog import CatalogService, load_claude_catalog
from dobby_subagent_mcp.models import NO_REPO, Provider, RunStatus
from test_live_codex_build import check_a_live_follow_up

pytestmark = [
    pytest.mark.live,
    pytest.mark.live_auth,
    pytest.mark.skipif(os.environ.get("DOBBY_RUN_LIVE_CLAUDE") != "1", reason="set DOBBY_RUN_LIVE_CLAUDE=1"),
]


def _haiku(catalogs: CatalogService) -> str:
    return next(option.model for option in catalogs.get(Provider.CLAUDE).models if "haiku" in option.model)


def _kept_by_claude() -> set[Path]:
    config = claude_cli.config_dir()
    return {path for name in ("projects", "session-env", "file-history") for path in (config / name).glob("*")}


@pytest.mark.asyncio
async def test_a_live_claude_follow_up_remembers_its_session_and_keeps_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalogs = CatalogService({Provider.CLAUDE: lambda: load_claude_catalog(worker_binary(Provider.CLAUDE))})
    await check_a_live_follow_up(tmp_path, monkeypatch, Provider.CLAUDE, model=_haiku(catalogs))


@pytest.mark.asyncio
async def test_a_live_run_without_a_repository_reads_its_file_and_can_be_continued(tmp_path: Path) -> None:
    catalogs = CatalogService({Provider.CLAUDE: lambda: load_claude_catalog(worker_binary(Provider.CLAUDE))})
    server, _runner, _background = server_module._build_server(catalogs=catalogs, advertise_catalog=False)
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    note = tmp_path / "note.txt"
    note.write_text("The harbour code is 7319.\n", encoding="utf-8")
    before = _kept_by_claude()

    first = await tools["research"].run(
        {
            "repo_root": NO_REPO, "provider": "claude", "model": _haiku(catalogs), "reasoning_effort": "low",
            "prompt": "What is the harbour code in the named file? Do not search the web.", "files": [str(note)],
        },
        Context(),
    )
    handle = await tools["continue_run"].run(
        {"repo_root": NO_REPO, "task_id": first.task_id, "prompt": "Repeat the harbour code from memory, reading nothing."},
        Context(),
    )
    lookup = await tools["wait_run"].run(
        {"repo_root": NO_REPO, "task_id": handle.task_id, "timeout_seconds": 600}, Context()
    )

    assert first.status == RunStatus.SUCCESS and "7319" in first.model_dump_json(), first
    assert lookup.result.status == RunStatus.SUCCESS and "7319" in lookup.result.model_dump_json(), lookup.result
    kept = [path.name for path in _kept_by_claude() - before]
    ids = [first.task_id, handle.task_id]
    ids += [claude_cli.run_session_id(task_id) for task_id in ids]
    assert not [name for name in kept if any(run in name for run in ids)]
