from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil

import pytest

from dobby_subagent_mcp.catalog import load_codex_catalog
from dobby_subagent_mcp.models import (
    InvocationRequest,
    Provider,
    ReviewAgent,
    ReviewExecutionEvidence,
    RunStatus,
    ToolName,
)
from dobby_subagent_mcp.server import create_runner


RUN_LIVE_V2 = os.environ.get("DOBBY_RUN_LIVE_V2") == "1"
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(
    not RUN_LIVE_V2,
    reason="set DOBBY_RUN_LIVE_V2=1 to use the authenticated Codex CLI",
)
@pytest.mark.asyncio
async def test_authenticated_codex_cli_multi_agent_v2_smoke() -> None:
    codex_binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
    assert codex_binary is not None, "CODEX_BINARY or codex on PATH is required"
    runner = create_runner()
    runner.codex_binary = codex_binary
    request = InvocationRequest(provider="codex", model=load_codex_catalog(codex_binary).suggested_model,
        prompt=(
            "Perform a narrow read-only smoke review of the MCP version helper. "
            "Return no finding unless there is a concrete defect."
        ),
        repo_root=str(REPO_ROOT),
        files=["src/dobby_subagent_mcp/_version.py"],
        timeout_seconds=600,
        agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    response = await runner.run(ToolName.REVIEW, request)

    assert response.status == RunStatus.SUCCESS
    assert response.review_details is not None
    assert response.review_details.execution_evidence == ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS
    assert response.review_details.manifest_validated is True
    assert response.review_details.coverage_complete is True
    assert response.review_details.completed_agents == 2
    assert response.review_details.partial_agents == 0
    assert response.review_details.blocked_agents == 0
    assert response.review_details.failed_agents == 0


def _notes(root: Path) -> Path:
    """Planning notes in no repository."""
    notes = root / "notes"
    notes.mkdir()
    (notes / "plan.md").write_text("# Plan\nShip on Friday. The plan token is OSPREY-3318.\n", encoding="utf-8")
    (notes / "risks.md").write_text("# Risks\nThe risk token is PUFFIN-7741.\n", encoding="utf-8")
    return notes


def _folder_state(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.rglob("*")}


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(not RUN_LIVE_V2, reason="set DOBBY_RUN_LIVE_V2=1 to use the authenticated Codex CLI")
@pytest.mark.asyncio
async def test_authenticated_codex_no_repo_run_and_its_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A no-repo run works outside git, and its follow-up forks the session from another working directory."""
    from mcp.server.mcpserver import Context

    from dobby_subagent_mcp import server as server_module
    from dobby_subagent_mcp.catalog import CatalogService

    codex_binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
    assert codex_binary is not None, "CODEX_BINARY or codex on PATH is required"
    monkeypatch.setenv("CODEX_BINARY", codex_binary)
    catalogs = CatalogService({Provider.CODEX: lambda: load_codex_catalog(codex_binary)})
    model = catalogs.get(Provider.CODEX).suggested_model
    server, _runner, _background = server_module._build_server(catalogs=catalogs, advertise_catalog=False)
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    notes = _notes(tmp_path)
    before = _folder_state(notes)

    async def run(name: str, **arguments: object):  # type: ignore[no-untyped-def]
        handle = await tools[name].run({"repo_root": "no-repo", "reasoning_effort": "low", **arguments}, Context())
        lookup = await tools["wait_run"].run(
            {"repo_root": "no-repo", "task_id": handle.task_id, "timeout_seconds": 1200}, Context()
        )
        return handle.task_id, lookup.result

    parent_id, parent = await run(
        "start_run", tool="plan", provider="codex", model=model, files=[str(notes / "plan.md")],
        prompt="Read the named file and put its token, exactly, in important_facts.",
    )
    assert parent.status == RunStatus.SUCCESS, (parent.summary, parent.warnings)
    assert any("OSPREY-3318" in fact for fact in parent.important_facts), parent.important_facts

    _follow_id, follow = await run(
        "continue_run", task_id=parent_id, files=[str(notes / "risks.md")],
        prompt="Put the token from your first turn and the token of the newly named file, exactly, in "
        "important_facts.",
    )
    assert follow.status == RunStatus.SUCCESS, (follow.summary, follow.warnings)
    for token in ("OSPREY-3318", "PUFFIN-7741"):
        assert any(token in fact for fact in follow.important_facts), follow.important_facts
    assert _folder_state(notes) == before


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(not RUN_LIVE_V2, reason="set DOBBY_RUN_LIVE_V2=1 to use the authenticated Codex CLI")
@pytest.mark.asyncio
async def test_authenticated_codex_no_repo_multi_agent_review(tmp_path: Path) -> None:
    codex_binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
    assert codex_binary is not None, "CODEX_BINARY or codex on PATH is required"
    runner = create_runner()
    runner.codex_binary = codex_binary
    request = InvocationRequest(
        provider="codex", model=load_codex_catalog(codex_binary).suggested_model,
        prompt="Give a skeptical review of these planning notes.",
        repo_root="no-repo", extra_roots=[str(_notes(tmp_path))], timeout_seconds=600,
        agents=[ReviewAgent.CORRECTNESS, ReviewAgent.ARCHITECTURE],
    )

    response = await runner.run(ToolName.REVIEW, request)

    assert response.status == RunStatus.SUCCESS, response.warnings
    assert response.repo_root == "no-repo"
    assert response.review_details.manifest_validated is True, response.warnings
    assert response.review_details.coverage_complete is True, response.warnings
