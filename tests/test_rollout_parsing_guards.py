"""Type guards in the rollout reader, path containment, and failure carry-over.

Each `isinstance(...) and isinstance(...)` in the rollout reader decides whether
a record is admitted as evidence. Relaxing one to `or` lets a malformed record
through into the verification chain, where it is counted as a spawn, a start, or
a delivery that never happened.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dobby_subagent_mcp.models import (
    Completeness,
    GhidraUsageMode,
    InvocationRequest,
    ReviewAgent,
    RunArtifacts,
    ToolName,
)
from dobby_subagent_mcp.paths import create_run_artifacts
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from dobby_subagent_mcp.repo_state import (
    _path_is_within_repo,
)

ASSETS = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"


def _runner() -> DobbyRunner:
    return DobbyRunner(
        prompts_root=ASSETS / "prompts",
        worker_schema_path=ASSETS / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(ASSETS),
    )


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


# ------------------------------------------------------ review model routing
def test_direct_and_orchestrated_review_pick_different_effort(tmp_path: Path) -> None:
    """Kills `tool == REVIEW and review_uses_orchestrator(...)` -> `or`.

    A direct review runs the reviewer at the caller's effort; an orchestrated
    one runs a cheap parent that only launches and waits.
    """
    repo = _repo(tmp_path)
    runner = _runner()

    direct = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="p", agents=[ReviewAgent.SECURITY]),
    )
    orchestrated = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo), 
            provider="codex", model="gpt-6.1-sol", prompt="p",
            agents=[ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS],
        ),
    )

    assert direct.reasoning_effort == "medium"
    assert orchestrated.reasoning_effort == "low"
    assert direct.model == orchestrated.model == "gpt-6.1-sol"


# --------------------------------------------------------------- path guard
@pytest.mark.parametrize(
    "path, inside",
    [
        ("inside.py", True),
        ("nested/deep.py", True),
        ("../outside.py", False),
        ("/etc/passwd", False),
    ],
)
def test_path_within_repo(tmp_path: Path, path: str, inside: bool) -> None:
    repo = _repo(tmp_path).resolve()
    assert _path_is_within_repo(path, repo) is inside


def test_path_within_repo_resolves_non_existent_paths(tmp_path: Path) -> None:
    """Kills `candidate.resolve(strict=False)` -> `strict=True`.

    Paths are checked before the worker creates them, so strict resolution
    would raise instead of answering.
    """
    repo = _repo(tmp_path).resolve()
    assert _path_is_within_repo("does/not/exist/yet.py", repo) is True
    assert _path_is_within_repo(str(tmp_path / "elsewhere" / "x.py"), repo) is False


# ------------------------------------------- background failure carry-over
def _persisted(tmp_path: Path, **overrides) -> RunArtifacts:
    payload = {
        "status": "error",
        "summary": "RuntimeError: the real cause",
        "warnings": ["private runtime could not be deleted"],
        "duration_ms": 4321,
        "result_state": "final",
    }
    payload.update(overrides)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    artifacts = create_run_artifacts(repo)
    artifacts.result_json.write_text(json.dumps(payload), encoding="utf-8")
    return artifacts


def _response(**overrides):
    from dobby_subagent_mcp.models import ToolResponse

    base = dict(
        task_id="t", tool=ToolName.BUILD, status="error",
        summary="Background run failed: the real cause",
        completeness=Completeness.BLOCKED, provider="codex", model="m", reasoning_effort="high",
        artifact_paths={}, repo_root="/tmp/repo", warnings=["Background run failed: the real cause"],
    )
    base.update(overrides)
    return ToolResponse(**base)


class _Spec:
    def __init__(self, artifacts: RunArtifacts):
        self.artifacts = artifacts


def test_runner_summary_and_warnings_are_carried_into_the_background_response(
    tmp_path: Path,
) -> None:
    """Kills the `isinstance(x, str) and x.strip()` guards on both fields."""
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    merged = BackgroundRunManager._with_persisted_failure_detail(
        _Spec(_persisted(tmp_path)), _response()
    )

    assert merged.warnings == [
        "RuntimeError: the real cause",
        "private runtime could not be deleted",
    ]
    assert merged.duration_ms == 4321


def test_blank_persisted_fields_are_not_carried(tmp_path: Path) -> None:
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    merged = BackgroundRunManager._with_persisted_failure_detail(
        _Spec(_persisted(tmp_path, summary="   ", warnings=["  ", 7, "kept"])),
        _response(),
    )
    assert merged.warnings == ["kept"]


def test_a_recorded_duration_does_not_overwrite_a_real_one(tmp_path: Path) -> None:
    """Kills `response.duration_ms in (None, 0)` and the isinstance guard.

    The runner's measurement fills a gap; it must not replace a duration the
    background layer already measured.
    """
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    merged = BackgroundRunManager._with_persisted_failure_detail(
        _Spec(_persisted(tmp_path)), _response(duration_ms=999)
    )
    assert merged.duration_ms == 999

    merged_zero = BackgroundRunManager._with_persisted_failure_detail(
        _Spec(_persisted(tmp_path)), _response(duration_ms=0)
    )
    assert merged_zero.duration_ms == 4321


def test_a_placeholder_artifact_is_never_folded_in(tmp_path: Path) -> None:
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    original = _response()
    merged = BackgroundRunManager._with_persisted_failure_detail(
        _Spec(_persisted(tmp_path, result_state="placeholder")), original
    )
    assert merged is original


def test_only_a_persisted_error_object_is_folded_in(tmp_path: Path) -> None:
    """A JSON array is not a result, and a successful result explains no failure."""
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    original = _response()
    succeeded = _persisted(tmp_path, status="success", summary="a success summary")
    assert BackgroundRunManager._with_persisted_failure_detail(_Spec(succeeded), original) is original

    succeeded.result_json.write_text(json.dumps(["status", "error"]), encoding="utf-8")
    assert BackgroundRunManager._with_persisted_failure_detail(_Spec(succeeded), original) is original


# ------------------------------------- reverse-engineer details on failure
def test_reverse_engineer_failure_details_only_for_that_tool(tmp_path: Path) -> None:
    """Kills `if spec.tool != ToolName.REVERSE_ENGINEER:` -> `==`."""
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    repo = _repo(tmp_path)
    runner = _runner()

    plan_spec = runner._resolve(ToolName.PLAN, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="p"))
    assert BackgroundRunManager._background_failure_response(plan_spec, "x").reverse_engineer_details is None

    re_spec = runner._resolve(
        ToolName.REVERSE_ENGINEER, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol", prompt="p")
    )
    details = BackgroundRunManager._background_failure_response(re_spec, "x").reverse_engineer_details
    assert details is not None
    assert details.ghidra.mode in {
        GhidraUsageMode.NOT_CONFIGURED,
        GhidraUsageMode.PRELAUNCH_FAILURE,
    }


def test_agents_on_a_non_review_tool_are_rejected_outright(tmp_path: Path) -> None:
    """`_resolve` refuses review lenses on any other tool.

    This guard is why the later `tool == REVIEW and review_uses_orchestrator(...)`
    branch cannot be reached with a non-review tool, and therefore why mutating
    that `and` to `or` is an equivalent mutant rather than a test gap: by then
    either the tool is REVIEW or `agents` is empty.
    """
    repo = _repo(tmp_path)
    runner = _runner()

    with pytest.raises(ValueError, match="agents is only supported when tool=review"):
        runner._resolve(
            ToolName.PLAN,
            InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-6.1-sol",
                prompt="p", agents=[ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS]
            ),
        )
