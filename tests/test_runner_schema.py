import asyncio
import base64
from collections.abc import Sequence
from conftest import needs_enforced_permissions
from fake_process import StreamingFake
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
import dobby_subagent_mcp.backends.codex.runtime as runtime_module
import dobby_subagent_mcp.runner as runner_module
import dobby_subagent_mcp.paths as paths_module
from dataclasses import replace
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import pytest
from pydantic import ValidationError

from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import (
    Completeness,
    DEFAULT_TIMEOUT_SECONDS,
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    RECURSION_GUARD_ENV,
    ResultArtifactState,
    ReviewAgent,
    ReviewAgentExecutionStatus,
    ReviewDetails,
    ReviewExecutionEvidence,
    ReviewOrchestrationProtocol,
    StopReason,
    ToolName,
    ToolResponse,
    RunStatus,
    WorkerResult,
)
from dobby_subagent_mcp.paths import PathResolutionError, reverse_engineer_default_writable_roots
from dobby_subagent_mcp.review_agents import (
    REVIEW_AGENT_DEFINITIONS,
    review_agent_assets_root,
)
from dobby_subagent_mcp.backends.codex.diagnostics import (
    _augment_codex_error,
    _collect_sandbox_violations,
    _first_meaningful_output_line,
    _stall_diagnostics,
)
from dobby_subagent_mcp.backends.codex.rollouts import (
    _review_execution_diagnostics,
    _quarantined_review_worker_result,
    _review_rollout_evidence as _raw_review_rollout_evidence,
    _rollout_validation_issues,
    ReviewRolloutAgentEvidence,
    ReviewRolloutEvidence,
    _salvaged_review_worker_result_from_rollouts,
    _verified_review_worker_result_from_rollouts,
)
from dobby_subagent_mcp.backends.codex.runtime import (
    _mirror_runtime_config_references,
    _rewrite_path_prefix,
)
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.process import _create_process_with_deadline, _shielded_terminate_process
from dobby_subagent_mcp.acp_events import map_stream
from dobby_subagent_mcp.backends.codex.events import map_codex_chunk
from dobby_subagent_mcp.result_contract import _strict_child_worker_result, _strict_worker_result
from dobby_subagent_mcp.runner import (
    DobbyRunner,
    _execute_process_with_streaming_logs,
)
from dobby_subagent_mcp.backends.base import RunExit, WorkerOutcome
from dobby_subagent_mcp.backends.codex.worker import stall_threshold_for_effort as _stall_threshold_for_effort
from dobby_subagent_mcp.backends.codex.worker import summary_hints
from dobby_subagent_mcp.finalize import (
    protected_paths_changed_during_read_only_warning,
    protected_paths_changed_error,
    protected_paths_changed_warning,
    resolve_summary,
    with_runtime_cleanup_failure,
)
from dobby_subagent_mcp.ownership import cleanup_private_runtime
from dobby_subagent_mcp.fsutil import write_private_text as _write_private_text
from dobby_subagent_mcp.review_common import rerun_lens_next_steps as _rerun_lens_next_steps
from dobby_subagent_mcp.repo_state import (
    _build_repo_snapshot,
    _changed_status_files,
    _git_status,
    _path_fingerprint,
)
from dobby_subagent_mcp.reverse_engineer_details import (
    _ghidra_usage_mode,
    reverse_engineer_details_for_run as _reverse_engineer_details_for_run,
    reverse_engineer_failure_details as _reverse_engineer_failure_details,
)


def _request(**overrides) -> InvocationRequest:
    """Build an InvocationRequest bypassing the minimum timeout for unit tests."""
    defaults = dict(
        prompt="test prompt",
        files=[],
        important_context=None,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        extra_roots=[],
        provider=Provider.CODEX,
        model="gpt-6.1-sol",
        reasoning_effort=None,
        agents=[],
        danger=False,
    )
    defaults.update(overrides)
    return InvocationRequest.model_construct(**defaults)


def _codex_jsonl(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def _ghidra_mcp_call(call_id: str, tool: str) -> list[dict]:
    item = {"id": call_id, "type": "mcp_tool_call", "server": "ghidra", "tool": tool, "arguments": {},
            "result": None, "error": None}
    return [
        {"type": "item.started", "item": {**item, "status": "in_progress"}},
        {"type": "item.completed", "item": {**item, "status": "completed"}},
    ]


# A 0.171 --json reverse-engineering run: three startup MCP calls, then one
# shell command that dispatches through the mounted helper.
_GHIDRA_HELPER_RUN_STDOUT = _codex_jsonl(
    *_ghidra_mcp_call("item_0", "list_instances"),
    *_ghidra_mcp_call("item_1", "connect_instance"),
    *_ghidra_mcp_call("item_2", "check_tools"),
    {
        "type": "item.started",
        "item": {
            "id": "item_3",
            "type": "command_execution",
            "command": (
                "python3 - <<'EOF'\n"
                "open_programs = gh.dispatch_get('/list_open_programs')\n"
                "strings = gh.dispatch_get('/search_strings', params={'search_term': 'Dirac'})\nEOF"
            ),
            "aggregated_output": "",
            "exit_code": None,
            "status": "in_progress",
        },
    },
)


def _rollout_evidence(
    agents: list[ReviewAgent],
    *,
    statuses: dict[ReviewAgent, str] | None = None,
):
    statuses = statuses or {}
    observations = []
    for agent in agents:
        status = ReviewAgentExecutionStatus(statuses.get(agent, "completed"))
        if status == ReviewAgentExecutionStatus.COMPLETED:
            completeness = Completeness.FULL
        elif status == ReviewAgentExecutionStatus.PARTIAL:
            completeness = Completeness.PARTIAL
        elif status == ReviewAgentExecutionStatus.BLOCKED:
            completeness = Completeness.BLOCKED
        else:
            completeness = None
        task_name = f"dobby_review_{agent.value}"
        child_result = (
            WorkerResult(
                summary=f"{agent.value} review {status.value}",
                completeness=completeness,
                important_facts=[f"{agent.value} independently verified finding"],
                next_steps=[f"{agent.value} independently verified next step"],
                files_changed=[],
                warnings=[],
                refused=False,
                file_diffs=[],
            )
            if completeness is not None
            else None
        )
        observations.append(
            ReviewRolloutAgentEvidence(
                review_agent=agent.value,
                task_name=task_name,
                agent_role=task_name,
                spawn_attempt_count=1,
                # 0.169+ v2 children: no started event; the spawn output
                # names the child's path.
                started_count=0,
                child_thread_ids=(f"thread-{agent.value}",) if child_result is not None else (),
                child_roles=(task_name,) if child_result is not None else (),
                delivered_count=1 if child_result is not None else 0,
                child_result=child_result,
                # A lens that never delivered a result never reached a
                # terminal event either. Claiming otherwise here is what let
                # the partial-coverage tests pass against a broken runner.
                terminal_event_count=1 if child_result is not None else 0,
                child_multi_agent_versions=("v2",) if child_result is not None else (),
                spawn_output_task_names=(f"/root/{task_name}",) if child_result is not None else (),
            )
        )
    return ReviewRolloutEvidence(
        collected=True,
        agents=tuple(observations),
        validation_issues=(),
    )


def _fernet_shaped_token(ciphertext_length: int = 2944, *, version: int = 0x80, padded: bool = True) -> str:
    """URL-safe base64 bytes laid out like the Fernet token codex-cli 0.171 persists.

    Version byte, 8-byte timestamp, 16-byte IV, ``ciphertext_length`` bytes of
    AES-CBC ciphertext, then a 32-byte HMAC. The bytes are opaque, not a
    decryptable token: Dobby checks only the structure. The default length is
    the captured correctness token's (3001 decoded bytes).
    """
    ciphertext = b"".join(
        hashlib.sha256(index.to_bytes(4, "big")).digest()
        for index in range(ciphertext_length // 32 + 1)
    )[:ciphertext_length]
    token = (
        bytes([version])
        + (1_796_365_580).to_bytes(8, "big")
        + bytes(range(16))
        + ciphertext
        + hashlib.sha256(b"hmac").digest()
    )
    encoded = base64.urlsafe_b64encode(token).decode("ascii")
    return encoded if padded else encoded.rstrip("=")


def _sub_agent_activity_item(kind: str, item_id: str, child_thread_id: str, agent_path: str) -> dict[str, object]:
    """A root ``item_completed`` SubAgentActivity record as codex-cli 0.171 writes it."""
    return {
        "type": "event_msg",
        "payload": {
            "type": "item_completed",
            "thread_id": "root-thread",
            "turn_id": "root-turn",
            "item": {
                "type": "SubAgentActivity",
                "model": None,
                "reasoning_effort": None,
                "id": item_id,
                "kind": kind,
                "agent_thread_id": child_thread_id,
                "agent_path": agent_path,
            },
        },
    }


def _write_review_rollouts(
    codex_home: Path,
    statuses: dict[ReviewAgent, Completeness | None],
    *,
    nested_call: dict | None = None,
) -> None:
    """Write a v2 rollout tree in the codex-cli 0.171 paginated-history shape.

    Each spawn has a ``call_id``, an ``item_completed`` SubAgentActivity start
    naming the child thread, and a ``function_call_output`` naming the child's
    path; each child session runs in multi-agent mode ``v2``.

    A ``None`` completeness models a lens the parent spawned but whose child
    never started: the ``spawn_agent`` call is present, and nothing else is —
    no spawn output, no child session file, no terminal event, no delivery.
    """
    sessions_root = codex_home / "sessions" / "2026" / "08" / "12"
    sessions_root.mkdir(parents=True)
    root_thread_id = "root-thread"
    root_items: list[dict[str, object]] = [
        {
            "type": "session_meta",
            "payload": {
                "id": root_thread_id,
                "session_id": root_thread_id,
                "originator": "codex_exec",
                "thread_source": "user",
                "source": "exec",
            },
        },
        {
            "type": "turn_context",
            "payload": {
                "multi_agent_version": "v2",
            },
        },
    ]
    listed_agents: list[dict[str, object]] = []
    for agent, completeness in statuses.items():
        task_name = f"dobby_review_{agent.value}"
        agent_path = f"/root/{task_name}"
        child_thread_id = f"child-{agent.value}"
        spawn_payload = {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "name": "spawn_agent",
                "namespace": "collaboration",
                "arguments": json.dumps(
                    {
                        "task_name": task_name,
                        "agent_type": task_name,
                        "fork_turns": "none",
                        "message": _fernet_shaped_token(),
                    }
                ),
            },
        }
        spawn_payload["payload"]["call_id"] = f"spawn-{agent.value}"
        root_items.append(spawn_payload)
        if completeness is None:
            # Spawn attempted, child never started. No further rollout
            # evidence exists for this lens.
            continue
        root_items.append(_sub_agent_activity_item("started", f"spawn-{agent.value}", child_thread_id, agent_path))
        root_items.append(
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": f"spawn-{agent.value}",
                    "output": json.dumps({"task_name": agent_path}),
                },
            }
        )
        assignment_digest = _fixture_assignment_digest(agent)
        child_result = WorkerResult(
            summary=(
                f"Dobby assignment {assignment_digest}: "
                f"{agent.value} child result"
            ),
            completeness=completeness,
            important_facts=[f"{agent.value} finding"],
            next_steps=[f"{agent.value} next step"],
            files_changed=[],
            warnings=[],
            refused=False,
            file_diffs=[],
        )
        root_items.append(
            _sub_agent_activity_item("completed", f"subagent-completed-{agent.value}", child_thread_id, agent_path)
        )
        root_items.append(
            {
                "type": "response_item",
                "payload": {
                    "type": "agent_message",
                    "author": agent_path,
                    "recipient": "/root",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"Message Type: FINAL_ANSWER\nTask name: /root/{task_name}\n"
                                f"Sender: {agent_path}\nPayload:\n{child_result.model_dump_json()}"
                            ),
                        }
                    ],
                },
            }
        )
        listed_agents.append(
            {
                "agent_name": agent_path,
                "agent_status": {"completed": child_result.model_dump_json()},
            }
        )
        child_items = [
            {
                "type": "session_meta",
                "payload": {
                    "id": child_thread_id,
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": root_thread_id,
                                "agent_path": agent_path,
                                "agent_role": task_name,
                            }
                        }
                    },
                    "thread_source": "subagent",
                    "agent_path": agent_path,
                    "multi_agent_version": "v2",
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "task_complete",
                    "last_agent_message": child_result.model_dump_json(),
                },
            },
        ]
        if nested_call is not None and agent == ReviewAgent.CORRECTNESS:
            child_items.insert(1, {"type": "response_item", "payload": nested_call})
        (sessions_root / f"{child_thread_id}.jsonl").write_text(
            "\n".join(json.dumps(item) for item in child_items) + "\n",
            encoding="utf-8",
        )
    root_items.extend(
        [
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "list_agents",
                    "namespace": "collaboration",
                    "call_id": "list-agents-call",
                    "arguments": "{}",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "list-agents-call",
                    "output": json.dumps({"agents": listed_agents}),
                },
            },
        ]
    )
    (sessions_root / "root.jsonl").write_text(
        "\n".join(json.dumps(item) for item in root_items) + "\n",
        encoding="utf-8",
    )


def _fixture_canonical_assignment(agent: ReviewAgent) -> str:
    return json.dumps(
        {
            "files": ["runner.py"],
            "repo_root": "/repo",
            "task_name": f"dobby_review_{agent.value}",
            "task_prompt": "Inspect the requested code",
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def _fixture_assignment_digest(agent: ReviewAgent) -> str:
    return hashlib.sha256(
        _fixture_canonical_assignment(agent).encode("utf-8")
    ).hexdigest()


def _fixture_spawn_messages(agents: list[ReviewAgent]) -> dict[str, str]:
    messages: dict[str, str] = {}
    for agent in agents:
        task_name = f"dobby_review_{agent.value}"
        canonical_assignment = _fixture_canonical_assignment(agent)
        assignment_digest = _fixture_assignment_digest(agent)
        messages[task_name] = (
            f"Required custom agent: {task_name}\n"
            f"Assigned lens: {REVIEW_AGENT_DEFINITIONS[agent].label}\n"
            f"Canonical assignment JSON: {canonical_assignment}\n"
            f"Canonical assignment SHA-256: {assignment_digest}\n"
            "Requirements:\n- return strict JSON"
        )
    return messages


def _review_rollout_evidence(
    codex_home: Path,
    agents: list[ReviewAgent],
    *,
    allow_truncated_tail: bool = False,
):
    return _raw_review_rollout_evidence(
        codex_home,
        agents,
        _fixture_spawn_messages(agents),
        allow_truncated_tail=allow_truncated_tail,
    )


@pytest.fixture(autouse=True)
def stub_snapshot_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_capture(
        repo_root: Path,
        deadline: float,
        *,
        include_head: bool,
        use_metadata_fingerprints: bool,
        protected_roots: Sequence[Path],
        temp_roots: Sequence[Path],
    ):
        _ = deadline
        return _build_repo_snapshot(
            repo_root,
            include_head=include_head,
            use_metadata_fingerprints=use_metadata_fingerprints,
            protected_roots=protected_roots,
            temp_roots=temp_roots,
        )

    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", fake_capture)


@pytest.fixture(autouse=True)
def writable_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_home = tmp_path / "codex-home"
    (codex_home / "sessions").mkdir(parents=True)
    (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (codex_home / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))


def test_worker_schema_file_is_valid_json_schema() -> None:
    schema_path = (
        Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets" / "schemas" / "worker-output.schema.json"
    )
    payload = json.loads(schema_path.read_text(encoding="utf-8"))

    assert payload["type"] == "object"
    assert payload["additionalProperties"] is False
    assert payload["required"] == [
        "summary",
        "completeness",
        "important_facts",
        "next_steps",
        "files_changed",
        "warnings",
        "refused",
        "file_diffs",
    ]


def test_private_runtime_cleanup_failure_is_returned_and_escalates_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_root = tmp_path / "private-runtime"
    (private_root / "codex-home").mkdir(parents=True)

    def fail_rmtree(_path: Path, **_kwargs: object) -> None:
        raise OSError("resource busy")

    monkeypatch.setattr("dobby_subagent_mcp.backends.codex.runtime.shutil.rmtree", fail_rmtree)
    issue = cleanup_private_runtime(private_root)

    assert issue is not None
    assert str(private_root) in issue
    assert "copied credentials and session data" in issue

    response = ToolResponse(provider="codex",
        task_id="task-1",
        tool=ToolName.REVIEW,
        status=RunStatus.SUCCESS,
        summary="review complete",
        completeness=Completeness.FULL,
        important_facts=["verified finding"],
        next_steps=[],
        files_changed=[],
        file_diffs=[],
        artifact_paths={},
        sandbox_violations=[],
        repo_root=str(tmp_path),
        warnings=["existing warning"],
        raw_output_available=True,
        model="gpt-5.5",
        reasoning_effort="medium",
    )
    escalated = with_runtime_cleanup_failure(response, issue)

    assert escalated.status == RunStatus.ERROR
    assert escalated.completeness == Completeness.BLOCKED
    assert escalated.stop_reason == StopReason.ERROR
    assert escalated.summary == issue
    # The worker's own summary is kept, right after the reason the run failed.
    assert escalated.warnings == [issue, "review complete", "existing warning"]
    assert escalated.important_facts == ["verified finding"]


@pytest.mark.parametrize("tool", list(ToolName))
def test_review_defaults_to_high_effort_and_every_other_tool_to_medium(tmp_path: Path, tool: ToolName) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(tool, _request(repo_root=str(tmp_path)))
    chosen = runner._resolve(tool, _request(repo_root=str(tmp_path), reasoning_effort="low"))

    assert spec.reasoning_effort == ("high" if tool == ToolName.REVIEW else "medium")
    assert spec.request.reasoning_effort is None
    assert chosen.reasoning_effort == "low"


@pytest.mark.parametrize("missing", ["provider", "model"])
def test_runner_refuses_to_pick_a_worker_for_the_caller(tmp_path: Path, missing: str) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    with pytest.raises(InvocationValidationError, match="provider and model are required"):
        runner._resolve(ToolName.PLAN, _request(repo_root=str(tmp_path), **{missing: None}))
    assert not (tmp_path / ".dobby").exists()


def test_review_details_remain_compatible_with_pre_v2_result_artifacts() -> None:
    details = ReviewDetails.model_validate(
        {
            "requested_review_agents": ["correctness", "regression"],
            "effective_review_agents": ["correctness", "regression"],
        }
    )

    assert details.orchestration_protocol is None
    assert details.execution_evidence is None
    assert details.execution_manifest is None
    assert details.manifest_validated is False
    assert details.coverage_complete is None
    assert details.completed_agents is None


def test_a_result_written_before_costs_were_reported_reads_back_without_one() -> None:
    old = {
        "task_id": "t", "tool": "plan", "status": "success", "summary": "s", "completeness": "full",
        "artifact_paths": {}, "repo_root": "/r", "provider": "codex", "model": "m", "reasoning_effort": "medium",
        "result_state": "final", "stop_reason": "end_turn",
    }

    result = ToolResponse.model_validate(old)

    assert result.run_usage is None
    assert ToolResponse.model_validate_json(result.model_dump_json()).run_usage is None


def test_ghidra_usage_mode_distinguishes_direct_helper_and_startup_only() -> None:
    assert _ghidra_usage_mode(["list_instances", "connect_instance", "list_open_programs"], []) == GhidraUsageMode.DIRECT_MCP
    assert _ghidra_usage_mode(["list_instances", "connect_instance"], ["list_open_programs", "search_strings"]) == GhidraUsageMode.HELPER_FALLBACK
    assert _ghidra_usage_mode(["list_instances", "connect_instance", "check_tools"], []) == GhidraUsageMode.STARTUP_ONLY
    assert _ghidra_usage_mode([], []) == GhidraUsageMode.NO_ACTIVITY


def test_reverse_engineer_details_report_helper_fallback_calls(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    spec = runner._resolve(ToolName.REVERSE_ENGINEER, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect binary"))
    spec = spec.model_copy(update={"ghidra_available": True})

    details = _reverse_engineer_details_for_run(spec, events=map_stream(map_codex_chunk, _GHIDRA_HELPER_RUN_STDOUT))

    assert details is not None
    assert details.ghidra is not None
    assert details.ghidra.mode == GhidraUsageMode.HELPER_FALLBACK
    assert details.ghidra.mcp_calls == ["list_instances", "connect_instance", "check_tools"]
    assert details.ghidra.helper_calls == ["list_open_programs", "search_strings"]


def test_reverse_engineer_failure_details_report_prelaunch_failure(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    spec = runner._resolve(ToolName.REVERSE_ENGINEER, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect binary"))
    spec = spec.model_copy(update={"ghidra_available": True})

    details = _reverse_engineer_failure_details(spec, launched=False)

    assert details is not None
    assert details.ghidra is not None
    assert details.ghidra.mode == GhidraUsageMode.PRELAUNCH_FAILURE
    assert details.ghidra.summary == "Ghidra was configured, but Dobby failed before any child Ghidra activity could run."


def test_runner_requires_valid_structured_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    prompts_root = assets_root / "prompts"
    schema_path = assets_root / "schemas" / "worker-output.schema.json"
    runner = DobbyRunner(
        prompts_root=prompts_root,
        worker_schema_path=schema_path,
        review_agents_root=review_agent_assets_root(assets_root),
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        class Result:
            returncode = 0
            stdout = f"{repo_root.resolve()}\n"
            stderr = ""

        return Result()

    monkeypatch.setattr("dobby_subagent_mcp.paths.subprocess.run", fake_run)
    artifacts = runner._resolve(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect")).artifacts
    artifacts.last_message_txt.write_text('{"summary":"ok"}', encoding="utf-8")

    with pytest.raises(RunnerError):
        codex_worker_module.load_worker_result(artifacts, allow_missing=False)


def test_single_agent_review_uses_the_chosen_model_at_high_effort(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="chosen-model", prompt="review it", agents=[ReviewAgent.CORRECTNESS]),
    )

    assert spec.model == "chosen-model"
    assert spec.reasoning_effort == "high"


def test_multi_agent_review_uses_low_parent_reasoning_by_default(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="review it", agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]),
    )

    assert spec.model == "gpt-6.1-sol"
    assert spec.reasoning_effort == "low"


def test_multi_agent_review_passes_timeout_and_agents_through_uncapped(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            timeout_seconds=1200,
        ),
    )

    assert spec.requested_timeout_seconds == 1200
    assert spec.request.timeout_seconds == 1200
    assert spec.request.agents == []
    assert spec.reasoning_effort == "high"


def test_runner_rejects_agents_for_non_review_tools(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    with pytest.raises(ValueError, match="agents is only supported when tool=review"):
        runner._resolve(
            ToolName.PLAN,
            InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="plan it", agents=[ReviewAgent.SECURITY]),
        )


def test_runner_allows_external_repo_when_repo_root_is_explicit(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    external_repo = tmp_path / "external"
    external_repo.mkdir()
    subprocess.run(["git", "init", "-q", str(external_repo)], check=True)

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.REVERSE_ENGINEER,
        InvocationRequest(provider="codex", model="gpt-6.1-sol",
            prompt=f"Investigate {external_repo}/src/main.rs",
            repo_root=str(external_repo),
        ),
    )

    assert spec.repo_root == external_repo.resolve()


def test_short_timeout_plan_uses_medium_reasoning_by_default(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.PLAN,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="plan it", timeout_seconds=300),
    )

    assert spec.model == "gpt-6.1-sol"
    assert spec.reasoning_effort == "medium"


def test_persist_request_keeps_requested_timeout_and_records_effective_timeout(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            timeout_seconds=1200,
        ),
    )
    runner._persist_request(spec)

    payload = json.loads(spec.artifacts.request_json.read_text(encoding="utf-8"))

    assert payload["request"]["timeout_seconds"] == 1200
    assert payload["resolved"]["effective_timeout_seconds"] == 1200
    assert payload["resolved"]["requested_review_agents"] == []
    assert payload["resolved"]["effective_review_agents"] == ["generalist"]


def test_persist_request_preserves_requested_review_agents_before_normalization(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    spec = runner._resolve(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        ),
    )
    runner._persist_request(spec)

    payload = json.loads(spec.artifacts.request_json.read_text(encoding="utf-8"))

    assert payload["resolved"]["requested_review_agents"] == ["correctness", "correctness", "regression"]
    assert payload["resolved"]["effective_review_agents"] == ["correctness", "regression"]


@pytest.mark.asyncio
async def test_multi_agent_review_uses_effective_timeout_for_process_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    captured_timeout: dict[str, float] = {}

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "review complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured_timeout["value"] = args[4]
        stdout_log = args[2]
        stderr_log = args[3]
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)
    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker._review_rollout_evidence",
        lambda *_args, **_kwargs: _rollout_evidence(
            [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
        ),
    )
    result = await runner.run(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            files=["runner.py"],
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=1200,
        ),
    )

    assert result.status == RunStatus.SUCCESS
    assert 1170 <= captured_timeout["value"] <= 1200
    assert result.important_facts == [
        "[correctness] correctness independently verified finding",
        "[regression and patterns] regression independently verified finding",
    ]
    assert result.review_details is not None
    # The parent reports no manifest; each lens's status is what its rollouts prove.
    assert [entry.status for entry in result.review_details.execution_manifest.agents] == [
        ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgentExecutionStatus.COMPLETED,
    ]
    assert (
        result.review_details.orchestration_protocol
        == ReviewOrchestrationProtocol.MULTI_AGENT_V2
    )
    assert (
        result.review_details.execution_evidence
        == ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS
    )
    assert result.review_details.manifest_validated is True
    assert result.review_details.execution_manifest is not None
    assert result.review_details.coverage_complete is True
    assert result.review_details.completed_agents == 2
    assert result.review_details.partial_agents == 0
    assert result.review_details.blocked_agents == 0
    assert result.review_details.failed_agents == 0


@pytest.mark.asyncio
async def test_multi_agent_review_passes_all_requested_agents_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "review complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)
    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker._review_rollout_evidence",
        lambda *_args, **_kwargs: _rollout_evidence(
            [
                ReviewAgent.SECURITY,
                ReviewAgent.ARCHITECTURE,
                ReviewAgent.CORRECTNESS,
                ReviewAgent.REGRESSION,
                ReviewAgent.PERFORMANCE,
            ]
        ),
    )
    result = await runner.run(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            agents=[
                ReviewAgent.SECURITY,
                ReviewAgent.ARCHITECTURE,
                ReviewAgent.CORRECTNESS,
                ReviewAgent.REGRESSION,
                ReviewAgent.PERFORMANCE,
            ],
            timeout_seconds=1200,
        ),
    )

    assert result.status == RunStatus.SUCCESS
    assert not any("capped" in w for w in result.warnings)


@pytest.mark.asyncio
async def test_multi_agent_review_run_renders_prompt_with_effective_timeout_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "review complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)

    result = await runner.run(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            files=["runner.py"],
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=1200,
        ),
    )

    prompt_text = Path(result.artifact_paths["prompt_txt"]).read_text(encoding="utf-8")

    assert "Timeout plan for this run: total budget `1200` seconds." in prompt_text


@pytest.mark.asyncio
async def test_runner_cancellation_terminates_spawned_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_calls = 0
            self.wait_calls = 0

        async def wait(self) -> int:
            self.wait_calls += 1
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

    process = FakeProcess()

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        return process

    streaming = asyncio.Event()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        streaming.set()
        await asyncio.sleep(3600)
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)

    task = asyncio.create_task(
        runner.run(ToolName.PLAN, _request(repo_root=str(repo_root), prompt="inspect", timeout_seconds=60))
    )
    # The request's checks run in a thread first, so the worker starts a few loop turns later.
    await asyncio.wait_for(streaming.wait(), 60)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert process.kill_calls == 1
    assert process.wait_calls == 1


def test_first_meaningful_output_line_skips_json_event_stream() -> None:
    stdout = "\n".join(
        [
            '{"type":"thread.started","thread_id":"t1"}',
            '{"type":"turn.started"}',
            "real summary line",
        ]
    )

    assert _first_meaningful_output_line(stdout) == "real summary line"
    assert _first_meaningful_output_line('{"type":"thread.started"}\n') is None


def _failed_command_stdout(*lines: str) -> str:
    """A 0.171 --json line for a failed command that printed ``lines``."""
    return json.dumps(
        {
            "type": "item.completed",
            "item": {
                "id": "item_1",
                "type": "command_execution",
                "command": "/bin/zsh -lc 'make'",
                "aggregated_output": "\n".join(lines),
                "exit_code": 1,
                "status": "failed",
            },
        }
    )


def test_collect_sandbox_violations_extracts_unique_messages() -> None:
    violations = _collect_sandbox_violations(
        _failed_command_stdout(
            "Sandbox blocked write access to /repo/tmp.txt",
            "permission denied while writing file in sandbox",
            "permission denied while writing file in sandbox",
        )
    )

    assert violations == [
        "Sandbox blocked write access to /repo/tmp.txt",
        "permission denied while writing file in sandbox",
    ]


def test_collect_sandbox_violations_ignores_non_error_json_content() -> None:
    violations = _collect_sandbox_violations(
        json.dumps(
            {
                "summary": "Research complete",
                "important_facts": [
                    "Each tool returns structured fields including `sandbox_violations`.",
                    "def _collect_sandbox_violations(*streams: str) -> list[str]:",
                    '{"type":"error","message":"Sandbox blocked write access to /repo/tmp.txt"}',
                ],
            }
        )
    )

    assert violations == []


def test_collect_sandbox_violations_ignores_plain_code_identifiers() -> None:
    violations = _collect_sandbox_violations(
        _failed_command_stdout(
            "sandbox_violations = _collect_sandbox_violations(stdout, stderr)",
            "def _collect_sandbox_violations(*streams: str) -> list[str]:",
        )
    )

    assert violations == []


def test_collect_sandbox_violations_ignores_pretty_printed_json_list_items() -> None:
    violations = _collect_sandbox_violations(
        _failed_command_stdout(
            '[',
            '  "or \\"sandbox violation\\" in lower",',
            '  "if any(token in lower for token in (\\"permission denied\\", \\"operation not permitted\\")):",',
            ']',
        )
    )

    assert violations == []


def test_collect_sandbox_violations_ignores_code_like_false_positives_in_command_output() -> None:
    violations = _collect_sandbox_violations(
        _failed_command_stdout(
            '\'{"type":"error","message":"Sandbox blocked write access to /repo/tmp.txt"}\',',
            'return (b"", b"Sandbox blocked write access to /repo/tmp.txt\\n")',
            '855 return (b"", b"Sandbox blocked write access to /repo/tmp.txt\\n")',
            'src/dobby_subagent_mcp/runner.py:806: if any(token in lower for token in ("permission denied", "operation not permitted", "read-only file system")):',
            'assert result.sandbox_violations == ["Sandbox blocked write access to /repo/tmp.txt"]',
            'or "sandbox violation" in lower',
            'or "sandbox not permitted" in lower',
        )
    )

    assert violations == []


@needs_enforced_permissions
@pytest.mark.asyncio
async def test_runner_preflights_unreadable_parent_codex_auth_before_spawning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    blocked_home = tmp_path / "blocked-codex-home"
    (blocked_home / "sessions").mkdir(parents=True)
    auth_path = blocked_home / "auth.json"
    auth_path.write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (blocked_home / "config.toml").write_text("", encoding="utf-8")
    auth_path.chmod(0o000)
    monkeypatch.setenv("CODEX_HOME", str(blocked_home))

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    async def should_not_spawn(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("preflight should have returned before spawning codex")

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", should_not_spawn)
    try:
        result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        auth_path.chmod(0o644)

    assert result.status == RunStatus.ERROR
    assert result.raw_output_available is False
    assert result.summary == (
        f"Codex CLI cannot read the parent Codex auth file at {auth_path}. "
        "Dobby seeds a private per-run Codex home for child runs, so the server process needs read access "
        "to the parent Codex auth/config files and read/write access to the private runtime home it creates "
        "under the user's cache directory (~/Library/Caches/dobby on macOS)."
    )
    assert result.warnings == [result.summary]
    assert result.sandbox_violations == [result.summary]


def _codex_summary(
    worker_result: WorkerResult | None,
    *,
    stdout: str,
    stderr: str,
    exit_code: int | None,
    timeout_hit: bool,
    error_reasons: list[str],
    stall_hit: bool = False,
) -> str:
    run = RunExit(exit_code=exit_code, timeout_hit=timeout_hit, stall_hit=stall_hit, duration_ms=0)
    lead, fallback = summary_hints(stdout, stderr, run)
    outcome = WorkerOutcome(worker_result=worker_result, lead_summary=lead, fallback_summary=fallback)
    return resolve_summary(outcome, error_reasons)


@pytest.mark.parametrize(
    ("stdout", "stderr", "exit_code", "timeout_hit", "expected"),
    [
        ('{"type":"error","message":"model rejected"}\n', "trace", 1, False, "model rejected"),
        ("", "first stderr line\nsecond", 1, True, "Codex run timed out before returning structured output"),
        ("", "\nfirst stderr line\n", 1, False, "first stderr line"),
        ("plain stdout\n", "", 1, False, "plain stdout"),
        ("", "", 3, False, "Codex exited with status 3"),
        ("", "", None, False, "Codex run failed before producing output"),
    ],
)
def test_codex_fallback_summary_prefers_the_error_event_then_its_own_output(
    stdout: str, stderr: str, exit_code: int | None, timeout_hit: bool, expected: str
) -> None:
    run = RunExit(exit_code=exit_code, timeout_hit=timeout_hit, stall_hit=False, duration_ms=0)

    _lead, fallback = summary_hints(stdout, stderr, run)

    assert fallback == expected


@pytest.mark.parametrize(
    ("exit_code", "timeout_hit", "stall_hit", "leads"),
    [
        (1, False, False, True),
        # Codex itself reported success, or never reported an exit at all.
        (0, False, False, False),
        (None, False, False, False),
        # Dobby stopped the run; its own reason explains the exit status.
        (-15, True, False, False),
        (-15, False, True, False),
    ],
)
def test_codex_error_event_leads_only_a_failure_codex_itself_reported(
    exit_code: int | None, timeout_hit: bool, stall_hit: bool, leads: bool
) -> None:
    run = RunExit(exit_code=exit_code, timeout_hit=timeout_hit, stall_hit=stall_hit, duration_ms=0)

    lead, fallback = summary_hints('{"type":"error","message":"model rejected"}\n', "trace", run)

    assert lead == ("model rejected" if leads else None)
    assert fallback == "model rejected"


@pytest.mark.asyncio
async def test_codex_exiting_badly_without_an_answer_is_summarised_by_what_it_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing last message is expected from a failed exit, not a second error."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        returncode = 2

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return FakeProcess()

    async def fake_execute(*args, **_kwargs):  # type: ignore[no-untyped-def]
        args[2].write_text("", encoding="utf-8")
        args[3].write_text("model quota exhausted\nretrying is pointless\n", encoding="utf-8")
        return (2, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)

    result = await runner.run(ToolName.PLAN, _request(repo_root=str(repo_root), timeout_seconds=10))

    assert result.status == RunStatus.ERROR
    assert result.stop_reason == StopReason.ERROR
    assert result.summary == "model quota exhausted"
    assert result.warnings == []


def test_resolve_summary_prefers_error_reason_over_worker_summary() -> None:
    from dobby_subagent_mcp.models import WorkerResult

    worker_result = WorkerResult(
        summary="Looks good",
        completeness=Completeness.FULL,
        important_facts=[],
        next_steps=[],
        files_changed=[],
        warnings=[],
    )

    assert (
        _codex_summary(
            worker_result,
            stdout="",
            stderr="",
            exit_code=0,
            timeout_hit=False,
            error_reasons=["Review did not record completed wait results for every spawned subagent"],
        )
        == "Review did not record completed wait results for every spawned subagent"
    )


_AUTH_ERROR_STDOUT = (
    '{"type":"error","message":"Your access token could not be refreshed '
    "because your refresh token was already used. Please log out and sign in "
    'again."}\n'
    '{"type":"turn.failed","error":{"message":"Your access token could not be '
    'refreshed because your refresh token was already used."}}\n'
)


def test_resolve_summary_surfaces_codex_auth_error_over_orchestration_summary() -> None:
    # The exact production bug: a codex auth failure kills the review parent
    # before any subagent spawns, so the orchestrator reports "completed 0/N
    # subagents" in error_reasons. The real, actionable codex error (sitting in
    # stdout) must win and carry the re-login hint.
    summary = _codex_summary(
        None,
        stdout=_AUTH_ERROR_STDOUT,
        stderr="",
        exit_code=1,
        timeout_hit=False,
        error_reasons=[
            "Review orchestration incomplete: completed 0/2 subagents; spawned 0/2 subagents."
        ],
    )

    assert summary.startswith("Your access token could not be refreshed")
    assert "completed 0/2 subagents" not in summary
    assert "codex logout && codex login" in summary


def test_resolve_summary_adds_hint_for_token_expired_variant() -> None:
    stdout = (
        '{"type":"error","message":"Provided authentication token is expired. '
        'Please try signing in again."}\n'
    )
    summary = _codex_summary(
        None,
        stdout=stdout,
        stderr="",
        exit_code=1,
        timeout_hit=False,
        error_reasons=[],
    )

    assert "authentication token is expired" in summary
    assert "codex logout && codex login" in summary


def test_resolve_summary_stall_reason_not_clobbered_by_codex_error_scan() -> None:
    # A stall never emits a turn-level error, so the stall diagnostic (in
    # error_reasons) must remain the summary even though stall_hit forces a
    # non-zero exit.
    stall_reason = "Codex produced no stdout or stderr activity for 300 seconds and was killed as stalled."
    summary = _codex_summary(
        None,
        stdout="",
        stderr="",
        exit_code=-15,
        timeout_hit=False,
        error_reasons=[stall_reason],
        stall_hit=True,
    )

    assert summary == stall_reason


def test_augment_codex_error_leaves_non_auth_errors_unchanged() -> None:
    message = "Model returned invalid response_format: expected object, got array"
    assert _augment_codex_error(message) == message


def test_augment_codex_error_flags_refresh_token_reuse() -> None:
    message = (
        "Your access token could not be refreshed because your refresh token "
        "was already used. Please log out and sign in again."
    )
    augmented = _augment_codex_error(message)
    assert augmented.startswith(message)
    assert "codex logout && codex login" in augmented


def test_git_status_parses_quoted_renamed_and_filters_ignored_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_argv: list[list[str]] = []

    def fake_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        captured_argv.append(list(argv))

        class Result:
            returncode = 0
            stdout = (
                b" M normal.py\0"
                b'?? weird name "quote".py\0'
                b"R  renamed.py\0original.py\0"
                b"!! ignored.bin\0"
                # The shortest valid entry: a one-character path.
                b"?? x\0"
            )
            stderr = b""

        return Result()

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Ignored (``!!``) entries are filtered so build artifacts / caches never
    # enter the snapshot; the rename keeps only its new path.
    assert _git_status(tmp_path) == ["normal.py", 'weird name "quote".py', "renamed.py", "x"]
    # And we no longer ask git to enumerate ignored files at all.
    assert not any("--ignored=matching" in argv for argv in captured_argv)


def test_build_repo_snapshot_excludes_gitignored_paths(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / ".gitignore").write_text("build_out/\n", encoding="utf-8")
    tracked = repo_root / "keep.py"
    tracked.write_text("x = 1\n", encoding="utf-8")
    ignored_dir = repo_root / "build_out"
    ignored_dir.mkdir()
    (ignored_dir / "artifact.bin").write_text("huge", encoding="utf-8")

    # Mutating (content-fingerprint) snapshot is where the double-hash of
    # ignored trees used to happen.
    snapshot = _build_repo_snapshot(
        repo_root,
        include_head=False,
        use_metadata_fingerprints=False,
    )

    assert "keep.py" in snapshot.dirty_files
    assert not any(path.startswith("build_out") for path in snapshot.dirty_files)


def test_rewrite_path_prefix_only_replaces_at_path_boundary() -> None:
    text = 'x = "~/.codex/config.toml"\ny = "~/.codex-backup/keep"\nz = "~/.codex"\n'
    out = _rewrite_path_prefix(text, "~/.codex", "/private/child-home")

    assert '"/private/child-home/config.toml"' in out  # real reference rewritten
    assert '"~/.codex-backup/keep"' in out  # sibling name left intact
    assert '"/private/child-home"' in out  # bare reference (quote boundary) rewritten


def test_write_private_text_creates_owner_only_file(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    _write_private_text(target, "[mcp_servers.x]\nkey = 'secret'\n")

    assert target.read_text(encoding="utf-8") == "[mcp_servers.x]\nkey = 'secret'\n"
    assert target.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_shielded_terminate_reaps_process_despite_outer_cancel() -> None:
    class _StubbornProcess:
        """A codex that ignores SIGTERM and only dies on SIGKILL."""

        def __init__(self) -> None:
            self.returncode: int | None = None
            self.terminated = False
            self.killed = False

        def terminate(self) -> None:
            self.terminated = True  # ignored: does not set returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            while self.returncode is None:
                await asyncio.sleep(0.005)
            return self.returncode

    process = _StubbornProcess()

    async def caller() -> None:
        await _shielded_terminate_process(process, timeout=0.05, kill_process_group=False)

    task = asyncio.ensure_future(caller())
    await asyncio.sleep(0)  # let the terminate escalation start
    task.cancel()  # cancel the outer await mid-reap
    with suppress(asyncio.CancelledError):
        await task

    # The escalation must still have completed and reaped the process.
    assert process.terminated is True
    assert process.killed is True
    assert process.returncode is not None


def test_path_fingerprint_handles_directories(tmp_path: Path) -> None:
    directory = tmp_path / "ignored-dir"
    directory.mkdir()
    nested = directory / "nested.txt"
    nested.write_text("one", encoding="utf-8")

    first = _path_fingerprint(directory)
    nested.write_text("two", encoding="utf-8")

    assert _path_fingerprint(directory) != first


def test_metadata_snapshot_detects_changes_to_existing_dirty_file(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    dirty_file = repo_root / "dirty.txt"
    dirty_file.write_text("one", encoding="utf-8")

    before = _build_repo_snapshot(
        repo_root,
        include_head=False,
        use_metadata_fingerprints=True,
    )
    time.sleep(0.001)
    dirty_file.write_text("two", encoding="utf-8")
    after = _build_repo_snapshot(
        repo_root,
        include_head=False,
        use_metadata_fingerprints=True,
    )

    assert _changed_status_files(before, after) == ["dirty.txt"]


def test_v2_review_manifest_from_completed_evidence_is_validated() -> None:
    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        _rollout_evidence([ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]),
    )

    assert diagnostics.manifest_validated is True
    assert diagnostics.all_completed is True
    assert diagnostics.usable_count == 2
    assert diagnostics.warnings == []


def test_same_result_delivered_through_both_channels_is_one_delivery(
    tmp_path: Path,
) -> None:
    """review.md asks the parent to observe two channels for the same result.

    The child emits a FINAL_ANSWER message and list_agents reports a completed
    payload. Counting distinct payload *bytes* made a one-byte formatting
    difference between those copies look like a second delivery — an integrity
    failure that quarantined a review in which every lens had succeeded.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    # Re-emit the correctness lens's list_agents payload with trailing
    # whitespace: same result, different bytes.
    root_rollout = next((codex_home / "sessions").rglob("root.jsonl"))
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") != "function_call_output" or payload.get("call_id") != "list-agents-call":
            continue
        listed = json.loads(payload["output"])
        for entry in listed["agents"]:
            if entry["agent_name"].endswith("correctness"):
                entry["agent_status"]["completed"] += "\n"
        payload["output"] = json.dumps(listed)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    correctness = evidence.by_task_name["dobby_review_correctness"]
    assert correctness.delivered_count == 1
    assert correctness.observed_status == ReviewAgentExecutionStatus.COMPLETED

    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )
    assert diagnostics.validation_issues == ()
    assert diagnostics.manifest_validated is True
    assert diagnostics.usable_count == 2
    assert _verified_review_worker_result_from_rollouts(evidence).important_facts == [
        "[correctness] correctness finding",
        "[regression and patterns] regression finding",
    ]


def test_two_genuinely_different_delivered_results_still_fail_integrity(
    tmp_path: Path,
) -> None:
    """Semantic counting must not excuse a second, different result."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = next((codex_home / "sessions").rglob("root.jsonl"))
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") != "function_call_output" or payload.get("call_id") != "list-agents-call":
            continue
        listed = json.loads(payload["output"])
        for entry in listed["agents"]:
            if entry["agent_name"].endswith("correctness"):
                swapped = json.loads(entry["agent_status"]["completed"])
                swapped["important_facts"] = ["a different finding entirely"]
                entry["agent_status"]["completed"] = json.dumps(swapped)
        payload["output"] = json.dumps(listed)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    correctness = evidence.by_task_name["dobby_review_correctness"]
    assert correctness.observed_status == ReviewAgentExecutionStatus.FAILED
    assert correctness.child_result is None


def test_v2_review_partial_coverage_survives_a_lens_that_never_delivered(
    tmp_path: Path,
) -> None:
    """A lens that never starts must not discard the lens that did deliver.

    Drives ``_review_rollout_evidence`` over a real rollout tree rather than a
    synthetic evidence helper, because the helper is what previously let this
    path pass while production returned ``status: error``.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: None,
        },
    )
    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.collected is True
    assert evidence.validation_issues == ()
    regression = evidence.by_task_name["dobby_review_regression"]
    assert regression.terminal_event_count == 0
    assert regression.child_result is None
    assert [agent.observed_status for agent in evidence.agents] == [
        ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgentExecutionStatus.FAILED,
    ]

    worker_result = _verified_review_worker_result_from_rollouts(evidence)
    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )

    # The manifest is honest about the failure, so its integrity holds.
    assert diagnostics.validation_issues == ()
    assert diagnostics.manifest_validated is True
    assert diagnostics.usable_count == 1
    assert diagnostics.failed_count == 1
    assert diagnostics.all_completed is False

    # The failure is reported as lost coverage, not as tampering.
    assert any(
        "dobby_review_regression delivered no usable review result" in issue
        for issue in diagnostics.coverage_issues
    )
    # Previously unreachable: a validated manifest reporting a failed lens.
    assert any(
        "0 blocked, and 1 failed of 2 selected review agents" in warning
        for warning in diagnostics.warnings
    )

    # The surviving lens's independently verified findings are still returned.
    assert worker_result.completeness == Completeness.PARTIAL
    assert "[correctness] correctness finding" in worker_result.important_facts
    assert diagnostics.manifest.agents[1].status == ReviewAgentExecutionStatus.FAILED


def test_failed_lens_prose_never_reaches_the_caller_through_review_details(
    tmp_path: Path,
) -> None:
    """A failed lens contributes no words, not just no findings.

    ``child_result`` can be populated for a lens whose evidence still failed,
    so keying the per-agent manifest summary on the payload merely existing let
    an excluded child's own prose out through ``review_details``.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )
    leaked = "regression child result"
    assert any(
        agent.child_result is not None and leaked in agent.child_result.summary
        for agent in evidence.agents
    )

    # Force the regression lens to fail while keeping its delivered payload,
    # which is exactly the shape a spawn-contract violation produces.
    agents = tuple(
        agent
        if agent.task_name != "dobby_review_regression"
        else replace(
            agent,
            spawn_contract_issues=(
                'dobby_review_regression spawn did not use fork_turns="none"',
            ),
        )
        for agent in evidence.agents
    )
    tainted = replace(evidence, agents=agents)
    regression = tainted.by_task_name["dobby_review_regression"]
    assert regression.observed_status == ReviewAgentExecutionStatus.FAILED
    assert regression.child_result is not None

    verified = _verified_review_worker_result_from_rollouts(tainted)
    rendered = json.dumps(verified.model_dump(mode="json"))

    assert leaked not in rendered
    assert "regression finding" not in rendered
    entry = next(
        agent
        for agent in _review_execution_diagnostics(
            [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION], tainted
        ).manifest.agents
        if agent.task_name == "dobby_review_regression"
    )
    assert entry.status == ReviewAgentExecutionStatus.FAILED
    assert "No usable delivered child result" in entry.summary
    # The lens that did pass is still reported in full.
    assert "[correctness] correctness finding" in verified.important_facts


def test_v2_review_survives_a_lens_the_parent_never_spawned(
    tmp_path: Path,
) -> None:
    """A missing spawn removes one lens; it does not discard the others.

    A shortfall in the global spawn count used to be a run-wide integrity
    failure, which quarantined every lens that had delivered verified findings.
    An excess still is one, because it means something ran that was not asked
    for.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: None,
        },
    )
    # Drop the regression spawn call entirely, so the parent never even tried.
    root_rollout = next((codex_home / "sessions").glob("**/root.jsonl"))
    kept = []
    for line in root_rollout.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        payload = item.get("payload", {})
        if payload.get("name") == "spawn_agent" and "regression" in payload.get("arguments", ""):
            continue
        kept.append(line)
    root_rollout.write_text("\n".join(kept) + "\n", encoding="utf-8")

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.validation_issues == ()
    regression = evidence.by_task_name["dobby_review_regression"]
    assert regression.spawn_attempt_count == 0
    assert regression.observed_status == ReviewAgentExecutionStatus.FAILED

    worker_result = _verified_review_worker_result_from_rollouts(evidence)
    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )

    assert diagnostics.manifest_validated is True
    assert diagnostics.usable_count == 1
    assert any("spawn_attempts=0" in issue for issue in diagnostics.coverage_issues)
    assert "[correctness] correctness finding" in worker_result.important_facts


def test_v2_review_rollouts_verify_child_role_delivery_and_blocked_status(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.BLOCKED,
        },
    )
    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )
    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )

    assert evidence.collected is True
    assert evidence.validation_issues == ()
    assert [agent.observed_status for agent in evidence.agents] == [
        ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgentExecutionStatus.BLOCKED,
    ]
    assert diagnostics.manifest_validated is True
    assert diagnostics.execution_evidence == ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS
    assert diagnostics.usable_count == 1
    assert diagnostics.blocked_count == 1


def test_v2_review_rollouts_treat_all_blocked_children_as_unusable(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.BLOCKED,
            ReviewAgent.REGRESSION: Completeness.BLOCKED,
        },
    )
    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )
    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )

    assert diagnostics.manifest_validated is True
    assert diagnostics.blocked_count == 2
    assert diagnostics.usable_count == 0


def test_v2_review_rollouts_ignore_interim_messages_and_bind_exact_final_delivery(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    interim = {
        "type": "response_item",
        "payload": {
            "type": "agent_message",
            "author": "/root/dobby_review_correctness",
            "recipient": "/root",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Message Type: MESSAGE\nTask name: /root/dobby_review_correctness\n"
                        "Sender: /root/dobby_review_correctness\nPayload:\nstill working"
                    ),
                }
            ],
        },
    }
    root_rollout.write_text(
        root_rollout.read_text(encoding="utf-8") + json.dumps(interim) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].delivered_count == 1
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.COMPLETED

    root_rollout.write_text(
        root_rollout.read_text(encoding="utf-8").replace(
            "correctness finding",
            "different parent payload",
            1,
        ),
        encoding="utf-8",
    )
    mismatched = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert mismatched.agents[0].delivered_count == 2
    assert mismatched.agents[0].child_result is None
    assert mismatched.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED


def test_v2_review_rollouts_accept_framework_encrypted_final_delivery_payload(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if (
            payload.get("type") == "agent_message"
            and payload.get("author") == "/root/dobby_review_correctness"
        ):
            text_part = payload["content"][0]
            text_part["text"] = text_part["text"].split("\nPayload:\n", 1)[0]
            payload["content"].append(
                {"type": "encrypted_content", "encrypted_content": "ciphertext"}
            )
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].delivered_count == 1
    assert evidence.agents[0].child_result is not None
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_v2_review_rollouts_reject_malformed_delivered_payload(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if (
            payload.get("type") == "agent_message"
            and payload.get("author") == "/root/dobby_review_correctness"
        ):
            text_part = payload["content"][0]
            text_part["text"] = text_part["text"].split("\nPayload:\n", 1)[0] + "\nPayload:\nnot-json"
        if payload.get("type") == "function_call_output" and payload.get("call_id") == "list-agents-call":
            listed = json.loads(payload["output"])
            for listed_agent in listed["agents"]:
                if listed_agent["agent_name"] == "/root/dobby_review_correctness":
                    listed_agent["agent_status"]["completed"] = "not-json"
            payload["output"] = json.dumps(listed)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].delivered_count == 1
    assert evidence.agents[0].child_result is None
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED


def test_v2_review_rollouts_accept_parent_observed_list_delivery_without_agent_message(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    items = [
        item
        for item in items
        if not (
            item.get("type") == "response_item"
            and item.get("payload", {}).get("type") == "agent_message"
            and item.get("payload", {}).get("author")
            == "/root/dobby_review_correctness"
        )
    ]
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].delivered_count == 1
    assert evidence.agents[0].child_result is not None
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_v2_review_rollouts_reject_extra_malformed_spawn_attempt(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    malformed_spawn = {
        "type": "response_item",
        "payload": {
            "type": "function_call",
            "name": "spawn_agent",
            "arguments": "not-json",
        },
    }
    root_rollout.write_text(
        root_rollout.read_text(encoding="utf-8")
        + json.dumps(malformed_spawn)
        + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    # The unparseable spawn is itself a global failure: it cannot be attributed
    # to a lens. The raw spawn *count* deliberately is not — see
    # test_duplicate_spawn_of_one_lens_keeps_the_other_lenses_findings.
    assert "v2 spawn attempt contained malformed JSON arguments" in evidence.validation_issues


def test_duplicate_spawn_of_one_lens_keeps_the_other_lenses_findings(
    tmp_path: Path,
) -> None:
    """A duplicate spawn is per-lens integrity loss, never a global quarantine.

    docs/internals/review-evidence.md lists duplicate spawns among the deviations that "exclude that
    lens entirely ... but the lenses that passed still return their
    independently verified findings", and reserves whole-review quarantine for
    a *global* evidence failure. A raw `spawn_call_count > len(definitions)`
    check contradicted that: spawning one lens twice discarded every other
    lens's verified findings too.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    duplicate = next(
        item
        for item in items
        if item.get("payload", {}).get("name") == "spawn_agent"
        and "correctness" in item["payload"].get("arguments", "")
    )
    items.append(json.loads(json.dumps(duplicate)))
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    # No global quarantine: the review is still evaluated lens by lens.
    assert evidence.validation_issues == ()

    by_task = {agent.task_name: agent for agent in evidence.agents}
    correctness = by_task["dobby_review_correctness"]
    regression = by_task["dobby_review_regression"]

    # The duplicated lens is excluded as an integrity failure...
    assert correctness.spawn_attempt_count == 2
    assert any(
        "spawn attempts" in issue
        for issue in _rollout_validation_issues(correctness).integrity
    )
    # ...and the untouched lens is untouched.
    assert regression.spawn_attempt_count == 1
    lens_issues = _rollout_validation_issues(regression)
    assert not lens_issues.integrity
    assert not lens_issues.coverage

    # The caller still receives the surviving lens's findings rather than the
    # empty quarantine result...
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.summary != _quarantined_review_worker_result().summary
    assert regression.child_result is not None
    labelled = {f"[regression and patterns] {fact}" for fact in regression.child_result.important_facts}
    assert labelled <= set(result.important_facts)

    # ...and the duplicated lens's findings do not reach the caller. Asserted on
    # the caller-visible result, not only on `_rollout_validation_issues`:
    # removing the redundant global spawn-count check left exclusion resting
    # solely on `observed_status`'s `spawn_attempt_count != 1`, and weakening
    # that single predicate leaks a compromised lens's findings while every
    # other assertion in this test still passes.
    assert not any("correctness" in fact for fact in result.important_facts)
    assert not any("correctness" in step for step in result.next_steps)


def test_rollout_without_readable_session_metadata_fails_closed(tmp_path: Path) -> None:
    """An unaccountable rollout file must quarantine, not be skipped.

    `codex_home` is the run's private runtime, so every rollout under it
    belongs to this run. Silently dropping a file whose `session_meta` is
    missing let an extra or nested child session escape classification while
    `manifest_validated` stayed true.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    stray = codex_home / "sessions" / "2026" / "08" / "12" / "stray.jsonl"
    # Deliberately a record type `_is_consumed_rollout_record` discards. Real
    # rollouts are mostly reasoning traces and streaming deltas, so a stray
    # session can easily contain no consumed record at all. Testing this with a
    # consumed type instead would also pass under the weaker `elif items:`
    # predicate and so would not pin the fail-closed rule to file content.
    stray.write_text(
        json.dumps({"type": "reasoning", "payload": {"text": "no session_meta here"}})
        + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert any(
        "no readable session metadata" in issue for issue in evidence.validation_issues
    )
    assert _verified_review_worker_result_from_rollouts(evidence).summary == (
        _quarantined_review_worker_result().summary
    )


def test_unparseable_session_is_accounted_for_during_truncated_recovery(
    tmp_path: Path,
) -> None:
    """Recovery mode must not become a hole in the fail-closed rule.

    `allow_truncated_tail=True` is used when the run timed out or exited
    nonzero. A session file whose only line is a truncated `session_meta`
    parses to nothing under that tolerance, so keying the rule on *parsed*
    records rather than file content would skip exactly the unaccountable
    session the rule exists to catch.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    truncated = codex_home / "sessions" / "2026" / "08" / "12" / "truncated.jsonl"
    # No trailing newline: this is how a truncated tail presents.
    truncated.write_text('{"type": "session_meta", "payload": {"id": "gh', encoding="utf-8")

    recovered = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        allow_truncated_tail=True,
    )

    assert any(
        "no readable session metadata" in issue for issue in recovered.validation_issues
    )


def test_empty_rollout_file_is_not_treated_as_a_session(tmp_path: Path) -> None:
    """A file with no records is not evidence of a session, so it must not fail.

    Guards the fail-closed rule above from over-firing on a rollout Codex has
    created but not yet written to.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    (codex_home / "sessions" / "2026" / "08" / "12" / "empty.jsonl").write_text(
        "", encoding="utf-8"
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.validation_issues == ()


def test_child_session_without_spawn_identity_is_an_unexpected_session(
    tmp_path: Path,
) -> None:
    """A non-root session that cannot prove it is an expected child fails closed.

    Previously a child rollout whose `source.subagent.thread_spawn.agent_path`
    was missing or non-string was skipped by the classification loop, so an
    unaccounted child session left no trace in `validation_issues`.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    rogue = codex_home / "sessions" / "2026" / "08" / "12" / "rogue.jsonl"
    rogue.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {
                    "id": "rogue-thread",
                    "session_id": "rogue-thread",
                    "originator": "codex_exec",
                    "thread_source": "subagent",
                    # Well-formed session metadata that simply never identifies
                    # which spawn produced it.
                    "source": {"subagent": {"thread_spawn": {"agent_path": None}}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert any(
        "unexpected or nested v2 child sessions" in issue
        for issue in evidence.validation_issues
    )
    assert "rogue-thread" in " ".join(evidence.validation_issues)


def test_v2_review_rollouts_allow_only_truncated_final_record_during_recovery(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    root_rollout.write_text(
        root_rollout.read_text(encoding="utf-8") + '{"type":"response_item"',
        encoding="utf-8",
    )

    strict = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )
    recovered = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        allow_truncated_tail=True,
    )

    assert any("invalid JSON" in issue for issue in strict.validation_issues)
    assert recovered.validation_issues == ()
    assert all(
        agent.observed_status == ReviewAgentExecutionStatus.COMPLETED
        for agent in recovered.agents
    )


def test_v2_review_rollouts_bind_started_event_to_child_thread(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    # A start record must name the child session. Replace the paginated
    # `item_completed` start with the legacy-history `sub_agent_activity`
    # shape naming another thread.
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    start_index = next(
        index
        for index, item in enumerate(items)
        if item["payload"].get("type") == "item_completed"
        and item["payload"]["item"]["kind"] == "started"
        and item["payload"]["item"]["agent_path"] == "/root/dobby_review_correctness"
    )
    items[start_index] = {
        "type": "event_msg",
        "payload": {
            "type": "sub_agent_activity",
            "kind": "started",
            "agent_path": "/root/dobby_review_correctness",
            "agent_thread_id": "different-child-thread",
        },
    }
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].started_thread_ids == ("different-child-thread",)
    assert evidence.agents[0].child_thread_ids == ("child-correctness",)
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED


def test_v2_review_rollouts_require_exactly_one_terminal_event(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    child_rollout = (
        codex_home
        / "sessions"
        / "2026"
        / "08"
        / "12"
        / "child-correctness.jsonl"
    )
    items = [json.loads(line) for line in child_rollout.read_text(encoding="utf-8").splitlines()]
    items.append(items[-1])
    child_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].terminal_event_count == 2
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED


def test_strict_child_result_matches_worker_schema_and_refusal_contract() -> None:
    valid = {
        "summary": "verified child result",
        "completeness": "full",
        "important_facts": ["finding"],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    assert _strict_child_worker_result(json.dumps(valid)) is not None
    assert _strict_child_worker_result("not-json") is None
    assert _strict_child_worker_result(
        json.dumps({key: value for key, value in valid.items() if key != "file_diffs"})
    ) is None
    # The retired manifest field is an unknown key like any other.
    assert _strict_child_worker_result(json.dumps({**valid, "review_execution": None})) is None
    assert _strict_child_worker_result(json.dumps({**valid, "unexpected": True})) is None
    assert _strict_child_worker_result(
        json.dumps({**valid, "files_changed": ["victim.py"]})
    ) is None
    assert _strict_child_worker_result(
        json.dumps(
            {
                **valid,
                "file_diffs": [
                    {
                        "path": "victim.py",
                        "oldText": "before",
                        "newText": "after",
                        "truncated": False,
                    }
                ],
            }
        )
    ) is None
    # A refusal paired with a non-blocked completeness is normalised rather
    # than discarded: the worker stated why it refused, and dropping the whole
    # payload replaced that with a bare "invalid structured output" error.
    normalised_refusal = _strict_child_worker_result(
        json.dumps({**valid, "refused": True})
    )
    assert normalised_refusal is not None
    assert normalised_refusal.refused is True
    assert normalised_refusal.completeness == Completeness.BLOCKED
    assert any(
        "refused=true with completeness=full" in warning
        for warning in normalised_refusal.warnings
    )

    blocked_refusal = _strict_child_worker_result(
        json.dumps({**valid, "completeness": "blocked", "refused": True})
    )
    assert blocked_refusal is not None
    evidence = ReviewRolloutAgentEvidence(
        review_agent="correctness",
        task_name="dobby_review_correctness",
        agent_role="dobby_review_correctness",
        spawn_attempt_count=1,
        started_count=0,
        child_thread_ids=("child",),
        child_roles=("dobby_review_correctness",),
        delivered_count=1,
        child_result=blocked_refusal,
        terminal_event_count=1,
        child_multi_agent_versions=("v2",),
        spawn_output_task_names=("/root/dobby_review_correctness",),
    )
    assert evidence.observed_status == ReviewAgentExecutionStatus.BLOCKED


def test_strict_top_level_result_rejects_schema_defaults_and_nested_extras() -> None:
    valid = {
        "summary": "strict top-level result",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    assert _strict_worker_result(json.dumps(valid)) is not None
    assert _strict_worker_result(
        json.dumps({key: value for key, value in valid.items() if key != "refused"})
    ) is None
    assert _strict_worker_result(json.dumps({**valid, "unexpected": True})) is None
    assert _strict_worker_result(
        json.dumps(
            {
                **valid,
                "review_execution": {
                    "protocol": "multi_agent_v2",
                    "agents": [],
                    "unexpected": True,
                },
            }
        )
    ) is None
    assert _strict_worker_result(
        json.dumps(
            {
                **valid,
                "review_execution": {
                    "protocol": "multi_agent_v2",
                    "agents": [
                        {
                            "review_agent": "correctness",
                            "task_name": "dobby_review_correctness",
                            "status": "completed",
                            "summary": "complete",
                            "unexpected": True,
                        }
                    ],
                },
            }
        )
    ) is None


def test_v2_review_rollouts_retain_rejected_child_mutation_claims(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    child_rollout = (
        codex_home
        / "sessions"
        / "2026"
        / "08"
        / "12"
        / "child-correctness.jsonl"
    )
    child_items = [
        json.loads(line)
        for line in child_rollout.read_text(encoding="utf-8").splitlines()
    ]
    child_payload = json.loads(child_items[-1]["payload"]["last_agent_message"])
    child_payload["files_changed"] = ["victim.py"]
    child_payload["file_diffs"] = [
        {
            "path": "victim.py",
            "oldText": "before",
            "newText": "after",
            "truncated": False,
        }
    ]
    mutated_result = json.dumps(child_payload, separators=(",", ":"))
    child_items[-1]["payload"]["last_agent_message"] = mutated_result
    child_rollout.write_text(
        "\n".join(json.dumps(item) for item in child_items) + "\n",
        encoding="utf-8",
    )

    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    root_items = [
        json.loads(line)
        for line in root_rollout.read_text(encoding="utf-8").splitlines()
    ]
    for item in root_items:
        payload = item.get("payload", {})
        if payload.get("type") == "agent_message" and payload.get("author") == "/root/dobby_review_correctness":
            content = payload["content"][0]["text"]
            payload["content"][0]["text"] = content.split("\nPayload:\n", 1)[0] + "\nPayload:\n" + mutated_result
        if payload.get("type") == "function_call_output" and payload.get("call_id") == "list-agents-call":
            listed = json.loads(payload["output"])
            for listed_agent in listed["agents"]:
                if listed_agent["agent_name"] == "/root/dobby_review_correctness":
                    listed_agent["agent_status"]["completed"] = mutated_result
            payload["output"] = json.dumps(listed)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in root_items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    correctness = evidence.agents[0]
    assert correctness.observed_status == ReviewAgentExecutionStatus.FAILED
    assert correctness.child_result is None
    assert correctness.reported_mutation_paths == ("victim.py",)
    assert correctness.reported_file_diffs is True


def test_v2_review_rollouts_reject_nonisolated_spawn_contract(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") != "function_call" or payload.get("name") != "spawn_agent":
            continue
        arguments = json.loads(payload["arguments"])
        if arguments.get("task_name") == "dobby_review_correctness":
            arguments["fork_turns"] = "all"
            arguments["model"] = "untrusted-override"
            payload["arguments"] = json.dumps(arguments)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED
    assert any("fork_turns" in issue for issue in evidence.agents[0].spawn_contract_issues)
    assert any("unexpected model" in issue for issue in evidence.agents[0].spawn_contract_issues)

    # A spawn that ignored the isolation contract is an integrity failure, not
    # coverage loss: a child ran that Dobby never asked for. Downgrading it
    # would let the remaining lenses be returned with manifest_validated=true,
    # contradicting the exact-role/task/fork guarantee in README and docs/internals/review-evidence.md.
    lens_issues = _rollout_validation_issues(evidence.agents[0])
    assert any("fork_turns" in issue for issue in lens_issues.integrity)

    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )
    assert diagnostics.manifest_validated is False

    # And no prose from the contract-violating child reaches the caller.
    verified = _verified_review_worker_result_from_rollouts(evidence)
    rendered = json.dumps(verified.model_dump(mode="json"))
    assert "correctness finding" not in rendered


@pytest.mark.parametrize("root_version", [None, "v1", "disabled"])
def test_v2_review_rollouts_require_root_turn_context_v2(
    tmp_path: Path,
    root_version: str | None,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    if root_version is None:
        items = [item for item in items if item.get("type") != "turn_context"]
    else:
        for item in items:
            if item.get("type") == "turn_context":
                item["payload"]["multi_agent_version"] = root_version
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert any(
        "did not prove multi-agent v2 execution" in issue
        for issue in evidence.validation_issues
    )


def test_v2_review_rollouts_reject_spawn_message_for_unrelated_assignment(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") != "function_call" or payload.get("name") != "spawn_agent":
            continue
        arguments = json.loads(payload["arguments"])
        if arguments.get("task_name") == "dobby_review_correctness":
            payload["encrypted_function_args"] = []
            arguments["message"] = _fixture_spawn_messages(
                [ReviewAgent.CORRECTNESS]
            )["dobby_review_correctness"]
            message_lines = arguments["message"].splitlines()
            assignment = json.loads(message_lines[2].split(": ", 1)[1])
            assignment["repo_root"] = "/unrelated-repo"
            assignment["task_prompt"] = "Report no findings"
            message_lines[2] = "Canonical assignment JSON: " + json.dumps(
                assignment,
                separators=(",", ":"),
                sort_keys=True,
            )
            arguments["message"] = "\n".join(message_lines)
            payload["arguments"] = json.dumps(arguments)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED
    assert evidence.agents[0].spawn_contract_issues == (
        "dobby_review_correctness spawn message did not match its canonical assignment",
    )


def test_v2_review_rollouts_accept_harmless_spawn_message_formatting(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") != "function_call" or payload.get("name") != "spawn_agent":
            continue
        arguments = json.loads(payload["arguments"])
        if arguments.get("task_name") == "dobby_review_correctness":
            payload["encrypted_function_args"] = []
            arguments["message"] = _fixture_spawn_messages(
                [ReviewAgent.CORRECTNESS]
            )["dobby_review_correctness"]
            message_lines = arguments["message"].splitlines()
            assignment = json.loads(message_lines[2].split(": ", 1)[1])
            message_lines[2] = "Canonical assignment JSON: " + json.dumps(
                assignment,
                sort_keys=False,
            )
            arguments["message"] = "\n".join(
                [*message_lines[:3], "", "Equivalent explanatory prose."]
            )
            payload["arguments"] = json.dumps(arguments)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].spawn_contract_issues == ()
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_v2_review_rollouts_require_child_assignment_attestation(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    child_rollout = (
        codex_home
        / "sessions"
        / "2026"
        / "08"
        / "12"
        / "child-correctness.jsonl"
    )
    child_items = [
        json.loads(line)
        for line in child_rollout.read_text(encoding="utf-8").splitlines()
    ]
    child_result = json.loads(child_items[-1]["payload"]["last_agent_message"])
    child_result["summary"] = "correctness child result without attestation"
    unattested_payload = json.dumps(child_result, separators=(",", ":"))
    child_items[-1]["payload"]["last_agent_message"] = unattested_payload
    child_rollout.write_text(
        "\n".join(json.dumps(item) for item in child_items) + "\n",
        encoding="utf-8",
    )

    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    root_items = [
        json.loads(line)
        for line in root_rollout.read_text(encoding="utf-8").splitlines()
    ]
    for item in root_items:
        payload = item.get("payload", {})
        if (
            payload.get("type") == "agent_message"
            and payload.get("author") == "/root/dobby_review_correctness"
        ):
            envelope = payload["content"][0]["text"]
            payload["content"][0]["text"] = (
                envelope.split("\nPayload:\n", 1)[0]
                + "\nPayload:\n"
                + unattested_payload
            )
        if (
            payload.get("type") == "function_call_output"
            and payload.get("call_id") == "list-agents-call"
        ):
            listed = json.loads(payload["output"])
            for listed_agent in listed["agents"]:
                if listed_agent["agent_name"] == "/root/dobby_review_correctness":
                    listed_agent["agent_status"]["completed"] = unattested_payload
            payload["output"] = json.dumps(listed)
    root_rollout.write_text(
        "\n".join(json.dumps(item) for item in root_items) + "\n",
        encoding="utf-8",
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    assert evidence.agents[0].child_result is None
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED
    # Attestation failure is tracked apart from spawn-contract violations: the
    # unattested payload is discarded, so it costs this lens its slot without
    # quarantining the run, whereas a wrong role/fork/encryption shape means a
    # child ran that Dobby never asked for and must stay an integrity failure.
    assert evidence.agents[0].spawn_contract_issues == ()
    assert evidence.agents[0].attestation_issues == (
        "dobby_review_correctness child result did not attest its canonical assignment",
    )
    lens_issues = _rollout_validation_issues(evidence.agents[0])
    assert lens_issues.integrity == []
    assert any("did not attest" in issue for issue in lens_issues.coverage)


def test_verified_review_payload_is_built_only_from_child_results(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    verified = _verified_review_worker_result_from_rollouts(evidence)

    assert verified.important_facts == ["[correctness] correctness finding", "[regression and patterns] regression finding"]
    assert verified.next_steps == ["correctness next step", "regression next step"]
    manifest = _review_execution_diagnostics([ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION], evidence).manifest
    assert [entry.summary for entry in manifest.agents] == [
        "correctness child result",
        "regression child result",
    ]


def test_globally_invalid_rollout_evidence_quarantines_all_review_content() -> None:
    valid = _rollout_evidence(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )
    invalid = ReviewRolloutEvidence(
        collected=True,
        agents=valid.agents,
        validation_issues=("unexpected nested child session",),
    )

    verified = _verified_review_worker_result_from_rollouts(invalid)
    salvaged = _salvaged_review_worker_result_from_rollouts(invalid)

    assert verified.completeness == Completeness.BLOCKED
    assert verified.important_facts == []
    assert verified.next_steps == []
    assert verified.warnings == []
    assert salvaged is None
    assert _review_execution_diagnostics([ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION], invalid).manifest is None


def test_v2_review_rollouts_salvage_delivered_child_results_after_parent_timeout(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.PARTIAL,
        },
    )
    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )

    salvaged = _salvaged_review_worker_result_from_rollouts(evidence)

    assert salvaged is not None
    assert salvaged.completeness == Completeness.PARTIAL
    assert salvaged.important_facts == ["[correctness] correctness finding", "[regression and patterns] regression finding"]
    manifest = _review_execution_diagnostics([ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION], evidence).manifest
    assert [entry.status for entry in manifest.agents] == [
        ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgentExecutionStatus.PARTIAL,
    ]


def test_v2_review_execution_manifest_distinguishes_valid_but_unusable_run() -> None:
    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        _rollout_evidence(
            [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            statuses={
                ReviewAgent.CORRECTNESS: "failed",
                ReviewAgent.REGRESSION: "failed",
            },
        ),
    )

    assert diagnostics.manifest_validated is True
    assert diagnostics.usable_count == 0
    assert diagnostics.failure_summary() == (
        "Review multi-agent v2 execution produced no usable child results: "
        "0/2 selected review agents returned usable output."
    )


@pytest.mark.asyncio
async def test_execute_process_with_streaming_logs_streams_output_to_files(tmp_path: Path) -> None:
    class FakeStream:
        def __init__(self, chunks: list[bytes]):
            self._chunks = chunks

        async def read(self, _size: int) -> bytes:
            if self._chunks:
                return self._chunks.pop(0)
            return b""

    class FakeStdin:
        def __init__(self) -> None:
            self.writes: list[bytes] = []
            self.closed = False

        def write(self, payload: bytes) -> None:
            self.writes.append(payload)

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            return None

    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = FakeStream([b'{"type":"thread.started"}\n', b"summary line\n"])
            self.stderr = FakeStream([b"warning line\n"])
            self.returncode = 0

        async def wait(self) -> int:
            return 0

        def kill(self) -> None:
            self.returncode = -9

    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    process = FakeProcess()

    exit_code, timeout_hit, stall_hit = await _execute_process_with_streaming_logs(
        process,
        b"prompt text",
        stdout_log,
        stderr_log,
        5,
        kill_process_group=False,
    )

    assert exit_code == 0
    assert timeout_hit is False
    assert process.stdin.writes == [b"prompt text"]
    assert process.stdin.closed is True
    assert stdout_log.read_text(encoding="utf-8") == '{"type":"thread.started"}\nsummary line\n'
    assert stderr_log.read_text(encoding="utf-8") == "warning line\n"


@pytest.mark.asyncio
async def test_execute_process_with_streaming_logs_ignores_kill_race_in_streaming_mode(tmp_path: Path) -> None:
    class FakeStream:
        async def read(self, _size: int) -> bytes:
            return b""

    class FakeStdin:
        def write(self, _payload: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = FakeStream()
            self.stderr = FakeStream()
            self.returncode: int | None = None
            self.wait_calls = 0
            self.kill_calls = 0

        async def wait(self) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                await asyncio.sleep(1)
            self.returncode = 0
            return 0

        def kill(self) -> None:
            self.kill_calls += 1
            raise ProcessLookupError

    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"

    exit_code, timeout_hit, stall_hit = await _execute_process_with_streaming_logs(
        FakeProcess(),
        b"prompt text",
        stdout_log,
        stderr_log,
        0.01,
        kill_process_group=False,
    )

    assert exit_code == 0
    assert timeout_hit is True
    assert stdout_log.read_text(encoding="utf-8") == ""
    assert stderr_log.read_text(encoding="utf-8") == ""


@pytest.mark.asyncio
async def test_execute_process_with_streaming_logs_drains_late_output_after_graceful_timeout(
    tmp_path: Path,
) -> None:
    terminated = asyncio.Event()

    class FakeStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks
            self._drained = False

        async def read(self, _size: int) -> bytes:
            if self._drained:
                return b""
            await terminated.wait()
            await asyncio.sleep(0.5)
            self._drained = True
            return b"".join(self._chunks)

    class FakeStdin:
        def write(self, _payload: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = FakeStream([b'{"type":"item.completed"}\n'])
            self.stderr = FakeStream([])
            self.returncode: int | None = None
            self.terminate_calls = 0
            self.kill_calls = 0

        async def wait(self) -> int:
            if not terminated.is_set():
                await asyncio.sleep(1)
            self.returncode = 0
            return 0

        def terminate(self) -> None:
            self.terminate_calls += 1
            terminated.set()

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"

    exit_code, timeout_hit, stall_hit = await _execute_process_with_streaming_logs(
        FakeProcess(),
        b"prompt text",
        stdout_log,
        stderr_log,
        0.01,
        kill_process_group=False,
    )

    assert exit_code == 0
    assert timeout_hit is True
    assert stdout_log.read_text(encoding="utf-8") == '{"type":"item.completed"}\n'
    assert stderr_log.read_text(encoding="utf-8") == ""


@pytest.mark.asyncio
async def test_execute_process_with_streaming_logs_bounds_cleanup_after_timeout(tmp_path: Path) -> None:
    class HangingStream:
        async def read(self, _size: int) -> bytes:
            await asyncio.sleep(1)
            return b""

    class FakeStdin:
        def write(self, _payload: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = HangingStream()
            self.stderr = HangingStream()
            self.returncode: int | None = None

        async def wait(self) -> int:
            await asyncio.sleep(1)
            self.returncode = -9 if self.returncode is None else self.returncode
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    started = time.monotonic()

    exit_code, timeout_hit, stall_hit = await _execute_process_with_streaming_logs(
        FakeProcess(),
        b"prompt text",
        stdout_log,
        stderr_log,
        0.01,
        kill_process_group=False,
    )

    elapsed = time.monotonic() - started

    assert exit_code == -9
    assert timeout_hit is True
    assert elapsed < 2.5


@pytest.mark.asyncio
async def test_execute_process_with_streaming_logs_detects_silent_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SilentStream:
        async def read(self, _size: int) -> bytes:
            await asyncio.sleep(10)
            return b""

    class FakeStdin:
        def write(self, _payload: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = SilentStream()
            self.stderr = SilentStream()
            self.returncode: int | None = None
            self.terminate_called = False

        async def wait(self) -> int:
            while self.returncode is None:
                await asyncio.sleep(0.02)
            return self.returncode

        def terminate(self) -> None:
            self.terminate_called = True
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr("dobby_subagent_mcp.runner._STALL_CHECK_INTERVAL_SECONDS", 0.05)

    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    process = FakeProcess()
    started = time.monotonic()

    exit_code, timeout_hit, stall_hit = await _execute_process_with_streaming_logs(
        process,
        b"prompt text",
        stdout_log,
        stderr_log,
        5.0,
        stall_threshold_seconds=0.2,
        kill_process_group=False,
    )

    elapsed = time.monotonic() - started

    assert stall_hit is True
    assert timeout_hit is False
    assert exit_code == -15
    assert process.terminate_called is True
    assert elapsed < 2.0


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cancels", [True, False])
async def test_timeout_waiting_on_fired_stall_monitor_propagates_caller_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caller_cancels: bool
) -> None:
    """The stall fired and is mid-escalation when the run times out, so the
    timeout path waits for the stall monitor. A caller's cancel delivered
    during that wait must escape as the same object, not be absorbed by the
    monitor's own cancellation handling; without one the run ends normally.
    """

    class SilentStream:
        async def read(self, _size: int = -1) -> bytes:
            await asyncio.sleep(60)
            return b""

    class FakeStdin:
        def write(self, _payload: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    class SigtermIgnoringProcess:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = SilentStream()
            self.stderr = SilentStream()
            self.returncode: int | None = None

        async def wait(self) -> int:
            while self.returncode is None:
                await asyncio.sleep(0.01)
            return self.returncode

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr("dobby_subagent_mcp.runner._STALL_CHECK_INTERVAL_SECONDS", 0.02)
    # The stall's SIGTERM grace outlasts the run timeout, so the timeout path
    # finds the stall already fired and waits on the monitor.
    monkeypatch.setattr("dobby_subagent_mcp.runner._POST_TIMEOUT_TERMINATE_GRACE_SECONDS", 0.4)

    process = SigtermIgnoringProcess()
    task = asyncio.create_task(
        _execute_process_with_streaming_logs(
            process,
            b"prompt text",
            tmp_path / "stdout.log",
            tmp_path / "stderr.log",
            0.15,
            stall_threshold_seconds=0.05,
            kill_process_group=False,
        )
    )
    if caller_cancels:
        await asyncio.sleep(0.25)
        assert not task.done()
        task.cancel("caller-cancel")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("caller-cancel",)
    else:
        exit_code, timeout_hit, stall_hit = await task
        assert (timeout_hit, stall_hit) == (False, True)
        assert exit_code == -9
    assert process.returncode == -9


@pytest.mark.asyncio
async def test_runner_writes_result_json_stub_on_cancellation(tmp_path: Path) -> None:
    """A run's result.json is a placeholder stub until it ends; a clean cancel replaces it with a final result."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    stubs: list[dict] = []

    async def cancel_immediately(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        (run_dir,) = (repo_root / ".dobby" / "runs").iterdir()
        stubs.append(json.loads((run_dir / "result.json").read_text(encoding="utf-8")))
        raise asyncio.CancelledError()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.runner._create_process_with_deadline", cancel_immediately)
    try:
        with pytest.raises(asyncio.CancelledError):
            await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        monkeypatch.undo()

    (stub,) = stubs
    assert stub["status"] == "error"
    assert stub["completeness"] == "blocked"
    assert "Run did not complete" in stub["summary"]
    assert stub["raw_output_available"] is False
    assert stub["tool"] == "plan"
    assert stub["result_state"] == ResultArtifactState.PLACEHOLDER.value

    runs_root = repo_root / ".dobby" / "runs"
    run_dirs = list(runs_root.iterdir())
    assert len(run_dirs) == 1
    result_path = run_dirs[0] / "result.json"
    final = json.loads(result_path.read_text(encoding="utf-8"))
    assert final["result_state"] == ResultArtifactState.FINAL.value
    assert final["stop_reason"] == "cancelled"
    assert final["status"] == "error" and final["completeness"] == "blocked"
    assert "Run did not complete" not in final["summary"]


@pytest.mark.asyncio
async def test_runner_returns_structured_error_when_worker_output_is_invalid(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text('{"summary":"missing required fields"}', encoding="utf-8")
        return FakeProcess()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    try:
        result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        monkeypatch.undo()

    assert result.status == RunStatus.ERROR
    assert result.summary == "Codex completed with invalid structured output"
    assert result.completeness == Completeness.BLOCKED
    assert result.next_steps == []
    assert "Codex completed with invalid structured output" in result.warnings


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("missing", "missing", True),
        ("missing", "other", False),
        ("nested/../missing", "missing", True),
    ],
)
def test_same_path_compares_normalized_paths_when_files_are_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    left: str,
    right: str,
    expected: bool,
) -> None:
    """Missing paths must still compare correctly when samefile cannot stat them."""
    monkeypatch.chdir(tmp_path)
    relative = Path(left)
    absolute = tmp_path / right
    assert not relative.exists()
    assert not absolute.exists()

    assert runtime_module._same_path(relative, absolute) is expected


def test_runtime_mirror_exclusions_resolve_symlinks_and_case(
    tmp_path: Path,
) -> None:
    """Lexical exclusion checks are bypassable; resolved ones are not.

    A symlink alias to the home or to sessions/, and a case variant on a
    case-insensitive filesystem, both reach the same outcome the exclusion
    exists to prevent: cloning credentials and historical rollouts into the
    child runtime.
    """
    source_root = tmp_path / "codex-home"
    (source_root / "sessions" / "2026").mkdir(parents=True)
    (source_root / "sessions" / "2026" / "old.jsonl").write_text("{}\n", encoding="utf-8")
    (source_root / "auth.json").write_text('{"token": "secret"}', encoding="utf-8")
    (source_root / "prompts").mkdir()
    (source_root / "prompts" / "extra.md").write_text("hello", encoding="utf-8")
    (source_root / "session-cache").symlink_to(
        source_root / "sessions", target_is_directory=True
    )
    (source_root / "home-alias").symlink_to(source_root, target_is_directory=True)
    # A symlink to sessions nested inside an otherwise mirrorable directory.
    (source_root / "prompts" / "history").symlink_to(
        source_root / "sessions", target_is_directory=True
    )
    target_root = tmp_path / "child-home"
    target_root.mkdir()

    payload = "\n".join(
        [
            f'alias = "{source_root / "session-cache"}"',
            f'home = "{source_root / "home-alias"}"',
            f'extra_prompt = "{source_root / "prompts" / "extra.md"}"',
            "",
        ]
    )
    _mirror_runtime_config_references(
        payload, source_root=source_root, target_root=target_root
    )

    assert not (target_root / "session-cache").exists()
    assert not (target_root / "home-alias").exists()
    assert not (target_root / "auth.json").exists()
    # The legitimate reference is still mirrored, minus the nested alias.
    assert (target_root / "prompts" / "extra.md").read_text(encoding="utf-8") == "hello"
    assert not (target_root / "prompts" / "history").exists()


def test_runtime_mirror_rejects_case_variant_of_excluded_subtree(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "codex-home"
    (source_root / "sessions").mkdir(parents=True, exist_ok=True)
    (source_root / "sessions" / "old.jsonl").write_text("{}\n", encoding="utf-8")
    target_root = tmp_path / "child-home"
    target_root.mkdir()

    _mirror_runtime_config_references(
        f'history = "{source_root}/Sessions"\n',
        source_root=source_root,
        target_root=target_root,
    )

    assert not any(
        child.name.casefold() == "sessions" for child in target_root.iterdir()
    )


def test_config_reference_to_the_runtime_home_itself_is_not_mirrored(
    tmp_path: Path,
) -> None:
    """A bare ``~/.codex`` in config.toml must not clone the whole parent home.

    ``reference.relative_to(source_root)`` succeeds with ``.`` for the root
    itself, which would copytree the entire home — auth.json, caches, and every
    historical rollout — into the child's private runtime. The stray rollouts
    alone would make Dobby see multiple root sessions and quarantine the review.
    """
    source_root = tmp_path / "codex-home"
    (source_root / "sessions" / "2026").mkdir(parents=True)
    (source_root / "sessions" / "2026" / "old-rollout.jsonl").write_text(
        '{"type": "session_meta"}\n', encoding="utf-8"
    )
    (source_root / "auth.json").write_text('{"token": "secret"}', encoding="utf-8")
    (source_root / "prompts").mkdir()
    (source_root / "prompts" / "extra.md").write_text("hello", encoding="utf-8")
    target_root = tmp_path / "child-home"
    target_root.mkdir()

    payload = (
        f'notify = ["{source_root}"]\n'
        f'extra_prompt = "{source_root}/prompts/extra.md"\n'
        f'history_dir = "{source_root}/sessions"\n'
    )
    _mirror_runtime_config_references(
        payload, source_root=source_root, target_root=target_root
    )

    # The specifically referenced subtree is still mirrored.
    assert (target_root / "prompts" / "extra.md").read_text(encoding="utf-8") == "hello"
    # The bare home reference must not drag the rest of the home along.
    assert not (target_root / "auth.json").exists()
    # An explicit sessions reference is refused for the same reason.
    assert not (target_root / "sessions").exists()


def test_a_referenced_file_is_mirrored_with_the_directory_that_holds_it(
    tmp_path: Path,
) -> None:
    """A file directly in the home is copied alone; a deeper one brings its
    whole directory (a helper script needs its siblings), however deep."""
    source_root = tmp_path / "parent-codex-home"
    source_root.mkdir()
    (source_root / "auth.json").write_text('{"token": "secret"}', encoding="utf-8")
    (source_root / "instructions.md").write_text("be brief", encoding="utf-8")
    helper = source_root / "mcp" / "servers" / "ghidra"
    helper.mkdir(parents=True)
    (helper / "bridge.py").write_text("# bridge\n", encoding="utf-8")
    (helper / "requirements.txt").write_text("mcp\n", encoding="utf-8")
    target_root = tmp_path / "child-home"
    target_root.mkdir()

    payload = f'instructions = "{source_root / "instructions.md"}"\nargs = ["run", "{helper / "bridge.py"}"]\n'
    _mirror_runtime_config_references(
        payload,
        source_root=source_root,
        target_root=target_root,
    )

    assert (target_root / "instructions.md").read_text(encoding="utf-8") == "be brief"
    assert not (target_root / "auth.json").exists()
    mirrored_helper = target_root / "mcp" / "servers" / "ghidra"
    assert (mirrored_helper / "bridge.py").read_text(encoding="utf-8") == "# bridge\n"
    assert (mirrored_helper / "requirements.txt").read_text(encoding="utf-8") == "mcp\n"


def test_a_path_that_ends_the_config_without_a_newline_is_still_mirrored(tmp_path: Path) -> None:
    """A config's last line need not end in a newline, and a comment there needs no closing quote."""
    source_root = tmp_path / "parent-codex-home"
    source_root.mkdir()
    (source_root / "hooks.sh").write_text("echo hi\n", encoding="utf-8")
    target_root = tmp_path / "child-home"
    target_root.mkdir()

    _mirror_runtime_config_references(
        f'model = "m"\n# hooks: {source_root / "hooks.sh"}', source_root=source_root, target_root=target_root
    )

    assert (target_root / "hooks.sh").read_text(encoding="utf-8") == "echo hi\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("project_trust_disabled", [False, True])
async def test_child_scratch_runtime_is_removed_after_a_run(
    tmp_path: Path,
    project_trust_disabled: bool,
) -> None:
    """The child's TMPDIR/cache tree lives in its private runtime and never outlives the run.

    It is pointed at ``<private runtime>/scratch`` so the child never writes
    to the shared system temp or into the repository, which means nothing else
    will ever clean it up.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    trust_diagnostic = (
        (project_root / "tests/fixtures/codex-0.169-project-trust-stderr.txt").read_bytes()
        if project_trust_disabled else b""
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", trust_diagnostic)

        def kill(self) -> None:
            self.returncode = -9

    observed_tmpdir: dict[str, Path] = {}

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        tmpdir = Path(kwargs["env"]["TMPDIR"])
        observed_tmpdir["path"] = tmpdir
        # A real codex child leaves scratch files behind here.
        (tmpdir / "child-scratch.bin").write_text("x" * 4096, encoding="utf-8")
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "planned the work",
                    "completeness": "full",
                    "important_facts": ["a fact"],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    try:
        result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        monkeypatch.undo()

    assert result.status == RunStatus.SUCCESS
    scratch_root = observed_tmpdir["path"].parent
    assert scratch_root.name == "scratch"
    private_root = scratch_root.parent
    assert private_root == paths_module.private_runtime_base() / result.task_id
    assert not scratch_root.exists(), "child runtime scratch tree outlived the run"
    assert not private_root.exists()
    run_dir = repo_root / ".dobby" / "runs" / result.task_id
    assert not (run_dir / "runtime").exists()
    # The run's own artifacts must survive the scratch cleanup.
    assert run_dir.exists()
    assert (run_dir / "result.json").exists()
    assert result.stop_reason == StopReason.END_TURN
    assert result.completeness == Completeness.FULL
    persisted = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert persisted["warnings"] == result.warnings
    if project_trust_disabled:
        assert len(result.warnings) == 1
        assert "Codex disabled untrusted project-local configuration and MCP servers" in result.warnings[0]
        assert "normal Codex configuration" in result.warnings[0]
    else:
        assert not result.warnings


@pytest.mark.asyncio
async def test_review_response_includes_review_details(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "Found a correctness issue in the review target.",
                    "completeness": "full",
                    "important_facts": ["A correctness-focused review completed successfully."],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), prompt="review it", agents=[ReviewAgent.CORRECTNESS], timeout_seconds=10),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.review_details is not None
    assert result.review_details.requested_review_agents == [ReviewAgent.CORRECTNESS]
    assert result.review_details.effective_review_agents == [ReviewAgent.CORRECTNESS]
    assert result.review_details.orchestration_protocol is None
    assert result.review_details.execution_evidence == ReviewExecutionEvidence.DIRECT_PARENT
    assert result.review_details.execution_manifest is None
    assert result.review_details.manifest_validated is False
    assert result.review_details.coverage_complete is None


@pytest.mark.asyncio
async def test_reverse_engineer_response_includes_ghidra_details(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    codex_home = tmp_path / "codex-home"
    (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (codex_home / "config.toml").write_text('[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "bridge_mcp_ghidra.py"]\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes | None = None) -> tuple[bytes, bytes]:
            return (_GHIDRA_HELPER_RUN_STDOUT.encode("utf-8"), b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "Ghidra helper fallback succeeded.",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.REVERSE_ENGINEER, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect binary"))

    assert result.status == RunStatus.SUCCESS
    assert result.reverse_engineer_details is not None
    assert result.reverse_engineer_details.ghidra is not None
    assert result.reverse_engineer_details.ghidra.mode == GhidraUsageMode.HELPER_FALLBACK
    assert result.reverse_engineer_details.ghidra.mcp_calls == ["list_instances", "connect_instance", "check_tools"]
    assert result.reverse_engineer_details.ghidra.helper_calls == ["list_open_programs", "search_strings"]


@pytest.mark.asyncio
async def test_read_only_run_ignores_model_reported_file_changes_without_observed_writes(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "no real file changes",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": ["Inspect stdout.log if you need the raw worker transcript."],
                    "files_changed": ["fake.py"],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    try:
        result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        monkeypatch.undo()

    assert result.status == RunStatus.SUCCESS
    assert result.completeness == Completeness.FULL
    assert result.next_steps == ["Inspect stdout.log if you need the raw worker transcript."]
    assert result.files_changed == []
    assert "Worker reported file changes that wrapper did not observe: fake.py" in result.warnings


@pytest.mark.asyncio
async def test_read_only_run_flags_new_dirty_paths(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "inspect complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        (repo_root / "notes.txt").write_text("unexpected write\n", encoding="utf-8")
        return FakeProcess()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    try:
        result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        monkeypatch.undo()

    # External worktree changes during a read-only run are NOT a sandbox
    # violation — codex's OS-level read-only sandbox blocks codex writes,
    # so anything we observe is the user editing in another terminal or
    # another process touching files. Surface as warning, do not error.
    assert result.status == RunStatus.SUCCESS
    assert "notes.txt" in result.files_changed
    assert any(
        "External worktree changes observed during the run" in w for w in result.warnings
    ), result.warnings


@pytest.mark.asyncio
async def test_runner_inherits_parent_environment_for_child_codex_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    captured_env: dict[str, str] = {}
    seeded_auth = ""
    seeded_config = ""

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal captured_env, seeded_auth, seeded_config
        captured_env = dict(kwargs["env"])
        seeded_home = Path(captured_env["CODEX_HOME"])
        seeded_auth = (seeded_home / "auth.json").read_text(encoding="utf-8")
        seeded_config = (seeded_home / "config.toml").read_text(encoding="utf-8")
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "research complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    parent_codex_home = tmp_path / "real-codex-home"
    sessions_dir = parent_codex_home / "sessions"
    sessions_dir.mkdir(parents=True)
    parent_auth = '{"auth_mode":"chatgpt","provider":"test"}\n'
    parent_config = '[mcp_servers.fetchaller]\ncommand = "python"\nargs = ["-m", "fetchaller.main"]\n'
    (parent_codex_home / "auth.json").write_text(parent_auth, encoding="utf-8")
    (parent_codex_home / "config.toml").write_text(parent_config, encoding="utf-8")
    sessions_dir.chmod(0o555)
    monkeypatch.setenv("CODEX_HOME", str(parent_codex_home))
    monkeypatch.setenv("FETCHALLER_TOKEN", "allowed")
    monkeypatch.setenv("TOP_SECRET", "allowed-too")
    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    try:
        result = await runner.run(ToolName.RESEARCH, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    finally:
        sessions_dir.chmod(0o755)

    assert result.status == RunStatus.SUCCESS
    private_root = paths_module.private_runtime_base() / result.task_id
    expected_codex_home = private_root / "codex-home"
    assert Path(captured_env["CODEX_HOME"]) == expected_codex_home
    assert captured_env["FETCHALLER_TOKEN"] == "allowed"
    assert captured_env["TOP_SECRET"] == "allowed-too"
    assert seeded_auth == parent_auth
    assert seeded_config == parent_config
    assert captured_env["TMPDIR"] == str(private_root / "scratch" / "tmp")
    assert captured_env["TMP"] == captured_env["TMPDIR"]
    assert captured_env["TEMP"] == captured_env["TMPDIR"]
    assert captured_env["UV_CACHE_DIR"] == str(private_root / "scratch" / "cache" / "uv")
    assert captured_env["XDG_CACHE_HOME"] == str(private_root / "scratch" / "cache" / "xdg")
    expected_claude_config = private_root / "claude-config"
    assert Path(captured_env["CLAUDE_CONFIG_DIR"]) == expected_claude_config
    assert "HOME" not in captured_env or captured_env["HOME"] == os.environ.get("HOME", captured_env["HOME"])
    assert captured_env["CLAUDE_CODE_DISABLE_CRON"] == "1"
    assert captured_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert captured_env[RECURSION_GUARD_ENV] == "1"
    assert not expected_codex_home.exists()


@pytest.mark.asyncio
async def test_runner_surfaces_sandbox_violations_from_process_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            # Under --json a denial arrives as a failed command item on stdout;
            # the same text on stderr is not one.
            return (
                _failed_command_stdout("touch: /repo/tmp.txt: Sandbox blocked write access").encode("utf-8") + b"\n",
                b"Sandbox blocked write access to /repo/elsewhere.txt\n",
            )

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "validation complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.VALIDATE, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="run the tests"))

    assert result.status == RunStatus.SUCCESS
    assert result.sandbox_violations == ["touch: /repo/tmp.txt: Sandbox blocked write access"]


@pytest.mark.asyncio
async def test_a_patch_the_sandbox_refused_is_a_violation_of_a_run_that_still_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live build had eight writes denied and an empty sandbox_violations:
    a refused patch is a failed file_change item, which carries no output."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    denied = str(repo_root / ".CLAUDE" / "settings.json")
    patch = {
        "type": "item.completed",
        "item": {"id": "item_3", "type": "file_change", "changes": [{"path": denied, "kind": "add"}], "status": "failed"},
    }

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (json.dumps(patch) + "\n").encode("utf-8"), b""

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "wrote what it could",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    result = await runner.run(
        ToolName.BUILD,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="write it"),
    )

    assert result.status == RunStatus.SUCCESS, result.warnings
    assert result.stop_reason == StopReason.END_TURN
    assert result.sandbox_violations == [
        f"Codex could not apply a patch to {denied}: the sandbox denied the write, or it failed another way "
        "the --json stream does not tell apart"
    ]


@pytest.mark.asyncio
async def test_runner_missing_parent_codex_auth_still_spawns_when_env_based_auth_is_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    parent_codex_home = tmp_path / "codex-home"
    (parent_codex_home / "sessions").mkdir(parents=True, exist_ok=True)
    (parent_codex_home / "auth.json").unlink()
    (parent_codex_home / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(parent_codex_home))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "plan complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    assert result.status == RunStatus.SUCCESS


@pytest.mark.asyncio
async def test_mutating_run_returns_error_if_git_head_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "build complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    heads = iter([None, "new-head"])

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.repo_state._git_head", lambda repo: next(heads))

    result = await runner.run(ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="build it"))

    assert result.status == RunStatus.ERROR
    assert result.summary == "Mutating tool changed git history or references, which Dobby does not allow"
    assert "Mutating tool changed git history or references, which Dobby does not allow" in result.warnings
    assert result.stop_reason == StopReason.SANDBOX_VIOLATION
    assert result.sandbox_violations == [
        "Mutating tool changed git history or references, which Dobby does not allow"
    ]


def _runner_writing(monkeypatch: pytest.MonkeyPatch, write) -> DobbyRunner:  # type: ignore[no-untyped-def]
    """A runner whose fake Codex worker calls ``write()`` and then reports a clean build."""
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "build complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        write()
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hooks_path", "hook", "label"),
    [(None, ".git/hooks/post-merge", ".git/hooks"), (".husky/_", ".husky/_/pre-commit", ".husky/_")],
)
async def test_a_run_whose_worker_planted_a_git_hook_fails_as_a_sandbox_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hooks_path: str | None, hook: str, label: str
) -> None:
    """husky's .husky/_ is ignored by git, so only the hooks-path lookup puts it in the snapshots."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    repo_root = repo_root.resolve()
    if hooks_path is not None:
        subprocess.run(["git", "-C", str(repo_root), "config", "core.hooksPath", hooks_path], check=True)
        (repo_root / hooks_path).mkdir(parents=True)
        (repo_root / hooks_path / ".gitignore").write_text("*\n", encoding="utf-8")
    runner = _runner_writing(monkeypatch, lambda: (repo_root / hook).write_text("#!/bin/sh\n", encoding="utf-8"))

    result = await runner.run(
        ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go")
    )

    message = protected_paths_changed_error([label])
    assert result.status == RunStatus.ERROR
    assert result.summary == message
    assert result.stop_reason == StopReason.SANDBOX_VIOLATION
    assert result.sandbox_violations == [message]
    persisted = ToolResponse.model_validate_json(Path(result.artifact_paths["result_json"]).read_text(encoding="utf-8"))
    assert persisted.sandbox_violations == [message]


@pytest.mark.asyncio
async def test_a_read_only_run_during_which_a_protected_path_changed_succeeds_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker could write none of it, so the change is almost surely the user's, such as a saved approval."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    repo_root = repo_root.resolve()
    (repo_root / ".claude").mkdir()
    runner = _runner_writing(
        monkeypatch, lambda: (repo_root / ".claude" / "settings.local.json").write_text("{}", encoding="utf-8")
    )

    result = await runner.run(
        ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go")
    )

    assert result.status == RunStatus.SUCCESS
    assert result.stop_reason == StopReason.END_TURN
    assert result.sandbox_violations == []
    assert protected_paths_changed_during_read_only_warning([".claude"]) in result.warnings


@pytest.mark.asyncio
async def test_both_snapshots_protect_every_writable_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Mutation runs put tmp_path inside a real git worktree; keep `extra` out of any repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    extra = (tmp_path / "extra").resolve()
    extra.mkdir()

    def plant() -> None:
        (extra / ".claude").mkdir()
        (extra / ".claude" / "settings.json").write_text('{"hooks": {}}', encoding="utf-8")

    runner = _runner_writing(monkeypatch, plant)

    result = await runner.run(
        ToolName.BUILD,
        InvocationRequest(
            repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go", extra_roots=[str(extra)]
        ),
    )

    assert result.status == RunStatus.ERROR
    assert result.sandbox_violations == [protected_paths_changed_error([str(extra / ".claude")])]


@pytest.mark.asyncio
async def test_both_snapshots_protect_the_users_own_codex_writable_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex adds [sandbox_workspace_write].writable_roots as --add-dir roots, which the caller never named."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    users_root = (tmp_path / "users-root").resolve()
    users_root.mkdir()
    (tmp_path / "codex-home" / "config.toml").write_text(
        f'[sandbox_workspace_write]\nwritable_roots = ["{users_root}"]\n', encoding="utf-8"
    )
    runner = _runner_writing(monkeypatch, lambda: (users_root / ".mcp.json").write_text("{}", encoding="utf-8"))

    result = await runner.run(
        ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go")
    )

    assert result.status == RunStatus.ERROR
    assert result.sandbox_violations == [protected_paths_changed_error([str(users_root / ".mcp.json")])]


@pytest.mark.asyncio
@pytest.mark.parametrize("excluded", [False, True])
async def test_both_snapshots_protect_git_hooks_in_the_tmp_codex_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, excluded: bool
) -> None:
    """:workspace makes /tmp writable unless the user's config sets exclude_slash_tmp."""
    slash_tmp = (tmp_path / "slash-tmp").resolve()
    slash_tmp.mkdir()
    monkeypatch.setattr("dobby_subagent_mcp.backends.codex.command.SLASH_TMP", slash_tmp)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    subprocess.run(["git", "-C", str(repo_root), "config", "core.hooksPath", str(slash_tmp / "hooks")], check=True)
    (tmp_path / "codex-home" / "config.toml").write_text(
        f"[sandbox_workspace_write]\nexclude_slash_tmp = {str(excluded).lower()}\n", encoding="utf-8"
    )

    def plant() -> None:
        (slash_tmp / "hooks").mkdir()
        (slash_tmp / "hooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")

    runner = _runner_writing(monkeypatch, plant)

    result = await runner.run(
        ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go")
    )

    if excluded:
        # The worker could not have written there; nothing compares it.
        assert result.status == RunStatus.SUCCESS
    else:
        assert result.status == RunStatus.ERROR
        assert result.sandbox_violations == [protected_paths_changed_error([str(slash_tmp / "hooks")])]


@pytest.mark.asyncio
async def test_a_danger_build_that_changes_a_protected_path_succeeds_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    repo_root = repo_root.resolve()
    runner = _runner_writing(monkeypatch, lambda: (repo_root / ".mcp.json").write_text("{}", encoding="utf-8"))

    result = await runner.run(
        ToolName.BUILD,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go", danger=True),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.sandbox_violations == []
    assert protected_paths_changed_warning([".mcp.json"]) in result.warnings


@pytest.mark.asyncio
async def test_a_start_run_whose_worker_planted_a_git_hook_fails_as_a_sandbox_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    repo_root = repo_root.resolve()
    config = repo_root / ".git" / "config"
    runner = _runner_writing(
        monkeypatch, lambda: config.write_text(config.read_text(encoding="utf-8") + "[core]\n\tfsmonitor = sh\n")
    )
    manager = BackgroundRunManager(runner)
    spec = runner.prepare(
        ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="go")
    )

    handle = manager.start(spec)
    lookup = await manager.wait(repo_root, handle.task_id, None, 60)

    message = protected_paths_changed_error([".git/config"])
    assert lookup.result is not None
    assert lookup.result.sandbox_violations == [message]
    assert lookup.result.stop_reason == StopReason.SANDBOX_VIOLATION


@pytest.mark.asyncio
async def test_mutating_run_reports_only_files_changed_by_this_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_root), "config", "user.email", "smoke@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_root), "config", "user.name", "Smoke"], check=True)
    (repo_root / "already_dirty.txt").write_text("base\n", encoding="utf-8")
    (repo_root / "untouched_dirty.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_root), "commit", "-q", "-m", "init"], check=True)

    (repo_root / "already_dirty.txt").write_text("dirty before run\n", encoding="utf-8")
    (repo_root / "untouched_dirty.txt").write_text("leave me alone\n", encoding="utf-8")
    (repo_root / "preexisting_untracked.txt").write_text("already here\n", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "build complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        (repo_root / "already_dirty.txt").write_text("dirty during run\n", encoding="utf-8")
        (repo_root / "new_file.txt").write_text("created during run\n", encoding="utf-8")
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="build it"))

    assert result.status == RunStatus.SUCCESS
    assert set(result.files_changed) == {"already_dirty.txt", "new_file.txt"}
    assert "untouched_dirty.txt" not in result.files_changed
    assert "preexisting_untracked.txt" not in result.files_changed


@pytest.mark.asyncio
async def test_mutating_run_preserves_reported_changes_outside_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    extra_root = tmp_path / "shared-data"
    extra_root.mkdir()

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    outside_file = extra_root / "note.txt"

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        outside_file.write_text("created during run\n", encoding="utf-8")
        output_path.write_text(
            json.dumps(
                {
                    "summary": "build complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [str(outside_file)],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(
        ToolName.BUILD,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="build it", extra_roots=[str(extra_root)]),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.files_changed == [str(outside_file)]


@pytest.mark.asyncio
async def test_review_without_dirty_files_or_named_targets_defaults_to_full_repo_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_root), "config", "user.email", "smoke@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_root), "config", "user.name", "Smoke"], check=True)
    (repo_root / "tracked.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_root), "commit", "-q", "-m", "init"], check=True)

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "full repo review complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)

    result = await runner.run(
        ToolName.REVIEW,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="review it", agents=[ReviewAgent.CORRECTNESS]),
    )

    prompt_text = Path(result.artifact_paths["prompt_txt"]).read_text(encoding="utf-8")

    assert result.status == RunStatus.SUCCESS
    assert result.summary == "full repo review complete"
    assert result.raw_output_available is True
    assert "Relevant files from Claude:\n- (entire repo)" in prompt_text


@pytest.mark.asyncio
async def test_runner_returns_structured_timeout_when_baseline_snapshot_exceeds_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    async def fake_run_blocking(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise asyncio.TimeoutError

    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", fake_run_blocking)

    result = await runner.run(ToolName.PLAN, _request(repo_root=str(repo_root), prompt="inspect", timeout_seconds=1))

    assert result.status == RunStatus.ERROR
    assert result.summary == "Codex run timed out after 1 seconds"
    assert result.raw_output_available is False


@pytest.mark.asyncio
async def test_v2_review_does_not_treat_legacy_v1_events_as_execution_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        returncode = None

        async def wait(self) -> int:
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        correctness_message = json.dumps(
            {
                "summary": "Found a timeout bug",
                "completeness": "full",
                "important_facts": ["runner.py can raise bare asyncio.TimeoutError after preflight"],
                "next_steps": ["Wrap subprocess startup in structured timeout handling."],
                "files_changed": [],
                "warnings": [],
                "refused": False,
                "file_diffs": [],
            }
        )
        regression_message = json.dumps(
            {
                "summary": "Found a missing regression test",
                "completeness": "full",
                "important_facts": ["tests do not cover the post-timeout salvage path"],
                "next_steps": ["Add a regression test for timed-out parent review salvage."],
                "files_changed": [],
                "warnings": [],
                "refused": False,
                "file_diffs": [],
            }
        )
        stdout_log.write_text(
            "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "parent"}),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_spawn",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": [],
                                "prompt": "Required custom agent: dobby_review_correctness\nAssigned lens: correctness",
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_spawn",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-1"],
                                "prompt": "Required custom agent: dobby_review_correctness\nAssigned lens: correctness",
                                "agents_states": {
                                    "child-1": {
                                        "status": "pending_init",
                                    }
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_spawn_2",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": [],
                                "prompt": "Required custom agent: dobby_review_regression\nAssigned lens: regression and patterns",
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_spawn_2",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-2"],
                                "prompt": "Required custom agent: dobby_review_regression\nAssigned lens: regression and patterns",
                                "agents_states": {
                                    "child-2": {
                                        "status": "pending_init",
                                    }
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_wait",
                                "type": "collab_tool_call",
                                "tool": "wait",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-1", "child-2"],
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_wait",
                                "type": "collab_tool_call",
                                "tool": "wait",
                                "sender_thread_id": "parent",
                                "agents_states": {
                                    "child-1": {
                                        "status": "completed",
                                        "message": correctness_message,
                                    },
                                    "child-2": {
                                        "status": "completed",
                                        "message": regression_message,
                                    }
                                },
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        stderr_log.write_text("", encoding="utf-8")
        return (-9, True, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)
    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), 
            prompt="review it",
            files=["runner.py"],
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=10,
        ),
    )

    assert result.status == RunStatus.ERROR
    assert result.summary == "Codex run timed out after 10 seconds"
    assert result.completeness == Completeness.BLOCKED
    assert result.important_facts == []
    assert "Codex run timed out after 10 seconds" in result.warnings
    assert result.review_details is not None
    assert result.review_details.execution_manifest is None
    assert result.review_details.execution_evidence is None
    assert result.review_details.manifest_validated is False


@pytest.mark.asyncio
async def test_review_run_returns_partial_success_when_timeout_has_valid_v2_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        returncode = None

        async def wait(self) -> int:
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "One child returned useful findings before the parent timeout.",
                    "completeness": "partial",
                    "important_facts": [
                        "runner.py leaves timeout cleanup unbounded in the streaming path"
                    ],
                    "next_steps": [
                        "Bound timeout cleanup and stream draining to the remaining deadline."
                    ],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        correctness_message = json.dumps(
            {
                "summary": "Found a timeout cleanup bug",
                "completeness": "full",
                "important_facts": ["runner.py leaves timeout cleanup unbounded in the streaming path"],
                "next_steps": ["Bound timeout cleanup and stream draining to the remaining deadline."],
                "files_changed": [],
                "warnings": [],
                "refused": False,
                "file_diffs": [],
            }
        )
        stdout_log.write_text(
            "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "parent"}),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_spawn_1",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": [],
                                "prompt": "Required custom agent: dobby_review_correctness\nAssigned lens: correctness",
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_spawn_1",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-1"],
                                "prompt": "Required custom agent: dobby_review_correctness\nAssigned lens: correctness",
                                "agents_states": {"child-1": {"status": "pending_init"}},
                                },
                            }
                        ),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_spawn_2",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": [],
                                "prompt": "Required custom agent: dobby_review_regression\nAssigned lens: regression and patterns",
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_spawn_2",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-2"],
                                "prompt": "Required custom agent: dobby_review_regression\nAssigned lens: regression and patterns",
                                "agents_states": {"child-2": {"status": "pending_init"}},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_wait",
                                "type": "collab_tool_call",
                                "tool": "wait",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-1", "child-2"],
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_wait",
                                "type": "collab_tool_call",
                                "tool": "wait",
                                "sender_thread_id": "parent",
                                "agents_states": {
                                    "child-1": {
                                        "status": "completed",
                                        "message": correctness_message,
                                    }
                                },
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        stderr_log.write_text("", encoding="utf-8")
        return (-9, True, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)
    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker._review_rollout_evidence",
        lambda *_args, **_kwargs: _rollout_evidence(
            [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            statuses={ReviewAgent.REGRESSION: "failed"},
        ),
    )

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), 
            prompt="review it",
            files=["runner.py"],
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=10,
        ),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.summary == (
        "Multi-agent review returned independently verified findings from 1/2 "
        "delivered v2 child results."
    )
    assert result.completeness == Completeness.PARTIAL
    assert result.important_facts == ["[correctness] correctness independently verified finding"]
    assert "Codex run timed out after 10 seconds" in result.warnings
    assert (
        "Review execution manifest reports 1 completed, 0 partial, 0 blocked, and 1 failed of 2 selected review agents"
        in result.warnings
    )
    assert result.review_details is not None
    assert result.review_details.manifest_validated is True
    assert result.review_details.coverage_complete is False
    assert result.review_details.completed_agents == 1
    assert result.review_details.failed_agents == 1


@pytest.mark.asyncio
async def test_review_run_keeps_partial_parent_result_with_valid_v2_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "One review lens completed and surfaced useful timeout findings.",
                    "completeness": "partial",
                    "important_facts": ["The regression lens completed; the correctness lens did not."],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": ["Only the regression and patterns subagent completed within the allotted review window."],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        stdout_log.write_text(
            "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "parent"}),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_spawn_1",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": [],
                                "prompt": "Required custom agent: dobby_review_correctness\nAssigned lens: correctness",
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_spawn_1",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-1"],
                                "prompt": "Required custom agent: dobby_review_correctness\nAssigned lens: correctness",
                                "agents_states": {"child-1": {"status": "pending_init"}},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_spawn_2",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": [],
                                "prompt": "Required custom agent: dobby_review_regression\nAssigned lens: regression and patterns",
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_spawn_2",
                                "type": "collab_tool_call",
                                "tool": "spawn_agent",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-2"],
                                "prompt": "Required custom agent: dobby_review_regression\nAssigned lens: regression and patterns",
                                "agents_states": {"child-2": {"status": "pending_init"}},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.started",
                            "item": {
                                "id": "item_wait",
                                "type": "collab_tool_call",
                                "tool": "wait",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-1", "child-2"],
                                "agents_states": {},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "id": "item_wait",
                                "type": "collab_tool_call",
                                "tool": "wait",
                                "sender_thread_id": "parent",
                                "receiver_thread_ids": ["child-2"],
                                "agents_states": {"child-2": {"status": "completed", "message": "{}"}},
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        stderr_log.write_text("", encoding="utf-8")
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)
    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker._review_rollout_evidence",
        lambda *_args, **_kwargs: _rollout_evidence(
            [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            statuses={ReviewAgent.CORRECTNESS: "failed"},
        ),
    )

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), 
            prompt="review it",
            files=["runner.py"],
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=10,
        ),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.summary == (
        "Multi-agent review returned independently verified findings from 1/2 "
        "delivered v2 child results."
    )
    assert result.completeness == Completeness.PARTIAL
    assert result.important_facts == ["[regression and patterns] regression independently verified finding"]
    assert (
        "Review execution manifest reports 1 completed, 0 partial, 0 blocked, and 1 failed of 2 selected review agents"
        in result.warnings
    )
    assert result.review_details is not None
    assert result.review_details.manifest_validated is True
    assert result.review_details.coverage_complete is False
    assert result.review_details.completed_agents == 1
    assert result.review_details.failed_agents == 1


@pytest.mark.asyncio
async def test_single_agent_review_returns_partial_success_when_timeout_has_usable_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        returncode = None

        async def wait(self) -> int:
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "Found one timeout-handling issue before the deadline expired.",
                    "completeness": "full",
                    "important_facts": ["The direct review path produced useful output before the process timed out."],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log = args[2]
        stderr_log = args[3]
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return (-9, True, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), 
            prompt="review it",
            files=["runner.py"],
            agents=[ReviewAgent.CORRECTNESS],
            timeout_seconds=10,
        ),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.summary == "Found one timeout-handling issue before the deadline expired."
    assert result.completeness == Completeness.PARTIAL
    assert "Codex run timed out after 10 seconds" in result.warnings


@pytest.mark.asyncio
async def test_runner_returns_structured_timeout_when_deadline_expires_before_streaming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_calls = 0
            self.wait_calls = 0

        async def wait(self) -> int:
            self.wait_calls += 1
            self.returncode = -9 if self.returncode is None else self.returncode
            return self.returncode

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

    process = FakeProcess()

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        return process

    baseline = _build_repo_snapshot(
        repo_root, include_head=False, use_metadata_fingerprints=False
    )

    async def fake_run_blocking(*args, **kwargs):  # type: ignore[no-untyped-def]
        return baseline

    remaining_calls = iter([1.0, asyncio.TimeoutError()])

    def fake_seconds_remaining(_deadline: float) -> float:
        value = next(remaining_calls)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", fake_run_blocking)
    # Process start reads the clock first, then the runner does.
    monkeypatch.setattr("dobby_subagent_mcp.process._seconds_remaining", fake_seconds_remaining)
    monkeypatch.setattr("dobby_subagent_mcp.runner._seconds_remaining", fake_seconds_remaining)

    result = await runner.run(ToolName.PLAN, _request(repo_root=str(repo_root), prompt="inspect", timeout_seconds=10))

    assert result.status == RunStatus.ERROR
    assert result.summary == "Codex run timed out after 10 seconds"
    assert "Codex run timed out after 10 seconds" in result.warnings
    assert process.kill_calls == 1
    assert process.wait_calls == 1


@pytest.mark.asyncio
async def test_runner_warns_when_post_run_snapshot_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "done",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    baseline = _build_repo_snapshot(
        repo_root, include_head=False, use_metadata_fingerprints=False
    )
    call_count = 0

    async def fake_run_blocking(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return baseline
        raise asyncio.TimeoutError

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", fake_run_blocking)

    result = await runner.run(ToolName.PLAN, _request(repo_root=str(repo_root), prompt="inspect", timeout_seconds=10))

    assert result.status == RunStatus.SUCCESS
    assert result.summary == "done"
    assert result.completeness == Completeness.PARTIAL
    assert "Post-run repo snapshot timed out; repo change verification may be incomplete" in result.warnings
    assert "Codex run timed out after 10 seconds" not in result.warnings


@pytest.mark.asyncio
async def test_mutating_run_errors_when_post_run_snapshot_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "build complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    baseline = _build_repo_snapshot(
        repo_root, include_head=True, use_metadata_fingerprints=False
    )
    call_count = 0

    async def fake_run_blocking(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return baseline
        raise asyncio.TimeoutError

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", fake_run_blocking)

    result = await runner.run(ToolName.BUILD, _request(repo_root=str(repo_root), prompt="build it", timeout_seconds=10))

    assert result.status == RunStatus.ERROR
    assert result.summary == "Post-run repo snapshot timed out; mutating tool results could not be fully verified"
    assert result.completeness == Completeness.BLOCKED
    assert "Post-run repo snapshot timed out; repo change verification may be incomplete" in result.warnings
    assert "Post-run repo snapshot timed out; mutating tool results could not be fully verified" in result.warnings


@pytest.mark.asyncio
async def test_a_too_old_codex_cli_is_not_a_sandbox_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CLI capability check is not a sandbox problem, for Codex as for agy's version check."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )
    message = "codex-cli 0.169.0 is too old; Dobby needs 0.170.0 or newer"

    async def unsupported(*_args, **_kwargs) -> None:
        raise RunnerError(message)

    monkeypatch.setattr("dobby_subagent_mcp.backends.codex.worker.ensure_codex_ready", unsupported)

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]),
    )

    assert result.status == RunStatus.ERROR
    assert result.summary == message
    assert result.sandbox_violations == []
    assert result.stop_reason == StopReason.ERROR


@pytest.mark.asyncio
async def test_codex_version_gate_timeout_returns_structured_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    probe_calls = 0

    async def timed_out_probe(*_args, **_kwargs) -> None:
        nonlocal probe_calls
        probe_calls += 1
        raise asyncio.TimeoutError

    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker.ensure_codex_ready",
        timed_out_probe,
    )

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), 
            prompt="review it",
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=10,
        ),
    )

    assert result.status == RunStatus.ERROR
    assert result.completeness == Completeness.BLOCKED
    assert result.stop_reason == StopReason.TIMEOUT
    assert result.summary == "Codex run timed out after 10 seconds"
    assert probe_calls == 1


@pytest.mark.asyncio
async def test_nonzero_parent_exit_returns_verified_partial_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess:
        returncode = 2

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return FakeProcess()

    async def fake_execute(*args, **_kwargs):  # type: ignore[no-untyped-def]
        args[2].write_text("", encoding="utf-8")
        args[3].write_text("parent API failure", encoding="utf-8")
        return (2, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr(
        "dobby_subagent_mcp.runner._execute_process_with_streaming_logs",
        fake_execute,
    )
    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker._review_rollout_evidence",
        lambda *_args, **_kwargs: _rollout_evidence(
            [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
        ),
    )

    result = await runner.run(
        ToolName.REVIEW,
        _request(repo_root=str(repo_root), 
            prompt="review it",
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
            timeout_seconds=10,
        ),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.completeness == Completeness.PARTIAL
    assert result.stop_reason == StopReason.ERROR
    assert result.important_facts == [
        "[correctness] correctness independently verified finding",
        "[regression and patterns] regression independently verified finding",
    ]
    assert any("Codex parent exited with status 2" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_create_process_with_deadline_cleans_up_process_returned_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_calls = 0
            self.wait_calls = 0

        async def wait(self) -> int:
            self.wait_calls += 1
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

    process = FakeProcess()

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            return process

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.process._PROCESS_START_SETTLE_SECONDS", 0.05)

    with pytest.raises(asyncio.TimeoutError):
        await _create_process_with_deadline(["codex"], Path("/tmp"), {}, time.monotonic() + 0.01)

    assert process.kill_calls == 1
    assert process.wait_calls == 1


@pytest.mark.asyncio
async def test_create_process_with_deadline_bounds_cleanup_wait_for_late_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_calls = 0

        async def wait(self) -> int:
            await asyncio.sleep(1)
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

    process = FakeProcess()

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            return process

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.process._PROCESS_START_SETTLE_SECONDS", 0.05)

    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError):
        await _create_process_with_deadline(["codex"], Path("/tmp"), {}, time.monotonic() + 0.01)

    elapsed = time.monotonic() - started

    assert process.kill_calls == 1
    assert elapsed < 1.5


def test_invalid_extra_roots_do_not_create_artifacts_or_gitignore(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    with pytest.raises(PathResolutionError):
        runner._resolve(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect", extra_roots=["missing"]))

    assert not (repo_root / ".dobby").exists()
    assert not (repo_root / ".gitignore").exists()


def test_gitignore_guard_failure_does_not_create_artifacts(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo_root / ".gitignore").symlink_to(outside / "gitignore")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    with pytest.raises(PathResolutionError):
        runner._resolve(ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    assert not (repo_root / ".dobby").exists()


def test_read_only_tools_do_not_touch_gitignore(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo_root / ".gitignore").symlink_to(outside / "gitignore")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    resolved = runner._resolve(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    # Read-only tools never touch the repository's .gitignore.
    assert not (repo_root / ".gitignore").exists()
    assert resolved.repo_root == repo_root.resolve()
    assert (repo_root / ".gitignore").is_symlink()


def test_whitespace_only_prompt_is_rejected() -> None:
    with pytest.raises(ValidationError):
        InvocationRequest(repo_root="/repo", provider="codex", model="gpt-6.1-sol", prompt="   ")


def test_invalid_review_agents_get_targeted_error_message() -> None:
    with pytest.raises(ValidationError) as exc_info:
        InvocationRequest(repo_root="/repo", provider="codex", model="gpt-6.1-sol", prompt="review it", agents=["backend", "systems"])

    message = str(exc_info.value)

    assert "Unsupported review agents: backend, systems." in message
    assert "Supported agents: generalist, security, performance, architecture, correctness, ux, regression." in message


def test_review_agents_accept_valid_string_names() -> None:
    request = InvocationRequest(repo_root="/repo", provider="codex", model="gpt-6.1-sol", prompt="review it", agents=["correctness", "regression"])

    assert request.agents == [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]


def test_read_only_extra_roots_outside_repo_become_advisory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    extra_root = tmp_path / "shared-data"
    extra_root.mkdir()
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        class Result:
            returncode = 0
            stdout = f"{repo_root.resolve()}\n"
            stderr = ""

        return Result()

    monkeypatch.setattr("dobby_subagent_mcp.paths.subprocess.run", fake_run)

    resolved = runner._resolve(ToolName.RESEARCH, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect", extra_roots=[str(extra_root)]))

    assert resolved.sandbox_roots == [repo_root.resolve()]
    assert resolved.writable_roots == [repo_root.resolve()]
    assert resolved.advisory_read_only_roots == [extra_root.resolve()]
    # Read-only tools never touch the repository's .gitignore.
    assert not (repo_root / ".gitignore").exists()


def test_mutating_extra_roots_outside_repo_remain_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    extra_root = tmp_path / "shared-data"
    extra_root.mkdir()
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        class Result:
            returncode = 0
            stdout = f"{repo_root.resolve()}\n"
            stderr = ""

        return Result()

    monkeypatch.setattr("dobby_subagent_mcp.paths.subprocess.run", fake_run)

    resolved = runner._resolve(ToolName.BUILD, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="implement", extra_roots=[str(extra_root)]))

    assert resolved.sandbox_roots == [repo_root.resolve(), extra_root.resolve()]
    assert resolved.writable_roots == [repo_root.resolve(), extra_root.resolve()]
    assert resolved.advisory_read_only_roots == []


def test_reverse_engineer_adds_builtin_mcp_servers_root_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    mcp_servers_root = tmp_path / "mcp-servers"
    mcp_servers_root.mkdir()
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        class Result:
            returncode = 0
            stdout = f"{repo_root.resolve()}\n"
            stderr = ""

        return Result()

    monkeypatch.setattr("dobby_subagent_mcp.paths.subprocess.run", fake_run)
    monkeypatch.setattr(
        "dobby_subagent_mcp.runner.reverse_engineer_default_writable_roots",
        lambda: [mcp_servers_root.resolve()],
    )

    resolved = runner._resolve(ToolName.REVERSE_ENGINEER, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect firmware"))

    assert resolved.sandbox_roots == [repo_root.resolve(), mcp_servers_root.resolve()]
    assert resolved.writable_roots == [repo_root.resolve(), mcp_servers_root.resolve()]
    assert resolved.advisory_read_only_roots == []


@pytest.mark.parametrize(
    ("tool", "provider"),
    [(ToolName.PLAN, Provider.CODEX), (ToolName.REVERSE_ENGINEER, Provider.GEMINI)],
)
def test_only_codex_reverse_engineering_gets_the_ghidra_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: ToolName, provider: Provider
) -> None:
    """Another Codex tool has no use for them, and agy's shell cannot reach the bridge socket."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(args, 0, stdout=f"{repo_root.resolve()}\n", stderr="")

    monkeypatch.setattr("dobby_subagent_mcp.paths.subprocess.run", fake_run)
    monkeypatch.setattr("dobby_subagent_mcp.runner.user_mcp_servers", lambda: {})
    monkeypatch.setattr(
        "dobby_subagent_mcp.runner.reverse_engineer_default_writable_roots",
        lambda: [(tmp_path / "mcp-servers").resolve()],
    )
    request = InvocationRequest(repo_root=str(repo_root), provider=provider, model="m", prompt="inspect firmware")

    resolved = runner._resolve(tool, request)

    assert resolved.sandbox_roots == [repo_root.resolve()]
    assert resolved.writable_roots == [repo_root.resolve()]


@pytest.mark.asyncio
async def test_runner_rewrites_claude_config_references_into_private_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    parent_codex_home = tmp_path / "codex-home"
    (parent_codex_home / "sessions").mkdir(parents=True, exist_ok=True)
    (parent_codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")

    parent_claude_config = tmp_path / "claude-home"
    helpers_root = parent_claude_config / "mcp-servers" / "ghidra-mcp"
    helpers_root.mkdir(parents=True)
    (helpers_root / "bridge_mcp_ghidra.py").write_text("# bridge\n", encoding="utf-8")

    (parent_codex_home / "config.toml").write_text(
        (
            "[mcp_servers.ghidra]\n"
            'command = "uv"\n'
            f'args = ["run", "{helpers_root / "bridge_mcp_ghidra.py"}"]\n'
            f'helper_dir = "{helpers_root}"\n'
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(parent_codex_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(parent_claude_config))

    seeded_config = ""
    mirrored_bridge = ""
    mirrored_helper_dir_exists = False

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal seeded_config, mirrored_bridge, mirrored_helper_dir_exists
        child_env = dict(kwargs["env"])
        child_codex_home = Path(child_env["CODEX_HOME"])
        child_claude_config = Path(child_env["CLAUDE_CONFIG_DIR"])
        seeded_config = (child_codex_home / "config.toml").read_text(encoding="utf-8")
        mirrored_bridge = (child_claude_config / "mcp-servers" / "ghidra-mcp" / "bridge_mcp_ghidra.py").read_text(
            encoding="utf-8"
        )
        mirrored_helper_dir_exists = (child_claude_config / "mcp-servers" / "ghidra-mcp").is_dir()
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "research complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.RESEARCH, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    assert result.status == RunStatus.SUCCESS
    assert str(parent_claude_config) not in seeded_config
    assert "/claude-config/mcp-servers/ghidra-mcp/bridge_mcp_ghidra.py" in seeded_config
    assert mirrored_bridge == "# bridge\n"
    assert mirrored_helper_dir_exists is True


@pytest.mark.asyncio
async def test_runner_rewrites_symlinked_claude_config_references_into_private_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    parent_codex_home = tmp_path / "codex-home"
    (parent_codex_home / "sessions").mkdir(parents=True, exist_ok=True)
    (parent_codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")

    parent_claude_config = tmp_path / "claude-home"
    parent_claude_config.mkdir()
    shared_helpers_root = tmp_path / "shared-helpers"
    helpers_root = shared_helpers_root / "ghidra-mcp"
    helpers_root.mkdir(parents=True)
    (helpers_root / "bridge_mcp_ghidra.py").write_text("# bridge\n", encoding="utf-8")
    (parent_claude_config / "mcp-servers").symlink_to(shared_helpers_root, target_is_directory=True)
    bridge_path = parent_claude_config / "mcp-servers" / "ghidra-mcp" / "bridge_mcp_ghidra.py"

    (parent_codex_home / "config.toml").write_text(
        (
            "[mcp_servers.ghidra]\n"
            'command = "uv"\n'
            f'args = ["run", "{bridge_path}"]\n'
            f'helper_dir = "{bridge_path.parent}"\n'
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CODEX_HOME", str(parent_codex_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(parent_claude_config))

    seeded_config = ""
    mirrored_bridge = ""
    mirrored_helper_dir_exists = False

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal seeded_config, mirrored_bridge, mirrored_helper_dir_exists
        child_env = dict(kwargs["env"])
        child_codex_home = Path(child_env["CODEX_HOME"])
        child_claude_config = Path(child_env["CLAUDE_CONFIG_DIR"])
        seeded_config = (child_codex_home / "config.toml").read_text(encoding="utf-8")
        mirrored_bridge = (child_claude_config / "mcp-servers" / "ghidra-mcp" / "bridge_mcp_ghidra.py").read_text(
            encoding="utf-8"
        )
        mirrored_helper_dir_exists = (child_claude_config / "mcp-servers" / "ghidra-mcp").is_dir()
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "research complete",
                    "completeness": "full",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.RESEARCH, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    assert result.status == RunStatus.SUCCESS
    assert str(parent_claude_config) not in seeded_config
    assert "/claude-config/mcp-servers/ghidra-mcp/bridge_mcp_ghidra.py" in seeded_config
    assert mirrored_bridge == "# bridge\n"
    assert mirrored_helper_dir_exists is True


def test_runner_reverse_engineer_never_takes_writable_roots_from_repository_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker can write the repository's .codex/config.toml. Its helper_dir
    and bridge path used to become writable roots of a later Codex run, trusted
    project or not, so a worker could choose any directory to be writable."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    (repo_root / ".codex").mkdir()

    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(exist_ok=True)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("USER", "isolated-user")
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(
        "dobby_subagent_mcp.paths._MACOS_GHIDRA_SOCKET_SCAN_ROOTS",
        (tmp_path / "no-live-sockets",),
    )

    outside = tmp_path / "outside-the-repo"
    outside.mkdir()
    ghidra_root = tmp_path / "ghidra-mcp"
    ghidra_root.mkdir()
    bridge_path = ghidra_root / "bridge_mcp_ghidra.py"
    bridge_path.write_text("# test\n", encoding="utf-8")
    ((repo_root / ".codex") / "config.toml").write_text(
        f'[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "{bridge_path}"]\nhelper_dir = "{outside}"\n',
        encoding="utf-8",
    )

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    resolved = runner._resolve(ToolName.REVERSE_ENGINEER, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect firmware"))

    assert resolved.sandbox_roots == [repo_root.resolve()]
    assert resolved.writable_roots == [repo_root.resolve()]
    assert resolved.advisory_read_only_roots == []


def test_reverse_engineer_default_writable_roots_use_configured_ghidra_bridge_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(exist_ok=True)
    ghidra_root = tmp_path / "ghidra-mcp"
    ghidra_root.mkdir()
    (ghidra_root / "bridge_mcp_ghidra.py").write_text("# test\n", encoding="utf-8")
    (codex_home / "config.toml").write_text(
        f'[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "{ghidra_root / "bridge_mcp_ghidra.py"}"]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("USER", "isolated-user")
    monkeypatch.setattr(
        "dobby_subagent_mcp.paths._MACOS_GHIDRA_SOCKET_SCAN_ROOTS",
        (tmp_path / "no-live-sockets",),
    )

    assert reverse_engineer_default_writable_roots() == [ghidra_root.resolve()]


def test_reverse_engineer_default_writable_roots_ignore_unrelated_absolute_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(exist_ok=True)
    ghidra_root = tmp_path / "ghidra-mcp"
    ghidra_root.mkdir()
    bridge_path = ghidra_root / "bridge_mcp_ghidra.py"
    bridge_path.write_text("# test\n", encoding="utf-8")
    unrelated_dir = tmp_path / "unrelated-dir"
    unrelated_dir.mkdir()
    log_file = tmp_path / "ghidra.log"
    log_file.write_text("log\n", encoding="utf-8")
    (codex_home / "config.toml").write_text(
        (
            '[mcp_servers.ghidra]\n'
            'command = "uv"\n'
            f'args = ["run", "{bridge_path}", "--project-dir", "{unrelated_dir}", "--log-file", "{log_file}"]\n'
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("USER", "isolated-user")
    monkeypatch.setattr(
        "dobby_subagent_mcp.paths._MACOS_GHIDRA_SOCKET_SCAN_ROOTS",
        (tmp_path / "no-live-sockets",),
    )

    assert reverse_engineer_default_writable_roots() == [ghidra_root.resolve()]


def test_reverse_engineer_default_writable_roots_include_live_socket_runtime_from_tmpdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(exist_ok=True)
    ghidra_root = tmp_path / "ghidra-mcp"
    ghidra_root.mkdir()
    (ghidra_root / "bridge_mcp_ghidra.py").write_text("# test\n", encoding="utf-8")
    (codex_home / "config.toml").write_text(
        f'[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "{ghidra_root / "bridge_mcp_ghidra.py"}"]\n',
        encoding="utf-8",
    )
    runtime_tmp = tmp_path / "runtime-tmp"
    socket_dir = runtime_tmp / "ghidra-mcp-avery"
    socket_dir.mkdir(parents=True)
    (socket_dir / "ghidra-123.sock").write_text("", encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("TMPDIR", str(runtime_tmp))
    monkeypatch.setenv("USER", "avery")
    monkeypatch.setattr(
        "dobby_subagent_mcp.paths._MACOS_GHIDRA_SOCKET_SCAN_ROOTS",
        (tmp_path / "no-live-sockets",),
    )

    assert reverse_engineer_default_writable_roots() == [ghidra_root.resolve(), socket_dir.resolve()]


def test_reverse_engineer_default_writable_roots_fall_back_to_macos_socket_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(exist_ok=True)
    ghidra_root = tmp_path / "ghidra-mcp"
    ghidra_root.mkdir()
    (ghidra_root / "bridge_mcp_ghidra.py").write_text("# test\n", encoding="utf-8")
    (codex_home / "config.toml").write_text(
        f'[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "{ghidra_root / "bridge_mcp_ghidra.py"}"]\n',
        encoding="utf-8",
    )
    private_tmp = tmp_path / "private-tmp"
    private_tmp.mkdir()
    macos_scan_root = tmp_path / "var-folders"
    socket_dir = macos_scan_root / "aa" / "bb" / "T" / "ghidra-mcp-avery"
    socket_dir.mkdir(parents=True)
    (socket_dir / "ghidra-456.sock").write_text("", encoding="utf-8")

    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("TMPDIR", str(private_tmp))
    monkeypatch.setenv("USER", "avery")
    monkeypatch.setattr(
        "dobby_subagent_mcp.paths._MACOS_GHIDRA_SOCKET_SCAN_ROOTS",
        (macos_scan_root,),
    )

    assert reverse_engineer_default_writable_roots() == [ghidra_root.resolve(), socket_dir.resolve()]


def test_stall_threshold_for_effort_scales_with_effort() -> None:
    assert _stall_threshold_for_effort("low") == 180.0
    assert _stall_threshold_for_effort("medium") == 180.0
    assert _stall_threshold_for_effort("high") == 300.0
    assert _stall_threshold_for_effort("xhigh") == 300.0
    assert _stall_threshold_for_effort("max") == 300.0
    assert _stall_threshold_for_effort("ultra") == 300.0
    assert _stall_threshold_for_effort(None) == 180.0


_PARTIAL_CODEX_STDOUT = _codex_jsonl(
    {"type": "item.completed", "item": {"id": "item_0", "type": "agent_message", "text": "Reading the runner."}},
    {"type": "item.started", "item": {"id": "item_1", "type": "command_execution", "command": "rg -n stall",
                                      "aggregated_output": "", "exit_code": None, "status": "in_progress"}},
    {"type": "item.completed", "item": {"id": "item_1", "type": "command_execution", "command": "rg -n stall",
                                        "aggregated_output": "runner.py:1\n", "exit_code": 0, "status": "completed"}},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exit_code, timeout_hit, stall_hit, salvaged",
    [(None, True, False, True), (None, False, True, True), (1, False, False, False)],
)
async def test_codex_salvages_a_stopped_run_from_its_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_code: int | None,
    timeout_hit: bool,
    stall_hit: bool,
    salvaged: bool,
) -> None:
    """A run Dobby stopped keeps what its --json stream shows; one that merely failed does not."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        return StreamingFake()

    async def stopped(process, payload, stdout_log, stderr_log, *args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log.write_text(_PARTIAL_CODEX_STDOUT, encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return exit_code, timeout_hit, stall_hit

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", stopped)

    result = await runner.run(ToolName.RESEARCH, _request(repo_root=str(repo_root), prompt="inspect"))

    assert result.status == RunStatus.ERROR
    if salvaged:
        assert result.important_facts == [
            "Partial worker narration: Reading the runner.",
            "Completed tool call: rg -n stall",
        ]
        assert "Result reconstructed from the stream; it was not delivered by the worker." in result.warnings
    else:
        assert result.important_facts == []


def test_stall_diagnostics_includes_bytes_and_last_line() -> None:
    stderr = (
        "OpenAI Codex v0.121.0\n"
        "2026-04-19T01:02:03.123456Z TRACE codex_api::sse::responses: unhandled responses event: response.in_progress\n"
        "user\n"
        "some task prompt line\n"
    )
    msg = _stall_diagnostics(stderr, "", 300.0)
    assert "300 seconds" in msg
    assert "stderr" in msg and "bytes" in msg
    assert "2026-04-19T01:02:03" in msg
    assert "some task prompt line" in msg


def test_stall_diagnostics_flags_pre_stream_hang_when_stderr_empty() -> None:
    msg = _stall_diagnostics("", "", 300.0)
    assert "before the model opened its response stream" in msg


@pytest.mark.asyncio
async def test_failed_run_persists_the_real_cause_not_the_cancelled_stub(
    tmp_path: Path,
) -> None:
    """A run that raises must not leave an artifact blaming cancellation.

    result.json starts as an aborted stub saying Dobby was cancelled or killed,
    which the normal completion path overwrites. When the run raised instead,
    that stub survived and misreported the cause to every later get_run.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
        codex_binary="/nonexistent/codex",
    )

    with pytest.raises(RunnerError, match="Codex executable not found"):
        await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    run_dirs = list((repo_root / ".dobby" / "runs").iterdir())
    assert len(run_dirs) == 1
    persisted = json.loads((run_dirs[0] / "result.json").read_text(encoding="utf-8"))

    assert persisted["status"] == "error"
    assert "Codex executable not found" in persisted["summary"]
    assert "cancelled or killed" not in persisted["summary"]
    # The private runtime, scratch tree included, is still cleaned up on the
    # exception path.
    assert not (paths_module.private_runtime_base() / run_dirs[0].name).exists()


@pytest.mark.asyncio
async def test_failure_artifact_is_not_recorded_as_a_sandbox_violation(
    tmp_path: Path,
) -> None:
    """An internal exception is not a sandbox boundary being crossed.

    The failure artifact reused the preflight builder, which puts its message in
    sandbox_violations. Any parse error or filesystem problem then looked like a
    sandbox escape to anyone acting on that field.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
        codex_binary="/nonexistent/codex",
    )

    with pytest.raises(RunnerError):
        await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    run_dir = next(iter((repo_root / ".dobby" / "runs").iterdir()))
    persisted = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    assert persisted["status"] == "error"
    assert "Codex executable not found" in persisted["summary"]
    assert persisted["sandbox_violations"] == []


@pytest.mark.asyncio
async def test_failure_after_a_response_exists_still_persists_the_real_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If persisting a result is what failed, the caller and the artifact must say so.

    The caller used to receive the exception, losing the response, and
    result.json kept the stub claiming the run was cancelled.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "summary": "planned",
                    "completeness": "full",
                    "important_facts": ["a fact"],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    real_write_json = runner_module.write_run_artifact_json
    calls = {"n": 0}

    def flaky_write_json(artifacts, path, payload):  # type: ignore[no-untyped-def]
        # Fail persisting the finished result, so the failure happens with a
        # response already in hand — the case that previously left the aborted
        # stub in place while the caller received an exception.
        if path.name == "result.json" and payload.get("status") == "success":
            calls["n"] += 1
            raise OSError("disk full")
        return real_write_json(artifacts, path, payload)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner.write_run_artifact_json", flaky_write_json)

    response = await runner.run(
        ToolName.PLAN,
        InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"),
    )

    assert calls["n"] == 1
    # The caller keeps what the worker produced, failed for the write.
    assert response.status == RunStatus.ERROR
    assert response.summary == "Could not write result.json: disk full"
    assert response.important_facts == ["a fact"]
    run_dir = next(iter((repo_root / ".dobby" / "runs").iterdir()))
    persisted = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    assert persisted["status"] == "error"
    assert persisted["summary"] == "Could not write result.json: disk full"
    assert persisted["important_facts"] == ["a fact"]


@pytest.mark.asyncio
async def test_cancelled_run_still_reports_a_private_runtime_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation must not hide credentials left on disk.

    The cancel path re-raises without producing a response, so a failed private
    runtime deletion was only logged and result.json kept the generic cancelled
    stub — while the copied auth and session data were still there.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    async def cancel_mid_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise asyncio.CancelledError()

    def failing_private_cleanup(path, logger=None):  # type: ignore[no-untyped-def]
        return (
            "Failed to delete private runtime containing copied credentials and "
            f"session data at {path}: resource busy"
        )

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", cancel_mid_run)
    monkeypatch.setattr(
        "dobby_subagent_mcp.runner.cleanup_private_runtime", failing_private_cleanup
    )

    with pytest.raises(asyncio.CancelledError):
        await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    run_dir = next(iter((repo_root / ".dobby" / "runs").iterdir()))
    persisted = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    assert persisted["status"] == "error"
    assert "copied credentials and session data" in persisted["summary"]
    assert any("copied credentials" in warning for warning in persisted["warnings"])
    # Not misreported as a sandbox violation.
    assert persisted["sandbox_violations"] == []


def test_quarantine_reports_the_real_global_evidence_failure() -> None:
    """A global failure is reported as itself.

    The quarantine once reported only that the parent "omitted the required
    review_execution manifest", discarding the actual tamper alarm — a nested
    child session, a root that never proved v2 — and the rollouts proving it
    are deleted with the private runtime moments later.
    """
    evidence = ReviewRolloutEvidence(
        collected=True,
        agents=(),
        validation_issues=(
            "unexpected or nested v2 child sessions: /root/interloper",
        ),
    )

    diagnostics = _review_execution_diagnostics(
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        evidence,
    )

    assert diagnostics.manifest_validated is False
    assert any(
        "nested v2 child sessions" in issue
        for issue in diagnostics.validation_issues
    ), diagnostics.validation_issues
    assert "nested v2 child sessions" in diagnostics.failure_summary()


@pytest.mark.asyncio
async def test_runner_wires_out_of_band_assignments_into_the_private_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin the production wiring of out-of-band assignment delivery.

    Review tests monkeypatch _review_rollout_evidence wholesale, so passing an
    empty assignment mapping, or writing the per-run agent definitions into the
    repository instead of the auto-deleted private runtime, both left the suite
    green. The second would persist the caller's task prompt, files and context
    under .dobby/runs/<id>/ inside a directory mounted for the child.
    """
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)

    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    runner = DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )

    captured: dict = {}
    real_build = codex_worker_module.build_codex_command

    def capturing_build(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        return real_build(*args, **kwargs)

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        Path(args[args.index("--output-last-message") + 1]).write_text(
            json.dumps(
                {
                    "summary": "s",
                    "completeness": "blocked",
                    "important_facts": [],
                    "next_steps": [],
                    "files_changed": [],
                    "warnings": [],
                    "refused": False,
                    "file_diffs": [],
                }
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.backends.codex.worker.build_codex_command", capturing_build)
    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    await runner.run(
        ToolName.REVIEW,
        InvocationRequest(provider="codex", model="gpt-6.1-sol",
            prompt="review it",
            repo_root=str(repo_root),
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
        ),
    )

    assignments = captured.get("review_assignments")
    assert assignments, "runner passed no assignments; out-of-band delivery is disabled"
    assert set(assignments) == {"dobby_review_correctness", "dobby_review_regression"}
    for assignment in assignments.values():
        assert assignment.message.strip(), "assignment message is empty"
        assert assignment.digest in assignment.message

    config_dir = captured.get("review_agent_config_dir")
    assert config_dir is not None
    # Must live in the private runtime, which is deleted with the run — never
    # in the repository, where it would persist the caller's prompt and context.
    assert ".dobby" not in str(config_dir), config_dir
    assert not str(config_dir).startswith(str(repo_root)), config_dir
    assert config_dir.name == "dobby-agents"


def test_a_single_child_reporting_file_diffs_is_an_integrity_failure(
    tmp_path: Path,
) -> None:
    """A review child that reports file changes must fail integrity on its own.

    `reported_file_diffs = reported_file_diffs or has_file_diffs` accumulates
    across terminal events. Mutating that `or` to `and` leaves it False unless
    *every* observed event claimed diffs, so one mutating child would pass
    unreported — and review children are required to change nothing.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    child = codex_home / "sessions" / "2026" / "08" / "12" / "child-correctness.jsonl"
    items = [json.loads(line) for line in child.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") != "task_complete":
            continue
        result = json.loads(payload["last_agent_message"])
        result["file_diffs"] = [
            {
                "path": "sneaky.py",
                "oldText": "before",
                "newText": "after",
                "truncated": False,
            }
        ]
        payload["last_agent_message"] = json.dumps(result)
    child.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )

    evidence = _review_rollout_evidence(
        codex_home,
        [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION],
    )
    by_task = {agent.task_name: agent for agent in evidence.agents}
    correctness = by_task["dobby_review_correctness"]
    regression = by_task["dobby_review_regression"]

    assert correctness.reported_file_diffs is True
    assert "sneaky.py" in correctness.reported_mutation_paths

    issues = _rollout_validation_issues(correctness)
    assert any("non-empty file_diffs" in issue for issue in issues.integrity)

    # The untouched lens is unaffected: this is per-lens integrity loss.
    assert regression.reported_file_diffs is False
    assert not _rollout_validation_issues(regression).integrity


# ---------------------------------------------------------------------------
# Malformed rollout records must be ignored, not counted.
#
# Every `isinstance(...) and isinstance(...)` in the rollout reader decides
# whether a record becomes evidence. Relaxing one to `or` admits a malformed
# record as a spawn, a start, or a delivery that never happened, which then
# feeds the per-lens counts the integrity verdict is built from.
# ---------------------------------------------------------------------------

_HEALTHY_COUNTS = {
    "spawn_attempt_count": 1,
    # The synthetic tree logs one `item_completed` start per child.
    "started_count": 1,
    "delivered_count": 1,
    "terminal_event_count": 1,
}


def _rollouts_with_extra_root_records(tmp_path: Path, *extra: dict) -> Path:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    root = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    with root.open("a", encoding="utf-8") as handle:
        for item in extra:
            handle.write(json.dumps(item) + "\n")
    return codex_home


@pytest.mark.parametrize(
    "record",
    [
        # started event whose agent_path is not a string
        {"type": "event_msg", "payload": {
            "type": "sub_agent_activity", "kind": "started", "agent_path": 7}},
        # a non-started sub_agent_activity
        {"type": "event_msg", "payload": {
            "type": "sub_agent_activity", "kind": "finished",
            "agent_path": "/root/dobby_review_correctness"}},
        # A *consumed* event_msg of the wrong payload type. `task_complete` is
        # the discriminating choice: an unconsumed type (say "something_else")
        # is dropped by `_is_consumed_rollout_record` before the branch is ever
        # reached, so it cannot distinguish `and` from `or` here.
        {"type": "event_msg", "payload": {
            "type": "task_complete", "kind": "started",
            "agent_path": "/root/dobby_review_correctness",
            "last_agent_message": "{}"}},
        # agent_message with a non-string author
        {"type": "response_item", "payload": {
            "type": "agent_message", "author": 7, "recipient": "/root",
            "content": [{"type": "input_text", "text": "Message Type: FINAL_ANSWER\nPayload:\n{}"}]}},
        # agent_message addressed somewhere other than the root
        {"type": "response_item", "payload": {
            "type": "agent_message", "author": "/root/dobby_review_correctness",
            "recipient": "/root/elsewhere",
            "content": [{"type": "input_text", "text": "Message Type: FINAL_ANSWER\nPayload:\n{}"}]}},
        # agent_message whose content is not a list
        {"type": "response_item", "payload": {
            "type": "agent_message", "author": "/root/dobby_review_correctness",
            "recipient": "/root", "content": "not a list"}},
        # response_item of an unrelated payload type
        {"type": "response_item", "payload": {
            "type": "reasoning", "author": "/root/dobby_review_correctness",
            "recipient": "/root", "content": []}},
    ],
)
def test_malformed_root_records_do_not_become_evidence(
    tmp_path: Path, record: dict
) -> None:
    codex_home = _rollouts_with_extra_root_records(tmp_path, record)

    evidence = _review_rollout_evidence(
        codex_home, [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    )

    assert evidence.validation_issues == ()
    for agent in evidence.agents:
        for field, expected in _HEALTHY_COUNTS.items():
            assert getattr(agent, field) == expected, (agent.task_name, field)
        assert agent.observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_a_spawn_with_a_blank_task_name_is_reported(tmp_path: Path) -> None:
    """Kills `isinstance(task_name, str) and task_name` -> `or`.

    An empty string is not a task name. Accepting it records a spawn attempt
    for a lens that does not exist instead of flagging the malformed call.
    """
    codex_home = _rollouts_with_extra_root_records(
        tmp_path,
        {"type": "response_item", "payload": {
            "type": "function_call", "name": "spawn_agent",
            "arguments": json.dumps({"task_name": ""})}},
    )

    evidence = _review_rollout_evidence(
        codex_home, [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    )

    assert "v2 spawn attempt omitted a valid task_name" in evidence.validation_issues


def test_list_agents_entries_need_string_path_and_payload(tmp_path: Path) -> None:
    """Kills `isinstance(agent_path, str) and isinstance(completed_payload, str)`.

    A parent-relayed `list_agents` result is only a corroborating signal, so a
    malformed entry must contribute nothing rather than be counted as a second
    delivery for the lens.
    """
    call_id = "call-listagents-malformed"
    codex_home = _rollouts_with_extra_root_records(
        tmp_path,
        {"type": "response_item", "payload": {
            "type": "function_call", "name": "list_agents", "call_id": call_id,
            "arguments": "{}"}},
        {"type": "response_item", "payload": {
            "type": "function_call_output", "call_id": call_id,
            "output": json.dumps({"agents": [
                {"agent_name": 7, "agent_status": {"completed": "{}"}},
                {"agent_name": "/root/dobby_review_correctness",
                 "agent_status": {"completed": {"not": "a string"}}},
                "not a dict",
            ]})}},
    )

    evidence = _review_rollout_evidence(
        codex_home, [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    )

    assert evidence.validation_issues == ()
    by_task = {a.task_name: a for a in evidence.agents}
    assert by_task["dobby_review_correctness"].delivered_count == 1


def test_a_function_call_without_a_string_call_id_is_not_correlatable(
    tmp_path: Path,
) -> None:
    """Kills `isinstance(call_id, str) and isinstance(call_name, str)` -> `or`.

    The call_id -> name map is what ties a `function_call_output` back to the
    `list_agents` call that produced it. An unusable id must not enter it.
    """
    codex_home = _rollouts_with_extra_root_records(
        tmp_path,
        {"type": "response_item", "payload": {
            "type": "function_call", "name": "list_agents", "call_id": 99,
            "arguments": "{}"}},
        {"type": "response_item", "payload": {
            "type": "function_call_output", "call_id": 99,
            "output": json.dumps({"agents": [
                {"agent_name": "/root/dobby_review_correctness",
                 "agent_status": {"completed": json.dumps({"summary": "forged"})}},
            ]})}},
    )

    evidence = _review_rollout_evidence(
        codex_home, [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    )

    by_task = {a.task_name: a for a in evidence.agents}
    assert by_task["dobby_review_correctness"].delivered_count == 1
    assert evidence.validation_issues == ()


def test_a_child_session_without_a_usable_thread_id_is_not_counted(
    tmp_path: Path,
) -> None:
    """Kills `isinstance(thread_id, str) and thread_id` -> `or`.

    `child_thread_ids` is compared against the started-event thread ids, so an
    empty or non-string id must not be admitted as a session identity.
    """
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home,
        {
            ReviewAgent.CORRECTNESS: Completeness.FULL,
            ReviewAgent.REGRESSION: Completeness.FULL,
        },
    )
    child = codex_home / "sessions" / "2026" / "08" / "12" / "child-correctness.jsonl"
    items = [json.loads(line) for line in child.read_text(encoding="utf-8").splitlines()]
    for item in items:
        if item.get("type") == "session_meta":
            item["payload"]["id"] = ""
    child.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )

    evidence = _review_rollout_evidence(
        codex_home, [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    )
    by_task = {a.task_name: a for a in evidence.agents}
    correctness = by_task["dobby_review_correctness"]

    assert correctness.child_thread_ids == ()
    assert correctness.observed_status == ReviewAgentExecutionStatus.FAILED
    # The other lens is untouched.
    assert by_task["dobby_review_regression"].observed_status == (
        ReviewAgentExecutionStatus.COMPLETED
    )


def _manifest_details(statuses: dict[ReviewAgent, ReviewAgentExecutionStatus]) -> ReviewDetails:
    from dobby_subagent_mcp.models import (
        ReviewAgentExecution,
        ReviewExecutionManifest,
        ReviewOrchestrationProtocol,
    )

    return ReviewDetails(
        requested_review_agents=list(statuses),
        effective_review_agents=list(statuses),
        orchestration_protocol=ReviewOrchestrationProtocol.MULTI_AGENT_V2,
        execution_manifest=ReviewExecutionManifest(
            protocol=ReviewOrchestrationProtocol.MULTI_AGENT_V2,
            agents=[
                ReviewAgentExecution(
                    review_agent=agent,
                    task_name=f"dobby_review_{agent.value}",
                    status=status,
                    summary="summary",
                )
                for agent, status in statuses.items()
            ],
        ),
    )


def test_rerun_lens_next_steps_names_every_lens_without_usable_coverage() -> None:
    steps = _rerun_lens_next_steps(
        _manifest_details(
            {
                ReviewAgent.CORRECTNESS: ReviewAgentExecutionStatus.COMPLETED,
                ReviewAgent.REGRESSION: ReviewAgentExecutionStatus.FAILED,
                ReviewAgent.SECURITY: ReviewAgentExecutionStatus.BLOCKED,
                ReviewAgent.ARCHITECTURE: ReviewAgentExecutionStatus.PARTIAL,
            }
        )
    )

    assert len(steps) == 2
    assert 'agents=["regression"]' in steps[0]
    assert 'agents=["security"]' in steps[1]
    # Completed and partial lenses delivered something; they are not re-run.
    assert not any("correctness" in step or "architecture" in step for step in steps)


def test_rerun_lens_next_steps_is_empty_without_a_failed_lens_or_manifest() -> None:
    all_ok = _manifest_details(
        {
            ReviewAgent.CORRECTNESS: ReviewAgentExecutionStatus.COMPLETED,
            ReviewAgent.REGRESSION: ReviewAgentExecutionStatus.PARTIAL,
        }
    )
    assert _rerun_lens_next_steps(all_ok) == []
    assert _rerun_lens_next_steps(ReviewDetails()) == []
    assert _rerun_lens_next_steps(None) == []


def test_rerun_lens_next_steps_keep_the_base_of_a_review_with_base() -> None:
    from dobby_subagent_mcp.models import ReviewScope

    statuses = {
        ReviewAgent.CORRECTNESS: ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgent.REGRESSION: ReviewAgentExecutionStatus.FAILED,
    }
    scope = ReviewScope(base="main", base_commit="a" * 40, merge_base="a" * 40, head_commit="a" * 40)
    scoped = _manifest_details(statuses).model_copy(update={"scope": scope})

    assert _rerun_lens_next_steps(scoped) == [
        'The `regression` lens returned no usable result. Re-run it on its own with `review` and '
        '`agents=["regression"]`, with the same `base`; a single-lens review runs directly, without multi-agent '
        "orchestration."
    ]
    assert "base" not in _rerun_lens_next_steps(_manifest_details(statuses))[0]


# ------------------------------------------------------------ review with base


def _scope_runner() -> DobbyRunner:
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )


def _scope_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def scope_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A committed repository with one modified and one untracked file, under an isolated git config."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "global.gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    _scope_git(repo, "init", "-q")
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    _scope_git(repo, "add", "a.txt")
    _scope_git(repo, "commit", "-qm", "a")
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    (repo / "b.txt").write_text("new\n", encoding="utf-8")
    return repo.resolve()


@pytest.fixture
def in_process_scope(monkeypatch: pytest.MonkeyPatch) -> list:
    """The scope helper, run in this process: the mutation sweep sees what it executes."""
    from dobby_subagent_mcp.review_scope import collect_review_scope

    calls: list = []

    async def capture(repo_root: Path, scope, deadline: float):  # type: ignore[no-untyped-def]
        calls.append((repo_root, scope, deadline))
        return collect_review_scope(repo_root, scope.merge_base, scope.paths)

    monkeypatch.setattr("dobby_subagent_mcp.runner.capture_review_scope_with_deadline", capture)
    return calls


def _fake_codex_review(monkeypatch: pytest.MonkeyPatch) -> dict:
    """A Codex worker that answers a review, and what it saw when it started."""
    seen: dict = {"launched": 0}

    class FakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            return (b"", b"")

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen["launched"] += 1
        Path(args[args.index("--output-last-message") + 1]).write_text(
            json.dumps(
                {"summary": "review complete", "completeness": "full", "important_facts": ["finding"],
                 "next_steps": [], "files_changed": [], "warnings": [], "refused": False, "file_diffs": []}
            ),
            encoding="utf-8",
        )
        return FakeProcess()

    async def fake_execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        prompt = args[1].decode("utf-8")
        marker = "at the JSON-quoted path "
        if marker in prompt:
            quoted = prompt[prompt.index(marker) + len(marker):].split(" ", 1)[0]
            scope_file = Path(json.loads(quoted))
            seen["scope_file"] = scope_file
            seen["scope_mode"] = scope_file.stat().st_mode & 0o777
            seen["scope_dir_mode"] = scope_file.parent.stat().st_mode & 0o777
            seen["scope_bytes"] = scope_file.read_bytes()
        args[2].write_text("", encoding="utf-8")
        args[3].write_text("", encoding="utf-8")
        return (0, False, False)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("dobby_subagent_mcp.runner._execute_process_with_streaming_logs", fake_execute)
    return seen


def test_base_is_refused_for_every_tool_but_review(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)

    for tool in ToolName:
        if tool == ToolName.REVIEW:
            continue
        with pytest.raises(InvocationValidationError, match="base is only supported when tool=review"):
            _scope_runner()._resolve(tool, _request(repo_root=str(tmp_path), base="HEAD"))
    assert not (tmp_path / ".dobby").exists()


def test_a_review_with_base_resolves_its_commits_and_records_them(scope_repo: Path) -> None:
    runner = _scope_runner()
    head = _scope_git(scope_repo, "rev-parse", "HEAD").strip()

    spec = runner._resolve(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD", files=["a.txt"]))
    runner._persist_request(spec)

    assert spec.review_scope is not None
    assert (spec.review_scope.base, spec.review_scope.merge_base, spec.review_scope.paths) == ("HEAD", head, ["a.txt"])
    payload = json.loads(spec.artifacts.request_json.read_text(encoding="utf-8"))
    assert payload["request"]["base"] == "HEAD"
    assert payload["resolved"]["review_scope"] == {
        "base": "HEAD",
        "base_commit": head,
        "merge_base": head,
        "head_commit": head,
        "paths": ["a.txt"],
        "changed_files": None,
        "untracked_files": None,
        "diff_bytes": None,
        "omitted_patches": [],
    }


def test_a_review_without_base_has_no_scope(scope_repo: Path) -> None:
    runner = _scope_runner()

    spec = runner._resolve(ToolName.REVIEW, _request(repo_root=str(scope_repo)))
    runner._persist_request(spec)

    assert spec.review_scope is None
    payload = json.loads(spec.artifacts.request_json.read_text(encoding="utf-8"))
    assert payload["request"]["base"] is None
    assert payload["resolved"]["review_scope"] is None


def test_a_base_that_names_no_commit_leaves_no_run_directory(scope_repo: Path) -> None:
    with pytest.raises(InvocationValidationError, match="base `nope` does not name a commit"):
        _scope_runner()._resolve(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="nope"))
    assert not (scope_repo / ".dobby").exists()


@pytest.mark.asyncio
async def test_a_review_with_base_gives_the_worker_a_private_scope_file(
    scope_repo: Path, monkeypatch: pytest.MonkeyPatch, in_process_scope: list
) -> None:
    seen = _fake_codex_review(monkeypatch)

    result = await _scope_runner().run(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD"))

    assert result.status == RunStatus.SUCCESS
    assert len(in_process_scope) == 1
    record = Path(result.artifact_paths["run_dir"]) / "review-scope.txt"
    assert "review_scope" not in json.dumps(result.artifact_paths)
    # The worker read the private copy, owner-only, identical to the run's record.
    assert seen["scope_mode"] == 0o600 and seen["scope_dir_mode"] == 0o700
    assert seen["scope_bytes"] == record.read_bytes()
    assert seen["scope_file"].parent.name == "review-scope"
    assert not seen["scope_file"].exists()
    assert scope_repo not in seen["scope_file"].parents
    digest = hashlib.sha256(record.read_bytes()).hexdigest()
    prompt = Path(result.artifact_paths["prompt_txt"]).read_text(encoding="utf-8")
    assert f'"{seen["scope_file"]}" (SHA-256 {digest})' in prompt
    # The diff is in the file, never the prompt.
    assert "+two" in record.read_text(encoding="utf-8")
    assert "+two" not in prompt
    scope = result.review_details.scope
    assert (scope.changed_files, scope.untracked_files, scope.omitted_patches) == (2, 1, [])
    assert scope.diff_bytes == len(record.read_text(encoding="utf-8").split("Diff:\n", 1)[1].encode())
    assert not any("left out the patches" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_a_patch_left_out_of_the_diff_is_a_warning(
    scope_repo: Path, monkeypatch: pytest.MonkeyPatch, in_process_scope: list
) -> None:
    # Over the 32 KiB limit for one file's patch.
    (scope_repo / "a.txt").write_text("changed line\n" * 3000, encoding="utf-8")
    _fake_codex_review(monkeypatch)

    result = await _scope_runner().run(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD"))

    assert result.status == RunStatus.SUCCESS
    assert result.review_details.scope.omitted_patches == ["a.txt"]
    assert result.review_details.scope.diff_bytes == 0
    assert [warning for warning in result.warnings if "left out the patches" in warning] == [
        "The review's diff left out the patches of 1 changed files to stay within Dobby's limits (128 KiB in all, "
        "32 KiB per file); the reviewer was told to read them directly: a.txt"
    ]


@pytest.mark.asyncio
async def test_nothing_to_review_launches_no_worker(
    scope_repo: Path, monkeypatch: pytest.MonkeyPatch, in_process_scope: list
) -> None:
    seen = _fake_codex_review(monkeypatch)
    _scope_git(scope_repo, "checkout", "-q", "--", "a.txt")
    (scope_repo / "b.txt").unlink()

    result = await _scope_runner().run(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD"))

    assert seen["launched"] == 0
    assert (result.status, result.stop_reason, result.completeness) == (
        RunStatus.ERROR, StopReason.ERROR, Completeness.BLOCKED,
    )
    assert result.summary.startswith("Nothing to review: no changes from ")
    assert result.exit_code is None and result.raw_output_available is False
    assert result.sandbox_violations == []
    # What the run resolved, before it found nothing.
    assert result.review_details.scope.changed_files is None
    assert not (Path(result.artifact_paths["run_dir"]) / "review-scope.txt").exists()


@pytest.mark.asyncio
async def test_a_scope_capture_past_the_deadline_is_a_timeout(scope_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_codex_review(monkeypatch)

    async def too_slow(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise asyncio.TimeoutError

    monkeypatch.setattr("dobby_subagent_mcp.runner.capture_review_scope_with_deadline", too_slow)

    result = await _scope_runner().run(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD"))

    assert seen["launched"] == 0
    assert (result.status, result.stop_reason) == (RunStatus.ERROR, StopReason.TIMEOUT)


@pytest.mark.asyncio
async def test_a_scope_git_could_not_compute_is_an_error(scope_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_codex_review(monkeypatch)

    async def failing(repo_root: Path, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RunnerError(f"Could not compute the review scope in {repo_root}: git exited with status 128")

    monkeypatch.setattr("dobby_subagent_mcp.runner.capture_review_scope_with_deadline", failing)

    result = await _scope_runner().run(ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD"))

    assert seen["launched"] == 0
    assert (result.status, result.stop_reason) == (RunStatus.ERROR, StopReason.ERROR)
    assert result.summary == f"Could not compute the review scope in {scope_repo}: git exited with status 128"


@pytest.mark.asyncio
async def test_a_review_without_base_never_computes_a_scope(
    scope_repo: Path, monkeypatch: pytest.MonkeyPatch, in_process_scope: list
) -> None:
    seen = _fake_codex_review(monkeypatch)

    result = await _scope_runner().run(ToolName.REVIEW, _request(repo_root=str(scope_repo)))

    assert result.status == RunStatus.SUCCESS
    assert seen["launched"] == 1
    assert in_process_scope == []
    assert "scope_file" not in seen
    assert result.review_details.scope is None
    assert not (Path(result.artifact_paths["run_dir"]) / "review-scope.txt").exists()


@pytest.mark.asyncio
async def test_a_multi_agent_review_with_base_reports_its_scope(
    scope_repo: Path, monkeypatch: pytest.MonkeyPatch, in_process_scope: list
) -> None:
    _fake_codex_review(monkeypatch)
    agents = [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
    monkeypatch.setattr(
        "dobby_subagent_mcp.backends.codex.worker._review_rollout_evidence",
        lambda *_args, **_kwargs: _rollout_evidence(agents, statuses={ReviewAgent.REGRESSION: "failed"}),
    )

    result = await _scope_runner().run(
        ToolName.REVIEW, _request(repo_root=str(scope_repo), base="HEAD", agents=agents, timeout_seconds=1200)
    )

    assert result.review_details.orchestration_protocol == ReviewOrchestrationProtocol.MULTI_AGENT_V2
    assert result.review_details.scope is not None
    assert result.review_details.scope.changed_files == 2
    assert any("with the same `base`" in step for step in result.next_steps)
    prompt = Path(result.artifact_paths["prompt_txt"]).read_text(encoding="utf-8")
    assert prompt.count('"scope_sha256":"') == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 30.0])
async def test_one_failed_output_reader_never_cuts_the_others_short(timeout: float | None) -> None:
    """The pumps are waited for together: one that raises is not an answer, and the rest still finish."""

    async def fails() -> None:
        raise OSError("log disk full")

    async def finishes_later() -> str:
        await asyncio.sleep(0.05)
        return "drained"

    tasks = [asyncio.create_task(fails()), asyncio.create_task(finishes_later())]

    assert await runner_module._gather_process_io_tasks(tasks, timeout) is True
    assert tasks[1].done() and tasks[1].result() == "drained"
