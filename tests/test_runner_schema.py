import asyncio
import base64
from collections.abc import Sequence
from conftest import needs_enforced_permissions
from fake_process import StreamingFake
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
from pydantic import ValidationError

from dobby_subagent_mcp.models import (
    Completeness,
    DEFAULT_TIMEOUT_SECONDS,
    InvocationRequest,
    Provider,
    ReviewAgent,
    ReviewAgentExecutionStatus,
    StopReason,
    ToolName,
    ToolResponse,
    RunStatus,
    WorkerResult,
)
from dobby_subagent_mcp.paths import reverse_engineer_default_writable_roots
from dobby_subagent_mcp.review_agents import (
    REVIEW_AGENT_DEFINITIONS,
    review_agent_assets_root,
)
from dobby_subagent_mcp.backends.codex.rollouts import (
    _review_execution_diagnostics,
    _review_rollout_evidence as _raw_review_rollout_evidence,
    _rollout_validation_issues,
    ReviewRolloutAgentEvidence,
    ReviewRolloutEvidence,
    _verified_review_worker_result_from_rollouts,
)
from dobby_subagent_mcp.backends.codex.runtime import (
    _mirror_runtime_config_references,
)
from dobby_subagent_mcp.result_contract import _strict_child_worker_result
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from dobby_subagent_mcp.backends.base import RunExit
from dobby_subagent_mcp.backends.codex.worker import summary_hints
from dobby_subagent_mcp.finalize import (
    protected_paths_changed_error,
    with_runtime_cleanup_failure,
)
from dobby_subagent_mcp.ownership import cleanup_private_runtime
from dobby_subagent_mcp.repo_state import (
    _build_repo_snapshot,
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


def test_invalid_review_agents_get_targeted_error_message() -> None:
    with pytest.raises(ValidationError) as exc_info:
        InvocationRequest(repo_root="/repo", provider="codex", model="gpt-6.1-sol", prompt="review it", agents=["backend", "systems"])

    message = str(exc_info.value)

    assert "Unsupported review agents: backend, systems." in message
    assert "Supported agents: generalist, security, performance, architecture, correctness, ux, regression." in message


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


# ---------------------------------------------------------------------------
# Malformed rollout records must be ignored, not counted.
#
# Every `isinstance(...) and isinstance(...)` in the rollout reader decides
# whether a record becomes evidence. Relaxing one to `or` admits a malformed
# record as a spawn, a start, or a delivery that never happened, which then
# feeds the per-lens counts the integrity verdict is built from.
# ---------------------------------------------------------------------------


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
    """The scope helper, run in this process."""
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
