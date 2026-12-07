"""A Codex multi-agent review's manifest comes from its rollouts, not from the parent.

The parent once had to emit a ``review_execution`` manifest that Dobby
cross-checked against the rollouts, so a parent that miscounted integrity-
failed a lens whose child had delivered. Dobby now derives the manifest from
the verified evidence, as it does for agy, and the worker result contract has
no manifest field at all.
"""

from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from dobby_subagent_mcp.backends.base import RunExit
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.backends.codex.rollouts import (
    ReviewRolloutAgentEvidence,
    ReviewRolloutEvidence,
    _review_execution_diagnostics,
    _verified_review_worker_result_from_rollouts,
)
from dobby_subagent_mcp.backends.codex.worker import CodexWorker
from dobby_subagent_mcp.finalize import finalize_run
from dobby_subagent_mcp.logging_utils import LOGGER_NAME
from dobby_subagent_mcp.models import (
    Completeness,
    InvocationRequest,
    Provider,
    RepoSnapshot,
    ResolvedInvocation,
    ReviewAgent,
    ReviewAgentExecutionStatus,
    ReviewExecutionEvidence,
    ReviewOrchestrationProtocol,
    RunStatus,
    StopReason,
    ToolName,
    WorkerResult,
)
from dobby_subagent_mcp.paths import create_run_artifacts
from dobby_subagent_mcp.result_contract import _strict_worker_result
from test_codex_v2_compatibility import (
    CAPTURED_CHILD_THREADS,
    CAPTURED_SUMMARIES,
    CORRECTNESS,
    REGRESSION,
    _captured_evidence,
    _captured_home,
    _correctness_started_without_a_session,
    _edit_session,
    _spawn_call,
    _started_item,
)
from test_runner_schema import (
    _fixture_spawn_messages,
    _review_rollout_evidence,
    _rollout_evidence,
    _write_review_rollouts,
)


AGENTS = [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
BOTH_FULL = {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL}
SCHEMA = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets" / "schemas" / "worker-output.schema.json"


def _payload(**extra: object) -> str:
    return json.dumps(
        {
            "summary": "s",
            "completeness": "full",
            "important_facts": [],
            "next_steps": [],
            "files_changed": [],
            "warnings": [],
            "refused": False,
            "file_diffs": [],
            **extra,
        }
    )


def test_the_worker_contract_has_no_review_manifest() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))

    assert "review_execution" not in schema["properties"]
    assert "review_execution" not in schema["required"]
    assert "review_execution" not in WorkerResult.model_fields
    assert _strict_worker_result(_payload()) is not None
    # The contract is exact: the retired field is now an unknown key.
    assert _strict_worker_result(_payload(review_execution=None)) is None


def test_the_manifest_is_built_from_what_the_rollouts_prove(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.PARTIAL})
    evidence = _review_rollout_evidence(codex_home, AGENTS)

    diagnostics = _review_execution_diagnostics(AGENTS, evidence)

    assert diagnostics.manifest is not None
    assert diagnostics.manifest.protocol == ReviewOrchestrationProtocol.MULTI_AGENT_V2
    assert [(entry.review_agent, entry.task_name, entry.status, entry.summary) for entry in diagnostics.manifest.agents] == [
        (ReviewAgent.CORRECTNESS, "dobby_review_correctness", ReviewAgentExecutionStatus.COMPLETED, "correctness child result"),
        (ReviewAgent.REGRESSION, "dobby_review_regression", ReviewAgentExecutionStatus.PARTIAL, "regression child result"),
    ]
    assert diagnostics.execution_evidence == ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS
    assert diagnostics.manifest_validated is True
    assert (diagnostics.completed_count, diagnostics.partial_count, diagnostics.blocked_count, diagnostics.failed_count) == (1, 1, 0, 0)
    assert diagnostics.all_completed is False


def test_a_lens_failing_integrity_is_failed_in_the_derived_manifest(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL})
    evidence = _review_rollout_evidence(codex_home, AGENTS)
    tainted = replace(
        evidence,
        agents=tuple(
            replace(agent, spawn_attempt_count=2) if agent.task_name == "dobby_review_regression" else agent
            for agent in evidence.agents
        ),
    )

    diagnostics = _review_execution_diagnostics(AGENTS, tainted)

    assert [entry.status for entry in diagnostics.manifest.agents] == [
        ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgentExecutionStatus.FAILED,
    ]
    assert diagnostics.manifest.agents[1].summary == "No usable delivered child result was recorded in Codex session rollouts."
    assert "dobby_review_regression has 2 rollout spawn attempts; expected 1" in diagnostics.validation_issues
    assert diagnostics.manifest_validated is False
    assert (diagnostics.completed_count, diagnostics.failed_count) == (1, 1)
    # The lens that passed keeps its verified findings.
    assert "[correctness] correctness finding" in _verified_review_worker_result_from_rollouts(tainted).important_facts


def test_a_global_evidence_failure_has_no_manifest(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL})
    evidence = replace(_review_rollout_evidence(codex_home, AGENTS), validation_issues=("unexpected or nested v2 child sessions: /root/x",))

    diagnostics = _review_execution_diagnostics(AGENTS, evidence)

    assert diagnostics.manifest is None
    assert diagnostics.validation_issues == ("unexpected or nested v2 child sessions: /root/x",)
    assert diagnostics.manifest_validated is False
    assert (diagnostics.completed_count, diagnostics.partial_count, diagnostics.blocked_count, diagnostics.failed_count) == (0, 0, 0, 0)
    assert diagnostics.execution_evidence == ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS


@pytest.mark.parametrize("collected, evidence_source", [(True, ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS), (False, None)])
def test_uncollected_evidence_names_no_evidence_source(tmp_path: Path, collected: bool, evidence_source) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL})
    evidence = replace(
        _review_rollout_evidence(codex_home, AGENTS),
        collected=collected,
        validation_issues=() if collected else ("Codex session rollout evidence is unavailable",),
    )

    assert _review_execution_diagnostics(AGENTS, evidence).execution_evidence == evidence_source


@pytest.mark.asyncio
async def test_a_global_evidence_failure_is_logged_before_its_rollouts_are_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The parent's own answer never survives a broken evidence chain, and the
    cause is logged: the rollouts that prove it go with the private runtime."""
    issue = "unexpected or nested v2 child sessions: /root/dobby_review_security"
    evidence = replace(_rollout_evidence(AGENTS), validation_issues=(issue,))
    monkeypatch.setattr(codex_worker_module, "_review_rollout_evidence", lambda *_args, **_kwargs: evidence)
    artifacts = create_run_artifacts(tmp_path)
    spec = ResolvedInvocation(
        tool=ToolName.REVIEW,
        request=InvocationRequest(repo_root=str(tmp_path), provider="codex", model="m", prompt="p", agents=AGENTS),
        requested_timeout_seconds=1200,
        requested_review_agents=AGENTS,
        repo_root=tmp_path,
        provider=Provider.CODEX,
        model="m",
        reasoning_effort="medium",
        artifacts=artifacts,
    )
    artifacts.last_message_txt.write_text(
        _payload(summary="parent prose", important_facts=["parent-authored finding"]), encoding="utf-8"
    )
    worker = CodexWorker("codex", tmp_path)
    dobby_logger = logging.getLogger(LOGGER_NAME)
    dobby_logger.addHandler(caplog.handler)
    try:
        outcome = await worker.read_outcome(
            spec,
            SimpleNamespace(codex_home=tmp_path / "codex-home"),
            SimpleNamespace(review_subagent_messages={}),
            RunExit(exit_code=0, timeout_hit=False, stall_hit=False, duration_ms=1),
            "",
            "",
        )
    finally:
        dobby_logger.removeHandler(caplog.handler)

    assert outcome.worker_result is not None
    assert outcome.worker_result.summary == "Multi-agent review evidence failed validation; no findings were returned."
    assert outcome.worker_result.important_facts == []
    assert outcome.review is not None and outcome.review.usable is False
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == [
        f"Review evidence chain failed globally for {artifacts.run_dir.name}: {issue}"
    ]


@pytest.mark.parametrize("thread_id", ["", 7])
def test_a_root_session_without_a_usable_thread_id_fails_the_evidence(tmp_path: Path, thread_id: object) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL}
    )
    root = next((codex_home / "sessions").rglob("root.jsonl"))
    items = [json.loads(line) for line in root.read_text(encoding="utf-8").splitlines()]
    items[0]["payload"]["id"] = thread_id
    root.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")

    evidence = _review_rollout_evidence(codex_home, AGENTS)

    assert "Codex root rollout omitted its thread id" in evidence.validation_issues
    assert _review_execution_diagnostics(AGENTS, evidence).manifest_validated is False


def test_rollout_lines_that_are_json_but_not_records_are_ignored(tmp_path: Path) -> None:
    """Valid JSON that is not an object carries no record, so it is skipped like any record Dobby does not read."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL}
    )
    clean = _review_rollout_evidence(codex_home, AGENTS)
    for rollout in (codex_home / "sessions").rglob("*.jsonl"):
        lines = rollout.read_text(encoding="utf-8").splitlines(keepends=True)
        rollout.write_text(lines[0] + '[]\n5\n"text"\nnull\n' + "".join(lines[1:]), encoding="utf-8")

    evidence = _review_rollout_evidence(codex_home, AGENTS)

    assert evidence == clean
    diagnostics = _review_execution_diagnostics(AGENTS, evidence)
    assert diagnostics.manifest_validated is True
    assert diagnostics.completed_count == 2


def test_a_child_in_the_retired_disabled_mode_fails_its_lens(tmp_path: Path) -> None:
    """codex-cli 0.147 ran v2 children with multi-agent mode ``disabled``;
    0.169 and later run them in ``v2``, so the old shape is no longer accepted."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL})
    child = next(path for path in (codex_home / "sessions").rglob("child-regression.jsonl"))
    lines = [json.loads(line) for line in child.read_text(encoding="utf-8").splitlines()]
    lines[0]["payload"]["multi_agent_version"] = "disabled"
    child.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")

    evidence = _review_rollout_evidence(codex_home, AGENTS)
    diagnostics = _review_execution_diagnostics(AGENTS, evidence)

    regression = evidence.by_task_name["dobby_review_regression"]
    assert regression.child_identity_valid is False
    assert regression.observed_status == ReviewAgentExecutionStatus.FAILED
    assert (
        "dobby_review_regression child multi-agent mode mismatch: expected verified v2; observed disabled"
        in diagnostics.validation_issues
    )
    assert diagnostics.completed_count == 1


@pytest.mark.parametrize(
    "root_copies, issue",
    [
        (0, "Codex session rollout evidence is unavailable"),
        (2, "Codex session rollout evidence has 2 root sessions; expected exactly 1"),
    ],
)
def test_evidence_without_exactly_one_root_session_says_which_way_it_failed(
    tmp_path: Path, root_copies: int, issue: str
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, BOTH_FULL)
    root = next((codex_home / "sessions").rglob("root.jsonl"))
    if root_copies == 0:
        root.unlink()
    else:
        shutil.copyfile(root, root.with_name("root-copy.jsonl"))

    evidence = _review_rollout_evidence(codex_home, AGENTS)

    assert evidence.collected is False
    assert evidence.validation_issues == (issue,)
    assert _review_execution_diagnostics(AGENTS, evidence).manifest is None


def test_every_unidentifiable_session_is_reported_separately(tmp_path: Path) -> None:
    """A session that is neither the root nor an identifiable child is named by
    its id when it has a usable one, otherwise by its own rollout file, so
    several such sessions never collapse into a single reported entry."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, BOTH_FULL)
    sessions = next((codex_home / "sessions").rglob("root.jsonl")).parent
    for rollout_name, session_id in (
        ("stray-a.jsonl", "stray-thread"),
        ("stray-b.jsonl", ""),
        ("stray-c.jsonl", ""),
        ("stray-d.jsonl", 7),
    ):
        meta = {"type": "session_meta", "payload": {"id": session_id, "source": {"subagent": {}}}}
        (sessions / rollout_name).write_text(json.dumps(meta) + "\n", encoding="utf-8")

    evidence = _review_rollout_evidence(codex_home, AGENTS)

    assert evidence.validation_issues == (
        "unexpected or nested v2 child sessions: <unidentified session in stray-b.jsonl>, "
        "<unidentified session in stray-c.jsonl>, <unidentified session in stray-d.jsonl>, "
        "<unidentified session stray-thread>",
    )
    assert _review_execution_diagnostics(AGENTS, evidence).manifest is None


def test_a_session_is_identified_by_its_session_meta_not_its_first_record(tmp_path: Path) -> None:
    """A turn context ahead of the session metadata is not the session's metadata."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, BOTH_FULL)
    root = next((codex_home / "sessions").rglob("root.jsonl"))
    session_meta, turn_context, *rest = root.read_text(encoding="utf-8").splitlines(keepends=True)
    assert json.loads(session_meta)["type"] == "session_meta"
    assert json.loads(turn_context)["type"] == "turn_context"
    root.write_text("".join([turn_context, session_meta, *rest]), encoding="utf-8")

    evidence = _review_rollout_evidence(codex_home, AGENTS)

    assert evidence.collected is True
    assert evidence.validation_issues == ()
    assert [agent.observed_status for agent in evidence.agents] == [ReviewAgentExecutionStatus.COMPLETED] * 2


def test_a_blocked_result_carries_only_the_warnings_of_children_that_did_not_fail() -> None:
    """With no usable child, a blocked child's warnings explain why; a failed child's words never reach the caller."""

    def agent(lens: ReviewAgent, warning: str, **issues: tuple[str, ...]) -> ReviewRolloutAgentEvidence:
        task_name = f"dobby_review_{lens.value}"
        return ReviewRolloutAgentEvidence(
            review_agent=lens.value,
            task_name=task_name,
            agent_role=task_name,
            spawn_attempt_count=1,
            started_count=1,
            child_thread_ids=(f"child-{lens.value}",),
            child_roles=(task_name,),
            delivered_count=1,
            child_result=WorkerResult(
                summary=f"{lens.value} could not review",
                completeness=Completeness.BLOCKED,
                important_facts=[],
                next_steps=[],
                files_changed=[],
                warnings=[warning],
            ),
            terminal_event_count=1,
            child_multi_agent_versions=("v2",),
            started_thread_ids=(f"child-{lens.value}",),
            spawn_output_task_names=(f"/root/{task_name}",),
            **issues,
        )

    blocked = agent(ReviewAgent.CORRECTNESS, "the diff was unavailable")
    failed = agent(ReviewAgent.REGRESSION, "words from a failed lens", spawn_contract_issues=("wrong agent_type",))
    assert blocked.observed_status == ReviewAgentExecutionStatus.BLOCKED
    assert failed.observed_status == ReviewAgentExecutionStatus.FAILED

    result = _verified_review_worker_result_from_rollouts(
        ReviewRolloutEvidence(collected=True, agents=(blocked, failed), validation_issues=())
    )

    assert result.summary == "Multi-agent review produced no independently verified usable child results."
    assert result.completeness == Completeness.BLOCKED
    assert result.warnings == ["the diff was unavailable"]


# ------------------------------------- parent collaboration after the spawns
#
# The parent is untrusted. codex-cli 0.171 gives it `send_message` and
# `followup_task`, which deliver parent-written content to a running child; a
# steered reviewer still returns one terminal result with a correct
# attestation, so the call itself is the evidence. These tests insert calls
# into the captured root rollout while the correctness child runs.


def _insert_root_call(items: list[dict], name: str, arguments: object, *, namespace: str | None = "collaboration") -> None:
    """Insert a root ``function_call`` shaped like 0.171's, after correctness's spawn output."""
    spawn = _spawn_call(items, CORRECTNESS)
    call = json.loads(json.dumps(spawn))
    call["payload"].update(name=name, arguments=arguments, call_id=f"call_injected_{name}", namespace=namespace)
    if namespace is None:
        del call["payload"]["namespace"]
    spawn_output = next(
        item
        for item in items
        if item["payload"].get("type") == "function_call_output"
        and item["payload"].get("call_id") == spawn["payload"]["call_id"]
    )
    items.insert(items.index(spawn_output) + 1, call)


def _message_arguments(items: list[dict], target: object) -> str:
    """``target`` plus an opaque message, as 0.171 persists both message calls."""
    message = json.loads(_spawn_call(items, CORRECTNESS)["payload"]["arguments"])["message"]
    return json.dumps({"target": target, "message": message})


@pytest.mark.parametrize(
    ("call", "target"),
    [
        ("send_message", CORRECTNESS),
        ("send_message", f"/root/{CORRECTNESS}"),
        ("followup_task", f"/root/{CORRECTNESS}"),
        ("followup_task", CAPTURED_CHILD_THREADS[CORRECTNESS]),
    ],
    ids=["send-relative-name", "send-canonical-name", "followup-canonical-name", "followup-agent-id"],
)
def test_a_parent_message_to_a_selected_lens_fails_only_that_lens(tmp_path: Path, call: str, target: str) -> None:
    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, lambda items: _insert_root_call(items, call, _message_arguments(items, target)))

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()  # attributable, so not a global failure
    correctness, regression = evidence.agents
    assert correctness.parent_message_calls == (call,)
    assert regression.parent_message_calls == ()
    # The steered child still attested its assignment and delivered once.
    assert correctness.attestation_issues == ()
    assert correctness.delivered_count == correctness.terminal_event_count == 1
    assert diagnostics.validation_issues == (f"{CORRECTNESS} received parent content after its spawn: {call}",)
    assert diagnostics.manifest_validated is False
    assert diagnostics.manifest is not None
    assert [(agent.status, agent.summary) for agent in diagnostics.manifest.agents] == [
        (ReviewAgentExecutionStatus.FAILED, "No usable delivered child result was recorded in Codex session rollouts."),
        (ReviewAgentExecutionStatus.COMPLETED, CAPTURED_SUMMARIES[REGRESSION]),
    ]
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.completeness == Completeness.PARTIAL
    assert result.summary == (
        "Multi-agent review returned independently verified findings from 1/2 delivered v2 child results."
    )


def test_a_parent_message_to_a_lens_known_only_by_its_session_fails_that_lens(tmp_path: Path) -> None:
    """With no start record, the child session's own thread id still names the lens."""

    def tamper(items: list[dict]) -> None:
        items.remove(_started_item(items, CORRECTNESS))
        _insert_root_call(items, "followup_task", _message_arguments(items, CAPTURED_CHILD_THREADS[CORRECTNESS]))

    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, tamper)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()
    assert evidence.agents[0].started_thread_ids == ()
    assert evidence.agents[0].parent_message_calls == ("followup_task",)
    assert diagnostics.validation_issues == (f"{CORRECTNESS} received parent content after its spawn: followup_task",)


def test_a_parent_message_to_a_lens_known_only_by_its_start_fails_that_lens(tmp_path: Path) -> None:
    """A child whose session was never written is still the lens its start record names."""
    codex_home = _captured_home(tmp_path)
    _correctness_started_without_a_session(codex_home, "missing", timed_out=False)
    _edit_session(
        codex_home,
        None,
        lambda items: _insert_root_call(
            items, "followup_task", _message_arguments(items, CAPTURED_CHILD_THREADS[CORRECTNESS])
        ),
    )

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()
    assert evidence.agents[0].child_thread_ids == ()
    assert evidence.agents[0].parent_message_calls == ("followup_task",)
    assert diagnostics.validation_issues == (f"{CORRECTNESS} received parent content after its spawn: followup_task",)
    assert [agent.status for agent in diagnostics.manifest.agents] == [
        ReviewAgentExecutionStatus.FAILED,
        ReviewAgentExecutionStatus.COMPLETED,
    ]


@pytest.mark.parametrize(
    ("call", "arguments", "issue"),
    [
        (
            "send_message",
            {"target": "/root/dobby_review_security"},
            "v2 parent messages named no selected review agent: send_message to /root/dobby_review_security",
        ),
        (
            "followup_task",
            {"target": "01a23fbb-0000-7000-8000-000000000000"},
            "v2 parent messages named no selected review agent: "
            "followup_task to 01a23fbb-0000-7000-8000-000000000000",
        ),
        ("send_message", {"target": "/root"}, "v2 parent messages named no selected review agent: send_message to /root"),
        ("send_message", "not-json", "v2 parent send_message named no parseable target"),
        ("send_message", {"message": "no target"}, "v2 parent send_message named no parseable target"),
        ("followup_task", {"target": 5}, "v2 parent followup_task named no parseable target"),
        ("followup_task", ["target", CORRECTNESS], "v2 parent followup_task named no parseable target"),
        ("followup_task", None, "v2 parent followup_task named no parseable target"),
        ("close_agent", {"target": CORRECTNESS}, "unexpected v2 parent collaboration calls: close_agent"),
    ],
    ids=[
        "unselected-lens",
        "unknown-agent-id",
        "root-itself",
        "malformed-json",
        "missing-target",
        "non-string-target",
        "non-object-arguments",
        "non-string-arguments",
        "unknown-collaboration-call",
    ],
)
def test_a_parent_collaboration_call_no_selected_lens_accounts_for_is_global(
    tmp_path: Path, call: str, arguments: object, issue: str
) -> None:
    def tamper(items: list[dict]) -> None:
        raw = arguments if arguments is None or isinstance(arguments, str) else json.dumps(arguments)
        _insert_root_call(items, call, raw)

    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, tamper)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == (issue,)
    assert diagnostics.manifest is None
    assert diagnostics.manifest_validated is False
    assert diagnostics.usable_count == 0
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.summary == "Multi-agent review evidence failed validation; no findings were returned."
    assert result.completeness == Completeness.BLOCKED


def test_the_parent_may_interrupt_a_lens_and_use_its_own_tools(tmp_path: Path) -> None:
    """review.md tells the parent to interrupt an overrunning lens; that call carries no content.

    Calls outside the collaboration namespace (codex's own `wait` on an exec
    cell, `sleep`) are not collaboration and stay unchecked.
    """

    def tamper(items: list[dict]) -> None:
        _insert_root_call(items, "interrupt_agent", json.dumps({"target": CORRECTNESS}))
        _insert_root_call(items, "wait", json.dumps({"cell_id": "1"}), namespace=None)
        _insert_root_call(items, "sleep", json.dumps({"duration_ms": 10}), namespace="clock")

    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, tamper)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()
    assert [agent.parent_message_calls for agent in evidence.agents] == [(), ()]
    assert diagnostics.manifest_validated is True
    assert diagnostics.all_completed is True


# ---------------------------------------------- a review with base


def _scoped_assignments() -> dict:
    from dobby_subagent_mcp.models import ReviewScope
    from dobby_subagent_mcp.prompts import PromptLoader, ReviewScopeDelivery

    prompts_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets" / "prompts"
    scope = ReviewScope(base="main", base_commit="b" * 40, merge_base="d" * 40, head_commit="e" * 40)
    return PromptLoader(prompts_root).review_subagent_assignments(
        request=InvocationRequest(
            repo_root="/repo", provider="codex", model="m", prompt="Inspect the change", agents=AGENTS, base="main"
        ),
        repo_root=Path("/repo"),
        sandbox_roots=[Path("/repo")],
        advisory_read_only_roots=[],
        fetchaller_available=False,
        ghidra_available=False,
        review_scope=ReviewScopeDelivery(scope, Path("/cache/task/review-scope/scope.txt"), "c" * 64),
    )


def test_a_review_with_base_validates_and_a_substituted_scope_fails_only_its_lens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import test_runner_schema
    from dobby_subagent_mcp.backends.codex.rollouts import _review_rollout_evidence as review_rollout_evidence
    from dobby_subagent_mcp.backends.codex.rollouts import _rollout_validation_issues

    assignments = _scoped_assignments()
    messages = {name: assignment.message for name, assignment in assignments.items()}
    # Each child attests the scoped assignment it was given.
    monkeypatch.setattr(
        test_runner_schema,
        "_fixture_assignment_digest",
        lambda agent: assignments[f"dobby_review_{agent.value}"].digest,
    )
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, BOTH_FULL)

    verified = _review_execution_diagnostics(AGENTS, review_rollout_evidence(codex_home, AGENTS, messages))
    assert verified.manifest_validated is True
    assert verified.all_completed is True

    # A parent that relays, in plain text, the assignment with another scope file's hash.
    root_rollout = codex_home / "sessions" / "2026" / "08" / "12" / "root.jsonl"
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("name") != "spawn_agent":
            continue
        arguments = json.loads(payload["arguments"])
        if arguments["task_name"] != "dobby_review_correctness":
            continue
        lines = messages["dobby_review_correctness"].splitlines()
        canonical = json.loads(lines[2].split(": ", 1)[1])
        canonical["review_scope"]["scope_sha256"] = "f" * 64
        lines[2] = "Canonical assignment JSON: " + json.dumps(canonical, separators=(",", ":"), sort_keys=True)
        arguments["message"] = "\n".join(lines)
        payload["arguments"] = json.dumps(arguments)
        payload["encrypted_function_args"] = []
    root_rollout.write_text("\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8")

    evidence = review_rollout_evidence(codex_home, AGENTS, messages)
    substituted = _review_execution_diagnostics(AGENTS, evidence)

    assert evidence.agents[0].spawn_contract_issues == (
        "dobby_review_correctness spawn message did not match its canonical assignment",
    )
    assert _rollout_validation_issues(evidence.agents[0]).integrity != []
    assert substituted.manifest_validated is False
    assert [entry.status for entry in substituted.manifest.agents] == [
        ReviewAgentExecutionStatus.FAILED,
        ReviewAgentExecutionStatus.COMPLETED,
    ]


# ---------------------------------------------- reading a finished review run


def _review_spec(tmp_path: Path) -> ResolvedInvocation:
    return ResolvedInvocation(
        tool=ToolName.REVIEW,
        request=InvocationRequest(repo_root=str(tmp_path), provider="codex", model="m", prompt="p", agents=AGENTS),
        requested_timeout_seconds=1200,
        requested_review_agents=AGENTS,
        repo_root=tmp_path,
        provider=Provider.CODEX,
        model="m",
        reasoning_effort="low",
        artifacts=create_run_artifacts(tmp_path),
    )


def _exit(exit_code: int | None, *, timeout: bool = False) -> RunExit:
    return RunExit(exit_code=exit_code, timeout_hit=timeout, stall_hit=False, duration_ms=1)


async def _read_review(spec: ResolvedInvocation, codex_home: Path, run: RunExit, *, parent_answered: bool = True):
    """Read a finished review as the runner does. The parent's own answer, when it wrote one, is prose only."""
    if parent_answered:
        spec.artifacts.last_message_txt.write_text(
            _payload(summary="parent prose", important_facts=["parent-authored finding"]), encoding="utf-8"
        )
    return await CodexWorker("codex", spec.repo_root).read_outcome(
        spec,
        SimpleNamespace(codex_home=codex_home),
        SimpleNamespace(review_subagent_messages=_fixture_spawn_messages(AGENTS)),
        run,
        "",
        "",
    )


async def _respond(spec: ResolvedInvocation, run: RunExit, outcome):
    snapshot = RepoSnapshot(head_commit="abc", dirty_files=[], path_fingerprints={})
    return await finalize_run(
        spec, run, outcome, write_guard="guard", baseline=snapshot, after=snapshot, baseline_dirty_contents={}
    )


def _duplicate_regression_spawn(evidence):
    return replace(
        evidence,
        agents=tuple(
            replace(agent, spawn_attempt_count=2) if agent.task_name == "dobby_review_regression" else agent
            for agent in evidence.agents
        ),
    )


@pytest.mark.asyncio
async def test_a_verified_review_with_a_delivered_lens_ends_its_turn_successfully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The result Dobby rebuilds is the reviewers' findings, never a refusal, even with one lens lost."""
    evidence = _rollout_evidence(AGENTS, statuses={ReviewAgent.REGRESSION: "failed"})
    monkeypatch.setattr(codex_worker_module, "_review_rollout_evidence", lambda *_args, **_kwargs: evidence)
    spec = _review_spec(tmp_path)
    run = _exit(0)

    outcome = await _read_review(spec, tmp_path / "codex-home", run)
    response = await _respond(spec, run, outcome)

    assert outcome.review is not None and outcome.review.usable is True
    assert response.status == RunStatus.SUCCESS
    assert response.stop_reason == StopReason.END_TURN
    assert response.completeness == Completeness.PARTIAL
    assert response.important_facts == ["[correctness] correctness independently verified finding"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "evidence, failure, facts",
    [
        pytest.param(
            _rollout_evidence(AGENTS, statuses={ReviewAgent.CORRECTNESS: "blocked", ReviewAgent.REGRESSION: "failed"}),
            "Review multi-agent v2 execution produced no usable child results: "
            "0/2 selected review agents returned usable output.",
            [],
            id="honest-manifest-nothing-usable",
        ),
        pytest.param(
            _duplicate_regression_spawn(_rollout_evidence(AGENTS)),
            "Review multi-agent v2 execution manifest is invalid: "
            "dobby_review_regression has 2 rollout spawn attempts; expected 1",
            ["[correctness] correctness independently verified finding"],
            id="one-lens-integrity-failure",
        ),
    ],
)
async def test_a_review_is_an_error_unless_its_manifest_holds_and_a_lens_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence, failure: str, facts: list[str]
) -> None:
    """Either condition alone is not enough.

    Lenses that all came back blocked or failed leave an honest manifest with
    nothing usable. An integrity failure in one lens invalidates the manifest
    even though the other lens delivered; that lens's verified findings are
    still returned alongside the error.
    """
    monkeypatch.setattr(codex_worker_module, "_review_rollout_evidence", lambda *_args, **_kwargs: evidence)
    spec = _review_spec(tmp_path)
    run = _exit(0)

    outcome = await _read_review(spec, tmp_path / "codex-home", run)
    response = await _respond(spec, run, outcome)

    assert outcome.review is not None and outcome.review.usable is False
    assert response.status == RunStatus.ERROR
    assert response.summary == failure
    assert response.important_facts == facts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "run, tolerated",
    [
        pytest.param(_exit(0), False, id="clean-exit"),
        pytest.param(_exit(1), True, id="failed-exit"),
        pytest.param(_exit(None, timeout=True), True, id="timed-out-before-reaping"),
    ],
)
async def test_a_truncated_rollout_tail_is_forgiven_only_when_the_run_ended_abnormally(
    tmp_path: Path, run: RunExit, tolerated: bool
) -> None:
    """A Codex that was killed or failed can leave its last rollout line half
    written; one that exited cleanly has no excuse, so the evidence fails."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, BOTH_FULL)
    root = next((codex_home / "sessions").rglob("root.jsonl"))
    with root.open("a", encoding="utf-8") as handle:
        handle.write('{"type":"event_msg","payload":{"type":"tok')
    spec = _review_spec(tmp_path)

    outcome = await _read_review(spec, codex_home, run)

    assert outcome.review is not None and outcome.worker_result is not None
    assert outcome.review.usable is tolerated
    if tolerated:
        assert outcome.worker_result.important_facts == ["[correctness] correctness finding", "[regression and patterns] regression finding"]
    else:
        assert "Codex rollout root.jsonl has invalid JSON on line" in (outcome.review.failure or "")
        assert outcome.worker_result.important_facts == []


@pytest.mark.asyncio
async def test_a_review_whose_parent_died_without_answering_says_its_findings_were_recovered(
    tmp_path: Path,
) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, BOTH_FULL)
    spec = _review_spec(tmp_path)
    run = _exit(1)

    outcome = await _read_review(spec, codex_home, run, parent_answered=False)
    response = await _respond(spec, run, outcome)

    assert outcome.recovered is True
    assert response.status == RunStatus.SUCCESS
    assert response.summary == (
        "Review parent did not return final JSON; recovered independently verified findings "
        "from 2/2 delivered v2 child results."
    )
    assert (
        "Review parent did not return final structured output; Dobby recovered independently "
        "delivered child results from Codex session rollouts."
    ) in response.warnings
    assert response.important_facts == ["[correctness] correctness finding", "[regression and patterns] regression finding"]
