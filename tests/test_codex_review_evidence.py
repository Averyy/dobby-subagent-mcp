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
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from dobby_subagent_mcp.backends.base import RunExit
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.backends.codex.rollouts import (
    _review_execution_diagnostics,
    _verified_review_worker_result_from_rollouts,
)
from dobby_subagent_mcp.backends.codex.worker import CodexWorker
from dobby_subagent_mcp.finalize import finalize_run
from dobby_subagent_mcp.models import (
    Completeness,
    InvocationRequest,
    Provider,
    RepoSnapshot,
    ResolvedInvocation,
    ReviewAgent,
    ReviewAgentExecutionStatus,
    RunStatus,
    ToolName,
)
from dobby_subagent_mcp.paths import create_run_artifacts
from test_codex_v2_compatibility import (
    CORRECTNESS,
    _captured_evidence,
    _captured_home,
    _edit_session,
    _spawn_call,
)
from test_runner_schema import (
    _fixture_spawn_messages,
    _review_rollout_evidence,
    _rollout_evidence,
    _write_review_rollouts,
)


AGENTS = [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
BOTH_FULL = {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL}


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
