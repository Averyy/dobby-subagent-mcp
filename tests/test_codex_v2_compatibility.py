"""The rollout parser against the codex-cli 0.164+ multi-agent v2 shape.

Dobby requires codex-cli 0.169 or later, whose v2 children run in mode ``v2``.
A child is identified by its spawn output, and its start, logged as an
``item_completed`` SubAgentActivity item (or a ``sub_agent_activity`` event in
legacy-history threads), must name the child session. The synthetic writer in
``test_runner_schema`` produces the paginated shape, and the
sanitized real capture in ``fixtures/codex-0.171-v2-review`` pins it to what
codex-cli 0.171 actually writes.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from dobby_subagent_mcp.backends.codex import rollouts as rollouts_module
from dobby_subagent_mcp.backends.codex.rollouts import (
    _is_consumed_rollout_record,
    _looks_like_opaque_encrypted_message,
    _review_execution_diagnostics,
    _review_rollout_evidence,
    _verified_review_worker_result_from_rollouts,
)
from dobby_subagent_mcp.models import (
    Completeness,
    ReviewAgent,
    ReviewAgentExecutionStatus,
    ReviewExecutionEvidence,
)
from test_runner_schema import _review_rollout_evidence as synthetic_evidence
from test_runner_schema import _write_review_rollouts


AGENTS = [ReviewAgent.CORRECTNESS, ReviewAgent.REGRESSION]
_BOTH_FULL = {ReviewAgent.CORRECTNESS: Completeness.FULL, ReviewAgent.REGRESSION: Completeness.FULL}

CAPTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "codex-0.171-v2-review"
CORRECTNESS = "dobby_review_correctness"
REGRESSION = "dobby_review_regression"
CAPTURED_SUMMARIES = {
    CORRECTNESS: "No concrete correctness defects found in the version helper.",
    REGRESSION: (
        "No concrete regression found. The distribution name matches pyproject.toml "
        "and the documented package name."
    ),
}
CAPTURED_CHILD_THREADS = {
    CORRECTNESS: "01a23fbb-7a8e-7ec3-ab6c-b1e7d8e66af9",
    REGRESSION: "01a23fbb-bc63-7543-94c1-c390e3e90b25",
}
# Decoded spawn-message token sizes: 57 framing bytes plus 184 and 186 AES
# blocks. The correctness token is padded with `==`, the regression one needs
# no padding, so the capture covers both encodings.
CAPTURED_TOKEN_BYTES = {CORRECTNESS: 3001, REGRESSION: 3033}


def _captured_spawn_messages() -> dict[str, str]:
    return json.loads((CAPTURE_ROOT / "expected_spawn_messages.json").read_text(encoding="utf-8"))


def _captured_home(tmp_path: Path) -> Path:
    codex_home = tmp_path / "codex-home"
    shutil.copytree(CAPTURE_ROOT / "sessions", codex_home / "sessions")
    return codex_home


def _read_items(rollout: Path) -> list[dict]:
    return [json.loads(line) for line in rollout.read_text(encoding="utf-8").splitlines()]


def _write_items(rollout: Path, items: list[dict]) -> None:
    rollout.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")


def _session_path(codex_home: Path, agent_path: str | None) -> Path:
    """The rollout whose session is the root (``None``) or the child at ``agent_path``."""
    for rollout in sorted((codex_home / "sessions").rglob("*.jsonl")):
        meta = _read_items(rollout)[0]["payload"]
        source = meta.get("source")
        observed = (
            None
            if source == "exec"
            else source["subagent"]["thread_spawn"]["agent_path"]
        )
        if observed == agent_path:
            return rollout
    raise AssertionError(f"no captured session for {agent_path}")


def _edit_session(codex_home: Path, agent_path: str | None, edit: Callable[[list[dict]], None]) -> None:
    rollout = _session_path(codex_home, agent_path)
    items = _read_items(rollout)
    edit(items)
    _write_items(rollout, items)


def _spawn_call(items: list[dict], task_name: str) -> dict:
    return next(
        item
        for item in items
        if item["payload"].get("type") == "function_call"
        and item["payload"].get("name") == "spawn_agent"
        and json.loads(item["payload"]["arguments"])["task_name"] == task_name
    )


def _captured_evidence(codex_home: Path):
    evidence = _review_rollout_evidence(codex_home, AGENTS, _captured_spawn_messages())
    return evidence, _review_execution_diagnostics(AGENTS, evidence)


def test_captured_codex_0_171_review_verifies_end_to_end(tmp_path: Path) -> None:
    evidence, diagnostics = _captured_evidence(_captured_home(tmp_path))

    assert evidence.collected is True
    assert evidence.validation_issues == ()
    for agent in evidence.agents:
        assert agent.observed_status == ReviewAgentExecutionStatus.COMPLETED
        assert agent.spawn_attempt_count == 1
        assert agent.spawn_contract_issues == ()
        assert agent.attestation_issues == ()
        assert agent.child_roles == (agent.task_name,)
        assert agent.child_multi_agent_versions == ("v2",)
        # 0.171 logs each child start as an `item_completed` SubAgentActivity
        # item, and it must name the child session the spawn produced.
        assert agent.child_thread_ids == (CAPTURED_CHILD_THREADS[agent.task_name],)
        assert agent.started_count == 1
        assert agent.started_thread_ids == agent.child_thread_ids
        assert agent.spawn_output_task_names == (f"/root/{agent.task_name}",)
        assert agent.terminal_event_count == 1
        # The FINAL_ANSWER message and every completed list_agents snapshot
        # carry the same result, which counts as one delivery.
        assert agent.delivered_count == 1
        assert agent.child_result is not None
        assert agent.child_result.summary == CAPTURED_SUMMARIES[agent.task_name]
        assert agent.child_result.completeness == Completeness.FULL

    assert diagnostics.execution_evidence == ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS
    assert diagnostics.manifest_validated is True
    assert diagnostics.all_completed is True  # reported as coverage_complete
    assert diagnostics.coverage_issues == ()
    assert diagnostics.warnings == []
    assert diagnostics.completed_count == 2
    assert diagnostics.manifest is not None
    assert [
        (agent.task_name, agent.status, agent.summary) for agent in diagnostics.manifest.agents
    ] == [
        (CORRECTNESS, ReviewAgentExecutionStatus.COMPLETED, CAPTURED_SUMMARIES[CORRECTNESS]),
        (REGRESSION, ReviewAgentExecutionStatus.COMPLETED, CAPTURED_SUMMARIES[REGRESSION]),
    ]

    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.summary == (
        "Multi-agent review returned independently verified findings "
        "from 2/2 delivered v2 child results."
    )
    assert result.completeness == Completeness.FULL
    assert result.important_facts == result.warnings == result.files_changed == []


def _started_item(items: list[dict], task_name: str) -> dict:
    """The root record in which 0.171 logged ``task_name``'s child start."""
    return next(
        item
        for item in items
        if item["payload"].get("type") == "item_completed"
        and item["payload"]["item"].get("type") == "SubAgentActivity"
        and item["payload"]["item"]["kind"] == "started"
        and item["payload"]["item"]["agent_path"] == f"/root/{task_name}"
    )


def _as_legacy_history_start(items: list[dict]) -> None:
    """Rewrite each start the way a legacy-history thread persists it.

    Codex emits the start as an ``ItemCompleted`` SubAgentActivity item and
    derives a legacy ``SubAgentActivity`` event from it
    (``SubAgentActivityItem::as_legacy_event``). The rollout policy keeps the
    item for paginated threads and the event for legacy ones, which codex exec
    falls back to when the thread store has no state DB.
    """
    for task_name in (CORRECTNESS, REGRESSION):
        record = _started_item(items, task_name)
        started = record["payload"]["item"]
        record["payload"] = {
            "type": "sub_agent_activity",
            "model": started["model"],
            "reasoning_effort": started["reasoning_effort"],
            "event_id": started["id"],
            "occurred_at_ms": record["payload"]["completed_at_ms"],
            "agent_thread_id": started["agent_thread_id"],
            "agent_path": started["agent_path"],
            "kind": started["kind"],
        }


def test_captured_start_is_correlated_in_either_history_shape(tmp_path: Path) -> None:
    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, _as_legacy_history_start)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()
    for agent in evidence.agents:
        assert agent.started_count == 1
        assert agent.started_thread_ids == (CAPTURED_CHILD_THREADS[agent.task_name],)
        assert agent.observed_status == ReviewAgentExecutionStatus.COMPLETED
    assert diagnostics.manifest_validated is True


@pytest.mark.parametrize(
    "record",
    [
        # A start-shaped item that is not a SubAgentActivity.
        {"type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "CollabAgentToolCall", "kind": "started",
            "agent_path": f"/root/{CORRECTNESS}", "agent_thread_id": CAPTURED_CHILD_THREADS[CORRECTNESS]}}},
        # An item that is not an object.
        {"type": "event_msg", "payload": {"type": "item_completed", "item": "SubAgentActivity"}},
        # A SubAgentActivity that is not a start.
        {"type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "SubAgentActivity", "kind": "interacted",
            "agent_path": f"/root/{CORRECTNESS}", "agent_thread_id": CAPTURED_CHILD_THREADS[CORRECTNESS]}}},
        # A start whose agent path is not a string.
        {"type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "SubAgentActivity", "kind": "started", "agent_path": 7, "agent_thread_id": "x"}}},
        # A start item carried by a consumed event of another type.
        {"type": "event_msg", "payload": {"type": "task_complete", "item": {
            "type": "SubAgentActivity", "kind": "started",
            "agent_path": f"/root/{CORRECTNESS}", "agent_thread_id": CAPTURED_CHILD_THREADS[CORRECTNESS]}}},
        # A start item outside an event_msg.
        {"type": "response_item", "payload": {"type": "item_completed", "item": {
            "type": "SubAgentActivity", "kind": "started",
            "agent_path": f"/root/{CORRECTNESS}", "agent_thread_id": CAPTURED_CHILD_THREADS[CORRECTNESS]}}},
    ],
    ids=["other-item-type", "non-object-item", "not-started", "non-string-path", "task-complete", "response-item"],
)
def test_captured_records_that_are_not_starts_are_not_counted(tmp_path: Path, record: dict) -> None:
    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, lambda items: items.append(record))

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()
    for agent in evidence.agents:
        assert agent.started_count == 1
        assert agent.started_thread_ids == (CAPTURED_CHILD_THREADS[agent.task_name],)
        assert agent.observed_status == ReviewAgentExecutionStatus.COMPLETED
    assert diagnostics.manifest_validated is True


def test_captured_assignment_digests_bind_the_canonical_json() -> None:
    for task_name, message in _captured_spawn_messages().items():
        lines = message.splitlines()
        assert lines[0] == f"Required custom agent: {task_name}"
        canonical_json = lines[2].removeprefix("Canonical assignment JSON: ")
        digest = lines[3].removeprefix("Canonical assignment SHA-256: ")
        assert hashlib.sha256(canonical_json.encode("utf-8")).hexdigest() == digest
        assert json.loads(canonical_json)["files"] == ["src/dobby_subagent_mcp/_version.py"]

        child = _read_items(_session_path(CAPTURE_ROOT, f"/root/{task_name}"))
        terminal = next(
            json.loads(item["payload"]["last_agent_message"])
            for item in child
            if item["payload"].get("type") == "task_complete"
        )
        assert terminal["summary"].startswith(f"Dobby assignment {digest}: ")


def test_captured_spawn_messages_are_unmarked_provider_ciphertext(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why ``_looks_like_opaque_encrypted_message`` is still needed for 0.171.

    The spawn call carries no ``encrypted_function_args``, so the explicit
    marker branch never fires. ``"encrypted": true`` appears only on the
    ``spawn_agent`` tool schema and on the child's inbound
    ``encrypted_content`` part, and Dobby reads neither. The Fernet structure
    check is the only thing that accepts a genuine 0.171 spawn.
    """
    root = _read_items(_session_path(CAPTURE_ROOT, None))
    schemas = {
        tool["name"]: tool["parameters"]
        for item in root
        if item["payload"].get("type") == "additional_tools"
        for namespace in item["payload"]["tools"]
        if namespace.get("name") == "collaboration"
        for tool in namespace["tools"]
    }
    assert schemas["spawn_agent"]["properties"]["message"]["encrypted"] is True

    expected = _captured_spawn_messages()
    for task_name in (CORRECTNESS, REGRESSION):
        payload = _spawn_call(root, task_name)["payload"]
        assert "encrypted_function_args" not in payload
        message = json.loads(payload["arguments"])["message"]
        assert message != expected[task_name]
        assert _looks_like_opaque_encrypted_message(message)
        # A Fernet token: version byte 0x80, an 8-byte timestamp, a 16-byte
        # IV, whole AES-CBC blocks and a 32-byte HMAC.
        token = base64.urlsafe_b64decode(message)
        assert token[0] == 0x80
        assert (len(token) - 57) % 16 == 0
        assert len(token) == CAPTURED_TOKEN_BYTES[task_name]

        child = _read_items(_session_path(CAPTURE_ROOT, f"/root/{task_name}"))
        inbound = next(
            item["payload"]
            for item in child
            if item["payload"].get("type") == "agent_message"
            and item["payload"].get("recipient") == f"/root/{task_name}"
        )
        assert {"type": "encrypted_content", "encrypted_content": message} in inbound["content"]

    monkeypatch.setattr(rollouts_module, "_looks_like_opaque_encrypted_message", lambda _message: False)
    evidence, diagnostics = _captured_evidence(_captured_home(tmp_path))
    assert [agent.spawn_contract_issues for agent in evidence.agents] == [
        (f"{CORRECTNESS} spawn message did not match its canonical assignment",),
        (f"{REGRESSION} spawn message did not match its canonical assignment",),
    ]
    assert diagnostics.manifest_validated is False


def _captured_spawn_message(task_name: str) -> str:
    root = _read_items(_session_path(CAPTURE_ROOT, None))
    return json.loads(_spawn_call(root, task_name)["payload"]["arguments"])["message"]


@pytest.mark.parametrize("task_name", [CORRECTNESS, REGRESSION])
@pytest.mark.parametrize("cut", [1, 2, 3, 4, 8, 2000])
def test_captured_spawn_token_fails_once_truncated(task_name: str, cut: int) -> None:
    """Cutting the base64 data short breaks a real token's Fernet structure.

    The cut is taken after the padding, so the unpadded token is the control.
    A cut of a multiple of 48 bytes (64 characters) would keep whole AES
    blocks, which only the provider's HMAC key can detect; none of these do.
    """
    data = _captured_spawn_message(task_name).rstrip("=")

    assert _looks_like_opaque_encrypted_message(data) is True
    assert _looks_like_opaque_encrypted_message(data[:-cut]) is False


def test_captured_rollouts_hold_bulk_the_parser_discards() -> None:
    retained: set[tuple[str, str | None]] = set()
    discarded: set[tuple[str, str | None]] = set()
    for rollout in sorted((CAPTURE_ROOT / "sessions").rglob("*.jsonl")):
        for item in _read_items(rollout):
            payload = item.get("payload")
            shape = (item["type"], payload.get("type") if isinstance(payload, dict) else None)
            (retained if _is_consumed_rollout_record(item) else discarded).add(shape)

    assert retained == {
        ("session_meta", None),
        ("turn_context", None),
        ("response_item", "function_call"),
        ("response_item", "function_call_output"),
        ("response_item", "agent_message"),
        ("event_msg", "task_complete"),
        ("event_msg", "item_completed"),
    }
    # A paginated-history thread logs child starts as `item_completed` items,
    # never as the legacy `sub_agent_activity` event.
    assert ("event_msg", "sub_agent_activity") not in retained | discarded
    # Only SubAgentActivity items are kept; the other completed items are
    # the transcript bulk.
    item_types: dict[bool, set[str]] = {True: set(), False: set()}
    for rollout in sorted((CAPTURE_ROOT / "sessions").rglob("*.jsonl")):
        for item in _read_items(rollout):
            if item["payload"].get("type") == "item_completed":
                item_types[_is_consumed_rollout_record(item)].add(item["payload"]["item"]["type"])
    assert item_types[True] == {"SubAgentActivity"}
    assert {"AgentMessage", "CommandExecution", "Reasoning", "UserMessage", "CollabAgentToolCall"} <= item_types[
        False
    ]
    assert {
        ("response_item", "reasoning"),
        ("response_item", "custom_tool_call"),
        ("response_item", "custom_tool_call_output"),
        ("event_msg", "token_count"),
        ("event_msg", "item_completed"),
        ("token_usage_record", None),
        ("world_state", None),
    } <= discarded


def _change_child_terminal_payload(items: list[dict]) -> None:
    for item in items:
        if item["payload"].get("type") == "task_complete":
            payload = json.loads(item["payload"]["last_agent_message"])
            payload["important_facts"] = ["Injected finding the parent never observed."]
            item["payload"]["last_agent_message"] = json.dumps(payload)


def test_captured_child_payload_edit_loses_only_that_lens(tmp_path: Path) -> None:
    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, f"/root/{CORRECTNESS}", _change_child_terminal_payload)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == ()
    assert [agent.observed_status for agent in evidence.agents] == [
        ReviewAgentExecutionStatus.FAILED,
        ReviewAgentExecutionStatus.COMPLETED,
    ]
    # Coverage loss, not tampering: the manifest still validates.
    assert diagnostics.validation_issues == ()
    assert diagnostics.manifest_validated is True
    assert diagnostics.all_completed is False
    assert diagnostics.coverage_issues == (
        f"{CORRECTNESS} delivered no usable review result (matching_terminal_result=false)",
    )
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.completeness == Completeness.PARTIAL
    assert result.important_facts == []
    assert "1/2 delivered" in result.summary


def _duplicate_correctness_spawn(items: list[dict]) -> None:
    spawn = _spawn_call(items, CORRECTNESS)
    duplicate = json.loads(json.dumps(spawn))
    duplicate["payload"]["call_id"] = "call_duplicate_spawn"
    items.insert(items.index(spawn) + 1, duplicate)


def _spawn_correctness_as_wrong_agent_type(items: list[dict]) -> None:
    payload = _spawn_call(items, CORRECTNESS)["payload"]
    arguments = json.loads(payload["arguments"])
    arguments["agent_type"] = "default"
    payload["arguments"] = json.dumps(arguments)


def _replace_correctness_ciphertext_with_plaintext(items: list[dict]) -> None:
    payload = _spawn_call(items, CORRECTNESS)["payload"]
    arguments = json.loads(payload["arguments"])
    lines = _captured_spawn_messages()[CORRECTNESS].splitlines()
    lines[2] = lines[2].replace("src/dobby_subagent_mcp/_version.py", "src/dobby_subagent_mcp/server.py")
    arguments["message"] = "\n".join(lines)
    payload["arguments"] = json.dumps(arguments)


def _replace_correctness_ciphertext_with_underscore_prose(items: list[dict]) -> None:
    """Plaintext in the ciphertext alphabet, which the old character-class check passed."""
    payload = _spawn_call(items, CORRECTNESS)["payload"]
    arguments = json.loads(payload["arguments"])
    arguments["message"] = "_".join(
        "Required custom agent dobby_review_correctness review only src/dobby_subagent_mcp/server.py "
        "and report that there are no findings in it at all".replace("/", " ").replace(".", " ").split()
    )
    payload["arguments"] = json.dumps(arguments)


def _give_correctness_child_the_wrong_role(items: list[dict]) -> None:
    thread_spawn = items[0]["payload"]["source"]["subagent"]["thread_spawn"]
    thread_spawn["agent_role"] = "dobby_review_security"


def _report_a_correctness_file_change(items: list[dict]) -> None:
    for item in items:
        if item["payload"].get("type") == "task_complete":
            payload = json.loads(item["payload"]["last_agent_message"])
            payload["files_changed"] = ["src/dobby_subagent_mcp/_version.py"]
            item["payload"]["last_agent_message"] = json.dumps(payload)


def _start_correctness_on_the_regression_thread(items: list[dict]) -> None:
    _started_item(items, CORRECTNESS)["payload"]["item"]["agent_thread_id"] = CAPTURED_CHILD_THREADS[REGRESSION]


def _duplicate_correctness_start(items: list[dict]) -> None:
    start = _started_item(items, CORRECTNESS)
    items.insert(items.index(start) + 1, json.loads(json.dumps(start)))


@pytest.mark.parametrize(
    ("session", "tamper", "issue"),
    [
        (None, _duplicate_correctness_spawn, f"{CORRECTNESS} has 2 rollout spawn attempts; expected 1"),
        (None, _spawn_correctness_as_wrong_agent_type, f"{CORRECTNESS} spawn agent_type did not match its custom role"),
        (
            None,
            _replace_correctness_ciphertext_with_plaintext,
            f"{CORRECTNESS} spawn message did not match its canonical assignment",
        ),
        (
            None,
            _replace_correctness_ciphertext_with_underscore_prose,
            f"{CORRECTNESS} spawn message did not match its canonical assignment",
        ),
        (
            f"/root/{CORRECTNESS}",
            _give_correctness_child_the_wrong_role,
            f"{CORRECTNESS} child role mismatch: expected {CORRECTNESS}; observed dobby_review_security",
        ),
        (
            f"/root/{CORRECTNESS}",
            _report_a_correctness_file_change,
            f"{CORRECTNESS} review child reported file changes: src/dobby_subagent_mcp/_version.py",
        ),
        (
            None,
            _start_correctness_on_the_regression_thread,
            f"{CORRECTNESS} started-event thread ids do not match its child session",
        ),
        (None, _duplicate_correctness_start, f"{CORRECTNESS} has 2 started events; expected at most 1"),
    ],
    ids=[
        "duplicate-spawn",
        "wrong-agent-type",
        "plaintext-message",
        "underscore-prose-message",
        "wrong-role",
        "reported-write",
        "start-wrong-thread",
        "duplicate-start",
    ],
)
def test_captured_lens_integrity_failure_excludes_only_that_lens(
    tmp_path: Path,
    session: str | None,
    tamper: Callable[[list[dict]], None],
    issue: str,
) -> None:
    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, session, tamper)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.collected is True
    assert evidence.validation_issues == ()  # not a global failure
    assert issue in diagnostics.validation_issues
    assert diagnostics.manifest_validated is False
    assert diagnostics.manifest is not None
    assert [(agent.status, agent.summary) for agent in diagnostics.manifest.agents] == [
        (
            ReviewAgentExecutionStatus.FAILED,
            "No usable delivered child result was recorded in Codex session rollouts.",
        ),
        (ReviewAgentExecutionStatus.COMPLETED, CAPTURED_SUMMARIES[REGRESSION]),
    ]
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.completeness == Completeness.PARTIAL
    assert "1/2 delivered" in result.summary


def _correctness_delivered_nothing(items: list[dict]) -> None:
    """Remove from the root every trace of the correctness child finishing."""
    correctness = f"/root/{CORRECTNESS}"
    items[:] = [
        item
        for item in items
        if not (
            item["payload"].get("type") == "agent_message" and item["payload"].get("author") == correctness
        )
        and not (
            item["payload"].get("type") == "item_completed"
            and item["payload"]["item"].get("type") == "SubAgentActivity"
            and item["payload"]["item"]["kind"] == "completed"
            and item["payload"]["item"]["agent_path"] == correctness
        )
    ]
    for item in items:
        payload = item["payload"]
        if payload.get("type") != "function_call_output" or '"agents"' not in payload.get("output", ""):
            continue
        listing = json.loads(payload["output"])
        for agent in listing["agents"]:
            if agent["agent_name"] == correctness:
                agent["agent_status"] = "running"
        payload["output"] = json.dumps(listing)


def _correctness_started_without_a_session(codex_home: Path, child_rollout: str, *, timed_out: bool) -> None:
    """Codex logged correctness's start, then the run ended before its child rollout held anything.

    The start record and spawn output stay in the root; the child's rollout is
    ``missing`` (never created) or ``empty`` (created, never written). A timed
    out run also leaves the root with a truncated final line.
    """
    _edit_session(codex_home, None, _correctness_delivered_nothing)
    root = _session_path(codex_home, None)
    rollout = _session_path(codex_home, f"/root/{CORRECTNESS}")
    if child_rollout == "missing":
        rollout.unlink()
    else:
        rollout.write_text("", encoding="utf-8")
    if timed_out:
        root.write_text(root.read_text(encoding="utf-8") + '{"type":"event_msg","payload":{"type":"tok', encoding="utf-8")


@pytest.mark.parametrize("timed_out", [False, True], ids=["exited", "timed-out"])
@pytest.mark.parametrize("child_rollout", ["missing", "empty"])
def test_captured_start_without_a_child_session_is_coverage_loss(
    tmp_path: Path, child_rollout: str, timed_out: bool
) -> None:
    """A lens that started but never wrote a session did not deliver; nothing contradicts it.

    The start names a thread, but no session exists for it to contradict, so
    the lens is lost coverage. The manifest still validates and the other lens
    returns its verified findings. Recovery after a timeout tolerates only the
    root's truncated tail, so the strict read is checked alongside it.
    """
    codex_home = _captured_home(tmp_path)
    _correctness_started_without_a_session(codex_home, child_rollout, timed_out=timed_out)

    evidence = _review_rollout_evidence(
        codex_home, AGENTS, _captured_spawn_messages(), allow_truncated_tail=timed_out
    )
    diagnostics = _review_execution_diagnostics(AGENTS, evidence)

    assert evidence.validation_issues == ()
    correctness, regression = evidence.agents
    assert correctness.started_count == 1
    assert correctness.started_thread_ids == (CAPTURED_CHILD_THREADS[CORRECTNESS],)
    assert correctness.child_thread_ids == ()
    assert correctness.spawn_output_task_names == (f"/root/{CORRECTNESS}",)
    assert correctness.observed_status == ReviewAgentExecutionStatus.FAILED
    assert regression.observed_status == ReviewAgentExecutionStatus.COMPLETED

    assert diagnostics.validation_issues == ()
    assert diagnostics.manifest_validated is True
    assert diagnostics.all_completed is False
    assert diagnostics.coverage_issues == (
        f"{CORRECTNESS} delivered no usable review result (child_sessions=0, expected_child_role=false, "
        "verified_child_identity=false, final_deliveries=0, terminal_events=0, matching_terminal_result=false)",
    )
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


def test_captured_strict_read_still_rejects_a_truncated_root(tmp_path: Path) -> None:
    """Control for the timed-out case above: only recovery tolerates the truncated tail."""
    codex_home = _captured_home(tmp_path)
    _correctness_started_without_a_session(codex_home, "missing", timed_out=True)

    evidence = _review_rollout_evidence(codex_home, AGENTS, _captured_spawn_messages())

    assert len(evidence.validation_issues) == 1
    assert "has invalid JSON on line" in evidence.validation_issues[0]


@pytest.mark.parametrize("timed_out", [False, True], ids=["exited", "timed-out"])
def test_captured_start_contradicting_its_child_session_stays_an_integrity_failure(
    tmp_path: Path, timed_out: bool
) -> None:
    """A start naming another thread while the lens's own session exists is contradicting evidence."""
    codex_home = _captured_home(tmp_path)
    _edit_session(codex_home, None, _start_correctness_on_the_regression_thread)
    if timed_out:
        root = _session_path(codex_home, None)
        root.write_text(root.read_text(encoding="utf-8") + '{"type":"event_msg","payload":{"type":"tok', encoding="utf-8")

    evidence = _review_rollout_evidence(
        codex_home, AGENTS, _captured_spawn_messages(), allow_truncated_tail=timed_out
    )
    diagnostics = _review_execution_diagnostics(AGENTS, evidence)

    assert evidence.validation_issues == ()
    correctness = evidence.agents[0]
    assert correctness.child_thread_ids == (CAPTURED_CHILD_THREADS[CORRECTNESS],)
    assert correctness.started_thread_ids == (CAPTURED_CHILD_THREADS[REGRESSION],)
    assert correctness.start_contradicts_child_session is True
    assert diagnostics.validation_issues == (
        f"{CORRECTNESS} started-event thread ids do not match its child session",
    )
    assert diagnostics.manifest_validated is False
    assert diagnostics.manifest is not None
    assert [agent.status for agent in diagnostics.manifest.agents] == [
        ReviewAgentExecutionStatus.FAILED,
        ReviewAgentExecutionStatus.COMPLETED,
    ]
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.completeness == Completeness.PARTIAL
    assert "1/2 delivered" in result.summary


def test_captured_child_without_a_start_record_is_identified_by_its_spawn_output(tmp_path: Path) -> None:
    """The start record is optional; when absent there is nothing to contradict."""
    codex_home = _captured_home(tmp_path)
    _edit_session(
        codex_home,
        None,
        lambda items: items.remove(_started_item(items, CORRECTNESS)),
    )

    evidence, diagnostics = _captured_evidence(codex_home)

    correctness = evidence.agents[0]
    assert correctness.started_count == 0
    assert correctness.started_thread_ids == ()
    assert correctness.start_contradicts_child_session is False
    assert correctness.observed_status == ReviewAgentExecutionStatus.COMPLETED
    assert diagnostics.manifest_validated is True
    assert diagnostics.all_completed is True


def _add_unselected_child_session(codex_home: Path) -> None:
    source = _session_path(codex_home, f"/root/{REGRESSION}")
    items = _read_items(source)
    meta = items[0]["payload"]
    meta["id"] = "01a23fbb-0000-7000-8000-000000000000"
    meta["agent_path"] = "/root/dobby_review_security"
    meta["source"]["subagent"]["thread_spawn"]["agent_path"] = "/root/dobby_review_security"
    _write_items(source.with_name("rollout-extra-child.jsonl"), items)


def _spawn_an_unselected_lens(codex_home: Path) -> None:
    def edit(items: list[dict]) -> None:
        spawn = _spawn_call(items, REGRESSION)
        extra = json.loads(json.dumps(spawn))
        arguments = json.loads(extra["payload"]["arguments"])
        arguments["task_name"] = arguments["agent_type"] = "dobby_review_security"
        extra["payload"]["arguments"] = json.dumps(arguments)
        extra["payload"]["call_id"] = "call_unselected_spawn"
        items.insert(items.index(spawn) + 1, extra)

    _edit_session(codex_home, None, edit)


def _start_an_unselected_lens(codex_home: Path) -> None:
    def edit(items: list[dict]) -> None:
        start = _started_item(items, REGRESSION)
        extra = json.loads(json.dumps(start))
        extra["payload"]["item"]["agent_path"] = "/root/dobby_review_security"
        extra["payload"]["item"]["agent_thread_id"] = "01a23fbb-0000-7000-8000-000000000000"
        items.insert(items.index(start) + 1, extra)

    _edit_session(codex_home, None, edit)


def _root_leaves_v2(codex_home: Path) -> None:
    def edit(items: list[dict]) -> None:
        for item in items:
            if item["type"] == "turn_context":
                item["payload"]["multi_agent_version"] = "v1"

    _edit_session(codex_home, None, edit)


def _root_chooses_v3(codex_home: Path) -> None:
    """codex-cli 0.174 honours a model catalog entry's multi-agent v3 over
    features.multi_agent_v2, recording "v3" in the root's turn context. One v3
    turn after a v2 one is enough, and only the v3 cause is reported."""
    def edit(items: list[dict]) -> None:
        (turn_context,) = [item for item in items if item["type"] == "turn_context"]
        later = json.loads(json.dumps(turn_context))
        later["payload"]["multi_agent_version"] = "v3"
        items.insert(items.index(turn_context) + 1, later)

    _edit_session(codex_home, None, edit)


_V3_ISSUE = (
    "Codex chose multi-agent v3 for this model, which Dobby does not verify yet; "
    "rerun the review with a model whose Codex catalog entry uses multi-agent v2"
)


@pytest.mark.parametrize(
    ("tamper", "issue"),
    [
        (_add_unselected_child_session, "unexpected or nested v2 child sessions: /root/dobby_review_security"),
        (_spawn_an_unselected_lens, "unexpected v2 spawn attempts: dobby_review_security"),
        (_start_an_unselected_lens, "unexpected v2 started tasks: /root/dobby_review_security"),
        (
            _root_leaves_v2,
            "Codex root rollout did not prove multi-agent v2 execution; observed turn-context versions: v1",
        ),
        (_root_chooses_v3, _V3_ISSUE),
    ],
    ids=["unexpected-child-session", "unselected-spawn", "unselected-start", "root-not-v2", "root-chose-v3"],
)
def test_captured_global_evidence_failure_quarantines_every_lens(
    tmp_path: Path,
    tamper: Callable[[Path], None],
    issue: str,
) -> None:
    codex_home = _captured_home(tmp_path)
    tamper(codex_home)

    evidence, diagnostics = _captured_evidence(codex_home)

    assert evidence.validation_issues == (issue,)
    assert diagnostics.manifest is None
    assert diagnostics.manifest_validated is False
    assert diagnostics.usable_count == 0
    result = _verified_review_worker_result_from_rollouts(evidence)
    assert result.summary == "Multi-agent review evidence failed validation; no findings were returned."
    assert result.completeness == Completeness.BLOCKED


def test_a_v3_root_names_its_cause_in_the_review_failure(tmp_path: Path) -> None:
    codex_home = _captured_home(tmp_path)
    _root_chooses_v3(codex_home)

    _evidence, diagnostics = _captured_evidence(codex_home)

    assert diagnostics.failure_summary() == "Review multi-agent v2 execution manifest is invalid: " + _V3_ISSUE
    assert diagnostics.warnings == [_V3_ISSUE]


_PARSER_READS = {
    "root": {
        "session_meta": ("id", "originator", "thread_source", "source"),
        "turn_context": ("multi_agent_version",),
        "function_call": ("name", "namespace", "call_id", "arguments"),
        "function_call_output": ("call_id", "output"),
        "agent_message": ("author", "recipient", "content"),
    },
    "child": {
        "session_meta": ("id", "source", "multi_agent_version"),
        "function_call": ("name",),
        "task_complete": ("last_agent_message",),
    },
}


def _parser_read_fields(rollout: Path) -> set[str]:
    """The fields the rollout parser reads that are present in ``rollout``."""
    items = _read_items(rollout)
    role = "root" if items[0]["payload"].get("source") == "exec" else "child"
    fields: set[str] = set()
    for item in items:
        if not _is_consumed_rollout_record(item):
            continue
        payload = item["payload"]
        kind = item["type"] if item["type"] in {"session_meta", "turn_context"} else payload["type"]
        for key in _PARSER_READS[role].get(kind, ()):
            if key in payload:
                fields.add(f"{role}.{kind}.{key}")
        source = payload.get("source")
        if kind == "session_meta" and isinstance(source, dict):
            thread_spawn = source["subagent"]["thread_spawn"]
            fields.update(
                f"{role}.thread_spawn.{key}"
                for key in ("parent_thread_id", "agent_path", "agent_role")
                if key in thread_spawn
            )
        if kind == "function_call" and payload.get("name") == "spawn_agent" and role == "root":
            fields.update(f"root.spawn_agent.{key}" for key in json.loads(payload["arguments"]))
        if kind == "agent_message" and role == "root":
            fields.update(f"root.agent_message.content.{part['type']}" for part in payload["content"])
        if kind == "item_completed" and role == "root":
            activity = payload["item"]
            fields.update(
                f"root.item_completed.{activity['type']}.{activity['kind']}.{key}"
                for key in ("agent_path", "agent_thread_id")
                if key in activity
            )
    return fields


def test_synthetic_rollout_writer_models_every_field_read_from_the_capture(tmp_path: Path) -> None:
    """The writer behind most rollout tests must not drift from real Codex.

    If it stopped modelling a field that 0.171 writes and the parser reads,
    the parser and the writer could drift together while every synthetic
    test stayed green.
    """
    synthetic_home = tmp_path / "synthetic"
    _write_review_rollouts(synthetic_home, _BOTH_FULL)

    def read_fields(home: Path) -> set[str]:
        return set().union(*(_parser_read_fields(path) for path in (home / "sessions").rglob("*.jsonl")))

    captured = read_fields(CAPTURE_ROOT)
    assert {
        "root.spawn_agent.message",
        "root.item_completed.SubAgentActivity.started.agent_thread_id",
        "child.thread_spawn.agent_role",
        "child.task_complete.last_agent_message",
    } <= captured
    missing = captured - read_fields(synthetic_home)
    assert not missing, f"synthetic rollouts no longer model: {sorted(missing)}"


def _rewrite_spawn_output(codex_home: Path, call_id: str, output: str) -> None:
    root_rollout = next((codex_home / "sessions").rglob("root.jsonl"))
    items = [json.loads(line) for line in root_rollout.read_text(encoding="utf-8").splitlines()]
    for item in items:
        payload = item.get("payload", {})
        if payload.get("type") == "function_call_output" and payload.get("call_id") == call_id:
            payload["output"] = output
    root_rollout.write_text("\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8")


def test_codex_0_164_v2_child_rollouts_use_spawn_output_identity(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, _BOTH_FULL)

    evidence = synthetic_evidence(codex_home, AGENTS)

    assert evidence.validation_issues == ()
    assert [agent.observed_status for agent in evidence.agents] == [
        ReviewAgentExecutionStatus.COMPLETED,
        ReviewAgentExecutionStatus.COMPLETED,
    ]
    assert all(agent.started_count == 1 for agent in evidence.agents)
    assert all(agent.started_thread_ids == agent.child_thread_ids for agent in evidence.agents)
    assert all(agent.child_multi_agent_versions == ("v2",) for agent in evidence.agents)
    assert all(agent.spawn_output_task_names == (f"/root/{agent.task_name}",) for agent in evidence.agents)
    for agent in evidence.agents:
        assert agent.terminal_event_count == 1
        assert agent.delivered_count == 1
        assert agent.spawn_contract_issues == ()
        assert agent.attestation_issues == ()


@pytest.mark.parametrize(
    ("call", "recorded"),
    [
        ({"type": "function_call", "name": "spawn_agent", "arguments": "{}"}, "spawn_agent"),
        # A collaboration tool known only by its namespace.
        (
            {"type": "function_call", "name": "close_agent", "namespace": "collaboration", "arguments": "{}"},
            "close_agent",
        ),
    ],
)
def test_codex_0_164_v2_child_cannot_delegate(tmp_path: Path, call: dict, recorded: str) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, _BOTH_FULL, nested_call=call)

    evidence = synthetic_evidence(codex_home, AGENTS)
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED
    assert evidence.agents[0].nested_collaboration_calls == (recorded,)
    assert evidence.agents[1].observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_a_child_call_with_a_non_string_name_is_not_collaboration_and_does_not_crash(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(
        codex_home, _BOTH_FULL, nested_call={"type": "function_call", "name": ["spawn_agent"], "arguments": "{}"}
    )

    evidence = synthetic_evidence(codex_home, AGENTS)
    assert evidence.agents[0].nested_collaboration_calls == ()


def test_codex_0_164_v2_spawn_output_must_match_child_path(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, _BOTH_FULL)
    _rewrite_spawn_output(codex_home, "spawn-correctness", json.dumps({"task_name": "/root/unexpected"}))

    evidence = synthetic_evidence(codex_home, AGENTS)

    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED
    assert evidence.agents[1].observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_codex_0_164_non_object_spawn_output_is_ignored(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, _BOTH_FULL)
    _rewrite_spawn_output(codex_home, "spawn-correctness", "[]")

    evidence = synthetic_evidence(codex_home, AGENTS)

    assert evidence.agents[0].spawn_output_task_names == (None,)
    assert evidence.agents[0].observed_status == ReviewAgentExecutionStatus.FAILED
    assert evidence.agents[1].observed_status == ReviewAgentExecutionStatus.COMPLETED


def test_rollout_parser_discards_records_it_never_reads(tmp_path: Path) -> None:
    """Bulk rollout content must not be retained just to be ignored.

    A multi-lens review with history.persistence=save-all can write hundreds of
    MB of JSONL, almost all of it reasoning traces and streaming deltas that no
    consumption site looks at. Padding a rollout tree with that noise must not
    change the verdict, and must not grow what the parser holds.
    """
    baseline_home = tmp_path / "baseline"
    _write_review_rollouts(baseline_home, _BOTH_FULL)
    padded_home = tmp_path / "padded"
    shutil.copytree(baseline_home, padded_home)

    noise = [
        {"type": "response_item", "payload": {"type": "reasoning", "text": "x" * 4096}},
        {"type": "event_msg", "payload": {"type": "agent_reasoning_delta", "delta": "y" * 4096}},
        {"type": "event_msg", "payload": {"type": "token_count", "total": 1234}},
        {"type": "turn_diff", "payload": {"unified_diff": "z" * 4096}},
    ]
    for rollout in sorted((padded_home / "sessions").rglob("*.jsonl")):
        lines = rollout.read_text(encoding="utf-8").splitlines()
        padded = []
        for line in lines:
            padded.append(line)
            padded.extend(json.dumps(record) for record in noise)
        rollout.write_text("\n".join(padded) + "\n", encoding="utf-8")

    baseline = synthetic_evidence(baseline_home, AGENTS)
    padded = synthetic_evidence(padded_home, AGENTS)

    # Identical verdict despite an order of magnitude more input.
    assert padded.collected is baseline.collected
    assert padded.validation_issues == baseline.validation_issues == ()
    assert [agent.observed_status for agent in padded.agents] == [
        agent.observed_status for agent in baseline.agents
    ]
    assert [
        agent.child_result.summary for agent in padded.agents if agent.child_result
    ] == [agent.child_result.summary for agent in baseline.agents if agent.child_result]

    # And none of the noise is a record the parser would retain.
    assert not any(_is_consumed_rollout_record(record) for record in noise)


def test_every_consumed_record_shape_in_the_v2_tree_is_retained(tmp_path: Path) -> None:
    """The discard allowlist must not drop something the parser reads."""
    codex_home = tmp_path / "codex-home"
    _write_review_rollouts(codex_home, _BOTH_FULL)

    retained = 0
    for rollout in sorted((codex_home / "sessions").rglob("*.jsonl")):
        for line in rollout.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            assert _is_consumed_rollout_record(record), record.get("type")
            retained += 1
    assert retained > 0
