"""Verification of Codex multi-agent v2 reviews from private session rollouts."""

from __future__ import annotations

import base64
import binascii
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from dobby_subagent_mcp.collections_util import _merge_preserving_order
from dobby_subagent_mcp.models import (
    Completeness,
    ReviewAgent,
    ReviewAgentExecution,
    ReviewAgentExecutionStatus,
    ReviewExecutionEvidence,
    ReviewExecutionManifest,
    ReviewOrchestrationProtocol,
    WorkerResult,
)
from dobby_subagent_mcp.result_contract import _strict_child_worker_result
from dobby_subagent_mcp.review_agents import REVIEW_AGENT_DEFINITIONS, selected_review_agent_definitions
from dobby_subagent_mcp.review_common import (
    child_reported_mutations,
    result_with_verified_assignment_attestation,
)


@dataclass(frozen=True)
class ReviewExecutionDiagnostics:
    """What the rollouts prove about each selected lens.

    ``manifest`` is built from that evidence, never reported by the parent:
    None only when a global failure leaves no lens's evidence trustworthy.
    """

    expected_agents: tuple[str, ...]
    manifest: ReviewExecutionManifest | None
    execution_evidence: ReviewExecutionEvidence | None
    validation_issues: tuple[str, ...]
    completed_count: int
    partial_count: int
    blocked_count: int
    failed_count: int
    # Per-lens non-delivery. Kept apart from ``validation_issues`` because a
    # lens that produced nothing is ordinary partial coverage, not evidence
    # tampering: its findings are already excluded from the caller-visible
    # response, so the lenses that did deliver stay usable.
    coverage_issues: tuple[str, ...] = ()

    @property
    def expected_count(self) -> int:
        return len(self.expected_agents)

    @property
    def manifest_validated(self) -> bool:
        return self.manifest is not None and not self.validation_issues

    @property
    def usable_count(self) -> int:
        return self.completed_count + self.partial_count

    @property
    def all_completed(self) -> bool:
        return self.manifest_validated and self.completed_count == self.expected_count

    @property
    def warnings(self) -> list[str]:
        warnings = list(self.validation_issues)
        warnings.extend(self.coverage_issues)
        if self.manifest_validated and not self.all_completed:
            warnings.append(
                "Review execution manifest reports "
                f"{self.completed_count} completed, {self.partial_count} partial, "
                f"{self.blocked_count} blocked, and {self.failed_count} failed of "
                f"{self.expected_count} selected review agents"
            )
        return warnings

    def failure_summary(self) -> str:
        if self.validation_issues:
            return "Review multi-agent v2 execution manifest is invalid: " + "; ".join(
                self.validation_issues
            )
        return (
            "Review multi-agent v2 execution produced no usable child results: "
            f"0/{self.expected_count} selected review agents returned usable output."
        )


@dataclass(frozen=True)
class ReviewRolloutAgentEvidence:
    review_agent: str
    task_name: str
    agent_role: str
    spawn_attempt_count: int
    started_count: int
    child_thread_ids: tuple[str, ...]
    child_roles: tuple[str | None, ...]
    delivered_count: int
    child_result: WorkerResult | None
    # Deliberately has no default. A default of 1 silently claims the child
    # reached a terminal event, which is exactly the state a non-delivering
    # lens is in, so every construction site must say what it observed.
    terminal_event_count: int
    # How the parent spawned this lens: wrong agent_type, fork_turns other than
    # "none", missing/extra fields, or an unexpected encrypted argument shape.
    # These are isolation and role guarantees, so they stay integrity failures.
    spawn_contract_issues: tuple[str, ...] = ()
    # The delivered child payload did not attest its canonical assignment
    # digest. The payload is discarded, so this can only cost this lens its own
    # slot — it is coverage loss, not evidence tampering.
    attestation_issues: tuple[str, ...] = ()
    child_multi_agent_versions: tuple[str | None, ...] = ()
    started_thread_ids: tuple[str | None, ...] = ()
    reported_mutation_paths: tuple[str, ...] = ()
    reported_file_diffs: bool = False
    spawn_output_task_names: tuple[str | None, ...] = ()
    nested_collaboration_calls: tuple[str, ...] = ()
    # Root `send_message` / `followup_task` calls aimed at this lens. Either
    # can steer a running reviewer that still attests its assignment, so the
    # call itself is the evidence: an integrity failure.
    parent_message_calls: tuple[str, ...] = ()

    @property
    def start_contradicts_child_session(self) -> bool:
        """A start record names a thread other than this lens's child session.

        Only an existing child session can be contradicted. A start with no
        child session at all, such as a child whose rollout was never written
        before the run ended, is a lens that did not deliver: coverage loss,
        reported through ``child_sessions=0``, not tampering.
        """
        return (
            bool(self.child_thread_ids)
            and bool(self.started_thread_ids)
            and self.started_thread_ids != self.child_thread_ids
        )

    @property
    def child_identity_valid(self) -> bool:
        """One v2 child whose spawn output names this lens's path.

        The spawn output is the identity. A start record (see
        ``_sub_agent_activity``), when present, must name the child session.
        """
        return (
            self.child_multi_agent_versions == ("v2",)
            and self.started_count in (0, 1)
            and not self.start_contradicts_child_session
            and self.spawn_output_task_names == (f"/root/{self.task_name}",)
        )

    @property
    def observed_status(self) -> ReviewAgentExecutionStatus:
        if (
            self.spawn_attempt_count != 1
            or self.spawn_contract_issues
            or self.attestation_issues
            or len(self.child_thread_ids) != 1
            or self.child_roles != (self.agent_role,)
            or not self.child_identity_valid
            or self.terminal_event_count != 1
            or self.delivered_count != 1
            or self.child_result is None
            or self.reported_mutation_paths
            or self.reported_file_diffs
            or self.nested_collaboration_calls
            or self.parent_message_calls
        ):
            return ReviewAgentExecutionStatus.FAILED
        if self.child_result.refused:
            return ReviewAgentExecutionStatus.BLOCKED
        if self.child_result.completeness == Completeness.FULL:
            return ReviewAgentExecutionStatus.COMPLETED
        if self.child_result.completeness == Completeness.PARTIAL:
            return ReviewAgentExecutionStatus.PARTIAL
        return ReviewAgentExecutionStatus.BLOCKED


@dataclass(frozen=True)
class ReviewRolloutEvidence:
    collected: bool
    agents: tuple[ReviewRolloutAgentEvidence, ...]
    validation_issues: tuple[str, ...]

    @property
    def by_task_name(self) -> dict[str, ReviewRolloutAgentEvidence]:
        return {agent.task_name: agent for agent in self.agents}


_SPAWN_REQUIRED_FIELDS = frozenset(
    {"message", "task_name", "agent_type", "fork_turns"}
)

# The root collaboration calls the review protocol (assets/prompts/review.md)
# needs: spawn each lens, list and wait for them, and interrupt one that
# overruns. None of them carries parent-written content to a running child.
# Any other call in Codex's `collaboration` namespace fails the evidence.
# Dobby pins features.multi_agent_v2.non_code_mode_only and tool_namespace
# (command.py, _MULTI_AGENT_V2_PINS), so collaboration tools are direct calls
# in this namespace, never inside `functions.exec`, and each one is a root
# `function_call` record.
_PARENT_COLLABORATION_CALLS = frozenset(
    {"spawn_agent", "list_agents", "wait_agent", "interrupt_agent"}
)
# Collaboration calls that deliver parent-written content to an existing
# child: `send_message` queues a message on it, `followup_task` gives it a new
# task. Both name the child in `target`, as a relative or canonical task name
# or an agent (thread) id.
_PARENT_MESSAGE_CALLS = frozenset({"send_message", "followup_task"})
# Every collaboration tool codex-cli 0.171 offers, for records that do not
# name the namespace.
_COLLABORATION_TOOLS = _PARENT_COLLABORATION_CALLS | _PARENT_MESSAGE_CALLS


def _is_collaboration_call(payload: dict) -> bool:
    """Whether a child's ``function_call`` uses the collaboration toolset, by namespace or by name."""
    name = payload.get("name")
    return payload.get("namespace") == "collaboration" or (isinstance(name, str) and name in _COLLABORATION_TOOLS)


def _parent_message_target(raw_arguments: object) -> str | None:
    """The ``target`` a root message call named, or None when unparseable."""
    if not isinstance(raw_arguments, str):
        return None
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return None
    target = arguments.get("target") if isinstance(arguments, dict) else None
    return target if isinstance(target, str) else None


def _spawn_contract_validation_issues(
    arguments: object,
    definition,
    expected_message: str | None,
    encrypted_function_args: object,
) -> list[str]:
    task_name = definition.codex_name
    if not isinstance(arguments, dict):
        return [f"{task_name} spawn arguments were not an object"]
    issues: list[str] = []
    if set(arguments) != _SPAWN_REQUIRED_FIELDS:
        unexpected = sorted(set(arguments) - _SPAWN_REQUIRED_FIELDS)
        missing = sorted(_SPAWN_REQUIRED_FIELDS - set(arguments))
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unexpected:
            details.append("unexpected " + ", ".join(unexpected))
        issues.append(f"{task_name} spawn contract fields mismatch ({'; '.join(details)})")
    if arguments.get("agent_type") != task_name:
        issues.append(f"{task_name} spawn agent_type did not match its custom role")
    if arguments.get("fork_turns") != "none":
        issues.append(f'{task_name} spawn did not use fork_turns="none"')
    message = arguments.get("message")
    if not isinstance(message, str) or not message.strip():
        issues.append(f"{task_name} spawn message was empty")
    elif expected_message is None:
        issues.append(f"{task_name} expected canonical spawn assignment was unavailable")
    elif encrypted_function_args == ["message"] or (
        encrypted_function_args in (None, [])
        and _looks_like_opaque_encrypted_message(message)
        and _assignment_digest_from_message(expected_message) is not None
    ):
        # Codex marks this schema field `with_encrypted()` and persists only
        # the provider ciphertext, so the plaintext cannot be compared
        # here. Note what does and does not follow: the child's attestation
        # proves it saw the assignment *identity*, not that this spawn message
        # carried that plaintext, and the parent holds the same digest. What
        # actually protects scope is that the child receives its canonical
        # assignment out of band (see _looks_like_opaque_encrypted_message
        # below) and is instructed to prefer it over any task payload.
        #
        # An explicit `encrypted_function_args == ["message"]` is Codex's own
        # record that it encrypted the field, written where the parent cannot
        # write, so it skips the structure check. codex-cli 0.171 never writes
        # it (only the tool schema is marked); the branch is kept for forward
        # compatibility.
        pass
    elif encrypted_function_args not in (None, []):
        issues.append(
            f"{task_name} spawn encrypted unexpected arguments instead of only message"
        )
    elif _canonical_spawn_contract(message) != _canonical_spawn_contract(expected_message):
        issues.append(f"{task_name} spawn message did not match its canonical assignment")
    return issues


# A Fernet token's fixed framing: version (1) + timestamp (8) + IV (16) +
# HMAC-SHA256 (32). What remains is AES-CBC ciphertext in whole 16-byte blocks.
_FERNET_VERSION = b"\x80"
_FERNET_FRAMING_BYTES = 57
_AES_BLOCK_BYTES = 16


def _looks_like_opaque_encrypted_message(message: str) -> bool:
    """Whether a persisted spawn message has the structure of a Fernet token.

    codex-cli 0.171 stores the message as provider ciphertext without marking
    the spawn `function_call`: it has no `encrypted_function_args`. The
    explicit markers are the `"encrypted": true` flag on the `spawn_agent`
    tool schema and the child's inbound `encrypted_content` part, and this
    validator reads neither record. This check is therefore what accepts a
    genuine spawn. Both tokens in `tests/fixtures/codex-0.171-v2-review` are
    URL-safe base64, one padded and one needing no padding, and decode to
    3001 and 3033 bytes: version byte 0x80, timestamp, IV and HMAC (57 bytes
    in all) around 184 and 186 AES blocks.

    The token must be base64url, with or without its `=` padding; decode to
    that version byte; and leave at least one whole AES block once the framing
    is removed. Prose, base64 of other bytes, and most truncations fail and
    fall through to the canonical-contract comparison, which then reports the
    lens. A truncation by a whole number of blocks keeps the structure; only
    the provider's HMAC key can detect it. If the provider changed its format,
    every lens would fail that comparison loudly rather than pass silently.

    This is a structure check, not proof of encryption: a parent could still
    present crafted bytes in this shape. The defence that matters is
    elsewhere: each child receives its canonical assignment out of band,
    through the per-run agent definition Dobby writes into the child's private
    runtime, so a substituted spawn message cannot change what a reviewer
    reviews.
    """
    if re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", message) is None:
        return False
    data = message.rstrip("=")
    try:
        token = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    except binascii.Error:
        return False
    ciphertext_bytes = len(token) - _FERNET_FRAMING_BYTES
    return (
        token[:1] == _FERNET_VERSION
        and ciphertext_bytes > 0
        and ciphertext_bytes % _AES_BLOCK_BYTES == 0
    )


def _canonical_spawn_contract(message: str) -> tuple[str, str, object] | None:
    """Return the stable, scope-bearing portion of a child assignment.

    Codex may make harmless whitespace or prose changes when it copies a long
    spawn message into a tool call. Bind validation to the fixed role/lens
    markers and the complete canonical assignment object instead of brittle
    byte equality across the explanatory requirements that follow it.
    """
    lines = message.splitlines()
    prefix = "Canonical assignment JSON: "
    if len(lines) < 3 or not lines[2].startswith(prefix):
        return None
    try:
        assignment = json.loads(lines[2][len(prefix) :])
    except json.JSONDecodeError:
        return None
    if not isinstance(assignment, dict):
        return None
    return lines[0], lines[1], assignment


def _assignment_digest_from_message(message: str) -> str | None:
    prefix = "Canonical assignment SHA-256: "
    matches = [line[len(prefix) :] for line in message.splitlines() if line.startswith(prefix)]
    if len(matches) != 1 or re.fullmatch(r"[0-9a-f]{64}", matches[0]) is None:
        return None
    return matches[0]


# The only record shapes _review_rollout_evidence reads. Everything else in a
# rollout — reasoning traces, streaming deltas, token counts — is discarded at
# parse time: it is the bulk of the file and nothing downstream looks at it.
# Keep this in step with the consumption sites in _review_rollout_evidence.
_CONSUMED_ROLLOUT_RECORD_TYPES = frozenset({"session_meta", "turn_context"})
_CONSUMED_ROLLOUT_PAYLOAD_TYPES = {
    "response_item": frozenset(
        {"function_call", "function_call_output", "agent_message"}
    ),
    "event_msg": frozenset({"task_complete"}),
}


def _sub_agent_activity(item: dict[str, object]) -> dict[str, object] | None:
    """The sub-agent activity a rollout record carries, in either persisted shape.

    Codex emits each v2 child start as an ``ItemCompleted`` event holding a
    ``SubAgentActivity`` turn item, then derives a legacy
    ``sub_agent_activity`` event from it. The rollout policy persists exactly
    one of the two: paginated-history threads, which codex exec starts
    whenever the local state DB is available, keep the ``item_completed``
    record; legacy-history threads keep the ``sub_agent_activity`` event.
    Both carry ``kind``, ``agent_path`` and ``agent_thread_id``.
    """
    if item.get("type") != "event_msg":
        return None
    payload = item.get("payload")
    if not isinstance(payload, dict):
        return None
    if payload.get("type") == "sub_agent_activity":
        return payload
    if payload.get("type") != "item_completed":
        return None
    activity = payload.get("item")
    if isinstance(activity, dict) and activity.get("type") == "SubAgentActivity":
        return activity
    return None


def _is_consumed_rollout_record(item: dict[str, object]) -> bool:
    kind = item.get("type")
    if not isinstance(kind, str):
        return False
    if kind in _CONSUMED_ROLLOUT_RECORD_TYPES:
        return True
    # Only the SubAgentActivity items: the other `item_completed` records are
    # the transcript itself (messages, reasoning, command output).
    if _sub_agent_activity(item) is not None:
        return True
    allowed = _CONSUMED_ROLLOUT_PAYLOAD_TYPES.get(kind)
    if allowed is None:
        return False
    payload = item.get("payload")
    if not isinstance(payload, dict):
        return False
    payload_type = payload.get("type")
    return isinstance(payload_type, str) and payload_type in allowed


def _review_rollout_evidence(
    codex_home: Path,
    agents,
    expected_spawn_messages: Mapping[str, str],
    *,
    allow_truncated_tail: bool = False,
) -> ReviewRolloutEvidence:
    definitions = selected_review_agent_definitions(agents)
    expected_tasks = {definition.codex_name: definition for definition in definitions}
    rollout_root = codex_home / "sessions"
    records: list[tuple[dict[str, object], list[dict[str, object]], str]] = []
    read_issues: list[str] = []

    for rollout_path in sorted(rollout_root.glob("**/*.jsonl")):
        items: list[dict[str, object]] = []
        # Whether the file holds anything at all, rather than whether anything
        # *parsed*. Under `allow_truncated_tail` a session whose only line is a
        # truncated `session_meta` parses to nothing, and keying the rule below
        # on parsed records would skip it silently — exactly the unaccountable
        # session the rule exists to catch.
        has_content = False
        # Streamed rather than read whole: a multi-lens review with
        # history.persistence=save-all can write hundreds of MB of JSONL, and
        # holding the file text, its split lines, and the parsed items at once
        # tripled peak memory for no benefit. Only the parsed items are needed.
        try:
            with rollout_path.open("r", encoding="utf-8") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    if raw_line.strip():
                        has_content = True
                    # A line without a trailing newline can only be the final
                    # line, which is how a truncated rollout tail presents.
                    complete = raw_line.endswith(("\n", "\r"))
                    try:
                        item = json.loads(raw_line)
                    except json.JSONDecodeError:
                        if allow_truncated_tail and not complete:
                            continue
                        read_issues.append(
                            f"Codex rollout {rollout_path.name} has invalid JSON on line {line_number}"
                        )
                        continue
                    if isinstance(item, dict) and _is_consumed_rollout_record(item):
                        items.append(item)
        except OSError as exc:
            read_issues.append(f"could not read Codex rollout {rollout_path.name}: {exc}")
            continue
        metadata = next(
            (
                item.get("payload")
                for item in items
                if item.get("type") == "session_meta"
                and isinstance(item.get("payload"), dict)
            ),
            None,
        )
        if isinstance(metadata, dict):
            records.append((metadata, items, rollout_path.name))
        elif has_content:
            # `codex_home` is this run's private runtime, so every rollout under
            # it belongs to this run and must be accounted for as either the
            # root or one expected child. Skipping a file whose `session_meta`
            # is missing or malformed failed *open*: an extra or nested child
            # session could avoid classification entirely and still leave
            # `manifest_validated` true. A file with no content at all is not
            # evidence of a session — Codex can create a rollout before writing
            # to it — so only a non-empty one is an issue.
            read_issues.append(
                f"Codex rollout {rollout_path.name} has no readable session metadata"
            )

    root_records = [
        record
        for record in records
        if record[0].get("originator") == "codex_exec"
        and record[0].get("thread_source") == "user"
        and record[0].get("source") == "exec"
    ]
    if len(root_records) != 1:
        issue = (
            "Codex session rollout evidence is unavailable"
            if not root_records
            else f"Codex session rollout evidence has {len(root_records)} root sessions; expected exactly 1"
        )
        return ReviewRolloutEvidence(
            collected=False,
            agents=tuple(
                ReviewRolloutAgentEvidence(
                    review_agent=definition.review_agent.value,
                    task_name=definition.codex_name,
                    agent_role=definition.codex_name,
                    spawn_attempt_count=0,
                    started_count=0,
                    child_thread_ids=(),
                    child_roles=(),
                    delivered_count=0,
                    child_result=None,
                    terminal_event_count=0,
                )
                for definition in definitions
            ),
            validation_issues=tuple([*read_issues, issue]),
        )

    root_metadata, root_items, _root_rollout_name = root_records[0]
    root_thread_id = root_metadata.get("id")
    if not isinstance(root_thread_id, str) or not root_thread_id:
        read_issues.append("Codex root rollout omitted its thread id")
        root_thread_id = ""
    root_multi_agent_versions: list[object] = []
    for item in root_items:
        payload = item.get("payload")
        if item.get("type") == "turn_context" and isinstance(payload, dict):
            root_multi_agent_versions.append(payload.get("multi_agent_version"))
    if "v3" in root_multi_agent_versions:
        # codex-cli 0.174 honours a model catalog's tool version over
        # features.multi_agent_v2 (Config::multi_agent_version_override), and
        # no config key pins v2 again. v3 runs on the same runtime with other
        # tools (stop_agent for interrupt_agent), so say which, rather than
        # leave a generic mode mismatch.
        read_issues.append(
            "Codex chose multi-agent v3 for this model, which Dobby does not verify yet; "
            "rerun the review with a model whose Codex catalog entry uses multi-agent v2"
        )
    elif not root_multi_agent_versions or any(
        version != "v2" for version in root_multi_agent_versions
    ):
        rendered_versions = ", ".join(
            sorted(
                "<missing>" if version is None else str(version)
                for version in root_multi_agent_versions
            )
        ) or "<none>"
        read_issues.append(
            "Codex root rollout did not prove multi-agent v2 execution; "
            f"observed turn-context versions: {rendered_versions}"
        )

    spawn_attempts: list[str] = []
    spawn_call_ids: dict[str, str] = {}
    spawn_output_task_names: dict[str, list[str | None]] = {}
    spawn_contract_issues: dict[str, list[str]] = {}
    attestation_issues: dict[str, list[str]] = {}
    started_paths: list[str] = []
    started_thread_ids: dict[str, list[str | None]] = {}
    collaboration_calls: dict[str, str] = {}
    parent_messages: list[tuple[str, str]] = []
    unexpected_parent_calls: list[str] = []
    delivered_payloads: dict[str, set[str]] = {}
    delivered_results: dict[str, dict[str, WorkerResult]] = {}
    delivered_mutation_paths: dict[str, set[str]] = {}
    delivered_file_diffs: set[str] = set()

    def remember_delivered_result(agent_path: str, delivered_payload: str) -> None:
        delivered_payloads.setdefault(agent_path, set()).add(delivered_payload)
        mutation_paths, has_file_diffs = child_reported_mutations(delivered_payload)
        delivered_mutation_paths.setdefault(agent_path, set()).update(mutation_paths)
        if has_file_diffs:
            delivered_file_diffs.add(agent_path)
        delivered_result = _strict_child_worker_result(delivered_payload)
        if delivered_result is None:
            return
        delivered_results.setdefault(agent_path, {})[
            delivered_payload
        ] = delivered_result

    for item in root_items:
        payload = item.get("payload")
        if not isinstance(payload, dict):
            continue
        if item.get("type") == "response_item" and payload.get("type") == "function_call":
            call_id = payload.get("call_id")
            call_name = payload.get("name")
            if isinstance(call_id, str) and isinstance(call_name, str):
                collaboration_calls[call_id] = call_name
            collaboration_name = call_name if isinstance(call_name, str) else ""
            if collaboration_name in _PARENT_MESSAGE_CALLS:
                # Attributed to a lens once every child session is known,
                # because `target` may name the child's thread id.
                target = _parent_message_target(payload.get("arguments"))
                if target is None:
                    read_issues.append(f"v2 parent {collaboration_name} named no parseable target")
                else:
                    parent_messages.append((collaboration_name, target))
                continue
            if (
                payload.get("namespace") == "collaboration"
                and collaboration_name not in _PARENT_COLLABORATION_CALLS
            ):
                unexpected_parent_calls.append(str(call_name))
                continue
            if payload.get("name") != "spawn_agent":
                continue
            raw_arguments = payload.get("arguments")
            if not isinstance(raw_arguments, str):
                read_issues.append("v2 spawn attempt omitted string arguments")
                continue
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                read_issues.append("v2 spawn attempt contained malformed JSON arguments")
                continue
            task_name = arguments.get("task_name") if isinstance(arguments, dict) else None
            if isinstance(task_name, str) and task_name:
                spawn_attempts.append(task_name)
                if isinstance(call_id, str):
                    spawn_call_ids[call_id] = task_name
                definition = expected_tasks.get(task_name)
                if definition is not None:
                    spawn_contract_issues.setdefault(task_name, []).extend(
                        _spawn_contract_validation_issues(
                            arguments,
                            definition,
                            expected_spawn_messages.get(task_name),
                            payload.get("encrypted_function_args"),
                        )
                    )
            else:
                read_issues.append("v2 spawn attempt omitted a valid task_name")
            continue
        if item.get("type") == "response_item" and payload.get("type") == "function_call_output":
            call_id = payload.get("call_id")
            raw_output = payload.get("output")
            if isinstance(call_id, str) and call_id in spawn_call_ids:
                observed_name = None
                if isinstance(raw_output, str):
                    try:
                        parsed_output = json.loads(raw_output)
                    except json.JSONDecodeError:
                        parsed_output = None
                    if isinstance(parsed_output, dict) and isinstance(
                        parsed_output.get("task_name"), str
                    ):
                        observed_name = parsed_output["task_name"]
                spawn_output_task_names.setdefault(spawn_call_ids[call_id], []).append(observed_name)
            if (
                not isinstance(call_id, str)
                or collaboration_calls.get(call_id) != "list_agents"
                or not isinstance(raw_output, str)
            ):
                continue
            try:
                list_output = json.loads(raw_output)
            except json.JSONDecodeError:
                continue
            listed_agents = list_output.get("agents") if isinstance(list_output, dict) else None
            if not isinstance(listed_agents, list):
                continue
            for listed_agent in listed_agents:
                if not isinstance(listed_agent, dict):
                    continue
                agent_path = listed_agent.get("agent_name")
                agent_status = listed_agent.get("agent_status")
                completed_payload = (
                    agent_status.get("completed")
                    if isinstance(agent_status, dict)
                    else None
                )
                if isinstance(agent_path, str) and isinstance(completed_payload, str):
                    remember_delivered_result(agent_path, completed_payload)
            continue
        activity = _sub_agent_activity(item)
        if activity is not None:
            agent_path = activity.get("agent_path")
            if activity.get("kind") == "started" and isinstance(agent_path, str):
                started_paths.append(agent_path)
                agent_thread_id = activity.get("agent_thread_id")
                started_thread_ids.setdefault(agent_path, []).append(
                    agent_thread_id if isinstance(agent_thread_id, str) else None
                )
            continue
        if item.get("type") == "response_item" and payload.get("type") == "agent_message":
            author = payload.get("author")
            recipient = payload.get("recipient")
            content = payload.get("content")
            if not isinstance(author, str) or recipient != "/root" or not isinstance(content, list):
                continue
            text_parts = [
                part.get("text")
                for part in content
                if isinstance(part, dict)
                and part.get("type") == "input_text"
                and isinstance(part.get("text"), str)
            ]
            delivered_text = "".join(text_parts)
            if not delivered_text.startswith("Message Type: FINAL_ANSWER\n"):
                continue
            marker = "\nPayload:\n"
            if marker in delivered_text:
                remember_delivered_result(author, delivered_text.split(marker, 1)[1])

    child_records: dict[str, list[tuple[dict[str, object], list[dict[str, object]]]]] = {}
    unexpected_child_paths: list[str] = []
    root_metadata_ids = {id(record[0]) for record in root_records}
    for metadata, items, rollout_name in records:
        # Exactly one root record exists by this point; it legitimately carries
        # no `subagent.thread_spawn`. Every *other* session in this run's
        # private runtime must identify itself as an expected child, so a
        # malformed or absent spawn identity is counted as an unexpected
        # session rather than skipped. Skipping let an unaccounted child session
        # pass while `manifest_validated` stayed true.
        if id(metadata) in root_metadata_ids:
            continue
        source = metadata.get("source")
        subagent = source.get("subagent") if isinstance(source, dict) else None
        thread_spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
        agent_path = thread_spawn.get("agent_path") if isinstance(thread_spawn, dict) else None
        if not isinstance(agent_path, str):
            session_id = metadata.get("id")
            unexpected_child_paths.append(
                f"<unidentified session {session_id}>"
                if isinstance(session_id, str) and session_id
                # Distinct per file: these are later de-duplicated through a
                # set, so a shared placeholder would collapse several
                # unaccounted sessions into a single reported entry.
                else f"<unidentified session in {rollout_name}>"
            )
            continue
        if thread_spawn.get("parent_thread_id") != root_thread_id:
            unexpected_child_paths.append(agent_path)
            continue
        child_records.setdefault(agent_path, []).append((metadata, items))

    expected_paths = {f"/root/{task_name}" for task_name in expected_tasks}
    unexpected_attempts = sorted(set(spawn_attempts) - set(expected_tasks))
    unexpected_started = sorted(set(started_paths) - expected_paths)
    unexpected_children = sorted((set(child_records) - expected_paths) | set(unexpected_child_paths))
    if unexpected_attempts:
        read_issues.append("unexpected v2 spawn attempts: " + ", ".join(unexpected_attempts))
    # A raw excess spawn count is deliberately *not* a global issue. Every way
    # the count can exceed the selected lenses is already attributed more
    # precisely: a spawn of a task Dobby never selected is `unexpected_attempts`
    # above, a spawn whose arguments could not be parsed already appended its
    # own read issue where it was read, and a *duplicate* spawn of a selected
    # lens is a per-lens integrity failure raised by `_rollout_validation_issues`
    # (`spawn_attempt_count > 1`). Quarantining globally here contradicted
    # docs/internals/review-evidence.md and discarded the independently verified findings of every lens
    # that was spawned exactly once and delivered normally.
    if unexpected_started:
        read_issues.append("unexpected v2 started tasks: " + ", ".join(unexpected_started))
    if unexpected_children:
        read_issues.append("unexpected or nested v2 child sessions: " + ", ".join(unexpected_children))
    if unexpected_parent_calls:
        read_issues.append(
            "unexpected v2 parent collaboration calls: " + ", ".join(sorted(set(unexpected_parent_calls)))
        )
    # Narrowed lens by lens below; whatever no selected lens claims is global.
    unattributed_messages = list(parent_messages)

    evidence_agents: list[ReviewRolloutAgentEvidence] = []
    for definition in definitions:
        task_name = definition.codex_name
        agent_path = f"/root/{task_name}"
        matching_children = child_records.get(agent_path, [])
        child_thread_ids: list[str] = []
        child_roles: list[str | None] = []
        child_multi_agent_versions: list[str | None] = []
        nested_collaboration_calls: list[str] = []
        child_results: list[WorkerResult] = []
        terminal_event_count = 0
        reported_mutation_paths: set[str] = set(
            delivered_mutation_paths.get(agent_path, set())
        )
        reported_file_diffs = agent_path in delivered_file_diffs
        for metadata, items in matching_children:
            thread_id = metadata.get("id")
            if isinstance(thread_id, str) and thread_id:
                child_thread_ids.append(thread_id)
            source = metadata.get("source")
            subagent = source.get("subagent") if isinstance(source, dict) else None
            thread_spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
            agent_role = thread_spawn.get("agent_role") if isinstance(thread_spawn, dict) else None
            child_roles.append(agent_role if isinstance(agent_role, str) else None)
            multi_agent_version = metadata.get("multi_agent_version")
            child_multi_agent_versions.append(
                multi_agent_version if isinstance(multi_agent_version, str) else None
            )
            for item in items:
                payload = item.get("payload")
                if (
                    item.get("type") == "response_item"
                    and isinstance(payload, dict)
                    and payload.get("type") == "function_call"
                    and _is_collaboration_call(payload)
                ):
                    nested_collaboration_calls.append(str(payload.get("name")))
                if (
                    item.get("type") == "event_msg"
                    and isinstance(payload, dict)
                    and payload.get("type") == "task_complete"
                    and isinstance(payload.get("last_agent_message"), str)
                ):
                    terminal_event_count += 1
                    mutation_paths, has_file_diffs = child_reported_mutations(
                        payload["last_agent_message"]
                    )
                    reported_mutation_paths.update(mutation_paths)
                    reported_file_diffs = reported_file_diffs or has_file_diffs
                    child_result = _strict_child_worker_result(
                        payload["last_agent_message"]
                    )
                    if child_result is not None:
                        child_results.append(child_result)

        # Every name a root message call can use for this lens's child: its
        # relative and canonical task names and its thread id, from the child
        # session or its start record.
        lens_targets = {
            task_name,
            agent_path,
            *child_thread_ids,
            *started_thread_ids.get(agent_path, []),
        }
        parent_message_calls = [name for name, target in parent_messages if target in lens_targets]
        unattributed_messages = [
            message for message in unattributed_messages if message[1] not in lens_targets
        ]

        # Count distinct *results*, not distinct payload bytes. review.md asks
        # the parent to observe both the child's FINAL_ANSWER message and the
        # completed payload from list_agents, so the same result legitimately
        # arrives twice. A one-byte formatting difference between those two
        # copies used to read as a second delivery, which is an integrity
        # failure, and quarantined a review in which every lens had succeeded.
        # Payloads that did not parse stay counted individually: an unreadable
        # delivery is not evidence of the same result.
        delivered_result_map = delivered_results.get(agent_path, {})
        distinct_delivered = {
            result.model_dump_json() for result in delivered_result_map.values()
        }
        unparsed_deliveries = len(
            delivered_payloads.get(agent_path, set())
        ) - len(delivered_result_map)
        final_delivery_count = len(distinct_delivered) + max(0, unparsed_deliveries)
        matched_child_result = (
            child_results[0]
            if len(child_results) == 1
            and final_delivery_count == 1
            and child_results[0].model_dump_json() in distinct_delivered
            else None
        )
        expected_digest = _assignment_digest_from_message(
            expected_spawn_messages.get(task_name, "")
        )
        if matched_child_result is not None:
            attested_child_result = result_with_verified_assignment_attestation(
                matched_child_result,
                expected_digest,
            )
            if attested_child_result is None:
                attestation_issues.setdefault(task_name, []).append(
                    f"{task_name} child result did not attest its canonical assignment"
                )
            matched_child_result = attested_child_result
        evidence_agents.append(
            ReviewRolloutAgentEvidence(
                review_agent=definition.review_agent.value,
                task_name=task_name,
                agent_role=task_name,
                spawn_attempt_count=spawn_attempts.count(task_name),
                started_count=started_paths.count(agent_path),
                child_thread_ids=tuple(child_thread_ids),
                child_roles=tuple(child_roles),
                delivered_count=final_delivery_count,
                child_result=matched_child_result,
                spawn_contract_issues=tuple(
                    spawn_contract_issues.get(task_name, [])
                ),
                attestation_issues=tuple(attestation_issues.get(task_name, [])),
                child_multi_agent_versions=tuple(child_multi_agent_versions),
                started_thread_ids=tuple(started_thread_ids.get(agent_path, [])),
                terminal_event_count=terminal_event_count,
                reported_mutation_paths=tuple(sorted(reported_mutation_paths)),
                reported_file_diffs=reported_file_diffs,
                spawn_output_task_names=tuple(spawn_output_task_names.get(task_name, [])),
                nested_collaboration_calls=tuple(nested_collaboration_calls),
                parent_message_calls=tuple(parent_message_calls),
            )
        )

    # A message call that reached no selected lens went to a child Dobby did
    # not ask for, or to nothing it can identify, as an unselected spawn does.
    if unattributed_messages:
        read_issues.append(
            "v2 parent messages named no selected review agent: "
            + ", ".join(f"{name} to {target}" for name, target in unattributed_messages)
        )

    return ReviewRolloutEvidence(
        collected=True,
        agents=tuple(evidence_agents),
        validation_issues=tuple(read_issues),
    )


class RolloutIssues(NamedTuple):
    """Per-lens rollout deviations, split by what they actually prove.

    ``integrity`` issues mean this lens's evidence chain cannot be trusted:
    a child Dobby did not ask for, or one that did something a read-only
    reviewer must never do. The lens is excluded entirely and the manifest is
    not validated, but the other lenses keep their verified findings.

    ``coverage`` issues mean one lens simply did not deliver usable output.
    ``observed_status`` already demotes such a lens to ``failed``, and
    ``_review_worker_result_from_rollouts`` only ever reconstructs findings
    from ``completed``/``partial`` lenses, so a non-delivering lens cannot
    inject anything into the caller-visible response.
    """

    integrity: list[str]
    coverage: list[str]


def _rollout_validation_issues(evidence: ReviewRolloutAgentEvidence) -> RolloutIssues:
    integrity: list[str] = []
    coverage: list[str] = []

    # Duplicates mean something ran that Dobby never asked for, so they stay
    # integrity failures. Zero of anything just means this lens produced
    # nothing, which the coverage summary below reports.
    if evidence.spawn_attempt_count > 1:
        integrity.append(
            f"{evidence.task_name} has {evidence.spawn_attempt_count} rollout spawn attempts; expected 1"
        )
    # How the lens was spawned is an isolation guarantee, not coverage: a
    # wrong agent_type, a fork_turns other than "none", or an unexpected
    # encrypted argument shape means a child ran that Dobby did not ask for.
    integrity.extend(evidence.spawn_contract_issues)
    # A payload that does not attest its canonical assignment is discarded by
    # ``result_with_verified_assignment_attestation``, so an unattested child
    # can only cost itself its own slot. Report it, do not quarantine on it.
    coverage.extend(evidence.attestation_issues)
    if len(evidence.child_thread_ids) > 1:
        integrity.append(
            f"{evidence.task_name} has {len(evidence.child_thread_ids)} child sessions; expected at most 1"
        )
    if evidence.started_count > 1:
        integrity.append(
            f"{evidence.task_name} has {evidence.started_count} started events; expected at most 1"
        )
    # A start naming another thread contradicts the session that exists. A
    # start with no session at all is a lens that did not deliver, reported
    # below as coverage loss.
    if evidence.start_contradicts_child_session:
        integrity.append(
            f"{evidence.task_name} started-event thread ids do not match its child session"
        )
    if evidence.terminal_event_count > 1:
        integrity.append(
            f"{evidence.task_name} has {evidence.terminal_event_count} terminal events; expected at most 1"
        )
    if evidence.delivered_count > 1:
        integrity.append(
            f"{evidence.task_name} has {evidence.delivered_count} delivered results; expected at most 1"
        )
    if evidence.reported_mutation_paths:
        integrity.append(
            f"{evidence.task_name} review child reported file changes: "
            + ", ".join(evidence.reported_mutation_paths)
        )
    if evidence.reported_file_diffs:
        integrity.append(f"{evidence.task_name} review child returned non-empty file_diffs")
    if evidence.nested_collaboration_calls:
        integrity.append(
            f"{evidence.task_name} review child attempted collaboration: "
            + ", ".join(evidence.nested_collaboration_calls)
        )
    if evidence.parent_message_calls:
        integrity.append(
            f"{evidence.task_name} received parent content after its spawn: "
            + ", ".join(evidence.parent_message_calls)
        )
    if evidence.child_roles and evidence.child_roles != (evidence.agent_role,):
        rendered_roles = ", ".join(role or "<missing>" for role in evidence.child_roles)
        integrity.append(
            f"{evidence.task_name} child role mismatch: expected {evidence.agent_role}; "
            f"observed {rendered_roles}"
        )
    if evidence.child_multi_agent_versions and evidence.child_multi_agent_versions != ("v2",):
        rendered_versions = ", ".join(
            version or "<missing>" for version in evidence.child_multi_agent_versions
        )
        integrity.append(
            f"{evidence.task_name} child multi-agent mode mismatch: expected verified v2; "
            f"observed {rendered_versions}"
        )
    expected_output = (f"/root/{evidence.task_name}",)
    if evidence.spawn_output_task_names and evidence.spawn_output_task_names != expected_output:
        integrity.append(
            f"{evidence.task_name} spawn output did not match its child path"
        )

    if evidence.observed_status == ReviewAgentExecutionStatus.FAILED:
        missing_or_mismatched: list[str] = []
        if evidence.spawn_attempt_count != 1:
            missing_or_mismatched.append(f"spawn_attempts={evidence.spawn_attempt_count}")
        if evidence.started_count not in (0, 1):
            missing_or_mismatched.append(f"started_events={evidence.started_count}")
        if len(evidence.child_thread_ids) != 1:
            missing_or_mismatched.append(f"child_sessions={len(evidence.child_thread_ids)}")
        if evidence.start_contradicts_child_session:
            missing_or_mismatched.append("started_child_thread_match=false")
        if evidence.child_roles != (evidence.agent_role,):
            missing_or_mismatched.append("expected_child_role=false")
        if not evidence.child_identity_valid:
            missing_or_mismatched.append("verified_child_identity=false")
        if evidence.delivered_count != 1:
            missing_or_mismatched.append(f"final_deliveries={evidence.delivered_count}")
        if evidence.terminal_event_count != 1:
            missing_or_mismatched.append(f"terminal_events={evidence.terminal_event_count}")
        if evidence.child_result is None:
            missing_or_mismatched.append("matching_terminal_result=false")
        detail = " (" + ", ".join(missing_or_mismatched) + ")" if missing_or_mismatched else ""
        coverage.append(f"{evidence.task_name} delivered no usable review result{detail}")
    return RolloutIssues(integrity=integrity, coverage=coverage)


_NO_DELIVERED_RESULT = "No usable delivered child result was recorded in Codex session rollouts."


def _verified_agent_summary(agent: ReviewRolloutAgentEvidence) -> str:
    """Return a per-agent manifest summary that never carries failed prose.

    ``child_result`` can be populated for a lens whose evidence still failed —
    a spawn that used the wrong role or fork policy, for instance. Keying the
    summary on the payload's mere existence let that child's own words reach
    the caller through ``review_details`` even though its findings were
    excluded everywhere else.
    """
    if (
        agent.child_result is None
        or agent.observed_status == ReviewAgentExecutionStatus.FAILED
    ):
        return _NO_DELIVERED_RESULT
    return agent.child_result.summary


def _review_worker_result_from_rollouts(
    evidence: ReviewRolloutEvidence,
    *,
    parent_result_missing: bool,
) -> WorkerResult | None:
    if not evidence.collected or evidence.validation_issues:
        return None
    usable_agents = [
        agent
        for agent in evidence.agents
        if agent.observed_status
        in {ReviewAgentExecutionStatus.COMPLETED, ReviewAgentExecutionStatus.PARTIAL}
        and agent.child_result is not None
    ]
    if not usable_agents:
        return None

    important_facts: list[str] = []
    next_steps: list[str] = []
    warnings = (
        [
            "Review parent did not return final structured output; Dobby recovered independently "
            "delivered child results from Codex session rollouts."
        ]
        if parent_result_missing
        else []
    )
    for agent in usable_agents:
        assert agent.child_result is not None
        # Say which lens found each one, as a Gemini review does.
        label = REVIEW_AGENT_DEFINITIONS[ReviewAgent(agent.review_agent)].label
        important_facts = _merge_preserving_order(
            important_facts,
            [f"[{label}] {fact}" for fact in agent.child_result.important_facts],
        )
        next_steps = _merge_preserving_order(next_steps, agent.child_result.next_steps)
        warnings = _merge_preserving_order(warnings, agent.child_result.warnings)

    statuses = [agent.observed_status for agent in evidence.agents]
    completeness = (
        Completeness.FULL
        if all(status == ReviewAgentExecutionStatus.COMPLETED for status in statuses)
        else Completeness.PARTIAL
    )
    summary = (
        "Review parent did not return final JSON; recovered independently verified findings "
        if parent_result_missing
        else "Multi-agent review returned independently verified findings "
    )
    return WorkerResult(
        summary=summary
        + f"from {len(usable_agents)}/{len(evidence.agents)} delivered v2 child results.",
        completeness=completeness,
        important_facts=important_facts,
        next_steps=next_steps,
        files_changed=[],
        warnings=warnings,
        file_diffs=[],
    )


def _salvaged_review_worker_result_from_rollouts(
    evidence: ReviewRolloutEvidence,
) -> WorkerResult | None:
    return _review_worker_result_from_rollouts(
        evidence,
        parent_result_missing=True,
    )


def _verified_review_worker_result_from_rollouts(
    evidence: ReviewRolloutEvidence,
) -> WorkerResult:
    if not evidence.collected or evidence.validation_issues:
        return _quarantined_review_worker_result()
    result = _review_worker_result_from_rollouts(
        evidence,
        parent_result_missing=False,
    )
    if result is not None:
        return result

    # Only blocked or failed children: report that without accepting
    # parent-authored prose as findings.
    return WorkerResult(
        summary="Multi-agent review produced no independently verified usable child results.",
        completeness=Completeness.BLOCKED,
        important_facts=[],
        next_steps=[],
        files_changed=[],
        warnings=_merge_preserving_order(
            [],
            [
                warning
                for agent in evidence.agents
                if agent.child_result is not None
                and agent.observed_status != ReviewAgentExecutionStatus.FAILED
                for warning in agent.child_result.warnings
            ],
        ),
        file_diffs=[],
    )


def _quarantined_review_worker_result() -> WorkerResult:
    return WorkerResult(
        summary="Multi-agent review evidence failed validation; no findings were returned.",
        completeness=Completeness.BLOCKED,
        important_facts=[],
        next_steps=[],
        files_changed=[],
        warnings=[],
        file_diffs=[],
    )


def _review_execution_diagnostics(
    agents,
    rollout_evidence: ReviewRolloutEvidence,
) -> ReviewExecutionDiagnostics:
    """The review's manifest and validation, derived from the rollouts alone.

    A global evidence failure (an unaccountable session, a root that never
    proved v2 mode, unreadable rollouts) leaves no manifest: no lens's
    evidence can be trusted. Otherwise each selected lens is reported with
    the status its own evidence proves, its integrity issues invalidate the
    manifest, and a lens that delivered nothing is lost coverage.
    """
    expected_agents = tuple(
        definition.review_agent.value for definition in selected_review_agent_definitions(agents)
    )
    execution_evidence = (
        ReviewExecutionEvidence.CODEX_SESSION_ROLLOUTS if rollout_evidence.collected else None
    )
    if not rollout_evidence.collected or rollout_evidence.validation_issues:
        return ReviewExecutionDiagnostics(
            expected_agents=expected_agents,
            manifest=None,
            execution_evidence=execution_evidence,
            validation_issues=tuple(rollout_evidence.validation_issues),
            completed_count=0,
            partial_count=0,
            blocked_count=0,
            failed_count=0,
        )
    integrity: list[str] = []
    coverage: list[str] = []
    for agent in rollout_evidence.agents:
        lens_issues = _rollout_validation_issues(agent)
        integrity.extend(lens_issues.integrity)
        coverage.extend(lens_issues.coverage)
    statuses = [agent.observed_status for agent in rollout_evidence.agents]
    return ReviewExecutionDiagnostics(
        expected_agents=expected_agents,
        manifest=ReviewExecutionManifest(
            protocol=ReviewOrchestrationProtocol.MULTI_AGENT_V2,
            agents=[
                ReviewAgentExecution(
                    review_agent=agent.review_agent,
                    task_name=agent.task_name,
                    status=agent.observed_status,
                    summary=_verified_agent_summary(agent),
                )
                for agent in rollout_evidence.agents
            ],
        ),
        execution_evidence=execution_evidence,
        validation_issues=tuple(integrity),
        completed_count=statuses.count(ReviewAgentExecutionStatus.COMPLETED),
        partial_count=statuses.count(ReviewAgentExecutionStatus.PARTIAL),
        blocked_count=statuses.count(ReviewAgentExecutionStatus.BLOCKED),
        failed_count=statuses.count(ReviewAgentExecutionStatus.FAILED),
        coverage_issues=tuple(coverage),
    )
