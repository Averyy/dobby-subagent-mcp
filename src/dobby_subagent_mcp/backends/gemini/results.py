"""Reading an ``agy`` stream into a verified worker result."""

from __future__ import annotations

from dataclasses import dataclass
import json

from dobby_subagent_mcp.jsonl import parse_jsonl_text
from dobby_subagent_mcp.models import SESSION_ID_PATTERN, StopReason, TokenUsage, WorkerResult
from dobby_subagent_mcp.result_contract import _strict_worker_result
from dobby_subagent_mcp.run_usage import add_tokens, token_count, without_inherited


@dataclass(frozen=True)
class ContinuedConversation:
    """The conversation a continue_run follow-up resumed with ``--conversation``."""

    conversation_id: str
    # The conversation's token total when the continued run ended; None when it reported none.
    usage: TokenUsage | None


@dataclass(frozen=True)
class GeminiOutcome:
    worker_result: WorkerResult | None
    error: str | None
    stop_reason: StopReason | None
    denied_actions: tuple[str, ...]
    sandbox_violations: tuple[str, ...]
    # From the result event's ``usage``, whatever its status; None without one.
    # agy reports a resumed conversation's usage for the whole conversation, so
    # a follow-up's is what is left after the continued run's total, and None
    # when that cannot be told.
    tokens: TokenUsage | None = None
    # The conversation the first ``init`` event named, when it is a well-formed
    # id and, for a follow-up, the one it resumed; None otherwise.
    conversation_id: str | None = None
    # The run reached a ``result`` event: agy ended a turn.
    result_seen: bool = False
    # The result's own ``usage``, the whole conversation's total at the end of
    # this run, which the next follow-up takes off its own.
    conversation_tokens: TokenUsage | None = None


def agy_usage_tokens(usage: object) -> TokenUsage | None:
    """An agy usage object as ``TokenUsage``; None without whole input and output counts.

    agy's ``input_tokens`` leaves out the tokens read from the prompt cache,
    which ``cache_read_tokens`` counts, so the two are added.
    """
    if not isinstance(usage, dict):
        return None
    input_tokens = token_count(usage.get("input_tokens"))
    output_tokens = token_count(usage.get("output_tokens"))
    if input_tokens is None or output_tokens is None:
        return None
    cache_read = token_count(usage.get("cache_read_tokens")) or 0
    return TokenUsage(
        input_tokens=input_tokens + cache_read,
        cached_input_tokens=cache_read,
        output_tokens=output_tokens,
        reasoning_tokens=token_count(usage.get("thinking_tokens")),
    )


def transcript_tokens(text: str) -> TokenUsage | None:
    """The tokens of every model call an agy transcript records; None when it records none.

    Each ``MODEL`` entry carries one call's counts, without a reasoning count.
    """
    calls = []
    # Only "\n" ends a JSONL record, as in the review's transcript reader.
    for line in text.split("\n"):
        try:
            entry = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(entry, dict) and entry.get("source") == "MODEL":
            tokens = agy_usage_tokens(entry)
            if tokens is not None:
                calls.append(tokens)
    return add_tokens(calls)


def conversation_id(payloads: list[dict]) -> str | None:
    """The conversation the stream's first ``init`` event names; None unless it is a lowercase UUID.

    The stream is the worker's, so the value is untrusted: it names a file
    the next follow-up restores and passes to ``--conversation``.
    """
    for payload in payloads:
        if payload.get("event") != "init":
            continue
        value = payload.get("conversation_id")
        return value if isinstance(value, str) and SESSION_ID_PATTERN.fullmatch(value) else None
    return None


def _first_step_index(payloads: list[dict]) -> int | None:
    """The ``step_index`` of the first step this stream reports; None when it reports none."""
    for payload in payloads:
        step = payload.get("step_update")
        if payload.get("event") == "step_update" and isinstance(step, dict) and type(step.get("step_index")) is int:
            return step["step_index"]
    return None


# The ``state`` agy reports on a tool step that ended well. The same step is first reported ``ACTIVE``,
# and a failed or denied one ends ``ERROR`` (events.py reads both).
_COMPLETED_STATE = "DONE"


def _finish_step(payload: dict) -> dict | None:
    """The ``step_update`` of a payload that reports a ``finish`` call; None for any other payload."""
    step = payload.get("step_update")
    if payload.get("event") != "step_update" or not isinstance(step, dict):
        return None
    info = step.get("tool_info")
    name = (info.get("name") if isinstance(info, dict) else None) or step.get("tool_name")
    return step if step.get("step_type") == "finish" or name == "finish" else None


def _finish_completed(step: dict) -> bool:
    """Whether a ``finish`` step's latest report says the call succeeded: ``DONE``, and no error on it."""
    info = step.get("tool_info")
    return step.get("state") == _COMPLETED_STATE and not (isinstance(info, dict) and info.get("error"))


def _finished_this_turn(payloads: list[dict]) -> bool:
    """Whether this stream shows a ``finish`` call that completed.

    Each report of a step names its ``step_index``, and a later one replaces
    an earlier, so a call first reported ``ACTIVE`` counts only once a later
    report of the same step says ``DONE``: one that never ends, or that ends
    ``ERROR`` (agy rejected its output, or a denial stopped it), did not
    answer. A report with no step index stands alone.
    """
    latest: dict[object, dict] = {}
    for position, payload in enumerate(payloads):
        step = _finish_step(payload)
        if step is not None:
            index = step.get("step_index")
            latest[index if type(index) is int else ("unindexed", position)] = step
    return any(_finish_completed(step) for step in latest.values())


def _answered_this_turn(payloads: list[dict], result: dict) -> bool:
    """Whether a resumed turn's ``structured_output`` came from this turn.

    A turn a permission denial ends reports an empty ``response`` but still
    carries the conversation's previous ``structured_output``, and so does one
    whose ``finish`` call failed. A follow-up therefore trusts it only when
    this stream completed a ``finish`` call, or when the final response is
    that same JSON.
    """
    if _finished_this_turn(payloads):
        return True
    response = result.get("response")
    if not isinstance(response, str) or not response.strip():
        return False
    try:
        return json.loads(response) == result.get("structured_output")
    except (ValueError, RecursionError):
        return False


def _resume_problem(payloads: list[dict], result: dict, reported: str | None, continued: ContinuedConversation) -> str | None:
    """Why a follow-up's stream does not show the conversation it asked for; None when it does.

    agy started the follow-up cold, with none of the continued run's context,
    if it ignored ``--conversation``: its first step would be step 0, and its
    ``init`` would name a new conversation. Either fails the run.
    """
    expected = continued.conversation_id
    if reported is None:
        return (
            f"agy did not report which conversation it resumed (expected {expected}), so Dobby cannot tell that "
            "this follow-up continued its session"
        )
    if reported != expected:
        return f"agy resumed conversation {reported} instead of {expected}, so this follow-up did not continue its session"
    final = result.get("conversation_id")
    if final is not None and final != expected:
        return f"agy ended in conversation {final} instead of {expected}, so this follow-up did not continue its session"
    if _first_step_index(payloads) == 0:
        return (
            f"agy started a new conversation instead of resuming {expected}: its first step was step 0, "
            "so this follow-up ran without its session"
        )
    return None


def _own_tokens(total: TokenUsage | None, continued: ContinuedConversation | None) -> TokenUsage | None:
    """What a run used, from the conversation's ``total`` at its end; None when that cannot be told."""
    if continued is None:
        return total
    if total is None or continued.usage is None:
        return None
    return without_inherited(total, continued.usage)


def _worker_result(structured: object) -> WorkerResult | None:
    if not isinstance(structured, dict):
        return None
    return _strict_worker_result(json.dumps(structured))


def _denied(result: dict) -> tuple[str, ...]:
    entries = result.get("denied_actions")
    if not isinstance(entries, list):
        return ()
    return tuple(
        dict.fromkeys(str(entry.get("action", "unknown")) for entry in entries if isinstance(entry, dict))
    )


def _violations(payloads: list[dict]) -> tuple[str, ...]:
    found: list[str] = []
    for payload in payloads:
        step = payload.get("step_update")
        if not isinstance(step, dict):
            continue
        info = step.get("tool_info")
        error = info.get("error") if isinstance(info, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        if isinstance(message, str) and message.startswith("permission check failed"):
            line = message.splitlines()[0]
            if line not in found:
                found.append(line)
    return tuple(found)


def _error_line(stderr: str) -> str | None:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("AGY_ERROR:"):
            return line
    return lines[-1] if lines else None


def read_outcome(
    stdout: str,
    stderr: str,
    exit_code: int | None,
    *,
    interrupted: bool,
    continued: ContinuedConversation | None = None,
) -> GeminiOutcome:
    """Judge one run. ``interrupted`` means Dobby stopped it (timeout or stall).

    ``continued`` is set for a continue_run follow-up, which must have resumed
    that conversation and is judged by its own turn alone.
    """
    payloads = parse_jsonl_text(stdout)
    violations = _violations(payloads)
    reported = conversation_id(payloads)
    # A follow-up that is not in the conversation it continued has no session to keep.
    kept = reported if continued is None or reported == continued.conversation_id else None
    results = [p["result"] for p in payloads if p.get("event") == "result" and isinstance(p.get("result"), dict)]
    if not results:
        if interrupted:
            # Dobby stopped it: the backend salvages what the events show.
            return GeminiOutcome(None, None, None, (), violations, conversation_id=kept)
        detail = _error_line(stderr) or "no diagnostics"
        return GeminiOutcome(
            None,
            f"agy exited ({exit_code}) without a result: {detail}",
            StopReason.ERROR,
            (),
            violations,
            conversation_id=kept,
        )
    result = results[-1]
    status = result.get("status")
    denied = _denied(result)
    conversation_tokens = agy_usage_tokens(result.get("usage"))
    tokens = _own_tokens(conversation_tokens, continued)
    seen = {"conversation_id": kept, "result_seen": True, "conversation_tokens": conversation_tokens}
    if status != "SUCCESS":
        detail = result.get("error") or _error_line(stderr) or "no diagnostics"
        stop = StopReason.CANCELLED if status in ("CANCELED", "INTERRUPTED") else StopReason.ERROR
        if status == "WAITING":
            detail = f"the worker stopped to wait for input ({detail})"
        return GeminiOutcome(
            None, f"agy ended with status {status}: {detail}", stop, denied, violations, tokens, **seen
        )
    structured = result.get("structured_output")
    if continued is not None:
        problem = _resume_problem(payloads, result, reported, continued)
        if problem is not None:
            # Whatever it answered is not this session's, and its conversation is not kept.
            return GeminiOutcome(
                None,
                problem,
                StopReason.ERROR,
                denied,
                violations,
                result_seen=True,
                conversation_tokens=conversation_tokens,
            )
        if not _answered_this_turn(payloads, result):
            structured = None
    worker = _worker_result(structured)
    if worker is None:
        if denied:
            # agy reports SUCCESS with an empty answer when a denial ends a turn.
            effective_violations = violations or tuple(f"permission denied: {action}" for action in denied)
            return GeminiOutcome(
                None,
                "agy ended the turn after denying a permission and returned no answer. Denied: "
                + ", ".join(denied),
                StopReason.SANDBOX_VIOLATION,
                denied,
                effective_violations,
                tokens,
                **seen,
            )
        return GeminiOutcome(
            None,
            "agy returned no output matching the worker schema",
            StopReason.ERROR,
            denied,
            violations,
            tokens,
            **seen,
        )
    if not interrupted and exit_code not in (0, None):
        detail = _error_line(stderr)
        suffix = f": {detail}" if detail else ""
        return GeminiOutcome(
            worker,
            f"agy exited with status {exit_code}{suffix}",
            StopReason.ERROR,
            denied,
            violations,
            tokens,
            **seen,
        )
    return GeminiOutcome(worker, None, None, denied, violations, tokens, **seen)
