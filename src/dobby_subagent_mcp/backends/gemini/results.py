"""Reading an ``agy`` stream into a verified worker result."""

from __future__ import annotations

from dataclasses import dataclass
import json

from dobby_subagent_mcp.jsonl import parse_jsonl_text
from dobby_subagent_mcp.models import StopReason, TokenUsage, WorkerResult
from dobby_subagent_mcp.result_contract import _strict_worker_result
from dobby_subagent_mcp.run_usage import add_tokens, token_count


@dataclass(frozen=True)
class GeminiOutcome:
    worker_result: WorkerResult | None
    error: str | None
    stop_reason: StopReason | None
    denied_actions: tuple[str, ...]
    sandbox_violations: tuple[str, ...]
    # From the result event's ``usage``, whatever its status; None without one.
    tokens: TokenUsage | None = None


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


def read_outcome(stdout: str, stderr: str, exit_code: int | None, *, interrupted: bool) -> GeminiOutcome:
    """Judge one run. ``interrupted`` means Dobby stopped it (timeout or stall)."""
    payloads = parse_jsonl_text(stdout)
    violations = _violations(payloads)
    results = [p["result"] for p in payloads if p.get("event") == "result" and isinstance(p.get("result"), dict)]
    if not results:
        if interrupted:
            # Dobby stopped it: the backend salvages what the events show.
            return GeminiOutcome(None, None, None, (), violations)
        detail = _error_line(stderr) or "no diagnostics"
        return GeminiOutcome(
            None, f"agy exited ({exit_code}) without a result: {detail}", StopReason.ERROR, (), violations
        )
    result = results[-1]
    status = result.get("status")
    denied = _denied(result)
    tokens = agy_usage_tokens(result.get("usage"))
    if status != "SUCCESS":
        detail = result.get("error") or _error_line(stderr) or "no diagnostics"
        stop = StopReason.CANCELLED if status in ("CANCELED", "INTERRUPTED") else StopReason.ERROR
        if status == "WAITING":
            detail = f"the worker stopped to wait for input ({detail})"
        return GeminiOutcome(None, f"agy ended with status {status}: {detail}", stop, denied, violations, tokens)
    worker = _worker_result(result.get("structured_output"))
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
            )
        return GeminiOutcome(
            None, "agy returned no output matching the worker schema", StopReason.ERROR, denied, violations, tokens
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
        )
    return GeminiOutcome(worker, None, None, denied, violations, tokens)
