"""Reading a finished ``claude -p`` stream into a verified worker result."""

from __future__ import annotations

from dataclasses import dataclass
import json

from dobby_subagent_mcp.jsonl import parse_jsonl_text, truncate_text
from dobby_subagent_mcp.models import TokenUsage, WorkerResult
from dobby_subagent_mcp.result_contract import _strict_worker_result
from dobby_subagent_mcp.run_usage import token_count


@dataclass(frozen=True)
class ClaudeOutcome:
    """``started`` says the stream opened the session Dobby named, so its transcript is this run's."""

    worker_result: WorkerResult | None = None
    error: str | None = None
    denied: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    tokens: TokenUsage | None = None
    started: bool = False


def claude_tokens(usage: object) -> TokenUsage | None:
    """A result's ``usage``, which counts this run alone, even in a resumed session."""
    if not isinstance(usage, dict):
        return None
    fresh, output = token_count(usage.get("input_tokens")), token_count(usage.get("output_tokens"))
    if fresh is None or output is None:
        return None
    cached = token_count(usage.get("cache_read_input_tokens")) or 0
    written = token_count(usage.get("cache_creation_input_tokens")) or 0
    details = usage.get("output_tokens_details")
    return TokenUsage(
        input_tokens=fresh + cached + written,
        cached_input_tokens=cached,
        output_tokens=output,
        reasoning_tokens=token_count(details.get("thinking_tokens")) if isinstance(details, dict) else None,
    )


def _denied(result: dict) -> tuple[str, ...]:
    entries = result.get("permission_denials")
    found: dict[str, None] = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        arguments = entry.get("tool_input")
        values = arguments if isinstance(arguments, dict) else {}
        detail = values.get("file_path") or values.get("command") or ""
        found[truncate_text(f"permission denied: {entry.get('tool_name')} {detail}".strip(), limit=240)] = None
    return tuple(found)


def _other_models(payloads: list[dict], model: str) -> list[str]:
    """Models other than the requested one that answered, as when Claude Code falls back to another."""
    messages = [p["message"] for p in payloads if p.get("type") == "assistant" and isinstance(p.get("message"), dict)]
    used = dict.fromkeys(str(message.get("model") or "") for message in messages)
    return [name for name in used if name.startswith("claude-") and not name.startswith(model)]


def _absent_servers(payloads: list[dict]) -> list[str]:
    """The run's MCP servers whose tools Claude did not have when it began, each with its status."""
    init = next((p for p in payloads if p.get("subtype") == "init"), {})
    servers, tools = init.get("mcp_servers"), init.get("tools")
    offered = [str(tool) for tool in tools] if isinstance(tools, list) else []
    return [
        f"{server.get('name')} ({server.get('status')})"
        for server in (servers if isinstance(servers, list) else [])
        if isinstance(server, dict)
        and server.get("status") != "connected"
        and not any(tool.startswith(f"mcp__{server.get('name')}__") for tool in offered)
    ]


def _last_line(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else None


def _failure(result: dict, stderr: str) -> str:
    errors = result.get("errors")
    said = [str(error) for error in errors] if isinstance(errors, list) else []
    text = result.get("result")
    if isinstance(text, str) and text.strip():
        said.append(text.strip())
    detail = "; ".join(said) or _last_line(stderr) or "no diagnostics"
    return f"Claude ended with an error ({result.get('subtype')}): {truncate_text(detail, limit=1000)}"


def read_claude_outcome(
    stdout: str, stderr: str, exit_code: int | None, *, interrupted: bool, model: str, session_id: str
) -> ClaudeOutcome:
    """Judge one run. ``interrupted`` means Dobby stopped it, so it may have no result of its own."""
    payloads = parse_jsonl_text(stdout)
    started = any(p.get("subtype") == "init" and p.get("session_id") == session_id for p in payloads)
    warnings: tuple[str, ...] = ()
    if others := _other_models(payloads, model):
        warnings += (f"Claude answered part of this run with {', '.join(others)} instead of {model}.",)
    if absent := _absent_servers(payloads):
        warnings += (f"This run started without the tools of these MCP servers: {', '.join(absent)}.",)
    result = next((p for p in reversed(payloads) if p.get("type") == "result"), None)
    if result is None:
        detail = _last_line(stderr) or "no diagnostics"
        error = None if interrupted else f"claude exited ({exit_code}) without a result: {detail}"
        return ClaudeOutcome(error=error, warnings=warnings, started=started)
    structured = result.get("structured_output")
    worker = _strict_worker_result(json.dumps(structured)) if isinstance(structured, dict) else None
    error = None
    if result.get("is_error") or result.get("subtype") != "success":
        error = _failure(result, stderr)
    elif worker is None:
        error = "Claude returned no output matching the worker schema"
    elif not interrupted and exit_code not in (0, None):
        error = f"claude exited with status {exit_code}: {_last_line(stderr) or 'no diagnostics'}"
    return ClaudeOutcome(worker, error, _denied(result), warnings, claude_tokens(result.get("usage")), started)
