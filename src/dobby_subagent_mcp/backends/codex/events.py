"""Codex JSONL → ACP-shaped event mapper.

Codex `exec --json` writes one JSON object per line to stdout. This module
parses each line and yields ACP-shaped progress events that Dobby can forward
to MCP callers and persist to ``events.jsonl``. The output format mirrors
ACP's ``session/update`` payloads, minus the JSON-RPC envelope.

The shapes are codex-cli 0.171's ``codex-rs/exec/src/exec_events.rs``. Events
the mapper does not recognize (thread and turn envelopes, reasoning, non-fatal
error items) are dropped. Extend the dispatcher rather than guessing on
unknown event shapes.

The recognized vocabulary is the dispatch in ``map_codex_event`` below and its
``_map_*`` handlers; that is the source of truth for which codex events map to
which ACP-shaped update.
"""

from __future__ import annotations

from typing import Any

from dobby_subagent_mcp.jsonl import parse_jsonl_chunk, parse_jsonl_text, tool_kind_from_name, truncate_text
from dobby_subagent_mcp.models import SESSION_ID_PATTERN


def _terminal_status(item: dict[str, Any]) -> str:
    """ACP status of a finished item: only ``completed`` succeeded.

    Every 0.171 tool item carries its own ``status`` (exec_events.rs), and
    there is no ``item.failed`` event. A command can also end ``declined``
    (rejected); a ``declined`` patch is already reported as ``failed``.
    """
    return "completed" if item.get("status") == "completed" else "failed"


def _text_content(text: str) -> list[dict[str, Any]]:
    return [{"type": "content", "content": {"type": "text", "text": truncate_text(text)}}]


def _map_command_execution(item: dict[str, Any], item_id: str, started: bool) -> dict[str, Any]:
    command = item.get("command")
    if started:
        event: dict[str, Any] = {
            "type": "tool_call",
            "toolCallId": item_id,
            "title": truncate_text(command if isinstance(command, str) else "Run command", limit=240),
            "kind": "execute",
            "status": "in_progress",
        }
        if isinstance(command, str):
            # Untruncated, unlike the title, so nothing in a long script is hidden.
            event["rawInput"] = {"command": command}
        return event
    update: dict[str, Any] = {"type": "tool_call_update", "toolCallId": item_id, "status": _terminal_status(item)}
    output = item.get("aggregated_output")
    if isinstance(output, str) and output.strip():
        update["content"] = _text_content(output)
    return update


def _map_collab_tool_call(item: dict[str, Any], item_id: str, started: bool) -> dict[str, Any]:
    if started:
        tool = item.get("tool")
        return {
            "type": "tool_call",
            "toolCallId": item_id,
            "title": tool if isinstance(tool, str) else "Subagent call",
            "kind": "other",
            "status": "in_progress",
        }
    return {"type": "tool_call_update", "toolCallId": item_id, "status": _terminal_status(item)}


def _map_mcp_tool_call(item: dict[str, Any], item_id: str, started: bool) -> dict[str, Any]:
    if started:
        server, tool = (value if isinstance(value, str) else "" for value in (item.get("server"), item.get("tool")))
        event: dict[str, Any] = {
            "type": "tool_call",
            "toolCallId": item_id,
            # server.tool, as the Gemini mapper titles call_mcp_tool steps.
            "title": f"{server}.{tool}" if server and tool else tool or "MCP tool",
            "kind": tool_kind_from_name(tool),
            "status": "in_progress",
        }
        arguments = item.get("arguments")
        if arguments is not None:
            event["rawInput"] = arguments
        return event
    status = _terminal_status(item)
    update: dict[str, Any] = {"type": "tool_call_update", "toolCallId": item_id, "status": status}
    error = item.get("error")
    message = error.get("message") if isinstance(error, dict) else None
    if status == "failed" and isinstance(message, str) and message.strip():
        update["content"] = _text_content(message)
    return update


def _map_file_change(item: dict[str, Any], item_id: str, started: bool) -> dict[str, Any]:
    """A patch: its paths, never a diff, which 0.171's ``changes[{path, kind}]`` does not carry.

    Codex may report a patch only once it is applied, so the completion is
    self-describing: an ACP client that never saw the call still gets its
    title, kind and locations.
    """
    changes = item.get("changes")
    paths = [
        change["path"]
        for change in (changes if isinstance(changes, list) else [])
        if isinstance(change, dict) and isinstance(change.get("path"), str)
    ]
    described = {
        "title": truncate_text("Edit " + ", ".join(paths) if paths else "Edit files", limit=240),
        "kind": "edit",
        "locations": [{"path": path} for path in paths],
    }
    if started:
        return {
            "type": "tool_call",
            "toolCallId": item_id,
            "title": described["title"],
            "kind": "edit",
            "status": "in_progress",
            "locations": described["locations"],
        }
    return {"type": "tool_call_update", "toolCallId": item_id, "status": _terminal_status(item), **described}


def _map_web_search(item: dict[str, Any], item_id: str, started: bool) -> dict[str, Any]:
    if started:
        query = item.get("query")
        return {
            "type": "tool_call",
            "toolCallId": item_id,
            "title": f"Search: {query if isinstance(query, str) and query else 'web search'}",
            "kind": "fetch",
            "status": "in_progress",
        }
    # A web search item has no status: it completes when results return.
    return {"type": "tool_call_update", "toolCallId": item_id, "status": "completed"}


_TOOL_ITEM_MAPPERS = {
    "command_execution": _map_command_execution,
    "collab_tool_call": _map_collab_tool_call,
    "mcp_tool_call": _map_mcp_tool_call,
    "file_change": _map_file_change,
    "web_search": _map_web_search,
}


def _map_todo_list(item: dict[str, Any]) -> dict[str, Any] | None:
    """The to-do list, ``items[{text, completed}]``, as an ACP plan (which replaces the last one)."""
    items = item.get("items")
    if not isinstance(items, list):
        return None
    entries = [
        {"content": raw["text"], "priority": "medium", "status": "completed" if raw.get("completed") is True else "pending"}
        for raw in items
        if isinstance(raw, dict) and isinstance(raw.get("text"), str)
    ]
    if not entries:
        return None
    return {"type": "plan", "entries": entries}


def _map_agent_message(item: dict[str, Any]) -> dict[str, Any] | None:
    text = item.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    return {
        "type": "agent_message_chunk",
        "content": {"type": "text", "text": truncate_text(text)},
    }


def _map_item_event(payload: dict[str, Any], phase: str) -> dict[str, Any] | None:
    item = payload.get("item")
    if not isinstance(item, dict):
        return None
    item_type = item.get("type")
    if item_type == "todo_list":
        # Started, then updated as steps change; completion repeats the last
        # update, so it is not emitted again.
        return _map_todo_list(item) if phase != "completed" else None
    if phase == "updated":
        # exec emits item.updated only for the to-do list.
        return None
    if item_type == "agent_message":
        # Agent messages arrive whole, as completed items (no deltas in --json).
        return _map_agent_message(item) if phase == "completed" else None
    mapper = _TOOL_ITEM_MAPPERS.get(item_type) if isinstance(item_type, str) else None
    item_id = item.get("id")
    if mapper is None or not isinstance(item_id, str):
        return None
    return mapper(item, item_id, phase == "started")


def _map_top_level_error(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Surface codex's top-level ``error`` and ``turn.failed`` events.

    Codex emits these on stdout when the underlying model API rejects the
    request (e.g. invalid response_format schema). Without this mapping the
    event would be dropped, the events.jsonl artifact would look empty, and
    the runner's summary fallback would never see the actual error message.
    """
    text: str | None = None
    candidate = payload.get("message")
    if isinstance(candidate, str) and candidate.strip():
        text = candidate
    else:
        error_obj = payload.get("error")
        if isinstance(error_obj, dict):
            for key in ("message", "summary"):
                value = error_obj.get(key)
                if isinstance(value, str) and value.strip():
                    text = value
                    break
        elif isinstance(error_obj, str) and error_obj.strip():
            text = error_obj
    if text is None:
        return None
    return {
        "type": "agent_message_chunk",
        "content": {"type": "text", "text": truncate_text(text)},
    }


def map_codex_event(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Translate one parsed codex JSONL payload to an ACP-shaped event.

    Returns ``None`` when the event has no streaming significance (envelope
    events, unrecognized shapes, malformed entries).
    """
    payload_type = payload.get("type")
    phase = _ITEM_PHASES.get(payload_type) if isinstance(payload_type, str) else None
    if phase is not None:
        return _map_item_event(payload, phase)
    if payload_type in ("error", "turn.failed"):
        return _map_top_level_error(payload)
    return None


_ITEM_PHASES = {"item.started": "started", "item.updated": "updated", "item.completed": "completed"}


def map_codex_chunk(
    chunk: bytes, *, carryover: bytes = b""
) -> tuple[list[dict[str, Any]], bytes]:
    """One-shot helper: parse a chunk and return (ACP events, carryover)."""
    payloads, tail = parse_jsonl_chunk(chunk, carryover=carryover)
    events = [event for event in (map_codex_event(p) for p in payloads) if event is not None]
    return events, tail


def codex_session_id(stdout: str) -> str | None:
    """The run's own Codex thread id: the first ``thread.started`` event's ``thread_id``, when it is a UUID.

    stdout is the worker's, so the value is untrusted: only a lowercase UUID
    is returned, because ``codex exec fork`` also resolves a thread name.
    Later ``thread.started`` events (a forked run reports only its own) never
    replace the first.
    """
    for payload in parse_jsonl_text(stdout):
        if payload.get("type") != "thread.started":
            continue
        thread_id = payload.get("thread_id")
        if isinstance(thread_id, str) and SESSION_ID_PATTERN.fullmatch(thread_id):
            return thread_id
        return None
    return None
