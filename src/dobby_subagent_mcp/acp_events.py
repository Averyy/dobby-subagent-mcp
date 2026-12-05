"""What a run's ACP-shaped progress events show, read the same way for every provider.

Each backend maps its CLI's stream to ACP ``session/update`` payloads
(``tool_call``, ``tool_call_update``, ``agent_message_chunk``, ``plan``).
Reading those events, rather than either CLI's own output, is what lets one
salvage and one Ghidra detector serve both workers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from dobby_subagent_mcp.models import Completeness, WorkerResult


_SALVAGE_TEXT_CHARS = 2000
_SALVAGE_TOOL_COUNT = 8
_TOOL_CALL_EVENTS = ("tool_call", "tool_call_update")
# A tool call event's field, and the record attribute it sets.
_TOOL_CALL_FIELDS = (("title", "title"), ("kind", "kind"), ("rawInput", "raw_input"), ("status", "status"))


@dataclass
class ToolCallRecord:
    """One tool call, as its ``tool_call`` and every later ``tool_call_update`` left it."""

    tool_call_id: str
    title: str | None = None
    kind: str | None = None
    raw_input: object = None
    status: str | None = None


def map_stream(mapper: Callable[..., tuple[list[dict[str, Any]], bytes]], text: str) -> list[dict[str, Any]]:
    """Every ACP event in a finished stream, mapped the way the run mapped it live."""
    events, _carryover = mapper(text.encode("utf-8") + b"\n")
    return events


def tool_calls(events: Iterable[dict[str, Any]]) -> list[ToolCallRecord]:
    """One record per tool call, in the order the calls first appeared."""
    records: dict[str, ToolCallRecord] = {}
    for event in events:
        call_id = event.get("toolCallId")
        if event.get("type") not in _TOOL_CALL_EVENTS or not isinstance(call_id, str):
            continue
        record = records.setdefault(call_id, ToolCallRecord(call_id))
        for field, attribute in _TOOL_CALL_FIELDS:
            if field in event:
                setattr(record, attribute, event[field])
    return list(records.values())


def salvage_worker_result(events: Iterable[dict[str, Any]], worker_name: str) -> WorkerResult | None:
    """A PARTIAL result from a run stopped before it delivered one; None when it shows nothing.

    The tail of the agent's narration and the titles of the last tool calls
    that completed, in the order they completed.
    """
    text: list[str] = []
    titles: dict[str, str] = {}
    completed: list[str] = []
    for event in events:
        event_type = event.get("type")
        if event_type == "agent_message_chunk":
            content = event.get("content")
            chunk = content.get("text") if isinstance(content, dict) else None
            if isinstance(chunk, str):
                text.append(chunk)
            continue
        call_id = event.get("toolCallId")
        if event_type not in _TOOL_CALL_EVENTS or not isinstance(call_id, str):
            continue
        title = event.get("title")
        if isinstance(title, str):
            titles[call_id] = title
        if event.get("status") == "completed" and call_id not in completed:
            completed.append(call_id)
    narration = "".join(text).strip()[-_SALVAGE_TEXT_CHARS:]
    tools = [titles.get(call_id, call_id) for call_id in completed][-_SALVAGE_TOOL_COUNT:]
    if not narration and not tools:
        return None
    facts = ([f"Partial worker narration: {narration}"] if narration else []) + [
        f"Completed tool call: {title}" for title in tools
    ]
    return WorkerResult(
        summary=f"The {worker_name} worker did not finish; this is what it had done.",
        completeness=Completeness.PARTIAL,
        important_facts=facts,
        next_steps=["Re-run with a longer timeout or a narrower task."],
        files_changed=[],
        warnings=["Result reconstructed from the stream; it was not delivered by the worker."],
    )
