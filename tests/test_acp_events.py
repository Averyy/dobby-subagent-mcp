"""The provider-neutral readings of a run's ACP progress events.

Salvage and Ghidra detection read the ACP events both mappers produce, not
either CLI's own stream, so one implementation serves Codex and agy.
"""

from __future__ import annotations



from dobby_subagent_mcp.acp_events import salvage_worker_result
from dobby_subagent_mcp.models import Completeness


def _call(call_id: str, title: str, *, kind: str = "other", **extra) -> dict:
    return {"type": "tool_call", "toolCallId": call_id, "title": title, "kind": kind, "status": "in_progress", **extra}


def _done(call_id: str, status: str = "completed", **extra) -> dict:
    return {"type": "tool_call_update", "toolCallId": call_id, "status": status, **extra}


def _say(text: object) -> dict:
    return {"type": "agent_message_chunk", "content": {"type": "text", "text": text}}


def test_salvage_reports_narration_and_completed_tool_calls() -> None:
    result = salvage_worker_result(
        [_say("looked "), _call("a", "ls -la", kind="execute"), _say("at x"), _done("a")], "Gemini"
    )

    assert result is not None
    assert result.summary == "The Gemini worker did not finish; this is what it had done."
    assert result.completeness is Completeness.PARTIAL
    assert result.important_facts == ["Partial worker narration: looked at x", "Completed tool call: ls -la"]
    assert result.next_steps == ["Re-run with a longer timeout or a narrower task."]
    assert result.files_changed == []
    assert result.warnings == ["Result reconstructed from the stream; it was not delivered by the worker."]
