"""``agy`` stream-json → ACP-shaped event mapper.

``agy --output-format stream-json`` writes one event per line: ``init``, any
number of ``step_update``, then ``result``. Only response text and tool steps
have streaming significance.
"""

from __future__ import annotations

from typing import Any

from dobby_subagent_mcp.jsonl import parse_jsonl_chunk, tool_kind_from_name, truncate_text


def _tool_title(name: str, parameters: object) -> str:
    if isinstance(parameters, dict):
        if name == "call_mcp_tool":
            server = parameters.get("ServerName")
            tool = parameters.get("ToolName")
            server_text = server.strip() if isinstance(server, str) and server.strip() else ""
            tool_text = tool.strip() if isinstance(tool, str) and tool.strip() else ""
            if server_text and tool_text:
                return f"{server_text}.{tool_text}"
            if tool_text:
                return tool_text
            if server_text:
                return f"{name}: {server_text}"
        for key in ("CommandLine", "toolSummary", "Path", "TargetFile", "Query", "query"):
            value = parameters.get(key)
            if isinstance(value, str) and value.strip():
                return f"{name}: {value.strip()}"
    return name


def _raw_input(name: str, parameters: object) -> object:
    """ACP ``rawInput``: a command's full text, an MCP call's arguments, or the step's parameters."""
    if not isinstance(parameters, dict):
        return None
    if name == "run_command":
        command = parameters.get("CommandLine")
        return {"command": command} if isinstance(command, str) else None
    if name == "call_mcp_tool":
        return parameters.get("Arguments")
    return parameters


def _map_tool_step(step: dict[str, Any]) -> dict[str, Any] | None:
    """A tool step as an ACP tool call: ``ACTIVE`` starts it, any other state ends it.

    Every event describes the call in full (title, kind, rawInput), so a step
    first seen already finished is still identified.
    """
    index = step.get("step_index")
    if not isinstance(index, int):
        return None
    info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
    name = str(info.get("name") or step.get("tool_name") or "tool")
    parameters = info.get("parameters")
    if name == "run_command":
        kind = "execute"
    elif name == "call_mcp_tool" and isinstance(parameters, dict) and isinstance(parameters.get("ToolName"), str):
        kind = tool_kind_from_name(parameters["ToolName"])
    else:
        kind = tool_kind_from_name(name)
    described: dict[str, Any] = {"title": truncate_text(_tool_title(name, parameters), limit=240), "kind": kind}
    raw_input = _raw_input(name, parameters)
    if raw_input is not None:
        described["rawInput"] = raw_input
    call_id = f"step-{index}"
    state = step.get("state")
    if state == "ACTIVE":
        return {"type": "tool_call", "toolCallId": call_id, "status": "in_progress", **described}
    error = info.get("error")
    update: dict[str, Any] = {
        "type": "tool_call_update",
        "toolCallId": call_id,
        "status": "failed" if state == "ERROR" or error else "completed",
        **described,
    }
    text = error.get("message") if isinstance(error, dict) else info.get("output")
    if isinstance(text, str) and text.strip():
        update["content"] = [{"type": "content", "content": {"type": "text", "text": truncate_text(text)}}]
    return update


def map_gemini_event(payload: dict[str, Any]) -> dict[str, Any] | None:
    if payload.get("event") != "step_update":
        return None
    step = payload.get("step_update")
    if not isinstance(step, dict):
        return None
    if step.get("step_type") == "tool":
        return _map_tool_step(step)
    delta = step.get("text_delta")
    if step.get("step_type") == "agent_response" and isinstance(delta, str) and delta.strip():
        return {"type": "agent_message_chunk", "content": {"type": "text", "text": truncate_text(delta)}}
    return None


def map_gemini_chunk(chunk: bytes, *, carryover: bytes = b"") -> tuple[list[dict[str, Any]], bytes]:
    payloads, tail = parse_jsonl_chunk(chunk, carryover=carryover)
    events = [event for event in (map_gemini_event(p) for p in payloads) if event is not None]
    return events, tail
