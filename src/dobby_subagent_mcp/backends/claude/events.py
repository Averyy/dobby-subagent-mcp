"""``claude -p`` stream-json to ACP-shaped events."""

from __future__ import annotations

from typing import Any

from dobby_subagent_mcp.jsonl import parse_jsonl_chunk, tool_kind_from_name, truncate_text

_KINDS = {"Bash": "execute", "Glob": "search", "WebSearch": "fetch"}
_TITLE_KEYS = ("command", "file_path", "notebook_path", "pattern", "query")


def _describe(name: str, arguments: object) -> dict[str, Any]:
    server, separator, tool = name.removeprefix("mcp__").partition("__")
    if name.startswith("mcp__") and separator:
        title, kind = f"{server}.{tool}", tool_kind_from_name(tool)
    else:
        values = arguments if isinstance(arguments, dict) else {}
        detail = next((values[key] for key in _TITLE_KEYS if isinstance(values.get(key), str)), "").strip()
        title, kind = (f"{name}: {detail}" if detail else name), _KINDS.get(name) or tool_kind_from_name(name)
    described: dict[str, Any] = {"title": truncate_text(title, limit=240), "kind": kind}
    if isinstance(arguments, dict):
        described["rawInput"] = arguments
    return described


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(str(part.get("text")) for part in content if isinstance(part, dict) and part.get("type") == "text")


def _map_block(block: dict[str, Any]) -> dict[str, Any] | None:
    kind = block.get("type")
    if kind == "text" and isinstance(block.get("text"), str) and block["text"].strip():
        return {"type": "agent_message_chunk", "content": {"type": "text", "text": truncate_text(block["text"])}}
    if kind == "tool_use" and isinstance(block.get("id"), str):
        return {
            "type": "tool_call",
            "toolCallId": block["id"],
            "status": "in_progress",
            **_describe(str(block.get("name") or "tool"), block.get("input")),
        }
    if kind == "tool_result" and isinstance(block.get("tool_use_id"), str):
        update: dict[str, Any] = {
            "type": "tool_call_update",
            "toolCallId": block["tool_use_id"],
            "status": "failed" if block.get("is_error") else "completed",
        }
        if text := _text(block.get("content")).strip():
            update["content"] = [{"type": "content", "content": {"type": "text", "text": truncate_text(text)}}]
        return update
    return None


def map_claude_event(payload: dict[str, Any]) -> list[dict[str, Any]]:
    message = payload.get("message")
    if payload.get("type") not in ("assistant", "user") or not isinstance(message, dict):
        return []
    content = message.get("content")
    blocks = [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []
    if payload["type"] == "user":
        blocks = [block for block in blocks if block.get("type") == "tool_result"]
    return [event for event in map(_map_block, blocks) if event is not None]


def map_claude_chunk(chunk: bytes, *, carryover: bytes = b"") -> tuple[list[dict[str, Any]], bytes]:
    payloads, tail = parse_jsonl_chunk(chunk, carryover=carryover)
    return [event for payload in payloads for event in map_claude_event(payload)], tail
