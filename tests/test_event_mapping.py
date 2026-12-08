"""ACP event mapping.

`_meta.acpEvent` on every progress notification is a client-visible contract
(docs/internals/release.md), and these mappers are what produce it.
Most of the module had no coverage, so a mis-mapped tool call, a dropped error,
or a wrong `kind` would have reached clients silently.
"""

from __future__ import annotations

from pathlib import Path


from dobby_subagent_mcp.backends.codex.events import map_codex_chunk


# ------------------------------------------------------------ 0.171 corpus
_FIXTURE = Path(__file__).parent / "fixtures" / "codex-0.171-exec-jsonl" / "events.jsonl"


def test_the_0_171_corpus_maps_to_these_acp_events() -> None:
    """Every event shape codex-cli 0.171 emits (exec_events.rs), end to end."""
    events, carryover = map_codex_chunk(_FIXTURE.read_bytes())

    assert carryover == b""
    assert events == [
        {"type": "plan", "entries": [
            {"content": "Read the runner", "priority": "medium", "status": "pending"},
            {"content": "Write the tests", "priority": "medium", "status": "pending"},
        ]},
        {"type": "tool_call", "toolCallId": "item_1", "title": "/bin/zsh -lc 'ls -la'", "kind": "execute",
         "status": "in_progress", "rawInput": {"command": "/bin/zsh -lc 'ls -la'"}},
        {"type": "tool_call_update", "toolCallId": "item_1", "status": "completed",
         "content": [{"type": "content", "content": {"type": "text", "text": "total 0\n"}}]},
        {"type": "plan", "entries": [
            {"content": "Read the runner", "priority": "medium", "status": "completed"},
            {"content": "Write the tests", "priority": "medium", "status": "pending"},
        ]},
        {"type": "tool_call", "toolCallId": "item_2", "title": "/bin/zsh -lc 'touch /etc/dobby'", "kind": "execute",
         "status": "in_progress", "rawInput": {"command": "/bin/zsh -lc 'touch /etc/dobby'"}},
        {"type": "tool_call_update", "toolCallId": "item_2", "status": "failed",
         "content": [{"type": "content", "content": {"type": "text",
                                                     "text": "touch: /etc/dobby: Operation not permitted\n"}}]},
        {"type": "tool_call", "toolCallId": "item_3", "title": "/bin/zsh -lc 'curl https://example.com'",
         "kind": "execute", "status": "in_progress", "rawInput": {"command": "/bin/zsh -lc 'curl https://example.com'"}},
        {"type": "tool_call_update", "toolCallId": "item_3", "status": "failed",
         "content": [{"type": "content", "content": {"type": "text", "text": "exec command rejected by user"}}]},
        {"type": "tool_call", "toolCallId": "item_4", "title": "ghidra.decompile_function", "kind": "other",
         "status": "in_progress", "rawInput": {"address": "0x1000"}},
        {"type": "tool_call_update", "toolCallId": "item_4", "status": "completed"},
        {"type": "tool_call", "toolCallId": "item_5", "title": "ghidra.read_memory", "kind": "read",
         "status": "in_progress", "rawInput": {"address": "0x2000"}},
        {"type": "tool_call_update", "toolCallId": "item_5", "status": "failed",
         "content": [{"type": "content", "content": {"type": "text", "text": "no program is open"}}]},
        {"type": "tool_call", "toolCallId": "item_6", "title": "Edit /repo/a.py, /repo/b.py", "kind": "edit",
         "status": "in_progress", "locations": [{"path": "/repo/a.py"}, {"path": "/repo/b.py"}]},
        {"type": "tool_call_update", "toolCallId": "item_6", "status": "completed", "title": "Edit /repo/a.py, /repo/b.py",
         "kind": "edit", "locations": [{"path": "/repo/a.py"}, {"path": "/repo/b.py"}]},
        {"type": "tool_call_update", "toolCallId": "item_7", "status": "failed", "title": "Edit /repo/c.py",
         "kind": "edit", "locations": [{"path": "/repo/c.py"}]},
        {"type": "tool_call", "toolCallId": "ws_8", "title": "Search: codex exec json", "kind": "fetch",
         "status": "in_progress"},
        {"type": "tool_call_update", "toolCallId": "ws_8", "status": "completed"},
        {"type": "tool_call", "toolCallId": "item_9", "title": "spawn_agent", "kind": "other", "status": "in_progress"},
        {"type": "tool_call_update", "toolCallId": "item_9", "status": "failed"},
        {"type": "agent_message_chunk", "content": {"type": "text", "text": "Done."}},
        {"type": "agent_message_chunk", "content": {"type": "text", "text": "stream disconnected before completion"}},
        {"type": "agent_message_chunk", "content": {"type": "text", "text": "turn failed"}},
    ]
