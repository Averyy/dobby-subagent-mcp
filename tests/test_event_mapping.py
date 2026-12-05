"""ACP event mapping.

`_meta.acpEvent` on every progress notification is a client-visible contract
(AGENTS.md, "Release verification"), and these mappers are what produce it.
Most of the module had no coverage, so a mis-mapped tool call, a dropped error,
or a wrong `kind` would have reached clients silently.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dobby_subagent_mcp.backends.codex.events import map_codex_chunk, map_codex_event
from dobby_subagent_mcp.jsonl import tool_kind_from_name, truncate_text


def _item(payload_type: str, item: dict) -> dict:
    return {"type": payload_type, "item": item}


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize(
    "name, kind",
    [
        ("read_file", "read"), ("cat", "read"), ("view_thing", "read"),
        ("edit_file", "edit"), ("write_file", "edit"), ("apply_patch", "edit"),
        ("patch", "edit"),
        ("delete_file", "delete"), ("remove_x", "delete"), ("unlink", "delete"),
        ("move_file", "move"), ("rename", "move"),
        ("search_web", "search"), ("grep", "search"), ("find", "search"),
        ("list_dir", "search"),
        ("fetch", "fetch"), ("browse_reddit", "fetch"), ("web_search", "fetch"),
        ("get_alibaba_product", "fetch"), ("get_aliexpress_product", "fetch"),
        ("think", "think"),
        ("something_else", "other"), ("", "other"),
        ("READ_FILE", "read"),  # matching is case-insensitive
    ],
)
def test_tool_kind_is_derived_from_the_name_prefix(name: str, kind: str) -> None:
    assert tool_kind_from_name(name) == kind


@pytest.mark.parametrize("length", [0, 1, 4095, 4096])
def test_short_text_is_returned_unchanged(length: int) -> None:
    """`len(text) <= limit` is the boundary; 4096 must NOT be truncated."""
    text = "x" * length
    assert truncate_text(text) == text


def test_over_limit_text_is_truncated_with_an_accurate_count() -> None:
    text = "x" * 5000
    out = truncate_text(text)
    assert out.startswith("x" * 4096)
    assert out.endswith("…[truncated 904 chars]")
    assert len(out) < len(text)


def test_truncation_limit_is_configurable() -> None:
    assert truncate_text("abcdef", limit=3) == "abc\n…[truncated 3 chars]"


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


def test_there_is_no_item_failed_event() -> None:
    """exec_events.rs has no `item.failed`: a failure is an item's status."""
    assert map_codex_event(_item("item.failed", {"type": "command_execution", "id": "c", "error": "boom"})) is None


# ------------------------------------------------------------ command exec
@pytest.mark.parametrize(
    "status, acp_status",
    [("completed", "completed"), ("failed", "failed"), ("declined", "failed"), ("in_progress", "failed")],
)
def test_command_status_follows_the_item_status_not_the_exit_code(status: str, acp_status: str) -> None:
    done = map_codex_event(
        _item("item.completed", {"type": "command_execution", "id": "c", "command": "x",
                                 "aggregated_output": "", "exit_code": 0, "status": status})
    )
    assert done["status"] == acp_status


def test_blank_command_output_adds_no_content() -> None:
    done = map_codex_event(
        _item(
            "item.completed",
            {"type": "command_execution", "id": "c", "status": "completed", "aggregated_output": "   "},
        )
    )
    assert "content" not in done


def test_a_command_without_text_gets_a_fallback_title_and_no_raw_input() -> None:
    started = map_codex_event(_item("item.started", {"type": "command_execution", "id": "c", "command": 7}))
    assert started["title"] == "Run command"
    assert "rawInput" not in started


def test_long_commands_keep_their_full_text_in_raw_input() -> None:
    """The title is truncated to 240 characters; rawInput is not, so a call
    deep inside a long script stays visible to the Ghidra detector."""
    command = "python3 -c '" + "x" * 300 + " gh.dispatch_get(\"/list_functions\")'"
    started = map_codex_event(_item("item.started", {"type": "command_execution", "id": "c", "command": command}))
    assert started["title"] != command
    assert started["rawInput"] == {"command": command}


# --------------------------------------------------------------- MCP calls
@pytest.mark.parametrize(
    "item, title, kind",
    [
        ({"server": "fetchaller", "tool": "fetch"}, "fetchaller.fetch", "fetch"),
        ({"server": "ghidra", "tool": "read_memory"}, "ghidra.read_memory", "read"),
        ({"server": "", "tool": "search_x"}, "search_x", "search"),
        ({"server": "ghidra", "tool": ""}, "MCP tool", "other"),
        ({}, "MCP tool", "other"),
    ],
)
def test_mcp_tool_calls_are_titled_server_dot_tool(item: dict, title: str, kind: str) -> None:
    started = map_codex_event(_item("item.started", {"type": "mcp_tool_call", "id": "m", **item}))
    assert started["title"] == title
    assert started["kind"] == kind


@pytest.mark.parametrize("arguments, present", [({"q": 1}, True), (None, False)])
def test_mcp_arguments_become_raw_input(arguments, present: bool) -> None:
    started = map_codex_event(
        _item("item.started", {"type": "mcp_tool_call", "id": "m", "server": "s", "tool": "t", "arguments": arguments})
    )
    assert ("rawInput" in started) is present
    if present:
        assert started["rawInput"] == arguments


@pytest.mark.parametrize(
    "status, error, acp_status, text",
    [
        ("completed", None, "completed", None),
        ("failed", {"message": "boom"}, "failed", "boom"),
        ("failed", None, "failed", None),
        ("failed", {"message": "  "}, "failed", None),
        # An error object on a completed call is not shown.
        ("completed", {"message": "ignored"}, "completed", None),
    ],
)
def test_mcp_completion_reports_failure_and_its_error(status, error, acp_status, text) -> None:
    done = map_codex_event(
        _item("item.completed", {"type": "mcp_tool_call", "id": "m", "server": "s", "tool": "t",
                                 "status": status, "error": error})
    )
    assert done["status"] == acp_status
    if text is None:
        assert "content" not in done
    else:
        assert done["content"][0]["content"]["text"] == text


# ------------------------------------------------------------ file changes
def test_file_changes_are_announced_with_their_paths() -> None:
    item = {"type": "file_change", "id": "f", "changes": [{"path": "/r/a.py", "kind": "update"}, "junk",
                                                          {"path": 3, "kind": "add"}], "status": "in_progress"}
    started = map_codex_event(_item("item.started", item))
    assert started == {"type": "tool_call", "toolCallId": "f", "title": "Edit /r/a.py", "kind": "edit",
                       "status": "in_progress", "locations": [{"path": "/r/a.py"}]}


@pytest.mark.parametrize("changes", [[], None, "nope"])
def test_a_file_change_without_paths_gets_a_fallback_title(changes) -> None:
    done = map_codex_event(_item("item.completed", {"type": "file_change", "id": "f", "changes": changes,
                                                    "status": "completed"}))
    assert done["title"] == "Edit files"
    assert done["locations"] == []


@pytest.mark.parametrize("status, acp_status", [("completed", "completed"), ("failed", "failed")])
def test_a_completed_file_change_carries_everything_a_tool_call_needs(status: str, acp_status: str) -> None:
    """A patch can be reported only on completion, so the update is self-describing."""
    done = map_codex_event(
        _item("item.completed", {"type": "file_change", "id": "f",
                                 "changes": [{"path": "/r/a.py", "kind": "update"}], "status": status})
    )
    assert done == {"type": "tool_call_update", "toolCallId": "f", "status": acp_status, "title": "Edit /r/a.py",
                    "kind": "edit", "locations": [{"path": "/r/a.py"}]}


# --------------------------------------------------------------- other items
def test_collab_tool_call_maps_both_phases() -> None:
    started = map_codex_event(
        _item("item.started", {"type": "collab_tool_call", "id": "s1", "tool": "spawn_agent"})
    )
    assert started["title"] == "spawn_agent"
    assert started["kind"] == "other"
    assert map_codex_event(
        _item("item.completed", {"type": "collab_tool_call", "id": "s1", "status": "completed"})
    ) == {"type": "tool_call_update", "toolCallId": "s1", "status": "completed"}


def test_collab_tool_call_without_a_tool_name_gets_a_fallback_title() -> None:
    started = map_codex_event(
        _item("item.started", {"type": "collab_tool_call", "id": "s1", "tool": 7})
    )
    assert started["title"] == "Subagent call"


def test_web_search_maps_both_phases() -> None:
    started = map_codex_event(
        _item("item.started", {"type": "web_search", "id": "w", "query": "mcp sdk"})
    )
    assert started["title"] == "Search: mcp sdk"
    assert started["kind"] == "fetch"
    assert map_codex_event(
        _item("item.completed", {"type": "web_search", "id": "w"})
    )["status"] == "completed"


def test_web_search_without_a_query_uses_a_fallback() -> None:
    assert map_codex_event(
        _item("item.started", {"type": "web_search", "id": "w", "query": ""})
    )["title"] == "Search: web search"


@pytest.mark.parametrize("item_type", ["command_execution", "mcp_tool_call", "file_change", "web_search",
                                       "collab_tool_call", "agent_message"])
def test_only_the_to_do_list_has_updates(item_type: str) -> None:
    """exec emits item.updated only for the to-do list (TurnPlanUpdated)."""
    assert map_codex_event(_item("item.updated", {"type": item_type, "id": "x", "text": "t"})) is None


# ------------------------------------------------------- id / shape guards
@pytest.mark.parametrize(
    "item_type",
    ["command_execution", "collab_tool_call", "mcp_tool_call", "file_change", "web_search"],
)
@pytest.mark.parametrize("started", [True, False])
def test_items_without_a_string_id_are_dropped(item_type: str, started: bool) -> None:
    """A tool call with no usable id cannot be correlated, so it must not emit."""
    phase = "item.started" if started else "item.completed"
    assert map_codex_event(_item(phase, {"type": item_type})) is None
    assert map_codex_event(_item(phase, {"type": item_type, "id": 12})) is None


def test_non_dict_item_and_unknown_types_are_dropped() -> None:
    assert map_codex_event({"type": "item.started", "item": "nope"}) is None
    assert map_codex_event(_item("item.started", {"type": "unheard_of", "id": "x"})) is None
    assert map_codex_event({"type": "thread.started", "thread_id": "t"}) is None
    assert map_codex_event({}) is None


# ---------------------------------------------------------- top-level error
@pytest.mark.parametrize("payload_type", ["error", "turn.failed"])
@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"message": "top level"}, "top level"),
        ({"error": {"message": "nested"}}, "nested"),
        ({"error": {"summary": "only summary"}}, "only summary"),
        ({"error": "plain string"}, "plain string"),
        # `message` wins over `error` when both are present.
        ({"message": "outer", "error": {"message": "inner"}}, "outer"),
    ],
)
def test_top_level_errors_are_surfaced(payload_type, payload, expected) -> None:
    """Without this mapping the events.jsonl artifact looks empty on API errors."""
    out = map_codex_event({"type": payload_type, **payload})
    assert out == {
        "type": "agent_message_chunk",
        "content": {"type": "text", "text": expected},
    }


@pytest.mark.parametrize(
    "payload",
    [{}, {"message": "  "}, {"error": {}}, {"error": {"message": " "}}, {"error": 7}],
)
def test_errors_without_usable_text_are_dropped(payload: dict) -> None:
    assert map_codex_event({"type": "error", **payload}) is None


# ------------------------------------------------------------------- plans
@pytest.mark.parametrize("phase", ["item.started", "item.updated"])
def test_the_to_do_list_maps_to_a_plan_on_start_and_on_every_update(phase: str) -> None:
    item = {
        "type": "todo_list",
        "id": "item_0",
        "items": [
            {"text": "first", "completed": False},
            {"text": "second", "completed": True},
            "not a dict",
            {"text": 7, "completed": True},
            {"completed": True},
        ],
    }
    assert map_codex_event(_item(phase, item)) == {
        "type": "plan",
        "entries": [
            {"content": "first", "priority": "medium", "status": "pending"},
            {"content": "second", "priority": "medium", "status": "completed"},
        ],
    }
    # Completion repeats the last update, so it is not emitted again.
    assert map_codex_event(_item("item.completed", item)) is None


@pytest.mark.parametrize(
    "item",
    [
        {"type": "todo_list"},
        {"type": "todo_list", "items": "nope"},
        {"type": "todo_list", "items": []},
        {"type": "todo_list", "items": [{"completed": True}]},
    ],
)
def test_empty_or_malformed_plans_are_dropped(item: dict) -> None:
    assert map_codex_event(_item("item.started", item)) is None


# ---------------------------------------------------------- agent messages
def test_agent_message_emits_once_on_completion() -> None:
    item = {"type": "agent_message", "text": "hello"}
    assert map_codex_event(_item("item.started", item)) is None
    assert map_codex_event(_item("item.completed", item)) == {
        "type": "agent_message_chunk",
        "content": {"type": "text", "text": "hello"},
    }


@pytest.mark.parametrize("text", [None, "", "   ", 7])
def test_blank_agent_messages_are_dropped(text) -> None:
    assert map_codex_event(
        _item("item.completed", {"type": "agent_message", "text": text})
    ) is None
