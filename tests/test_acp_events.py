"""The provider-neutral readings of a run's ACP progress events.

Salvage and Ghidra detection read the ACP events both mappers produce, not
either CLI's own stream, so one implementation serves Codex and agy.
"""

from __future__ import annotations

import json

import pytest

from dobby_subagent_mcp.acp_events import map_stream, salvage_worker_result, tool_calls
from dobby_subagent_mcp.backends.codex.events import map_codex_chunk
from dobby_subagent_mcp.backends.gemini.events import map_gemini_chunk
from dobby_subagent_mcp.models import Completeness
from dobby_subagent_mcp.reverse_engineer_details import ghidra_activity


def _call(call_id: str, title: str, *, kind: str = "other", **extra) -> dict:
    return {"type": "tool_call", "toolCallId": call_id, "title": title, "kind": kind, "status": "in_progress", **extra}


def _done(call_id: str, status: str = "completed", **extra) -> dict:
    return {"type": "tool_call_update", "toolCallId": call_id, "status": status, **extra}


def _say(text: object) -> dict:
    return {"type": "agent_message_chunk", "content": {"type": "text", "text": text}}


# ------------------------------------------------------------------ records
def test_tool_calls_fold_updates_into_one_record_per_call_in_first_seen_order() -> None:
    records = tool_calls(
        [
            _call("b", "second", rawInput={"command": "ls"}),
            _call("a", "first"),
            _done("b", "failed", title="renamed"),
            {"type": "tool_call_update", "toolCallId": 7, "status": "completed"},
            {"type": "plan", "entries": []},
        ]
    )

    assert [(r.tool_call_id, r.title, r.kind, r.raw_input, r.status) for r in records] == [
        ("b", "renamed", "other", {"command": "ls"}, "failed"),
        ("a", "first", "other", None, "in_progress"),
    ]


def test_map_stream_maps_a_whole_finished_stream() -> None:
    line = json.dumps({"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": "hi"}})
    # No trailing newline: the last line of a finished stream still counts.
    assert map_stream(map_codex_chunk, line) == [_say("hi")]


# ------------------------------------------------------------------ salvage
def test_nothing_to_salvage_is_none() -> None:
    assert salvage_worker_result([], "Codex") is None
    assert salvage_worker_result([_call("a", "x"), _done("a", "failed"), _say(7), _say("   ")], "Codex") is None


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


def test_salvage_works_from_tool_calls_alone() -> None:
    result = salvage_worker_result([_call("a", "edit"), _done("a")], "Codex")

    assert result is not None
    assert result.important_facts == ["Completed tool call: edit"]


@pytest.mark.parametrize("length, kept", [(2000, 2000), (2001, 2000)])
def test_salvage_keeps_the_last_2000_characters_of_narration(length: int, kept: int) -> None:
    text = "a" + "b" * (length - 1)
    result = salvage_worker_result([_say(text)], "Codex")

    narration = result.important_facts[0].removeprefix("Partial worker narration: ")
    assert len(narration) == kept
    assert narration.startswith("a") is (length == kept)


def test_salvage_keeps_the_last_eight_completed_calls_in_completion_order() -> None:
    events = [_call(f"c{i}", f"call {i}") for i in range(10)]
    # Completed in reverse order; c9 completes twice and counts once.
    events += [_done(f"c{i}") for i in reversed(range(10))] + [_done("c9")]

    result = salvage_worker_result(events, "Codex")

    assert result.important_facts == [f"Completed tool call: call {i}" for i in (7, 6, 5, 4, 3, 2, 1, 0)]


def test_salvage_titles_a_self_described_update_and_falls_back_to_the_id() -> None:
    result = salvage_worker_result([_done("patch", title="Edit /r/a.py"), _done("bare")], "Codex")

    assert result.important_facts == ["Completed tool call: Edit /r/a.py", "Completed tool call: bare"]


def test_salvage_reads_only_tool_call_events_with_a_string_id() -> None:
    """A call without a usable id, or another event that carries one, is not a tool call."""
    events = [
        {"type": "tool_call_update", "toolCallId": 7, "status": "completed", "title": "unnamed call"},
        {"type": "plan", "toolCallId": "p", "status": "completed", "title": "not a call"},
    ]

    assert salvage_worker_result(events, "Codex") is None
    result = salvage_worker_result([*events, _done("a", title="real call")], "Codex")
    assert result is not None
    assert result.important_facts == ["Completed tool call: real call"]


def test_only_completed_calls_are_salvaged() -> None:
    result = salvage_worker_result(
        [_call("a", "ran"), _call("b", "failed"), _call("c", "running"), _done("a"), _done("b", "failed")], "Codex"
    )

    assert result.important_facts == ["Completed tool call: ran"]


# ------------------------------------------------------------- Ghidra activity
def _ghidra(tool: str, call_id: str, status: str) -> list[dict]:
    return [_call(call_id, f"ghidra.{tool}"), _done(call_id, status)]


def test_ghidra_mcp_calls_count_only_once_completed_without_failure() -> None:
    events = [
        *_ghidra("list_instances", "1", "completed"),
        *_ghidra("decompile_function", "2", "failed"),
        _call("3", "ghidra.never_finished"),
        *_ghidra("list_instances", "4", "completed"),
        *_ghidra("search_strings", "5", "completed"),
    ]

    assert ghidra_activity(events) == (["list_instances", "search_strings"], [])


@pytest.mark.parametrize(
    "title, kind, counted",
    [
        ("ghidra.list_functions", "search", True),
        ("fetchaller.fetch", "fetch", False),
        ("run_command: ghidra.list_functions", "execute", False),
        ("ghidra.list_functions --flag", "other", False),
        # A command that happens to be titled like an MCP call is still a command.
        ("ghidra.list_functions", "execute", False),
    ],
)
def test_ghidra_mcp_calls_are_recognized_by_their_server_dot_tool_title(title: str, kind: str, counted: bool) -> None:
    mcp_calls, _helpers = ghidra_activity([_call("1", title, kind=kind), _done("1")])

    assert (mcp_calls == ["list_functions"]) is counted


def test_helper_calls_come_from_the_raw_command_of_execute_calls_only() -> None:
    long_prefix = "x" * 400
    events = [
        _call("1", "truncated title", kind="execute",
              rawInput={"command": f"python3 -c \"{long_prefix} gh.dispatch_get('/list_functions')\""}),
        _call("2", "gh.dispatch_post('/rename_function')", kind="execute",
              rawInput={"command": "gh.dispatch_post('/rename_function') && gh.dispatch_get('/list_functions')"}),
        # Output, prose and non-execute inputs never count.
        _done("1", content=[{"type": "content", "content": {"type": "text", "text": "gh.dispatch_get('/from_output')"}}]),
        _say("gh.dispatch_get('/from_prose')"),
        _call("3", "read_file", kind="read", rawInput={"command": "gh.dispatch_get('/from_read')"}),
        _call("4", "odd", kind="execute", rawInput="gh.dispatch_get('/not_a_mapping')"),
        _call("5", "odd", kind="execute", rawInput={"command": 7}),
        # A call known only from a bare update has no title to match.
        _done("6"),
    ]

    assert ghidra_activity(events) == ([], ["list_functions", "rename_function"]), "first seen first, once each"


def test_both_mappers_feed_the_same_ghidra_detector() -> None:
    codex = map_stream(
        map_codex_chunk,
        "\n".join(
            json.dumps(event)
            for event in [
                {"type": "item.started", "item": {"id": "i1", "type": "mcp_tool_call", "server": "ghidra",
                                                  "tool": "list_instances", "arguments": {}, "status": "in_progress"}},
                {"type": "item.completed", "item": {"id": "i1", "type": "mcp_tool_call", "server": "ghidra",
                                                    "tool": "list_instances", "arguments": {}, "status": "completed"}},
                {"type": "item.started", "item": {"id": "i2", "type": "command_execution",
                                                  "command": "python3 -c \"gh.dispatch_get('/list_functions')\"",
                                                  "status": "in_progress"}},
            ]
        ),
    )
    gemini = map_stream(
        map_gemini_chunk,
        "\n".join(
            json.dumps({"event": "step_update", "step_update": step})
            for step in [
                {"step_type": "tool", "step_index": 1, "state": "DONE",
                 "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ghidra",
                                                                       "ToolName": "list_instances"}}},
                {"step_type": "tool", "step_index": 2, "state": "ACTIVE",
                 "tool_info": {"name": "run_command",
                               "parameters": {"CommandLine": "python3 -c \"gh.dispatch_get('/list_functions')\""}}},
            ]
        ),
    )

    assert ghidra_activity(codex) == ghidra_activity(gemini) == (["list_instances"], ["list_functions"])


def test_prose_is_no_ghidra_activity() -> None:
    """The stderr line the old detector matched never prints under ``--json``."""
    assert ghidra_activity([_say("mcp: ghidra/list_instances started")]) == ([], [])
