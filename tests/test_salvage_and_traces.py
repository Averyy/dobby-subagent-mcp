"""Codex error and stall diagnostics.

When codex fails or is killed, these functions decide what the caller is told
happened. Their boundaries were unpinned, so an off-by-one would produce a
confident, wrong account of the run. Salvage of a stopped run reads its ACP
events and is covered in tests/test_acp_events.py.
"""

from __future__ import annotations

import pytest

from dobby_subagent_mcp.backends.codex.diagnostics import (
    _STALL_LINE_MAX_CHARS,
    _extract_codex_error_message,
    _first_meaningful_output_line,
    _last_non_trace_line,
    _stall_diagnostics,
)


# ------------------------------------------------------ first output line
def test_first_meaningful_line_prefers_a_real_error_event() -> None:
    stdout = "\n".join([
        "",
        '{"type": "session.created"}',
        '{"type": "error", "message": "schema rejected"}',
    ])
    assert _first_meaningful_output_line(stdout) == "schema rejected"


def test_first_meaningful_line_falls_back_to_plain_text() -> None:
    assert _first_meaningful_output_line("not json at all\n") == "not json at all"


def test_typeless_json_object_is_returned_verbatim() -> None:
    """Kills `isinstance(payload, dict) and payload.get("type")` -> `or`.

    A dict with no `type` is not a codex event, so it is surfaced as-is
    instead of being skipped as envelope noise.
    """
    assert _first_meaningful_output_line('{"unexpected": 1}\n') == '{"unexpected": 1}'


def test_only_error_events_are_unwrapped() -> None:
    """Kills `payload_type in ("error", "turn.failed")` -> `not in`."""
    assert _first_meaningful_output_line('{"type": "item.started"}\n') is None
    assert _first_meaningful_output_line(
        '{"type": "turn.failed", "error": {"message": "boom"}}\n'
    ) == "boom"


def test_no_output_yields_nothing() -> None:
    assert _first_meaningful_output_line("") is None
    assert _first_meaningful_output_line("   \n\n") is None


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"message": "top"}, "top"),
        ({"message": "  spaced  "}, "spaced"),
        ({"error": {"message": "nested"}}, "nested"),
        ({"error": {"summary": "sum"}}, "sum"),
        ({"message": "  ", "error": {"message": "fallback"}}, "fallback"),
        ({}, None),
        ({"message": 7}, None),
    ],
)
def test_codex_error_message_extraction(payload: dict, expected) -> None:
    """Kills `isinstance(candidate, str) and candidate.strip()` -> `or`."""
    assert _extract_codex_error_message(payload) == expected


# --------------------------------------------------------- trace filtering
def test_last_non_trace_line_skips_every_trace_marker() -> None:
    """Kills the `or` chain -> `and`.

    With `and`, a line must contain all three markers to be skipped, so raw
    tracing noise becomes the "last meaningful line" shown to the caller.
    """
    stderr = "\n".join([
        "real failure here",
        "2026-01-01T00:00:00.0Z codex_api:: chatter",
        "2026-01-01T00:00:01.0Z  TRACE  more",
        "2026-01-01T00:00:02.0Z  DEBUG  more",
        "   ",
    ])
    assert _last_non_trace_line(stderr) == "real failure here"


def test_last_non_trace_line_handles_all_noise() -> None:
    assert _last_non_trace_line("codex_api:: only\n") is None
    assert _last_non_trace_line("") is None


@pytest.mark.parametrize(
    "length, truncated",
    [(_STALL_LINE_MAX_CHARS, False), (_STALL_LINE_MAX_CHARS + 1, True)],
)
def test_stall_snippet_truncates_at_the_cap(length: int, truncated: bool) -> None:
    """Kills `len(snippet) > _STALL_LINE_MAX_CHARS` -> `>=`."""
    line = "e" * length
    text = _stall_diagnostics(line + "\n", "", 90.0)
    assert ("…" in text) is truncated


def test_stall_diagnostics_calls_out_a_silent_stream() -> None:
    text = _stall_diagnostics("", "", 90.0)
    assert "No SSE activity" in text
    assert "90 seconds" in text
    busy = _stall_diagnostics("some stderr\n", "", 90.0)
    assert "No SSE activity" not in busy
