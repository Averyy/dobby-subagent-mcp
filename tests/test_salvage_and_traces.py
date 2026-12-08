"""Codex error and stall diagnostics.

When codex fails or is killed, these functions decide what the caller is told
happened. Their boundaries were unpinned, so an off-by-one would produce a
confident, wrong account of the run. Salvage of a stopped run reads its ACP
events and is covered in tests/test_acp_events.py.
"""

from __future__ import annotations


from dobby_subagent_mcp.backends.codex.diagnostics import (
    _first_meaningful_output_line,
    _stall_diagnostics,
)


def test_only_error_events_are_unwrapped() -> None:
    """Kills `payload_type in ("error", "turn.failed")` -> `not in`."""
    assert _first_meaningful_output_line('{"type": "item.started"}\n') is None
    assert _first_meaningful_output_line(
        '{"type": "turn.failed", "error": {"message": "boom"}}\n'
    ) == "boom"


def test_stall_diagnostics_calls_out_a_silent_stream() -> None:
    text = _stall_diagnostics("", "", 90.0)
    assert "No SSE activity" in text
    assert "90 seconds" in text
    busy = _stall_diagnostics("some stderr\n", "", 90.0)
    assert "No SSE activity" not in busy
