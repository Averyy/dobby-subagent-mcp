"""What a run used: token counts from each provider, and the share of each usage window a run took."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from dobby_subagent_mcp.backends.codex import tokens as tokens_module
from dobby_subagent_mcp.backends.codex.tokens import (
    run_tokens,
)
from dobby_subagent_mcp.backends.gemini.results import read_outcome
from dobby_subagent_mcp.models import (
    ProviderUsage,
    TokenUsage,
    UsageWindow,
)
from dobby_subagent_mcp.run_usage import window_usage


def _tokens(input_tokens: int, cached: int, output: int, reasoning: int | None) -> TokenUsage:
    return TokenUsage(
        input_tokens=input_tokens, cached_input_tokens=cached, output_tokens=output, reasoning_tokens=reasoning
    )


# ---------------------------------------------------------------- shared helpers


# ---------------------------------------------------------------- Codex


# A continue_run follow-up is a fork: Codex starts its running totals from the continued session's, so
# its rollout and its stream both count everything the continued session used. The ids and totals below
# are what a live codex-cli 0.174.0 follow-up logged (the fork's last_token_usage was 15564 in, 47 out).
PARENT = "01a24ae8-56c3-7d33-93ad-4e1ed08e993e"
FORK = "01a24ae8-6a25-7b01-8c2e-110f799d8da1"
PARENT_TOTAL = {"input_tokens": 14433, "cached_input_tokens": 0, "output_tokens": 47, "reasoning_output_tokens": 0}
FORK_TOTAL = {"input_tokens": 29997, "cached_input_tokens": 0, "output_tokens": 94, "reasoning_output_tokens": 0}
FORK_OWN = _tokens(15564, 0, 47, 0)


def _session(home: Path, session_id: str, *totals: dict, stamp: str = "2026-12-06T05-31-10") -> Path:
    """A rollout for ``session_id`` in ``home`` with a ``token_count`` for each of ``totals``."""
    day = home / "sessions" / "2026" / "12" / "06"
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"rollout-{stamp}-{session_id}.jsonl"
    records = [{"type": "session_meta", "payload": {"id": session_id}}]
    records += [
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": total}}}
        for total in totals
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_only_the_tail_of_a_large_continued_rollout_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    parent = _session(home, PARENT, {"input_tokens": 1, "output_tokens": 1})
    with parent.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "response_item", "payload": {"text": "x" * 6000}}) + "\n")
        handle.write(
            json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": PARENT_TOTAL}}})
            + "\n"
        )
    _session(home, FORK, FORK_TOTAL, stamp="2026-12-06T05-31-15")
    monkeypatch.setattr(tokens_module, "ROLLOUT_TAIL_MAX_BYTES", 4096)
    assert parent.stat().st_size > 4096

    assert run_tokens(home, "", skip={parent}, orchestrated=False, continued_session=PARENT) == (FORK_OWN, True)


# ---------------------------------------------------------------- agy


USAGE = {"input_tokens": 3, "output_tokens": 2, "thinking_tokens": 1, "cache_read_tokens": 4}


def _agy_stream(result: dict | None) -> str:
    events = [{"event": "init", "conversation_id": "c"}]
    if result is not None:
        events.append({"event": "result", "result": result})
    return "".join(json.dumps(event) + "\n" for event in events)


@pytest.mark.parametrize(
    "result",
    [
        {"status": "ERROR", "error": "quota", "usage": USAGE},
        {"status": "SUCCESS", "structured_output": None, "usage": USAGE},
        {"status": "SUCCESS", "structured_output": None, "usage": USAGE, "denied_actions": [{"action": "write"}]},
        {"status": "SUCCESS", "usage": USAGE, "structured_output": {
            "summary": "s", "completeness": "full", "important_facts": [], "next_steps": [], "files_changed": [],
            "warnings": [], "refused": False, "file_diffs": [],
        }},
    ],
)
@pytest.mark.parametrize("exit_code", [0, 1])
def test_agy_tokens_come_from_the_result_whatever_its_status(result: dict, exit_code: int) -> None:
    outcome = read_outcome(_agy_stream(result), "", exit_code, interrupted=False)

    assert outcome.tokens == _tokens(7, 4, 2, 1)


# ---------------------------------------------------------------- usage windows

NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)


def _usage(*windows: tuple[str, int, str | None]) -> ProviderUsage:
    return ProviderUsage(
        windows=[UsageWindow(window=name, remaining_percent=left, resets_at=reset) for name, left, reset in windows]
    )


@pytest.mark.parametrize(
    ("reset", "used"),
    [(None, 4), ("soon", 4), ("2026-12-05T11:00:00", None), ("2026-12-05T13:00:00", 4), ("2026-12-05T13:00:00+02:00", None)],
)
def test_a_reset_time_that_says_nothing_never_counts_as_a_reset(reset: str | None, used: int | None) -> None:
    # Without a zone a time is UTC, as the providers report it.
    assert window_usage(_usage(("5h", 90, reset)), _usage(("5h", 86, None)), NOW)[0].used_percent == used
