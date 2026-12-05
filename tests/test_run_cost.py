"""What a run cost: token counts from each provider, and the share of each usage window a run took."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp.backends.base import WorkerOutcome
from dobby_subagent_mcp.backends.codex import tokens as tokens_module
from dobby_subagent_mcp.backends.codex.tokens import (
    codex_usage_tokens,
    rollout_paths,
    run_tokens,
    session_tokens,
    turn_completed_tokens,
)
from dobby_subagent_mcp.backends.gemini.results import agy_usage_tokens, read_outcome, transcript_tokens
from dobby_subagent_mcp.models import (
    ProviderUsage,
    RunCost,
    TokenUsage,
    UsageWindow,
    UsageWindowCost,
)
from dobby_subagent_mcp.run_cost import add_tokens, token_count, window_costs
from dobby_subagent_mcp.usage import UsageReading

FIXTURES = Path(__file__).resolve().parent / "fixtures"
EXEC_EVENTS = FIXTURES / "codex-0.171-exec-jsonl" / "events.jsonl"
REVIEW = FIXTURES / "codex-0.171-v2-review"
ROOT_ROLLOUT = "rollout-2026-12-04T01-26-02-01a23fbb-30f2-7521-92ee-7886ceb2d80f.jsonl"


def _tokens(input_tokens: int, cached: int, output: int, reasoning: int | None) -> TokenUsage:
    return TokenUsage(
        input_tokens=input_tokens, cached_input_tokens=cached, output_tokens=output, reasoning_tokens=reasoning
    )


# ---------------------------------------------------------------- shared helpers


@pytest.mark.parametrize(("value", "expected"), [(0, 0), (7, 7), (-1, None), (True, None), ("5", None), (None, None)])
def test_a_count_is_a_whole_non_negative_number(value: object, expected: int | None) -> None:
    assert token_count(value) == expected


def test_adding_tokens_sums_every_part_and_reasoning_only_when_all_report_it() -> None:
    assert add_tokens([]) is None
    assert add_tokens([_tokens(10, 2, 5, 1), _tokens(20, 4, 6, 3)]) == _tokens(30, 6, 11, 4)
    assert add_tokens([_tokens(10, 2, 5, 1), _tokens(20, 4, 6, None)]) == _tokens(30, 6, 11, None)
    assert add_tokens(iter([_tokens(1, 0, 1, 0)])) == _tokens(1, 0, 1, 0)


def test_cost_defaults_say_nothing_was_counted_or_overlapped() -> None:
    cost = RunCost()

    assert (cost.tokens, cost.tokens_complete, cost.usage_windows, cost.usage_note, cost.concurrent_runs) == (
        None, False, None, None, False,
    )
    assert WorkerOutcome(worker_result=None).tokens is None
    assert WorkerOutcome(worker_result=None).tokens_complete is False
    reading = UsageReading(None, 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        reading.taken_at = 2.0  # type: ignore[misc]


# ---------------------------------------------------------------- Codex


def test_codex_usage_in_the_0171_shape_maps_field_for_field() -> None:
    line = next(
        json.loads(text) for text in EXEC_EVENTS.read_text(encoding="utf-8").splitlines()
        if json.loads(text).get("type") == "turn.completed"
    )

    assert codex_usage_tokens(line["usage"]) == _tokens(10, 0, 5, 0)
    assert turn_completed_tokens(EXEC_EVENTS.read_text(encoding="utf-8")) == _tokens(10, 0, 5, 0)


def test_codex_usage_defaults_a_missing_cached_count_and_leaves_reasoning_unknown() -> None:
    assert codex_usage_tokens({"input_tokens": 9, "output_tokens": 4}) == _tokens(9, 0, 4, None)
    assert codex_usage_tokens(
        {"input_tokens": 9, "cached_input_tokens": "x", "output_tokens": 4, "reasoning_output_tokens": -2}
    ) == _tokens(9, 0, 4, None)
    assert codex_usage_tokens({"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}) == _tokens(0, 0, 0, None)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
@pytest.mark.parametrize("bad", [True, -1, "5", None])
def test_codex_usage_without_whole_input_and_output_counts_is_none(field: str, bad: object) -> None:
    usage = {"input_tokens": 9, "output_tokens": 4, field: bad}

    assert codex_usage_tokens(usage) is None


def test_codex_usage_that_is_not_an_object_is_none() -> None:
    assert codex_usage_tokens(None) is None
    assert codex_usage_tokens([1, 2]) is None


def test_the_last_turn_completed_wins_and_nothing_else_counts() -> None:
    def line(kind: str, input_tokens: int) -> str:
        return json.dumps({"type": kind, "usage": {"input_tokens": input_tokens, "output_tokens": 1}})

    stdout = "\n".join([line("turn.completed", 5), line("item.completed", 50), line("turn.completed", 7)])

    assert turn_completed_tokens(stdout) == _tokens(7, 0, 1, None)
    assert turn_completed_tokens(line("turn.failed", 3) + "\n" + line("item.completed", 4)) is None
    assert turn_completed_tokens("") is None


def _sessions(tmp_path: Path, *names: str) -> Path:
    """A private CODEX_HOME holding the captured review's rollouts (all, or only ``names``)."""
    home = tmp_path / "codex-home"
    shutil.copytree(REVIEW / "sessions", home / "sessions")
    if names:
        for rollout in rollout_paths(home):
            if rollout.name not in names:
                rollout.unlink()
    return home


def _day(home: Path) -> Path:
    return home / "sessions" / "2026" / "12" / "04"


def test_every_captured_session_counts_once(tmp_path: Path) -> None:
    tokens, complete = session_tokens(_sessions(tmp_path))

    # The root's and both reviewers' last running totals, summed.
    assert tokens == _tokens(135243 + 104879 + 60267, 112640 + 74496 + 30464, 1602 + 291 + 339, 0 + 18 + 17)
    assert tokens == _tokens(300389, 217600, 2232, 35)
    assert complete is True


def test_the_root_rollout_alone_matches_the_streams_own_total(tmp_path: Path) -> None:
    streamed = turn_completed_tokens((REVIEW / "root-turn-completed.jsonl").read_text(encoding="utf-8"))

    assert session_tokens(_sessions(tmp_path, ROOT_ROLLOUT)) == (streamed, True)
    assert streamed == _tokens(135243, 112640, 1602, 0)


def test_a_later_token_count_without_info_is_skipped(tmp_path: Path) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    with (_day(home) / ROOT_ROLLOUT).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": None}}) + "\n")
        handle.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"x": 1}}}) + "\n")
        handle.write(json.dumps({"type": "response_item", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"input_tokens": 1, "output_tokens": 1}}}}) + "\n")
        handle.write('{"truncated')

    assert session_tokens(home) == (_tokens(135243, 112640, 1602, 0), True)


def test_a_later_total_is_used_over_an_earlier_one(tmp_path: Path) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    later = {"input_tokens": 200000, "cached_input_tokens": 1, "output_tokens": 2000, "reasoning_output_tokens": 3}
    with (_day(home) / ROOT_ROLLOUT).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": later}}})
            + "\n"
        )

    assert session_tokens(home) == (_tokens(200000, 1, 2000, 3), True)


@pytest.mark.parametrize(
    "content",
    [
        '{"type": "session_meta", "payload": {}}\n',
        json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"output_tokens": 1}}}}) + "\n",
    ],
)
def test_a_session_with_no_readable_total_leaves_the_count_incomplete(tmp_path: Path, content: str) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    (_day(home) / "rollout-extra.jsonl").write_text(content, encoding="utf-8")

    assert session_tokens(home) == (_tokens(135243, 112640, 1602, 0), False)


def test_only_unreadable_sessions_count_nothing(tmp_path: Path) -> None:
    home = tmp_path / "codex-home"
    (home / "sessions").mkdir(parents=True)
    (home / "sessions" / "rollout.jsonl").write_text('{"type": "session_meta"}\n', encoding="utf-8")

    assert session_tokens(home) == (None, False)


def test_a_blank_or_foreign_file_is_ignored(tmp_path: Path) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    (_day(home) / "rollout-new.jsonl").write_text(" \n\n", encoding="utf-8")
    (_day(home) / "notes.txt").write_text("not a rollout\n", encoding="utf-8")

    assert session_tokens(home) == (_tokens(135243, 112640, 1602, 0), True)


def test_a_linked_rollout_is_never_followed(tmp_path: Path) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    elsewhere = tmp_path / "elsewhere.jsonl"
    shutil.copy(_day(home) / ROOT_ROLLOUT, elsewhere)
    (_day(home) / "rollout-link.jsonl").symlink_to(elsewhere)

    assert session_tokens(home) == (_tokens(135243, 112640, 1602, 0), False)


def test_a_linked_sessions_directory_counts_nothing(tmp_path: Path) -> None:
    real = _sessions(tmp_path, ROOT_ROLLOUT)
    home = tmp_path / "other-home"
    home.mkdir()
    (home / "sessions").symlink_to(real / "sessions", target_is_directory=True)

    assert session_tokens(home) == (None, False)
    assert session_tokens(real) == (_tokens(135243, 112640, 1602, 0), True)


def test_a_fifo_rollout_never_blocks_and_is_uncounted(tmp_path: Path) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    fifo = _day(home) / "rollout-fifo.jsonl"
    os.mkfifo(fifo)

    assert call_unless_blocked(lambda: session_tokens(home), fifo) == (_tokens(135243, 112640, 1602, 0), False)


def test_only_the_tail_of_a_large_rollout_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _sessions(tmp_path)
    cap = 4096
    assert all(path.stat().st_size > cap for path in rollout_paths(home))
    monkeypatch.setattr(tokens_module, "ROLLOUT_TAIL_MAX_BYTES", cap)

    assert session_tokens(home) == (_tokens(300389, 217600, 2232, 35), True)


def test_a_missing_sessions_directory_counts_nothing(tmp_path: Path) -> None:
    assert session_tokens(tmp_path / "no-home") == (None, False)


def test_skipped_rollouts_are_exactly_the_ones_listed(tmp_path: Path) -> None:
    home = _sessions(tmp_path)
    root = _day(home) / ROOT_ROLLOUT

    assert session_tokens(home, skip=frozenset({root})) == (_tokens(300389 - 135243, 217600 - 112640, 2232 - 1602, 35), True)
    assert session_tokens(home, skip=frozenset(rollout_paths(home))) == (None, False)
    assert session_tokens(home, skip=frozenset({tmp_path / ROOT_ROLLOUT})) == (_tokens(300389, 217600, 2232, 35), True)


def test_rollouts_are_listed_without_following_a_linked_directory(tmp_path: Path) -> None:
    home = _sessions(tmp_path, ROOT_ROLLOUT)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "rollout-outside.jsonl").write_text("{}\n", encoding="utf-8")
    (_day(home) / "linked-dir").symlink_to(outside, target_is_directory=True)

    assert [path.name for path in rollout_paths(home)] == [ROOT_ROLLOUT]


def test_a_run_falls_back_to_the_stream_only_when_no_rollout_counted(tmp_path: Path) -> None:
    stdout = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}})
    empty = tmp_path / "empty-home"
    (empty / "sessions").mkdir(parents=True)

    # The stream holds the root's total only: complete for a direct run, never for a review.
    assert run_tokens(empty, stdout, orchestrated=False) == (_tokens(5, 0, 2, None), True)
    assert run_tokens(empty, stdout, orchestrated=True) == (_tokens(5, 0, 2, None), False)
    assert run_tokens(empty, "", orchestrated=False) == (None, False)
    # Counted rollouts win over the stream.
    assert run_tokens(_sessions(tmp_path), stdout, orchestrated=True) == (_tokens(300389, 217600, 2232, 35), True)
    root = _day(tmp_path / "codex-home") / ROOT_ROLLOUT
    assert run_tokens(tmp_path / "codex-home", stdout, skip={root}, orchestrated=True)[0] == _tokens(
        300389 - 135243, 217600 - 112640, 2232 - 1602, 35
    )


# ---------------------------------------------------------------- agy


def test_agy_usage_adds_cache_reads_to_input() -> None:
    usage = {"input_tokens": 14380, "output_tokens": 715, "thinking_tokens": 599, "cache_read_tokens": 9042,
             "total_tokens": 24736}

    assert agy_usage_tokens(usage) == _tokens(23422, 9042, 715, 599)


def test_agy_usage_defaults_missing_cache_reads_and_thinking() -> None:
    assert agy_usage_tokens({"input_tokens": 3, "output_tokens": 2}) == _tokens(3, 0, 2, None)
    assert agy_usage_tokens({"input_tokens": 3, "output_tokens": 2, "cache_read_tokens": True}) == _tokens(3, 0, 2, None)
    assert agy_usage_tokens({"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}) == _tokens(0, 0, 0, 0)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
@pytest.mark.parametrize("bad", [True, -1, "5", None])
def test_agy_usage_without_whole_input_and_output_counts_is_none(field: str, bad: object) -> None:
    assert agy_usage_tokens({"input_tokens": 3, "output_tokens": 2, field: bad}) is None


def test_agy_usage_that_is_not_an_object_is_none() -> None:
    assert agy_usage_tokens("3") is None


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


@pytest.mark.parametrize("interrupted", [False, True])
def test_agy_without_a_result_reports_no_tokens(interrupted: bool) -> None:
    assert read_outcome(_agy_stream(None), "", 0, interrupted=interrupted).tokens is None


def test_agy_transcript_tokens_count_model_calls_only() -> None:
    lines = [
        {"source": "USER_EXPLICIT", "input_tokens": 1000, "output_tokens": 1000},
        {"source": "MODEL", "input_tokens": 10457, "cache_read_tokens": 0, "output_tokens": 197, "tool_calls": []},
        {"source": "MODEL", "content": "no counts"},
        {"source": "MODEL", "input_tokens": 100, "cache_read_tokens": 50, "output_tokens": 3},
    ]
    text = "\n".join(json.dumps(line) for line in lines) + "\n{corrupt\n[1]\n"

    assert transcript_tokens(text) == _tokens(10557 + 50, 50, 200, None)
    assert transcript_tokens(json.dumps(lines[0]) + "\n") is None
    assert transcript_tokens("") is None


# ---------------------------------------------------------------- usage windows

NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
LATER = "2026-12-05T17:00:00Z"


def _usage(*windows: tuple[str, int, str | None]) -> ProviderUsage:
    return ProviderUsage(
        windows=[UsageWindow(window=name, remaining_percent=left, resets_at=reset) for name, left, reset in windows]
    )


def test_a_window_costs_what_was_left_before_minus_after() -> None:
    before = _usage(("5h", 90, LATER), ("weekly", 50, "2026-12-10T00:00:00Z"))
    after = _usage(("5h", 87, "2026-12-05T17:00:03Z"), ("weekly", 50, "2026-12-10T00:00:01Z"))

    assert window_costs(before, after, NOW) == [
        UsageWindowCost(window="5h", used_percent=3, remaining_percent=87, resets_at="2026-12-05T17:00:03Z"),
        UsageWindowCost(window="weekly", used_percent=0, remaining_percent=50, resets_at="2026-12-10T00:00:01Z"),
    ]


def test_more_left_after_or_a_window_missing_before_is_unmeasured() -> None:
    before = _usage(("5h", 80, LATER))
    after = _usage(("5h", 81, LATER), ("weekly", 70, None))

    assert [cost.used_percent for cost in window_costs(before, after, NOW)] == [None, None]
    assert [cost.remaining_percent for cost in window_costs(before, after, NOW)] == [81, 70]


@pytest.mark.parametrize(
    ("reset_offset", "used"),
    [(timedelta(0), None), (-timedelta(minutes=5), None), (timedelta(seconds=1), 4)],
)
def test_a_window_that_reset_during_the_run_is_unmeasured(reset_offset: timedelta, used: int | None) -> None:
    reset = (NOW + reset_offset).strftime("%Y-%m-%dT%H:%M:%SZ")
    before = _usage(("5h", 90, reset))
    after = _usage(("5h", 86, None))

    assert window_costs(before, after, NOW)[0].used_percent == used


@pytest.mark.parametrize(
    ("reset", "used"),
    [(None, 4), ("soon", 4), ("2026-12-05T11:00:00", None), ("2026-12-05T13:00:00", 4), ("2026-12-05T13:00:00+02:00", None)],
)
def test_a_reset_time_that_says_nothing_never_counts_as_a_reset(reset: str | None, used: int | None) -> None:
    # Without a zone a time is UTC, as the providers report it.
    assert window_costs(_usage(("5h", 90, reset)), _usage(("5h", 86, None)), NOW)[0].used_percent == used
