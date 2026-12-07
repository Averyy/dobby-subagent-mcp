"""agy's side of continue_run: resuming a conversation, and judging the turn a resumed conversation ends.

Streams are built by hand, in the shape ``agy --output-format stream-json`` writes: an ``init`` event naming the
conversation, ``step_update`` events whose indexes continue the conversation's own count, and a ``result`` that
reports the whole conversation's usage so far. The end-to-end flow, with a fake ``agy`` that keeps a conversation in
an SQLite file, is in ``test_gemini_continue_run.py``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp.backends.base import RunExit
from dobby_subagent_mcp.backends.gemini import runtime as runtime_module
from dobby_subagent_mcp.backends.gemini import worker as worker_module
from dobby_subagent_mcp.backends.gemini.command import build_gemini_command, build_gemini_settings, gemini_prompt
from dobby_subagent_mcp.backends.gemini.results import (
    ContinuedConversation,
    conversation_id,
    read_outcome,
)
from dobby_subagent_mcp.backends.gemini.worker import GeminiWorker
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.models import FollowUp, InvocationRequest, Provider, StopReason, TokenUsage, ToolName
from dobby_subagent_mcp.run_usage import without_inherited
from dobby_subagent_mcp.server import create_runner

CONVERSATION = "5b1f8e0a-2c4d-4e6f-9a1b-3c5d7e9f1a2b"
OTHER = "9c2d4f6a-1b3e-4a5c-8d7e-0f1a2b3c4d5e"
# What agy reports for a conversation so far: input_tokens leaves out cache_read_tokens.
PARENT_USAGE = TokenUsage(input_tokens=100, cached_input_tokens=40, output_tokens=10, reasoning_tokens=4)
CONTINUED = ContinuedConversation(CONVERSATION, PARENT_USAGE)
TOTAL = {"input_tokens": 90, "cache_read_tokens": 50, "output_tokens": 25, "thinking_tokens": 9}
# The conversation's total at the end of the follow-up, and what the follow-up itself used on top of PARENT_USAGE.
TOTAL_TOKENS = TokenUsage(input_tokens=140, cached_input_tokens=50, output_tokens=25, reasoning_tokens=9)
OWN = TokenUsage(input_tokens=40, cached_input_tokens=10, output_tokens=15, reasoning_tokens=5)
ANSWER = {
    "summary": "answered", "completeness": "full", "important_facts": ["f"], "next_steps": [],
    "files_changed": [], "warnings": [], "refused": False, "file_diffs": [],
}


def _stream(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def _init(conversation: object = CONVERSATION) -> dict:
    return {"event": "init", "conversation_id": conversation}


def _step(index: object, **fields: object) -> dict:
    return {"event": "step_update", "step_update": {"step_index": index, "step_type": "agent_response", **fields}}


def _finish(index: int, state: object = "DONE", **fields: object) -> dict:
    """A ``finish`` step_update; agy reports each tool step ``ACTIVE``, then ``DONE`` or ``ERROR``."""
    step = {"step_index": index, "step_type": "finish", "state": state, **fields}
    return {"event": "step_update", "step_update": {key: value for key, value in step.items() if value is not None}}


def _finish_tool(index: int, state: object = "DONE", *, at_step: bool = False, **info: object) -> dict:
    """The same call as a tool step: its name is ``finish`` in ``tool_info``, or at the step itself."""
    step: dict = {"step_index": index, "step_type": "tool", "state": state}
    if at_step:
        step["tool_name"] = "finish"
    else:
        step["tool_info"] = {"name": "finish", **info}
    return {"event": "step_update", "step_update": step}


def _result(status: str = "SUCCESS", **fields: object) -> dict:
    return {"event": "result", "result": {"status": status, "conversation_id": CONVERSATION, **fields}}


def _answered(**fields: object) -> dict:
    return _result(response=json.dumps(ANSWER), structured_output=ANSWER, usage=TOTAL, **fields)


def _resumed(*events: dict) -> str:
    """A resumed conversation's stream: its steps continue the count."""
    return _stream(_init(), _step(7), *events)


# ------------------------------------------------------------------ which conversation a stream names


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        ([_init()], CONVERSATION),
        ([{"event": "step_update"}, _init()], CONVERSATION),
        # Only the first init counts, even when it names nothing usable.
        ([_init(), _init(OTHER)], CONVERSATION),
        ([_init("fake"), _init(CONVERSATION)], None),
        ([{"event": "init"}], None),
        ([_init(None)], None),
        ([_init(CONVERSATION.upper())], None),
        ([_init(CONVERSATION + "\n")], None),
        ([_init(f"../{CONVERSATION}")], None),
        ([_init(7)], None),
        # Only an init event names the conversation.
        ([{"event": "step_update", "conversation_id": CONVERSATION}], None),
        ([_result()], None),
        ([], None),
    ],
)
def test_the_conversation_is_the_first_init_events_when_it_is_a_lowercase_uuid(events: list, expected: str | None) -> None:
    assert conversation_id(events) == expected


# ------------------------------------------------------------------ a fresh run is judged as before


def test_a_fresh_runs_answer_needs_no_proof_that_it_is_this_turns() -> None:
    """Nothing before a new conversation's first turn can leave a stale answer behind."""
    outcome = read_outcome(
        _stream(_init(), _step(0), _result(response="", structured_output=ANSWER, usage=TOTAL)),
        "", 0, interrupted=False,
    )

    assert outcome.error is None and outcome.worker_result.summary == "answered"
    assert outcome.tokens == outcome.conversation_tokens == TOTAL_TOKENS


def test_a_fresh_run_reports_the_conversation_it_started_and_that_it_ended_a_turn() -> None:
    outcome = read_outcome(_stream(_init(), _answered()), "", 0, interrupted=False)
    assert (outcome.conversation_id, outcome.result_seen) == (CONVERSATION, True)

    assert read_outcome(_stream(_init()), "", None, interrupted=True).result_seen is False
    assert read_outcome(_stream(_init()), "", 1, interrupted=False).result_seen is False
    assert read_outcome(_stream(_init()), "", None, interrupted=True).conversation_id == CONVERSATION


def test_a_fresh_run_ignores_what_a_follow_up_would_check() -> None:
    # A different id and a first step of 0 are what a new conversation looks like.
    outcome = read_outcome(
        _stream(_init(OTHER), _step(0), _answered(conversation_id=OTHER)), "", 0, interrupted=False
    )
    assert outcome.error is None and outcome.conversation_id == OTHER


# ------------------------------------------------------------------ hazard 1: a stale structured_output


@pytest.mark.parametrize(
    "proof",
    [
        pytest.param({"events": [_finish(8)], "response": ""}, id="a finish step"),
        pytest.param({"events": [_finish_tool(8)], "response": ""}, id="a finish tool"),
        pytest.param({"events": [_finish_tool(8, at_step=True)], "response": ""}, id="a finish tool named at the step"),
        pytest.param({"events": [_finish_tool(8, "ACTIVE"), _finish_tool(8)], "response": ""}, id="a finish tool that ended"),
        pytest.param(
            {"events": [_finish(8, "ACTIVE"), _finish(8)], "response": ""}, id="a finish step that started and ended"
        ),
        pytest.param(
            {"events": [_finish(8, "ERROR"), _finish(9)], "response": ""}, id="a finish that failed and was retried"
        ),
        pytest.param(
            {"events": [_finish(8, "ERROR"), _finish(8)], "response": ""}, id="a finish that failed and then ended"
        ),
        pytest.param(
            {"events": [_finish(8), _finish(9, "ACTIVE")], "response": ""}, id="a finish that ended before one that did not"
        ),
        pytest.param({"events": [_finish(1), _step(9)], "response": ""}, id="a finish step before other steps"),
        pytest.param({"events": [], "response": json.dumps(ANSWER)}, id="a response that is the answer"),
        pytest.param(
            {"events": [], "response": json.dumps(ANSWER, indent=3, sort_keys=True) + "\n"},
            id="a response that is the answer in another layout",
        ),
        pytest.param({"events": [_finish(8)], "response": "something else"}, id="a finish and another response"),
        pytest.param(
            {"events": [_finish(8, "ERROR")], "response": json.dumps(ANSWER)}, id="a failed finish and a response that is the answer"
        ),
    ],
)
def test_a_follow_ups_structured_output_is_trusted_when_this_turn_produced_it(proof: dict) -> None:
    stream = _resumed(*proof["events"], _result(response=proof["response"], structured_output=ANSWER, usage=TOTAL))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.error is None and outcome.worker_result.summary == "answered"
    assert outcome.stop_reason is None


@pytest.mark.parametrize(
    "response",
    [
        pytest.param("", id="an empty response"),
        pytest.param("  \n", id="a blank response"),
        pytest.param(None, id="no response"),
        pytest.param(7, id="a response that is no string"),
        pytest.param("I could not finish that.", id="prose"),
        pytest.param(json.dumps({**ANSWER, "summary": "the parent's"}), id="another answer"),
        pytest.param(json.dumps([ANSWER]), id="the answer in a list"),
        pytest.param("{", id="broken json"),
        pytest.param("[" * 100_000, id="json nested past the parser's limit"),
    ],
)
def test_a_follow_up_never_takes_the_continued_runs_answer_for_its_own(response: object) -> None:
    """A turn ended without answering still reports the conversation's previous structured_output."""
    stream = _resumed(_step(8), _result(response=response, structured_output=ANSWER, usage=TOTAL))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.worker_result is None
    assert (outcome.error, outcome.stop_reason) == (
        "agy returned no output matching the worker schema",
        StopReason.ERROR,
    )


def test_a_denial_that_ends_a_follow_ups_turn_is_a_violation_not_the_continued_runs_answer() -> None:
    denial = {"event": "step_update", "step_update": {
        "step_index": 8, "step_type": "tool", "state": "ERROR",
        "tool_info": {"name": "write_file", "error": {"message": "permission check failed: write_file denied"}},
    }}
    stream = _resumed(denial, _result(
        response="", structured_output=ANSWER, usage=TOTAL, denied_actions=[{"action": "write_file"}]
    ))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.worker_result is None
    assert outcome.stop_reason == StopReason.SANDBOX_VIOLATION
    assert outcome.error.startswith("agy ended the turn after denying a permission and returned no answer.")
    assert outcome.denied_actions == ("write_file",)
    assert outcome.sandbox_violations == ("permission check failed: write_file denied",)


def test_the_same_denial_in_a_fresh_run_is_judged_as_it_always_was() -> None:
    outcome = read_outcome(
        _stream(_init(), _step(0), _result(response="", structured_output=None, denied_actions=[{"action": "x"}])),
        "", 0, interrupted=False,
    )
    assert (outcome.worker_result, outcome.stop_reason) == (None, StopReason.SANDBOX_VIOLATION)


@pytest.mark.parametrize(
    "event",
    [
        {"event": "init", "step_update": {"step_type": "finish"}},
        {"event": "result", "step_update": {"step_type": "finish"}},
        {"event": "step_update", "step_update": "finish"},
        {"event": "step_update"},
        {"event": "step_update", "step_update": {"step_index": 8, "step_type": "tool", "tool_info": {"name": "run_command"}}},
        {"event": "step_update", "step_update": {"step_index": 8, "step_type": "agent_response", "text_delta": "finish"}},
    ],
)
def test_only_a_step_update_that_finishes_counts_as_a_finish(event: dict) -> None:
    stream = _resumed(event, _result(response="", structured_output=ANSWER, usage=TOTAL))
    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)
    assert outcome.worker_result is None


_FINISH_THAT_DID_NOT_COMPLETE = [
    pytest.param([_finish(8, "ERROR")], id="a finish step that failed"),
    pytest.param([_finish(8, "ACTIVE"), _finish(8, "ERROR")], id="a finish step that started and failed"),
    pytest.param([_finish(8, "ACTIVE")], id="a finish step that never ended"),
    pytest.param([_finish(8, None)], id="a finish step with no state"),
    pytest.param([_finish(8, "CANCELED")], id="a finish step that was cancelled"),
    pytest.param([_finish(8, "done")], id="a state in another case"),
    pytest.param(
        [_finish(8, "DONE", tool_info={"error": {"message": "output does not match the schema"}})],
        id="a finish step that ended with an error",
    ),
    pytest.param([_finish(8), _finish(8, "ERROR")], id="a finish step whose last report is a failure"),
    pytest.param([_finish(8, "ERROR"), _finish(9, "ACTIVE")], id="two finish steps, neither ended"),
    pytest.param([_finish_tool(8, "ERROR")], id="a finish tool that failed"),
    pytest.param([_finish_tool(8, "ACTIVE"), _finish_tool(8, "ERROR")], id="a finish tool that started and failed"),
    pytest.param([_finish_tool(8, "ACTIVE")], id="a finish tool that never ended"),
    pytest.param([_finish_tool(8, "DONE", error={"message": "denied"})], id="a finish tool that ended with an error"),
    pytest.param([_finish_tool(8, None, at_step=True)], id="a finish tool named at the step, with no state"),
    pytest.param([_finish_tool(8, "ERROR", at_step=True)], id="a finish tool named at the step that failed"),
]


@pytest.mark.parametrize("events", _FINISH_THAT_DID_NOT_COMPLETE)
def test_a_finish_that_did_not_complete_is_no_proof_that_this_turn_answered(events: list) -> None:
    """A failed ``finish`` call leaves the turn with an empty response and the previous turn's answer."""
    stream = _resumed(*events, _result(response="", structured_output=ANSWER, usage=TOTAL))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.worker_result is None
    assert (outcome.error, outcome.stop_reason) == ("agy returned no output matching the worker schema", StopReason.ERROR)


@pytest.mark.parametrize("events", _FINISH_THAT_DID_NOT_COMPLETE)
def test_a_denied_finish_ends_a_follow_up_as_a_violation_not_the_continued_runs_answer(events: list) -> None:
    stream = _resumed(
        *events,
        _result(response="", structured_output=ANSWER, usage=TOTAL, denied_actions=[{"action": "write_file"}]),
    )

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.worker_result is None
    assert outcome.stop_reason == StopReason.SANDBOX_VIOLATION
    assert outcome.sandbox_violations == ("permission denied: write_file",)


def test_a_finish_that_failed_in_a_fresh_run_is_judged_as_it_always_was() -> None:
    """Only a follow-up can inherit an answer, so only a follow-up asks for proof of one."""
    stream = _stream(_init(), _step(0), _finish(1, "ERROR"), _result(response="", structured_output=ANSWER, usage=TOTAL))

    outcome = read_outcome(stream, "", 0, interrupted=False)

    assert outcome.error is None and outcome.worker_result.summary == "answered"


@pytest.mark.parametrize(
    "events",
    [
        pytest.param([_finish(None, "ACTIVE"), _finish(None, "DONE")], id="reports with no index"),
        pytest.param([_finish(None, "DONE"), _finish(None, "ERROR")], id="one that ended among reports with no index"),
        pytest.param([_finish(True, "ERROR"), _finish(True, "DONE")], id="reports whose index is no integer"),
    ],
)
def test_a_finish_report_with_no_step_index_stands_alone(events: list) -> None:
    """Without an index it cannot be matched to a later report of the same call."""
    stream = _resumed(*events, _result(response="", structured_output=ANSWER, usage=TOTAL))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.error is None and outcome.worker_result.summary == "answered"


# ------------------------------------------------------------------ hazard 2: a conversation's cumulative usage


def test_a_follow_ups_tokens_are_what_the_conversation_used_since_the_continued_run_ended() -> None:
    outcome = read_outcome(_resumed(_finish(8), _answered()), "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.tokens == OWN
    # What the next follow-up takes off is the whole conversation's total.
    assert outcome.conversation_tokens == TOTAL_TOKENS


def test_a_follow_up_that_used_nothing_new_reports_zeros_not_none() -> None:
    same = {"input_tokens": 60, "cache_read_tokens": 40, "output_tokens": 10, "thinking_tokens": 4}
    stream = _resumed(_finish(8), _result(response=json.dumps(ANSWER), structured_output=ANSWER, usage=same))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.tokens == TokenUsage(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_tokens=0)


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"input_tokens": 59, "cache_read_tokens": 40, "output_tokens": 10, "thinking_tokens": 4}, id="input"),
        pytest.param({"input_tokens": 60, "cache_read_tokens": 39, "output_tokens": 10, "thinking_tokens": 4}, id="cached"),
        pytest.param({"input_tokens": 60, "cache_read_tokens": 40, "output_tokens": 9, "thinking_tokens": 4}, id="output"),
        pytest.param({"input_tokens": 60, "cache_read_tokens": 40, "output_tokens": 10, "thinking_tokens": 3}, id="reasoning"),
    ],
)
def test_a_total_that_does_not_cover_the_continued_runs_is_no_telling_what_the_follow_up_used(usage: dict) -> None:
    stream = _resumed(_finish(8), _result(response=json.dumps(ANSWER), structured_output=ANSWER, usage=usage))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.tokens is None
    assert outcome.error is None and outcome.worker_result is not None


@pytest.mark.parametrize(
    ("parent", "usage"),
    [
        pytest.param(None, TOTAL, id="the continued run reported no usage"),
        pytest.param(PARENT_USAGE, None, id="this run reported none"),
        pytest.param(PARENT_USAGE, {"input_tokens": 90}, id="this run's usage is partial"),
    ],
)
def test_a_follow_up_without_both_totals_reports_no_tokens(parent: TokenUsage | None, usage: dict | None) -> None:
    fields = {} if usage is None else {"usage": usage}
    stream = _resumed(_finish(8), _result(response=json.dumps(ANSWER), structured_output=ANSWER, **fields))

    outcome = read_outcome(
        stream, "", 0, interrupted=False, continued=ContinuedConversation(CONVERSATION, parent)
    )

    assert outcome.tokens is None
    assert outcome.worker_result is not None


def test_reasoning_is_reported_only_when_both_totals_report_it() -> None:
    parent = TokenUsage(input_tokens=100, cached_input_tokens=40, output_tokens=10, reasoning_tokens=None)
    stream = _resumed(_finish(8), _answered())

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=ContinuedConversation(CONVERSATION, parent))

    assert outcome.tokens == TokenUsage(input_tokens=40, cached_input_tokens=10, output_tokens=15, reasoning_tokens=None)


def test_a_follow_up_that_ended_in_error_still_counts_only_its_own_tokens() -> None:
    stream = _resumed(_result("ERROR", error="the model failed", usage=TOTAL))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.error == "agy ended with status ERROR: the model failed"
    assert outcome.tokens == OWN


def test_without_inherited_takes_each_kind_off_and_refuses_a_total_that_does_not_hold_it() -> None:
    total = TokenUsage(input_tokens=10, cached_input_tokens=5, output_tokens=3, reasoning_tokens=2)
    inherited = TokenUsage(input_tokens=4, cached_input_tokens=1, output_tokens=1, reasoning_tokens=1)
    assert without_inherited(total, inherited) == TokenUsage(
        input_tokens=6, cached_input_tokens=4, output_tokens=2, reasoning_tokens=1
    )
    assert without_inherited(total, total) == TokenUsage(
        input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_tokens=0
    )
    for kind in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"):
        assert without_inherited(total, total.model_copy(update={kind: getattr(total, kind) + 1})) is None
    unreasoned = total.model_copy(update={"reasoning_tokens": None})
    assert without_inherited(unreasoned, inherited).reasoning_tokens is None
    assert without_inherited(total, inherited.model_copy(update={"reasoning_tokens": None})).reasoning_tokens is None


# ------------------------------------------------------------------ a silent cold start


def test_the_conversation_a_follow_up_is_judged_against_cannot_be_changed() -> None:
    continued = ContinuedConversation(CONVERSATION, PARENT_USAGE)

    with pytest.raises(dataclasses.FrozenInstanceError):
        continued.conversation_id = OTHER  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        continued.usage = None  # type: ignore[misc]
    assert continued == CONTINUED


def test_a_follow_up_that_resumed_its_conversation_is_accepted() -> None:
    outcome = read_outcome(_resumed(_finish(8), _answered()), "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.error is None and outcome.conversation_id == CONVERSATION


@pytest.mark.parametrize(
    ("events", "message"),
    [
        pytest.param(
            [{"event": "step_update", "step_update": {"step_index": 0, "step_type": "agent_response"}}, _finish(1),
             _answered()],
            f"agy started a new conversation instead of resuming {CONVERSATION}: its first step was step 0, so this "
            "follow-up ran without its session",
            id="the first step is step 0",
        ),
        pytest.param(
            [{"event": "step_update", "step_update": {"step_type": "tool"}}, _step(True), _step(0), _answered()],
            f"agy started a new conversation instead of resuming {CONVERSATION}: its first step was step 0, so this "
            "follow-up ran without its session",
            id="step 0 after steps that carry no integer index",
        ),
    ],
)
def test_a_follow_up_whose_steps_start_over_has_no_session(events: list, message: str) -> None:
    stream = _stream(_init(), *events)

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.worker_result is None
    assert (outcome.error, outcome.stop_reason) == (message, StopReason.ERROR)
    assert outcome.conversation_id is None and outcome.result_seen is True
    # Its tokens are the whole new conversation's, which is not what it used on top of the continued one.
    assert outcome.tokens is None


@pytest.mark.parametrize(
    ("init", "result_id", "message"),
    [
        pytest.param(
            None, CONVERSATION,
            f"agy did not report which conversation it resumed (expected {CONVERSATION}), so Dobby cannot tell "
            "that this follow-up continued its session",
            id="no init event",
        ),
        pytest.param(
            _init("fake"), CONVERSATION,
            f"agy did not report which conversation it resumed (expected {CONVERSATION}), so Dobby cannot tell "
            "that this follow-up continued its session",
            id="an init that names no uuid",
        ),
        pytest.param(
            _init(OTHER), CONVERSATION,
            f"agy resumed conversation {OTHER} instead of {CONVERSATION}, so this follow-up did not continue its "
            "session",
            id="another conversation",
        ),
        pytest.param(
            _init(), OTHER,
            f"agy ended in conversation {OTHER} instead of {CONVERSATION}, so this follow-up did not continue its "
            "session",
            id="a result in another conversation",
        ),
    ],
)
def test_a_follow_up_in_another_conversation_than_the_one_it_continued_fails(
    init: dict | None, result_id: str, message: str
) -> None:
    stream = _stream(*([init] if init else []), _step(7), _finish(8), _answered(conversation_id=result_id))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.worker_result is None
    assert (outcome.error, outcome.stop_reason) == (message, StopReason.ERROR)
    assert outcome.conversation_id is None


def test_a_result_that_names_no_conversation_is_taken_on_the_inits_word() -> None:
    result = _answered()
    del result["result"]["conversation_id"]

    outcome = read_outcome(_resumed(_finish(8), result), "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.error is None


def test_a_turn_with_no_steps_is_judged_on_its_conversation_alone() -> None:
    outcome = read_outcome(_stream(_init(), _answered()), "", 0, interrupted=False, continued=CONTINUED)
    assert outcome.error is None


def test_only_the_first_step_says_whether_the_conversation_continued() -> None:
    stream = _stream(_init(), _step(7), _step(0), _finish(8), _answered())
    assert read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED).error is None


def test_a_follow_up_agy_itself_failed_is_reported_as_agy_reported_it() -> None:
    """A failure names its own cause even when the stream also shows no resumed conversation."""
    stream = _stream(_result("ERROR", error="5-hour usage limit reached", conversation_id=OTHER))

    outcome = read_outcome(stream, "", 0, interrupted=False, continued=CONTINUED)

    assert outcome.error == "agy ended with status ERROR: 5-hour usage limit reached"
    assert outcome.conversation_id is None


def test_a_follow_up_that_failed_in_its_own_conversation_keeps_it() -> None:
    outcome = read_outcome(_resumed(_result("ERROR", error="boom")), "", 0, interrupted=False, continued=CONTINUED)
    assert (outcome.conversation_id, outcome.result_seen) == (CONVERSATION, True)


@pytest.mark.parametrize(("init", "kept"), [(_init(), CONVERSATION), (_init(OTHER), None), (None, None)])
def test_a_follow_up_stopped_before_its_result_keeps_only_the_conversation_it_continued(
    init: dict | None, kept: str | None
) -> None:
    outcome = read_outcome(_stream(*([init] if init else []), _step(7)), "", None, interrupted=True, continued=CONTINUED)

    assert outcome.conversation_id == kept and outcome.result_seen is False
    assert outcome.error is None


# ------------------------------------------------------------------ launching a resume


@pytest.fixture
def user_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user-home"
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / ".gemini" / "config").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(worker_module, "ensure_gemini_platform", lambda: None)
    return home.resolve()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo.resolve()


def _prepared(tmp_path: Path, tool: ToolName, follow_up: FollowUp | None):  # type: ignore[no-untyped-def]
    request = InvocationRequest(
        prompt="p", repo_root=str(_repo(tmp_path)), provider=Provider.GEMINI, model="gemini-test"
    )
    spec = create_runner().prepare(tool, request, follow_up=follow_up)
    worker = GeminiWorker("agy", Path("schema.json"), Path("agents"))
    runtime = worker.prepare_runtime(spec)
    return spec, worker, runtime


def _command(spec, runtime):  # type: ignore[no-untyped-def]
    return build_gemini_command(spec, "agy", runtime, "{}", ())


@pytest.mark.parametrize("tool", [ToolName.PLAN, ToolName.BUILD])
def test_a_follow_up_resumes_its_conversation_and_is_otherwise_launched_as_a_new_run(
    tmp_path: Path, user_home: Path, tool: ToolName
) -> None:
    fresh_spec, _worker, fresh_runtime = _prepared(tmp_path / "fresh", tool, None)
    follow_spec, _worker, follow_runtime = _prepared(
        tmp_path / "follow",
        tool,
        FollowUp(parent_task_id="parent", session_id=CONVERSATION, workspace_task_id="parent"),
    )

    fresh = _command(fresh_spec, fresh_runtime)
    follow = _command(follow_spec, follow_runtime)

    assert follow.argv[-2:] == ["--conversation", CONVERSATION]
    assert "--conversation" not in fresh.argv
    private = str(follow_runtime.private_root)
    # The same options in the same order, with this run's own settings, schema and effort.
    assert [arg.replace(private, "<runtime>") for arg in follow.argv[:-2]] == [
        arg.replace(str(fresh_runtime.private_root), "<runtime>") for arg in fresh.argv
    ]
    assert follow.argv[follow.argv.index("--settings") + 1] == str(follow_runtime.settings_path)
    assert follow.argv[follow.argv.index("--json-schema") + 1] == str(follow_runtime.output_schema_path)
    # Worked out again from the repository as it is now, as for a new run: mode, sandbox, rules and MCP policy.
    settings = json.loads(follow_runtime.settings_path.read_text(encoding="utf-8"))
    assert settings["agentMode"] == "" and settings["enableTerminalSandbox"] is True
    assert settings["permissions"]["deny"][-1] == "mcp(*)"
    assert any(rule.startswith("write_file(") and rule.endswith("/.git)") for rule in settings["permissions"]["deny"]) is (
        tool == ToolName.BUILD
    )
    assert follow.env_overrides == {
        key: value.replace(str(fresh_runtime.private_root), private) for key, value in fresh.env_overrides.items()
    }


def test_a_follow_up_gets_a_runtime_of_its_own_with_no_conversation_in_it_until_one_is_restored(
    tmp_path: Path, user_home: Path
) -> None:
    _spec, _worker, runtime = _prepared(
        tmp_path, ToolName.PLAN, FollowUp(parent_task_id="parent", session_id=CONVERSATION)
    )

    assert runtime.state_root == runtime.home / ".gemini" / "antigravity-cli"
    assert not runtime.conversation_database(CONVERSATION).exists()
    assert runtime.conversation_database(CONVERSATION) == runtime.state_root / "conversations" / f"{CONVERSATION}.db"
    # The one place the restore puts a conversation exists already, empty.
    assert list(runtime.state_root.iterdir()) == []


# ------------------------------------------------------------------ where a resumed conversation runs commands


FIRST_RUN = FollowUp(parent_task_id="parent", session_id=CONVERSATION, workspace_task_id="first-run")


def _launch_directory(spec, runtime):  # type: ignore[no-untyped-def]
    schema = runtime.private_root / "schema.json"
    schema.write_text("{}", encoding="utf-8")
    return GeminiWorker("agy", schema, Path("agents")).launch(spec, runtime, None, "p").cwd


def test_a_follow_up_runs_in_the_workspace_of_the_run_that_started_its_conversation(
    tmp_path: Path, user_home: Path
) -> None:
    fresh_spec, _worker, fresh = _prepared(tmp_path / "fresh", ToolName.BUILD, None)
    follow_spec, _worker, follow = _prepared(tmp_path / "follow", ToolName.BUILD, FIRST_RUN)

    workspace = follow.private_root.parent / "first-run" / "workspace"
    assert follow.conversation_workspace == workspace and follow.agy_directory == workspace
    assert fresh.conversation_workspace is None and fresh.agy_directory == fresh.workspace
    # Preparing the runtime only names it; it is put back just before launch.
    assert not os.path.lexists(workspace.parent)
    assert _launch_directory(fresh_spec, fresh) == fresh.workspace
    assert _launch_directory(follow_spec, follow) == workspace
    # agy's version is asked for in the run's own empty directory.
    assert follow.workspace == follow.private_root / "workspace" and follow.workspace.is_dir()


@pytest.mark.parametrize("tool", [ToolName.PLAN, ToolName.BUILD])
def test_only_a_follow_up_may_not_write_its_working_directory(tmp_path: Path, user_home: Path, tool: ToolName) -> None:
    """Its follow-ups share it, and agy acts on what its workspace holds."""
    fresh_spec, _worker, fresh = _prepared(tmp_path / "fresh", tool, None)
    follow_spec, _worker, follow = _prepared(tmp_path / "follow", tool, FIRST_RUN)

    fresh_settings, _env = build_gemini_settings(fresh_spec, fresh, ())
    follow_settings, _env = build_gemini_settings(follow_spec, follow, ())

    denied = f"write_file({follow.conversation_workspace})"
    assert denied in follow_settings["permissions"]["deny"]
    assert not any(rule.endswith("/workspace)") for rule in fresh_settings["permissions"]["deny"])
    note = "In this follow-up your current directory is read-only"
    assert note in gemini_prompt("task", follow_spec, subagents=False)
    assert note not in gemini_prompt("task", fresh_spec, subagents=False)


def test_the_worker_holds_the_conversations_workspace_until_it_is_released(tmp_path: Path, user_home: Path) -> None:
    spec, worker, runtime = _prepared(tmp_path, ToolName.PLAN, FIRST_RUN)

    worker.hold_session_workspace(spec, runtime)

    assert runtime.conversation_workspace.is_dir() and list(runtime.conversation_workspace.iterdir()) == []
    worker.release_session_workspace()
    assert not os.path.lexists(runtime.conversation_workspace.parent)
    # Nothing held: releasing again does nothing.
    worker.release_session_workspace()


def test_a_new_run_holds_no_workspace(tmp_path: Path, user_home: Path) -> None:
    spec, worker, runtime = _prepared(tmp_path, ToolName.PLAN, None)
    before = sorted(path.name for path in runtime.private_root.parent.iterdir())

    worker.hold_session_workspace(spec, runtime)
    worker.release_session_workspace()

    assert sorted(path.name for path in runtime.private_root.parent.iterdir()) == before


# ------------------------------------------------------------------ the restored database


def _database(directory: Path, content: bytes) -> Path:
    path = directory / f"{CONVERSATION}.db"
    directory.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


SQLITE_HEADER = b"SQLite format 3\x00"


@pytest.mark.parametrize("content", [SQLITE_HEADER, SQLITE_HEADER + b"pages" * 100])
def test_a_restored_sqlite_database_passes(tmp_path: Path, content: bytes) -> None:
    runtime_module.check_conversation_database(_database(tmp_path, content))


@pytest.mark.parametrize(
    "content",
    [b"", b"SQLite format 3", SQLITE_HEADER[:-1] + b"1", b"not a database at all", b"\x00" * 64, b" " + SQLITE_HEADER],
)
def test_a_restored_file_that_is_not_an_sqlite_database_stops_the_follow_up(tmp_path: Path, content: bytes) -> None:
    path = _database(tmp_path, content)
    with pytest.raises(RunnerError) as caught:
        runtime_module.check_conversation_database(path)
    assert str(caught.value) == f"The restored conversation {path.name} is empty or not an SQLite database."


def test_a_missing_restored_conversation_stops_the_follow_up(tmp_path: Path) -> None:
    with pytest.raises(RunnerError) as caught:
        runtime_module.check_conversation_database(tmp_path / f"{CONVERSATION}.db")
    assert str(caught.value) == f"The restored conversation {CONVERSATION}.db cannot be opened: No such file or directory."


def test_a_restored_conversation_that_is_a_link_is_not_followed(tmp_path: Path) -> None:
    real = _database(tmp_path / "real", SQLITE_HEADER)
    link = tmp_path / "state" / real.name
    link.parent.mkdir()
    link.symlink_to(real)
    with pytest.raises(RunnerError) as caught:
        runtime_module.check_conversation_database(link)
    assert str(caught.value) == f"The restored conversation {link.name} cannot be opened: it is a symbolic link."


def test_a_restored_conversation_that_is_a_directory_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / f"{CONVERSATION}.db"
    directory.mkdir()
    with pytest.raises(RunnerError, match="is not a regular file"):
        runtime_module.check_conversation_database(directory)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        pytest.param(OSError(errno.EIO, "Input/output error"), "Input/output error", id="a system error"),
        pytest.param(OSError("the disk is gone"), "the disk is gone", id="an error with no system text"),
    ],
)
def test_a_restored_conversation_that_cannot_be_read_stops_the_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: OSError, reason: str
) -> None:
    path = _database(tmp_path, SQLITE_HEADER)

    def refuse(fd: int, length: int) -> bytes:
        raise failure

    monkeypatch.setattr(runtime_module.os, "read", refuse)
    with pytest.raises(RunnerError) as caught:
        runtime_module.check_conversation_database(path)
    monkeypatch.undo()

    assert str(caught.value) == f"The restored conversation {path.name} cannot be read: {reason}."


def test_a_restored_conversation_that_is_a_fifo_never_blocks(tmp_path: Path) -> None:
    fifo = tmp_path / f"{CONVERSATION}.db"
    os.mkfifo(fifo)
    outcome = call_unless_blocked(lambda: _check_raises(fifo), fifo)
    assert outcome == "refused"


def _check_raises(path: Path) -> str:
    try:
        runtime_module.check_conversation_database(path)
    except RunnerError as exc:
        assert "is not a regular file" in str(exc)
        return "refused"
    return "accepted"


def test_the_worker_checks_the_conversation_in_its_own_runtime(tmp_path: Path, user_home: Path) -> None:
    spec, worker, runtime = _prepared(tmp_path, ToolName.PLAN, FollowUp(parent_task_id="parent", session_id=CONVERSATION))

    with pytest.raises(RunnerError, match="cannot be opened"):
        worker.check_restored_session(spec, runtime, CONVERSATION)

    _database(runtime.state_root / "conversations", SQLITE_HEADER)
    worker.check_restored_session(spec, runtime, CONVERSATION)


# ------------------------------------------------------------------ the oldest agy that can resume


def _version_binary(tmp_path: Path, version: str) -> Path:
    binary = tmp_path / f"agy-{version}"
    binary.write_text(f'#!/bin/sh\necho "agy {version}"\n', encoding="utf-8")
    binary.chmod(0o755)
    return binary


def _ready(binary: Path, tmp_path: Path, **kwargs: object) -> None:
    asyncio.run(
        runtime_module.ensure_agy_ready(str(binary), tmp_path, dict(os.environ), time.monotonic() + 30, **kwargs)
    )


def test_any_supported_agy_runs_a_new_conversation(tmp_path: Path) -> None:
    _ready(_version_binary(tmp_path, "1.5.24"), tmp_path)
    with pytest.raises(RunnerError, match=r"agy 1\.5\.23 is too old; Dobby needs 1\.5\.24 or newer$"):
        _ready(_version_binary(tmp_path, "1.5.23"), tmp_path)


def test_resuming_a_conversation_needs_the_agy_it_was_verified_on(tmp_path: Path) -> None:
    assert runtime_module.FOLLOW_UP_MINIMUM_AGY_VERSION == (1, 5, 25)
    _ready(_version_binary(tmp_path, "1.5.25"), tmp_path, follow_up=True)
    _ready(_version_binary(tmp_path, "1.6.0"), tmp_path, follow_up=True)
    with pytest.raises(RunnerError) as caught:
        _ready(_version_binary(tmp_path, "1.5.24"), tmp_path, follow_up=True)
    assert str(caught.value) == "agy 1.5.24 is too old; Dobby needs 1.5.25 or newer for a continue_run follow-up"


def test_a_follow_up_checks_for_the_newer_agy_and_a_new_run_does_not(
    tmp_path: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []

    async def ready(*args: object, **kwargs: object) -> None:
        seen.append(kwargs)

    monkeypatch.setattr(worker_module, "ensure_agy_ready", ready)
    fresh_spec, worker, fresh_runtime = _prepared(tmp_path / "fresh", ToolName.PLAN, None)
    follow_spec, _worker, follow_runtime = _prepared(
        tmp_path / "follow", ToolName.PLAN, FollowUp(parent_task_id="parent", session_id=CONVERSATION)
    )

    asyncio.run(worker.check_cli(fresh_spec, fresh_runtime, time.monotonic() + 30))
    asyncio.run(worker.check_cli(follow_spec, follow_runtime, time.monotonic() + 30))

    assert seen == [{}, {"follow_up": True}]


# ------------------------------------------------------------------ what the worker reports for retention


def _exit(code: int | None = 0, *, interrupted: bool = False) -> RunExit:
    return RunExit(exit_code=code, timeout_hit=interrupted, stall_hit=False, duration_ms=5)


def _outcome(tmp_path: Path, user_home: Path, stdout: str, run: RunExit, follow_up: FollowUp | None = None):  # type: ignore[no-untyped-def]
    spec, worker, runtime = _prepared(tmp_path, ToolName.PLAN, follow_up)
    return asyncio.run(worker.read_outcome(spec, runtime, None, run, stdout, ""))  # type: ignore[arg-type]


FOLLOW_UP = FollowUp(parent_task_id="parent", session_id=CONVERSATION, parent_usage=PARENT_USAGE)


def test_a_clean_run_that_ended_a_turn_offers_its_conversation_and_the_usage_it_ended_on(
    tmp_path: Path, user_home: Path
) -> None:
    outcome = _outcome(tmp_path, user_home, _stream(_init(), _step(0), _answered()), _exit(0))

    assert outcome.session_id == CONVERSATION
    assert outcome.session_usage == TOTAL_TOKENS
    assert outcome.tokens == outcome.session_usage and outcome.tokens_complete is True


@pytest.mark.parametrize(
    ("stdout", "run"),
    [
        pytest.param(_stream(_init(), _step(0), _answered()), _exit(1), id="a failing exit"),
        pytest.param(_stream(_init(), _step(0), _answered()), _exit(None), id="an exit nobody saw"),
        pytest.param(_stream(_init(), _step(0), _answered()), _exit(0, interrupted=True), id="stopped by Dobby"),
        pytest.param(_stream(_init(), _step(0)), _exit(0), id="no result event"),
        pytest.param(_stream(_step(0), _answered()), _exit(0), id="no init event"),
        pytest.param(_stream(_init("fake"), _step(0), _answered()), _exit(0), id="no conversation id"),
    ],
)
def test_a_run_that_did_not_cleanly_end_a_turn_offers_no_conversation(
    tmp_path: Path, user_home: Path, stdout: str, run: RunExit
) -> None:
    assert _outcome(tmp_path, user_home, stdout, run).session_id is None


def test_a_failed_turn_in_its_own_conversation_is_still_offered(tmp_path: Path, user_home: Path) -> None:
    outcome = _outcome(tmp_path, user_home, _stream(_init(), _step(0), _result("ERROR", error="boom")), _exit(0))
    assert outcome.session_id == CONVERSATION and outcome.error is not None


def test_a_follow_up_offers_its_conversation_only_when_it_resumed_the_one_it_continued(
    tmp_path: Path, user_home: Path
) -> None:
    good = _outcome(tmp_path / "good", user_home, _resumed(_finish(8), _answered()), _exit(0), FOLLOW_UP)
    assert good.session_id == CONVERSATION and good.error is None
    # The conversation total it ends on, which the next follow-up takes off, and its own use.
    assert good.session_usage == TOTAL_TOKENS
    assert good.tokens == OWN and good.tokens_complete is True

    cold = _outcome(tmp_path / "cold", user_home, _stream(_init(OTHER), _step(0), _answered(conversation_id=OTHER)),
                    _exit(0), FOLLOW_UP)
    assert cold.session_id is None and cold.worker_result is None and cold.error is not None
    assert cold.tokens is None and cold.tokens_complete is False


def test_a_follow_ups_tokens_are_incomplete_when_the_continued_runs_total_is_unknown(
    tmp_path: Path, user_home: Path
) -> None:
    follow_up = FollowUp(parent_task_id="parent", session_id=CONVERSATION)

    outcome = _outcome(tmp_path, user_home, _resumed(_finish(8), _answered()), _exit(0), follow_up)

    assert outcome.tokens is None and outcome.tokens_complete is False
    assert outcome.worker_result is not None and outcome.session_usage is not None


def test_a_conversation_is_read_with_the_follow_ups_parent_usage_only_for_a_follow_up(
    tmp_path: Path, user_home: Path
) -> None:
    stdout = _stream(_init(), _step(0), _result(response="", structured_output=ANSWER, usage=TOTAL))
    assert _outcome(tmp_path / "fresh", user_home, stdout, _exit(0)).worker_result is not None
    # The same stream as a follow-up's: no finish step, and a response that is not the answer.
    outcome = _outcome(
        tmp_path / "follow", user_home,
        _stream(_init(), _step(7), _result(response="", structured_output=ANSWER, usage=TOTAL)), _exit(0), FOLLOW_UP,
    )
    assert outcome.worker_result is None


def test_the_live_probe_reads_the_facts_a_real_stream_would_pin(tmp_path: Path) -> None:
    """The live follow-up test prints these for the first real run; a bug in it would show only then."""
    from test_live_gemini import _resumed_stream_facts

    log = tmp_path / ".dobby" / "runs" / "t1" / "stdout.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        _stream(
            _init(), _step(7), _finish(8, "ACTIVE"),
            _finish(8, "ERROR", tool_info={"name": "x", "error": {"m": 1}}), _answered(),
        ) + "not json\n[]\n",
        encoding="utf-8",
    )

    facts = _resumed_stream_facts(tmp_path, "t1")

    assert facts["first_step_index"] == 7
    assert facts["steps_seen_as_type_tool_state"] == [
        ("agent_response", "None", "None"), ("finish", "None", "ACTIVE"), ("finish", "x", "ERROR"),
    ]
    assert [report["state"] for report in facts["finish_reports"]] == ["ACTIVE", "ERROR"]
    assert facts["finish_reports"][1]["tool_info_error"] == {"m": 1}
    assert facts["result"] == {
        "status": "SUCCESS", "conversation_id": CONVERSATION, "response_is_the_structured_output": True,
    }
