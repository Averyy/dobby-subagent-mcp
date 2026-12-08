"""agy's side of continue_run: resuming a conversation, and judging the turn a resumed conversation ends.

Streams are built by hand, in the shape ``agy --output-format stream-json`` writes: an ``init`` event naming the
conversation, ``step_update`` events whose indexes continue the conversation's own count, and a ``result`` that
reports the whole conversation's usage so far. The end-to-end flow, with a fake ``agy`` that keeps a conversation in
an SQLite file, is in ``test_gemini_continue_run.py``.
"""

from __future__ import annotations

import json

import pytest

from dobby_subagent_mcp.backends.gemini.results import (
    ContinuedConversation,
    read_outcome,
)
from dobby_subagent_mcp.models import StopReason, TokenUsage

CONVERSATION = "5b1f8e0a-2c4d-4e6f-9a1b-3c5d7e9f1a2b"
OTHER = "9c2d4f6a-1b3e-4a5c-8d7e-0f1a2b3c4d5e"
# What agy reports for a conversation so far: input_tokens leaves out cache_read_tokens.
PARENT_USAGE = TokenUsage(input_tokens=100, cached_input_tokens=40, output_tokens=10, reasoning_tokens=4)
CONTINUED = ContinuedConversation(CONVERSATION, PARENT_USAGE)
TOTAL = {"input_tokens": 90, "cache_read_tokens": 50, "output_tokens": 25, "thinking_tokens": 9}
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


def _result(status: str = "SUCCESS", **fields: object) -> dict:
    return {"event": "result", "result": {"status": status, "conversation_id": CONVERSATION, **fields}}


def _answered(**fields: object) -> dict:
    return _result(response=json.dumps(ANSWER), structured_output=ANSWER, usage=TOTAL, **fields)


def _resumed(*events: dict) -> str:
    """A resumed conversation's stream: its steps continue the count."""
    return _stream(_init(), _step(7), *events)


# ------------------------------------------------------------------ which conversation a stream names


# ------------------------------------------------------------------ a fresh run is judged as before


# ------------------------------------------------------------------ hazard 1: a stale structured_output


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


# ------------------------------------------------------------------ hazard 2: a conversation's cumulative usage


# ------------------------------------------------------------------ a silent cold start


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


# ------------------------------------------------------------------ launching a resume


# ------------------------------------------------------------------ where a resumed conversation runs commands


# ------------------------------------------------------------------ the restored database


# ------------------------------------------------------------------ the oldest agy that can resume


# ------------------------------------------------------------------ what the worker reports for retention
