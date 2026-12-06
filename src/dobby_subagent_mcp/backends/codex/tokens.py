"""Tokens a Codex run's model calls used.

Each session's rollout in the run's private ``CODEX_HOME`` logs ``token_count``
events whose ``info.total_token_usage`` is that thread's running total, so the
last one in each file, summed over the files, counts the root and every
reviewer once. ``codex exec``'s own ``turn.completed`` event carries the same
total for the root thread alone, and stands in when no rollout could be read.

A thread forked from another (a continue_run follow-up) starts from that
thread's running total: its first ``token_count`` already holds everything the
continued session used. Its own use is what is left after taking off the
continued session's last total, read from that session's rollout, which was in
the private home before the worker launched.

A ``danger`` worker can write the private runtime, so the rollouts are read
like any artifact a worker could have replaced: only as regular files, never
through a link, never a FIFO, and only their tail past a size cap.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
import json
import os
from pathlib import Path

from dobby_subagent_mcp.fsutil import read_regular_file
from dobby_subagent_mcp.jsonl import parse_jsonl_text
from dobby_subagent_mcp.models import TokenUsage
from dobby_subagent_mcp.run_usage import add_tokens, token_count


# The end of a rollout read for its last total. A long multi-lens review with
# history.persistence=save-all writes hundreds of MB; the totals are cumulative,
# so the tail holds the last one.
ROLLOUT_TAIL_MAX_BYTES = 16 * 1024 * 1024


def codex_usage_tokens(usage: object) -> TokenUsage | None:
    """A Codex usage object as ``TokenUsage``; None without whole input and output counts.

    Codex's ``input_tokens`` already includes the cached part.
    """
    if not isinstance(usage, dict):
        return None
    input_tokens = token_count(usage.get("input_tokens"))
    output_tokens = token_count(usage.get("output_tokens"))
    if input_tokens is None or output_tokens is None:
        return None
    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=token_count(usage.get("cached_input_tokens")) or 0,
        output_tokens=output_tokens,
        reasoning_tokens=token_count(usage.get("reasoning_output_tokens")),
    )


def turn_completed_tokens(stdout: str) -> TokenUsage | None:
    """The usage of the last ``turn.completed`` event on ``codex exec --json``'s stdout."""
    usage = None
    for payload in parse_jsonl_text(stdout):
        if payload.get("type") == "turn.completed":
            usage = payload.get("usage")
    return codex_usage_tokens(usage)


def rollout_paths(codex_home: Path) -> Iterator[Path]:
    """Every ``*.jsonl`` file under ``codex_home/sessions``, without following a link."""
    for directory, _dirs, files in os.walk(codex_home / "sessions", followlinks=False):
        for name in files:
            if name.endswith(".jsonl"):
                yield Path(directory) / name


def _last_total(text: str) -> TokenUsage | None:
    """The running total in the last ``token_count`` event that has one."""
    for line in reversed(text.split("\n")):
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        payload = record.get("payload") if isinstance(record, dict) and record.get("type") == "event_msg" else None
        if not isinstance(payload, dict) or payload.get("type") != "token_count":
            continue
        info = payload.get("info")
        total = info.get("total_token_usage") if isinstance(info, dict) else None
        if isinstance(total, dict):
            return codex_usage_tokens(total)
    return None


def _tail_text(path: Path) -> str | None:
    """The end of the rollout at ``path`` (see ``ROLLOUT_TAIL_MAX_BYTES``); None when it cannot be read as a regular file."""
    read = read_regular_file(path, max_bytes=ROLLOUT_TAIL_MAX_BYTES, keep_tail=True)
    return None if read.data is None else read.data.decode("utf-8", errors="replace")


def session_tokens(codex_home: Path, *, skip: Collection[Path] = ()) -> tuple[TokenUsage | None, bool]:
    """(the tokens every rollout under ``codex_home`` reports, whether every one was counted).

    Rollouts in ``skip`` are left out: ones already there when the worker
    started belong to an earlier run. A blank rollout is one Codex created
    and had not written yet. One that could not be read, or holds no total,
    is uncounted, which leaves the sum a lower bound.
    """
    if os.path.islink(codex_home / "sessions"):
        return None, False
    counted: list[TokenUsage] = []
    uncounted = 0
    for path in rollout_paths(codex_home):
        if path in skip:
            continue
        text = _tail_text(path)
        if text is None:
            uncounted += 1
            continue
        if not text.strip():
            continue
        total = _last_total(text)
        if total is None:
            uncounted += 1
        else:
            counted.append(total)
    return add_tokens(counted), bool(counted) and uncounted == 0


def continued_session_total(rollouts: Collection[Path], session_id: str) -> TokenUsage | None:
    """The running total the continued session's rollout ended on.

    ``rollouts`` are the ones already in the private home at launch. None
    unless exactly one is the session's (its name ends ``-<session id>.jsonl``)
    and can be read and holds a total: the follow-up's own use cannot be
    told from what it inherited without it.
    """
    suffix = f"-{session_id}.jsonl"
    matches = [path for path in rollouts if path.name.endswith(suffix)]
    if len(matches) != 1:
        return None
    text = _tail_text(matches[0])
    return None if text is None else _last_total(text)


def _without_inherited(total: TokenUsage, inherited: TokenUsage) -> TokenUsage | None:
    """``total`` less what a forked thread inherited; None when ``total`` does not hold it.

    Running totals only grow, so a thread that started from ``inherited``
    never reports less of any kind: one that does was not forked from it.
    """
    input_tokens = total.input_tokens - inherited.input_tokens
    cached_input_tokens = total.cached_input_tokens - inherited.cached_input_tokens
    output_tokens = total.output_tokens - inherited.output_tokens
    # Like add_tokens, reasoning is reported only when both totals report it.
    reasoning_tokens = (
        None
        if total.reasoning_tokens is None or inherited.reasoning_tokens is None
        else total.reasoning_tokens - inherited.reasoning_tokens
    )
    if min(input_tokens, cached_input_tokens, output_tokens, reasoning_tokens or 0) < 0:
        return None
    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def run_tokens(
    codex_home: Path,
    stdout: str,
    *,
    skip: Collection[Path] = (),
    orchestrated: bool,
    continued_session: str | None = None,
) -> tuple[TokenUsage | None, bool]:
    """(a run's tokens, whether all of them were counted): its rollouts, else its stream.

    The stream's ``turn.completed`` is the root's own total, so it is
    complete only for a direct run.

    A follow-up passes the ``continued_session`` it forked: its running
    totals, in the rollout and on the stream alike, start from that
    session's, so the follow-up's own use is what is left after taking that
    total off. Without a readable total there is no telling what the
    follow-up used, and nothing is reported.
    """
    inherited = None
    if continued_session is not None:
        inherited = continued_session_total(skip, continued_session)
        if inherited is None:
            return None, False
    tokens, complete = session_tokens(codex_home, skip=skip)
    if tokens is None:
        tokens = turn_completed_tokens(stdout)
        complete = tokens is not None and not orchestrated
    if inherited is not None and tokens is not None:
        tokens = _without_inherited(tokens, inherited)
        complete = complete and tokens is not None
    return tokens, complete
