"""What a run used: the share of each usage window it took, and its tokens, summed across sessions.

Pure helpers. The backends read each provider's token counts into
``TokenUsage``; the runner compares the usage reading taken before a run with
the one taken right after it.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone

from dobby_subagent_mcp.models import ProviderUsage, TokenUsage, RunUsageWindow


def token_count(value: object) -> int | None:
    """``value`` when it is a whole, non-negative count (never a bool); otherwise None."""
    if type(value) is not int or value < 0:
        return None
    return value


def add_tokens(parts: Iterable[TokenUsage]) -> TokenUsage | None:
    """The sum of ``parts``; None when there are none.

    Reasoning is summed only when every part reports it: one that does not
    would make the total a guess.
    """
    counted = list(parts)
    if not counted:
        return None
    reasoning = [part.reasoning_tokens for part in counted]
    return TokenUsage(
        input_tokens=sum(part.input_tokens for part in counted),
        cached_input_tokens=sum(part.cached_input_tokens for part in counted),
        output_tokens=sum(part.output_tokens for part in counted),
        reasoning_tokens=None if None in reasoning else sum(reasoning),  # type: ignore[arg-type]
    )


def without_inherited(total: TokenUsage, inherited: TokenUsage) -> TokenUsage | None:
    """``total`` less what a continued session had already used; None when ``total`` does not hold it.

    A forked Codex thread's running totals and a resumed agy conversation's
    usage both start from the continued session's. They only grow, so one
    that started from ``inherited`` never reports less of any kind: one that
    does was not continued from it.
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


def _reset_by(resets_at: str | None, now: datetime) -> bool:
    """Whether a window that was to reset at ``resets_at`` has reset by ``now``.

    A time that does not parse says nothing, so it is not a reset; one
    without a zone is UTC, as the providers report it.
    """
    if resets_at is None:
        return False
    try:
        moment = datetime.fromisoformat(resets_at)
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment <= now


def window_usage(before: ProviderUsage, after: ProviderUsage, now: datetime) -> list[RunUsageWindow]:
    """Each window in ``after``, with the percentage points the run used of it.

    ``used_percent`` is what was left before minus what is left after, and is
    None when the earlier reading lacks the window, when the window reset
    during the run, or when more is left after than before. Whether it reset
    compares the earlier reading's reset time with ``now``, never the two
    readings' reset times: Codex's moves by a few seconds between readings.
    """
    earlier = {window.window: window for window in before.windows}
    costs = []
    for window in after.windows:
        previous = earlier.get(window.window)
        used = None
        if previous is not None and not _reset_by(previous.resets_at, now):
            delta = previous.remaining_percent - window.remaining_percent
            used = delta if delta >= 0 else None
        costs.append(
            RunUsageWindow(
                window=window.window,
                used_percent=used,
                remaining_percent=window.remaining_percent,
                resets_at=window.resets_at,
            )
        )
    return costs
