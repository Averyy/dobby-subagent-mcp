"""Diagnostic and normalisation helpers.

These decide what the caller is told went wrong. A wrong value here does not
corrupt a review verdict, but it does produce a confident, wrong explanation —
and for a quarantined review the underlying rollouts are deleted moments later,
so the message is often the only surviving account.
"""

from __future__ import annotations

import logging
from pathlib import Path


from dobby_subagent_mcp.backends.codex.diagnostics import (
    _collect_sandbox_violations,
)


_PATCH_REASON = "the sandbox denied the write, or it failed another way the --json stream does not tell apart"


def test_the_failed_patches_of_the_exec_fixture_are_reported_with_its_denied_command() -> None:
    """The 0.171 shapes from exec_events.rs: a failed command, a declined one and a failed patch."""
    fixture = Path(__file__).parent / "fixtures" / "codex-0.171-exec-jsonl" / "events.jsonl"

    assert _collect_sandbox_violations(fixture.read_text(encoding="utf-8")) == [
        "touch: /etc/dobby: Operation not permitted",
        "Codex declined to run \"/bin/zsh -lc 'curl https://example.com'\": exec command rejected by user",
        f"Codex could not apply a patch to /repo/c.py: {_PATCH_REASON}",
    ]


# ------------------------------------------------------------------ logging
def test_configure_logging_leaves_an_explicit_level_alone() -> None:
    """Kills `level is None and logger.level == logging.NOTSET` -> `is not None`.

    `get_logger` calls `configure_logging()` with no level on every lookup, so
    defaulting unconditionally would erase a caller's DEBUG the next time any
    module fetched a logger.
    """
    from dobby_subagent_mcp import logging_utils

    logger = logging.getLogger(logging_utils.LOGGER_NAME)
    original_level, original_handlers = logger.level, list(logger.handlers)
    try:
        logger.handlers.clear()
        logger.setLevel(logging.DEBUG)

        logging_utils.configure_logging()
        assert logger.level == logging.DEBUG

        # With no level chosen at all, INFO is supplied.
        logger.handlers.clear()
        logger.setLevel(logging.NOTSET)
        logging_utils.configure_logging()
        assert logger.level == logging.INFO

        # An explicit level always wins.
        logging_utils.configure_logging(logging.WARNING)
        assert logger.level == logging.WARNING
    finally:
        logger.handlers[:] = original_handlers
        logger.setLevel(original_level)
