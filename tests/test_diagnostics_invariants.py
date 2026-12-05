"""Diagnostic and normalisation helpers surfaced by mutation testing.

These decide what the caller is told went wrong. A wrong value here does not
corrupt a review verdict, but it does produce a confident, wrong explanation —
and for a quarantined review the underlying rollouts are deleted moments later,
so the message is often the only surviving account.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import time

import pytest

from dobby_subagent_mcp.models import GhidraUsageMode, InvocationRequest, ToolName
from dobby_subagent_mcp.backends.codex.diagnostics import (
    _codex_project_trust_warning,
    _collect_sandbox_violations,
    _looks_like_code_or_test_snippet,
    _looks_like_json_fragment,
    _sandbox_violation_from_text,
)
from dobby_subagent_mcp.process import _seconds_remaining
from dobby_subagent_mcp.repo_state import (
    _snapshot_uses_metadata,
)
from dobby_subagent_mcp.reverse_engineer_details import (
    _ghidra_usage_summary,
)


# --------------------------------------------------------- sandbox violations
@pytest.mark.parametrize(
    "line",
    [
        "sandbox blocked write to /etc/hosts",
        "Sandbox denied network access",
        "operation not permitted: writing /usr/lib/x",
        "permission denied while creating /var/db/y",
        "read-only file system: mkdir /opt/z",
    ],
)
def test_real_violations_are_reported_from_stderr(line: str) -> None:
    assert _sandbox_violation_from_text(line) is not None


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "everything is fine",
        # A bare permission phrase with no resource-ish token is not a violation.
        "permission denied",
    ],
)
def test_innocuous_lines_are_not_violations(line: str) -> None:
    assert _sandbox_violation_from_text(line) is None


@pytest.mark.parametrize(
    "line",
    ["{", "}", "[", "]", "},", "],", '"sandbox blocked write to /etc/hosts'],
)
def test_json_fragments_are_recognised(line: str) -> None:
    """Kills the two `return True` constants and the `":" not in line` guard.

    Pretty-printed JSON on stderr would otherwise have its fragments read as
    prose and reported as sandbox violations.
    """
    assert _looks_like_json_fragment(line) is True
    assert _sandbox_violation_from_text(line) is None


@pytest.mark.parametrize(
    "line",
    ['"key": "sandbox blocked write to /x"', "not a fragment", "{ok}"],
)
def test_non_fragments_are_not_misread_as_json(line: str) -> None:
    """A quoted line that *does* contain a colon is a JSON pair, not a fragment."""
    assert _looks_like_json_fragment(line) is False


@pytest.mark.parametrize(
    "line",
    [
        "assert x == 'sandbox blocked write to /tmp/a'",
        "if a != b: sandbox denied write /tmp/a",
        "def f() -> None: sandbox denied write /tmp/a",
        "(sandbox blocked write to /tmp/a)",
        "[sandbox blocked write to /tmp/a]",
        "raise RuntimeError('sandbox blocked write /tmp/a')",
        "import sandbox_blocked_write_denied /tmp/a",
        # These match no code prefix and no bracket wrapping, so they are the
        # only cases that actually exercise the ->/==/!= operator test.
        "value == expected sandbox denied write /tmp/a",
        "a != b sandbox denied write /tmp/a",
        "f -> g sandbox denied write /tmp/a",
    ],
)
def test_code_and_test_snippets_are_not_violations(line: str) -> None:
    """A worker printing its own source must not be reported as a violation."""
    assert _looks_like_code_or_test_snippet(line) is True
    assert _sandbox_violation_from_text(line) is None


@pytest.mark.parametrize(
    "line",
    [
        # Rust's io::Error display ends a real denial with a bracket...
        "touch: /etc/x: Operation not permitted (os error 1)",
        # ...and a log prefix starts one with a bracket.
        "[sandbox] denied write to /etc/hosts",
    ],
)
def test_a_denial_bracketed_at_only_one_end_is_still_a_violation(line: str) -> None:
    """Only a line wrapped in brackets at both ends reads as a code literal."""
    assert _looks_like_code_or_test_snippet(line) is False
    assert _sandbox_violation_from_text(line) == line


def _command(status: str, output: str, command: str = "touch /etc/x") -> str:
    return json.dumps(
        {
            "type": "item.completed",
            "item": {"id": "c", "type": "command_execution", "command": command,
                     "aggregated_output": output, "exit_code": 1, "status": status},
        }
    )


def test_a_declined_command_is_a_violation_whatever_it_printed() -> None:
    """``declined`` is structural: the command was rejected, not run."""
    assert _collect_sandbox_violations(_command("declined", "exec command rejected by user\nmore")) == [
        "Codex declined to run 'touch /etc/x': exec command rejected by user"
    ]
    assert _collect_sandbox_violations(_command("declined", "  ")) == [
        "Codex declined to run 'touch /etc/x': no reason given"
    ]
    no_output = json.loads(_command("declined", ""))
    no_output["item"]["aggregated_output"] = None
    assert _collect_sandbox_violations(json.dumps(no_output)) == [
        "Codex declined to run 'touch /etc/x': no reason given"
    ]


@pytest.mark.parametrize(
    "status, reported",
    [("failed", True), ("completed", False), ("in_progress", False)],
)
def test_only_a_failed_command_output_is_read_for_a_denial(status: str, reported: bool) -> None:
    """A denial is reported as an ordinary failed command; a command that
    succeeded while printing the phrase (a grep, a test) is not one."""
    stdout = _command(status, "touch: /etc/x: Operation not permitted\n")

    assert (_collect_sandbox_violations(stdout) == ["touch: /etc/x: Operation not permitted"]) is reported


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "item.started", "item": {"id": "c", "type": "command_execution", "status": "declined",
                                          "aggregated_output": "", "command": "x"}},
        {"type": "item.started", "item": {"id": "f", "type": "file_change", "status": "failed",
                                          "changes": [{"path": "/r/.claude/x", "kind": "add"}]}},
        {"type": "item.completed", "item": {"id": "m", "type": "mcp_tool_call", "status": "failed",
                                            "aggregated_output": "sandbox denied write to /etc/x",
                                            "error": {"message": "sandbox denied write to /etc/x"}}},
        {"type": "item.completed", "item": "nope"},
        {"type": "error", "message": "sandbox denied write to /etc/x"},
    ],
)
def test_nothing_but_finished_command_and_patch_items_is_read(payload: dict) -> None:
    assert _collect_sandbox_violations(json.dumps(payload)) == []


def _patch(status: str, changes: object) -> str:
    return json.dumps({"type": "item.completed", "item": {"id": "f", "type": "file_change", "changes": changes,
                                                          "status": status}})


_PATCH_REASON = "the sandbox denied the write, or it failed another way the --json stream does not tell apart"


@pytest.mark.parametrize("status, reported", [("failed", True), ("completed", False), ("in_progress", False)])
def test_a_failed_patch_is_a_violation_named_by_its_paths(status: str, reported: bool) -> None:
    """A patch the sandbox refused is a failed file_change: it carries no output
    to read, only the paths it would have changed."""
    stdout = _patch(status, [{"path": "/r/.CLAUDE/settings.json", "kind": "add"}, "junk", {"kind": "update"},
                             {"path": "/r/.MCP.JSON", "kind": "add"}])

    expected = [f"Codex could not apply a patch to /r/.CLAUDE/settings.json, /r/.MCP.JSON: {_PATCH_REASON}"]
    assert (_collect_sandbox_violations(stdout) == expected) is reported


@pytest.mark.parametrize("changes", [[], None, "x", [{"kind": "add"}]])
def test_a_failed_patch_without_paths_is_still_a_violation(changes: object) -> None:
    assert _collect_sandbox_violations(_patch("failed", changes)) == [
        f"Codex could not apply a patch to unnamed files: {_PATCH_REASON}"
    ]


def test_the_failed_patches_of_the_exec_fixture_are_reported_with_its_denied_command() -> None:
    """The 0.171 shapes from exec_events.rs: a failed command, a declined one and a failed patch."""
    fixture = Path(__file__).parent / "fixtures" / "codex-0.171-exec-jsonl" / "events.jsonl"

    assert _collect_sandbox_violations(fixture.read_text(encoding="utf-8")) == [
        "touch: /etc/dobby: Operation not permitted",
        "Codex declined to run \"/bin/zsh -lc 'curl https://example.com'\": exec command rejected by user",
        f"Codex could not apply a patch to /repo/c.py: {_PATCH_REASON}",
    ]


def test_prose_on_either_stream_is_never_a_violation() -> None:
    """Under --json, stdout is JSONL and exec writes no command output to stderr."""
    assert _collect_sandbox_violations("sandbox blocked write to /etc/hosts\n") == []


def test_violations_are_deduplicated_in_first_seen_order() -> None:
    first = _command("failed", "sandbox blocked write to /etc/hosts\nsandbox blocked write to /etc/hosts")
    second = _command("failed", "mkdir: /opt/z: Read-only file system\nsandbox blocked write to /etc/hosts")

    assert _collect_sandbox_violations(f"{first}\n{second}\n") == [
        "sandbox blocked write to /etc/hosts",
        "mkdir: /opt/z: Read-only file system",
    ]


def test_sandbox_word_needs_a_blocking_verb() -> None:
    """Kills `_contains_word(lower, "sandbox") and (...)` -> `or`."""
    assert _sandbox_violation_from_text("sandbox mode is workspace-write") is None
    assert _sandbox_violation_from_text("sandbox violation while writing") is not None


# --------------------------------------------------------- project trust hint
# Captured from a real codex-cli 0.169 workspace-write validate run in an
# untrusted clone of this repository on 2026-11-14.
PROJECT_TRUST_DIAGNOSTIC = (
    Path(__file__).parent / "fixtures" / "codex-0.169-project-trust-stderr.txt"
).read_text(encoding="utf-8").strip()


@pytest.mark.parametrize(
    "stderr",
    [
        PROJECT_TRUST_DIAGNOSTIC,
        "ordinary startup output\n" + PROJECT_TRUST_DIAGNOSTIC + "\nmore output\n",
        PROJECT_TRUST_DIAGNOSTIC + "\n" + PROJECT_TRUST_DIAGNOSTIC,
    ],
)
def test_project_trust_warning_explains_where_to_save_trust(stderr: str) -> None:
    warning = _codex_project_trust_warning(stderr)
    assert warning is not None
    assert "Codex disabled untrusted project-local configuration and MCP servers" in warning
    assert "normal Codex configuration" in warning
    assert "`codex exec --trust` in the target repo before rerunning Dobby" in warning
    assert "trust saved only inside a Dobby run is discarded" in warning
    assert "Explicitly untrusted projects require updating their saved trust setting first" in warning


@pytest.mark.parametrize(
    "stderr",
    [
        "",
        "warning: unrelated startup warning",
        "Untrusted project-local configuration is disabled.",
        'print("' + PROJECT_TRUST_DIAGNOSTIC + '")',
        "diagnostic = " + repr(PROJECT_TRUST_DIAGNOSTIC),
    ],
)
def test_project_trust_hint_ignores_unrelated_diagnostics_and_source(stderr: str) -> None:
    assert _codex_project_trust_warning(stderr) is None


# ------------------------------------------------------------ ghidra summary
@pytest.mark.parametrize(
    "mode, fragment",
    [
        (GhidraUsageMode.NOT_CONFIGURED, "not configured"),
        (GhidraUsageMode.PRELAUNCH_FAILURE, "failed before"),
        (GhidraUsageMode.NO_ACTIVITY, "no Ghidra activity was observed"),
        (GhidraUsageMode.STARTUP_ONLY, "no program-level Ghidra analysis"),
        (GhidraUsageMode.DIRECT_MCP, "directly through MCP tools"),
    ],
)
def test_each_ghidra_mode_has_its_own_summary(mode, fragment: str) -> None:
    """Every mode must map to a distinct sentence.

    The chain is a run of `==` comparisons, so a single swapped operator makes
    one mode silently report another mode's story.
    """
    assert fragment in _ghidra_usage_summary(mode)


def test_ghidra_summaries_are_all_distinct() -> None:
    summaries = {mode: _ghidra_usage_summary(mode) for mode in GhidraUsageMode}
    assert len(set(summaries.values())) == len(summaries)


# ----------------------------------------------------------------- deadlines
def test_seconds_remaining_raises_exactly_at_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kills `if remaining <= 0:` -> `< 0`. Zero seconds left is a timeout.

    The boundary has to be forced: reading the real clock always leaves a
    slightly negative remainder by the time the subtraction happens, so both
    the original and the mutant raise and the case proves nothing.
    """
    monkeypatch.setattr(
        "dobby_subagent_mcp.runner.time.monotonic", lambda: 1000.0
    )
    with pytest.raises(asyncio.TimeoutError):
        _seconds_remaining(1000.0)
    with pytest.raises(asyncio.TimeoutError):
        _seconds_remaining(999.0)
    assert _seconds_remaining(1030.0) == 30.0
    monkeypatch.undo()
    with pytest.raises(asyncio.TimeoutError):
        _seconds_remaining(time.monotonic() - 5)
    assert _seconds_remaining(time.monotonic() + 30) > 0


# ------------------------------------------------------------- tool metadata
@pytest.mark.parametrize(
    "tool, expected",
    [
        (ToolName.PLAN, True), (ToolName.RESEARCH, True),
        (ToolName.BRAINSTORM, True), (ToolName.REVIEW, True),
        (ToolName.BUILD, False), (ToolName.VALIDATE, False),
        (ToolName.REVERSE_ENGINEER, False),
    ],
)
def test_snapshot_metadata_mode_follows_read_only_tools(tool, expected: bool) -> None:
    """Read-only tools use cheap metadata fingerprints; mutating tools hash."""
    assert _snapshot_uses_metadata(tool) is expected


# ------------------------------------------------------- input normalisation
def test_blank_file_entries_are_dropped_not_kept_as_empty_strings() -> None:
    """Kills `if item and item.strip()` -> `or`.

    An empty path would otherwise survive into `files`, and a whitespace-only
    one would be stripped to "" and then treated as a real path argument.
    """
    request = InvocationRequest(repo_root="/repo", provider="codex", model="gpt-6.1-sol",
        prompt="p",
        files=["  a.py  ", "", "   ", "b.py"],
        extra_roots=["  /tmp/x  ", ""],
    )
    assert request.files == ["a.py", "b.py"]
    assert request.extra_roots == ["/tmp/x"]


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


def test_configure_logging_is_idempotent_and_does_not_propagate() -> None:
    """Kills `if not logger.handlers:` -> `if logger.handlers:` and the
    `propagate = False` constant.

    Dobby speaks JSON-RPC on stdout; a propagating logger would let records
    reach the root handler and corrupt the stdio transport, and duplicate
    handlers would emit every line twice.
    """
    from dobby_subagent_mcp import logging_utils

    logger = logging.getLogger(logging_utils.LOGGER_NAME)
    original_level, original_handlers = logger.level, list(logger.handlers)
    original_propagate = logger.propagate
    try:
        logger.handlers.clear()
        logging_utils.configure_logging()
        assert len(logger.handlers) == 1
        logging_utils.configure_logging()
        logging_utils.configure_logging()
        assert len(logger.handlers) == 1
        assert logger.propagate is False
    finally:
        logger.handlers[:] = original_handlers
        logger.setLevel(original_level)
        logger.propagate = original_propagate
