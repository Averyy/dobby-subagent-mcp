"""``reverse_engineer_details``: what a run shows of its Ghidra use."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import json
import os
from pathlib import Path
import re
from typing import Any

from dobby_subagent_mcp.acp_events import tool_calls
from dobby_subagent_mcp.fsutil import FileRead, read_regular_file
from dobby_subagent_mcp.paths import LOG_MAX_BYTES, read_run_artifact
from dobby_subagent_mcp.models import (
    GhidraDetails,
    GhidraUsageMode,
    ResolvedInvocation,
    ReverseEngineerDetails,
    ToolName,
)


# Both mappers title an MCP call ``server.tool``.
_GHIDRA_MCP_TITLE_RE = re.compile(r"ghidra\.([A-Za-z0-9_]+)")
_GHIDRA_HELPER_CALL_RE = re.compile(r"\bgh\.dispatch_(?:get|post)\('/([a-z_]+)'")
_GHIDRA_STARTUP_ONLY_CALLS = frozenset(
    {
        "list_instances",
        "connect_instance",
        "list_tool_groups",
        "load_tool_group",
        "check_tools",
    }
)


def ghidra_activity(events: Iterable[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """(Ghidra MCP tools, helper endpoints) a run's ACP events show it used.

    An MCP call counts once it completed without failing: a call that never
    finished or failed did no work. A helper call counts from the full command
    of any execute call (``rawInput``, never the truncated title), whatever
    its outcome. Prose and tool output never count.
    """
    mcp_calls: list[str] = []
    helper_calls: list[str] = []
    for call in tool_calls(events):
        if call.kind == "execute":
            command = call.raw_input.get("command") if isinstance(call.raw_input, dict) else None
            if isinstance(command, str):
                _extend_unique(helper_calls, (match.group(1) for match in _GHIDRA_HELPER_CALL_RE.finditer(command)))
            continue
        match = _GHIDRA_MCP_TITLE_RE.fullmatch(call.title) if isinstance(call.title, str) else None
        if match is not None and call.status == "completed":
            _extend_unique(mcp_calls, [match.group(1)])
    return mcp_calls, helper_calls


def _extend_unique(found: list[str], candidates: Iterable[str]) -> None:
    for candidate in candidates:
        if candidate not in found:
            found.append(candidate)


def reverse_engineer_details_for_run(
    spec: ResolvedInvocation,
    *,
    events: Iterable[dict[str, Any]],
) -> ReverseEngineerDetails | None:
    if spec.tool != ToolName.REVERSE_ENGINEER:
        return None
    if not spec.ghidra_available:
        return ReverseEngineerDetails(
            ghidra=GhidraDetails(
                configured=False,
                mode=GhidraUsageMode.NOT_CONFIGURED,
                summary="Ghidra integration was not configured for this run.",
            )
        )
    return _configured_ghidra_details(events)


def reverse_engineer_failure_details(
    spec: ResolvedInvocation,
    *,
    launched: bool,
) -> ReverseEngineerDetails | None:
    """Ghidra use for a run that ended without a worker result.

    A worker that launched and was stopped or failed used Ghidra as far as
    its ``events.jsonl`` shows. A run whose worker never launched is a
    prelaunch failure.
    """
    if spec.tool != ToolName.REVERSE_ENGINEER or not spec.ghidra_available:
        return reverse_engineer_details_for_run(spec, events=())
    if not launched:
        return _configured_ghidra_details(None)
    logged = read_run_artifact(spec.artifacts, spec.artifacts.events_jsonl, max_bytes=LOG_MAX_BYTES, keep_tail=True)
    return _configured_ghidra_details(_logged_events(logged))


def interrupted_run_ghidra_details(events_log: Path) -> ReverseEngineerDetails:
    """Configured Ghidra's use by a run its server died during, from what the run logged.

    The log is created when the worker launches, so without one the run
    never got that far.
    """
    if not os.path.lexists(events_log):
        return _configured_ghidra_details(None)
    return _configured_ghidra_details(
        _logged_events(read_regular_file(events_log, max_bytes=LOG_MAX_BYTES, keep_tail=True))
    )


def _configured_ghidra_details(events: Iterable[dict[str, Any]] | None) -> ReverseEngineerDetails:
    """What ``events`` show of configured Ghidra's use; None when no worker launched."""
    if events is None:
        mcp_calls: list[str] = []
        helper_calls: list[str] = []
        mode = GhidraUsageMode.PRELAUNCH_FAILURE
    else:
        mcp_calls, helper_calls = ghidra_activity(events)
        mode = _ghidra_usage_mode(mcp_calls, helper_calls)
    return ReverseEngineerDetails(
        ghidra=GhidraDetails(
            configured=True,
            mode=mode,
            summary=_ghidra_usage_summary(mode),
            mcp_calls=mcp_calls,
            helper_calls=helper_calls,
        )
    )


def _logged_events(read: FileRead) -> Iterator[dict[str, Any]]:
    """The events in a worker's ``events.jsonl``; a line it never finished is skipped.

    A mutating worker can write its own run directory, so the log is read as
    ``read_regular_file`` reads: never followed or waited on (a FIFO planted
    there must not block a cancel or the shutdown watchdog), and never past
    ``LOG_MAX_BYTES`` (a sparse file must not exhaust memory). Past the cap
    only its end is read.
    """
    for line in (read.data or b"").splitlines():
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict):
            yield event


def _ghidra_usage_mode(mcp_calls: list[str], helper_calls: list[str]) -> GhidraUsageMode:
    if helper_calls:
        return GhidraUsageMode.HELPER_FALLBACK
    if any(call not in _GHIDRA_STARTUP_ONLY_CALLS for call in mcp_calls):
        return GhidraUsageMode.DIRECT_MCP
    if mcp_calls:
        return GhidraUsageMode.STARTUP_ONLY
    return GhidraUsageMode.NO_ACTIVITY


def _ghidra_usage_summary(mode: GhidraUsageMode) -> str:
    if mode == GhidraUsageMode.NOT_CONFIGURED:
        return "Ghidra integration was not configured for this run."
    if mode == GhidraUsageMode.PRELAUNCH_FAILURE:
        return "Ghidra was configured, but Dobby failed before any child Ghidra activity could run."
    if mode == GhidraUsageMode.NO_ACTIVITY:
        return "Ghidra was configured for this run, but no Ghidra activity was observed."
    if mode == GhidraUsageMode.STARTUP_ONLY:
        return "Ghidra startup calls were observed, but no program-level Ghidra analysis call was observed."
    if mode == GhidraUsageMode.DIRECT_MCP:
        return "Program-level Ghidra calls ran directly through MCP tools."
    return "Ghidra startup used MCP, and program-level analysis used the mounted helper fallback."
