"""Strict parsing of the worker result contract."""

from __future__ import annotations

import json
from pydantic import ValidationError

from dobby_subagent_mcp.collections_util import _merge_preserving_order
from dobby_subagent_mcp.models import Completeness, RunArtifacts, WorkerResult
from dobby_subagent_mcp.paths import MESSAGE_MAX_BYTES, RunDirectoryError, read_run_artifact, write_run_artifact


_CHILD_RESULT_REQUIRED_FIELDS = frozenset(
    {
        "summary",
        "completeness",
        "important_facts",
        "next_steps",
        "files_changed",
        "warnings",
        "refused",
        "file_diffs",
    }
)
_CHILD_FILE_DIFF_REQUIRED_FIELDS = frozenset(
    {"path", "oldText", "newText", "truncated"}
)


def _strict_worker_result(payload: str) -> WorkerResult | None:
    """Parse external output with the exact public worker-schema contract."""
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict) or set(decoded) != _CHILD_RESULT_REQUIRED_FIELDS:
        return None
    file_diffs = decoded.get("file_diffs")
    if not isinstance(file_diffs, list) or any(
        not isinstance(file_diff, dict)
        or set(file_diff) != _CHILD_FILE_DIFF_REQUIRED_FIELDS
        for file_diff in file_diffs
    ):
        return None
    try:
        result = WorkerResult.model_validate_json(payload, strict=True)
    except ValidationError:
        return None
    if result.refused and result.completeness != Completeness.BLOCKED:
        # A refusal always means the work did not happen, so the pairing is
        # real — but discarding the payload turned a worker that clearly stated
        # why it refused into a bare "invalid structured output" error with the
        # reason lost, for every tool. Normalise instead, and record the
        # deviation so it stays visible.
        result = result.model_copy(
            update={
                "completeness": Completeness.BLOCKED,
                "warnings": _merge_preserving_order(
                    result.warnings,
                    [
                        "Worker reported refused=true with completeness="
                        f"{result.completeness.value}; recorded as blocked."
                    ],
                ),
            }
        )
    return result


def _strict_child_worker_result(payload: str) -> WorkerResult | None:
    """Parse read-only child output and reject every mutation claim."""
    result = _strict_worker_result(payload)
    if result is None:
        return None
    if result.files_changed or result.file_diffs:
        return None
    return result


def write_salvage_last_message(artifacts: RunArtifacts, worker_result: WorkerResult) -> None:
    """Record a result Dobby recovered or verified as ``last_message.txt``, unless the worker wrote one.

    Anything there that is not a readable regular file was left by a worker
    tampering with its run directory, and is replaced without being opened.
    """
    path = artifacts.last_message_txt
    existing = read_run_artifact(artifacts, path, max_bytes=MESSAGE_MAX_BYTES)
    if existing.data is not None and existing.data.strip():
        return
    payload = worker_result.model_dump(mode="json", by_alias=True)
    try:
        write_run_artifact(artifacts, path, json.dumps(payload).encode("utf-8"))
    except (OSError, RunDirectoryError):
        # A record only: the result itself is already in hand.
        return
