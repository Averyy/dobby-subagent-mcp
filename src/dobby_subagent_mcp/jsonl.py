"""JSONL stream parsing and event-text helpers shared by every worker backend.

Both worker CLIs write one JSON object per line to stdout. The chunk parser
stitches arbitrarily split reads back into lines; the text helpers keep the
ACP-shaped events each backend maps from those lines short and consistently
classified.
"""

from __future__ import annotations

import json
from typing import Any


_TOOL_KIND_PREFIX_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("read", "cat", "view"), "read"),
    (("edit", "write", "apply", "patch"), "edit"),
    (("delete", "remove", "unlink"), "delete"),
    (("move", "rename"), "move"),
    (("search", "grep", "find", "list"), "search"),
    (("fetch", "browse", "web_", "get_alibaba", "get_aliexpress"), "fetch"),
    (("think",), "think"),
)


def tool_kind_from_name(name: str) -> str:
    """The ACP tool kind a tool name suggests, by prefix; ``other`` when none matches."""
    lowered = name.lower()
    for prefixes, kind in _TOOL_KIND_PREFIX_MAP:
        if any(lowered.startswith(p) for p in prefixes):
            return kind
    return "other"


def truncate_text(text: str, *, limit: int = 4096) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…[truncated {len(text) - limit} chars]"


# The longest partial line kept between chunks. A worker that writes more than
# this without a newline would otherwise have its whole output re-copied and
# re-split on every read; such a line is skipped up to its newline instead.
# stdout.log still records every byte, and lines complete within one chunk
# (as in post-run parsing of the whole log) are parsed whatever their length.
MAX_PARTIAL_LINE_BYTES = 1024 * 1024
# Carryover meaning "skip until the next newline": a real carryover never
# contains a newline, so this cannot collide with one.
OVERLONG_LINE_CARRYOVER = b"\n"


def _parse_jsonl_line(raw: bytes, payloads: list[dict[str, Any]]) -> None:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        # ValueError covers JSONDecodeError; deeply nested input raises
        # RecursionError, which must not escape and stop later events.
        return
    if isinstance(parsed, dict):
        payloads.append(parsed)


def parse_jsonl_chunk(chunk: bytes, *, carryover: bytes = b"") -> tuple[list[dict[str, Any]], bytes]:
    """Parse a chunk of worker stdout, returning (parsed JSONL payloads, carryover).

    Workers emit JSONL one event per line, but stdout chunks split
    arbitrarily. Callers should stitch successive chunks by passing each
    call's carryover back in. Lines that fail to parse are dropped silently —
    workers occasionally emit non-JSON noise (banners, errors) and we don't
    want to fail the run for that. A partial line longer than
    ``MAX_PARTIAL_LINE_BYTES`` is dropped through its newline, and only the
    new chunk is searched for newlines, so the work stays linear.
    """
    skipping = carryover == OVERLONG_LINE_CARRYOVER
    if skipping:
        carryover = b""
    newline = chunk.find(b"\n")
    if newline < 0:
        if skipping or len(carryover) + len(chunk) > MAX_PARTIAL_LINE_BYTES:
            return [], OVERLONG_LINE_CARRYOVER
        return [], carryover + chunk
    payloads: list[dict[str, Any]] = []
    if not skipping:
        _parse_jsonl_line(carryover + chunk[:newline], payloads)
    *lines, tail = chunk[newline + 1 :].split(b"\n")
    for raw in lines:
        _parse_jsonl_line(raw, payloads)
    # A chunk ending with a newline leaves an empty tail: nothing to carry over.
    if len(tail) > MAX_PARTIAL_LINE_BYTES:
        return payloads, OVERLONG_LINE_CARRYOVER
    return payloads, tail


def parse_jsonl_text(text: str) -> list[dict[str, Any]]:
    """Every JSON object line of a complete stream, such as a finished ``stdout.log``."""
    payloads, _tail = parse_jsonl_chunk(text.encode("utf-8") + b"\n")
    return payloads
