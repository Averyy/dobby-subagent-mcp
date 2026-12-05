"""Small ordering helpers."""

from __future__ import annotations


def _merge_preserving_order(first: list[str], second: list[str]) -> list[str]:
    combined: list[str] = []
    seen: set[str] = set()
    for item in [*first, *second]:
        if item not in seen:
            seen.add(item)
            combined.append(item)
    return combined
