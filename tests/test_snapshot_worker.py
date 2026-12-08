"""The out-of-process snapshot entry point.

`_capture_repo_snapshot_with_deadline` spawns this module with `python -m` and
parses its stdout as JSON, so the module's contract is a real cross-process
interface even though nothing in-process imports it. It had no coverage at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dobby_subagent_mcp.models import RepoSnapshot
from dobby_subagent_mcp.snapshot_worker import main


def test_every_protected_and_temp_root_is_forwarded_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from dobby_subagent_mcp import snapshot_worker as worker

    seen: list[object] = []

    def fake_build(root, *, include_head, use_metadata_fingerprints, protected_roots, temp_roots):
        seen.append((protected_roots, temp_roots))
        return RepoSnapshot()

    monkeypatch.setattr(worker, "_build_repo_snapshot", fake_build)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "snapshot_worker", "--repo-root", "/r", "--protected-root", "/r", "--temp-root", "/tmp",
            "--protected-root", "/extra", "--temp-root", "/private/tmp",
        ],
    )

    assert main() == 0

    assert seen == [([Path("/r"), Path("/extra")], [Path("/tmp"), Path("/private/tmp")])]
