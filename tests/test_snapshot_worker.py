"""The out-of-process snapshot entry point.

`_capture_repo_snapshot_with_deadline` spawns this module with `python -m` and
parses its stdout as JSON, so the module's contract is a real cross-process
interface even though nothing in-process imports it. It had no coverage at all.
"""

from __future__ import annotations

import subprocess
import sys
import time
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


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "tracked.py").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@e", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        check=True,
    )
    return repo


@pytest.mark.asyncio
@pytest.mark.parametrize("module", ["pydantic.py", "json.py", "dobby_subagent_mcp/__init__.py"])
async def test_a_module_a_worker_planted_in_the_repository_is_never_imported(tmp_path: Path, module: str) -> None:
    """With -m from the repository, Python would import these from it: the worker's code, unsandboxed."""
    from dobby_subagent_mcp.repo_state import _capture_repo_snapshot_with_deadline

    repo = _repo(tmp_path)
    marker = tmp_path / "planted-code-ran"
    planted = repo / module
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")

    snapshot = await _capture_repo_snapshot_with_deadline(
        repo, time.monotonic() + 60, include_head=True, use_metadata_fingerprints=False
    )

    assert not marker.exists()
    assert module in snapshot.dirty_files
