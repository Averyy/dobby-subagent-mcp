"""The out-of-process snapshot entry point.

`_capture_repo_snapshot_with_deadline` spawns this module with `python -m` and
parses its stdout as JSON, so the module's contract is a real cross-process
interface even though nothing in-process imports it. It had no coverage at all.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dobby_subagent_mcp.models import RepoSnapshot
from dobby_subagent_mcp.snapshot_worker import main


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "tracked.py").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@e", "-c", "user.name=t",
         "commit", "-q", "-m", "init"],
        check=True,
    )
    return repo


def test_main_emits_one_json_snapshot_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    # Dirty the tree so the snapshot has something to report; a clean repo
    # serialises to all-empty collections and would assert nothing.
    (repo / "tracked.py").write_text("two\n", encoding="utf-8")
    (repo / "untracked.py").write_text("new\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["snapshot_worker", "--repo-root", str(repo)])

    assert main() == 0

    out = capsys.readouterr().out.strip()
    assert "\n" not in out, "the caller parses stdout as a single JSON document"
    snapshot = RepoSnapshot.model_validate(json.loads(out))
    assert "tracked.py" in snapshot.dirty_files
    assert "untracked.py" in snapshot.dirty_files
    assert set(snapshot.path_fingerprints) == set(snapshot.dirty_files)


@pytest.mark.parametrize(
    "flag, attr",
    [("--include-head", "include_head"), ("--use-metadata-fingerprints", "use_metadata_fingerprints")],
)
def test_flags_are_forwarded_to_the_snapshot_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, attr: str
) -> None:
    """The two store_true flags must reach `_build_repo_snapshot` by name.

    The runner appends them conditionally, so a swapped or dropped flag would
    silently change snapshot semantics with no visible error.
    """
    repo = _repo(tmp_path)
    seen: dict[str, object] = {}

    from dobby_subagent_mcp import snapshot_worker as worker

    def fake_build(root, *, include_head, use_metadata_fingerprints, protected_roots, temp_roots):
        seen.update(
            root=root,
            include_head=include_head,
            use_metadata_fingerprints=use_metadata_fingerprints,
            protected_roots=protected_roots,
            temp_roots=temp_roots,
        )
        return RepoSnapshot()

    monkeypatch.setattr(worker, "_build_repo_snapshot", fake_build)
    monkeypatch.setattr(sys, "argv", ["snapshot_worker", "--repo-root", str(repo), flag])

    assert main() == 0

    assert seen["root"] == Path(repo)
    assert seen[attr] is True
    other = (
        "use_metadata_fingerprints" if attr == "include_head" else "include_head"
    )
    assert seen[other] is False
    assert seen["protected_roots"] == []
    assert seen["temp_roots"] == []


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


@pytest.mark.asyncio
async def test_the_helper_reports_protected_paths_of_every_root_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over the real `python -I -m` boundary: a change in another writable root's `.claude` is seen."""
    from dobby_subagent_mcp.repo_state import _capture_repo_snapshot_with_deadline, _changed_protected_paths

    # Mutation runs put tmp_path inside a real git worktree; keep `extra` out of any repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo = _repo(tmp_path).resolve()
    extra = (tmp_path / "extra").resolve()
    extra.mkdir()

    async def capture() -> RepoSnapshot:
        return await _capture_repo_snapshot_with_deadline(
            repo,
            time.monotonic() + 60,
            include_head=False,
            use_metadata_fingerprints=False,
            protected_roots=[repo, extra],
        )

    before = await capture()
    (extra / ".claude").mkdir()
    (repo / ".git" / "hooks" / "pre-push").write_text("#!/bin/sh\n", encoding="utf-8")
    after = await capture()

    assert ".git/config" in before.protected_paths
    assert str(extra / ".claude") in before.protected_paths
    assert before.incomplete_protected_paths == []
    assert _changed_protected_paths(before, after) == [".git/hooks", str(extra / ".claude")]


def test_repo_root_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["snapshot_worker"])
    with pytest.raises(SystemExit):
        main()


def test_module_runs_as_a_subprocess_the_way_the_runner_spawns_it(
    tmp_path: Path,
) -> None:
    """End-to-end over the real `python -m` boundary the runner uses."""
    repo = _repo(tmp_path)

    (repo / "tracked.py").write_text("changed\n", encoding="utf-8")

    completed = subprocess.run(
        [sys.executable, "-m", "dobby_subagent_mcp.snapshot_worker",
         "--repo-root", str(repo), "--include-head"],
        capture_output=True,
        text=True,
        cwd=str(repo),
    )

    assert completed.returncode == 0, completed.stderr
    snapshot = RepoSnapshot.model_validate(json.loads(completed.stdout))
    # --include-head is what makes the pre-run content available for diffing.
    assert snapshot.head_commit, "expected --include-head to resolve HEAD"
    assert "tracked.py" in snapshot.dirty_files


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
