"""File-diff reconstruction.

`file_diffs` is caller-visible output and the only record of what a mutating
run changed. The capture helpers and the merge in `_file_diffs_for_run` had no
boundary tests, so the size cap, the binary and symlink guards, the
deleted-vs-unreadable distinction, and the worker-fills-gaps rule were all
unpinned.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp import repo_state as repo_state_module
from dobby_subagent_mcp.git_commands import GIT_COMMAND_TIMEOUT_SECONDS
from dobby_subagent_mcp.models import FileDiff, ToolName, WorkerResult
from dobby_subagent_mcp.repo_state import (
    _FILE_DIFF_MAX_BYTES,
    _capture_pre_run_contents,
    _file_diffs_for_run,
    _git_show_head_contents,
    _read_post_run_text,
)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def _commit(repo: Path, message: str = "c") -> str:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@e", "-c", "user.name=t",
         "commit", "-q", "-m", message],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _worker(diffs: list[FileDiff]) -> WorkerResult:
    return WorkerResult(
        summary="s", completeness="full", important_facts=[], next_steps=[],
        files_changed=[], warnings=[], refused=False, file_diffs=diffs,
    )


# ----------------------------------------------------------- pre-run capture
def test_pre_run_capture_reads_text_and_skips_absolute_paths(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("hello\n", encoding="utf-8")

    captured = _capture_pre_run_contents(repo, ["a.py", "/outside/b.py"])

    assert captured == {"a.py": "hello\n"}


def test_pre_run_capture_skips_symlinks_and_non_files(tmp_path: Path) -> None:
    """Kills `full_path.is_symlink() or not full_path.is_file()` -> `and`/drop-not.

    Following a symlink here would read a file outside the repo into a
    caller-visible diff.
    """
    repo = _repo(tmp_path)
    outside = tmp_path / "secret.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    (repo / "link.py").symlink_to(outside)
    (repo / "adir").mkdir()

    captured = _capture_pre_run_contents(repo, ["link.py", "adir"])

    assert captured == {}


@pytest.mark.parametrize(
    "size, expect_none",
    [(_FILE_DIFF_MAX_BYTES, False), (_FILE_DIFF_MAX_BYTES + 1, True)],
)
def test_pre_run_capture_size_cap_boundary(
    tmp_path: Path, size: int, expect_none: bool
) -> None:
    """Kills `len(data) > _FILE_DIFF_MAX_BYTES` -> `>=`. Exactly at the cap is kept."""
    repo = _repo(tmp_path)
    (repo / "big.txt").write_bytes(b"x" * size)

    captured = _capture_pre_run_contents(repo, ["big.txt"])

    assert ("big.txt" in captured) is True
    assert (captured["big.txt"] is None) is expect_none


def test_pre_run_capture_marks_binary_as_unrepresentable(tmp_path: Path) -> None:
    """Kills the `or _looks_binary(data)` -> `and` in the same guard."""
    repo = _repo(tmp_path)
    (repo / "bin.dat").write_bytes(b"ab\x00cd")

    assert _capture_pre_run_contents(repo, ["bin.dat"]) == {"bin.dat": None}


# -------------------------------------------------------------- HEAD lookup
def test_git_show_head_returns_committed_text(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("v1\n", encoding="utf-8")
    head = _commit(repo)

    assert _git_show_head_contents(repo, head, "a.py") == ("v1\n", False)


def test_git_show_head_treats_untracked_as_a_new_file(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("v1\n", encoding="utf-8")
    head = _commit(repo)

    assert _git_show_head_contents(repo, head, "never_committed.py") == (None, False)


@pytest.mark.parametrize(
    "size, expected",
    [(_FILE_DIFF_MAX_BYTES, False), (_FILE_DIFF_MAX_BYTES + 1, True)],
)
def test_git_show_head_size_cap_boundary(tmp_path: Path, size: int, expected: bool) -> None:
    """Kills `>` -> `>=` and the `return (None, True)` truncation flag."""
    repo = _repo(tmp_path)
    (repo / "big.txt").write_bytes(b"x" * size)
    head = _commit(repo)

    text, truncated = _git_show_head_contents(repo, head, "big.txt")

    assert truncated is expected
    assert (text is None) is expected


# ------------------------------------------------------------- post-run read
def test_post_run_read_distinguishes_deleted_from_unreadable(tmp_path: Path) -> None:
    """Kills `return (None, False)` -> `(None, True)` for a missing file.

    A deleted file must report `truncated=False`; conflating it with an
    unreadable one tells the caller the content was suppressed when in fact
    the file is gone, which is the whole point of the diff.
    """
    repo = _repo(tmp_path)

    assert _read_post_run_text(repo, "gone.py") == (None, False)

    (repo / "adir").mkdir()
    assert _read_post_run_text(repo, "adir") == (None, True)

    outside = tmp_path / "secret.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    (repo / "link.py").symlink_to(outside)
    assert _read_post_run_text(repo, "link.py") == (None, True)


@pytest.mark.parametrize(
    "size, expected",
    [(_FILE_DIFF_MAX_BYTES, False), (_FILE_DIFF_MAX_BYTES + 1, True)],
)
def test_post_run_read_size_cap_boundary(tmp_path: Path, size: int, expected: bool) -> None:
    repo = _repo(tmp_path)
    (repo / "big.txt").write_bytes(b"x" * size)

    text, truncated = _read_post_run_text(repo, "big.txt")

    assert truncated is expected
    assert (text is None) is expected


# ------------------------------------------------------------ diff assembly
@pytest.mark.parametrize("tool", [ToolName.PLAN, ToolName.RESEARCH, ToolName.REVIEW])
def test_read_only_tools_never_produce_diffs(tmp_path: Path, tool: ToolName) -> None:
    """Kills `tool not in MUTATING_TOOLS or not files_changed` -> `and`."""
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("x\n", encoding="utf-8")

    assert _file_diffs_for_run(
        tool=tool, repo_root=repo, files_changed=["a.py"],
        baseline_head=None, baseline_dirty_contents={}, worker_result=None,
    ) == []


def test_no_detected_changes_produces_no_diffs(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=[],
        baseline_head=None, baseline_dirty_contents={}, worker_result=None,
    ) == []


def test_diff_uses_baseline_contents_when_the_file_was_already_dirty(
    tmp_path: Path,
) -> None:
    """Kills `old_truncated = old_text is None` -> `is not None`.

    A file dirty at baseline has its pre-run text captured; when that capture
    succeeded the diff is not truncated.
    """
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("after\n", encoding="utf-8")

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=None,
        baseline_dirty_contents={"a.py": "before\n"},
        worker_result=None,
    )

    assert len(diffs) == 1
    assert diffs[0].old_text == "before\n"
    assert diffs[0].new_text == "after\n"
    assert diffs[0].truncated is False


def test_unrepresentable_baseline_marks_the_diff_truncated(tmp_path: Path) -> None:
    """A baseline capture of None means "could not represent", so truncated."""
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("after\n", encoding="utf-8")

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=None,
        baseline_dirty_contents={"a.py": None},
        worker_result=None,
    )

    assert diffs[0].truncated is True


def test_truncation_is_sticky_from_either_side(tmp_path: Path) -> None:
    """Kills `truncated = old_truncated or new_truncated` -> `and`.

    Either side being unrepresentable makes the whole diff untrustworthy.
    """
    repo = _repo(tmp_path)
    (repo / "big.txt").write_bytes(b"x" * (_FILE_DIFF_MAX_BYTES + 1))

    # new side truncated, old side fine
    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["big.txt"],
        baseline_head=None,
        baseline_dirty_contents={"big.txt": "small\n"},
        worker_result=None,
    )
    assert diffs[0].truncated is True

    # old side truncated, new side fine
    (repo / "small.txt").write_text("new\n", encoding="utf-8")
    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["small.txt"],
        baseline_head=None,
        baseline_dirty_contents={"small.txt": None},
        worker_result=None,
    )
    assert diffs[0].truncated is True


def test_absolute_paths_in_files_changed_are_skipped(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["/outside/a.py"],
        baseline_head=None, baseline_dirty_contents={}, worker_result=None,
    ) == []


def test_worker_diff_fills_only_the_gaps_the_wrapper_could_not_capture(
    tmp_path: Path,
) -> None:
    """Kills the `and` -> `or` and `is None` -> `is not None` in the merge.

    The worker's text is consulted *only* where the wrapper's own value is
    None. Accepting it otherwise would let worker-authored content overwrite
    what the wrapper actually observed on disk.
    """
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("wrapper-new\n", encoding="utf-8")

    worker = _worker([FileDiff(path="a.py", old_text="worker-old",
                               new_text="worker-new", truncated=False)])

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=None,
        # Wrapper has no old text (file was not dirty at baseline and is not in
        # HEAD), so the worker's old_text fills that gap...
        baseline_dirty_contents={},
        worker_result=worker,
    )

    assert diffs[0].old_text == "worker-old"
    # ...but the wrapper DID read new text, so the worker must not override it.
    assert diffs[0].new_text == "wrapper-new\n"


def test_worker_diff_is_ignored_when_it_offers_nothing(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("wrapper-new\n", encoding="utf-8")
    worker = _worker([FileDiff(path="a.py", old_text=None, new_text=None,
                               truncated=False)])

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=None, baseline_dirty_contents={}, worker_result=worker,
    )

    assert diffs[0].old_text is None
    assert diffs[0].new_text == "wrapper-new\n"


def test_worker_diff_matches_on_the_resolved_absolute_path_too(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("wrapper-new\n", encoding="utf-8")
    absolute = str((repo / "a.py").resolve())
    worker = _worker([FileDiff(path=absolute, old_text="worker-old",
                               new_text=None, truncated=False)])

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=None, baseline_dirty_contents={}, worker_result=worker,
    )

    assert diffs[0].old_text == "worker-old"


def test_a_file_created_before_the_first_commit_is_a_new_file_not_a_truncated_one(tmp_path: Path) -> None:
    """With no baseline HEAD there is nothing to show: the old side is simply absent."""
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("v1\n", encoding="utf-8")

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD,
        repo_root=repo,
        files_changed=["a.py"],
        baseline_head=None,
        baseline_dirty_contents={},
        worker_result=None,
    )

    assert diffs == [FileDiff(path=str((repo / "a.py").resolve()), old_text=None, new_text="v1\n", truncated=False)]


def test_deleted_file_reports_new_text_none_and_is_not_truncated(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("v1\n", encoding="utf-8")
    head = _commit(repo)
    (repo / "a.py").unlink()

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=head, baseline_dirty_contents={}, worker_result=None,
    )

    assert diffs[0].old_text == "v1\n"
    assert diffs[0].new_text is None
    assert diffs[0].truncated is False


def test_worker_diff_never_overrides_old_text_the_wrapper_captured(
    tmp_path: Path,
) -> None:
    """Kills `old_text is None and worker_entry.old_text is not None` -> `or`.

    With `or`, any worker-supplied old_text replaces what the wrapper actually
    read from disk, so a worker could rewrite the "before" side of its own
    diff. The wrapper's observation must win wherever it has one.
    """
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("wrapper-new\n", encoding="utf-8")
    worker = _worker([FileDiff(path="a.py", old_text="worker-old",
                               new_text="worker-new", truncated=False)])

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=None,
        baseline_dirty_contents={"a.py": "wrapper-old-captured\n"},
        worker_result=worker,
    )

    assert diffs[0].old_text == "wrapper-old-captured\n"
    assert diffs[0].new_text == "wrapper-new\n"


def test_worker_new_text_fills_a_deleted_files_missing_side(tmp_path: Path) -> None:
    """Kills `worker_entry.new_text is not None` -> `is None`.

    The wrapper cannot read a file that no longer exists, so this is exactly
    the gap the worker's stashed copy is meant to fill. With the mutation the
    worker's text is dropped and the caller sees no "after" side at all.
    """
    repo = _repo(tmp_path)
    (repo / "a.py").write_text("v1\n", encoding="utf-8")
    head = _commit(repo)
    (repo / "a.py").unlink()

    worker = _worker([FileDiff(path="a.py", old_text=None,
                               new_text="worker-recovered\n", truncated=False)])

    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD, repo_root=repo, files_changed=["a.py"],
        baseline_head=head, baseline_dirty_contents={}, worker_result=worker,
    )

    assert diffs[0].old_text == "v1\n"
    assert diffs[0].new_text == "worker-recovered\n"


@pytest.mark.parametrize("timed_out", [True, False])
def test_git_show_is_bounded_and_a_timeout_omits_the_diff(monkeypatch, timed_out: bool) -> None:

    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen.update(kwargs)
        if timed_out:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout=b"old\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = repo_state_module._git_show_head_contents(Path("/repo"), "abc123", "a.txt")

    assert seen["timeout"] == GIT_COMMAND_TIMEOUT_SECONDS
    assert seen["stdin"] == subprocess.DEVNULL
    assert result == ((None, True) if timed_out else ("old\n", False))


def test_git_show_takes_the_timeout_it_is_given(monkeypatch) -> None:

    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout=b"old\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    repo_state_module._git_show_head_contents(Path("/repo"), "abc123", "a.txt", timeout=7.5)
    assert seen["timeout"] == 7.5


def _budgeted_diffs(
    tmp_path: Path, monkeypatch, *, budget: float, step: float, dirty: dict[str, str | None] | None = None
):
    """Run diff capture for f0..f4 with a clock that advances ``step`` per git show."""

    repo = _repo(tmp_path)
    files = [f"f{index}.txt" for index in range(5)]
    for name in files:
        (repo / name).write_text("new\n", encoding="utf-8")
    now = [0.0]
    calls: list[tuple[str, float]] = []

    def fake_show(repo_root, head, relative_path, *, timeout):  # type: ignore[no-untyped-def]
        calls.append((relative_path, timeout))
        now[0] += step
        return ("old\n", False)

    monkeypatch.setattr(repo_state_module, "_git_show_head_contents", fake_show)
    warnings: list[str] = []
    diffs = _file_diffs_for_run(
        tool=ToolName.BUILD,
        repo_root=repo,
        files_changed=files,
        baseline_head="abc123",
        baseline_dirty_contents=dirty or {},
        worker_result=None,
        warnings=warnings,
        budget_seconds=budget,
        clock=lambda: now[0],
    )
    return diffs, calls, warnings


def test_diff_capture_shares_one_total_git_budget(tmp_path: Path, monkeypatch) -> None:
    """Before, every file had its own 30 s git show timeout, so N files could take N x 30 s."""
    diffs, calls, warnings = _budgeted_diffs(tmp_path, monkeypatch, budget=60.0, step=20.0)

    # Each call gets what is left of the budget, at most the per-command bound.
    assert calls == [("f0.txt", GIT_COMMAND_TIMEOUT_SECONDS), ("f1.txt", GIT_COMMAND_TIMEOUT_SECONDS), ("f2.txt", 20.0)]
    # The budget is spent exactly when f3 comes up: f3 and f4 get no diff.
    assert [Path(diff.path).name for diff in diffs] == ["f0.txt", "f1.txt", "f2.txt"]
    assert warnings == [
        "File diff capture stopped after its 60 s budget; no diff for 2 changed files: f3.txt, f4.txt"
    ]


def test_diff_capture_within_its_budget_warns_nothing(tmp_path: Path, monkeypatch) -> None:
    diffs, calls, warnings = _budgeted_diffs(tmp_path, monkeypatch, budget=60.0, step=1.0)
    assert len(diffs) == 5 and len(calls) == 5 and warnings == []


def test_files_past_the_budget_get_no_diff_even_without_git(tmp_path: Path, monkeypatch) -> None:
    dirty = {"f3.txt": "was dirty\n", "f4.txt": "was dirty\n"}
    diffs, calls, warnings = _budgeted_diffs(tmp_path, monkeypatch, budget=30.0, step=30.0, dirty=dirty)
    assert [name for name, _timeout in calls] == ["f0.txt"]
    assert [Path(diff.path).name for diff in diffs] == ["f0.txt"]
    assert "4 changed files" in warnings[0]


@pytest.mark.parametrize("count", [10, 13])
def test_diff_capture_lists_at_most_ten_skipped_files(tmp_path: Path, monkeypatch, count: int) -> None:

    repo = _repo(tmp_path)
    files = [f"g{index:02d}.txt" for index in range(count)]
    warnings: list[str] = []
    diffs = repo_state_module._file_diffs_for_run(
        tool=ToolName.BUILD,
        repo_root=repo,
        files_changed=files,
        baseline_head=None,
        baseline_dirty_contents={},
        worker_result=None,
        warnings=warnings,
        budget_seconds=0.0,
        clock=lambda: 0.0,
    )
    assert diffs == []
    assert warnings == [
        f"File diff capture stopped after its 0 s budget; no diff for {count} changed files: "
        + ", ".join(files[:10])
        + ("" if count == 10 else " (+3 more)")
    ]


@pytest.mark.parametrize("timed_out", [True, False])
def test_worktree_check_is_bounded_and_a_timeout_is_not_a_worktree(monkeypatch, timed_out: bool) -> None:
    from dobby_subagent_mcp import paths as paths_module

    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen.update(kwargs)
        if timed_out:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout="/repo\n", stderr="")

    monkeypatch.setattr(paths_module.subprocess, "run", fake_run)

    assert paths_module.git_worktree_top_level(Path("/repo")) == (None if timed_out else Path("/repo"))
    assert seen["timeout"] == GIT_COMMAND_TIMEOUT_SECONDS
    assert seen["stdin"] == subprocess.DEVNULL


# ------------------------------------------------------- snapshot fingerprints
def _opened_paths(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    real_open = repo_state_module.os.open

    def record(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(repo_state_module.os, "open", record)
    return opened


def test_a_tracked_file_replaced_by_a_fifo_never_hangs_the_snapshot(tmp_path: Path) -> None:
    """Reading a FIFO waits for a writer that never comes, so every later
    baseline snapshot of a mutating run hung until its deadline."""
    repo = _repo(tmp_path)
    tracked = repo / "tracked.txt"
    tracked.write_text("text\n", encoding="utf-8")
    _commit(repo)
    before = repo_state_module._path_fingerprint(tracked)
    tracked.unlink()
    os.mkfifo(tracked)

    snapshot = call_unless_blocked(
        lambda: repo_state_module._build_repo_snapshot(repo, include_head=True, use_metadata_fingerprints=False),
        tracked,
    )

    assert not isinstance(snapshot, BaseException), snapshot
    assert "tracked.txt" in snapshot.dirty_files
    assert snapshot.path_fingerprints["tracked.txt"] not in {before, repo_state_module._MISSING_PATH_FINGERPRINT}


def test_a_fifo_is_fingerprinted_by_type_and_metadata_without_being_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    directory = tmp_path / "dir"
    directory.mkdir()
    os.mkfifo(directory / "nested-pipe")
    opened = _opened_paths(monkeypatch)

    first = call_unless_blocked(lambda: repo_state_module._path_fingerprint(fifo), fifo)
    in_directory = call_unless_blocked(lambda: repo_state_module._path_fingerprint(directory), directory / "nested-pipe")

    assert opened == []
    assert isinstance(first, str) and isinstance(in_directory, str)
    os.chmod(fifo, 0o600)
    assert repo_state_module._path_fingerprint(fifo) != first


def test_a_fifo_swapped_in_after_the_lstat_is_not_waited_on(tmp_path: Path) -> None:
    """The file is opened without waiting on a FIFO, so a swap between the
    lstat and the open cannot hang the snapshot either."""
    regular = tmp_path / "regular.txt"
    regular.write_text("text\n", encoding="utf-8")
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)

    fingerprint = call_unless_blocked(lambda: repo_state_module._file_fingerprint(fifo, regular.lstat()), fifo)

    assert fingerprint == repo_state_module._special_file_fingerprint(fifo.lstat())


def test_a_regular_file_is_fingerprinted_by_its_contents(tmp_path: Path) -> None:
    """Metadata alone would miss an edit that keeps the size and modification time."""
    path = tmp_path / "same-size.txt"
    path.write_text("aaaa", encoding="utf-8")
    metadata = path.stat()
    first = repo_state_module._path_fingerprint(path)
    path.write_text("bbbb", encoding="utf-8")
    os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))

    assert repo_state_module._path_fingerprint(path) != first
    assert repo_state_module._path_fingerprint(path) == hashlib.sha256(b"bbbb").hexdigest()

    directory = tmp_path / "dir"
    directory.mkdir()
    nested = directory / "nested.txt"
    nested.write_text("aaaa", encoding="utf-8")
    nested_metadata = nested.stat()
    first_directory = repo_state_module._path_fingerprint(directory)
    nested.write_text("bbbb", encoding="utf-8")
    os.utime(nested, ns=(nested_metadata.st_atime_ns, nested_metadata.st_mtime_ns))

    assert repo_state_module._path_fingerprint(directory) != first_directory
