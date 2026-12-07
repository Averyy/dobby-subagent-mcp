"""The workspace a Gemini conversation keeps: put back for follow-ups, shared, and removed by the last one.

agy runs a resumed conversation's commands in the workspace of the run that started it, which went with that run's
private runtime. Contention is made by holding a lock on a second descriptor, and time by a fake clock that the
pause between attempts advances, never by timing.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import shutil
import stat
import time
from pathlib import Path

import pytest

from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.errors import RunnerError

TASK = "run-1"


@pytest.fixture
def base() -> Path:
    return paths_module.private_runtime_base()


def _lockable(lock: Path, operation: int) -> bool:
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def _left_behind(base: Path) -> Path:
    """A workspace directory nobody holds, as a server that died leaves one."""
    root = base / TASK
    (root / "workspace").mkdir(parents=True)
    (root / ".lock").write_text("", encoding="utf-8")
    return root


class _Clock:
    """Time that only the pause between attempts moves, with something to do at a given pause."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, on_pause=None) -> None:  # type: ignore[no-untyped-def]
        self.now = 100.0
        self.pauses: list[float] = []
        self.on_pause = on_pause
        monkeypatch.setattr(ownership, "_monotonic", lambda: self.now)
        monkeypatch.setattr(ownership, "_sleep", self.sleep)

    def sleep(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds
        if self.on_pause is not None:
            self.on_pause(len(self.pauses))
        assert len(self.pauses) < 1000, "never gave up"


def _busy_message(base: Path) -> str:
    return (
        f"Dobby could not put back {base / TASK / 'workspace'}, where agy runs the continued conversation's "
        f"commands: {base / TASK} stayed in use or without a lock; try again"
    )


def test_a_held_workspace_is_an_empty_private_directory_its_holders_share(base: Path) -> None:
    held = ownership.hold_workspace(base, TASK)
    try:
        assert held.root == base / TASK
        assert sorted(path.name for path in held.root.iterdir()) == [".lock", "workspace"]
        assert list((held.root / "workspace").iterdir()) == []
        for directory in (base, held.root, held.root / "workspace"):
            assert stat.S_IMODE(directory.lstat().st_mode) == 0o700, directory
        assert stat.S_IMODE((held.root / ".lock").lstat().st_mode) == 0o600
        # Shared, not exclusive: another follow-up can join, and no sweep can take it.
        assert _lockable(held.root / ".lock", fcntl.LOCK_SH)
        assert not _lockable(held.root / ".lock", fcntl.LOCK_EX)
    finally:
        ownership.release_workspace(held)
    assert not os.path.lexists(base / TASK)


def test_the_last_holder_removes_it(base: Path) -> None:
    first = ownership.hold_workspace(base, TASK)
    second = ownership.hold_workspace(base, TASK)

    ownership.release_workspace(first)
    assert (base / TASK / "workspace").is_dir()
    assert not _lockable(base / TASK / ".lock", fcntl.LOCK_EX)

    ownership.release_workspace(second)
    assert not os.path.lexists(base / TASK)


def test_whoever_takes_it_alone_empties_it_without_following_anything(base: Path, tmp_path: Path) -> None:
    root = _left_behind(base)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "canary").write_text("keep", encoding="utf-8")
    (root / "workspace" / ".agents").mkdir()
    (root / "workspace" / ".agents" / "mcp_config.json").write_text("{}", encoding="utf-8")
    (root / "workspace" / "link").symlink_to(target, target_is_directory=True)
    (root / "stray").write_text("x", encoding="utf-8")
    (root / "stray-link").symlink_to(target, target_is_directory=True)

    held = ownership.hold_workspace(base, TASK)
    try:
        assert sorted(path.name for path in root.iterdir()) == [".lock", "workspace"]
        assert list((root / "workspace").iterdir()) == []
        assert (target / "canary").read_text(encoding="utf-8") == "keep"
    finally:
        ownership.release_workspace(held)


def test_joining_leaves_it_as_the_other_holder_has_it(base: Path) -> None:
    first = ownership.hold_workspace(base, TASK)
    (first.root / "workspace" / "in-use").write_text("x", encoding="utf-8")

    second = ownership.hold_workspace(base, TASK)

    assert (second.root / "workspace" / "in-use").exists()
    ownership.release_workspace(first)
    ownership.release_workspace(second)


def test_a_joiner_refuses_a_workspace_that_is_not_a_directory(base: Path, tmp_path: Path) -> None:
    first = ownership.hold_workspace(base, TASK)
    (first.root / "workspace").rmdir()
    (first.root / "workspace").symlink_to(tmp_path, target_is_directory=True)
    try:
        with pytest.raises(RunnerError, match="workspace is not a directory"):
            ownership.hold_workspace(base, TASK)
    finally:
        ownership.release_workspace(first)


@pytest.mark.parametrize("task_id", ["", ".", "..", "a/b", "/abs", ".sessions", ".gemini-sessions"])
def test_only_a_runs_directory_is_ever_taken(base: Path, task_id: str) -> None:
    (base / ".sessions" / "store").mkdir(parents=True)
    (base / ".gemini-sessions" / "store").mkdir(parents=True)

    with pytest.raises(RunnerError, match="is not a run's task id"):
        ownership.hold_workspace(base, task_id)

    assert (base / ".sessions" / "store").is_dir() and (base / ".gemini-sessions" / "store").is_dir()


@pytest.mark.parametrize("planted", ["link", "file"])
def test_a_link_or_file_in_the_runs_place_is_refused(base: Path, tmp_path: Path, planted: str) -> None:
    base.mkdir(parents=True)
    if planted == "link":
        target = tmp_path / "elsewhere"
        target.mkdir()
        (target / "canary").write_text("keep", encoding="utf-8")
        (base / TASK).symlink_to(target, target_is_directory=True)
    else:
        (base / TASK).write_text("keep", encoding="utf-8")

    with pytest.raises(RunnerError, match="could not put back"):
        ownership.hold_workspace(base, TASK)

    if planted == "link":
        assert sorted(path.name for path in target.iterdir()) == ["canary"]
    else:
        assert (base / TASK).read_text(encoding="utf-8") == "keep"


def test_a_symlinked_base_is_refused(base: Path, tmp_path: Path) -> None:
    real = tmp_path / "real-base"
    real.mkdir()
    base.parent.mkdir(parents=True, exist_ok=True)
    base.symlink_to(real, target_is_directory=True)

    with pytest.raises(RunnerError, match="must not be a symlink"):
        ownership.hold_workspace(base, TASK)

    assert list(real.iterdir()) == []


def test_a_runtime_that_was_never_removed_is_neither_emptied_nor_shared(base: Path) -> None:
    root = _left_behind(base)
    (root / ownership.OWNER_FILENAME).write_text("{}", encoding="utf-8")
    (root / "codex-home").mkdir()

    with pytest.raises(RunnerError) as caught:
        ownership.hold_workspace(base, TASK)

    assert str(caught.value).endswith(
        f"{root} is still that run's private runtime, which Dobby could not remove; the next server start removes it"
    )
    assert (root / "codex-home").is_dir() and (root / ownership.OWNER_FILENAME).exists()
    assert _lockable(root / ".lock", fcntl.LOCK_EX)


def test_it_waits_for_the_run_that_is_still_removing_its_runtime(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _left_behind(base)
    (root / ownership.OWNER_FILENAME).write_text("{}", encoding="utf-8")
    owner = os.open(root / ".lock", os.O_RDWR)
    fcntl.flock(owner, fcntl.LOCK_EX)

    def removed(pause: int) -> None:
        if pause == 3:
            assert ownership._remove_tree(root) is None
            os.close(owner)

    clock = _Clock(monkeypatch, removed)

    held = ownership.hold_workspace(base, TASK)

    assert len(clock.pauses) == 3 and sorted(path.name for path in root.iterdir()) == [".lock", "workspace"]
    ownership.release_workspace(held)


def test_it_gives_up_once_the_wait_is_spent(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _left_behind(base)
    owner = os.open(root / ".lock", os.O_RDWR)
    fcntl.flock(owner, fcntl.LOCK_EX)
    clock = _Clock(monkeypatch)
    try:
        with pytest.raises(RunnerError) as caught:
            ownership.hold_workspace(base, TASK)
    finally:
        os.close(owner)
    assert str(caught.value) == _busy_message(base)
    assert sum(clock.pauses) == pytest.approx(ownership.WORKSPACE_LOCK_WAIT_SECONDS)
    assert all(0 < pause <= ownership._WORKSPACE_LOCK_INTERVAL_SECONDS for pause in clock.pauses)
    assert (root / "workspace").is_dir()


def test_the_wait_ends_exactly_at_its_deadline(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (base / TASK).mkdir(parents=True)  # no lock: someone is making or removing it
    clock = _Clock(monkeypatch)
    monkeypatch.setattr(ownership, "WORKSPACE_LOCK_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(ownership, "_WORKSPACE_LOCK_INTERVAL_SECONDS", 0.5)

    with pytest.raises(RunnerError) as caught:
        ownership.hold_workspace(base, TASK)

    assert str(caught.value) == _busy_message(base)
    assert clock.pauses == [0.5, 0.5]


def test_only_whoever_made_the_directory_makes_its_lock(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A directory without a lock is being made or removed: its remover must still be able to remove it."""
    (base / TASK).mkdir(parents=True)

    def removed(pause: int) -> None:
        assert not os.path.lexists(base / TASK / ".lock")
        if pause == 2:
            (base / TASK).rmdir()

    clock = _Clock(monkeypatch, removed)

    held = ownership.hold_workspace(base, TASK)

    assert len(clock.pauses) == 2 and (base / TASK / ".lock").is_file()
    ownership.release_workspace(held)


def test_a_directory_removed_before_it_is_opened_is_made_again(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = ownership.open_tree_directory
    calls: list[str] = []

    def gone_once(name: str, *, dir_fd: int):  # type: ignore[no-untyped-def]
        calls.append(name)
        if len(calls) == 1:
            os.rmdir(name, dir_fd=dir_fd)
        return real_open(name, dir_fd=dir_fd)

    monkeypatch.setattr(ownership, "open_tree_directory", gone_once)
    _Clock(monkeypatch)

    held = ownership.hold_workspace(base, TASK)

    assert len(calls) == 2 and (base / TASK / "workspace").is_dir()
    ownership.release_workspace(held)


@pytest.mark.parametrize("when", ["before the first lock", "while it goes down to shared"])
def test_a_directory_removed_between_open_and_lock_is_made_again(
    base: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    real_flock = ownership._flock_now
    target = fcntl.LOCK_EX if when == "before the first lock" else fcntl.LOCK_SH
    removed: list[bool] = []

    def swept_once(fd: int, operation: int) -> bool:
        if operation == target and not removed:
            removed.append(True)
            shutil.rmtree(base / TASK)
        return real_flock(fd, operation)

    monkeypatch.setattr(ownership, "_flock_now", swept_once)
    clock = _Clock(monkeypatch)

    held = ownership.hold_workspace(base, TASK)

    assert removed and len(clock.pauses) == 1
    assert os.path.samestat(os.fstat(held.fd), (base / TASK / ".lock").lstat())
    assert (base / TASK / "workspace").is_dir()
    ownership.release_workspace(held)
    assert not os.path.lexists(base / TASK)


def test_a_lock_replaced_while_it_was_taken_is_not_taken_for_the_directorys(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _left_behind(base)
    real_flock = ownership._flock_now
    replaced: list[bool] = []

    def replace_once(fd: int, operation: int) -> bool:
        if not replaced:
            replaced.append(True)
            (root / ".lock").unlink()
            (root / ".lock").write_text("", encoding="utf-8")
        return real_flock(fd, operation)

    monkeypatch.setattr(ownership, "_flock_now", replace_once)
    clock = _Clock(monkeypatch)

    held = ownership.hold_workspace(base, TASK)

    assert len(clock.pauses) == 1 and os.path.samestat(os.fstat(held.fd), (root / ".lock").lstat())
    ownership.release_workspace(held)


def test_a_link_back_to_the_locked_file_is_not_the_directorys_lock(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock moved away between open and lock, with a link to it left behind: nothing is emptied or shared."""
    root = _left_behind(base)
    (root / "stray").write_text("keep", encoding="utf-8")
    moved = tmp_path / "moved-lock"
    real_flock = ownership._flock_now

    def move_once(fd: int, operation: int) -> bool:
        if not os.path.lexists(moved):
            (root / ".lock").rename(moved)
            (root / ".lock").symlink_to(moved)
        return real_flock(fd, operation)

    monkeypatch.setattr(ownership, "_flock_now", move_once)
    clock = _Clock(monkeypatch)

    with pytest.raises(RunnerError, match="could not put back"):
        ownership.hold_workspace(base, TASK)

    assert len(clock.pauses) == 1 and (root / "stray").read_text(encoding="utf-8") == "keep"
    assert _lockable(moved, fcntl.LOCK_EX)


def test_what_cannot_be_emptied_is_an_error_and_gives_the_lock_back(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _left_behind(base)

    def stuck(path: Path, failures: list) -> None:
        failures.append(PermissionError(errno.EACCES, "stuck", str(path)))

    monkeypatch.setattr(ownership, "_remove_entry", stuck)

    with pytest.raises(RunnerError, match="stuck"):
        ownership.hold_workspace(base, TASK)

    assert _lockable(root / ".lock", fcntl.LOCK_EX)


def test_a_lock_the_system_refuses_is_an_error_not_a_wait(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(fd: int, operation: int) -> None:
        raise OSError(errno.ENOLCK, "no locks")

    clock = _Clock(monkeypatch)
    monkeypatch.setattr(ownership.fcntl, "flock", refuse)

    with pytest.raises(RunnerError, match="no locks"):
        ownership.hold_workspace(base, TASK)

    assert clock.pauses == []


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.mark.parametrize("failure", ["removal", "lock"])
def test_a_release_that_cannot_remove_it_only_logs_and_still_lets_go(
    base: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    logger = logging.getLogger(f"dobby-test-workspace-{failure}")
    logger.propagate = False
    records = _Records()
    logger.addHandler(records)
    held = ownership.hold_workspace(base, TASK)
    if failure == "removal":
        monkeypatch.setattr(ownership, "_remove_tree", lambda root: PermissionError(errno.EACCES, "stuck"))
    else:
        def refuse(fd: int, operation: int) -> None:
            raise OSError(errno.ENOLCK, "stuck")

        monkeypatch.setattr(ownership.fcntl, "flock", refuse)

    ownership.release_workspace(held, logger)

    monkeypatch.undo()
    assert len(records.messages) == 1 and str(base / TASK) in records.messages[0] and "stuck" in records.messages[0]
    with pytest.raises(OSError) as closed:
        os.fstat(held.fd)
    assert closed.value.errno == errno.EBADF


def test_a_release_that_removes_it_says_nothing(base: Path) -> None:
    logger = logging.getLogger("dobby-test-workspace-quiet")
    logger.propagate = False
    records = _Records()
    logger.addHandler(records)

    ownership.release_workspace(ownership.hold_workspace(base, TASK), logger)

    assert records.messages == [] and not os.path.lexists(base / TASK)


def test_the_startup_sweep_leaves_a_held_workspace_and_removes_an_old_one_nobody_holds(base: Path) -> None:
    held = ownership.hold_workspace(base, TASK)
    old = time.time() - ownership.LOCKLESS_GRACE_SECONDS - 5
    os.utime(held.root, (old, old))

    report = ownership.sweep_private_runtimes(base)

    assert report.locked == [held.root] and report.removed == [] and (held.root / "workspace").is_dir()

    os.close(held.fd)  # its server died
    report = ownership.sweep_private_runtimes(base)

    assert report.removed == [held.root] and report.left == [] and report.marked == []
    assert not os.path.lexists(held.root)
