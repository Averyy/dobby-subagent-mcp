"""The workspace a Gemini conversation keeps: put back for follow-ups, shared, and removed by the last one.

agy runs a resumed conversation's commands in the workspace of the run that started it, which went with that run's
private runtime. Contention is made by holding a lock on a second descriptor, and time by a fake clock that the
pause between attempts advances, never by timing.
"""

from __future__ import annotations

import os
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


def test_the_wait_ends_exactly_at_its_deadline(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (base / TASK).mkdir(parents=True)  # no lock: someone is making or removing it
    clock = _Clock(monkeypatch)
    monkeypatch.setattr(ownership, "WORKSPACE_LOCK_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(ownership, "_WORKSPACE_LOCK_INTERVAL_SECONDS", 0.5)

    with pytest.raises(RunnerError) as caught:
        ownership.hold_workspace(base, TASK)

    assert str(caught.value) == _busy_message(base)
    assert clock.pauses == [0.5, 0.5]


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
