"""The one private runtime base both providers use: per-user, outside system temp."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import stat
import tempfile

import pytest

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.paths import is_inside_temp, private_runtime_base, private_runtime_root, system_temp_roots


# The real checks, captured before conftest's per-test containment patches them.
_REAL_PRIVATE_RUNTIME_BASE = private_runtime_base
_REAL_IS_INSIDE_TEMP = is_inside_temp


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path.resolve()


@pytest.fixture
def real_temp_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths_module, "is_inside_temp", _REAL_IS_INSIDE_TEMP)


def test_macos_base_is_the_user_caches_directory(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths_module.sys, "platform", "darwin")
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "ignored"))

    assert _REAL_PRIVATE_RUNTIME_BASE(home) == home / "Library" / "Caches" / "dobby"


def test_linux_base_follows_an_absolute_xdg_cache_home(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths_module.sys, "platform", "linux")

    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "xdg"))
    assert _REAL_PRIVATE_RUNTIME_BASE(home) == home / "xdg" / "dobby"

    # The XDG spec says a relative value is invalid and must be ignored.
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")
    assert _REAL_PRIVATE_RUNTIME_BASE(home) == home / ".cache" / "dobby"

    monkeypatch.delenv("XDG_CACHE_HOME")
    assert _REAL_PRIVATE_RUNTIME_BASE(home) == home / ".cache" / "dobby"


def test_base_defaults_to_the_current_home(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths_module.sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(home))

    assert _REAL_PRIVATE_RUNTIME_BASE() == home / "Library" / "Caches" / "dobby"


def test_system_temp_roots_are_the_resolved_tempdir_and_both_tmp_spellings() -> None:
    assert system_temp_roots() == (Path(tempfile.gettempdir()).resolve(), Path("/private/tmp"), Path("/tmp"))


def test_inside_temp_covers_each_temp_root_and_nothing_beside_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # A temp directory outside both /tmp spellings, so its sibling is outside
    # every root wherever pytest's own temp tree lives (under /tmp on Linux).
    temp = Path("/dobby-test-temp-root")
    monkeypatch.setattr(tempfile, "tempdir", str(temp))

    assert _REAL_IS_INSIDE_TEMP(temp) is True
    assert _REAL_IS_INSIDE_TEMP(temp / "a" / "b") is True
    assert _REAL_IS_INSIDE_TEMP(Path("/tmp/dobby-x")) is True
    assert _REAL_IS_INSIDE_TEMP(Path("/private/tmp/dobby-x")) is True
    assert _REAL_IS_INSIDE_TEMP(temp.parent / (temp.name + "-sibling")) is False
    assert _REAL_IS_INSIDE_TEMP(Path("/tmpfoo")) is False


def test_runtime_root_is_a_new_owner_only_directory_in_an_owner_only_base(home: Path) -> None:
    base = private_runtime_base(home)
    base.mkdir(parents=True)
    base.chmod(0o755)

    root = private_runtime_root("task-1", user_home=home)

    assert root == base / "task-1"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE(base.stat().st_mode) == 0o700
    # Only the run's ownership claim; see test_runtime_sweep.py.
    assert sorted(path.name for path in root.iterdir()) == [".lock", "owner.json"]


def test_runtime_root_is_never_adopted(home: Path) -> None:
    private_runtime_root("task-1", user_home=home)
    (private_runtime_base(home) / "task-1" / "keep").write_text("x", encoding="utf-8")

    with pytest.raises(RunnerError, match="already exists"):
        private_runtime_root("task-1", user_home=home)
    assert (private_runtime_base(home) / "task-1" / "keep").read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("task_id", ["", "..", "a/b", "/abs"])
def test_runtime_root_rejects_unsafe_task_ids(home: Path, task_id: str) -> None:
    with pytest.raises(paths_module.PathResolutionError, match="single safe path segment"):
        private_runtime_root(task_id, user_home=home)


def test_runtime_root_refuses_a_base_inside_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_temp_check: None
) -> None:
    inside = Path(tempfile.gettempdir()).resolve() / "cache-home"
    monkeypatch.setattr(paths_module, "private_runtime_base", lambda user_home=None: inside / "dobby")

    with pytest.raises(RunnerError, match="inside a system temp directory"):
        private_runtime_root("task-1")
    assert not inside.exists()


def test_runtime_base_must_be_a_real_directory_owned_by_this_user(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = private_runtime_base(home)
    base.parent.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    target.mkdir()

    base.symlink_to(target, target_is_directory=True)
    with pytest.raises(RunnerError, match="must not be a symlink"):
        private_runtime_root("task-1", user_home=home)
    assert list(target.iterdir()) == []
    base.unlink()

    base.write_text("file", encoding="utf-8")
    with pytest.raises(RunnerError, match="not a directory"):
        private_runtime_root("task-1", user_home=home)
    base.unlink()

    base.mkdir(mode=0o700)
    owner = base.stat().st_uid
    with monkeypatch.context() as patch:
        patch.setattr(os, "geteuid", lambda: owner + 1)
        with pytest.raises(RunnerError, match="owned by uid"):
            private_runtime_root("task-1", user_home=home)
    assert not (base / "task-1").exists()


@pytest.mark.parametrize("first_error", [errno.ENOENT, errno.ELOOP])
def test_runtime_base_symlink_is_refused_on_the_first_open_and_on_the_retry_after_mkdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_error: int
) -> None:
    """A symlink swapped in between mkdir and the retried open is still refused by name."""
    base = tmp_path / "runtime-base"
    real_open = os.open
    attempts: list[int] = []

    def flaky_open(path, flags, *args, **kwargs):
        if Path(path) == base:
            attempts.append(flags)
            assert flags & os.O_NOFOLLOW
            error = first_error if len(attempts) == 1 else errno.ELOOP
            raise OSError(error, os.strerror(error), str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(paths_module.os, "open", flaky_open)

    with pytest.raises(RunnerError, match="must not be a symlink"):
        paths_module._open_private_runtime_base(base)
    # A missing base is created and opened again; a symlink fails at once.
    assert len(attempts) == (2 if first_error == errno.ENOENT else 1)
    assert base.is_dir() is (first_error == errno.ENOENT)


def test_a_base_another_run_creates_first_is_opened_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs starting at once can both find the base missing; the one that creates it second must not fail."""
    base = tmp_path / "home" / "Library" / "Caches" / "dobby"
    real_open = os.open
    attempts: list[int] = []

    def raced_open(path, flags, *args, **kwargs):
        if Path(path) == base:
            attempts.append(flags)
            if len(attempts) == 1:
                # The other run creates the base between this open and our mkdir.
                base.mkdir(parents=True, mode=0o700)
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(paths_module.os, "open", raced_open)

    fd = paths_module._open_private_runtime_base(base)
    try:
        assert stat.S_ISDIR(os.fstat(fd).st_mode)
    finally:
        os.close(fd)
    assert len(attempts) == 2


def test_runtime_base_open_passes_other_errors_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied_open(path, flags, *args, **kwargs):
        raise PermissionError(errno.EACCES, "denied", str(path))

    monkeypatch.setattr(paths_module.os, "open", denied_open)

    with pytest.raises(PermissionError):
        paths_module._open_private_runtime_base(tmp_path / "runtime-base")
