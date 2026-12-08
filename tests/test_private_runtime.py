"""The one private runtime base both providers use: per-user, outside system temp."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import pytest

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.paths import is_inside_temp, private_runtime_base, private_runtime_root


_REAL_IS_INSIDE_TEMP = is_inside_temp


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path.resolve()


@pytest.fixture
def real_temp_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths_module, "is_inside_temp", _REAL_IS_INSIDE_TEMP)


def test_runtime_root_is_never_adopted(home: Path) -> None:
    private_runtime_root("task-1", user_home=home)
    (private_runtime_base(home) / "task-1" / "keep").write_text("x", encoding="utf-8")

    with pytest.raises(RunnerError, match="already exists"):
        private_runtime_root("task-1", user_home=home)
    assert (private_runtime_base(home) / "task-1" / "keep").read_text(encoding="utf-8") == "x"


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
