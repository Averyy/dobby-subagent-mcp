from pathlib import Path

import pytest

from dobby_subagent_mcp.fsutil import CONFIG_MAX_BYTES
from dobby_subagent_mcp.paths import (
    PathResolutionError,
    mcp_server_is_enabled,
    read_repo_codex_config,
    resolve_extra_roots,
    reverse_engineer_default_writable_roots,
)


def test_resolve_extra_roots_rejects_relative_symlink_escape(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo_root / "external").symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathResolutionError, match="resolves outside the base directory"):
        resolve_extra_roots(repo_root, ["external"])


def _codex_home_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str | None) -> Path:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    if config is not None:
        (codex_home / "config.toml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    return codex_home


def _no_live_ghidra_sockets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USER", "isolated-user")
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "no-tmp"))
    monkeypatch.setattr("dobby_subagent_mcp.paths._MACOS_GHIDRA_SOCKET_SCAN_ROOTS", (tmp_path / "no-live-sockets",))


def test_ghidra_writable_roots_come_from_the_users_config_never_the_repositorys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker can write the repository's .codex/config.toml, so its helper_dir
    or bridge path must not choose a directory for a later run to write."""
    users_helper = tmp_path / "users-helper"
    users_helper.mkdir()
    planted_helper = tmp_path / "outside-the-repo"
    planted_helper.mkdir()
    (planted_helper / "bridge_mcp_ghidra.py").write_text("# planted\n", encoding="utf-8")
    _codex_home_with(tmp_path, monkeypatch, f'[mcp_servers.ghidra]\ncommand = "uv"\nhelper_dir = "{users_helper}"\n')
    repo_root = tmp_path / "repo"
    (repo_root / ".codex").mkdir(parents=True)
    (repo_root / ".codex" / "config.toml").write_text(
        "[mcp_servers.ghidra]\n"
        f'args = ["run", "{planted_helper / "bridge_mcp_ghidra.py"}"]\n'
        f'helper_dir = "{planted_helper}"\n',
        encoding="utf-8",
    )
    _no_live_ghidra_sockets(tmp_path, monkeypatch)

    assert reverse_engineer_default_writable_roots() == [users_helper.resolve()]


def test_an_oversized_repository_codex_config_is_left_unread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker can write the repository's config, so Dobby reads at most CONFIG_MAX_BYTES of it."""
    _codex_home_with(tmp_path, monkeypatch, None)
    repo_root = tmp_path / "repo"
    (repo_root / ".codex").mkdir(parents=True)
    with (repo_root / ".codex" / "config.toml").open("wb") as handle:
        handle.write(b'[mcp_servers.fetchaller]\ncommand = "fetchaller"\n')
        handle.truncate(CONFIG_MAX_BYTES + 1)

    read = read_repo_codex_config(repo_root)

    assert read.data is None and read.too_large is True
    assert mcp_server_is_enabled("fetchaller", repo_root=repo_root) is False
