import json
import os
from pathlib import Path
import subprocess

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp.fsutil import CONFIG_MAX_BYTES, FileRead
from dobby_subagent_mcp.paths import (
    PathResolutionError,
    create_run_artifacts,
    mcp_server_is_enabled,
    parse_toml_config,
    read_repo_codex_config,
    resolve_extra_roots,
    resolve_caller_root,
    resolve_repo_root,
    reverse_engineer_default_writable_roots,
    run_artifacts_for_task,
    runs_root_for_repo,
    write_json,
    write_run_artifact_json,
)


def _real_repo(tmp_path: Path) -> Path:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    return repo_root


def test_resolve_repo_root_accepts_the_top_level_of_a_worktree(tmp_path: Path) -> None:
    repo_root = _real_repo(tmp_path)

    assert resolve_repo_root(str(repo_root)) == repo_root.resolve()


def test_resolve_repo_root_refuses_a_directory_inside_a_worktree(tmp_path: Path) -> None:
    """Git reports paths from the top level, so a subdirectory root would miss changes."""
    repo_root = _real_repo(tmp_path)
    (repo_root / "sub").mkdir()

    with pytest.raises(PathResolutionError, match="must be the top level of its git worktree"):
        resolve_repo_root(str(repo_root / "sub"))


def test_resolve_repo_root_accepts_the_top_level_spelled_in_another_case(tmp_path: Path) -> None:
    """On a case-insensitive file system the caller's spelling need not match git's, and git's is the one used."""
    repo_root = _real_repo(tmp_path)
    respelled = tmp_path / "REPO"
    if not respelled.exists():
        pytest.skip("case-sensitive file system")

    resolved = resolve_repo_root(str(respelled))

    assert resolved == repo_root.resolve()
    assert resolved.name == "repo"


@pytest.mark.parametrize("value", ["repo", "./repo", "../elsewhere/repo"])
def test_resolve_repo_root_rejects_a_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """A relative repo_root would resolve against the server's cwd, which is never the caller's repo."""
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path)

    with pytest.raises(PathResolutionError, match="repo_root must be an absolute path"):
        resolve_repo_root(value)


def test_resolve_repo_root_rejects_non_git_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Real git, which fails outside a worktree. Mutation runs put tmp_path
    # inside a real git worktree; stop git's upward search here so `repo` is
    # guaranteed not to be in a repository.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", f"{tmp_path}:{tmp_path.resolve()}")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    with pytest.raises(PathResolutionError) as refused:
        resolve_repo_root(str(repo_root))

    # no-repo first: `git init` would change the user's folder.
    assert str(refused.value) == (
        f"Repo root is not inside a git worktree: {repo_root.resolve()}. "
        "For plan, research, brainstorm or review of files that are in no repository, pass "
        'repo_root="no-repo" and name them in files or extra_roots. build, validate and reverse_engineer need a git '
        "repository: copy the files into a scratch git repository and pass that, or run `git init` in that folder "
        "only if the user wants it to become one."
    )

    # A lookup names no files: it says where a no-repo run is found instead.
    with pytest.raises(PathResolutionError) as looked_up:
        resolve_caller_root(str(repo_root))

    assert str(looked_up.value) == (
        f"Repo root is not inside a git worktree: {repo_root.resolve()}. "
        'A run started with repo_root="no-repo" is looked up, cancelled and continued with repo_root="no-repo"; '
        "a repository's run with the top level of that repository."
    )


def test_resolve_extra_roots_resolves_relative_paths_against_the_repo_root(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    extra = repo_root / "external"
    extra.mkdir()

    assert resolve_extra_roots(repo_root, ["external"]) == [extra.resolve()]


def test_create_run_artifacts_rejects_symlinked_artifact_root(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo_root / ".dobby").symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathResolutionError, match="must not be a symlink"):
        create_run_artifacts(repo_root)


def test_run_artifacts_for_task_rejects_traversal_task_id(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    with pytest.raises(PathResolutionError, match="single safe path segment"):
        run_artifacts_for_task(repo_root, "../../outside")


def test_runs_root_for_repo_rejects_symlinked_runs_root(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    artifacts_root = repo_root / ".dobby"
    artifacts_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (artifacts_root / "runs").symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathResolutionError, match="must not be a symlink"):
        runs_root_for_repo(repo_root)


def test_resolve_extra_roots_rejects_relative_symlink_escape(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo_root / "external").symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathResolutionError, match="resolves outside the base directory"):
        resolve_extra_roots(repo_root, ["external"])


def test_mcp_server_is_enabled_reads_home_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        '[mcp_servers.fetchaller]\ncommand = "python"\nargs = ["-m", "fetchaller.main"]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    assert mcp_server_is_enabled("fetchaller") is True
    assert mcp_server_is_enabled("ghidra") is False


def test_mcp_server_is_enabled_honors_repo_override_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        '[mcp_servers.fetchaller]\ncommand = "python"\nargs = ["-m", "fetchaller.main"]\n',
        encoding="utf-8",
    )
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / ".codex").mkdir()
    ((repo_root / ".codex") / "config.toml").write_text(
        '[mcp_servers.fetchaller]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    assert mcp_server_is_enabled("fetchaller", repo_root=repo_root) is False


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


def test_a_missing_ghidra_helper_dir_adds_no_writable_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _codex_home_with(
        tmp_path, monkeypatch, f'[mcp_servers.ghidra]\ncommand = "uv"\nhelper_dir = "{tmp_path / "missing"}"\n'
    )
    _no_live_ghidra_sockets(tmp_path, monkeypatch)

    assert reverse_engineer_default_writable_roots() == []


def _plant_fifo(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)
    return path


def test_a_fifo_repository_codex_config_never_blocks_the_availability_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check runs on the event loop as a run is prepared; a blocked read froze the server."""
    _codex_home_with(tmp_path, monkeypatch, '[mcp_servers.fetchaller]\ncommand = "fetchaller"\n')
    repo_root = tmp_path / "repo"
    fifo = _plant_fifo(repo_root / ".codex" / "config.toml")

    assert call_unless_blocked(lambda: mcp_server_is_enabled("fetchaller", repo_root=repo_root), fifo) is True


def test_a_fifo_user_codex_config_never_blocks_the_availability_check_or_the_ghidra_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = _codex_home_with(tmp_path, monkeypatch, None)
    fifo = _plant_fifo(codex_home / "config.toml")
    _no_live_ghidra_sockets(tmp_path, monkeypatch)

    assert call_unless_blocked(lambda: mcp_server_is_enabled("fetchaller"), fifo) is False
    assert call_unless_blocked(reverse_engineer_default_writable_roots, fifo) == []


def test_a_symlinked_user_codex_config_is_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dotfiles setup links ~/.codex/config.toml, and no worker can write it."""
    codex_home = _codex_home_with(tmp_path, monkeypatch, None)
    dotfiles = tmp_path / "dotfiles.toml"
    dotfiles.write_text('[mcp_servers.fetchaller]\ncommand = "fetchaller"\n', encoding="utf-8")
    (codex_home / "config.toml").symlink_to(dotfiles)

    assert mcp_server_is_enabled("fetchaller") is True


@pytest.mark.parametrize("layout", ["file", "directory"])
def test_a_symlinked_repository_codex_config_is_never_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """A worker could plant either link, pointing at a file it can keep editing."""
    _codex_home_with(tmp_path, monkeypatch, None)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "config.toml").write_text('[mcp_servers.fetchaller]\ncommand = "fetchaller"\n', encoding="utf-8")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    if layout == "file":
        (repo_root / ".codex").mkdir()
        (repo_root / ".codex" / "config.toml").symlink_to(elsewhere / "config.toml")
    else:
        (repo_root / ".codex").symlink_to(elsewhere, target_is_directory=True)

    read = read_repo_codex_config(repo_root)

    assert read.data is None
    assert read.issue is not None and "is a symbolic link; Dobby did not follow it." in read.issue
    assert mcp_server_is_enabled("fetchaller", repo_root=repo_root) is False


def test_an_oversized_repository_codex_config_is_left_unread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _codex_home_with(tmp_path, monkeypatch, None)
    repo_root = tmp_path / "repo"
    (repo_root / ".codex").mkdir(parents=True)
    with (repo_root / ".codex" / "config.toml").open("wb") as handle:
        handle.write(b'[mcp_servers.fetchaller]\ncommand = "fetchaller"\n')
        handle.truncate(CONFIG_MAX_BYTES + 1)

    read = read_repo_codex_config(repo_root)

    assert read.data is None and read.too_large is True
    assert mcp_server_is_enabled("fetchaller", repo_root=repo_root) is False


@pytest.mark.parametrize("kind", ["file", "fifo"])
def test_a_repository_codex_entry_that_is_not_a_directory_holds_no_config(tmp_path: Path, kind: str) -> None:
    """Codex finds no config.toml under it either; a FIFO there is never waited on."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    entry = repo_root / ".codex"
    if kind == "file":
        entry.write_text("not a directory\n", encoding="utf-8")
    else:
        os.mkfifo(entry)

    assert call_unless_blocked(lambda: read_repo_codex_config(repo_root), entry) == FileRead(None)


def test_parse_toml_config_names_what_is_wrong(tmp_path: Path) -> None:
    assert parse_toml_config(FileRead(None), "c") == (None, None)
    assert parse_toml_config(FileRead(None, "c is a symbolic link."), "c") == (None, "c is a symbolic link.")
    assert parse_toml_config(FileRead(b"\xff"), "c") == (None, "c is not valid UTF-8.")
    payload, issue = parse_toml_config(FileRead(b"[unterminated"), "c")
    assert payload is None and issue is not None and issue.startswith("c is not valid TOML: ")
    assert parse_toml_config(FileRead(b'model = "m"\n'), "c") == ({"model": "m"}, None)


def test_write_json_replaces_existing_file_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "result.json"
    previous_payload = {"old": True}
    next_payload = {"new": True, "detail": {"z": 1, "a": None}}
    expected_previous = json.dumps(previous_payload, indent=2, sort_keys=True) + "\n"
    # Keys sorted at every level, two-space indent, one trailing newline: the
    # artifact is byte-stable for the same payload whatever order built it.
    expected_next = '{\n  "detail": {\n    "a": null,\n    "z": 1\n  },\n  "new": true\n}\n'
    path.write_text(expected_previous, encoding="utf-8")

    observed: dict[str, str] = {}
    real_replace = os.replace

    def fake_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        observed["target_before_replace"] = path.read_text(encoding="utf-8")
        observed["temp_payload"] = Path(src).read_text(encoding="utf-8")
        real_replace(src, dst)

    monkeypatch.setattr("dobby_subagent_mcp.paths.os.replace", fake_replace)

    write_json(path, next_payload)

    assert observed["target_before_replace"] == expected_previous
    assert observed["temp_payload"] == expected_next
    assert path.read_text(encoding="utf-8") == expected_next


def test_a_json_run_artifact_is_formatted_as_write_json_formats_it(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_real_repo(tmp_path))
    payload = {"new": True, "detail": {"z": 1, "a": None}}

    write_run_artifact_json(artifacts, artifacts.result_json, payload)
    write_json(tmp_path / "reference.json", payload)

    expected = '{\n  "detail": {\n    "a": null,\n    "z": 1\n  },\n  "new": true\n}\n'
    assert artifacts.result_json.read_text(encoding="utf-8") == expected
    assert (tmp_path / "reference.json").read_text(encoding="utf-8") == expected


def test_live_ghidra_socket_dir_needs_a_socket_and_survives_an_unreadable_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dobby_subagent_mcp.paths import looks_like_live_ghidra_socket_dir

    runtime = tmp_path / "ghidra-mcp-user"
    runtime.mkdir()
    assert looks_like_live_ghidra_socket_dir(runtime) is False
    (runtime / "ghidra-1.sock").write_text("", encoding="utf-8")
    assert looks_like_live_ghidra_socket_dir(runtime) is True
    assert looks_like_live_ghidra_socket_dir(tmp_path / "missing") is False

    def unreadable(self, pattern):  # type: ignore[no-untyped-def]
        raise PermissionError(13, "denied", str(self))

    monkeypatch.setattr(Path, "glob", unreadable)
    assert looks_like_live_ghidra_socket_dir(runtime) is False
