"""The Codex private runtime: one root under the shared base, scratch inside it."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import subprocess
import time

import pytest

from conftest import call_unless_blocked, needs_enforced_permissions

from dobby_subagent_mcp import binaries as binaries_module
from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.backends.gemini import worker as gemini_worker_module
from dobby_subagent_mcp.backends.codex import runtime as runtime_module
from dobby_subagent_mcp.errors import RunnerError, UnreadableConfigError
from dobby_subagent_mcp.fsutil import CONFIG_MAX_BYTES
from dobby_subagent_mcp.models import InvocationRequest, RunStatus, ToolName
from dobby_subagent_mcp.paths import create_run_artifacts
from dobby_subagent_mcp.safeguards import child_environment
from dobby_subagent_mcp.server import create_runner


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo.resolve()


def _codex_env(tmp_path: Path) -> dict[str, str]:
    return {"CODEX_HOME": str(tmp_path / "codex-home"), "CLAUDE_CONFIG_DIR": str(tmp_path / "claude")}


def test_codex_runtime_lives_under_the_shared_base_with_its_scratch_inside(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))

    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    try:
        assert context.private_root == paths_module.private_runtime_base() / artifacts.run_dir.name
        assert context.scratch_root == context.private_root / "scratch"
        assert context.env_overrides["TMPDIR"] == str(context.scratch_root / "tmp")
        assert context.env_overrides["UV_CACHE_DIR"] == str(context.scratch_root / "cache" / "uv")
        assert not (artifacts.run_dir / "runtime").exists()
    finally:
        ownership.cleanup_private_runtime(context.private_root)


def test_overlapping_config_references_are_mirrored_into_one_tree(tmp_path: Path) -> None:
    """A config may name a helper script and, elsewhere, the directory above it.

    Mirroring the script first creates part of that directory in the child, so
    the later, wider copy must merge into it rather than refuse to start the run.
    """
    artifacts = create_run_artifacts(_repo(tmp_path))
    codex_home = tmp_path / "codex-home"
    helper = codex_home / "mcp" / "servers" / "ghidra"
    helper.mkdir(parents=True)
    (helper / "bridge.py").write_text("# bridge\n", encoding="utf-8")
    (codex_home / "mcp" / "shared.toml").write_text("shared = true\n", encoding="utf-8")
    (codex_home / "config.toml").write_text(
        f'[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "{helper / "bridge.py"}"]\n'
        f'env = {{ MCP_ROOT = "{codex_home / "mcp"}" }}\n',
        encoding="utf-8",
    )

    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    try:
        mirrored = context.codex_home / "mcp"
        assert (mirrored / "servers" / "ghidra" / "bridge.py").read_text(encoding="utf-8") == "# bridge\n"
        assert (mirrored / "shared.toml").read_text(encoding="utf-8") == "shared = true\n"
    finally:
        ownership.cleanup_private_runtime(context.private_root)


def test_a_refused_runtime_base_is_reported_as_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    monkeypatch.setattr(paths_module, "is_inside_temp", lambda path: True)

    with pytest.raises(RunnerError, match="inside a system temp directory"):
        runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))


def test_a_runner_error_after_the_root_exists_removes_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))

    def refuse(*args, **kwargs):
        raise RunnerError("refused")

    monkeypatch.setattr(runtime_module, "_seed_child_codex_config", refuse)

    with pytest.raises(RunnerError, match="^refused$"):
        runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    assert not (paths_module.private_runtime_base() / artifacts.run_dir.name).exists()


def test_an_os_error_before_the_root_exists_names_the_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))

    def denied(*args, **kwargs):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(runtime_module, "private_runtime_root", denied)

    with pytest.raises(RunnerError) as raised:
        runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    assert str(raised.value) == _cannot_create(runtime_module.private_runtime_base())


def _cannot_create(target: Path) -> str:
    return runtime_module._codex_home_access_message(
        str(target), subject="its private runtime home", verb="cannot create"
    )


def test_an_os_error_after_the_root_exists_names_its_codex_home_and_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    root = paths_module.private_runtime_base() / artifacts.run_dir.name

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(runtime_module, "_child_runtime_environment_overrides", no_space)

    with pytest.raises(RunnerError) as raised:
        runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    # A removal that succeeded adds nothing to the message.
    assert str(raised.value) == _cannot_create(root / "codex-home")
    assert not root.exists()


def test_an_os_error_whose_cleanup_also_fails_reports_both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    root = paths_module.private_runtime_base() / artifacts.run_dir.name
    real_cleanup = runtime_module.cleanup_private_runtime
    attempted: list[Path] = []

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no space")

    def stuck(path: Path) -> str:
        attempted.append(path)
        return f"could not remove {path}"

    monkeypatch.setattr(runtime_module, "_child_runtime_environment_overrides", no_space)
    monkeypatch.setattr(runtime_module, "cleanup_private_runtime", stuck)

    try:
        with pytest.raises(RunnerError) as raised:
            runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    finally:
        real_cleanup(root)
    assert attempted == [root]
    assert str(raised.value) == f"{_cannot_create(root / 'codex-home')}. could not remove {root}"


@pytest.mark.parametrize(
    "unreadable",
    ["executable-file", pytest.param("unlistable-directory", marks=needs_enforced_permissions)],
)
def test_a_parent_codex_home_dobby_cannot_list_is_refused(tmp_path: Path, unreadable: str) -> None:
    """Whether it is not a directory at all, or one without read and search access."""
    artifacts = create_run_artifacts(_repo(tmp_path))
    codex_home = tmp_path / "codex-home"
    if unreadable == "executable-file":
        codex_home.write_text("", encoding="utf-8")
        codex_home.chmod(0o755)
    else:
        codex_home.mkdir()
        codex_home.chmod(0o000)
    try:
        with pytest.raises(RunnerError) as raised:
            runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    finally:
        codex_home.chmod(0o755)

    assert str(raised.value) == runtime_module._codex_home_access_message(
        str(codex_home), subject="the parent Codex home directory", verb="cannot read"
    )
    assert not (paths_module.private_runtime_base() / artifacts.run_dir.name).exists()


def test_a_codex_config_that_is_not_a_regular_file_is_refused_unread(tmp_path: Path) -> None:
    """A FIFO named config.toml would block the read forever; /dev/null stands in
    for any non-regular file that reading would otherwise quietly accept."""
    artifacts = create_run_artifacts(_repo(tmp_path))
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    config = codex_home / "config.toml"
    config.symlink_to(os.devnull)

    with pytest.raises(UnreadableConfigError) as raised:
        runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    assert str(raised.value) == runtime_module._codex_home_access_message(
        str(config), subject="the parent Codex config file", verb="cannot read"
    ) + f" {config} is not a regular file; Dobby did not read it."
    assert not (paths_module.private_runtime_base() / artifacts.run_dir.name).exists()


def test_a_codex_config_fifo_is_refused_without_waiting_for_a_writer(tmp_path: Path) -> None:
    """Preparing the runtime runs on the event loop: a FIFO read would freeze the server."""
    artifacts = create_run_artifacts(_repo(tmp_path))
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    config = codex_home / "config.toml"
    os.mkfifo(config)

    outcome = call_unless_blocked(lambda: runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path)), config)

    assert isinstance(outcome, RunnerError)
    assert str(outcome).endswith(f" {config} is not a regular file; Dobby did not read it.")
    assert not (paths_module.private_runtime_base() / artifacts.run_dir.name).exists()


def test_an_oversized_codex_config_is_refused_unread(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    config = codex_home / "config.toml"
    with config.open("wb") as handle:
        handle.truncate(CONFIG_MAX_BYTES + 1)

    with pytest.raises(RunnerError, match="is larger than 1 MiB; Dobby did not read it"):
        runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    assert not (paths_module.private_runtime_base() / artifacts.run_dir.name).exists()


def test_a_symlinked_codex_config_is_followed_as_a_dotfiles_setup_links_it(tmp_path: Path) -> None:
    """No worker can write the user's own config, so a link to it is the user's choice."""
    artifacts = create_run_artifacts(_repo(tmp_path))
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    dotfiles = tmp_path / "dotfiles" / "codex.toml"
    dotfiles.parent.mkdir()
    dotfiles.write_text('model = "gpt-test"\n', encoding="utf-8")
    (codex_home / "config.toml").symlink_to(dotfiles)

    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    try:
        assert context.home_config_path.read_text(encoding="utf-8") == 'model = "gpt-test"\n'
        assert not context.home_config_path.is_symlink()
    finally:
        ownership.cleanup_private_runtime(context.private_root)


class _Abort(BaseException):
    """Neither an Exception nor a cancellation, as a stray KeyboardInterrupt or SystemExit is."""


@pytest.mark.asyncio
async def test_an_abort_that_is_not_an_exception_survives_a_failed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runtime is still removed and the abort still propagates, unmasked by
    the cleanup problem; the placeholder result records the uncontrolled death."""
    repo = _repo(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    real_cleanup = runner_module.cleanup_scratch_root
    roots: list[Path] = []

    async def abort(*args, **kwargs) -> None:
        raise _Abort()

    def stuck(path: Path, logger=None) -> str:  # type: ignore[no-untyped-def]
        roots.append(path.parent)
        real_cleanup(path, logger)
        return f"could not remove {path}"

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", abort)
    monkeypatch.setattr(runner_module, "cleanup_scratch_root", stuck)
    runner = create_runner()
    spec = runner.prepare(
        ToolName.PLAN, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
    )

    with pytest.raises(_Abort):
        await runner.run_resolved(spec)

    (root,) = roots
    assert not root.exists()
    persisted = json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))
    assert persisted["result_state"] == "placeholder"


@pytest.mark.asyncio
async def test_codex_runs_never_consult_the_gemini_platform_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))

    def not_for_codex() -> None:
        raise RunnerError("gemini platform check ran")

    def stop(*args, **kwargs):
        raise RunnerError("codex runtime reached")

    monkeypatch.setattr(gemini_worker_module, "ensure_gemini_platform", not_for_codex)
    monkeypatch.setattr(codex_worker_module, "_prepare_child_runtime", stop)

    response = await create_runner().run(
        ToolName.PLAN, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
    )

    assert response.status == RunStatus.ERROR
    assert response.summary == "codex runtime reached"


def test_rust_log_keeps_codex_exec_default_filter_and_adds_the_sse_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare ``RUST_LOG=target=trace`` replaces codex exec's default filter
    (``error,opentelemetry_sdk=off,opentelemetry_otlp=off`` in exec/src/lib.rs),
    which silences Codex's own ERROR lines that Dobby's summaries read."""
    # The server's own environment is not the caller's.
    monkeypatch.setenv("RUST_LOG", "ignored")
    artifacts = create_run_artifacts(_repo(tmp_path))
    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    try:
        assert context.env_overrides["RUST_LOG"] == (
            "error,opentelemetry_sdk=off,opentelemetry_otlp=off,codex_api::sse::responses=trace"
        )
    finally:
        ownership.cleanup_private_runtime(context.private_root)


def test_a_caller_rust_log_is_passed_through_unchanged(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    context = runtime_module._prepare_child_runtime(artifacts, env={**_codex_env(tmp_path), "RUST_LOG": "warn"})
    try:
        assert context.env_overrides["RUST_LOG"] == "warn"
    finally:
        ownership.cleanup_private_runtime(context.private_root)


class _VersionProcess:
    def __init__(self, returncode: int, stdout: bytes, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._output = (stdout, stderr)

    async def communicate(self, _payload: bytes | None = None) -> tuple[bytes, bytes]:
        return self._output


def _fake_version_process(monkeypatch: pytest.MonkeyPatch, process: _VersionProcess, calls: list) -> None:
    async def create(argv, cwd, env, deadline, **kwargs):
        calls.append((list(argv), Path(cwd)))
        return process

    monkeypatch.setattr(binaries_module, "_create_process_with_deadline", create)


@pytest.mark.parametrize(
    "text, version",
    [("codex-cli 0.171.0\n", (0, 171, 0)), ("agy 1.5.23", (1, 5, 23)), ("unknown", None)],
)
def test_version_parsing_reads_the_first_semver(text: str, version) -> None:
    assert binaries_module.parse_version(text) == version


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported, accepted",
    [("codex-cli 0.168.9", False), ("codex-cli 0.169.0", True), ("codex-cli 0.171.0", True)],
)
async def test_codex_minimum_version_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: str, accepted: bool
) -> None:
    calls: list = []
    _fake_version_process(monkeypatch, _VersionProcess(0, reported.encode() + b"\n"), calls)

    gate = runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {}, time.monotonic() + 5)
    if accepted:
        await gate
    else:
        with pytest.raises(RunnerError, match=r"^codex-cli 0\.168\.9 is too old; Dobby needs 0\.169\.0 or newer$"):
            await gate
    assert runtime_module.MINIMUM_CODEX_VERSION == (0, 169, 0)
    # Never the repository: only the neutral directory the caller names.
    assert calls == [(["/opt/codex", "--version"], tmp_path)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "returncode, stdout, stderr, fragment",
    [
        (2, b"", b"broken\n", "(exit 2): broken"),
        (0, b"no version here\n", b"", "(exit 0): no version here"),
        (1, b"codex-cli 0.171.0\n", b"", "(exit 1): codex-cli 0.171.0"),
        # The excerpt keeps 200 characters whole and cuts only beyond them.
        (2, b"", b"x" * 200 + b"\n", "(exit 2): " + "x" * 200),
        (2, b"", b"x" * 201 + b"\n", "(exit 2): " + "x" * 200 + "…"),
    ],
)
async def test_codex_version_gate_reports_an_unreadable_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: bytes, stderr: bytes, fragment: str
) -> None:
    _fake_version_process(monkeypatch, _VersionProcess(returncode, stdout, stderr), [])

    with pytest.raises(RunnerError) as caught:
        await runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {}, time.monotonic() + 5)
    assert str(caught.value) == f"Could not read the version of /opt/codex {fragment}"


@pytest.mark.asyncio
async def test_a_missing_codex_binary_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def missing(*args, **kwargs):
        raise FileNotFoundError("nope")

    monkeypatch.setattr(binaries_module, "_create_process_with_deadline", missing)

    with pytest.raises(RunnerError, match=r"^Codex executable not found: /opt/codex$"):
        await runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {}, time.monotonic() + 5)


@pytest.mark.asyncio
async def test_codex_runs_gate_the_cli_version_from_the_private_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Codex run, not only multi-agent review, checks the CLI version first,
    and a too-old CLI is a preflight error rather than a sandbox violation."""
    repo = _repo(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    calls: list = []
    _fake_version_process(monkeypatch, _VersionProcess(0, b"codex-cli 0.164.0\n"), calls)
    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", runtime_module.ensure_codex_ready)

    response = await create_runner().run(
        ToolName.PLAN, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
    )

    assert response.status == RunStatus.ERROR
    assert response.summary == "codex-cli 0.164.0 is too old; Dobby needs 0.169.0 or newer"
    assert response.sandbox_violations == []
    ((argv, cwd),) = calls
    assert argv[1:] == ["--version"]
    assert cwd.name == "scratch"
    assert cwd.parent.parent == paths_module.private_runtime_base()


def _keyring_home(tmp_path: Path, config: str | None, *, auth_file: bool) -> tuple[Path, Path]:
    codex_home = tmp_path / "private-codex-home"
    codex_home.mkdir()
    config_path = codex_home / "config.toml"
    if config is not None:
        config_path.write_text(config, encoding="utf-8")
    if auth_file:
        (codex_home / "auth.json").write_text("{}", encoding="utf-8")
    return config_path, codex_home


@pytest.mark.parametrize(
    "config, auth_file, keyring",
    [
        ('cli_auth_credentials_store = "keyring"\n', True, True),
        ('cli_auth_credentials_store = "keyring"\n', False, True),
        # auto reads the keyring first and falls back to auth.json, which a
        # successful keyring save deletes: no auth.json means the keyring.
        ('cli_auth_credentials_store = "auto"\n', False, True),
        ('cli_auth_credentials_store = "auto"\n', True, False),
        ('cli_auth_credentials_store = "file"\n', False, False),
        ("", False, False),
        (None, False, False),
        ("not [valid toml", False, False),
        ("cli_auth_credentials_store = 3\n", False, False),
    ],
)
def test_keyring_credentials_are_detected_from_the_codex_config(
    tmp_path: Path, config: str | None, auth_file: bool, keyring: bool
) -> None:
    config_path, codex_home = _keyring_home(tmp_path, config, auth_file=auth_file)

    issue = runtime_module.codex_keyring_auth_issue(config_path, codex_home, {})

    if keyring:
        assert issue is not None
        assert "file-based credentials" in issue
        assert 'cli_auth_credentials_store = "file"' in issue
    else:
        assert issue is None


@pytest.mark.parametrize("api_key, exempt", [("sk-test", True), ("", False)])
def test_an_api_key_in_the_environment_needs_no_keyring(tmp_path: Path, api_key: str, exempt: bool) -> None:
    config_path, codex_home = _keyring_home(tmp_path, 'cli_auth_credentials_store = "keyring"\n', auth_file=False)

    issue = runtime_module.codex_keyring_auth_issue(config_path, codex_home, {"CODEX_API_KEY": api_key})

    assert (issue is None) is exempt


@pytest.mark.asyncio
async def test_keyring_credentials_fail_codex_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text('cli_auth_credentials_store = "keyring"\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    response = await create_runner().run(
        ToolName.PLAN, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
    )

    assert response.status == RunStatus.ERROR
    assert "file-based credentials" in response.summary
    assert response.sandbox_violations == []


def test_child_environment_defaults_to_the_server_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOBBY_PROBE_AMBIENT", "x")

    assert child_environment()["DOBBY_PROBE_AMBIENT"] == "x"


@pytest.mark.asyncio
async def test_codex_command_is_told_where_the_scratch_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    seen: dict[str, object] = {}

    def capture(*args, **kwargs):
        seen.update(kwargs)
        raise RunnerError("stop before launching codex")

    monkeypatch.setattr(codex_worker_module, "build_codex_command", capture)

    with pytest.raises(RunnerError, match="stop before launching codex"):
        await create_runner().run(
            ToolName.BUILD, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
        )

    scratch = Path(str(seen["scratch_root"]))
    assert scratch.name == "scratch"
    assert scratch.parent.parent == paths_module.private_runtime_base()
    assert not scratch.parent.exists()


@pytest.mark.parametrize("bridge_present", [True, False])
def test_the_ghidra_helper_root_is_the_mounted_root_holding_the_bridge(tmp_path: Path, bridge_present: bool) -> None:
    helper = tmp_path / "ghidra-mcp"
    helper.mkdir()
    if bridge_present:
        (helper / "bridge_mcp_ghidra.py").write_text("", encoding="utf-8")
    (tmp_path / "decoy").mkdir()
    (tmp_path / "decoy" / "bridge_mcp_ghidra.py").mkdir()

    found = paths_module.ghidra_helper_root([tmp_path / "repo", tmp_path / "decoy", helper])

    assert found == (helper if bridge_present else None)


@pytest.mark.asyncio
async def test_codex_reverse_engineer_prompt_offers_the_mounted_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    helper = tmp_path / "ghidra-mcp"
    helper.mkdir()
    (helper / "bridge_mcp_ghidra.py").write_text("", encoding="utf-8")
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        f'[mcp_servers.ghidra]\ncommand = "uv"\nargs = ["run", "{helper / "bridge_mcp_ghidra.py"}"]\n', encoding="utf-8"
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    seen: dict[str, str] = {}

    def capture(spec, runtime, rendered, prompt_text):
        seen["prompt"] = prompt_text
        raise RunnerError("stop before launching codex")

    monkeypatch.setattr(codex_worker_module.CodexWorker, "launch", lambda self, *args: capture(*args))

    with pytest.raises(RunnerError, match="stop before launching codex"):
        await create_runner().run(
            ToolName.REVERSE_ENGINEER,
            InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo)),
        )

    assert f"prefer the mounted helper `{helper.resolve() / 'bridge_mcp_ghidra.py'}` as a fallback" in seen["prompt"]
    assert "`mcp__ghidra__list_instances`" in seen["prompt"]
