"""The Codex private runtime: one root under the shared base, scratch inside it."""

from __future__ import annotations

import asyncio
import errno
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib
from types import SimpleNamespace

import pytest

from conftest import call_unless_blocked, needs_enforced_permissions

from dobby_subagent_mcp import binaries as binaries_module
from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import process as process_module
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
    (``error,codex_mcp_startup=warn,opentelemetry_sdk=off,opentelemetry_otlp=off``
    in 0.174's exec/src/lib.rs), which silences Codex's own ERROR lines that
    Dobby's summaries read. The codex_mcp_startup target does not exist before
    0.174, where that directive matches nothing. Any RUST_LOG also drops the
    McpWorkerFilter codex exec adds to its default, whose rmcp transport-worker
    failures can quote an MCP server's URL with its credentials, so that target
    is turned off."""
    # The server's own environment is not the caller's.
    monkeypatch.setenv("RUST_LOG", "ignored")
    artifacts = create_run_artifacts(_repo(tmp_path))
    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    try:
        assert context.env_overrides["RUST_LOG"] == (
            "error,codex_mcp_startup=warn,opentelemetry_sdk=off,opentelemetry_otlp=off,"
            "rmcp::transport::worker=off,codex_api::sse::responses=trace"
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
    """Answer the version probe, and any sign-in probe, with ``process``."""
    async def create(argv, cwd, env, deadline, **kwargs):
        calls.append((list(argv), Path(cwd)))
        return process

    monkeypatch.setattr(binaries_module, "_create_process_with_deadline", create)
    monkeypatch.setattr(runtime_module, "_create_process_with_deadline", create)


@pytest.mark.parametrize(
    "text, version",
    [("codex-cli 0.171.0\n", (0, 171, 0)), ("agy 1.5.23", (1, 5, 23)), ("unknown", None)],
)
def test_version_parsing_reads_the_first_semver(text: str, version) -> None:
    assert binaries_module.parse_version(text) == version


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported, accepted",
    [("codex-cli 0.169.9", False), ("codex-cli 0.170.0", True), ("codex-cli 0.174.0", True)],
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
        with pytest.raises(RunnerError, match=r"^codex-cli 0\.169\.9 is too old; Dobby needs 0\.170\.0 or newer$"):
            await gate
    assert runtime_module.MINIMUM_CODEX_VERSION == (0, 170, 0)
    # Never the repository: only the neutral directory the caller names. The
    # sign-in check follows only a CLI new enough to run.
    expected = [(["/opt/codex", "--version"], tmp_path)]
    if accepted:
        expected.append((["/opt/codex", "login", "status"], tmp_path))
    assert calls == expected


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
    assert response.summary == "codex-cli 0.164.0 is too old; Dobby needs 0.170.0 or newer"
    assert response.sandbox_violations == []
    ((argv, cwd),) = calls
    assert argv[1:] == ["--version"]
    assert cwd.name == "scratch"
    assert cwd.parent.parent == paths_module.private_runtime_base()


class _SignInProbes:
    """Fake ``codex --version`` and ``codex login status`` processes, recording each call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, status: _VersionProcess | Exception) -> None:
        self.calls: list[tuple[list[str], Path, dict[str, str]]] = []
        self._status = status

        async def create(argv, cwd, env, deadline, **kwargs):
            self.calls.append((list(argv), Path(cwd), dict(env)))
            if argv[1:] == ["--version"]:
                return _VersionProcess(0, b"codex-cli 0.171.0\n")
            if isinstance(self._status, Exception):
                raise self._status
            return self._status

        monkeypatch.setattr(binaries_module, "_create_process_with_deadline", create)
        monkeypatch.setattr(runtime_module, "_create_process_with_deadline", create)

    @property
    def sign_in_calls(self) -> list[tuple[list[str], Path, dict[str, str]]]:
        return [call for call in self.calls if call[0][1:] == ["login", "status"]]


@pytest.mark.asyncio
async def test_a_signed_in_codex_passes_the_sign_in_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    probes = _SignInProbes(monkeypatch, _VersionProcess(0, b"", b"Logged in using ChatGPT\n"))
    env = {"CODEX_HOME": str(tmp_path / "private-home")}

    await runtime_module.ensure_codex_ready("/opt/codex", tmp_path, env, time.monotonic() + 5)

    # From the caller's neutral directory, with the child's environment, so
    # the probe reads the private CODEX_HOME the run will use.
    assert probes.sign_in_calls == [(["/opt/codex", "login", "status"], tmp_path, env)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout, stderr, reported",
    [
        (b"", b"Not logged in\n", "Not logged in"),
        (b"Not logged in\n", b"", "Not logged in"),
        (b"", b"", "exit 1"),
        (b"", b"Error loading configuration: bad\n", "Error loading configuration: bad"),
    ],
)
async def test_a_codex_that_cannot_sign_in_fails_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: bytes, stderr: bytes, reported: str
) -> None:
    """``codex login status`` exits 1 when the private CODEX_HOME has no
    credentials Codex can load: a keyring, auto or ephemeral store set by any
    config layer, a requirements file or a managed profile, or no sign-in."""
    _SignInProbes(monkeypatch, _VersionProcess(1, stdout, stderr))

    with pytest.raises(RunnerError) as raised:
        await runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {}, time.monotonic() + 5)

    message = str(raised.value)
    assert message.startswith(
        f"Codex cannot sign in from Dobby's private per-run CODEX_HOME (`codex login status`: {reported}). "
    )
    for fragment in (
        "keyring",
        '"ephemeral"',
        "/etc/codex/requirements.toml",
        "managed profile",
        'set cli_auth_credentials_store = "file" and run `codex login` again',
        "CODEX_API_KEY",
    ):
        assert fragment in message


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key, checked", [("sk-test", False), ("", True)])
async def test_an_api_key_in_the_environment_skips_the_sign_in_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_key: str, checked: bool
) -> None:
    """`login status` ignores CODEX_API_KEY, which authenticates `codex exec` by itself."""
    probes = _SignInProbes(monkeypatch, _VersionProcess(1, b"", b"Not logged in\n"))
    gate = runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {"CODEX_API_KEY": api_key}, time.monotonic() + 5)

    if checked:
        with pytest.raises(RunnerError):
            await gate
    else:
        await gate
    assert bool(probes.sign_in_calls) is checked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, checked",
    [
        (None, True),
        ("", True),
        ("not [valid toml", True),
        ('model_provider = "openai"\n', True),
        ("model_provider = 3\n", True),
        ('model_provider = "ollama"\n', False),
        ('model_provider = "amazon-bedrock"\n', False),
        ('model_provider = "corp"\n[model_providers.corp]\nrequires_openai_auth = true\n', True),
        ('model_provider = "corp"\n[model_providers.corp]\nrequires_openai_auth = false\n', False),
        ('model_provider = "corp"\n[model_providers.corp]\n', False),
        ('model_provider = "corp"\nmodel_providers = 3\n', False),
        # The active legacy profile's provider wins over the top-level one.
        ('model_provider = "ollama"\nprofile = "work"\n[profiles.work]\nmodel_provider = "openai"\n', True),
        ('profile = "local"\n[profiles.local]\nmodel_provider = "ollama"\n', False),
        ('profile = "local"\n[profiles.other]\nmodel_provider = "ollama"\n', True),
        ('model_provider = "ollama"\nprofile = "work"\n[profiles.work]\nmodel = "x"\n', False),
        ('profile = "local"\nprofiles = 3\n', True),
        # A profile that is no name selects none, and never raises: a list
        # or table is unhashable, so looking it up used to raise TypeError.
        ('model_provider = "ollama"\nprofile = ["work"]\n[profiles.work]\nmodel_provider = "openai"\n', False),
        ('profile = {name = "work"}\n[profiles.work]\nmodel_provider = "ollama"\n', True),
        ('model_provider = "ollama"\nprofile = 3\n[profiles.work]\nmodel_provider = "openai"\n', False),
    ],
)
async def test_only_a_provider_that_uses_codex_sign_in_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str | None, checked: bool
) -> None:
    """Bedrock, GCP, Ollama, LM Studio and a custom provider without
    requires_openai_auth run without Codex's own sign-in."""
    probes = _SignInProbes(monkeypatch, _VersionProcess(0, b"", b"Logged in using ChatGPT\n"))
    config_path = tmp_path / "config.toml"
    if config is not None:
        config_path.write_text(config, encoding="utf-8")

    await runtime_module.ensure_codex_ready(
        "/opt/codex", tmp_path, {}, time.monotonic() + 5, home_config_path=config_path
    )

    assert bool(probes.sign_in_calls) is checked


@pytest.mark.asyncio
async def test_a_codex_binary_that_vanishes_before_the_sign_in_check_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SignInProbes(monkeypatch, FileNotFoundError("gone"))

    with pytest.raises(RunnerError, match=r"^Codex executable not found: /opt/codex$"):
        await runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {}, time.monotonic() + 5)


@pytest.mark.asyncio
async def test_a_sign_in_check_that_outlives_the_deadline_is_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Hung(_VersionProcess):
        async def communicate(self, _payload: bytes | None = None) -> tuple[bytes, bytes]:
            await asyncio.sleep(60)
            return b"", b""

    hung = _Hung(0, b"")
    _SignInProbes(monkeypatch, hung)
    stopped: list[object] = []

    async def terminate(process, **kwargs) -> None:
        stopped.append(process)

    monkeypatch.setattr(process_module, "_shielded_terminate_process", terminate)

    with pytest.raises(asyncio.TimeoutError):
        await runtime_module.ensure_codex_ready("/opt/codex", tmp_path, {}, time.monotonic() + 2)
    assert stopped == [hung]


@pytest.mark.asyncio
async def test_a_codex_that_cannot_sign_in_fails_the_run_before_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preflight error, not a sandbox violation, and probed with the private
    CODEX_HOME from the private scratch directory."""
    repo = _repo(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text('cli_auth_credentials_store = "keyring"\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    probes = _SignInProbes(monkeypatch, _VersionProcess(1, b"", b"Not logged in\n"))
    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", runtime_module.ensure_codex_ready)

    async def never_snapshot(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("the baseline snapshot ran")

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", never_snapshot)

    response = await create_runner().run(
        ToolName.PLAN, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
    )

    assert response.status == RunStatus.ERROR
    assert response.summary.startswith(
        "Codex cannot sign in from Dobby's private per-run CODEX_HOME (`codex login status`: Not logged in). "
    )
    assert response.sandbox_violations == []
    ((argv, cwd, env),) = probes.sign_in_calls
    assert argv[1:] == ["login", "status"]
    assert cwd.name == "scratch"
    assert cwd.parent.parent == paths_module.private_runtime_base()
    assert env["CODEX_HOME"] == str(cwd.parent / "codex-home")


# What `codex mcp list --json` printed on codex-cli 0.171.0 for a CODEX_HOME
# defining these three servers, with `webby` turned off by `-c` (0.174.0 adds
# `http_headers_helper_env_vars` to an HTTP transport and is otherwise the same).
_MCP_LISTING = b"""[
  {
    "name": "extra.one",
    "enabled": true,
    "disabled_reason": null,
    "transport": {"type": "stdio", "command": "extra-bin", "args": ["--x"], "env": null, "env_vars": [], "cwd": null},
    "startup_timeout_sec": null,
    "tool_timeout_sec": null,
    "auth_status": "unsupported"
  },
  {
    "name": "fetchaller",
    "enabled": true,
    "disabled_reason": null,
    "transport": {"type": "stdio", "command": "fetchaller-bin", "args": [], "env": null, "env_vars": [], "cwd": null},
    "startup_timeout_sec": null,
    "tool_timeout_sec": null,
    "auth_status": "unsupported"
  },
  {
    "name": "webby",
    "enabled": false,
    "disabled_reason": null,
    "transport": {
      "type": "streamable_http",
      "url": "http://127.0.0.1:9/mcp",
      "bearer_token_env_var": null,
      "http_headers": null,
      "env_http_headers": null,
      "http_headers_helper": null
    },
    "startup_timeout_sec": null,
    "tool_timeout_sec": null,
    "auth_status": "unsupported"
  }
]
"""


def _fake_listing(monkeypatch: pytest.MonkeyPatch, listing: _VersionProcess | Exception) -> list:
    """Answer ``codex mcp list`` with ``listing``, recording each call."""
    calls: list[tuple[list[str], Path, dict[str, str]]] = []

    async def create(argv, cwd, env, deadline, **kwargs):
        calls.append((list(argv), Path(cwd), dict(env)))
        if isinstance(listing, Exception):
            raise listing
        return listing

    monkeypatch.setattr(runtime_module, "_create_process_with_deadline", create)
    return calls


@pytest.mark.asyncio
async def test_the_mcp_listing_names_every_server_with_its_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_listing(monkeypatch, _VersionProcess(0, _MCP_LISTING, b"WARN something on stderr\n"))
    env = {"CODEX_HOME": str(tmp_path / "private-home")}
    overrides = ['mcp_servers={"webby"={enabled=false,url="http://127.0.0.1:9/mcp"}}', "features.apps=false"]

    listed = await runtime_module.list_codex_mcp_servers("/opt/codex", tmp_path, env, time.monotonic() + 5, overrides)

    assert list(listed) == ["extra.one", "fetchaller", "webby"]
    assert listed["extra.one"]["command"] == "extra-bin"
    assert listed["extra.one"]["args"] == ["--x"]
    assert listed["webby"]["url"] == "http://127.0.0.1:9/mcp"
    # Every override as its own `-c`, ahead of the subcommand; from the
    # caller's neutral directory, with the child's environment.
    assert calls == [
        (["/opt/codex", "-c", overrides[0], "-c", overrides[1], "mcp", "list", "--json"], tmp_path, env)
    ]


@pytest.mark.asyncio
async def test_a_listed_server_without_a_readable_transport_is_still_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing = b'[{"name": "odd", "transport": "stdio"}, {"name": "bare"}, {"name": "x", "transport": {"url": "u"}}]'
    _fake_listing(monkeypatch, _VersionProcess(0, listing))

    listed = await runtime_module.list_codex_mcp_servers("/opt/codex", tmp_path, {}, time.monotonic() + 5, [])

    assert listed == {"odd": {}, "bare": {}, "x": {"url": "u"}}


@pytest.mark.asyncio
async def test_an_empty_mcp_listing_is_no_servers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_listing(monkeypatch, _VersionProcess(0, b"[]\n"))

    assert await runtime_module.list_codex_mcp_servers("/opt/codex", tmp_path, {}, time.monotonic() + 5, []) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "returncode, stdout, stderr, reported",
    [
        (1, b"", b"Error: failed to load configuration\n", "exit 1: Error: failed to load configuration"),
        # A listing that succeeds only on stdout still fails on its exit status.
        (1, b"[]\n", b"", "exit 1: []"),
        (2, b"", b"", "exit 2: no output"),
        (0, b"No MCP servers configured yet.\n", b"", "exit 0: No MCP servers configured yet."),
        (0, b'{"name": "x"}', b"", 'exit 0: {"name": "x"}'),
        (0, b"[3]", b"", "exit 0: [3]"),
        (0, b'[{"enabled": true}]', b"", 'exit 0: [{"enabled": true}]'),
        (0, b'[{"name": 3}]', b"", 'exit 0: [{"name": 3}]'),
        (0, b'[{"name": "ok"}, {"name": null}]', b"", 'exit 0: [{"name": "ok"}, {"name": null}]'),
    ],
)
async def test_an_mcp_listing_that_fails_or_cannot_be_read_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: bytes, stderr: bytes, reported: str
) -> None:
    """Launching anyway would leave a server Dobby cannot see running outside the sandbox."""
    _fake_listing(monkeypatch, _VersionProcess(returncode, stdout, stderr))

    with pytest.raises(RunnerError) as raised:
        await runtime_module.list_codex_mcp_servers("/opt/codex", tmp_path, {}, time.monotonic() + 5, [])

    assert str(raised.value) == (
        f"Dobby could not list the MCP servers Codex would start (`codex mcp list --json`, {reported}), so it "
        "did not start Codex: a server it cannot see would run outside the sandbox."
    )


@pytest.mark.asyncio
async def test_a_codex_binary_that_vanishes_before_the_mcp_listing_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_listing(monkeypatch, FileNotFoundError("gone"))

    with pytest.raises(RunnerError, match=r"^Codex executable not found: /opt/codex$"):
        await runtime_module.list_codex_mcp_servers("/opt/codex", tmp_path, {}, time.monotonic() + 5, [])


@pytest.mark.asyncio
async def test_an_mcp_listing_that_outlives_the_deadline_is_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Hung(_VersionProcess):
        async def communicate(self, _payload: bytes | None = None) -> tuple[bytes, bytes]:
            await asyncio.sleep(60)
            return b"", b""

    hung = _Hung(0, b"")
    _fake_listing(monkeypatch, hung)
    stopped: list[object] = []

    async def terminate(process, **kwargs) -> None:
        stopped.append(process)

    monkeypatch.setattr(process_module, "_shielded_terminate_process", terminate)

    with pytest.raises(asyncio.TimeoutError):
        await runtime_module.list_codex_mcp_servers("/opt/codex", tmp_path, {}, time.monotonic() + 2, [])
    assert stopped == [hung]


def _stop_at_launch(monkeypatch: pytest.MonkeyPatch, seen: dict[str, object]) -> None:
    """Build the real command, record its argv, and stop before anything starts."""
    real = codex_worker_module.build_codex_command

    def capture(*args, **kwargs):
        seen["argv"] = real(*args, **kwargs).argv
        raise RunnerError("stop before launching codex")

    monkeypatch.setattr(codex_worker_module, "build_codex_command", capture)


def _disabled_table(argv: list[str]) -> dict:
    (table,) = [value for value in argv if value.startswith("mcp_servers=")]
    return tomllib.loads(table)["mcp_servers"]


@pytest.mark.asyncio
async def test_a_server_only_codex_lists_is_turned_off_at_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A server from /etc/codex/config.toml or a managed profile is in no file Dobby reads, only in the listing."""
    repo = _repo(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text('[mcp_servers.helper]\ncommand = "helper-bin"\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    listing = json.dumps(
        [
            {"name": "helper", "enabled": False, "transport": {"type": "stdio", "command": "helper-bin"}},
            {"name": "system.only", "enabled": True, "transport": {"type": "stdio", "command": "sys-bin"}},
            {"name": "fetchaller", "enabled": True, "transport": {"type": "stdio", "command": "fetchaller-bin"}},
        ]
    ).encode()
    calls = _fake_listing(monkeypatch, _VersionProcess(0, listing))
    monkeypatch.setattr(codex_worker_module, "list_codex_mcp_servers", runtime_module.list_codex_mcp_servers)
    seen: dict[str, object] = {}
    _stop_at_launch(monkeypatch, seen)

    with pytest.raises(RunnerError, match="stop before launching codex"):
        await create_runner().run(
            ToolName.PLAN, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
        )

    # Listed with the overrides the run itself gets, from the private scratch,
    # against the private CODEX_HOME.
    ((argv, cwd, env),) = calls
    assert argv == [
        argv[0],
        "-c", 'mcp_servers={"helper"={enabled=false,command="helper-bin"}}',
        "-c", "features.apps=false",
        "-c", "features.plugins=false",
        "mcp", "list", "--json",
    ]
    assert cwd.name == "scratch"
    assert env["CODEX_HOME"] == str(cwd.parent / "codex-home")
    # The allowlisted server stays on; the rest are off.
    assert _disabled_table(seen["argv"]) == {
        "helper": {"enabled": False, "command": "helper-bin"},
        "system.only": {"enabled": False, "command": "sys-bin"},
    }


@pytest.mark.asyncio
async def test_a_failed_mcp_listing_fails_the_run_before_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preflight error, not a sandbox violation, and nothing is launched."""
    repo = _repo(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    _fake_listing(monkeypatch, _VersionProcess(1, b"", b"Error: failed to load configuration\n"))
    monkeypatch.setattr(codex_worker_module, "list_codex_mcp_servers", runtime_module.list_codex_mcp_servers)

    async def never_snapshot(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("the baseline snapshot ran")

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", never_snapshot)

    response = await create_runner().run(
        ToolName.REVIEW, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
    )

    assert response.status == RunStatus.ERROR
    assert response.summary.startswith("Dobby could not list the MCP servers Codex would start")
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


@pytest.mark.asyncio
async def test_codex_reads_the_output_schema_from_the_private_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not the repository's record of it, which a concurrent mutating worker in
    the same repository could rewrite between Dobby writing it and Codex
    reading it."""
    repo = _repo(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    packaged = Path(codex_worker_module.__file__).resolve().parents[2] / "assets" / "schemas" / "worker-output.schema.json"
    seen: dict[str, object] = {}

    def capture(spec, binary, output_schema_path, *args, **kwargs):
        seen["path"] = output_schema_path
        seen["text"] = output_schema_path.read_text(encoding="utf-8")
        seen["mode"] = output_schema_path.stat().st_mode & 0o777
        seen["record"] = spec.artifacts.output_schema_json.read_text(encoding="utf-8")
        raise RunnerError("stop before launching codex")

    monkeypatch.setattr(codex_worker_module, "build_codex_command", capture)

    with pytest.raises(RunnerError, match="stop before launching codex"):
        await create_runner().run(
            ToolName.BUILD, InvocationRequest(provider="codex", model="test-model", prompt="p", repo_root=str(repo))
        )

    path = Path(str(seen["path"]))
    assert path.parent.parent == paths_module.private_runtime_base()
    assert path.name == "output-schema.json"
    assert seen["text"] == seen["record"] == packaged.read_text(encoding="utf-8")
    assert seen["mode"] == 0o600
    assert not path.exists()


def test_a_codex_worker_takes_the_schema_it_is_given(tmp_path: Path) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text('{"type": "object"}', encoding="utf-8")
    artifacts = create_run_artifacts(_repo(tmp_path))
    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    worker = codex_worker_module.CodexWorker("/opt/codex", tmp_path, schema)
    seen: list[Path] = []

    def capture(spec, binary, output_schema_path, *args, **kwargs):
        seen.append(output_schema_path)
        raise RunnerError("stop")

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(codex_worker_module, "build_codex_command", capture)
            with pytest.raises(RunnerError, match="stop"):
                worker.launch(
                    SimpleNamespace(follow_up=None), context, SimpleNamespace(review_subagent_assignments={}), "prompt"
                )  # type: ignore[arg-type]
        assert seen == [context.private_root / "output-schema.json"]
        assert seen[0].read_text(encoding="utf-8") == '{"type": "object"}'
    finally:
        ownership.cleanup_private_runtime(context.private_root)


def test_a_private_schema_that_cannot_be_written_is_a_setup_error(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    context = runtime_module._prepare_child_runtime(artifacts, env=_codex_env(tmp_path))
    worker = codex_worker_module.CodexWorker("/opt/codex", tmp_path, tmp_path / "missing-schema.json")

    try:
        with pytest.raises(RunnerError, match=r"^Could not prepare the private copy of the output schema at "):
            worker.launch(object(), context, object(), "prompt")  # type: ignore[arg-type]
    finally:
        ownership.cleanup_private_runtime(context.private_root)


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
