"""The Codex private runtime: one root under the shared base, scratch inside it."""

from __future__ import annotations

import errno
from pathlib import Path
import subprocess
import time

import pytest


from dobby_subagent_mcp import binaries as binaries_module
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.backends.codex import runtime as runtime_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.paths import create_run_artifacts


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo.resolve()


def _codex_env(tmp_path: Path) -> dict[str, str]:
    return {"CODEX_HOME": str(tmp_path / "codex-home"), "CLAUDE_CONFIG_DIR": str(tmp_path / "claude")}


def _cannot_create(target: Path) -> str:
    return runtime_module._codex_home_access_message(
        str(target), subject="its private runtime home", verb="cannot create"
    )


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


class _VersionProcess:
    def __init__(self, returncode: int, stdout: bytes, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._output = (stdout, stderr)

    async def communicate(self, _payload: bytes | None = None) -> tuple[bytes, bytes]:
        return self._output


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
