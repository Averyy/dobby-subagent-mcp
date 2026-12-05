import pytest

from dobby_subagent_mcp.models import RECURSION_GUARD_ENV
from dobby_subagent_mcp.safeguards import (
    RecursionGuardError,
    child_environment,
    ensure_not_recursive,
    is_secret_variable,
    looks_like_dobby_server,
    without_secret_variables,
)


def test_recursion_guard_refuses_nested_dobby_env() -> None:
    with pytest.raises(RecursionGuardError):
        ensure_not_recursive({RECURSION_GUARD_ENV: "1"})


def test_child_environment_sets_guard() -> None:
    env = child_environment({})
    assert env[RECURSION_GUARD_ENV] == "1"


def test_child_environment_copies_and_overrides_env() -> None:
    source = {"PATH": "/bin", "CODEX_HOME": "/parent"}
    env = child_environment(source, overrides={"CODEX_HOME": "/tmp/codex-home"})

    assert env == {
        "PATH": "/bin",
        "CODEX_HOME": "/tmp/codex-home",
        RECURSION_GUARD_ENV: "1",
    }
    assert source == {"PATH": "/bin", "CODEX_HOME": "/parent"}


def test_child_environment_never_falls_back_to_the_server_environment_for_an_empty_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A filter that removed every variable must not restore them all.
    monkeypatch.setenv("DOBBY_PROBE_AMBIENT", "x")

    assert child_environment({}) == {RECURSION_GUARD_ENV: "1"}


@pytest.mark.parametrize(
    "name",
    [
        "OPENAI_API_KEY", "api_key", "MONKEY_BUSINESS", "GITHUB_TOKEN", "my_secret", "DB_PASSWORD",
        "MYSQL_PASSWD", "AWS_CREDENTIALS_FILE", "SESSION_COOKIE", "AWS_REGION", "aws_profile",
        "AZURE_TENANT", "GCP_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS", "google_application_credentials",
        "SSH_AUTH_SOCK", "ssh_auth_sock", "GPG_AGENT_INFO",
    ],
)
def test_secret_looking_variables_are_named_as_such(name: str) -> None:
    assert is_secret_variable(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "PATH", "HOME", "LANG", "TERM", "DOBBY_ACTIVE", "TMPDIR", "XAWS_HOST", "MY_AWS_HOST", "SSH_CONNECTION",
        "GPG_TTY", "GOOGLE_CLOUD_PROJECT", "AZUREX", "GCPX",
    ],
)
def test_ordinary_variables_are_not_secret(name: str) -> None:
    assert is_secret_variable(name) is False


def test_without_secret_variables_keeps_only_ordinary_ones() -> None:
    env = {"PATH": "/bin", "GITHUB_TOKEN": "t", "AWS_REGION": "r", "SSH_AUTH_SOCK": "s", "LANG": "C"}

    assert without_secret_variables(env) == {"PATH": "/bin", "LANG": "C"}


@pytest.mark.asyncio
async def test_runner_refuses_to_run_inside_a_dobby_worker(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard must still stop a real run when the ambient variable is set.

    conftest clears the inherited variable so the suite can run inside a Dobby
    worker, which means nothing else asserts that the runner itself honours it.
    Without this, disabling the guard entirely would keep every test green.
    """
    import subprocess
    from pathlib import Path

    from dobby_subagent_mcp.models import InvocationRequest, ToolName
    from dobby_subagent_mcp.server import create_runner

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)

    monkeypatch.setenv(RECURSION_GUARD_ENV, "1")
    runner = create_runner()

    with pytest.raises(RecursionGuardError):
        await runner.run(
            ToolName.PLAN,
            InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="inspect", repo_root=str(repo_root)),
        )

    # Nothing was launched: no run directory, no artifacts.
    runs_root = Path(repo_root) / ".dobby" / "runs"
    assert not runs_root.exists() or not list(runs_root.iterdir())


@pytest.mark.parametrize(
    ("name", "config", "is_dobby"),
    [
        ("dobby", {"command": "uvx", "args": ["dobby-subagent-mcp"]}, True),
        ("helper", {"command": "/opt/dobby_subagent_mcp/bin/python"}, True),
        ("codex-dobby", {"command": "uv", "args": ["run", "server"]}, True),
        ("remote", {"url": "https://example.test/codex_dobby"}, True),
        ("remote", {"serverUrl": "https://example.test/codex-dobby/mcp"}, True),
        ("odd", {"command": ["dobby-subagent-mcp"]}, True),
        ("fetchaller", {"command": "uvx", "args": ["fetchaller"]}, False),
        ("fetchaller", "not a table", False),
    ],
)
def test_one_detector_recognises_dobby_registrations_for_both_providers(
    name: str, config: object, is_dobby: bool
) -> None:
    """Codex TOML (``url``) and agy JSON (``serverUrl``) registrations share one token list."""
    assert looks_like_dobby_server(name, config) is is_dobby
