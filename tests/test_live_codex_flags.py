from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from dobby_subagent_mcp.backends.codex.command import build_codex_command
from dobby_subagent_mcp.models import InvocationRequest, ToolName
from dobby_subagent_mcp.server import create_runner


# danger is only exposed on the mutating tools, so only those combinations
# exist to test; generating the impossible ones just to skip them would leave
# skips in the CI live lane, where any skip of a live test is a failure.
_DANGER_TOOLS = (ToolName.BUILD, ToolName.REVERSE_ENGINEER)
_FLAG_CASES = [(tool, False) for tool in ToolName] + [
    (tool, True) for tool in _DANGER_TOOLS
]


def _accepted_flags(codex_binary: str) -> set[str]:
    """Every long/short option `codex exec` advertises in its help output."""
    help_text = subprocess.run(
        [codex_binary, "exec", "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    return set(re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*|-[a-zA-Z])(?![\w-])", help_text))


@pytest.mark.live
@pytest.mark.parametrize(("tool", "danger"), _FLAG_CASES)
def test_generated_flags_are_accepted_by_the_installed_codex(
    codex_binary: str, tool: ToolName, danger: bool, tmp_path: Path
) -> None:
    """Every flag Dobby emits must exist in the installed codex CLI.

    Dobby passed `--full-auto` for years after codex-cli removed it, so every
    mutating run died instantly with "unexpected argument" while the unit tests
    happily asserted the flag was present. Unit tests cannot catch that; only
    the real CLI can say what it accepts.
    """
    # A throwaway repository: preparing a run creates .dobby/runs/<id>, which
    # must never accumulate in the real checkout.
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True, timeout=60)
    repo_root = repo_root.resolve()
    runner = create_runner()
    spec = runner.prepare(
        tool,
        InvocationRequest(provider="codex", model="gpt-6.1-sol",
            prompt="flag surface check",
            repo_root=str(repo_root),
            danger=danger,
        ),
    )
    command = build_codex_command(
        spec,
        codex_binary,
        spec.artifacts.output_schema_json,
        runner.review_agents_root,
    )

    accepted = _accepted_flags(codex_binary)
    emitted = {
        argument
        for argument in command.argv
        if argument.startswith("-") and argument != "-"
    }
    unknown = sorted(argument for argument in emitted if argument not in accepted)

    assert not unknown, (
        f"{tool.value} (danger={danger}) emits flags the installed codex "
        f"does not accept: {unknown}"
    )


# The root session of the sanitized codex-cli 0.171 review capture.
_FIXTURE_SESSIONS = Path(__file__).resolve().parent / "fixtures" / "codex-0.171-v2-review" / "sessions"
_FIXTURE_SESSION = "01a23fbb-30f2-7521-92ee-7886ceb2d80f"
# What `codex exec` itself parses, so it must come before the `fork` subcommand.
_EXEC_LEVEL_FLAGS = {"-C", "--color", "-s", "--add-dir"}


def _fork_flags(codex_binary: str) -> set[str]:
    help_text = subprocess.run(
        [codex_binary, "exec", "fork", "--help"], capture_output=True, text=True, check=True, timeout=60
    ).stdout
    return set(re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*|-[a-zA-Z])(?![\w-])", help_text))


@pytest.mark.live
@pytest.mark.parametrize("tool", list(ToolName))
def test_follow_up_flags_are_accepted_by_the_installed_codex(codex_binary: str, tool: ToolName, tmp_path: Path) -> None:
    """A follow-up's command ends `fork <session> -`; every flag must parse where Dobby puts it."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True, timeout=60)
    runner = create_runner()
    spec = runner.prepare(
        tool, InvocationRequest(provider="codex", model="gpt-6.1-sol", prompt="flag check", repo_root=str(repo_root.resolve()))
    )
    command = build_codex_command(
        spec, codex_binary, spec.artifacts.output_schema_json, runner.review_agents_root,
        scratch_root=tmp_path / "scratch", fork_session_id=_FIXTURE_SESSION,
    )

    fork = command.argv.index("fork")
    assert command.argv[fork:] == ["fork", _FIXTURE_SESSION, "-"]
    before = {argument for argument in command.argv[:fork] if argument.startswith("-") and argument != "-"}
    exec_flags, fork_flags = _accepted_flags(codex_binary), _fork_flags(codex_binary)
    # Exec-level flags are only exec's; every other one is global, so `fork` accepts it too.
    assert sorted(flag for flag in before if flag not in exec_flags) == []
    assert sorted(flag for flag in before - _EXEC_LEVEL_FLAGS if flag not in fork_flags) == []


@pytest.mark.live
def test_exec_level_options_parse_before_the_fork_subcommand(codex_binary: str, tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True, timeout=60)

    parsed = subprocess.run(
        [codex_binary, "exec", "-C", str(repo_root), "--color", "never", "-s", "read-only", "fork", "--help"],
        capture_output=True, text=True, timeout=60,
    )

    assert parsed.returncode == 0, parsed.stderr


@pytest.mark.live
def test_fork_finds_a_kept_rollout_in_a_fresh_codex_home(codex_binary: str, tmp_path: Path) -> None:
    """What a follow-up's CODEX_HOME holds, the kept rollout and nothing else, is enough for `fork` to find it.

    No credentials and a model provider at a closed local port: the fork
    must get past finding the session (`Session not found` otherwise) and
    start its new thread, then fail on the unreachable provider, spending no
    quota.
    """
    home = tmp_path / "codex-home"
    shutil.copytree(_FIXTURE_SESSIONS, home / "sessions")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True, timeout=60)
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(marker in key for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))
    }
    env.update(CODEX_HOME=str(home), HOME=str(tmp_path / "home"))
    provider = (
        'model_providers.unreachable={name="unreachable",base_url="http://127.0.0.1:9/v1",'
        'wire_api="responses",request_max_retries=0,stream_max_retries=0}'
    )

    forked = subprocess.run(
        [codex_binary, "exec", "-C", str(repo_root), "--color", "never", "-s", "read-only", "--json",
         "--skip-git-repo-check", "-c", provider, "-c", 'model_provider="unreachable"',
         "fork", _FIXTURE_SESSION, "-"],
        input="say hello", capture_output=True, text=True, timeout=180, env=env,
    )

    output = forked.stdout + forked.stderr
    assert "Session not found" not in output, output
    started = [
        event["thread_id"]
        for event in map(_json_or_none, forked.stdout.splitlines())
        if isinstance(event, dict) and event.get("type") == "thread.started"
    ]
    assert started and started[0] != _FIXTURE_SESSION, output


def _json_or_none(line: str) -> object:
    try:
        return json.loads(line)
    except ValueError:
        return None


@pytest.mark.live
def test_sandbox_values_are_accepted_by_the_installed_codex(
    codex_binary: str,
) -> None:
    help_text = subprocess.run(
        [codex_binary, "exec", "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout

    for value in ("read-only", "workspace-write", "danger-full-access"):
        assert value in help_text, f"codex no longer advertises sandbox mode {value}"
