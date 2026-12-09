"""The Gemini backend without ``agy``: permissions, runtime, stream reading, runner flow."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from conftest import call_unless_blocked
from dobby_subagent_mcp.backends.gemini import worker as gemini_worker_module
from dobby_subagent_mcp import reverse_engineer_details as re_details_module
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.ownership import cleanup_private_runtime
from dobby_subagent_mcp.backends.gemini import command as command_module
from dobby_subagent_mcp.backends.gemini import runtime as runtime_module
from dobby_subagent_mcp.backends.gemini.command import (
    build_gemini_command,
    build_gemini_settings,
)
from dobby_subagent_mcp.acp_events import map_stream
from dobby_subagent_mcp.backends.gemini.events import map_gemini_chunk, map_gemini_event
from dobby_subagent_mcp.backends.gemini.results import read_outcome
from dobby_subagent_mcp.models import (
    InvocationRequest,
    Provider,
    ToolName,
)
from dobby_subagent_mcp.paths import create_run_artifacts
from dobby_subagent_mcp.prompts import RenderedPrompt
from dobby_subagent_mcp.server import create_runner


@pytest.fixture(autouse=True)
def _platform_is_supported(monkeypatch: pytest.MonkeyPatch):
    """These runner flows also run on Linux CI; the platform check has its own tests."""
    monkeypatch.setattr(gemini_worker_module, "ensure_gemini_platform", lambda: None)


@pytest.fixture(autouse=True)
def _no_system_temp_roots(monkeypatch: pytest.MonkeyPatch):
    """Keep generated rules independent of where the machine's temp lives.

    The temp-root denials have their own tests, which install fake roots.
    """
    monkeypatch.setattr(command_module, "system_temp_roots", lambda: ())


@pytest.fixture
def user_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user-home"
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / "Library" / "Keychains" / "login.keychain-db").write_text("secret", encoding="utf-8")
    (home / ".gemini" / "config").mkdir(parents=True)
    (home / ".gitconfig").write_text("[user]\n", encoding="utf-8")
    (home / ".cache" / "uv").mkdir(parents=True)
    (home / ".cargo").mkdir()
    (home / ".cargo" / "credentials.toml").write_text("token", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    return home.resolve()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo.resolve()


def _request(repo: Path, **extra) -> InvocationRequest:
    return InvocationRequest(
        prompt="p", repo_root=str(repo), provider=Provider.GEMINI, model="gemini-test", **extra
    )


def _spec(repo: Path, tool: ToolName, **extra):
    return create_runner().prepare(tool, _request(repo, **extra))


def test_the_users_mcp_config_is_read_through_a_link_but_never_waited_on(user_home: Path) -> None:
    """Read on the event loop as a run is prepared: a FIFO there froze the server."""
    config = user_home / ".gemini" / "config" / "mcp_config.json"
    dotfiles = user_home / "dotfiles-mcp.json"
    dotfiles.write_text(json.dumps({"mcpServers": {"fetchaller": {"command": "fetchaller"}}}), encoding="utf-8")
    config.symlink_to(dotfiles)
    assert set(runtime_module.user_mcp_servers()) == {"fetchaller"}

    config.unlink()
    os.mkfifo(config)
    assert call_unless_blocked(runtime_module.user_mcp_servers, config) == {}


def _scratch_env(scratch: Path) -> dict[str, str]:
    cache = scratch / "cache"
    return {
        "TMPDIR": str(scratch / "tmp"),
        "TMP": str(scratch / "tmp"),
        "TEMP": str(scratch / "tmp"),
        "UV_CACHE_DIR": str(cache / "uv"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "npm_config_cache": str(cache / "npm"),
        "GOMODCACHE": str(cache / "go-mod"),
        "GOCACHE": str(cache / "go-build"),
        "CARGO_HOME": str(cache / "cargo"),
    }


def test_read_only_rules_grant_reads_and_deny_repo_writes(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.REVIEW)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, env = build_gemini_settings(spec, runtime, ())

    permissions = settings["permissions"]
    assert permissions == {
        "allow": [
            f"write_file({runtime.scratch_root})",
            f"read_file({repo})",
            f"read_file({user_home / '.gitconfig'})",
        ],
        "deny": [f"write_file({repo})", "mcp(*)"],
    }
    assert env == {**_scratch_env(runtime.scratch_root), "GIT_CONFIG_GLOBAL": str(user_home / ".gitconfig")}
    assert settings["toolPermission"] == "proceed-in-sandbox"
    assert settings["enableTerminalSandbox"] is True
    assert settings["allowNonWorkspaceAccess"] is False
    # Present and empty means agy's `default` mode. Left out, agy starts in
    # `auto` mode where available, which runs commands it judges safe
    # outside the terminal sandbox.
    assert settings["agentMode"] == ""


@pytest.mark.parametrize("tool", list(ToolName))
def test_every_tool_runs_agy_in_default_mode(tmp_path: Path, user_home: Path, tool: ToolName) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, tool)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert "agentMode" in settings and settings["agentMode"] == ""


def test_the_repository_is_never_the_workspace(tmp_path: Path, user_home: Path) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo, ToolName.BUILD)
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    command = build_gemini_command(spec, "agy", runtime, "{}", ())

    assert runtime.workspace != repo and repo not in runtime.workspace.parents
    assert list(runtime.workspace.iterdir()) == []
    assert "--add-dir" not in command.argv
    assert "--dangerously-skip-permissions" not in command.argv
    assert command.argv[command.argv.index("--model") + 1] == "gemini-test"
    assert command.argv[command.argv.index("--effort") + 1] == "medium"
    # agy starts a workspace's MCP servers outside its sandbox, so it never runs from the repository.
    schema = tmp_path / "worker.schema.json"
    schema.write_text("{}", encoding="utf-8")
    worker = gemini_worker_module.GeminiWorker("agy", schema, tmp_path)
    plan = worker.launch(spec, runtime, RenderedPrompt("p", {}, {}), "p")
    assert Path(plan.cwd) == runtime.agy_directory and repo not in Path(plan.cwd).resolve().parents


def _notes(tmp_path: Path) -> Path:
    notes = tmp_path / "notes"
    (notes / "plans").mkdir(parents=True)
    (notes / "plan.md").write_text("# Plan\n", encoding="utf-8")
    return notes.resolve()


def _no_repo_spec(tool: ToolName, **extra):
    return create_runner().prepare(
        tool,
        InvocationRequest(prompt="p", repo_root="no-repo", provider=Provider.GEMINI, model="gemini-test", **extra),
    )


def test_a_no_repo_run_may_read_only_what_it_names_and_write_none_of_it(tmp_path: Path, user_home: Path) -> None:
    notes = _notes(tmp_path)
    plan, folder = notes / "plan.md", notes / "plans"
    spec = _no_repo_spec(ToolName.PLAN, files=[str(plan)], extra_roots=[str(folder)])
    runtime = runtime_module.prepare_gemini_runtime(spec.artifacts, {})

    settings, _env = build_gemini_settings(spec, runtime, ())

    assert settings["permissions"] == {
        "allow": [
            f"write_file({runtime.scratch_root})",
            f"read_file({folder})",
            f"read_file({plan})",
            f"read_file({user_home / '.gitconfig'})",
        ],
        "deny": [f"write_file({folder})", f"write_file({plan})", "mcp(*)"],
    }
    # Neither the empty directory it works in nor any run's records are granted.
    assert not any(str(spec.repo_root) in rule for rule in settings["permissions"]["allow"])
    assert not any(".no-repo-runs" in rule for rule in settings["permissions"]["allow"])


def test_cleanup_removes_the_runtime_without_following_the_keychain_link(tmp_path: Path, user_home: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    runtime = runtime_module.prepare_gemini_runtime(artifacts, {"fetchaller": {"command": "x"}})
    link = runtime.home / "Library" / "Keychains"
    assert link.is_symlink()

    assert cleanup_private_runtime(runtime.private_root) is None

    assert not runtime.private_root.exists()
    assert (user_home / "Library" / "Keychains" / "login.keychain-db").read_text() == "secret"


def _stream(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def test_missing_result_reports_the_agy_error_line() -> None:
    outcome = read_outcome("", "noise\nAGY_ERROR: quota\nmore\n", 3, interrupted=False)

    assert outcome.error == "agy exited (3) without a result: AGY_ERROR: quota"


# ------------------------------------------------------------------ Item 1: process cleanup


async def _assert_gone(pid: int) -> None:
    """Wait, briefly, for a killed grandchild to be reaped.

    When its parent dies first the grandchild is reparented to launchd (or
    init), and ``kill(pid, 0)`` finds it until that reaps it. On macOS
    ``killpg(pgid, 0)`` already fails with EPERM for a group whose only member
    is exiting, which Dobby rightly takes as empty, so under load the
    grandchild can still be found for tens of milliseconds after a run
    returns. One that was never killed sleeps for 60 s and is still there.
    """
    for _ in range(1000):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"grandchild {pid} is still running")


@pytest.mark.asyncio
async def test_session_worker_timeout_kills_process_group_before_draining(tmp_path: Path) -> None:
    script = (
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(p.pid, flush=True); "
        "time.sleep(60)"
    )
    # A timeout that fires before the worker has started its grandchild proves
    # nothing (a loaded machine can take that long to start Python), so it is
    # retried with a longer one.
    for attempt, timeout in enumerate((0.3, 1.0, 3.0)):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout_log = tmp_path / f"stdout-{attempt}.log"
        stderr_log = tmp_path / f"stderr-{attempt}.log"
        started = time.monotonic()

        exit_code, timeout_hit, _stall_hit = await runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            stdout_log,
            stderr_log,
            timeout=timeout,
            kill_process_group=True,
        )
        elapsed = time.monotonic() - started
        printed = stdout_log.read_text(encoding="utf-8").strip()
        if printed:
            break
    else:
        pytest.fail("the worker never started its grandchild before the timeout")
    grandchild_pid = int(printed)

    assert timeout_hit is True
    assert exit_code is not None
    # Not the grandchild's 60 s: it holds the stdout pipe, so only killing the
    # whole group before draining ends the run this soon.
    assert elapsed < timeout + 3.0
    await _assert_gone(grandchild_pid)


# ------------------------------------------------------------------ Item 5: Ghidra activity & MCP titles


def test_mcp_and_run_command_steps_get_sensible_progress_titles() -> None:
    mcp_step = {
        "event": "step_update",
        "step_update": {
            "step_index": 2,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_name": "call_mcp_tool",
            "tool_info": {
                "name": "call_mcp_tool",
                "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
            },
        },
    }
    mapped = map_gemini_event(mcp_step)
    assert mapped == {
        "type": "tool_call",
        "toolCallId": "step-2",
        "title": "ghidra.list_instances",
        "kind": "search",
        "status": "in_progress",
        "rawInput": {},
    }

    tool_only = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 3,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "call_mcp_tool", "parameters": {"ToolName": "decompile"}},
        },
    })
    assert tool_only["title"] == "decompile"

    server_only = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 5,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ghidra"}},
        },
    })
    assert server_only["title"] == "call_mcp_tool: ghidra"

    neither = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 6,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "call_mcp_tool", "parameters": {}},
        },
    })
    assert neither["title"] == "call_mcp_tool"

    summary_cmd = map_gemini_event({
        "event": "step_update",
        "step_update": {
            "step_index": 4,
            "state": "ACTIVE",
            "step_type": "tool",
            "tool_info": {"name": "run_command", "parameters": {"toolSummary": "Check status"}},
        },
    })
    assert summary_cmd["title"] == "run_command: Check status"
    assert summary_cmd["kind"] == "execute"


def test_gemini_ghidra_activity_is_structural_only() -> None:
    stream = _stream(
        # Prose in model output must NOT count.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "agent_response",
                "text_delta": "mcp: ghidra/fake_tool started\ngh.dispatch_get('/fake_helper')",
            },
        },
        # Tool output text must NOT count.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 1,
                "state": "DONE",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "echo hi"},
                    "output": "gh.dispatch_post('/from_output')",
                },
            },
        },
        # Non-ghidra MCP call must NOT count.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 2,
                "state": "ACTIVE",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"ServerName": "fetchaller", "ToolName": "search"},
                },
            },
        },
        # Real Ghidra MCP call (ACTIVE + DONE -> counted once).
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 3,
                "state": "ACTIVE",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 3,
                "state": "DONE",
                "tool_name": "call_mcp_tool",
                "tool_info": {
                    "name": "call_mcp_tool",
                    "parameters": {"Arguments": {}, "ServerName": "ghidra", "ToolName": "list_instances"},
                    "output": "ok",
                },
            },
        },
        # Real helper call in run_command CommandLine.
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "step_index": 4,
                "state": "ACTIVE",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "python3 -c \"gh.dispatch_get('/decompile_function')\""},
                },
            },
        },
    )

    mcp_calls, helper_calls = re_details_module.ghidra_activity(map_stream(map_gemini_chunk, stream))
    assert mcp_calls == ["list_instances"]
    assert helper_calls == ["decompile_function"]


# ------------------------------------------------------------------ Item 8: ensure_agy_ready


# Cancellation and timeout reaping of the real `agy --version` child is
# covered in tests/test_subprocess_cancellation.py.
