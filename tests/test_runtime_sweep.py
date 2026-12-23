"""Private runtime ownership: the per-run lock, owner.json, hardened removal, and the startup sweep.

A live run holds an exclusive ``flock`` on ``<runtime>/.lock`` for its whole
life. A runtime whose lock can be taken has no live owner: the startup sweep
stops only what an environment, or a command line in the worker's group,
proves to be that run's, unlinks the keychain link without following it,
removes the tree, and turns a placeholder ``result.json`` into a final
cancelled one.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.models import (
    RUN_ID_ENV,
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    ResolvedInvocation,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.paths import create_run_artifacts, private_runtime_root
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from stop_harness import kill_group_quietly, pid_alive, wait_for


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path.resolve()


@pytest.fixture
def base(home: Path) -> Path:
    return paths_module.private_runtime_base(home)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def _spec(repo: Path, task_id: str | None = None) -> ResolvedInvocation:
    artifacts = create_run_artifacts(repo, task_id=task_id)
    return ResolvedInvocation(
        tool=ToolName.PLAN,
        request=InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="p"),
        requested_timeout_seconds=600,
        repo_root=repo,
        provider=Provider.CODEX,
        model="gpt-x",
        reasoning_effort="medium",
        sandbox_roots=[repo],
        artifacts=artifacts,
    )


def _placeholder(spec: ResolvedInvocation) -> None:
    DobbyRunner._write_aborted_stub(spec)


def _result(spec: ResolvedInvocation) -> dict:
    return json.loads(spec.artifacts.result_json.read_text(encoding="utf-8"))


def _orphan(home: Path, spec: ResolvedInvocation | None = None, task_id: str | None = None) -> Path:
    """A runtime whose owner died: created and locked as a run would, then the lock released."""
    name = spec.artifacts.run_dir.name if spec is not None else (task_id or "orphan")
    root = private_runtime_root(name, user_home=home, run_dir=spec.artifacts.run_dir if spec else None)
    ownership.release_runtime(root)
    return root


# --------------------------------------------------------------- ownership


def test_gemini_preparation_failures_use_the_hardened_removal(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dobby_subagent_mcp.backends.gemini import runtime as gemini_runtime

    removed: list[Path] = []
    real_remove = ownership.remove_private_runtime

    def recording_remove(root: Path) -> OSError | None:
        removed.append(root)
        return real_remove(root)

    monkeypatch.setattr(gemini_runtime, "remove_private_runtime", recording_remove)
    monkeypatch.setattr(gemini_runtime, "_prepare_scratch", lambda scratch: (_ for _ in ()).throw(OSError("full")))
    spec = _spec(repo)

    with pytest.raises(gemini_runtime.RunnerError, match="full"):
        gemini_runtime.prepare_gemini_runtime(spec.artifacts, {}, user_home=home)

    root = paths_module.private_runtime_base(home) / spec.artifacts.run_dir.name
    assert removed == [root]
    assert not root.exists() and ownership.holds_runtime(root) is False


# ------------------------------------------------------------ hardened removal


def test_removal_unlinks_the_keychain_link_without_following_it(home: Path, tmp_path: Path) -> None:
    keychains = tmp_path / "real-keychains"
    keychains.mkdir()
    canary = keychains / "login.keychain-db"
    canary.write_text("secret", encoding="utf-8")
    root = private_runtime_root("task-k", user_home=home)
    (root / "home" / "Library").mkdir(parents=True)
    (root / "home" / "Library" / "Keychains").symlink_to(keychains, target_is_directory=True)
    (root / "scratch" / "tmp").mkdir(parents=True)
    (root / "scratch" / "tmp" / "f").write_text("x", encoding="utf-8")

    assert ownership.remove_private_runtime(root) is None

    assert not os.path.lexists(root)
    assert canary.read_text(encoding="utf-8") == "secret"
    assert ownership.holds_runtime(root) is False


# ------------------------------------------------------------------ the sweep


@pytest.mark.parametrize(
    ("logged", "expected"),
    [
        # No events log: the server died before the worker launched.
        (None, GhidraUsageMode.PRELAUNCH_FAILURE),
        ("", GhidraUsageMode.NO_ACTIVITY),
        (
            json.dumps({"type": "tool_call", "toolCallId": "c", "title": "ghidra.list_instances", "status": "completed"})
            + "\n",
            GhidraUsageMode.STARTUP_ONLY,
        ),
    ],
)
def test_an_interrupted_reverse_engineer_run_reports_the_ghidra_use_it_logged(
    home: Path, base: Path, repo: Path, logged: str | None, expected: GhidraUsageMode
) -> None:
    spec = _spec(repo).model_copy(update={"tool": ToolName.REVERSE_ENGINEER, "ghidra_available": True})
    _placeholder(spec)
    if logged is not None:
        spec.artifacts.events_jsonl.write_text(logged, encoding="utf-8")
    _orphan(home, spec)

    ownership.sweep_private_runtimes(base)

    result = ToolResponse.model_validate(_result(spec))
    assert result.reverse_engineer_details is not None and result.reverse_engineer_details.ghidra is not None
    assert result.reverse_engineer_details.ghidra.mode == expected


def test_the_lockless_grace_boundary_uses_the_sweep_clock(base: Path) -> None:
    base.mkdir(parents=True)
    root = base / "lockless"
    root.mkdir()
    created = root.lstat().st_mtime
    at_boundary = ownership.sweep_private_runtimes(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS)
    assert at_boundary.young == [] and len(at_boundary.left) == 1
    just_inside = ownership.sweep_private_runtimes(
        base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS - 0.5
    )
    assert just_inside.young == [root] and just_inside.left == []


# ------------------------------------------------------- killing orphan groups


def test_a_dead_servers_leftovers_are_killed_and_a_process_that_only_names_the_run_is_not(
    home: Path, base: Path, repo: Path
) -> None:
    spec = _spec(repo)
    root = _orphan(home, spec)
    owner = json.loads((root / ownership.OWNER_FILENAME).read_text(encoding="utf-8"))
    # A worker group that is gone: only what left it is still running.
    owner["worker_pid"] = owner["worker_pgid"] = 2**30
    (root / ownership.OWNER_FILENAME).write_text(json.dumps(owner), encoding="utf-8")
    sleeper = [sys.executable, "-I", "-c", "import time; time.sleep(600)"]
    task_id = spec.artifacts.run_dir.name
    leftover = subprocess.Popen(sleeper, env={**os.environ, RUN_ID_ENV: task_id}, start_new_session=True)
    # Someone reading the run's log, say.
    reader = subprocess.Popen([*sleeper, f"{RUN_ID_ENV}={task_id}", str(spec.artifacts.stdout_log), f"{root}/x"])
    try:
        ownership.sweep_private_runtimes(base)

        assert leftover.wait(timeout=10) < 0
        assert reader.poll() is None
        assert not root.exists()
    finally:
        for process in (leftover, reader):
            process.kill()
            process.wait()


def test_a_dead_servers_worker_is_stopped_with_the_commands_only_it_shows_to_be_its_own(
    home: Path, base: Path, repo: Path
) -> None:
    """macOS hides the environment of its own programs, so nothing says whose they are once the worker is gone."""
    spec = _spec(repo)
    root = _orphan(home, spec)
    code = (
        "import subprocess, sys, time\n"
        "sleeper = [sys.executable, '-I', '-c', 'import time; time.sleep(600)']\n"
        "print(subprocess.Popen(sleeper, env={}, stdout=subprocess.DEVNULL, start_new_session=True).pid, flush=True)\n"
        "time.sleep(600)\n"
    )
    worker = subprocess.Popen(
        [sys.executable, "-I", "-c", code, str(spec.artifacts.run_dir / "last_message.txt")],
        env={**os.environ, RUN_ID_ENV: spec.artifacts.run_dir.name},
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    command = int(worker.stdout.readline())
    owner = json.loads((root / ownership.OWNER_FILENAME).read_text(encoding="utf-8"))
    owner["worker_pid"] = owner["worker_pgid"] = worker.pid
    (root / ownership.OWNER_FILENAME).write_text(json.dumps(owner), encoding="utf-8")
    try:
        ownership.sweep_private_runtimes(base)

        assert worker.wait(timeout=10) < 0
        wait_for(lambda: not pid_alive(command), 10)
        assert not root.exists()
    finally:
        kill_group_quietly(command)
        worker.kill()
        worker.communicate()


def test_process_table_parsing_skips_malformed_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    output = "  12   12 /bin/worker --settings /x\n  13   12\n junk line\n\n  14 nope cmd\n"
    monkeypatch.setattr(
        ownership.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=output, stderr=""),
    )
    assert ownership.process_table() == [(12, 12, "/bin/worker --settings /x"), (13, 12, "")]


# ------------------------------------------------------- kept sessions


def test_a_failing_startup_sweep_only_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(_base: Path, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("dobby-test-startup-sweep")
    logger.propagate = False
    handler = _Collect()
    logger.addHandler(handler)
    monkeypatch.setattr(ownership, "sweep_private_runtimes", explode)
    try:
        ownership.start_startup_sweep(Path("/nonexistent-dobby-base"), logger=logger).join(timeout=10)
    finally:
        logger.removeHandler(handler)
    assert any(record.exc_info and "boom" in str(record.exc_info[1]) for record in records)
