"""Private runtime ownership: the per-run lock, owner.json, hardened removal, and the startup sweep.

A live run holds an exclusive ``flock`` on ``<runtime>/.lock`` for its whole
life. A runtime whose lock can be taken has no live owner: the startup sweep
kills its worker group only when a live member's command line proves it
belongs to that run, unlinks the keychain link without following it, removes
the tree, and turns a placeholder ``result.json`` into a final cancelled one.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

from dobby_subagent_mcp import ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.models import (
    GEMINI_SESSIONS_DIRNAME,
    NO_REPO_RUNS_DIRNAME,
    NO_REPO_SESSIONS_DIRNAME,
    RETAINED_SESSIONS_DIRNAME,
    Completeness,
    GhidraUsageMode,
    InvocationRequest,
    Provider,
    ResolvedInvocation,
    ResultArtifactState,
    RunStatus,
    StopReason,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.paths import create_run_artifacts, private_runtime_root, write_json
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)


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


@pytest.fixture
def spawned():
    """Processes a test started in their own session; every one is killed afterwards."""
    processes: list[subprocess.Popen] = []
    yield processes
    for process in processes:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def _spawn(spawned: list[subprocess.Popen], *argv: str) -> subprocess.Popen:
    """A process group leader sleeping with ``argv`` on its command line."""
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(60)", *argv],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    spawned.append(process)
    # Wait until ps shows the final command line, not the fork's.
    for _ in range(200):
        if any(pid == process.pid and "time.sleep" in command for pid, _g, command in ownership.process_table()):
            return process
        time.sleep(0.02)
    raise AssertionError("the spawned process never appeared in ps")


def _alive(process: subprocess.Popen) -> bool:
    return process.poll() is None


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


def _owner(root: Path) -> dict:
    return json.loads((root / ownership.OWNER_FILENAME).read_text(encoding="utf-8"))


def _set_owner(root: Path, **fields: object) -> None:
    record = _owner(root)
    record.update(fields)
    (root / ownership.OWNER_FILENAME).write_text(json.dumps(record), encoding="utf-8")


def _age(path: Path, seconds: float) -> None:
    when = time.time() - seconds
    os.utime(path, (when, when), follow_symlinks=False)


def _lock_is_free(root: Path) -> bool:
    fd = os.open(root / ownership.LOCK_FILENAME, os.O_RDWR | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


# --------------------------------------------------------------- ownership


def test_a_new_runtime_is_locked_for_its_run_and_records_its_owner(home: Path, repo: Path) -> None:
    spec = _spec(repo)
    started = time.time()

    root = private_runtime_root(spec.artifacts.run_dir.name, user_home=home, run_dir=spec.artifacts.run_dir)
    try:
        lock = root / ownership.LOCK_FILENAME
        assert stat.S_ISREG(lock.lstat().st_mode)
        assert stat.S_IMODE(lock.lstat().st_mode) == 0o600
        assert ownership.holds_runtime(root) is True
        # Another open file description cannot take it: the run is alive.
        assert _lock_is_free(root) is False

        owner = _owner(root)
        assert owner["task_id"] == spec.artifacts.run_dir.name
        assert owner["run_dir"] == str(spec.artifacts.run_dir)
        assert owner["server_pid"] == os.getpid()
        assert owner["worker_pid"] is None and owner["worker_pgid"] is None
        assert started - 1 <= owner["started_at"] <= time.time() + 1
        assert sorted(path.name for path in root.iterdir()) == [ownership.LOCK_FILENAME, ownership.OWNER_FILENAME]
    finally:
        ownership.release_runtime(root)

    assert ownership.holds_runtime(root) is False
    assert _lock_is_free(root) is True


def test_owner_record_learns_the_worker_once_it_is_known(home: Path) -> None:
    root = private_runtime_root("task-w", user_home=home)
    try:
        ownership.record_worker(root, 4242, 4243)
        owner = _owner(root)
        assert (owner["worker_pid"], owner["worker_pgid"]) == (4242, 4243)
        assert owner["task_id"] == "task-w" and owner["run_dir"] is None
    finally:
        ownership.release_runtime(root)


def test_a_runtime_is_held_exactly_while_a_server_holds_its_lock(home: Path) -> None:
    root = private_runtime_root("held-run", user_home=home)

    assert ownership.runtime_is_held(root) is True
    ownership.release_runtime(root)
    assert ownership.runtime_is_held(root) is False
    # The probe gave its own lock back.
    assert _lock_is_free(root)


@pytest.mark.parametrize("what", ["no-runtime", "no-owner", "no-lock", "linked-lock", "unlockable"])
def test_only_a_claimed_runtime_with_a_taken_lock_counts_as_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    root = tmp_path / "runtime"
    holder = None
    if what != "no-runtime":
        root.mkdir()
        lock = tmp_path / "elsewhere.lock" if what == "linked-lock" else root / ownership.LOCK_FILENAME
        if what != "no-lock":
            holder = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if what == "linked-lock":
            (root / ownership.LOCK_FILENAME).symlink_to(lock)
        # Without owner.json it may be a claim in progress, which a probe would make fail.
        if what != "no-owner":
            (root / ownership.OWNER_FILENAME).write_text("{}", encoding="utf-8")
    if what == "unlockable":

        def refuse(fd: int, operation: int) -> bool:
            raise OSError(errno.ENOLCK, "no locks")

        monkeypatch.setattr(ownership, "_flock_now", refuse)
    try:
        assert ownership.runtime_is_held(root) is False
    finally:
        if holder is not None:
            os.close(holder)
    assert os.path.lexists(root) is (what != "no-runtime")


def test_recording_a_worker_for_an_unclaimed_runtime_writes_nothing(tmp_path: Path) -> None:
    ownership.record_worker(tmp_path, 1, 1)
    assert not (tmp_path / ownership.OWNER_FILENAME).exists()


@pytest.mark.parametrize("planted", ["file", "symlink"])
def test_claiming_never_adopts_or_follows_a_planted_lock(tmp_path: Path, planted: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "target"
    target.write_text("keep", encoding="utf-8")
    if planted == "file":
        (root / ownership.LOCK_FILENAME).write_text("", encoding="utf-8")
    else:
        (root / ownership.LOCK_FILENAME).symlink_to(target)
    fd = os.open(root, os.O_RDONLY)
    try:
        with pytest.raises(FileExistsError):
            ownership.claim_runtime(fd, root, task_id="t", run_dir=None)
    finally:
        os.close(fd)
    assert target.read_text(encoding="utf-8") == "keep"
    assert ownership.holds_runtime(root) is False


def test_a_failed_claim_leaves_no_runtime_behind(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args, **_kwargs):
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(ownership, "claim_runtime", refuse)
    with pytest.raises(paths_module.RunnerError, match="too many open files"):
        private_runtime_root("task-x", user_home=home)
    assert not (paths_module.private_runtime_base(home) / "task-x").exists()


@pytest.mark.parametrize("provider", ["codex", "gemini"])
def test_each_providers_runtime_is_claimed_for_its_run_and_released_by_cleanup(
    home: Path, repo: Path, tmp_path: Path, provider: str
) -> None:
    from dobby_subagent_mcp.backends.codex import runtime as codex_runtime
    from dobby_subagent_mcp.backends.gemini import runtime as gemini_runtime

    spec = _spec(repo)
    if provider == "gemini":
        (home / "Library" / "Keychains").mkdir(parents=True)
        (home / "Library" / "Keychains" / "canary").write_text("secret", encoding="utf-8")
        root = gemini_runtime.prepare_gemini_runtime(spec.artifacts, {}, user_home=home).private_root
    else:
        source = tmp_path / "codex-home"
        source.mkdir()
        (source / "auth.json").write_text("{}", encoding="utf-8")
        root = codex_runtime._prepare_child_runtime(spec.artifacts, env={"CODEX_HOME": str(source)}).private_root

    assert ownership.holds_runtime(root) is True
    assert _owner(root)["run_dir"] == str(spec.artifacts.run_dir)
    assert _owner(root)["task_id"] == spec.artifacts.run_dir.name

    assert ownership.cleanup_private_runtime(root) is None

    assert not os.path.lexists(root)
    assert ownership.holds_runtime(root) is False
    if provider == "gemini":
        assert (home / "Library" / "Keychains" / "canary").read_text(encoding="utf-8") == "secret"


def test_a_failed_codex_runtime_cleanup_names_the_copied_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setattr(
        ownership, "remove_private_runtime", lambda root: PermissionError(errno.EACCES, "denied")
    )
    issue = ownership.cleanup_private_runtime(tmp_path / "rt")
    assert issue is not None
    assert issue.startswith("Failed to delete private runtime containing copied credentials and session data at ")
    assert "denied" in issue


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


def test_the_keychain_link_is_gone_before_anything_else_is_touched(
    home: Path, base: Path, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keychains = tmp_path / "real-keychains"
    keychains.mkdir()
    spec = _spec(repo)
    root = _orphan(home, spec)
    link = root / "home" / "Library" / "Keychains"
    link.parent.mkdir(parents=True)
    link.symlink_to(keychains, target_is_directory=True)
    _set_owner(root, worker_pgid=99_999_999)
    seen: list[tuple[str, bool]] = []
    real_kill, real_entry = ownership._kill_proven_group, ownership._remove_entry

    def kill(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(("kill", os.path.lexists(link)))
        return real_kill(*args, **kwargs)

    def remove_entry(path: Path, failures: list[OSError]) -> None:
        seen.append(("remove", os.path.lexists(link)))
        real_entry(path, failures)

    monkeypatch.setattr(ownership, "_kill_proven_group", kill)
    monkeypatch.setattr(ownership, "_remove_entry", remove_entry)

    assert ownership.sweep_private_runtimes(base).removed == [root]
    assert seen[0] == ("kill", False)
    assert all(present is False for _step, present in seen)


def test_a_real_keychains_directory_is_removed_with_the_tree_not_unlinked(home: Path) -> None:
    root = private_runtime_root("task-real", user_home=home)
    (root / "home" / "Library" / "Keychains").mkdir(parents=True)
    (root / "home" / "Library" / "Keychains" / "x").write_text("x", encoding="utf-8")

    assert ownership.remove_private_runtime(root) is None
    assert not root.exists()


def test_removal_ignores_entries_that_vanished_but_keeps_real_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "d"
    directory.mkdir()
    vanished = FileNotFoundError(errno.ENOENT, "gone")
    denied = PermissionError(errno.EACCES, "denied")

    def fake_rmtree(path, *, onexc):  # type: ignore[no-untyped-def]
        onexc(os.unlink, str(path), vanished)
        onexc(os.rmdir, str(path), denied)

    monkeypatch.setattr(ownership.shutil, "rmtree", fake_rmtree)
    failures: list[OSError] = []
    ownership._remove_entry(directory, failures)
    assert failures == [denied]


def test_removal_of_a_missing_runtime_is_not_a_failure(tmp_path: Path) -> None:
    assert ownership.remove_private_runtime(tmp_path / "gone") is None


def test_removal_never_follows_a_runtime_that_became_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "keep").write_text("x", encoding="utf-8")
    root = tmp_path / "root"
    root.symlink_to(target, target_is_directory=True)

    assert ownership.remove_private_runtime(root) is None

    assert not os.path.lexists(root)
    assert (target / "keep").read_text(encoding="utf-8") == "x"


def test_a_partial_removal_keeps_the_lock_so_a_later_sweep_retries(home: Path) -> None:
    root = private_runtime_root("task-p", user_home=home)
    stuck = root / "scratch" / "stuck"
    stuck.mkdir(parents=True)
    (stuck / "f").write_text("x", encoding="utf-8")
    stuck.chmod(0o500)
    try:
        failure = ownership.remove_private_runtime(root)
        assert isinstance(failure, OSError)
        assert (root / ownership.LOCK_FILENAME).exists()
        # The run has given the runtime up either way.
        assert ownership.holds_runtime(root) is False
    finally:
        stuck.chmod(0o700)
    assert ownership.remove_private_runtime(root) is None
    assert not root.exists()


# ------------------------------------------------------------------ the sweep


def test_an_orphan_is_removed_and_its_placeholder_result_becomes_final(
    home: Path, base: Path, repo: Path, tmp_path: Path
) -> None:
    spec = _spec(repo)
    _placeholder(spec)
    root = _orphan(home, spec)
    keychains = tmp_path / "real-keychains"
    keychains.mkdir()
    (keychains / "canary").write_text("secret", encoding="utf-8")
    (root / "home" / "Library").mkdir(parents=True)
    (root / "home" / "Library" / "Keychains").symlink_to(keychains, target_is_directory=True)

    report = ownership.sweep_private_runtimes(base)

    assert report.removed == [root]
    assert report.marked == [spec.artifacts.result_json]
    assert not os.path.lexists(root)
    assert (keychains / "canary").read_text(encoding="utf-8") == "secret"
    result = _result(spec)
    assert result["result_state"] == ResultArtifactState.FINAL.value
    assert result["stop_reason"] == StopReason.CANCELLED.value
    assert result["status"] == RunStatus.ERROR.value
    assert result["completeness"] == Completeness.BLOCKED.value
    assert result["summary"] == ownership.INTERRUPTED_SUMMARY
    assert result["warnings"] == [ownership.INTERRUPTED_SUMMARY]
    ToolResponse.model_validate(result)


def test_the_sweep_rewrites_only_the_verdict_of_a_placeholder(home: Path, base: Path, repo: Path) -> None:
    """Every other field stays exactly as persisted, in the same serialisation:
    file diffs keep their camelCase ``oldText``/``newText`` keys."""
    spec = _spec(repo)
    _placeholder(spec)
    stub = _result(spec)
    stub["important_facts"] = ["kept as written"]
    stub["file_diffs"] = [{"path": str(repo / "a.py"), "oldText": "old\n", "newText": "new\n", "truncated": False}]
    write_json(spec.artifacts.result_json, stub)
    _orphan(home, spec)

    report = ownership.sweep_private_runtimes(base)

    assert report.marked == [spec.artifacts.result_json]
    verdict = {"status", "summary", "completeness", "warnings", "result_state", "stop_reason"}
    rewritten = _result(spec)
    assert {key: value for key, value in rewritten.items() if key not in verdict} == {
        key: value for key, value in stub.items() if key not in verdict
    }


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


def test_the_result_is_final_before_the_runtime_and_its_lock_go(
    home: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweeper dying mid-way still leaves a locked orphan, so nothing stays a placeholder forever."""
    spec = _spec(repo)
    _placeholder(spec)
    root = _orphan(home, spec)
    seen: list[str] = []
    real_remove = ownership._remove_tree

    def remove(path: Path) -> OSError | None:
        seen.append(_result(spec)["result_state"])
        return real_remove(path)

    monkeypatch.setattr(ownership, "_remove_tree", remove)

    assert ownership.sweep_private_runtimes(base).removed == [root]
    assert seen == ["final"]


def test_a_final_result_is_never_rewritten(home: Path, base: Path, repo: Path) -> None:
    spec = _spec(repo)
    _placeholder(spec)
    final = ToolResponse.model_validate(_result(spec)).model_copy(
        update={"result_state": ResultArtifactState.FINAL, "summary": "done", "stop_reason": StopReason.END_TURN}
    )
    write_json(spec.artifacts.result_json, final.model_dump(mode="json"))
    root = _orphan(home, spec)

    report = ownership.sweep_private_runtimes(base)

    assert report.removed == [root] and report.marked == []
    assert _result(spec)["summary"] == "done"


@pytest.mark.parametrize(
    "tamper",
    [
        "other-name",
        "relative",
        "outside-dobby",
        "runs-outside-dobby",
        "dobby-without-runs",
        "dotdot",
        "symlinked-run-dir",
        "symlinked-result",
        "garbage",
    ],
)
def test_a_result_is_marked_only_in_the_run_directory_the_owner_named(
    home: Path, base: Path, repo: Path, tmp_path: Path, tamper: str
) -> None:
    spec = _spec(repo)
    _placeholder(spec)
    root = _orphan(home, spec)
    run_dir = spec.artifacts.run_dir
    shaped_elsewhere = {
        # A forged owner.json naming a directory the run never had, holding
        # a placeholder of the right task id: never rewritten.
        "outside-dobby": tmp_path / "elsewhere" / run_dir.name,
        "runs-outside-dobby": tmp_path / "elsewhere" / "runs" / run_dir.name,
        "dobby-without-runs": tmp_path / "elsewhere" / ".dobby" / run_dir.name,
    }
    if tamper == "other-name":
        other = _spec(repo)
        _placeholder(other)
        _set_owner(root, run_dir=str(other.artifacts.run_dir))
        untouched = other.artifacts.result_json
    elif tamper == "relative":
        _set_owner(root, run_dir="repo/.dobby/runs/" + run_dir.name)
        untouched = spec.artifacts.result_json
    elif tamper in shaped_elsewhere:
        forged = shaped_elsewhere[tamper]
        forged.mkdir(parents=True)
        shutil.copy(spec.artifacts.result_json, forged / "result.json")
        _set_owner(root, run_dir=str(forged))
        untouched = forged / "result.json"
    elif tamper == "dotdot":
        # Resolves to the real run directory, but only a canonical spelling is trusted.
        _set_owner(root, run_dir=f"{run_dir}/../../../.dobby/runs/{run_dir.name}")
        untouched = spec.artifacts.result_json
    elif tamper == "symlinked-run-dir":
        moved = tmp_path / "moved"
        run_dir.rename(moved)
        run_dir.symlink_to(moved, target_is_directory=True)
        untouched = moved / "result.json"
    elif tamper == "symlinked-result":
        real = tmp_path / "elsewhere.json"
        spec.artifacts.result_json.rename(real)
        spec.artifacts.result_json.symlink_to(real)
        untouched = real
    else:
        spec.artifacts.result_json.write_text("{not json", encoding="utf-8")
        untouched = spec.artifacts.result_json
    before = untouched.read_text(encoding="utf-8")

    report = ownership.sweep_private_runtimes(base)

    assert report.removed == [root] and report.marked == []
    assert untouched.read_text(encoding="utf-8") == before


def test_a_runtime_locked_by_a_live_process_is_left_alone(home: Path, base: Path) -> None:
    root = _orphan(home, task_id="held")
    holder = subprocess.Popen(
        [
            sys.executable, "-I", "-c",
            "import fcntl, os, sys, time\n"
            "fd = os.open(sys.argv[1], os.O_RDWR)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "print('locked', flush=True)\n"
            "time.sleep(60)\n",
            str(root / ownership.LOCK_FILENAME),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"

        report = ownership.sweep_private_runtimes(base)

        assert report.locked == [root] and report.removed == []
        assert root.exists() and (root / ownership.LOCK_FILENAME).exists()
    finally:
        holder.kill()
        holder.wait(timeout=5)
        assert holder.stdout is not None
        holder.stdout.close()
    # Once the holder is gone the same runtime is an orphan.
    assert ownership.sweep_private_runtimes(base).removed == [root]


def test_this_servers_own_live_runtime_is_never_swept(home: Path, base: Path) -> None:
    root = private_runtime_root("mine", user_home=home)
    try:
        report = ownership.sweep_private_runtimes(base)
        assert report.locked == [root] and root.exists()
    finally:
        ownership.release_runtime(root)


@pytest.mark.parametrize(
    ("age", "kind"),
    [(ownership.LOCKLESS_GRACE_SECONDS - 5, "young"), (ownership.LOCKLESS_GRACE_SECONDS + 5, "left")],
)
def test_a_runtime_without_a_lock_is_never_deleted(base: Path, age: float, kind: str) -> None:
    base.mkdir(parents=True)
    root = base / "lockless"
    (root / "codex-home").mkdir(parents=True)
    (root / "codex-home" / "auth.json").write_text("{}", encoding="utf-8")
    _age(root, age)

    report = ownership.sweep_private_runtimes(base)

    assert root.exists() and (root / "codex-home" / "auth.json").exists()
    assert report.removed == []
    assert report.young == ([root] if kind == "young" else [])
    assert len(report.left) == (1 if kind == "left" else 0)
    if kind == "left":
        assert str(root) in report.left[0]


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


def test_a_sweep_between_creating_a_lock_and_taking_it_leaves_the_claim_alone(
    home: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another server's startup sweep can run between the claim's O_EXCL create
    and its flock. It used to take the free lock, treat the new runtime as an
    orphan and delete it, failing the run that was starting."""
    spec = _spec(repo)
    real_flock = fcntl.flock
    raced: list[ownership.SweepReport | None] = []

    def flock(fd: int, operation: int) -> None:
        if not raced:
            # Only the claim's own flock races; the sweep's (if it ever took one) is real.
            raced.append(None)
            raced[0] = ownership.sweep_private_runtimes(base)
        real_flock(fd, operation)

    monkeypatch.setattr(ownership.fcntl, "flock", flock)

    root = private_runtime_root(spec.artifacts.run_dir.name, user_home=home, run_dir=spec.artifacts.run_dir)
    try:
        assert raced[0] is not None and raced[0].young == [root] and raced[0].removed == []
        assert ownership.holds_runtime(root) and not _lock_is_free(root)
        assert _owner(root)["run_dir"] == str(spec.artifacts.run_dir)
    finally:
        ownership.release_runtime(root)


def _ownerless(base: Path, age: float) -> Path:
    """A runtime whose lock exists, free, with no owner.json: a claim that died before writing one."""
    base.mkdir(parents=True, exist_ok=True)
    root = base / "ownerless"
    root.mkdir()
    (root / ownership.LOCK_FILENAME).write_text("", encoding="utf-8")
    _age(root, age)
    return root


def test_a_young_runtime_without_an_owner_is_skipped_without_taking_its_lock(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _ownerless(base, 0)
    monkeypatch.setattr(ownership.fcntl, "flock", lambda *_args: pytest.fail("took the lock of a claim in progress"))

    report = ownership.sweep_private_runtimes(base)

    assert report.young == [root] and report.removed == [] and report.left == []
    assert (root / ownership.LOCK_FILENAME).exists()


def test_an_old_runtime_without_an_owner_is_an_orphan(base: Path) -> None:
    """The skip cannot keep a real orphan forever: once old, it is removed."""
    root = _ownerless(base, ownership.LOCKLESS_GRACE_SECONDS + 5)

    report = ownership.sweep_private_runtimes(base)

    assert report.removed == [root] and report.young == []
    assert not os.path.lexists(root)


def test_the_ownerless_grace_boundary_uses_the_sweep_clock(base: Path) -> None:
    root = _ownerless(base, 0)
    created = root.lstat().st_mtime

    just_inside = ownership.sweep_private_runtimes(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS - 0.5)
    assert just_inside.young == [root] and root.exists()
    at_boundary = ownership.sweep_private_runtimes(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS)
    assert at_boundary.removed == [root] and at_boundary.young == []


@pytest.mark.parametrize("lock_kind", ["symlink", "directory", "fifo"])
def test_a_lock_that_is_not_a_regular_file_is_reported_and_left(
    base: Path, tmp_path: Path, lock_kind: str
) -> None:
    base.mkdir(parents=True)
    root = base / "odd"
    root.mkdir()
    lock = root / ownership.LOCK_FILENAME
    target = tmp_path / "target"
    target.write_text("keep", encoding="utf-8")
    if lock_kind == "symlink":
        lock.symlink_to(target)
    elif lock_kind == "directory":
        lock.mkdir()
    else:
        os.mkfifo(lock)

    report = ownership.sweep_private_runtimes(base)

    assert report.removed == [] and len(report.left) == 1
    assert root.exists() and target.read_text(encoding="utf-8") == "keep"


def test_entries_that_are_not_real_directories_are_ignored(base: Path, tmp_path: Path) -> None:
    base.mkdir(parents=True)
    target = tmp_path / "target"
    target.mkdir()
    (target / ownership.LOCK_FILENAME).write_text("", encoding="utf-8")
    (target / "keep").write_text("x", encoding="utf-8")
    (base / "linked").symlink_to(target, target_is_directory=True)
    (base / "plain-file").write_text("x", encoding="utf-8")

    report = ownership.sweep_private_runtimes(base)

    assert report == ownership.SweepReport()
    assert (target / "keep").exists() and (base / "plain-file").exists() and (base / "linked").is_symlink()


def test_a_missing_or_symlinked_base_is_never_swept(base: Path, tmp_path: Path) -> None:
    assert ownership.sweep_private_runtimes(base) == ownership.SweepReport()
    target = tmp_path / "target"
    (target / "orphan").mkdir(parents=True)
    (target / "orphan" / ownership.LOCK_FILENAME).write_text("", encoding="utf-8")
    base.parent.mkdir(parents=True)
    base.symlink_to(target, target_is_directory=True)

    assert ownership.sweep_private_runtimes(base) == ownership.SweepReport()
    assert (target / "orphan").exists()


def test_an_entry_that_vanishes_mid_sweep_is_tolerated(base: Path, tmp_path: Path) -> None:
    base.mkdir(parents=True)
    report = ownership.SweepReport()
    ownership._sweep_entry(base / "never-there", report, clock=time.time, logger=ownership._LOGGER)
    assert report == ownership.SweepReport()


# ------------------------------------------------------- killing orphan groups


@pytest.mark.parametrize("proof", ["gemini-settings", "codex-last-message", "unique-path"])
def test_an_orphan_group_is_killed_when_a_member_proves_it_belongs_to_the_run(
    home: Path, base: Path, repo: Path, spawned: list[subprocess.Popen], proof: str
) -> None:
    spec = _spec(repo)
    root = _orphan(home, spec)
    run_dir = spec.artifacts.run_dir
    argv = {
        "gemini-settings": ["--settings", str(root / "settings.json")],
        "codex-last-message": ["--output-last-message", str(run_dir / "last_message.txt")],
        "unique-path": ["stoptest-grandchild", str(root / "scratch" / "tmp")],
    }[proof]
    worker = _spawn(spawned, *argv)
    _set_owner(root, worker_pid=worker.pid, worker_pgid=worker.pid)

    report = ownership.sweep_private_runtimes(base)

    assert report.killed_groups == [worker.pid]
    worker.wait(timeout=5)
    assert worker.returncode == -signal.SIGKILL
    assert not root.exists()


def test_an_unproven_group_is_reported_and_never_killed(
    home: Path, base: Path, repo: Path, spawned: list[subprocess.Popen]
) -> None:
    spec = _spec(repo)
    root = _orphan(home, spec)
    # A reused pid: a live group leader that has nothing to do with the run.
    stranger = _spawn(spawned, "unrelated-service", "--settings", "/elsewhere/settings.json")
    _set_owner(root, worker_pid=stranger.pid, worker_pgid=stranger.pid)

    report = ownership.sweep_private_runtimes(base)

    assert report.killed_groups == []
    assert any(str(stranger.pid) in line for line in report.left)
    time.sleep(0.1)
    assert _alive(stranger)
    # The runtime itself is still an orphan and is removed.
    assert report.removed == [root]


@pytest.mark.parametrize("pgid", ["own", 0, 1, -5, "7", None, True])
def test_impossible_or_own_groups_are_never_signalled(
    home: Path, base: Path, monkeypatch: pytest.MonkeyPatch, pgid: object
) -> None:
    root = _orphan(home, task_id="weird")
    _set_owner(root, worker_pgid=os.getpgrp() if pgid == "own" else pgid)
    signalled: list[tuple[int, int]] = []
    monkeypatch.setattr(ownership.os, "killpg", lambda group, sig: signalled.append((group, sig)))
    # Every candidate group, ours included, has a member that would prove it:
    # only the refusal itself keeps these from being signalled.
    proving = f"python {root}/settings.json"
    monkeypatch.setattr(
        ownership,
        "process_table",
        lambda: [(100 + index, group, proving) for index, group in enumerate((os.getpgrp(), 0, 1, -5, 7))],
    )

    report = ownership.sweep_private_runtimes(base)

    assert signalled == [] and report.killed_groups == []
    assert report.removed == [root]


def test_a_group_that_already_exited_needs_no_kill(
    home: Path, base: Path, repo: Path, spawned: list[subprocess.Popen]
) -> None:
    spec = _spec(repo)
    root = _orphan(home, spec)
    worker = _spawn(spawned, "--settings", str(root / "settings.json"))
    os.killpg(worker.pid, signal.SIGKILL)
    worker.wait(timeout=5)
    _set_owner(root, worker_pid=worker.pid, worker_pgid=worker.pid)

    report = ownership.sweep_private_runtimes(base)

    assert report.killed_groups == [] and report.left == []
    assert report.removed == [root]


def test_an_unreadable_process_table_proves_nothing(
    home: Path, base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _orphan(home, task_id="blind")
    _set_owner(root, worker_pgid=99_999_999)
    monkeypatch.setattr(ownership, "process_table", lambda: None)
    signalled: list[int] = []
    monkeypatch.setattr(ownership.os, "killpg", lambda group, sig: signalled.append(group))

    report = ownership.sweep_private_runtimes(base)

    assert signalled == [] and len(report.left) == 1 and report.removed == [root]


def test_the_process_table_lists_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    table = ownership.process_table()
    assert table is not None
    assert (os.getpid(), os.getpgrp()) in {(pid, pgid) for pid, pgid, _command in table}

    def broken(*_args, **_kwargs):
        raise OSError("no ps")

    monkeypatch.setattr(ownership.subprocess, "run", broken)
    assert ownership.process_table() is None


def test_a_ps_that_fails_lists_nothing_even_with_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed ``ps`` proves nothing. Read as a table, its empty or partial
    output made a live orphan group look already exited, so the sweep skipped
    the kill without reporting it."""
    real_run = subprocess.run

    def failing_ps(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        script = "import sys; print('  12   12 /bin/worker --settings /x'); sys.exit(1)"
        return real_run([sys.executable, "-I", "-c", script], *args, **kwargs)

    monkeypatch.setattr(ownership.subprocess, "run", failing_ps)
    assert ownership.process_table() is None


def test_process_table_parsing_skips_malformed_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    output = "  12   12 /bin/worker --settings /x\n  13   12\n junk line\n\n  14 nope cmd\n"
    monkeypatch.setattr(
        ownership.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=output, stderr=""),
    )
    assert ownership.process_table() == [(12, 12, "/bin/worker --settings /x"), (13, 12, "")]


def test_command_proof_needs_the_runs_own_path(tmp_path: Path) -> None:
    root = tmp_path / "rt" / "abc"
    run_dir = tmp_path / "repo" / ".dobby" / "runs" / "abc"
    assert ownership.command_proves_run(f"agy --settings {root}/settings.json", root, run_dir)
    assert ownership.command_proves_run(f"codex --output-last-message {run_dir}/last_message.txt", root, None) is False
    assert ownership.command_proves_run(f"codex --output-last-message {run_dir}/last_message.txt", root, run_dir)
    # A sibling whose name merely starts with the same characters is not proof.
    assert ownership.command_proves_run(f"agy --settings {root}x/settings.json", root, run_dir) is False
    assert ownership.command_proves_run("sleep 60", root, run_dir) is False


# ------------------------------------------------------- concurrent sweepers


def test_concurrent_sweepers_each_orphan_is_handled_once(home: Path, base: Path, repo: Path) -> None:
    specs = [_spec(repo) for _ in range(6)]
    for spec in specs:
        _placeholder(spec)
        _orphan(home, spec)
    reports: list[ownership.SweepReport] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(3)

    def sweep() -> None:
        barrier.wait()
        try:
            reports.append(ownership.sweep_private_runtimes(base))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=sweep) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == []
    assert list(base.iterdir()) == []
    assert sorted(root for report in reports for root in report.removed) == sorted(
        base / spec.artifacts.run_dir.name for spec in specs
    )
    assert all(report.left == [] for report in reports)
    for spec in specs:
        assert _result(spec)["summary"] == ownership.INTERRUPTED_SUMMARY


def test_the_startup_sweep_runs_in_a_daemon_thread(home: Path, base: Path) -> None:
    root = _orphan(home, task_id="startup")

    thread = ownership.start_startup_sweep(base)
    thread.join(timeout=30)

    assert thread.daemon is True and thread.name == "dobby-runtime-sweep"
    assert not root.exists()


# ------------------------------------------------------- kept sessions


def _kept_session(base: Path, name: str, *, expires_at: float) -> Path:
    """A continue_run store, as ``retained_sessions.retain`` leaves one."""
    store = base / RETAINED_SESSIONS_DIRNAME / name
    (store / "data" / "sessions").mkdir(parents=True)
    (store / ".lock").write_text("", encoding="utf-8")
    (store / "session.json").write_text(
        json.dumps({
            "format": 1, "task_id": name, "provider": "codex", "tool": "plan", "model": "gpt-x",
            "reasoning_effort": "medium", "session_id": "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b",
            "repo_root": "/repo", "extra_roots": [], "agents": [], "created_at": expires_at - 10,
            "expires_at": expires_at,
        }),
        encoding="utf-8",
    )
    return store


@pytest.mark.parametrize("lockless", [True, False])
@pytest.mark.parametrize("dirname", [RETAINED_SESSIONS_DIRNAME, GEMINI_SESSIONS_DIRNAME])
def test_the_kept_sessions_directories_are_never_taken_for_runtimes(base: Path, lockless: bool, dirname: str) -> None:
    sessions = base / dirname
    sessions.mkdir(parents=True)
    if not lockless:
        (sessions / ownership.LOCK_FILENAME).write_text("", encoding="utf-8")
    _age(sessions, ownership.LOCKLESS_GRACE_SECONDS + 600)

    report = ownership.sweep_private_runtimes(base)

    assert report == ownership.SweepReport()
    assert sessions.is_dir()


def test_the_startup_sweep_removes_expired_kept_sessions_and_keeps_live_ones(home: Path, base: Path) -> None:
    orphan = _orphan(home, task_id="startup")
    expired = _kept_session(base, "expired", expires_at=time.time() - 1)
    live = _kept_session(base, "live", expires_at=time.time() + 3600)

    ownership.start_startup_sweep(base).join(timeout=30)

    assert not orphan.exists() and not os.path.lexists(expired)
    assert (live / "session.json").exists()


def test_a_failing_kept_session_sweep_only_logs(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dobby_subagent_mcp import retained_sessions

    def explode(_base: Path, **_kwargs: object) -> None:
        raise RuntimeError("sessions boom")

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("dobby-test-session-sweep")
    logger.propagate = False
    handler = _Collect()
    logger.addHandler(handler)
    monkeypatch.setattr(retained_sessions, "sweep", explode)
    try:
        ownership.start_startup_sweep(base, logger=logger).join(timeout=10)
    finally:
        logger.removeHandler(handler)
    assert any(record.exc_info and "sessions boom" in str(record.exc_info[1]) for record in records)


_KEPT_DIRNAMES = [
    RETAINED_SESSIONS_DIRNAME,
    GEMINI_SESSIONS_DIRNAME,
    NO_REPO_SESSIONS_DIRNAME,
    NO_REPO_RUNS_DIRNAME,
]


@pytest.mark.parametrize("dirname", _KEPT_DIRNAMES)
def test_no_run_can_take_the_kept_sessions_name(home: Path, dirname: str) -> None:
    from dobby_subagent_mcp.errors import RunnerError

    with pytest.raises(RunnerError, match="reserved for kept sessions"):
        private_runtime_root(dirname, user_home=home)
    assert not os.path.lexists(paths_module.private_runtime_base(home) / dirname)


@pytest.mark.parametrize("dirname", _KEPT_DIRNAMES)
def test_the_runtime_sweep_neither_removes_nor_reports_what_is_kept_beside_the_runtimes(
    base: Path, dirname: str
) -> None:
    kept = base / dirname / "run-1"
    kept.mkdir(parents=True)
    _age(base / dirname, ownership.LOCKLESS_GRACE_SECONDS + 60)

    report = ownership.sweep_private_runtimes(base)

    assert kept.is_dir()
    assert report.left == [] and report.young == [] and report.removed == []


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
