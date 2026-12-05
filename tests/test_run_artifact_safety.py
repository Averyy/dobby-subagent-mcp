"""Run artifacts a worker can tamper with.

A mutating worker can write ``<repo>/.dobby/runs/<task id>``, so these tests
plant what such a worker could: a FIFO, a symlink out of the repository, an
oversized sparse file, a replaced run directory. Every read of a planted file
must neither block (a FIFO used to freeze the whole server), follow a link,
nor read without bound, and nothing Dobby writes may land outside the
directory it created.

A call that could block on a planted FIFO runs through ``_without_blocking``:
a correct read returns at once, so the generous timeout is never reached
under load, and a regression fails the test instead of hanging the suite.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import TypeVar

import pytest

from dobby_subagent_mcp import fsutil
from dobby_subagent_mcp import repo_state
from dobby_subagent_mcp import reverse_engineer_details
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.background_runs import BackgroundRunManager
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.finalize import blocked_response
from dobby_subagent_mcp.models import (
    AsyncRunState,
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
    WorkerResult,
)
from dobby_subagent_mcp.paths import (
    RunDirectoryError,
    create_run_artifacts,
    read_run_artifact,
    write_run_artifact,
)
from dobby_subagent_mcp.result_contract import write_salvage_last_message
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import ActiveRun, DobbyRunner

from fake_process import StreamingFake


T = TypeVar("T")
_SECRET = "TOP-SECRET-OUTSIDE-THE-REPOSITORY"
_MIB = 1024 * 1024


@pytest.fixture(autouse=True)
def _in_process_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshots without the helper process, which the fake ``codex exec`` would intercept."""

    async def capture(
        repo_root: Path, _deadline: float, *, include_head: bool, use_metadata_fingerprints: bool, protected_roots=(),
        temp_roots=(),
    ):
        return repo_state._build_repo_snapshot(
            repo_root,
            include_head=include_head,
            use_metadata_fingerprints=use_metadata_fingerprints,
            protected_roots=protected_roots,
            temp_roots=temp_roots,
        )

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", capture)


@pytest.fixture(autouse=True)
def _file_based_codex_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (codex_home / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))


def _release(fifos: tuple[Path, ...]) -> None:
    """Open each FIFO's other end once, so an open() stuck waiting on it returns."""
    for fifo in fifos:
        for flags in (os.O_WRONLY | os.O_NONBLOCK, os.O_RDONLY | os.O_NONBLOCK):
            with suppress(OSError):
                os.close(os.open(fifo, flags | os.O_NOFOLLOW))


def _without_blocking(
    call: Callable[[], T], *fifos: Path, planted: list[Path] | None = None, timeout: float = 10.0
) -> T:
    """``call()``, failing rather than hanging if it is still running after ``timeout``.

    ``fifos``, and whatever ``planted`` holds by then, are released before the
    failure, so a thread stuck opening one ends instead of keeping the test
    process alive.
    """
    outcome: dict[str, object] = {}

    def target() -> None:
        try:
            outcome["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the test's thread
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        for _ in range(100):
            _release((*fifos, *(planted or ())))
            thread.join(0.1)
            if not thread.is_alive():
                break
        pytest.fail(f"still blocked after {timeout} s on a planted FIFO")
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome["value"]  # type: ignore[return-value]


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo.resolve()


def _secret(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir(exist_ok=True)
    secret = outside / "secret.txt"
    secret.write_text(_SECRET + "\n", encoding="utf-8")
    return secret


def _spec(repo: Path, tool: ToolName = ToolName.PLAN) -> ResolvedInvocation:
    return ResolvedInvocation(
        tool=tool,
        request=InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="p"),
        requested_timeout_seconds=600,
        repo_root=repo,
        provider=Provider.CODEX,
        model="gpt-x",
        reasoning_effort="medium",
        sandbox_roots=[repo],
        writable_roots=[repo],
        artifacts=create_run_artifacts(repo),
    )


def _worker_result(summary: str = "done") -> WorkerResult:
    return WorkerResult(
        summary=summary,
        completeness=Completeness.FULL,
        important_facts=[],
        next_steps=[],
        files_changed=[],
        warnings=[],
    )


def _runner() -> DobbyRunner:
    assets_root = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets"
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )


def _sparse(path: Path, size: int) -> Path:
    with path.open("wb") as handle:
        handle.truncate(size)
    return path


# ------------------------------------------------------------- the safe reader


def test_a_planted_fifo_is_reported_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "stdout.log"
    os.mkfifo(fifo)

    read = _without_blocking(lambda: fsutil.read_regular_file(fifo, max_bytes=_MIB), fifo)

    assert read.data is None
    assert read.issue == f"{fifo} is not a regular file; Dobby did not read it."


@pytest.mark.parametrize("target", ["secret", "/dev/zero", "missing"])
def test_a_symlink_is_never_followed(tmp_path: Path, target: str) -> None:
    link = tmp_path / "stderr.log"
    link.symlink_to(_secret(tmp_path) if target == "secret" else Path(target if target != "missing" else tmp_path / "x"))

    read = _without_blocking(lambda: fsutil.read_regular_file(link, max_bytes=_MIB))

    assert read.data is None
    assert read.issue == f"{link} is a symbolic link; Dobby did not follow it."


def test_a_device_or_directory_is_not_read(tmp_path: Path) -> None:
    for path in (Path("/dev/zero"), tmp_path):
        read = _without_blocking(lambda path=path: fsutil.read_regular_file(path, max_bytes=_MIB))
        assert read.data is None and read.issue is not None and not read.too_large


def test_a_missing_file_is_missing_not_unreadable(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")

    for path in (tmp_path / "absent", tmp_path / "file" / "below-a-file"):
        assert fsutil.read_regular_file(path, max_bytes=_MIB) == fsutil.FileRead(None)


def test_the_cap_is_inclusive_and_an_oversized_file_is_not_read(tmp_path: Path) -> None:
    exact = tmp_path / "exact"
    exact.write_bytes(b"x" * 10)

    assert fsutil.read_regular_file(exact, max_bytes=10) == fsutil.FileRead(b"x" * 10)
    over = fsutil.read_regular_file(exact, max_bytes=9)
    assert over == fsutil.FileRead(None, f"{exact} is larger than 9 bytes; Dobby did not read it.", too_large=True)


def test_a_huge_sparse_file_is_refused_from_its_size_alone(tmp_path: Path) -> None:
    huge = _sparse(tmp_path / "result.json", 64 * 1024 * _MIB)

    read = _without_blocking(lambda: fsutil.read_regular_file(huge, max_bytes=_MIB))

    assert read.data is None and read.too_large
    assert read.issue == f"{huge} is larger than 1 MiB; Dobby did not read it."


def test_keep_tail_reads_only_whole_lines_from_the_end(tmp_path: Path) -> None:
    log = tmp_path / "stdout.log"
    log.write_bytes(b"first\nsecond\nthird\n")

    read = fsutil.read_regular_file(log, max_bytes=9, keep_tail=True)

    assert read.data == b"third\n"
    assert read.too_large and read.issue == f"{log} is larger than 9 bytes; Dobby read only its end."
    # A tail with no line boundary holds only part of a line: nothing.
    assert fsutil.read_regular_file(log, max_bytes=4, keep_tail=True).data == b""
    assert fsutil.read_regular_file(log, max_bytes=100, keep_tail=True) == fsutil.FileRead(b"first\nsecond\nthird\n")


def test_a_read_relative_to_a_directory_descriptor(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        read = fsutil.read_regular_file("a.txt", max_bytes=_MIB, dir_fd=fd, label="labelled")
        unreadable = fsutil.read_regular_file(".", max_bytes=_MIB, dir_fd=fd, label="labelled")
    finally:
        os.close(fd)

    assert read == fsutil.FileRead(b"hello")
    assert unreadable.issue == "labelled is not a regular file; Dobby did not read it."


# ---------------------------------------------------- run directory artifacts


def test_a_run_directory_swapped_for_a_symlink_is_never_written_through(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    artifacts = create_run_artifacts(repo)
    outside = _secret(tmp_path).parent
    shutil.rmtree(artifacts.run_dir)
    artifacts.run_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(RunDirectoryError, match="no longer a real directory") as raised:
        write_run_artifact(artifacts, artifacts.result_json, b"{}")
    read = read_run_artifact(artifacts, artifacts.stderr_log, max_bytes=_MIB)

    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]
    assert read.data is None and "no longer a real directory" in (read.issue or "")
    # The reason is the bare system message (macOS reports ENOTDIR, Linux
    # ELOOP), not the exception's text with its errno and path.
    reasons = {f"({os.strerror(errno.ENOTDIR)});", f"({os.strerror(errno.ELOOP)});"}
    assert any(reason in str(raised.value) for reason in reasons), str(raised.value)
    assert "[Errno" not in str(raised.value)


def test_a_run_directory_replaced_by_another_directory_is_refused(tmp_path: Path) -> None:
    """Moved aside and replaced by a real directory: same path, not the directory Dobby created."""
    repo = _repo(tmp_path)
    artifacts = create_run_artifacts(repo)
    artifacts.run_dir.rename(repo / "moved-aside")
    artifacts.run_dir.mkdir()

    with pytest.raises(RunDirectoryError, match="not the directory Dobby created"):
        write_run_artifact(artifacts, artifacts.result_json, b"{}")

    assert list(artifacts.run_dir.iterdir()) == []


@pytest.mark.parametrize("planted", ["symlink", "fifo", "hardlink"])
def test_an_artifact_write_replaces_whatever_was_planted_without_opening_it(tmp_path: Path, planted: str) -> None:
    repo = _repo(tmp_path)
    artifacts = create_run_artifacts(repo)
    secret = _secret(tmp_path)
    target = artifacts.result_json
    if planted == "symlink":
        target.symlink_to(secret)
    elif planted == "fifo":
        os.mkfifo(target)
    else:
        os.link(secret, target)

    _without_blocking(lambda: write_run_artifact(artifacts, target, b'{"ok": true}\n'), target)

    assert target.read_bytes() == b'{"ok": true}\n' and not target.is_symlink()
    assert secret.read_text(encoding="utf-8") == _SECRET + "\n"
    assert sorted(path.name for path in artifacts.run_dir.iterdir()) == ["result.json"]


def test_artifacts_must_belong_to_the_run_directory(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))

    with pytest.raises(ValueError, match="not an artifact"):
        write_run_artifact(artifacts, tmp_path / "result.json", b"{}")


@pytest.mark.parametrize("planted", ["fifo", "symlink", "file"])
def test_worker_logs_are_created_fresh_never_opened(tmp_path: Path, planted: str) -> None:
    """A FIFO planted where a log goes used to block opening it for writing."""
    secret = _secret(tmp_path)
    log = tmp_path / "stdout.log"
    if planted == "fifo":
        os.mkfifo(log)
    elif planted == "symlink":
        log.symlink_to(secret)
    else:
        log.write_text("left by a worker", encoding="utf-8")

    with pytest.raises(RunnerError, match="already existed"):
        _without_blocking(lambda: runner_module._open_log(log), log)

    assert secret.read_text(encoding="utf-8") == _SECRET + "\n"


def test_a_worker_log_is_created_owner_only(tmp_path: Path) -> None:
    handle = runner_module._open_log(tmp_path / "stderr.log")
    handle.close()

    assert (tmp_path / "stderr.log").stat().st_mode & 0o777 == 0o600


def test_the_worker_logs_are_read_safely_and_say_why_not(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    os.mkfifo(artifacts.stdout_log)
    artifacts.stderr_log.symlink_to(_secret(tmp_path))

    stdout, stderr, issues = _without_blocking(
        lambda: runner_module._read_worker_logs(artifacts), artifacts.stdout_log
    )

    assert (stdout, stderr) == ("", "")
    assert issues == [
        f"{artifacts.stdout_log} is not a regular file; Dobby did not read it.",
        f"{artifacts.stderr_log} is a symbolic link; Dobby did not follow it.",
    ]


def test_logs_from_a_replaced_run_directory_report_it_once(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    shutil.rmtree(artifacts.run_dir)
    artifacts.run_dir.symlink_to(_secret(tmp_path).parent, target_is_directory=True)

    stdout, stderr, issues = runner_module._read_worker_logs(artifacts)

    assert (stdout, stderr) == ("", "")
    assert len(issues) == 1 and "no longer a real directory" in issues[0]


def test_an_oversized_log_keeps_its_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    artifacts.stdout_log.write_bytes(b"x" * 100 + b"\n" + b'{"type":"last"}\n')
    artifacts.stderr_log.write_bytes(b"fine\n")
    monkeypatch.setattr(runner_module, "LOG_MAX_BYTES", 20)

    stdout, stderr, issues = runner_module._read_worker_logs(artifacts)

    assert (stdout, stderr) == ('{"type":"last"}\n', "fine\n")
    assert issues == [f"{artifacts.stdout_log} is larger than 20 bytes; Dobby read only its end."]


@pytest.mark.parametrize("planted", ["fifo", "symlink", "oversized"])
def test_codex_last_message_that_is_not_a_regular_file_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planted: str
) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    path = artifacts.last_message_txt
    if planted == "fifo":
        os.mkfifo(path)
    elif planted == "symlink":
        valid = tmp_path / "valid.json"
        valid.write_text(_worker_result(_SECRET).model_dump_json(by_alias=True), encoding="utf-8")
        path.symlink_to(valid)
    else:
        path.write_text(_worker_result().model_dump_json(by_alias=True), encoding="utf-8")
        monkeypatch.setattr(codex_worker_module, "MESSAGE_MAX_BYTES", 8)

    # Even for a run that ended badly: only tampering leaves one.
    for allow_missing in (False, True):
        with pytest.raises(RunnerError, match="last message artifact could not be read"):
            _without_blocking(
                lambda allow_missing=allow_missing: codex_worker_module.load_worker_result(
                    artifacts, allow_missing=allow_missing
                ),
                path,
            )


def test_codex_last_message_that_is_not_utf8_is_invalid_output(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    artifacts.last_message_txt.write_bytes(b'{"summary": "\xff"}')

    with pytest.raises(RunnerError, match="not UTF-8"):
        codex_worker_module.load_worker_result(artifacts, allow_missing=False)
    assert codex_worker_module.load_worker_result(artifacts, allow_missing=True) is None


def test_a_recorded_last_message_replaces_a_planted_link_and_keeps_a_real_one(tmp_path: Path) -> None:
    secret = _secret(tmp_path)
    linked = create_run_artifacts(_repo(tmp_path))
    linked.last_message_txt.symlink_to(secret)

    write_salvage_last_message(linked, _worker_result("recorded"))

    assert secret.read_text(encoding="utf-8") == _SECRET + "\n"
    assert not linked.last_message_txt.is_symlink()
    assert json.loads(linked.last_message_txt.read_text(encoding="utf-8"))["summary"] == "recorded"

    kept = create_run_artifacts(linked.run_dir.parents[2])
    kept.last_message_txt.write_text("the worker's own", encoding="utf-8")
    write_salvage_last_message(kept, _worker_result("recorded"))
    assert kept.last_message_txt.read_text(encoding="utf-8") == "the worker's own"

    empty = create_run_artifacts(linked.run_dir.parents[2])
    empty.last_message_txt.write_text(" \n", encoding="utf-8")
    write_salvage_last_message(empty, _worker_result("recorded"))
    assert json.loads(empty.last_message_txt.read_text(encoding="utf-8"))["summary"] == "recorded"


def test_a_recorded_last_message_is_skipped_in_a_replaced_run_directory(tmp_path: Path) -> None:
    artifacts = create_run_artifacts(_repo(tmp_path))
    outside = _secret(tmp_path).parent
    shutil.rmtree(artifacts.run_dir)
    artifacts.run_dir.symlink_to(outside, target_is_directory=True)

    write_salvage_last_message(artifacts, _worker_result())

    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]


def test_a_planted_result_fifo_never_blocks_a_stop(tmp_path: Path) -> None:
    spec = _spec(_repo(tmp_path))
    os.mkfifo(spec.artifacts.result_json)
    runner = _runner()

    assert _without_blocking(lambda: runner_module._result_is_final(spec.artifacts), spec.artifacts.result_json) is False
    finalized = _without_blocking(
        lambda: runner.finalize_stopped_run(ActiveRun(spec=spec, task=None), "Stopped."), spec.artifacts.result_json
    )

    assert finalized is True
    result = ToolResponse.model_validate_json(spec.artifacts.result_json.read_bytes())
    assert result.stop_reason == StopReason.CANCELLED and result.result_state == ResultArtifactState.FINAL


# ------------------------------------------------------------- get_run / list


@pytest.mark.parametrize("planted", ["fifo", "symlink", "oversized"])
def test_get_run_reports_a_result_it_will_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planted: str
) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo)
    runner = _runner()
    runner._persist_request(spec)
    path = spec.artifacts.result_json
    if planted == "fifo":
        os.mkfifo(path)
        expected = f"{path} is not a regular file; Dobby did not read it."
    elif planted == "symlink":
        forged = tmp_path / "forged.json"
        forged.write_text(
            blocked_response(spec, _SECRET, stop_reason=StopReason.END_TURN).model_dump_json(), encoding="utf-8"
        )
        path.symlink_to(forged)
        expected = f"{path} is a symbolic link; Dobby did not follow it."
    else:
        path.write_text(blocked_response(spec, "real", stop_reason=StopReason.ERROR).model_dump_json(), encoding="utf-8")
        monkeypatch.setattr(background_runs_module_path(), "RESULT_MAX_BYTES", 16)
        expected = f"{path} is larger than 16 bytes; Dobby did not read it."
    manager = BackgroundRunManager(runner)

    lookup = _without_blocking(lambda: manager.get(repo, spec.artifacts.run_dir.name), path)
    listed = _without_blocking(lambda: manager.list(repo), path)

    assert lookup.state == AsyncRunState.UNKNOWN and lookup.result is None
    assert lookup.warnings == ["Result artifact is missing or unreadable.", expected]
    # What request.json says survives: the tool and the provider that ran it.
    assert (lookup.tool, lookup.provider) == (ToolName.PLAN, Provider.CODEX)
    assert _SECRET not in lookup.model_dump_json()
    assert [run.state for run in listed.runs] == [AsyncRunState.UNKNOWN]


def background_runs_module_path():  # type: ignore[no-untyped-def]
    from dobby_subagent_mcp import background_runs

    return background_runs


@pytest.mark.parametrize("request_json", ["fifo", "not-an-object", "no-resolved", "unknown-provider"])
def test_an_unreadable_or_odd_request_names_no_tool_or_provider(tmp_path: Path, request_json: str) -> None:
    repo = _repo(tmp_path)
    spec = _spec(repo)
    path = spec.artifacts.request_json
    if request_json == "fifo":
        os.mkfifo(path)
    elif request_json == "not-an-object":
        path.write_text("[1, 2]", encoding="utf-8")
    elif request_json == "no-resolved":
        path.write_text(json.dumps({"tool": "plan", "resolved": "codex"}), encoding="utf-8")
    else:
        path.write_text(json.dumps({"tool": "nope", "resolved": {"provider": "nope"}}), encoding="utf-8")

    lookup = _without_blocking(lambda: BackgroundRunManager(_runner()).get(repo, spec.artifacts.run_dir.name), path)

    assert lookup.state == AsyncRunState.UNKNOWN
    assert lookup.provider is None
    assert lookup.tool == (ToolName.PLAN if request_json == "no-resolved" else None)


def test_a_background_failure_ignores_a_planted_result(tmp_path: Path) -> None:
    spec = _spec(_repo(tmp_path))
    os.mkfifo(spec.artifacts.result_json)
    response = blocked_response(spec, "Background run failed: boom", stop_reason=StopReason.ERROR)

    merged = _without_blocking(
        lambda: BackgroundRunManager._with_persisted_failure_detail(spec, response), spec.artifacts.result_json
    )

    assert merged == response


# ------------------------------------------------------------ other readers


def test_logged_events_are_bounded_and_never_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fifo = tmp_path / "events.jsonl"
    os.mkfifo(fifo)
    details = _without_blocking(lambda: reverse_engineer_details.interrupted_run_ghidra_details(fifo), fifo)
    assert details.ghidra is not None and details.ghidra.mode == GhidraUsageMode.NO_ACTIVITY

    monkeypatch.setattr(reverse_engineer_details, "LOG_MAX_BYTES", _MIB)
    huge = _sparse(tmp_path / "huge.jsonl", 64 * 1024 * _MIB)
    last = {"type": "tool_call", "toolCallId": "c", "title": "ghidra.decompile_function", "status": "completed"}
    with huge.open("ab") as handle:
        handle.write(b"\n" + json.dumps(last).encode() + b"\n")

    details = reverse_engineer_details.interrupted_run_ghidra_details(huge)
    assert details.ghidra is not None and details.ghidra.mcp_calls == ["decompile_function"]


def test_a_failed_runs_oversized_event_log_still_shows_its_last_ghidra_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(_repo(tmp_path), ToolName.REVERSE_ENGINEER).model_copy(update={"ghidra_available": True})
    last = {"type": "tool_call", "toolCallId": "c", "title": "ghidra.decompile_function", "status": "completed"}
    spec.artifacts.events_jsonl.write_bytes(b"x" * 1000 + b"\n" + json.dumps(last).encode() + b"\n")
    monkeypatch.setattr(reverse_engineer_details, "LOG_MAX_BYTES", 400)

    details = reverse_engineer_details.reverse_engineer_failure_details(spec, launched=True)

    assert details is not None and details.ghidra is not None
    assert details.ghidra.mode == GhidraUsageMode.DIRECT_MCP
    assert details.ghidra.mcp_calls == ["decompile_function"]


@pytest.mark.parametrize("planted", ["fifo", "sparse", "symlink"])
def test_diff_capture_never_waits_on_or_exhausts_memory_for_a_planted_file(tmp_path: Path, planted: str) -> None:
    repo = _repo(tmp_path)
    path = repo / "changed.txt"
    if planted == "fifo":
        os.mkfifo(path)
    elif planted == "sparse":
        _sparse(path, 64 * 1024 * _MIB)
    else:
        path.symlink_to(_secret(tmp_path))

    after = _without_blocking(lambda: repo_state._read_post_run_text(repo, "changed.txt"), path)
    before = _without_blocking(lambda: repo_state._capture_pre_run_contents(repo, ["changed.txt"]), path)

    assert after == (None, True)
    assert before == ({"changed.txt": None} if planted == "sparse" else {})


def test_diff_capture_still_reads_text_and_reports_deleted_and_binary_files(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "text.txt").write_text("hello\n", encoding="utf-8")
    (repo / "binary.bin").write_bytes(b"\x00\x01")

    assert repo_state._read_post_run_text(repo, "text.txt") == ("hello\n", False)
    assert repo_state._read_post_run_text(repo, "deleted.txt") == (None, False)
    assert repo_state._read_post_run_text(repo, "binary.bin") == (None, True)
    assert repo_state._capture_pre_run_contents(repo, ["text.txt", "binary.bin", "deleted.txt"]) == {
        "text.txt": "hello\n",
        "binary.bin": None,
    }


# ------------------------------------------------------------- whole runs


def _fake_codex(
    monkeypatch: pytest.MonkeyPatch,
    tamper: Callable[[Path], None],
    *,
    returncode: int,
    last_message: str | None,
    launched: list[str] | None = None,
) -> None:
    """``codex exec`` that writes its last message, then tampers with its run directory before exiting."""

    class FakeCodex(StreamingFake):
        def __init__(self, run_dir: Path) -> None:
            self.returncode: int | None = None
            self._run_dir = run_dir

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            tamper(self._run_dir)
            self.returncode = returncode
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

        def terminate(self) -> None:
            self.returncode = -15

    async def fake_exec(*args, **_kwargs):  # type: ignore[no-untyped-def]
        if launched is not None:
            launched.append(args[0])
        output = Path(args[args.index("--output-last-message") + 1])
        if last_message is not None:
            output.write_text(last_message, encoding="utf-8")
        return FakeCodex(output.parent)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)


def test_a_worker_that_plants_a_fifo_and_a_link_in_its_logs_cannot_freeze_or_read_through_dobby(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reproduced report: stdout.log made a FIFO froze the server; stderr.log
    linked out of the repository copied that file into the summary."""
    repo = _repo(tmp_path)
    secret = _secret(tmp_path)
    planted: list[Path] = []

    def tamper(run_dir: Path) -> None:
        stdout_log, stderr_log = run_dir / "stdout.log", run_dir / "stderr.log"
        stdout_log.unlink()
        os.mkfifo(stdout_log)
        stderr_log.unlink()
        stderr_log.symlink_to(secret)
        planted.append(stdout_log)

    _fake_codex(monkeypatch, tamper, returncode=1, last_message=None)
    request = InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="inspect")

    def run() -> ToolResponse:
        return asyncio.run(_runner().run(ToolName.PLAN, request))

    # A whole (fake) run, snapshots included: a longer bound than a single read's.
    response = _without_blocking(run, planted=planted, timeout=60.0)

    run_dir = Path(response.artifact_paths["run_dir"])
    assert response.status == RunStatus.ERROR
    assert response.summary == "Codex exited with status 1"
    assert f"{run_dir / 'stdout.log'} is not a regular file; Dobby did not read it." in response.warnings
    assert f"{run_dir / 'stderr.log'} is a symbolic link; Dobby did not follow it." in response.warnings
    assert _SECRET not in response.model_dump_json()
    assert _SECRET not in (run_dir / "result.json").read_text(encoding="utf-8")


def test_a_worker_that_swaps_its_run_directory_for_a_link_fails_the_run_and_nothing_is_written_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    outside = _secret(tmp_path).parent

    def tamper(run_dir: Path) -> None:
        shutil.rmtree(run_dir)
        run_dir.symlink_to(outside, target_is_directory=True)

    _fake_codex(monkeypatch, tamper, returncode=0, last_message=_worker_result().model_dump_json(by_alias=True))

    response = asyncio.run(
        _runner().run(ToolName.PLAN, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="p"))
    )

    run_dir = Path(response.artifact_paths["run_dir"])
    assert response.status == RunStatus.ERROR and response.stop_reason == StopReason.ERROR
    assert response.completeness == Completeness.BLOCKED
    assert response.summary.startswith(f"Run directory {run_dir} is no longer a real directory")
    assert response.warnings[0] == response.summary
    # Neither result.json nor a recorded last message went through the link.
    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]
    assert run_dir.is_symlink()


def test_a_worker_that_swaps_its_run_directory_as_it_starts_cannot_redirect_its_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The logs exist before the worker does, so a swap at its first instant finds nothing left to redirect."""
    repo = _repo(tmp_path)
    outside = _secret(tmp_path).parent
    at_spawn: list[str] = []

    class Exited(StreamingFake):
        def __init__(self) -> None:
            self.returncode: int | None = None

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            self.returncode = 0
            return (b"", b"")

        def kill(self) -> None:
            self.returncode = -9

    async def swapping_exec(*args, **_kwargs):  # type: ignore[no-untyped-def]
        run_dir = Path(args[args.index("--output-last-message") + 1]).parent
        at_spawn.extend(sorted(path.name for path in run_dir.iterdir() if path.suffix in (".log", ".jsonl")))
        run_dir.rename(tmp_path / "moved-run-dir")
        run_dir.symlink_to(outside, target_is_directory=True)
        return Exited()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", swapping_exec)

    response = asyncio.run(
        _runner().run(ToolName.PLAN, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="p"))
    )

    assert at_spawn == ["events.jsonl", "stderr.log", "stdout.log"]
    assert response.status == RunStatus.ERROR
    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]


def test_a_run_directory_replaced_before_launch_launches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    outside = _secret(tmp_path).parent
    launched: list[str] = []
    _fake_codex(monkeypatch, lambda _run_dir: None, returncode=0, last_message=None, launched=launched)

    async def swap_then_accept(*_args, **_kwargs) -> None:
        run_dir = next((repo / ".dobby" / "runs").iterdir())
        shutil.rmtree(run_dir)
        run_dir.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", swap_then_accept)

    response = asyncio.run(
        _runner().run(ToolName.PLAN, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="p"))
    )

    assert launched == []
    assert response.status == RunStatus.ERROR
    assert "is no longer a real directory" in response.summary
    # A replaced run directory is not a sandbox problem.
    assert response.sandbox_violations == []
    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]


def test_a_run_directory_replaced_before_the_run_starts_is_reported(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    runner = _runner()
    spec = runner.prepare(ToolName.PLAN, InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-x", prompt="p"))
    spec.artifacts.run_dir.rename(repo / "moved-aside")
    spec.artifacts.run_dir.mkdir()

    response = asyncio.run(runner.run_resolved(spec))

    assert response.status == RunStatus.ERROR
    assert response.summary.startswith(f"Run directory {spec.artifacts.run_dir} is not the directory Dobby created")
    assert response.sandbox_violations == []
    assert list(spec.artifacts.run_dir.iterdir()) == []
