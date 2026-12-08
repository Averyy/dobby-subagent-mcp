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
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import TypeVar

import pytest

from dobby_subagent_mcp import fsutil
from dobby_subagent_mcp import repo_state
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp.models import (
    Completeness,
    InvocationRequest,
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
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import DobbyRunner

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


# ------------------------------------------------------------- get_run / list


# ------------------------------------------------------------ other readers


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
