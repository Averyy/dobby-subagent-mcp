"""Tests for the codex-JSONL → ACP streaming progress pipeline."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import dobby_subagent_mcp.jsonl as jsonl_module
import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp.jsonl import parse_jsonl_chunk
from dobby_subagent_mcp.repo_state import (
    _build_repo_snapshot,
)


# --- mapper unit tests ----------------------------------------------------


# --- end-to-end: events.jsonl artifact ------------------------------------


@pytest.fixture(autouse=True)
def stub_snapshot_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_capture(
        repo_root: Path, deadline: float, *, include_head: bool, use_metadata_fingerprints: bool, protected_roots=(),
        temp_roots=(),
    ):
        _ = deadline
        return _build_repo_snapshot(
            repo_root,
            include_head=include_head,
            use_metadata_fingerprints=use_metadata_fingerprints,
            protected_roots=protected_roots,
            temp_roots=temp_roots,
        )

    monkeypatch.setattr("dobby_subagent_mcp.runner._capture_repo_snapshot_with_deadline", fake_capture)


@pytest.fixture(autouse=True)
def writable_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_home = tmp_path / "codex-home"
    (codex_home / "sessions").mkdir(parents=True)
    (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (codex_home / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))


# --- hostile worker output and process lifecycle ---------------------------

_AGENT_EVENT = b'{"type":"item.completed","item":{"id":"m","type":"agent_message","text":"hi"}}'


def _padded_line(length: int) -> bytes:
    """A valid JSON object line (without newline) of exactly ``length`` bytes."""
    prefix, suffix = b'{"p":"', b'"}'
    return prefix + b"x" * (length - len(prefix) - len(suffix)) + suffix


@pytest.mark.parametrize("over", [0, 1])
@pytest.mark.parametrize("path", ["no_newline", "first_segment", "tail"])
def test_partial_line_carryover_is_capped_at_exactly_the_limit(
    monkeypatch: pytest.MonkeyPatch, path: str, over: int
) -> None:
    monkeypatch.setattr(jsonl_module, "MAX_PARTIAL_LINE_BYTES", 64)
    line = _padded_line(64 + over)
    if path == "no_newline":
        # The whole partial line arrives in one newline-free chunk.
        payloads, carryover = parse_jsonl_chunk(line)
        assert payloads == []
        payloads, carryover = parse_jsonl_chunk(b"\n" + _AGENT_EVENT + b"\n", carryover=carryover)
    elif path == "first_segment":
        # The line is completed by the first segment of a later chunk.
        payloads, carryover = parse_jsonl_chunk(line[:40])
        payloads, carryover = parse_jsonl_chunk(line[40:] + b"\n" + _AGENT_EVENT + b"\n", carryover=carryover)
    else:
        # The partial line is the tail after a chunk's last newline.
        payloads, carryover = parse_jsonl_chunk(_AGENT_EVENT + b"\n" + line)
        assert len(payloads) == 1
        payloads, carryover = parse_jsonl_chunk(b"\n" + _AGENT_EVENT + b"\n", carryover=carryover)
    assert carryover == b""
    expected_padding = [{"p": "x" * (64 + over - 8)}] if (over == 0 or path == "first_segment") else []
    assert [p for p in payloads if "p" in p] == expected_padding
    assert len([p for p in payloads if p.get("type") == "item.completed"]) == 1


async def _spawn_python(script: str, *args: str, start_new_session: bool = False):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=start_new_session,
    )


@pytest.mark.asyncio
async def test_a_failed_log_write_is_reported_instead_of_looking_like_a_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_pump = runner_module._pump_process_stream

    class _FullDisk:
        def write(self, _data: bytes) -> int:
            raise OSError(28, "No space left on device")

        def flush(self) -> None:
            pass

    async def pump(stream, handle, tracker=None, emitter=None):  # type: ignore[no-untyped-def]
        if emitter is not None:
            handle = _FullDisk()
        await original_pump(stream, handle, tracker, emitter)

    monkeypatch.setattr(runner_module, "_pump_process_stream", pump)
    report = runner_module._ProcessIoReport()
    process = await _spawn_python("import sys; sys.stderr.write('err'); print('out')")
    result = await runner_module._execute_process_with_streaming_logs(
        process,
        b"",
        tmp_path / "stdout.log",
        tmp_path / "stderr.log",
        30.0,
        events_jsonl=tmp_path / "events.jsonl",
        io_report=report,
        kill_process_group=False,
    )
    assert result == (0, False, False)
    assert report.pump_errors == ["stdout (OSError: [Errno 28] No space left on device)"]
    assert report.warnings("Codex") == [
        "Dobby stopped copying the worker's stdout (OSError: [Errno 28] No space left on device); "
        "its logs and results may be incomplete."
    ]


# --- clock boundaries and a failed wait ------------------------------------


def _clock(*readings: float) -> SimpleNamespace:
    """A stand-in for the runner module's ``time``: these readings in order, then the last one forever."""
    pending = list(readings)

    def monotonic() -> float:
        return pending.pop(0) if len(pending) > 1 else pending[0]

    return SimpleNamespace(monotonic=monotonic)


class _Unfinished:
    """A worker whose wait ends only after ``exits_after`` seconds, or never."""

    pid = None

    def __init__(self, exits_after: float | None = None) -> None:
        self.returncode: int | None = None
        self.exits_after = exits_after
        self.wait_cancelled = False

    async def wait(self) -> int:
        try:
            if self.exits_after is None:
                await asyncio.Event().wait()
            await asyncio.sleep(self.exits_after)
        except asyncio.CancelledError:
            self.wait_cancelled = True
            raise
        self.returncode = 0
        return 0


class _WaitFails:
    """A worker whose first wait fails while a descendant holds its stdout open."""

    pid = None
    stdin = None

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.waits = 0

    async def wait(self) -> int:
        self.waits += 1
        if self.waits == 1:
            raise RuntimeError("wait failed")
        while self.returncode is None:
            await asyncio.sleep(0.005)
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


@pytest.mark.asyncio
async def test_a_wait_that_fails_still_bounds_the_drain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a completed wait proves the pipes reached EOF. After a failed one the
    worker is stopped and its pipes drained for a bounded time, then the failure
    is raised, instead of waiting forever on a pipe a descendant holds open."""
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.1)
    worker = _WaitFails()
    started = time.monotonic()

    with pytest.raises(RuntimeError, match="^wait failed$"):
        await asyncio.wait_for(
            runner_module._execute_process_with_streaming_logs(
                worker, b"", tmp_path / "stdout.log", tmp_path / "stderr.log", 30.0, kill_process_group=False
            ),
            timeout=5.0,
        )
    assert time.monotonic() - started < 2.0
    assert worker.returncode == -15


@pytest.mark.asyncio
async def test_silence_lasting_exactly_the_threshold_is_a_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "_STALL_CHECK_INTERVAL_SECONDS", 0.001)
    terminated: list[bool] = []

    async def fake_terminate(*_args, **_kwargs) -> None:
        terminated.append(True)

    monkeypatch.setattr(runner_module, "_terminate_process", fake_terminate)
    monkeypatch.setattr(runner_module, "time", _clock(110.0))
    tracker = runner_module._StreamActivityTracker()
    tracker.last_activity = 100.0
    stall_flag = [False]

    await asyncio.wait_for(
        runner_module._monitor_process_stall(_Unfinished(), tracker, 10.0, stall_flag, timeout_flag=[False], kill_process_group=False),
        timeout=1.0,
    )

    assert stall_flag == [True]
    assert terminated == [True]


@pytest.mark.asyncio
async def test_a_live_event_drain_with_no_time_left_cancels_the_sink_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_module, "time", _clock(100.0))

    async def slow() -> str:
        await asyncio.sleep(0.2)
        return "done"

    sink = asyncio.create_task(slow())
    await asyncio.sleep(0)
    await runner_module._drain_event_sink(sink, 0.0)

    assert sink.cancelled()
