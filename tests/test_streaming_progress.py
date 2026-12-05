"""Tests for the codex-JSONL → ACP streaming progress pipeline."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest

from fake_process import StreamingFake
import dobby_subagent_mcp.jsonl as jsonl_module
import dobby_subagent_mcp.process as process_module
import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp.backends.codex.events import map_codex_chunk, map_codex_event
from dobby_subagent_mcp.jsonl import parse_jsonl_chunk
from dobby_subagent_mcp.models import InvocationRequest, ToolName
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import (
    DobbyRunner,
)
from dobby_subagent_mcp.repo_state import (
    _build_repo_snapshot,
)


# --- mapper unit tests ----------------------------------------------------


def test_mapper_handles_command_execution_started_and_completed() -> None:
    started = map_codex_event(
        {
            "type": "item.started",
            "item": {
                "id": "item_0",
                "type": "command_execution",
                "command": "/bin/zsh -lc pwd",
                "status": "in_progress",
            },
        }
    )
    assert started == {
        "type": "tool_call",
        "toolCallId": "item_0",
        "title": "/bin/zsh -lc pwd",
        "kind": "execute",
        "status": "in_progress",
        "rawInput": {"command": "/bin/zsh -lc pwd"},
    }

    completed = map_codex_event(
        {
            "type": "item.completed",
            "item": {
                "id": "item_0",
                "type": "command_execution",
                "command": "/bin/zsh -lc pwd",
                "aggregated_output": "/repo\n",
                "exit_code": 0,
                "status": "completed",
            },
        }
    )
    assert completed is not None
    assert completed["type"] == "tool_call_update"
    assert completed["toolCallId"] == "item_0"
    assert completed["status"] == "completed"
    assert completed["content"][0]["content"]["text"] == "/repo\n"


def test_mapper_reports_a_failed_command_as_failed() -> None:
    """Codex sets a command's status from its exit code (core/src/tools/events.rs)."""
    completed = map_codex_event(
        {
            "type": "item.completed",
            "item": {
                "id": "item_1",
                "type": "command_execution",
                "command": "false",
                "exit_code": 1,
                "status": "failed",
            },
        }
    )
    assert completed is not None
    assert completed["status"] == "failed"


def test_mapper_emits_agent_message_only_on_completion() -> None:
    started = map_codex_event(
        {"type": "item.started", "item": {"id": "m1", "type": "agent_message"}}
    )
    assert started is None
    completed = map_codex_event(
        {
            "type": "item.completed",
            "item": {"id": "m1", "type": "agent_message", "text": "hello world"},
        }
    )
    assert completed == {
        "type": "agent_message_chunk",
        "content": {"type": "text", "text": "hello world"},
    }


def test_mapper_drops_unknown_events() -> None:
    assert map_codex_event({"type": "thread.started", "thread_id": "abc"}) is None
    assert map_codex_event({"type": "turn.started"}) is None
    assert map_codex_event({"type": "turn.completed"}) is None
    assert map_codex_event({"type": "weird-shape"}) is None


def test_mapper_surfaces_top_level_error_event() -> None:
    """Codex emits ``{"type":"error","message":...}`` for API rejections;
    surface those as agent_message_chunk so events.jsonl records the cause."""
    event = map_codex_event(
        {"type": "error", "message": "schema rejected: missing oldText"}
    )
    assert event == {
        "type": "agent_message_chunk",
        "content": {"type": "text", "text": "schema rejected: missing oldText"},
    }


def test_mapper_surfaces_turn_failed_with_nested_error() -> None:
    event = map_codex_event(
        {"type": "turn.failed", "error": {"message": "rate_limit_exceeded"}}
    )
    assert event is not None
    assert event["type"] == "agent_message_chunk"
    assert "rate_limit_exceeded" in event["content"]["text"]


def test_chunked_jsonl_parser_handles_split_lines() -> None:
    chunk1 = b'{"type":"item.started","item":{"id":"a","type":"command_execution","command":"echo"}'
    chunk2 = b'}\n{"type":"item.completed","item":{"id":"a","type":"command_execution","command":"echo","exit_code":0}}\n'

    payloads_a, carryover = parse_jsonl_chunk(chunk1)
    assert payloads_a == []
    assert carryover == chunk1

    payloads_b, carryover2 = parse_jsonl_chunk(chunk2, carryover=carryover)
    assert len(payloads_b) == 2
    assert carryover2 == b""


def test_chunked_mapper_returns_acp_events() -> None:
    blob = (
        b'{"type":"item.started","item":{"id":"x","type":"command_execution","command":"ls"}}\n'
        b'{"type":"item.completed","item":{"id":"x","type":"command_execution","command":"ls","exit_code":0}}\n'
    )
    events, carryover = map_codex_chunk(blob)
    assert carryover == b""
    assert [event["type"] for event in events] == ["tool_call", "tool_call_update"]


def test_mapper_drops_malformed_lines() -> None:
    blob = b"not-json\n{\"type\":\"item.started\",\"item\":{\"id\":\"a\",\"type\":\"agent_message\"}}\n"
    payloads, carryover = parse_jsonl_chunk(blob)
    assert carryover == b""
    # Only the well-formed line is parsed.
    assert len(payloads) == 1


def test_mapper_emits_plan_for_todo_list() -> None:
    plan = map_codex_event(
        {
            "type": "item.started",
            "item": {
                "id": "todo",
                "type": "todo_list",
                "items": [
                    {"text": "Inspect tests", "completed": True},
                    {"text": "Write fix", "completed": False},
                ],
            },
        }
    )
    assert plan is not None
    assert plan["type"] == "plan"
    assert plan["entries"][0]["content"] == "Inspect tests"
    assert plan["entries"][0]["status"] == "completed"
    assert plan["entries"][1]["status"] == "pending"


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


def _make_repo(tmp_path: Path) -> Path:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q", str(repo_root)], check=True)
    subprocess.run(["git", "-C", str(repo_root), "config", "user.email", "t@e.com"], check=True)
    subprocess.run(["git", "-C", str(repo_root), "config", "user.name", "t"], check=True)
    (repo_root / "runner.py").write_text("", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo_root), "commit", "-q", "-m", "init"], check=True)
    return repo_root


def _make_runner(repo_root: Path) -> DobbyRunner:
    project_root = Path(__file__).resolve().parents[1]
    assets_root = project_root / "src" / "dobby_subagent_mcp" / "assets"
    return DobbyRunner(
        prompts_root=assets_root / "prompts",
        worker_schema_path=assets_root / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets_root),
    )


SAMPLE_JSONL = (
    b'{"type":"thread.started","thread_id":"t1"}\n'
    b'{"type":"item.started","item":{"id":"item_0","type":"command_execution","command":"pwd"}}\n'
    b'{"type":"item.completed","item":{"id":"item_0","type":"command_execution","command":"pwd","aggregated_output":"/repo\\n","exit_code":0}}\n'
    b'{"type":"item.completed","item":{"id":"m1","type":"agent_message","text":"final answer"}}\n'
)


class _FakeProcess(StreamingFake):
    def __init__(self, *, returncode: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr

    async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
        return (self._stdout, self._stderr)

    def kill(self) -> None:
        self.returncode = -9


@pytest.mark.asyncio
async def test_events_jsonl_is_written_for_each_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)

    payload = {
        "summary": "ok",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return _FakeProcess(stdout=SAMPLE_JSONL)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    events_path = Path(result.artifact_paths["events_jsonl"])
    assert events_path.exists()
    written = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
    assert any(event["type"] == "tool_call" for event in written)
    assert any(event["type"] == "agent_message_chunk" for event in written)


@pytest.mark.asyncio
async def test_event_sink_receives_acp_events_during_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)
    payload = {
        "summary": "ok",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    received: list[tuple[dict, int]] = []

    async def sink(event: dict, count: int) -> None:
        received.append((event, count))

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return _FakeProcess(stdout=SAMPLE_JSONL)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"), event_sink=sink)

    assert received, "sink was never called"
    types = [event["type"] for event, _ in received]
    assert "tool_call" in types
    assert "tool_call_update" in types
    counts = [count for _, count in received]
    assert counts == sorted(counts)
    assert counts[0] >= 1


@pytest.mark.asyncio
async def test_event_sink_errors_do_not_kill_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)
    payload = {
        "summary": "ok",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    async def angry_sink(event: dict, count: int) -> None:
        raise RuntimeError("client gone")

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return _FakeProcess(stdout=SAMPLE_JSONL)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(
        ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"), event_sink=angry_sink
    )
    # The run still finalizes successfully even though the sink raised.
    assert result.summary == "ok"


@pytest.mark.asyncio
async def test_wait_run_forwards_live_events_to_subscriber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subscribers registered via wait_run get live events from in-flight runs."""
    from dobby_subagent_mcp.background_runs import BackgroundRunManager

    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)
    manager = BackgroundRunManager(runner)

    payload = {
        "summary": "ok",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    # Gate the codex run so the test gets a chance to subscribe BEFORE codex
    # finishes. The fake codex blocks until ``release`` is set.
    release = asyncio.Event()

    class GatedFakeProcess(StreamingFake):
        returncode = 0

        async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
            await release.wait()
            return (SAMPLE_JSONL, b"")

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return GatedFakeProcess()

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    spec = runner.prepare(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    handle = manager.start(spec)

    received: list[tuple[dict, int, str]] = []

    async def sink(event: dict, count: int, task_id: str) -> None:
        received.append((event, count, task_id))

    # Subscribe via wait_run, then unblock the gated process.
    async def waiter():
        return await manager.wait(
            spec.repo_root,
            task_id=handle.task_id,
            task_ids=None,
            timeout_seconds=10.0,
            event_sink=sink,
        )

    wait_task = asyncio.create_task(waiter())
    # Yield once so wait_run can register its subscriber before we release.
    await asyncio.sleep(0.05)
    release.set()
    lookup = await wait_task

    # The wait completed and forwarded events.
    assert lookup.state.value == "finished"
    assert received, "wait_run forwarder produced no events"
    assert all(task_id == handle.task_id for _e, _c, task_id in received)


@pytest.mark.asyncio
async def test_codex_top_level_error_surfaces_in_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When codex --json emits a top-level error event (e.g. API rejected
    the request), the runner must surface that message instead of the
    stderr TRACE noise."""
    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)

    error_stdout = (
        b'{"type":"thread.started","thread_id":"abc"}\n'
        b'{"type":"error","message":"Invalid schema for response_format"}\n'
    )
    trace_stderr = b"2026-04-29T21:13:39.385019Z TRACE codex_api::sse::responses: unhandled\n"

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        # Don't write last_message — codex failed before producing it.
        return _FakeProcess(returncode=1, stdout=error_stdout, stderr=trace_stderr)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))

    # Summary must include the API error, not just the stderr TRACE noise.
    assert "Invalid schema" in result.summary, f"got summary: {result.summary!r}"


@pytest.mark.asyncio
async def test_no_event_sink_means_no_streaming_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs without a sink still write events.jsonl but otherwise silent."""
    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)
    payload = {
        "summary": "ok",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return _FakeProcess(stdout=SAMPLE_JSONL)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)

    result = await runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect"))
    # Run completes normally with no sink wired up.
    assert result.summary == "ok"
    events_path = Path(result.artifact_paths["events_jsonl"])
    assert events_path.exists()
    # Artifact still got events from the captured stdout.
    assert events_path.read_text().strip() != ""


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


def test_an_overlong_line_is_skipped_up_to_its_newline_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jsonl_module, "MAX_PARTIAL_LINE_BYTES", 64)
    payloads, carryover = parse_jsonl_chunk(b"x" * 65)
    assert payloads == [] and len(carryover) <= 64
    # More of the same overlong line, which itself looks like a valid event
    # once its overlong head is gone: still skipped, and nothing is buffered.
    payloads, carryover = parse_jsonl_chunk(b'{"skipped":1}', carryover=carryover)
    assert payloads == [] and len(carryover) <= 64
    payloads, carryover = parse_jsonl_chunk(b'{"skipped":2}\n{"kept":3}\n', carryover=carryover)
    assert payloads == [{"kept": 3}]
    assert carryover == b""


def test_a_32_mib_newline_free_stream_is_parsed_in_linear_time() -> None:
    chunk = b"x" * 65536
    started = time.monotonic()
    carryover = b""
    largest = 0
    for _ in range(512):
        payloads, carryover = parse_jsonl_chunk(chunk, carryover=carryover)
        assert payloads == []
        largest = max(largest, len(carryover))
    payloads, carryover = parse_jsonl_chunk(b"\n" + _AGENT_EVENT + b"\n", carryover=carryover)
    assert time.monotonic() - started < 3.0
    assert largest <= jsonl_module.MAX_PARTIAL_LINE_BYTES
    assert [p["type"] for p in payloads] == ["item.completed"]
    assert carryover == b""

    # Post-run parsing of the full text sees every line complete at once.
    started = time.monotonic()
    full = b"x" * (32 * 1024 * 1024) + b"\n" + _AGENT_EVENT + b"\n"
    payloads, _tail = parse_jsonl_chunk(full)
    assert time.monotonic() - started < 3.0
    assert [p["type"] for p in payloads] == ["item.completed"]


def test_a_deeply_nested_line_is_dropped_without_losing_its_neighbours() -> None:
    blob = _AGENT_EVENT + b"\n" + b"[" * 200000 + b"\n" + _AGENT_EVENT + b"\n"
    payloads, carryover = parse_jsonl_chunk(blob)
    assert len(payloads) == 2
    assert carryover == b""


def test_a_mapper_failure_skips_only_its_chunk(tmp_path: Path) -> None:
    seen_carryovers: list[bytes] = []

    def mapper(chunk: bytes, *, carryover: bytes = b""):
        seen_carryovers.append(carryover)
        if b"boom" in chunk:
            raise RuntimeError("mapper failed")
        return map_codex_chunk(chunk, carryover=carryover)

    with runner_module._EventEmitter(tmp_path / "events.jsonl", mapper) as emitter:
        runner_module._feed_emitter(emitter, _AGENT_EVENT + b"\n" + b'{"partial"')
        runner_module._feed_emitter(emitter, b"boom")
        runner_module._feed_emitter(emitter, _AGENT_EVENT + b"\n")
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == 2
    # The failed chunk's carryover is discarded rather than stitched onto the next.
    assert seen_carryovers == [b"", b'{"partial"', b""]


def test_events_jsonl_keeps_non_ascii_text_readable_and_is_closed_on_exit(tmp_path: Path) -> None:
    text = "café ✓ 日本語"

    def mapper(chunk: bytes, *, carryover: bytes = b""):
        return [{"type": "agent_message", "text": text}], b""

    with runner_module._EventEmitter(tmp_path / "events.jsonl", mapper) as emitter:
        handle = emitter._handle
        emitter.feed_sync(b"anything")

    assert handle is not None and handle.closed
    raw = (tmp_path / "events.jsonl").read_bytes()
    # Written as UTF-8 text, not \u escapes a reader of the file has to decode.
    assert raw == (json.dumps({"type": "agent_message", "text": text}, ensure_ascii=False) + "\n").encode("utf-8")
    assert text.encode("utf-8") in raw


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
async def test_deep_and_overlong_worker_lines_keep_later_events(tmp_path: Path) -> None:
    script = (
        "import sys\n"
        f"ev = {_AGENT_EVENT!r}\n"
        "out = sys.stdout.buffer\n"
        "out.write(ev + b'\\n'); out.write(b'[' * 200000 + b'\\n')\n"
        "for _ in range(512): out.write(b'x' * 65536)\n"
        "out.write(b'\\n' + ev + b'\\n'); out.flush()\n"
    )
    process = await _spawn_python(script)
    started = time.monotonic()
    exit_code, timeout_hit, _stall = await runner_module._execute_process_with_streaming_logs(
        process,
        b"",
        tmp_path / "stdout.log",
        tmp_path / "stderr.log",
        30.0,
        events_jsonl=tmp_path / "events.jsonl",
        kill_process_group=False,
    )
    assert time.monotonic() - started < 10.0
    assert (exit_code, timeout_hit) == (0, False)
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2
    # stdout.log keeps every byte, overlong line included.
    expected = 2 * (len(_AGENT_EVENT) + 1) + 200001 + 512 * 65536 + 1
    assert (tmp_path / "stdout.log").stat().st_size == expected


_HANGING_SINK_WORKER = (
    "import sys\n"
    f"ev = {_AGENT_EVENT.decode()!r}\n"
    "for _ in range(50): print(ev, flush=True)\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stubborn", [False, True])
async def test_an_anyio_scope_catches_its_own_cancel_while_the_sink_drains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubborn: bool
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)

    async def sink(_event: dict, _count: int) -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            if stubborn:
                with suppress(asyncio.CancelledError):
                    await asyncio.sleep(3600)
            raise

    process = await _spawn_python(_HANGING_SINK_WORKER)
    started = time.monotonic()
    result = None
    with anyio.move_on_after(0.5) as scope:
        result = await runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "stdout.log",
            tmp_path / "stderr.log",
            30.0,
            events_jsonl=tmp_path / "events.jsonl",
            event_sink=sink,
            kill_process_group=False,
        )
    assert scope.cancelled_caught
    assert result is None
    assert time.monotonic() - started < 5.0
    assert process.returncode == 0
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 50
    leftover = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    if stubborn:
        # The abandoned sink is the only survivor; end it.
        for task in leftover:
            task.cancel()
        await asyncio.wait(leftover, timeout=2.0)
    else:
        assert leftover == []


@pytest.mark.asyncio
async def test_drain_event_sink_reraises_the_first_caught_cancellation() -> None:
    async def slow_to_unwind() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            await asyncio.sleep(0.1)
            raise

    sink_task = asyncio.create_task(slow_to_unwind())
    await asyncio.sleep(0)
    drainer = asyncio.create_task(runner_module._drain_event_sink(sink_task, 30.0))
    await asyncio.sleep(0.01)
    drainer.cancel("first")
    await asyncio.sleep(0.01)
    drainer.cancel("second")
    with pytest.raises(asyncio.CancelledError) as caught:
        await drainer
    assert caught.value.args == ("first",)
    assert sink_task.cancelled()


@pytest.mark.asyncio
async def test_shielded_terminate_reraises_the_first_caught_cancellation() -> None:
    # A loaded machine can take longer than the grace to run the child's SIGTERM
    # handler (seen once on a GitHub macOS runner). The escalation then rightly
    # kills it, which proves nothing either way, so the test tries again with a
    # longer grace. A kill before the grace ran out is a failure.
    for grace in (5.0, 30.0):
        process = await _spawn_python(
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.2), sys.exit(3)))\n"
            "print('ready', flush=True)\n"
            "time.sleep(60)\n"
        )
        assert await process.stdout.readline() == b"ready\n"
        started = time.monotonic()
        terminator = asyncio.create_task(
            process_module._shielded_terminate_process(process, timeout=grace, kill_process_group=False)
        )
        await asyncio.sleep(0.02)
        terminator.cancel("first")
        await asyncio.sleep(0.02)
        terminator.cancel("second")
        with pytest.raises(asyncio.CancelledError) as caught:
            await terminator
        elapsed = time.monotonic() - started
        assert caught.value.args == ("first",)
        if process.returncode != -signal.SIGKILL:
            break
        assert elapsed >= grace, f"killed after {elapsed:.2f}s, before its {grace}s grace ran out"
    # The escalation still ran to completion, through SIGTERM, before the cancel surfaced.
    assert process.returncode == 3


@pytest.mark.asyncio
async def test_codex_worker_exit_is_reported_promptly_when_a_grandchild_holds_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = _make_repo(tmp_path)
    runner = _make_runner(repo_root)
    pid_file = tmp_path / "grandchild.pid"
    payload = {
        "summary": "ok",
        "completeness": "full",
        "important_facts": [],
        "next_steps": [],
        "files_changed": [],
        "warnings": [],
        "refused": False,
        "file_diffs": [],
    }
    script = (
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "open(sys.argv[1], 'w').write(str(p.pid))\n"
        f"print({_AGENT_EVENT.decode()!r}, flush=True)\n"
    )
    real_exec = asyncio.create_subprocess_exec
    launches: list[dict] = []

    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        launches.append(kwargs)
        output_path = Path(args[args.index("--output-last-message") + 1])
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return await real_exec(sys.executable, "-c", script, str(pid_file), **kwargs)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)
    started = time.monotonic()
    try:
        result = await asyncio.wait_for(
            runner.run(ToolName.PLAN, InvocationRequest(repo_root=str(repo_root), provider="codex", model="gpt-6.1-sol", prompt="inspect")),
            timeout=15.0,
        )
        assert time.monotonic() - started < 10.0
        assert launches[0]["start_new_session"] is True
        assert result.exit_code == 0
        assert result.summary == "ok"
        assert result.stop_reason is not None and result.stop_reason.value == "end_turn"
        # The grandchild was in the worker's session and died with its group.
        grandchild = int(pid_file.read_text())
        for _ in range(100):
            try:
                os.kill(grandchild, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("grandchild survived the run")
    finally:
        if pid_file.exists():
            with suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)


@pytest.mark.asyncio
async def test_a_cancel_during_the_final_kill_still_drains_every_pump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.2)
    # A grandchild outside any group kill keeps the pipes open, so the pumps
    # end only when the bounded drain gives up on them.
    process = await _spawn_python(
        "import signal, subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.4), sys.exit(3)))\n"
        "print(p.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    run = asyncio.create_task(
        runner_module._execute_process_with_streaming_logs(
            process,
            b"",
            tmp_path / "stdout.log",
            tmp_path / "stderr.log",
            30.0,
            events_jsonl=tmp_path / "events.jsonl",
            kill_process_group=False,
        )
    )
    for _ in range(200):
        if (tmp_path / "stdout.log").exists() and (tmp_path / "stdout.log").read_bytes():
            break
        await asyncio.sleep(0.01)
    run.cancel()
    await asyncio.sleep(0.1)
    # Delivered while the shielded SIGTERM escalation is still running.
    run.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await run
        assert process.returncode == 3
        assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []
    finally:
        with suppress(ProcessLookupError, ValueError):
            os.kill(int((tmp_path / "stdout.log").read_text().split()[0]), signal.SIGKILL)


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


class _ChunkStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)

    async def read(self, _size: int) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""


class _FailingLog:
    """A log handle whose ``fail_in`` call (write or flush) number ``fail_at`` raises ENOSPC."""

    def __init__(self, fail_in: str, fail_at: int) -> None:
        self.fail_in, self.fail_at = fail_in, fail_at
        self.calls = {"write": 0, "flush": 0}
        self.written: list[bytes] = []

    def _maybe_fail(self, method: str) -> None:
        self.calls[method] += 1
        if method == self.fail_in and self.calls[method] == self.fail_at:
            raise OSError(28, "No space left on device")

    def write(self, data: bytes) -> int:
        self._maybe_fail("write")
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        self._maybe_fail("flush")


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_in", ["write", "flush"])
async def test_a_failed_log_write_still_drains_and_maps_the_pipe_to_eof(tmp_path: Path, fail_in: str) -> None:
    """Before, the OSError ended the pump: the pipe stopped being read and a worker blocked until timeout."""
    lines = [
        json.dumps({"type": "item.started", "item": {"id": f"i{n}", "type": "command_execution", "command": "ls"}})
        .encode()
        + b"\n"
        for n in range(4)
    ]
    stream = _ChunkStream(lines)
    log = _FailingLog(fail_in, fail_at=2)
    tracker = runner_module._StreamActivityTracker()
    tracker.last_activity -= 100
    emitter = runner_module._EventEmitter(tmp_path / "events.jsonl")

    with emitter:
        with pytest.raises(OSError, match="No space left"):
            await runner_module._pump_process_stream(stream, log, tracker, emitter)

    assert stream.chunks == []
    assert len((tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    # Copying stops at the failure; nothing after it is half-written.
    assert log.written == (lines[:1] if fail_in == "write" else lines[:2])
    assert log.calls["write"] == 2
    assert time.monotonic() - tracker.last_activity < 5
    assert emitter.live_closed is True


@pytest.mark.asyncio
async def test_a_clean_pump_copies_everything_and_raises_nothing(tmp_path: Path) -> None:
    stream = _ChunkStream([b"a", b"b", b"c"])
    log = _FailingLog("write", fail_at=99)

    await runner_module._pump_process_stream(stream, log)

    assert log.written == [b"a", b"b", b"c"]


@pytest.mark.asyncio
async def test_a_worker_keeps_running_to_completion_after_its_log_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker writing far more than a pipe holds is drained, reports its exit, and closes cleanly."""
    real_open = runner_module._open_log
    failing: list[_FailingLog] = []

    class _ClosingFailingLog(_FailingLog):
        def close(self) -> None:
            raise OSError(28, "No space left on device")

    def open_log(path: Path):  # type: ignore[no-untyped-def]
        if path.name == "stdout.log":
            failing.append(_ClosingFailingLog("write", fail_at=1))
            return failing[-1]
        return real_open(path)

    monkeypatch.setattr(runner_module, "_open_log", open_log)
    report = runner_module._ProcessIoReport()
    script = (
        "import json, sys\n"
        "item = {'id': 'i', 'type': 'command_execution', 'command': 'x' * 150}\n"
        "line = json.dumps({'type': 'item.started', 'item': item}) + '\\n'\n"
        "for _ in range(3000):\n"
        "    sys.stdout.write(line)\n"
        "sys.stdout.flush()\n"
    )
    process = await _spawn_python(script)
    started = time.monotonic()
    result = await runner_module._execute_process_with_streaming_logs(
        process,
        b"",
        tmp_path / "stdout.log",
        tmp_path / "stderr.log",
        20.0,
        events_jsonl=tmp_path / "events.jsonl",
        io_report=report,
        kill_process_group=False,
    )

    assert result == (0, False, False)
    assert time.monotonic() - started < 15
    assert report.pump_errors == ["stdout (OSError: [Errno 28] No space left on device)"]
    assert len((tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 3000
    assert failing[0].written == []


def test_process_io_failures_skip_running_cancelled_and_clean_tasks() -> None:
    loop = asyncio.new_event_loop()
    try:
        running = loop.create_future()
        cancelled = loop.create_future()
        cancelled.cancel()
        clean = loop.create_future()
        clean.set_result(None)
        failed = loop.create_future()
        failed.set_exception(OSError("disk"))
        failures = runner_module._process_io_failures(
            {"a": running, "b": cancelled, "c": clean, "d": failed}  # type: ignore[dict-item]
        )
    finally:
        loop.close()
    assert failures == ["d (OSError: disk)"]
    assert runner_module._ProcessIoReport().warnings("Codex") == []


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


@pytest.mark.asyncio
async def test_a_wait_that_reaches_its_deadline_exactly_has_timed_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """No time left is a timeout, not one more zero-length poll."""
    monkeypatch.setattr(runner_module, "time", _clock(100.0, 105.0))
    worker = _Unfinished(exits_after=0.2)

    with pytest.raises(asyncio.TimeoutError):
        await runner_module._wait_for_process(worker, 5.0, kill_process_group=True, pipe_tasks=())
    assert worker.returncode is None


@pytest.mark.asyncio
async def test_a_wait_that_times_out_stops_waiting_on_the_worker() -> None:
    worker = _Unfinished()

    with pytest.raises(asyncio.TimeoutError):
        await runner_module._wait_for_process(worker, 0.05, kill_process_group=True, pipe_tasks=())
    assert worker.wait_cancelled is True


class _PipesHeldByTheGroup:
    """A worker that exited while a member of its group still holds its pipes, until the group is killed."""

    pid = None
    returncode = 0

    def __init__(self) -> None:
        self.group_killed = asyncio.Event()

    async def wait(self) -> int:
        await self.group_killed.wait()
        return 0


@pytest.mark.asyncio
async def test_an_exited_worker_whose_group_still_holds_its_pipes_has_the_group_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_module, "_ORPHANED_GROUP_GRACE_SECONDS", 0.01)
    worker = _PipesHeldByTheGroup()
    killed: list[object] = []

    def kill_group(process) -> bool:  # type: ignore[no-untyped-def]
        killed.append(process)
        process.group_killed.set()
        return True

    monkeypatch.setattr(runner_module, "_kill_process_group", kill_group)

    abandoned = await runner_module._wait_for_process(worker, 30.0, kill_process_group=True, pipe_tasks=())

    assert killed == [worker]
    # The kill released the pipes, so the wait completed rather than being abandoned.
    assert abandoned is False


class _ExitedAtOnce:
    """A worker whose ``wait()`` returns at exit, as since CPython gh-119710, whatever holds its pipes."""

    pid = None
    returncode = 0

    async def wait(self) -> int:
        return 0


@pytest.mark.asyncio
@pytest.mark.parametrize("group_kill_closes_the_pipe", [True, False])
async def test_an_exit_is_not_the_end_while_a_pipe_is_still_open(
    monkeypatch: pytest.MonkeyPatch, group_kill_closes_the_pipe: bool
) -> None:
    """A completed ``wait()`` proves nothing about the pipes; only the pumps reaching EOF does.

    Killing the group closes the pipe a member held, and the wait completes.
    A descendant that left the group (setsid) keeps it open, and the wait is
    abandoned so that the drain is bounded.
    """
    monkeypatch.setattr(runner_module, "_ORPHANED_GROUP_GRACE_SECONDS", 0.01)
    pipe_closed = asyncio.Event()
    pump = asyncio.create_task(pipe_closed.wait())
    killed: list[object] = []

    def kill_group(process) -> bool:  # type: ignore[no-untyped-def]
        killed.append(process)
        if group_kill_closes_the_pipe:
            pipe_closed.set()
        return True

    monkeypatch.setattr(runner_module, "_kill_process_group", kill_group)
    worker = _ExitedAtOnce()
    try:
        abandoned = await runner_module._wait_for_process(worker, 30.0, kill_process_group=True, pipe_tasks=(pump,))

        assert killed == [worker]
        assert abandoned is not group_kill_closes_the_pipe
        # Waiting never cancels a pump; the caller drains it.
        assert pump.done() is group_kill_closes_the_pipe
    finally:
        pump.cancel()


@pytest.mark.asyncio
async def test_without_a_session_an_open_pipe_is_abandoned_after_the_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing Dobby can kill holds the pipe, so after the grace the drain is bounded instead."""
    monkeypatch.setattr(runner_module, "_ORPHANED_GROUP_GRACE_SECONDS", 0.2)
    killed: list[object] = []

    def kill_group(process) -> bool:  # type: ignore[no-untyped-def]
        killed.append(process)
        return True

    monkeypatch.setattr(runner_module, "_kill_process_group", kill_group)
    pipe_closed = asyncio.Event()
    pump = asyncio.create_task(pipe_closed.wait())
    try:
        started = time.monotonic()
        abandoned = await runner_module._wait_for_process(
            _ExitedAtOnce(), 30.0, kill_process_group=False, pipe_tasks=(pump,)
        )
        assert abandoned is True
        assert time.monotonic() - started < 10.0
        assert killed == []
        assert not pump.done()

        pipe_closed.set()
        await pump
        abandoned = await runner_module._wait_for_process(
            _ExitedAtOnce(), 30.0, kill_process_group=False, pipe_tasks=(pump,)
        )
        assert abandoned is False
        assert killed == []
    finally:
        pump.cancel()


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
async def test_a_pipe_that_fails_during_a_bounded_drain_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drained pump's failure is a result to report; it never replaces how the run itself ended."""
    monkeypatch.setattr(runner_module, "_POST_TIMEOUT_IO_DRAIN_SECONDS", 0.3)

    class _Log(_FailingLog):
        def close(self) -> None:
            return None

    real_open = runner_module._open_log
    monkeypatch.setattr(
        runner_module,
        "_open_log",
        lambda path: _Log("write", fail_at=1) if path.name == "stdout.log" else real_open(path),
    )
    worker = _WaitFails()
    # stdout reaches EOF, so its pump raises the log failure; stderr never
    # does, so the drain is cut off at its bound.
    worker.stdout.feed_data(b"partial output\n")
    worker.stdout.feed_eof()
    report = runner_module._ProcessIoReport()

    with pytest.raises(RuntimeError, match="^wait failed$"):
        await asyncio.wait_for(
            runner_module._execute_process_with_streaming_logs(
                worker,
                b"",
                tmp_path / "stdout.log",
                tmp_path / "stderr.log",
                30.0,
                kill_process_group=False,
                io_report=report,
            ),
            timeout=5.0,
        )
    assert report.pump_errors == ["stdout (OSError: [Errno 28] No space left on device)"]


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
