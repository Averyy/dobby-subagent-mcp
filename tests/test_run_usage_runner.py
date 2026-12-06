"""A run's usage as the runner measures it: the usage reading before and after the worker, and its tokens.

The worker is a fake process and the usage service a real one with scripted
readings, so each way a measurement can go is pinned without a provider.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import threading

import pytest

import dobby_subagent_mcp.runner as runner_module
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.models import (
    InvocationRequest,
    Provider,
    ProviderUsage,
    RunUsage,
    StopReason,
    TokenUsage,
    ToolName,
    ToolResponse,
    UsageWindow,
    RunUsageWindow,
)
from dobby_subagent_mcp.repo_state import _build_repo_snapshot
from dobby_subagent_mcp.review_agents import review_agent_assets_root
from dobby_subagent_mcp.runner import DobbyRunner
from dobby_subagent_mcp.usage import UsageError, UsageService
from fake_process import StreamingFake
from stop_harness import wait_for

RESULT = {
    "summary": "done", "completeness": "full", "important_facts": [], "next_steps": [], "files_changed": [],
    "warnings": [], "refused": False, "file_diffs": [],
}
TURN = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 40, "cached_input_tokens": 10, "output_tokens": 6}})
# Far ahead, so no window counts as reset during the run whenever the suite runs.
RESETS = "2999-01-01T00:00:00Z"
BEFORE = ProviderUsage(
    windows=[UsageWindow(window="5h", remaining_percent=90, resets_at=RESETS),
             UsageWindow(window="weekly", remaining_percent=50, resets_at=RESETS)]
)
AFTER = ProviderUsage(
    windows=[UsageWindow(window="5h", remaining_percent=87, resets_at=RESETS),
             UsageWindow(window="weekly", remaining_percent=50, resets_at=RESETS)]
)
MEASURED = [
    RunUsageWindow(window="5h", used_percent=3, remaining_percent=87, resets_at=RESETS),
    RunUsageWindow(window="weekly", used_percent=0, remaining_percent=50, resets_at=RESETS),
]


@pytest.fixture(autouse=True)
def stub_snapshot_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_capture(
        repo_root: Path, deadline: float, *, include_head: bool, use_metadata_fingerprints: bool, protected_roots=(),
        temp_roots=(),
    ):
        return _build_repo_snapshot(
            repo_root,
            include_head=include_head,
            use_metadata_fingerprints=use_metadata_fingerprints,
            protected_roots=protected_roots,
            temp_roots=temp_roots,
        )

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", fake_capture)


@pytest.fixture(autouse=True)
def writable_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_home = tmp_path / "codex-home"
    (codex_home / "sessions").mkdir(parents=True)
    (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt"}\n', encoding="utf-8")
    (codex_home / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "i"],
        check=True,
    )
    return root


def _runner(usage: UsageService | None) -> DobbyRunner:
    assets = Path(runner_module.__file__).resolve().parent / "assets"
    return DobbyRunner(
        prompts_root=assets / "prompts",
        worker_schema_path=assets / "schemas" / "worker-output.schema.json",
        review_agents_root=review_agent_assets_root(assets),
        usage=usage,
    )


class _Readings:
    """A usage loader answering with each scripted reading in turn; the last one repeats."""

    def __init__(self, *readings: ProviderUsage | Exception | None) -> None:
        self.readings = list(readings)
        self.calls = 0

    def __call__(self) -> ProviderUsage | None:
        index = min(self.calls, len(self.readings) - 1)
        self.calls += 1
        reading = self.readings[index]
        if isinstance(reading, Exception):
            raise reading
        return reading


def _checked(loader: _Readings) -> UsageService:
    """A service that has just read Codex's usage, as the server's check does before a run."""
    service = UsageService({Provider.CODEX: loader})
    service.get(Provider.CODEX)
    return service


class _Worker(StreamingFake):
    def __init__(self, stdout: str) -> None:
        self.returncode = 0
        self._stdout = stdout

    async def communicate(self, _input: bytes) -> tuple[bytes, bytes]:
        return self._stdout.encode("utf-8"), b""


def _fake_codex(monkeypatch: pytest.MonkeyPatch, stdout: str = TURN + "\n", during=None) -> None:  # type: ignore[no-untyped-def]
    async def fake_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        if during is not None:
            during(kwargs["env"])
        Path(args[args.index("--output-last-message") + 1]).write_text(json.dumps(RESULT), encoding="utf-8")
        return _Worker(stdout)

    monkeypatch.setattr("dobby_subagent_mcp.runner.asyncio.create_subprocess_exec", fake_exec)


def _request(repo: Path) -> InvocationRequest:
    return InvocationRequest(repo_root=str(repo), provider="codex", model="gpt-test", prompt="inspect")


def _persisted(response: ToolResponse) -> dict:
    return json.loads(Path(response.artifact_paths["result_json"]).read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_run_reports_its_tokens_and_the_share_of_each_window_it_used(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = _Readings(BEFORE, AFTER)
    service = _checked(loader)
    _fake_codex(monkeypatch)

    response = await _runner(service).run(ToolName.PLAN, _request(repo))

    assert response.run_usage == RunUsage(
        tokens=TokenUsage(input_tokens=40, cached_input_tokens=10, output_tokens=6),
        tokens_complete=True,
        windows=MEASURED,
        note=None,
        concurrent_runs=False,
    )
    assert loader.calls == 2
    assert _persisted(response)["run_usage"] == response.run_usage.model_dump(mode="json")
    # The reading after the run is cached: the next check needs no new one.
    assert service.get(Provider.CODEX) == AFTER and loader.calls == 2


@pytest.mark.asyncio
async def test_a_run_with_no_token_report_counts_nothing(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_codex(monkeypatch, stdout="")

    response = await _runner(_checked(_Readings(BEFORE, AFTER))).run(ToolName.PLAN, _request(repo))

    assert (response.run_usage.tokens, response.run_usage.tokens_complete) == (None, False)
    assert response.run_usage.windows == MEASURED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loader", "prime", "note", "calls"),
    [
        (None, False, "Dobby had no reading of Codex's usage from just before the run.", 0),
        (_Readings(BEFORE), False, "Dobby had no reading of Codex's usage from just before the run.", 0),
        (_Readings(None, AFTER), True, "Codex reports no usage limits for this sign-in.", 1),
        (_Readings(UsageError("boom"), AFTER), True, "Dobby could not read Codex's usage before the run (boom).", 1),
    ],
)
async def test_without_a_good_reading_from_before_the_run_nothing_is_measured(
    repo: Path, monkeypatch: pytest.MonkeyPatch, loader: _Readings | None, prime: bool, note: str, calls: int
) -> None:
    service = None
    if loader is not None:
        service = UsageService({Provider.CODEX: loader})
        if prime:
            service.get(Provider.CODEX)
    _fake_codex(monkeypatch)

    response = await _runner(service).run(ToolName.PLAN, _request(repo))

    assert (response.run_usage.windows, response.run_usage.note) == (None, note)
    # Never read again after the run.
    assert (loader.calls if loader is not None else 0) == calls
    # The tokens are reported all the same.
    assert response.run_usage.tokens == TokenUsage(input_tokens=40, cached_input_tokens=10, output_tokens=6)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("after", "note"),
    [
        (None, "Codex reported no usage limits after the run."),
        (UsageError("down"), "Dobby could not read Codex's usage after the run (down)."),
    ],
)
async def test_a_failed_reading_after_the_run_is_explained(
    repo: Path, monkeypatch: pytest.MonkeyPatch, after: Exception | None, note: str
) -> None:
    loader = _Readings(BEFORE, after)
    _fake_codex(monkeypatch)

    response = await _runner(_checked(loader)).run(ToolName.PLAN, _request(repo))

    assert (response.run_usage.windows, response.run_usage.note) == (None, note)
    assert loader.calls == 2


@pytest.mark.asyncio
async def test_a_slow_reading_after_the_run_is_not_waited_for_but_still_cached(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    calls: list[int] = []

    def load() -> ProviderUsage:
        calls.append(1)
        if len(calls) > 1:
            release.wait(60)
            return AFTER
        return BEFORE

    service = UsageService({Provider.CODEX: load})
    service.get(Provider.CODEX)
    monkeypatch.setattr(runner_module, "USAGE_AFTER_RUN_WAIT_SECONDS", 0.01)
    _fake_codex(monkeypatch)
    try:
        response = await _runner(service).run(ToolName.PLAN, _request(repo))
    finally:
        release.set()

    assert response.run_usage.windows is None
    assert response.run_usage.note == "Codex's usage reading after the run took longer than 0.01 seconds."
    reading = await asyncio.to_thread(wait_for, lambda: service.reading(Provider.CODEX), 30)
    assert reading.usage == AFTER


@pytest.mark.asyncio
async def test_a_timed_out_run_is_measured_but_its_tokens_are_a_lower_bound(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def timed_out(process, payload, stdout_log, stderr_log, *args, **kwargs):  # type: ignore[no-untyped-def]
        stdout_log.write_text(TURN + "\n", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return -15, True, False

    monkeypatch.setattr(runner_module, "_execute_process_with_streaming_logs", timed_out)
    _fake_codex(monkeypatch)

    response = await _runner(_checked(_Readings(BEFORE, AFTER))).run(ToolName.PLAN, _request(repo))

    assert response.stop_reason == StopReason.TIMEOUT
    assert response.run_usage.tokens == TokenUsage(input_tokens=40, cached_input_tokens=10, output_tokens=6)
    assert response.run_usage.tokens_complete is False
    assert response.run_usage.windows == MEASURED


@pytest.mark.asyncio
async def test_a_run_cancelled_while_its_usage_is_read_is_not_held_and_reports_no_cost(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def load() -> ProviderUsage:
        calls.append(1)
        if len(calls) > 1:
            entered.set()
            release.wait(60)
            return AFTER
        return BEFORE

    service = UsageService({Provider.CODEX: load})
    service.get(Provider.CODEX)
    _fake_codex(monkeypatch)
    task = asyncio.create_task(_runner(service).run(ToolName.PLAN, _request(repo)))
    try:
        await asyncio.to_thread(entered.wait, 30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            # The reading is still blocked: the cancel never waits for it.
            await asyncio.wait_for(asyncio.shield(task), 30)
    finally:
        release.set()
    # The reading the cancel left behind still finishes, and still refreshes the cache.
    reading = await asyncio.to_thread(wait_for, lambda: service.reading(Provider.CODEX), 30)
    assert reading.usage == AFTER

    (run_dir,) = (repo / ".dobby" / "runs").iterdir()
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["stop_reason"] == "cancelled" and result["result_state"] == "final"
    assert result["run_usage"] is None


@pytest.mark.asyncio
async def test_a_run_whose_cli_check_fails_reports_no_cost_and_reads_nothing(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def too_old(*_args, **_kwargs) -> None:
        raise RunnerError("codex-cli 0.1 is too old")

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", too_old)
    loader = _Readings(BEFORE, AFTER)

    response = await _runner(_checked(loader)).run(ToolName.PLAN, _request(repo))

    assert response.summary == "codex-cli 0.1 is too old"
    assert response.run_usage is None and _persisted(response)["run_usage"] is None
    assert loader.calls == 1


ROLLOUT_TOTAL = {"input_tokens": 500, "cached_input_tokens": 100, "output_tokens": 20, "reasoning_output_tokens": 4}


def _rollout(directory: Path, name: str, total: dict) -> None:
    record = {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": total}}}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(record) + "\n", encoding="utf-8")


@pytest.mark.asyncio
async def test_rollouts_already_there_at_launch_are_left_out_of_the_run_tokens(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ready_with_an_earlier_session(_binary, _scratch, env, _deadline, **_kwargs) -> None:  # type: ignore[no-untyped-def]
        _rollout(Path(env["CODEX_HOME"]) / "sessions" / "earlier", "rollout-earlier.jsonl", {
            "input_tokens": 9000, "output_tokens": 900,
        })

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", ready_with_an_earlier_session)
    _fake_codex(
        monkeypatch,
        during=lambda env: _rollout(Path(env["CODEX_HOME"]) / "sessions" / "now", "rollout-now.jsonl", ROLLOUT_TOTAL),
    )

    response = await _runner(None).run(ToolName.PLAN, _request(repo))

    assert response.run_usage.tokens == TokenUsage(input_tokens=500, cached_input_tokens=100, output_tokens=20, reasoning_tokens=4)
    assert response.run_usage.tokens_complete is True
