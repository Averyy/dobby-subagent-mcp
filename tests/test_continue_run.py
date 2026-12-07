"""continue_run end to end, in process: a real server, runner and background manager with the fake Codex.

The fake (``fixtures/stop_fake_worker.py``) reports ``FAKE_SESSION_ID`` as its
thread and writes that rollout into its private ``CODEX_HOME``, as Codex does;
asked to ``fork`` a session whose rollout is not in its ``CODEX_HOME`` it fails
with Codex's "Session not found". Every worker group a test starts is killed
afterwards. HOME, CODEX_HOME and the private runtime base stay in pytest's
temporary tree (conftest).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import retained_sessions
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.background_runs import BackgroundRunEntry
from dobby_subagent_mcp.models import (
    RETAINED_SESSION_TTL_SECONDS,
    RETAINED_SESSIONS_DIRNAME,
    AsyncRunState,
    InvocationRequest,
    ResolvedInvocation,
    ResultArtifactState,
    ReviewDetails,
    StopReason,
    TokenUsage,
    ToolName,
    ToolResponse,
)
from dobby_subagent_mcp.paths import create_run_artifacts, write_json
from dobby_subagent_mcp.runner import ActiveRun
from stop_harness import init_repo, kill_group_quietly, make_fake_bins, make_fake_codex_home, worker_state

SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
ROLLOUT_NAME = f"rollout-2026-12-05T00-00-00-{SESSION}.jsonl"
TTL_HOURS = RETAINED_SESSION_TTL_SECONDS // 3600
MISSING_SESSION = (
    "no kept session was found for it: its worker never started one, or the kept session has since been removed. "
    "Start a new run."
)


@dataclass
class World:
    repo: Path
    tools: dict
    runner: object
    background: object
    groups: list[int] = field(default_factory=list)

    async def call(self, name: str, arguments: dict):  # type: ignore[no-untyped-def]
        return await self.tools[name].run(arguments, Context())

    async def finish(self, task_id: str):  # type: ignore[no-untyped-def]
        """Wait for a background run, and remember its worker group to kill."""
        lookup = await self.call("wait_run", {"repo_root": str(self.repo), "task_id": task_id, "timeout_seconds": 120})
        state = worker_state(self.repo / ".dobby" / "runs" / task_id)
        if state is not None:
            self.groups.append(state["pgid"])
        assert lookup.state == AsyncRunState.FINISHED, lookup
        return lookup

    async def start(self, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(
            "start_run", {"repo_root": str(self.repo), "provider": "codex", "model": "test-model", **arguments}
        )

    async def parent(self, **arguments: object) -> str:
        """A finished run whose session was kept; its task id."""
        handle = await self.start(**{"tool": "plan", "prompt": "first", **arguments})
        lookup = await self.finish(handle.task_id)
        assert lookup.status.value == "success", lookup.result
        return handle.task_id

    async def follow(self, task_id: str, **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(
            "continue_run", {"repo_root": str(self.repo), "task_id": task_id, "prompt": "and then", **arguments}
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bins = make_fake_bins(tmp_path / "bin")
    monkeypatch.setenv("CODEX_BINARY", str(bins["codex"]))
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", "0")
    monkeypatch.setenv("FAKE_SESSION_ID", SESSION)
    repo = init_repo(tmp_path / "repo")
    server, runner, background = server_module._build_server(advertise_catalog=False)
    created = World(repo, {tool.name: tool for tool in server._tool_manager.list_tools()}, runner, background)
    yield created
    for pgid in created.groups:
        kill_group_quietly(pgid)


def _store(task_id: str) -> Path:
    return paths_module.private_runtime_base() / RETAINED_SESSIONS_DIRNAME / task_id


def _hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _run_dir(world: World, task_id: str) -> Path:
    return world.repo / ".dobby" / "runs" / task_id


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rollout_total(task_id: str) -> dict:
    """The running total the last token_count in a kept run's own rollout reports."""
    thread = _json(_store(task_id) / "session.json")["session_id"]
    (rollout,) = (_store(task_id) / "data" / "sessions").rglob(f"rollout-*-{thread}.jsonl")
    totals = [
        json.loads(line)["payload"]["info"]["total_token_usage"]
        for line in rollout.read_text(encoding="utf-8").splitlines()
        if '"token_count"' in line
    ]
    return totals[-1]


def _refusal(name: str, message: str) -> str:
    return f"Error executing tool {name}: {message}"


# ------------------------------------------------------------------ the happy path


@pytest.mark.asyncio
async def test_a_finished_codex_run_keeps_only_its_session_and_says_until_when(world: World) -> None:
    task_id = await world.parent()

    store = _store(task_id)
    assert (store / "data" / "sessions" / "2026" / "12" / "05" / ROLLOUT_NAME).is_file()
    assert (store / "data" / "session_index.jsonl").is_file()
    assert not (store / "data" / "auth.json").exists() and not (store / "data" / "config.toml").exists()
    # The runtime itself, credentials and all, is gone as before.
    assert not os.path.lexists(paths_module.private_runtime_base() / task_id)
    record = _json(store / "session.json")
    lookup = await world.call("get_run", {"repo_root": str(world.repo), "task_id": task_id})
    assert lookup.continuable_until == retained_sessions.utc_iso(record["expires_at"])
    assert lookup.parent_task_id is None
    assert not any(w.startswith(retained_sessions.RETENTION_ISSUE_PREFIX) for w in lookup.result.warnings)
    listed = await world.call("list_runs", {"repo_root": str(world.repo)})
    assert [(run.task_id, run.continuable_until) for run in listed.runs] == [(task_id, lookup.continuable_until)]


@pytest.mark.asyncio
async def test_continue_run_forks_the_kept_session_in_a_new_background_run(world: World) -> None:
    parent = await world.parent()
    kept = _hashes(_store(parent))

    handle = await world.follow(parent, files=["README.md"], important_context="keep it short")

    assert handle.task_id != parent and handle.parent_task_id == parent
    assert handle.state == AsyncRunState.RUNNING
    assert handle.summary.startswith(
        f"Started follow-up plan run {handle.task_id} continuing {parent}. "
        f"Call wait_run(task_id='{handle.task_id}')"
    )
    lookup = await world.finish(handle.task_id)
    assert lookup.status.value == "success" and lookup.parent_task_id == parent
    assert lookup.result.parent_task_id == parent

    run_dir = _run_dir(world, handle.task_id)
    state = worker_state(run_dir)
    assert state["argv"][-3:] == ["fork", SESSION, "-"]
    assert state["fork_rollouts"] and all("/codex-home/sessions/" in path for path in state["fork_rollouts"])
    assert _json(run_dir / "result.json")["parent_task_id"] == parent
    assert _json(run_dir / "request.json")["parent_task_id"] == parent
    prompt = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert f"follow-up to your earlier turn in this session, Dobby run {parent}" in prompt
    assert "and then" in prompt and "- README.md" in prompt and "keep it short" in prompt
    # The continued run's store is only read.
    assert _hashes(_store(parent)) == kept
    # The follow-up keeps its own new thread, its ancestor's rollout with it.
    follow_up_record = _json(_store(handle.task_id) / "session.json")
    assert follow_up_record["session_id"] == state["thread_id"] != SESSION
    rollouts = sorted(path.name for path in (_store(handle.task_id) / "data" / "sessions").rglob("rollout-*"))
    assert rollouts == sorted([ROLLOUT_NAME, f"rollout-2026-12-05T00-00-00-{state['thread_id']}.jsonl"])
    parent_lookup = await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})
    assert parent_lookup.parent_task_id is None and parent_lookup.continuable_until is not None


@pytest.mark.asyncio
async def test_a_follow_ups_cost_counts_its_own_session_not_the_restored_one(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "FAKE_ROLLOUT_TOKENS", json.dumps({"input_tokens": 500, "cached_input_tokens": 400, "output_tokens": 50})
    )
    monkeypatch.setenv(
        "FAKE_FORK_ROLLOUT_TOKENS", json.dumps({"input_tokens": 70, "cached_input_tokens": 60, "output_tokens": 7})
    )
    parent = await world.parent()
    parent_cost = (await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})).result.run_usage
    assert parent_cost.tokens == TokenUsage(input_tokens=500, cached_input_tokens=400, output_tokens=50)
    assert parent_cost.tokens_complete is True

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    # The continued run's rollout was in the follow-up's CODEX_HOME at launch, and is not its usage.
    assert worker_state(_run_dir(world, handle.task_id))["fork_rollouts"]
    # The fork's own rollout ends on the continued session's total plus its own use, as Codex's does.
    assert _rollout_total(handle.task_id) == {"input_tokens": 570, "cached_input_tokens": 460, "output_tokens": 57}
    assert lookup.result.run_usage.tokens == TokenUsage(input_tokens=70, cached_input_tokens=60, output_tokens=7)
    assert lookup.result.run_usage.tokens_complete is True


@pytest.mark.asyncio
async def test_a_follow_ups_cost_never_adds_its_ancestry_again_down_a_chain(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "FAKE_ROLLOUT_TOKENS", json.dumps({"input_tokens": 500, "cached_input_tokens": 400, "output_tokens": 50})
    )
    parent = await world.parent()
    costs = []
    previous = parent
    for own in (
        {"input_tokens": 70, "cached_input_tokens": 60, "output_tokens": 7},
        {"input_tokens": 9, "cached_input_tokens": 8, "output_tokens": 3},
        {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100},
    ):
        monkeypatch.setenv("FAKE_FORK_ROLLOUT_TOKENS", json.dumps(own))
        handle = await world.follow(previous)
        lookup = await world.finish(handle.task_id)
        costs.append((lookup.result.run_usage.tokens, lookup.result.run_usage.tokens_complete))
        previous = handle.task_id

    # Each one's total holds every ancestor's; each reports only what it used itself.
    assert costs == [
        (TokenUsage(input_tokens=70, cached_input_tokens=60, output_tokens=7), True),
        (TokenUsage(input_tokens=9, cached_input_tokens=8, output_tokens=3), True),
        (TokenUsage(input_tokens=1000, cached_input_tokens=0, output_tokens=100), True),
    ]
    assert _rollout_total(previous) == {"input_tokens": 1579, "cached_input_tokens": 468, "output_tokens": 160}


@pytest.mark.asyncio
async def test_a_follow_up_of_a_run_whose_total_is_unknown_reports_no_tokens(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The continued run's rollout holds no total, so what the fork inherited cannot be taken off.
    monkeypatch.setenv("FAKE_FORK_ROLLOUT_TOKENS", json.dumps({"input_tokens": 70, "output_tokens": 7}))
    parent = await world.parent()
    parent_cost = (await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})).result.run_usage
    assert parent_cost.tokens == TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1)  # from the stream

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success"
    assert lookup.result.run_usage.tokens is None and lookup.result.run_usage.tokens_complete is False


@pytest.mark.asyncio
async def test_a_follow_up_inherits_tool_provider_model_roots_lens_and_effort(world: World, tmp_path: Path) -> None:
    extra = tmp_path / "shared"
    extra.mkdir()
    parent = await world.parent(
        tool="research", model="gpt-x", agents=None, extra_roots=[str(extra)], reasoning_effort="low",
        timeout_seconds=400,
    )

    handle = await world.follow(parent)
    await world.finish(handle.task_id)

    request = _json(_run_dir(world, handle.task_id) / "request.json")
    assert request["tool"] == "research"
    assert (request["request"]["provider"], request["request"]["model"]) == ("codex", "gpt-x")
    assert request["request"]["extra_roots"] == [str(extra)]
    assert request["request"]["agents"] == [] and request["request"]["danger"] is False
    assert request["resolved"]["reasoning_effort"] == "low"
    # The continued tool's own default, not the continued run's budget.
    assert request["request"]["timeout_seconds"] == 1200
    assert handle.reasoning_effort == "low" and handle.model == "gpt-x" and handle.tool == ToolName.RESEARCH


@pytest.mark.asyncio
async def test_a_follow_up_of_a_direct_review_keeps_its_lens(world: World) -> None:
    parent = await world.parent(tool="review", agents=["security"])

    handle = await world.follow(parent, reasoning_effort="medium", timeout_seconds=300)
    await world.finish(handle.task_id)

    request = _json(_run_dir(world, handle.task_id) / "request.json")
    assert (request["tool"], request["request"]["agents"]) == ("review", ["security"])
    assert request["resolved"]["reasoning_effort"] == "medium" and request["request"]["timeout_seconds"] == 300


@pytest.mark.asyncio
async def test_an_effort_or_budget_the_follow_up_cannot_use_is_refused(world: World) -> None:
    parent = await world.parent()

    with pytest.raises(ToolError, match="does not support reasoning_effort `max`"):
        await world.follow(parent, reasoning_effort="max")
    with pytest.raises(ToolError, match="greater than or equal to 300"):
        await world.follow(parent, timeout_seconds=299)
    assert sorted(path.name for path in (world.repo / ".dobby" / "runs").iterdir()) == [parent]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "argument",
    [{"provider": "codex"}, {"model": "gpt-x"}, {"tool": "build"}, {"danger": True}, {"extra_roots": ["/"]},
     {"agents": ["security"]}],
)
async def test_continue_run_takes_no_provider_model_tool_danger_roots_or_lenses(world: World, argument: dict) -> None:
    with pytest.raises(ToolError, match="Extra inputs are not permitted"):
        await world.follow("any-run", **argument)


# ------------------------------------------------------------------ refusals


def _fabricate(
    repo: Path,
    task_id: str,
    *,
    provider: str = "codex",
    stop_reason: StopReason = StopReason.END_TURN,
    danger: bool = False,
    orchestrated: bool = False,
    warnings: tuple[str, ...] = (),
    placeholder: bool = False,
    ended_ago: float | None = None,
    isolated: bool = False,
) -> None:
    """A finished run's records with no kept session, as each kind of run leaves them."""
    artifacts = create_run_artifacts(repo, task_id=task_id)
    result = ToolResponse(
        task_id=task_id, tool=ToolName.REVIEW if orchestrated else ToolName.BUILD, status="success", summary="s",
        completeness="full", artifact_paths={}, repo_root=str(repo), provider=provider, model="m",
        reasoning_effort="medium", stop_reason=stop_reason, warnings=list(warnings),
        review_details=ReviewDetails(orchestration_protocol="multi_agent_v2") if orchestrated else None,
        result_state=ResultArtifactState.PLACEHOLDER if placeholder else ResultArtifactState.FINAL,
    )
    write_json(artifacts.result_json, result.model_dump(mode="json"))
    isolation = (
        {"worktree": str(repo / ".dobby" / "worktrees" / task_id), "branch": f"dobby/{task_id}",
         "start_point": "HEAD", "start_commit": "c" * 40}
        if isolated
        else None
    )
    write_json(
        artifacts.request_json,
        {"task_id": task_id, "tool": "build", "request": {"danger": danger}, "resolved": {"isolation": isolation}},
    )
    if ended_ago is not None:
        when = time.time() - ended_ago
        os.utime(artifacts.result_json, (when, when))


def _cannot(task_id: str, reason: str) -> str:
    return f"Run {task_id} cannot be continued: {reason}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fabricated", "expected"),
    [
        ({"stop_reason": StopReason.CANCELLED}, "it was cancelled. Start a new run."),
        ({"danger": True}, "it ran with danger=true. Start a new run."),
        ({"orchestrated": True},
         "it was a multi-agent review, whose findings come from reviewers that cannot be continued. "
         "Start a new review."),
        ({"stop_reason": StopReason.SANDBOX_VIOLATION},
         "it ended in sandbox_violation. Inspect the files it names before running a worker in this repository "
         "again."),
        ({"provider": "gemini"},
         "no kept session was found for it: agy never reported a conversation or exited without finishing its "
         "turn, or the kept session has since been removed. Start a new run."),
        ({"provider": "gemini", "stop_reason": StopReason.TIMEOUT},
         "it ended on a timeout, and Dobby cannot tell that agy left its conversation whole. Start a new run."),
        ({"provider": "gemini", "stop_reason": StopReason.CANCELLED}, "it was cancelled. Start a new run."),
        ({"provider": "gemini", "orchestrated": True},
         "it was a multi-agent review, whose findings come from reviewers that cannot be continued. "
         "Start a new review."),
        ({"provider": "gemini", "isolated": True}, "it ran in an isolated worktree. Start a new isolated build."),
        ({"provider": "gemini", "warnings": (f"{retained_sessions.RETENTION_ISSUE_PREFIX}: disk full.",)},
         "Dobby could not keep its session (see that run's warnings)."),
        ({"isolated": True}, "it ran in an isolated worktree. Start a new isolated build."),
        ({}, MISSING_SESSION),
        # Codex keeps what a timed-out run wrote; only a Gemini run Dobby stopped is refused for it.
        ({"stop_reason": StopReason.TIMEOUT}, MISSING_SESSION),
        ({"warnings": (f"{retained_sessions.RETENTION_ISSUE_PREFIX}: disk full.",)},
         "Dobby could not keep its session (see that run's warnings)."),
    ],
)
async def test_a_run_that_was_never_kept_is_refused_with_the_reason(
    world: World, fabricated: dict, expected: str
) -> None:
    _fabricate(world.repo, "old-run", **fabricated)

    with pytest.raises(ToolError) as caught:
        await world.follow("old-run")

    assert str(caught.value) == _refusal("continue_run", _cannot("old-run", expected))
    assert sorted(path.name for path in (world.repo / ".dobby" / "runs").iterdir()) == ["old-run"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_ago", [RETAINED_SESSION_TTL_SECONDS + 60, RETAINED_SESSION_TTL_SECONDS - 60])
async def test_an_eligible_run_whose_store_was_swept_reads_as_expired(world: World, ended_ago: float) -> None:
    _fabricate(world.repo, "old-run", ended_ago=ended_ago)
    ended = (world.repo / ".dobby" / "runs" / "old-run" / "result.json").stat().st_mtime

    with pytest.raises(ToolError) as caught:
        await world.follow("old-run")

    if ended_ago > RETAINED_SESSION_TTL_SECONDS:
        reason = (
            f"its session expired at {retained_sessions.utc_iso(ended + RETAINED_SESSION_TTL_SECONDS)} "
            f"(sessions are kept {TTL_HOURS} hours)."
        )
    else:
        reason = MISSING_SESSION
    assert str(caught.value) == _refusal("continue_run", _cannot("old-run", reason))


@pytest.mark.asyncio
async def test_an_expired_store_is_refused_naming_when_it_expired(world: World, tmp_path: Path) -> None:
    created = time.time() - RETAINED_SESSION_TTL_SECONDS - 5
    spec = _spec(world.repo, "old-run")
    home = _codex_home(tmp_path)
    assert retained_sessions.retain(spec, SESSION, home, clock=lambda: created) is None

    with pytest.raises(ToolError) as caught:
        await world.follow("old-run")

    expired = retained_sessions.utc_iso(created + RETAINED_SESSION_TTL_SECONDS)
    assert str(caught.value) == _refusal(
        "continue_run",
        f"Run old-run cannot be continued: its session expired at {expired} (sessions are kept {TTL_HOURS} hours).",
    )


@pytest.mark.asyncio
async def test_a_placeholder_result_may_be_a_run_elsewhere_or_one_whose_server_died(world: World) -> None:
    _fabricate(world.repo, "live-elsewhere", placeholder=True)

    with pytest.raises(ToolError) as caught:
        await world.follow("live-elsewhere")

    assert str(caught.value) == _refusal(
        "continue_run",
        "Run live-elsewhere has no final result yet: it is still running in another Dobby server, or that server "
        "died and left it unfinished, and a run that died cannot be continued. Check it with get_run; if it is "
        "running, wait for it with wait_run, then continue it.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("live_in", ["background", "runner"])
async def test_a_run_live_in_this_server_is_still_running(world: World, live_in: str) -> None:
    _fabricate(world.repo, "live", placeholder=True)
    spec = _spec(world.repo, "live-spec")
    pending = asyncio.get_running_loop().create_future()
    if live_in == "background":
        key = world.background._key(world.repo, "live")
        world.background._entries[key] = BackgroundRunEntry(spec=spec, task=pending)  # type: ignore[arg-type]
    else:
        world.runner._active["live"] = ActiveRun(spec=spec, task=None)
    try:
        with pytest.raises(ToolError) as caught:
            await world.follow("live")
    finally:
        pending.cancel()
        world.background._entries.clear()
        world.runner._active.clear()

    assert str(caught.value) == _refusal(
        "continue_run", "Run live is still running; wait for it to finish (wait_run) before continuing it."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("task_id", ["no-such-run", "../x", "other-repo-run"])
async def test_an_unknown_run_or_another_repositorys_is_not_found(world: World, tmp_path: Path, task_id: str) -> None:
    other = init_repo(tmp_path / "other")
    assert retained_sessions.retain(
        _spec(other, "other-repo-run"), SESSION, _codex_home(tmp_path), clock=time.time
    ) is None

    with pytest.raises(ToolError) as caught:
        await world.follow(task_id)

    assert str(caught.value) == _refusal(
        "continue_run",
        f"Run {task_id} was not found under this repository. Lookups are keyed by repo_root + task_id; call list_runs.",
    )


@pytest.mark.asyncio
async def test_a_danger_run_keeps_nothing_and_is_refused(world: World) -> None:
    handle = await world.start(tool="build", prompt="first", danger=True)
    await world.finish(handle.task_id)

    assert not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run", _cannot(handle.task_id, "it ran with danger=true. Start a new run.")
    )


@pytest.mark.asyncio
async def test_an_isolated_build_keeps_nothing_and_is_refused(world: World) -> None:
    handle = await world.start(tool="build", prompt="first", isolation="worktree")
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success", lookup.result
    assert lookup.result.isolation is not None and lookup.continuable_until is None
    assert _json(_run_dir(world, handle.task_id) / "request.json")["resolved"]["isolation"] is not None
    assert not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run", _cannot(handle.task_id, "it ran in an isolated worktree. Start a new isolated build.")
    )


# ------------------------------------------------------------------ what a follow-up can continue


@pytest.mark.asyncio
async def test_a_run_that_failed_after_starting_its_session_is_continuable(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EXIT_CODE", "1")
    handle = await world.start(tool="plan", prompt="first")
    lookup = await world.finish(handle.task_id)
    assert (lookup.status.value, lookup.stop_reason) == ("error", StopReason.ERROR)
    assert lookup.continuable_until is not None

    monkeypatch.delenv("FAKE_EXIT_CODE")
    follow_up = await world.follow(handle.task_id)
    assert (await world.finish(follow_up.task_id)).status.value == "success"


@pytest.mark.asyncio
async def test_two_follow_ups_of_one_run_each_fork_the_same_untouched_session(world: World) -> None:
    parent = await world.parent()
    kept = _hashes(_store(parent))

    first = await world.follow(parent, prompt="one")
    second = await world.follow(parent, prompt="two")
    results = [await world.finish(first.task_id), await world.finish(second.task_id)]

    assert [result.status.value for result in results] == ["success", "success"]
    states = [worker_state(_run_dir(world, handle.task_id)) for handle in (first, second)]
    assert [state["fork_id"] for state in states] == [SESSION, SESSION]
    assert states[0]["thread_id"] != states[1]["thread_id"]
    assert _hashes(_store(parent)) == kept


@pytest.mark.asyncio
async def test_a_mutating_follow_up_reports_only_its_own_changes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    (world.repo / "b.txt").write_text("v1\n", encoding="utf-8")
    import subprocess

    subprocess.run(["git", "-C", str(world.repo), "add", "b.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(world.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "b"],
        check=True,
    )
    monkeypatch.setenv("FAKE_WRITES", json.dumps({"a.txt": "parent\n", "b.txt": "v2\n"}))
    parent = await world.parent(tool="build")
    parent_result = (await world.call("get_run", {"repo_root": str(world.repo), "task_id": parent})).result
    assert sorted(parent_result.files_changed) == ["a.txt", "b.txt"]

    monkeypatch.setenv("FAKE_WRITES", json.dumps({"b.txt": "v3\n"}))
    handle = await world.follow(parent)
    result = (await world.finish(handle.task_id)).result

    assert result.status.value == "success", result
    assert result.files_changed == ["b.txt"]
    assert [(diff.old_text, diff.new_text) for diff in result.file_diffs] == [("v2\n", "v3\n")]


@pytest.mark.asyncio
async def test_a_store_gone_before_launch_fails_the_follow_up_without_starting_a_worker(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await world.parent()
    prepare = world.runner.prepare

    def prepare_then_lose_the_store(*args, **kwargs):  # type: ignore[no-untyped-def]
        spec = prepare(*args, **kwargs)
        retained_sessions.discard(parent)
        return spec

    monkeypatch.setattr(world.runner, "prepare", prepare_then_lose_the_store)
    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert (lookup.status.value, lookup.stop_reason) == ("error", StopReason.ERROR)
    assert lookup.summary.startswith(f"Dobby could not restore the session of run {parent} for this follow-up: ")
    assert lookup.result.raw_output_available is False and lookup.result.parent_task_id == parent
    # A missing store is the caller's to fix, not a sandbox violation.
    assert lookup.result.sandbox_violations == []
    assert worker_state(_run_dir(world, handle.task_id)) is None


@pytest.mark.asyncio
async def test_a_session_that_could_not_be_kept_warns_and_explains_itself_later(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retained_sessions, "RETAINED_SESSION_MAX_BYTES", 1)
    handle = await world.start(tool="plan", prompt="first")
    lookup = await world.finish(handle.task_id)

    warnings = [w for w in lookup.result.warnings if w.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)]
    assert lookup.status.value == "success" and len(warnings) == 1
    assert warnings[0] in _json(_run_dir(world, handle.task_id) / "result.json")["warnings"]
    assert lookup.continuable_until is None and not os.path.lexists(_store(handle.task_id))
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run", _cannot(handle.task_id, "Dobby could not keep its session (see that run's warnings).")
    )


@pytest.mark.parametrize(
    ("tool", "changes", "refused"),
    [
        (ToolName.REVIEW, {"agents": ["security", "correctness"]}, "A multi-agent review cannot be a follow-up"),
        (ToolName.REVIEW, {"agents": ["security"]}, None),
        (ToolName.BUILD, {"danger": True}, "A follow-up never runs with danger=true"),
        (ToolName.BUILD, {"isolation": "worktree"}, "A follow-up never runs in an isolated worktree"),
        (ToolName.BUILD, {"isolation": "none"}, None),
        (ToolName.BUILD, {}, None),
        (ToolName.PLAN, {"provider": "gemini", "model": "gemini-test"}, None),
        (ToolName.REVIEW, {"provider": "gemini", "model": "gemini-test", "agents": ["security", "correctness"]},
         "A multi-agent review cannot be a follow-up"),
    ],
)
def test_the_runner_refuses_follow_ups_a_kept_session_never_allows(
    world: World, tool: ToolName, changes: dict, refused: str | None
) -> None:
    from dobby_subagent_mcp.errors import InvocationValidationError
    from dobby_subagent_mcp.models import FollowUp

    request = InvocationRequest(
        **{"repo_root": str(world.repo), "provider": "codex", "model": "test-model", "prompt": "p", **changes}
    )
    follow_up = FollowUp(parent_task_id="parent", session_id=SESSION)
    if refused is None:
        spec = world.runner.prepare(tool, request, follow_up=follow_up)
        assert spec.follow_up == follow_up and spec.parent_task_id == "parent"
    else:
        with pytest.raises(InvocationValidationError, match=refused):
            world.runner.prepare(tool, request, follow_up=follow_up)
        # Refused before anything exists: no run directory without a request.json or result.json.
        runs = world.repo / ".dobby" / "runs"
        assert not runs.exists() or list(runs.iterdir()) == []
    # Without a follow-up the same request is a new run as before.
    assert world.runner.prepare(tool, request).parent_task_id is None


# ------------------------------------------------------------------ cancellation while keeping


@pytest.mark.asyncio
async def test_a_run_cancelled_while_its_session_is_kept_keeps_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = threading.Event()
    release = threading.Event()
    real = retained_sessions.retain_and_sweep

    def slow(*args, **kwargs):  # type: ignore[no-untyped-def]
        issue = real(*args, **kwargs)
        kept.set()
        release.wait(30)
        return issue

    monkeypatch.setattr(retained_sessions, "retain_and_sweep", slow)
    handle = await world.start(tool="plan", prompt="first")
    try:
        assert await asyncio.to_thread(kept.wait, 60)
        state = worker_state(_run_dir(world, handle.task_id))
        if state is not None:
            world.groups.append(state["pgid"])
        assert (_store(handle.task_id) / "session.json").exists()
        # The cancel waits for the move to finish before it unwinds the run.
        timer = threading.Timer(0.3, release.set)
        timer.start()
        lookup = await world.call("cancel_run", {"repo_root": str(world.repo), "task_id": handle.task_id})
    finally:
        release.set()

    assert (lookup.state, lookup.stop_reason) == (AsyncRunState.FINISHED, StopReason.CANCELLED)
    assert lookup.continuable_until is None
    assert not os.path.lexists(_store(handle.task_id))
    assert not os.path.lexists(paths_module.private_runtime_base() / handle.task_id)
    with pytest.raises(ToolError) as caught:
        await world.follow(handle.task_id)
    assert str(caught.value) == _refusal(
        "continue_run", _cannot(handle.task_id, "it was cancelled. Start a new run.")
    )


@pytest.mark.asyncio
async def test_a_cancel_waits_for_the_thread_then_runs_its_cleanup() -> None:
    release = threading.Event()
    finished: list[str] = []

    def slow() -> str:
        release.wait(10)
        finished.append("thread")
        return "done"

    task = asyncio.create_task(
        runner_module._in_thread_to_completion(slow, on_cancel=lambda: finished.append("cleanup"))
    )
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    # Still waiting for the thread, even though it was cancelled.
    assert not task.done() and finished == []
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished == ["thread", "cleanup"]


@pytest.mark.asyncio
async def test_without_a_cancel_the_threads_result_or_error_comes_back() -> None:
    assert await runner_module._in_thread_to_completion(lambda: 7) == 7

    def broken() -> None:
        raise OSError("boom")

    with pytest.raises(OSError, match="boom"):
        await runner_module._in_thread_to_completion(broken)


# ------------------------------------------------------------------ helpers


def _spec(repo: Path, task_id: str) -> ResolvedInvocation:
    return ResolvedInvocation(
        tool=ToolName.PLAN,
        request=InvocationRequest(repo_root=str(repo), provider="codex", model="test-model", prompt="p"),
        requested_timeout_seconds=600,
        repo_root=repo,
        provider="codex",
        model="test-model",
        reasoning_effort="medium",
        sandbox_roots=[repo],
        artifacts=create_run_artifacts(repo, task_id=task_id),
    )


def _codex_home(tmp_path: Path) -> Path:
    home = tmp_path / f"runtime-{time.monotonic_ns()}" / "codex-home"
    rollout = home / "sessions" / "2026" / "12" / "05" / ROLLOUT_NAME
    rollout.parent.mkdir(parents=True)
    rollout.write_text('{"type":"session_meta"}\n', encoding="utf-8")
    return home
