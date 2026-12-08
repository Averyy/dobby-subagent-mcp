"""Keeping a finished run's session for continue_run: the store, its record, restore and sweep.

The private runtime base is the test-owned one conftest provides, so every
store here lives in pytest's temporary tree. Contention is made by holding a
lock on a second descriptor, never by timing.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

import pytest

from dobby_subagent_mcp import ownership, retained_sessions
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.models import (
    GEMINI_SESSIONS_DIRNAME,
    RETAINED_SESSION_TTL_SECONDS,
    RETAINED_SESSIONS_DIRNAME,
    InvocationRequest,
    Provider,
    ResolvedInvocation,
    ReviewAgent,
    StopReason,
    ToolName,
    ToolResponse,
    WorktreeIsolation,
)
from dobby_subagent_mcp.paths import create_run_artifacts, write_json
from dobby_subagent_mcp.retained_sessions import (
    UNUSABLE,
    NotContinuable,
)

SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
ROLLOUT = Path("sessions") / "2026" / "12" / "05" / f"rollout-2026-12-05T00-00-00-{SESSION}.jsonl"
NOW = 1_800_000_000.0


@pytest.fixture
def base() -> Path:
    return paths_module.private_runtime_base()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def _spec(
    repo: Path,
    task_id: str = "run-1",
    *,
    provider: Provider = Provider.CODEX,
    tool: ToolName = ToolName.PLAN,
    agents: tuple[ReviewAgent, ...] = (),
    danger: bool = False,
    extra_roots: tuple[str, ...] = (),
    isolated: bool = False,
) -> ResolvedInvocation:
    worktree = repo / ".dobby" / "worktrees" / task_id
    return ResolvedInvocation(
        tool=tool,
        request=InvocationRequest(
            repo_root=str(repo), provider=provider, model="gpt-x", prompt="p",
            agents=list(agents), danger=danger, extra_roots=list(extra_roots),
            isolation="worktree" if isolated else "none",
        ),
        requested_timeout_seconds=600,
        repo_root=worktree if isolated else repo,
        provider=provider,
        model="gpt-x",
        reasoning_effort="low",
        sandbox_roots=[worktree if isolated else repo],
        artifacts=create_run_artifacts(repo, task_id=task_id),
        isolation=(
            WorktreeIsolation(
                caller_root=repo, worktree=worktree, branch=f"dobby/{task_id}", start_point="HEAD",
                start_commit="c" * 40,
            )
            if isolated
            else None
        ),
    )


def _response(spec: ResolvedInvocation, stop_reason: StopReason | None) -> ToolResponse:
    return ToolResponse(
        task_id=spec.artifacts.run_dir.name, tool=spec.tool, status="success", summary="s", completeness="full",
        artifact_paths={}, repo_root=str(spec.repo_root), provider=spec.provider, model=spec.model,
        reasoning_effort=spec.reasoning_effort, stop_reason=stop_reason,
    )


def _runtime(tmp_path: Path) -> Path:
    """A finished run's private runtime, as Codex and Dobby leave it; its CODEX_HOME."""
    runtime = tmp_path / "runtime"
    home = runtime / "codex-home"
    (home / ROLLOUT).parent.mkdir(parents=True)
    (home / ROLLOUT).write_text('{"type":"session_meta"}\n', encoding="utf-8")
    (home / "session_index.jsonl").write_text(json.dumps({"id": SESSION}) + "\n", encoding="utf-8")
    (home / "auth.json").write_text('{"tokens": "secret"}', encoding="utf-8")
    (home / "config.toml").write_text('model = "gpt-x"\n', encoding="utf-8")
    (home / "state_5.sqlite").write_bytes(b"SQLite format 3\x00cwd=" + str(runtime).encode())
    (home / "dobby-agents").mkdir()
    (runtime / "claude-config").mkdir()
    (runtime / "claude-config" / "settings.json").write_text("{}", encoding="utf-8")
    (runtime / "scratch" / "tmp").mkdir(parents=True)
    keychains = runtime / "home" / "Library"
    keychains.mkdir(parents=True)
    (keychains / "Keychains").symlink_to(tmp_path, target_is_directory=True)
    (runtime / "output-schema.json").write_text("{}", encoding="utf-8")
    return home


def _store(base: Path, task_id: str = "run-1") -> Path:
    return base / RETAINED_SESSIONS_DIRNAME / task_id


def _gemini_store(base: Path, task_id: str = "run-1") -> Path:
    return base / GEMINI_SESSIONS_DIRNAME / task_id


def _record(repo: Path, name: str = "run-1", **overrides: object) -> dict:
    record = {
        "format": 1, "task_id": name, "provider": "codex", "tool": "plan", "model": "gpt-x",
        "reasoning_effort": "low", "session_id": SESSION, "repo_root": str(repo), "extra_roots": [],
        "agents": [], "created_at": NOW, "expires_at": NOW + RETAINED_SESSION_TTL_SECONDS,
    }
    record.update(overrides)
    return record


def _write_store(base: Path, repo: Path, name: str = "run-1", **overrides: object) -> Path:
    """A store as ``retain`` leaves one, named ``name``, with ``session.json`` holding ``overrides``.

    A Gemini one is where Gemini stores are, and names its own run as the one
    whose workspace its conversation uses unless ``overrides`` says otherwise.
    """
    if overrides.get("provider") == "gemini":
        store = _gemini_store(base, name)
        overrides = {"workspace_task_id": name, **overrides}
    else:
        store = _store(base, name)
    (store / "data" / ROLLOUT).parent.mkdir(parents=True)
    (store / "data" / ROLLOUT).write_text('{"type":"session_meta"}\n', encoding="utf-8")
    (store / ".lock").write_text("", encoding="utf-8")
    (store / "session.json").write_text(json.dumps(_record(repo, name, **overrides)), encoding="utf-8")
    return store


def _age(path: Path, seconds: float) -> None:
    when = time.time() - seconds
    os.utime(path, (when, when), follow_symlinks=False)


# ------------------------------------------------------------------ keeping


# ------------------------------------------------------------------ eligibility


# ------------------------------------------------------------------ loading


@pytest.mark.parametrize(
    "overrides",
    [
        {"task_id": "run-2"},
        {"extra": "field"},
        {"agents": ["security", "correctness"]},
        {"provider": "openai"},
        {"usage": {"input_tokens": -1, "cached_input_tokens": 0, "output_tokens": 0}},
        {"usage": {"input_tokens": 1}},
        {"session_id": "fake-thread"},
        {"session_id": SESSION.upper()},
        {"format": 2},
        {"model": ""},
        {"workspace_task_id": ".sessions"},
        {"workspace_task_id": "../run-1"},
        {"workspace_task_id": ""},
    ],
)
def test_a_record_dobby_did_not_write_is_unusable(base: Path, repo: Path, overrides: dict) -> None:
    _write_store(base, repo, **overrides)

    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", repo, clock=lambda: NOW)

    assert caught.value.kind == UNUSABLE
    assert retained_sessions.continuable_until("run-1", repo, clock=lambda: NOW) is None


# ------------------------------------------------------------------ restoring


@pytest.mark.parametrize(
    "problem", ["expired", "other repo", "missing", "symlink in data", "dangling symlink", "fifo in data",
                "file in the way"]
)
def test_restore_fails_closed(tmp_path: Path, base: Path, repo: Path, problem: str) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    home = tmp_path / "follow" / "codex-home"
    home.mkdir(parents=True)
    clock = lambda: NOW  # noqa: E731
    target_repo = repo
    if problem == "expired":
        clock = lambda: NOW + RETAINED_SESSION_TTL_SECONDS  # noqa: E731
    elif problem == "other repo":
        target_repo = tmp_path / "other"
    elif problem == "missing":
        ownership._remove_tree(_store(base))
    elif problem == "symlink in data":
        (_store(base) / "data" / "sessions" / "link").symlink_to(tmp_path / "runtime" / "codex-home" / "auth.json")
    elif problem == "dangling symlink":
        (_store(base) / "data" / "sessions" / "link").symlink_to(tmp_path / "nowhere")
    elif problem == "fifo in data":
        os.mkfifo(_store(base) / "data" / "sessions" / "fifo")
    else:
        (home / "session_index.jsonl").write_text("mine\n", encoding="utf-8")

    with pytest.raises(RunnerError, match="^Dobby could not restore the session of run run-1 for this follow-up: "):
        retained_sessions.restore("run-1", target_repo, home, clock=clock)
    if problem == "file in the way":
        assert (home / "session_index.jsonl").read_text(encoding="utf-8") == "mine\n"
    assert not (home / "auth.json").exists()


# ------------------------------------------------------------------ discarding


# ------------------------------------------------------------------ sweeping


@pytest.mark.parametrize("record", ["not json", "a later version's", "a link", "over the cap"])
def test_a_record_this_version_cannot_read_is_kept_for_as_long_as_a_session_is(
    base: Path, repo: Path, tmp_path: Path, record: str
) -> None:
    """Another server version may continue it: it goes only once a session written when it was would expire."""
    store = _write_store(base, repo)
    path = store / "session.json"
    if record == "not json":
        path.write_text("{not json", encoding="utf-8")
    elif record == "a later version's":
        path.write_text(json.dumps(_record(repo, expires_at=NOW - 1, unknown_field=1)), encoding="utf-8")
    elif record == "a link":
        (tmp_path / "elsewhere.json").write_text("{}", encoding="utf-8")
        path.unlink()
        path.symlink_to(tmp_path / "elsewhere.json")
    else:
        path.write_bytes(b" " * (64 * 1024 + 1))
    os.utime(path, (NOW, NOW), follow_symlinks=False)
    # Long past the grace for a store still being made.
    _age(store, ownership.LOCKLESS_GRACE_SECONDS * 10)
    expires = NOW + RETAINED_SESSION_TTL_SECONDS

    early = retained_sessions.sweep(base, clock=lambda: expires - 0.5)
    assert early.kept == [store] and early.removed == [] and early.young == [] and os.path.lexists(store)

    due = retained_sessions.sweep(base, clock=lambda: expires)
    assert due.removed == [store] and not os.path.lexists(store)


@pytest.mark.parametrize(
    ("age", "kind"), [(ownership.LOCKLESS_GRACE_SECONDS - 5, "young"), (ownership.LOCKLESS_GRACE_SECONDS + 5, "left")]
)
def test_a_store_without_a_lock_is_never_swept(base: Path, repo: Path, age: float, kind: str) -> None:
    store = _write_store(base, repo, expires_at=NOW)
    (store / ".lock").unlink()
    _age(store, age)

    report = retained_sessions.sweep(base)

    assert store.exists() and report.removed == []
    assert report.young == ([store] if kind == "young" else [])
    assert len(report.left) == (1 if kind == "left" else 0)


# ------------------------------------------------------------------ explaining


def _finished(repo: Path, task_id: str = "run-1", **changes: object) -> Path:
    """The run's records as a finished, eligible Codex run leaves them; its result.json."""
    spec = _spec(repo, task_id)
    write_json(spec.artifacts.result_json, _response(spec, StopReason.END_TURN).model_copy(update=changes).model_dump(mode="json"))
    write_json(spec.artifacts.request_json, {"task_id": task_id, "request": {"danger": False}})
    return spec.artifacts.result_json


def _explained(repo: Path, task_id: str = "run-1", *, running: bool = False, clock=time.time) -> str:  # type: ignore[no-untyped-def]
    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load_or_explain(task_id, repo, running=running, clock=clock)
    return str(caught.value)


MISSING_MESSAGE = (
    "Run run-1 cannot be continued: no kept session was found for it: its worker never started one, or the kept "
    "session has since been removed. Start a new run."
)


def test_a_session_that_was_removed_is_not_blamed_on_the_worker(tmp_path: Path, repo: Path) -> None:
    """The run was kept and then removed; its records cannot say which, so neither does the message."""
    _finished(repo)
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path))
    assert retained_sessions.discard("run-1") is None
    assert _explained(repo) == MISSING_MESSAGE


# ------------------------------------------------------------------ follow-up identity


# ------------------------------------------------------------------ the shared lock's wait


@pytest.mark.parametrize(("left", "pauses"), [(0.0, []), (0.01, [0.01])])
def test_restore_gives_up_once_the_wait_is_spent(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, left: float, pauses: list[float]
) -> None:
    """The last pause is only what is left of the wait, and none is taken with nothing left."""
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    readings = iter([100.0, 100.0 + retained_sessions._RESTORE_LOCK_WAIT_SECONDS - left, 1_000.0])
    taken: list[float] = []
    monkeypatch.setattr(retained_sessions, "_monotonic", lambda: next(readings))
    monkeypatch.setattr(retained_sessions, "_sleep", taken.append)
    home = tmp_path / "follow" / "codex-home"
    home.mkdir(parents=True)
    holder = os.open(_store(base) / ".lock", os.O_RDWR)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(RunnerError, match="is busy"):
            retained_sessions.restore("run-1", repo, home, clock=lambda: NOW)
    finally:
        os.close(holder)
    assert taken == pytest.approx(pauses)


# ------------------------------------------------------------------ the sweep's grace


# ------------------------------------------------------------------ private trees


# ------------------------------------------------------------------ an agy conversation


# ------------------------------------------------------------------ explaining a Gemini run that was not kept
