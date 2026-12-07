"""Keeping a finished run's session for continue_run: the store, its record, restore and sweep.

The private runtime base is the test-owned one conftest provides, so every
store here lives in pytest's temporary tree. Contention is made by holding a
lock on a second descriptor, never by timing.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import shutil
import stat
import time
from pathlib import Path

import pytest

from dobby_subagent_mcp import ownership, retained_sessions
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.backends.gemini.runtime import GeminiRuntime
from dobby_subagent_mcp.backends.gemini.worker import GeminiWorker
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.models import (
    FollowUp,
    GEMINI_SESSIONS_DIRNAME,
    RETAINED_SESSION_TTL_SECONDS,
    RETAINED_SESSIONS_DIRNAME,
    InvocationRequest,
    Provider,
    ResolvedInvocation,
    ReviewAgent,
    StopReason,
    TokenUsage,
    ToolName,
    ToolResponse,
    WorktreeIsolation,
)
from dobby_subagent_mcp.paths import create_run_artifacts, write_json
from dobby_subagent_mcp.retained_sessions import (
    MISSING,
    REFUSED,
    UNUSABLE,
    NotContinuable,
    RetainedSessionRecord,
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


def _tree(root: Path) -> dict[str, str]:
    """Every entry under ``root`` by relative path: a file's SHA-256, or ``dir``."""
    found: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            found[relative] = "link"
        elif path.is_dir():
            found[relative] = "dir"
        else:
            found[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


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


def test_a_finished_runs_session_is_moved_into_a_private_store_with_its_record(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    home = _runtime(tmp_path)
    spec = _spec(repo, tool=ToolName.REVIEW, agents=(ReviewAgent.SECURITY,), extra_roots=("../shared",))
    rollout = (home / ROLLOUT).read_bytes()

    assert retained_sessions.retain(spec, SESSION, home, clock=lambda: NOW) is None

    store = _store(base)
    for directory in (base / RETAINED_SESSIONS_DIRNAME, store, store / "data"):
        assert stat.S_IMODE(directory.lstat().st_mode) == 0o700, directory
    for file in (store / ".lock", store / "session.json"):
        assert stat.S_IMODE(file.lstat().st_mode) == 0o600, file
    assert (store / "data" / ROLLOUT).read_bytes() == rollout
    # Moved, not copied: nothing of the session is left for the runtime cleanup.
    assert not (home / "sessions").exists() and not (home / "session_index.jsonl").exists()
    text = (store / "session.json").read_text(encoding="utf-8")
    record = json.loads(text)
    # A stable on-disk form: sorted keys, two-space indents, a final newline.
    assert text == json.dumps(record, indent=2, sort_keys=True) + "\n"
    assert record == {
        "format": 1, "task_id": "run-1", "provider": "codex", "tool": "review", "model": "gpt-x",
        "reasoning_effort": "low", "session_id": SESSION, "repo_root": str(repo), "extra_roots": ["../shared"],
        "agents": ["security"], "created_at": NOW, "expires_at": NOW + RETAINED_SESSION_TTL_SECONDS,
    }
    # The store's lock is free again once it is written.
    fd = os.open(store / ".lock", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def test_only_the_session_is_kept_never_credentials_config_or_state(tmp_path: Path, base: Path, repo: Path) -> None:
    home = _runtime(tmp_path)
    runtime = home.parent

    assert retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW) is None

    assert set(_tree(_store(base))) == {
        ".lock", "session.json", "data", "data/session_index.jsonl", "data/sessions", "data/sessions/2026",
        "data/sessions/2026/12", "data/sessions/2026/12/05", f"data/{ROLLOUT}",
    }
    # Everything else stays in the runtime, which Dobby removes whole.
    for left in ("codex-home/auth.json", "codex-home/config.toml", "codex-home/state_5.sqlite",
                 "codex-home/dobby-agents", "claude-config/settings.json", "scratch/tmp", "output-schema.json"):
        assert (runtime / left).exists(), left
    assert (runtime / "home" / "Library" / "Keychains").is_symlink()


def test_a_store_that_already_exists_is_never_adopted(tmp_path: Path, base: Path, repo: Path) -> None:
    home = _runtime(tmp_path)
    planted = _store(base)
    planted.mkdir(parents=True)
    (planted / "canary").write_text("keep", encoding="utf-8")

    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)

    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
    assert "never adopted" in issue
    assert _tree(planted) == {"canary": hashlib.sha256(b"keep").hexdigest()}
    assert (home / ROLLOUT).exists()


def test_a_symlinked_sessions_directory_is_refused_and_its_target_untouched(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    home = _runtime(tmp_path)
    target = tmp_path / "elsewhere"
    (target / "run-1").mkdir(parents=True)
    (target / "run-1" / "canary").write_text("keep", encoding="utf-8")
    base.mkdir(parents=True, exist_ok=True)
    (base / RETAINED_SESSIONS_DIRNAME).symlink_to(target, target_is_directory=True)

    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)

    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
    # Nothing written there, and nothing it reaches removed.
    assert _tree(target) == {"run-1": "dir", "run-1/canary": hashlib.sha256(b"keep").hexdigest()}
    assert (home / ROLLOUT).exists()


def test_a_symlinked_base_is_refused_for_keeping(tmp_path: Path, base: Path, repo: Path) -> None:
    home = _runtime(tmp_path)
    real = tmp_path / "real-base"
    real.mkdir()
    base.parent.mkdir(parents=True, exist_ok=True)
    base.symlink_to(real, target_is_directory=True)

    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)

    assert issue == (
        f"{retained_sessions.RETENTION_ISSUE_PREFIX}: Private runtime base must not be a symlink: {base}."
    )
    assert list(real.iterdir()) == [] and (home / ROLLOUT).exists()


def test_a_base_inside_system_temp_is_refused_for_keeping(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _runtime(tmp_path)
    monkeypatch.setattr(paths_module, "is_inside_temp", lambda path: True)

    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)

    assert issue is not None and "inside a system temp directory" in issue
    assert not os.path.lexists(base / RETAINED_SESSIONS_DIRNAME) and (home / ROLLOUT).exists()


@pytest.mark.parametrize("planted", ["symlink", "fifo", "linked sessions", "dangling sessions"])
def test_anything_but_directories_and_files_in_the_session_refuses_with_no_store(
    tmp_path: Path, base: Path, repo: Path, planted: str
) -> None:
    home = _runtime(tmp_path)
    odd = home / "sessions" / "2026" / "odd"
    if planted == "symlink":
        odd.symlink_to(tmp_path / "runtime" / "codex-home" / "auth.json")
    elif planted == "fifo":
        os.mkfifo(odd)
    else:
        # The whole sessions entry is a link, to a real tree or to nothing.
        real = tmp_path / "real-sessions"
        (home / "sessions").rename(real)
        odd = home / "sessions"
        odd.symlink_to(real if planted == "linked sessions" else tmp_path / "nowhere", target_is_directory=True)
    rollouts = list((tmp_path / "runtime" / "codex-home").rglob("rollout-*")) + list(tmp_path.glob("real-*/**/rollout-*"))

    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)

    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
    assert not os.path.lexists(_store(base))
    # Nothing moved: the session, the odd entry and session_index.jsonl stay where they were.
    assert os.path.lexists(odd) and (home / "session_index.jsonl").exists()
    assert all(path.exists() for path in rollouts)


@pytest.mark.parametrize(("slack", "kept"), [(0, True), (-1, False)])
def test_a_record_too_large_to_be_read_back_is_not_kept(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, slack: int, kept: bool
) -> None:
    """A no-repo run can name hundreds of files; a record Dobby could write but never read is a warning instead."""
    roots = tuple(f"/shared/{index:04d}" for index in range(50))
    spec = _spec(repo, extra_roots=roots)
    assert retained_sessions.retain(spec, SESSION, _runtime(tmp_path), clock=lambda: NOW) is None
    size = len((_store(base) / "session.json").read_bytes())
    shutil.rmtree(_store(base))
    shutil.rmtree(tmp_path / "runtime")
    monkeypatch.setattr(retained_sessions, "_RECORD_MAX_BYTES", size + slack)

    issue = retained_sessions.retain(spec, SESSION, _runtime(tmp_path), clock=lambda: NOW)

    if kept:
        assert issue is None
        assert retained_sessions.load("run-1", repo, clock=lambda: NOW).extra_roots == list(roots)
    else:
        assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
        assert "its record would be larger than" in issue
        assert not os.path.lexists(_store(base))


def test_a_session_over_the_size_cap_is_not_kept(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _runtime(tmp_path)
    total = (home / ROLLOUT).stat().st_size + (home / "session_index.jsonl").stat().st_size

    monkeypatch.setattr(retained_sessions, "RETAINED_SESSION_MAX_BYTES", total - 1)
    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)
    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
    assert not os.path.lexists(_store(base))

    monkeypatch.setattr(retained_sessions, "RETAINED_SESSION_MAX_BYTES", total)
    assert retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW) is None
    assert (_store(base) / "data" / ROLLOUT).exists()


@pytest.mark.parametrize("layout", ["empty sessions", "nothing"])
def test_a_run_with_no_session_data_keeps_nothing_and_says_nothing(
    tmp_path: Path, base: Path, repo: Path, layout: str
) -> None:
    home = tmp_path / "runtime" / "codex-home"
    home.mkdir(parents=True)
    (home / "auth.json").write_text("{}", encoding="utf-8")
    if layout == "empty sessions":
        (home / "sessions" / "2026").mkdir(parents=True)

    assert retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW) is None
    assert not os.path.lexists(base / RETAINED_SESSIONS_DIRNAME / "run-1")


def test_a_missing_codex_home_is_reported(tmp_path: Path, repo: Path) -> None:
    issue = retained_sessions.retain(_spec(repo), SESSION, tmp_path / "gone", clock=lambda: NOW)
    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)


def test_an_invalid_session_id_is_never_recorded(tmp_path: Path, base: Path, repo: Path) -> None:
    issue = retained_sessions.retain(_spec(repo), "fake-thread", _runtime(tmp_path), clock=lambda: NOW)
    assert issue is not None and "Codex thread id" in issue
    assert not os.path.lexists(_store(base))


def test_a_failure_after_the_store_exists_removes_all_of_it(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _runtime(tmp_path)

    def broken(_store_fd: int, _record: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(retained_sessions, "_write_record", broken)
    issue = retained_sessions.retain(_spec(repo), SESSION, home, clock=lambda: NOW)

    assert issue == f"{retained_sessions.RETENTION_ISSUE_PREFIX}: No space left on device."
    assert not os.path.lexists(_store(base))


# ------------------------------------------------------------------ eligibility


@pytest.mark.parametrize("stop_reason", [None, *StopReason])
def test_an_eligible_codex_run_is_kept_whatever_it_ended_with_but_a_cancel_or_violation(
    repo: Path, stop_reason: StopReason | None
) -> None:
    spec = _spec(repo)
    refusal = retained_sessions.retention_refusal(spec, _response(spec, stop_reason), SESSION)
    expected = {
        StopReason.CANCELLED: retained_sessions.CANCELLED_REASON,
        StopReason.SANDBOX_VIOLATION: retained_sessions.SANDBOX_VIOLATION_REASON,
    }.get(stop_reason)
    assert refusal == expected


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, None),
        ({"provider": Provider.GEMINI}, None),
        ({"provider": Provider.GEMINI, "tool": ToolName.BUILD}, None),
        ({"provider": Provider.GEMINI, "tool": ToolName.BUILD, "isolated": True}, retained_sessions.ISOLATED_REASON),
        ({"provider": Provider.GEMINI, "tool": ToolName.REVIEW, "agents": (ReviewAgent.SECURITY,)}, None),
        ({"provider": Provider.GEMINI, "tool": ToolName.REVIEW,
          "agents": (ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS)},
         retained_sessions.MULTI_AGENT_REASON),
        ({"danger": True, "tool": ToolName.BUILD}, retained_sessions.DANGER_REASON),
        ({"tool": ToolName.BUILD}, None),
        ({"tool": ToolName.BUILD, "isolated": False}, None),
        ({"tool": ToolName.BUILD, "isolated": True}, retained_sessions.ISOLATED_REASON),
        ({"tool": ToolName.REVIEW, "agents": (ReviewAgent.SECURITY, ReviewAgent.CORRECTNESS)},
         retained_sessions.MULTI_AGENT_REASON),
        ({"tool": ToolName.REVIEW, "agents": (ReviewAgent.SECURITY,)}, None),
        ({"tool": ToolName.REVIEW}, None),
    ],
)
def test_retention_refuses_danger_isolated_and_multi_agent_runs_of_either_provider(
    repo: Path, changes: dict, expected: str | None
) -> None:
    spec = _spec(repo, **changes)
    assert retained_sessions.retention_refusal(spec, _response(spec, StopReason.END_TURN), SESSION) == expected


@pytest.mark.parametrize("stop_reason", [None, *StopReason])
def test_an_eligible_gemini_run_is_kept_but_after_a_cancel_a_violation_or_a_stop_by_dobby(
    repo: Path, stop_reason: StopReason | None
) -> None:
    """Codex keeps what a stopped run wrote; agy's one SQLite file may not have been closed."""
    spec = _spec(repo, provider=Provider.GEMINI)
    refusal = retained_sessions.retention_refusal(spec, _response(spec, stop_reason), SESSION)
    expected = {
        StopReason.CANCELLED: retained_sessions.CANCELLED_REASON,
        StopReason.SANDBOX_VIOLATION: retained_sessions.SANDBOX_VIOLATION_REASON,
        StopReason.TIMEOUT: retained_sessions.INTERRUPTED_REASON,
        StopReason.STALL: retained_sessions.INTERRUPTED_REASON,
    }.get(stop_reason)
    assert refusal == expected


@pytest.mark.parametrize("provider", [Provider.CODEX, Provider.GEMINI])
@pytest.mark.parametrize(("session_id", "kept"), [(None, False), ("fake-thread", False), (SESSION, True)])
def test_retention_needs_the_runs_own_session_id(
    repo: Path, provider: Provider, session_id: str | None, kept: bool
) -> None:
    spec = _spec(repo, provider=provider)
    refusal = retained_sessions.retention_refusal(spec, _response(spec, StopReason.END_TURN), session_id)
    reason = (
        retained_sessions.NO_CONVERSATION_REASON if provider == Provider.GEMINI else retained_sessions.NO_SESSION_REASON
    )
    assert refusal == (None if kept else reason)


def test_a_gemini_run_stopped_by_dobby_is_refused_for_that_even_without_a_conversation(repo: Path) -> None:
    spec = _spec(repo, provider=Provider.GEMINI)
    assert (
        retained_sessions.retention_refusal(spec, _response(spec, StopReason.TIMEOUT), None)
        == retained_sessions.INTERRUPTED_REASON
    )


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        (SESSION, True),
        ("00000000-0000-0000-0000-000000000000", True),
        (SESSION.upper(), False),
        ("{" + SESSION + "}", False),
        (SESSION[:-1], False),
        (SESSION + "\n", False),
        (SESSION + "0", False),
        ("fake-thread", False),
        ("", False),
        (None, False),
        (123, False),
    ],
)
def test_a_session_id_is_exactly_a_lowercase_uuid(value: object, valid: bool) -> None:
    assert retained_sessions.is_session_id(value) is valid


# ------------------------------------------------------------------ loading


def test_a_valid_record_loads_back_as_written(tmp_path: Path, base: Path, repo: Path) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)

    record = retained_sessions.load("run-1", repo, clock=lambda: NOW)

    assert record == RetainedSessionRecord.model_validate(_record(repo))
    assert retained_sessions.continuable_until("run-1", repo, clock=lambda: NOW) == retained_sessions.utc_iso(
        NOW + RETAINED_SESSION_TTL_SECONDS
    )


def test_a_session_expires_exactly_at_its_expiry(base: Path, repo: Path) -> None:
    _write_store(base, repo)
    expires = NOW + RETAINED_SESSION_TTL_SECONDS

    assert retained_sessions.load("run-1", repo, clock=lambda: expires - 1).session_id == SESSION
    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", repo, clock=lambda: expires)
    assert caught.value.kind == REFUSED
    assert str(caught.value) == (
        f"Run run-1 cannot be continued: its session expired at {retained_sessions.utc_iso(expires)} "
        f"(sessions are kept {RETAINED_SESSION_TTL_SECONDS // 3600} hours)."
    )
    assert retained_sessions.continuable_until("run-1", repo, clock=lambda: expires) is None
    assert retained_sessions.continuable_until("run-1", repo, clock=lambda: expires - 1) is not None


def test_another_repositorys_session_reads_as_not_found(base: Path, repo: Path, tmp_path: Path) -> None:
    _write_store(base, repo)

    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", tmp_path / "other", clock=lambda: NOW)

    assert caught.value.kind == REFUSED
    assert str(caught.value) == retained_sessions.not_found_message("run-1")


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


def test_a_gemini_record_loads_with_the_usage_its_run_ended_on(base: Path, repo: Path) -> None:
    usage = {"input_tokens": 9, "cached_input_tokens": 4, "output_tokens": 2, "reasoning_tokens": 1}
    _write_store(base, repo, provider="gemini", usage=usage)

    record = retained_sessions.load("run-1", repo, clock=lambda: NOW)

    assert record.provider == Provider.GEMINI
    assert record.usage == TokenUsage(**usage)
    assert record.workspace_task_id == "run-1"
    assert retained_sessions.continuable_until("run-1", repo, clock=lambda: NOW) is not None


def test_a_gemini_record_must_name_the_run_whose_workspace_it_uses(base: Path, repo: Path) -> None:
    _write_store(base, repo, provider="gemini", workspace_task_id=None)

    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", repo, clock=lambda: NOW)

    assert caught.value.kind == UNUSABLE


def test_a_codex_record_has_no_usage(base: Path, repo: Path) -> None:
    _write_store(base, repo)
    record = retained_sessions.load("run-1", repo, clock=lambda: NOW)
    assert record.usage is None and record.workspace_task_id is None


def test_one_review_lens_is_a_direct_review_and_loads(base: Path, repo: Path) -> None:
    _write_store(base, repo, tool="review", agents=["security"])
    assert retained_sessions.load("run-1", repo, clock=lambda: NOW).agents == [ReviewAgent.SECURITY]


@pytest.mark.parametrize("planted", ["symlinked store", "symlinked record", "fifo record", "no record"])
def test_a_store_dobby_cannot_read_safely_is_unusable(base: Path, repo: Path, tmp_path: Path, planted: str) -> None:
    store = _write_store(base, repo)
    if planted == "symlinked store":
        real = tmp_path / "real-store"
        store.rename(real)
        store.symlink_to(real, target_is_directory=True)
    elif planted == "symlinked record":
        (tmp_path / "record.json").write_text(json.dumps(_record(repo)), encoding="utf-8")
        (store / "session.json").unlink()
        (store / "session.json").symlink_to(tmp_path / "record.json")
    elif planted == "fifo record":
        (store / "session.json").unlink()
        os.mkfifo(store / "session.json")
    else:
        (store / "session.json").unlink()

    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", repo, clock=lambda: NOW)

    assert caught.value.kind == UNUSABLE


def test_no_store_is_missing(repo: Path) -> None:
    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", repo, clock=lambda: NOW)
    assert caught.value.kind == MISSING


@pytest.mark.parametrize("task_id", ["../x", "", "a/b", "/abs", ".lock", "..", ".", ".sessions"])
def test_an_impossible_task_id_is_not_found(base: Path, repo: Path, task_id: str) -> None:
    _write_store(base, repo)
    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load(task_id, repo, clock=lambda: NOW)
    assert (caught.value.kind, str(caught.value)) == (REFUSED, retained_sessions.not_found_message(task_id))


def test_a_symlinked_base_is_never_read_through(base: Path, repo: Path, tmp_path: Path) -> None:
    _write_store(base, repo)
    real = tmp_path / "real-base"
    base.rename(real)
    base.symlink_to(real, target_is_directory=True)

    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("run-1", repo, clock=lambda: NOW)
    assert caught.value.kind == UNUSABLE


# ------------------------------------------------------------------ restoring


def test_restore_copies_the_session_and_leaves_the_store_as_it_was(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    before = _tree(_store(base))
    first = tmp_path / "follow-1" / "codex-home"
    (first / "sessions").mkdir(parents=True)
    second = tmp_path / "follow-2" / "codex-home"
    second.mkdir(parents=True)

    record = retained_sessions.restore("run-1", repo, first, clock=lambda: NOW)
    retained_sessions.restore("run-1", repo, second, clock=lambda: NOW)

    assert record.session_id == SESSION
    assert _tree(_store(base)) == before
    for home in (first, second):
        assert _tree(home) == {key.removeprefix("data/"): value for key, value in before.items()
                               if key.startswith("data/")}
        assert stat.S_IMODE((home / ROLLOUT).stat().st_mode) == 0o600
        assert stat.S_IMODE((home / "sessions" / "2026").stat().st_mode) == 0o700


def test_restore_shares_the_lock_with_other_follow_ups(tmp_path: Path, base: Path, repo: Path) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    holder = os.open(_store(base) / ".lock", os.O_RDWR)
    try:
        fcntl.flock(holder, fcntl.LOCK_SH)
        home = tmp_path / "follow" / "codex-home"
        home.mkdir(parents=True)
        retained_sessions.restore("run-1", repo, home, clock=lambda: NOW)
        assert (home / ROLLOUT).exists()
    finally:
        os.close(holder)


def test_restore_of_a_store_being_written_or_removed_is_busy(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    monkeypatch.setattr(retained_sessions, "_RESTORE_LOCK_WAIT_SECONDS", 0.0)
    home = tmp_path / "follow" / "codex-home"
    home.mkdir(parents=True)
    holder = os.open(_store(base) / ".lock", os.O_RDWR)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(RunnerError, match="is busy"):
            retained_sessions.restore("run-1", repo, home, clock=lambda: NOW)
    finally:
        os.close(holder)
    assert list(home.iterdir()) == []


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


def test_discard_removes_a_store_and_tolerates_none(tmp_path: Path, base: Path, repo: Path) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)

    assert retained_sessions.discard("run-1") is None
    assert not os.path.lexists(_store(base))
    assert retained_sessions.discard("run-1") is None
    assert retained_sessions.discard("../x") is None


def test_discard_warns_only_about_a_store_it_could_not_remove(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warned: list[str] = []

    class Recorder:
        def warning(self, message: str, *args: object) -> None:
            warned.append(message % args)

    monkeypatch.setattr(retained_sessions, "_LOGGER", Recorder())
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path / "first"), clock=lambda: NOW)
    assert retained_sessions.discard("run-1") is None
    assert warned == []

    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path / "second"), clock=lambda: NOW)
    failure = OSError(13, "Permission denied")
    monkeypatch.setattr(ownership, "_remove_tree", lambda _root: failure)
    assert retained_sessions.discard("run-1") is failure
    assert warned == ["Could not remove the kept session of cancelled run run-1: [Errno 13] Permission denied"]


# ------------------------------------------------------------------ sweeping


def test_a_failing_quiet_sweep_is_logged_to_the_logger_given_else_the_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    class Recorder:
        def __init__(self, name: str) -> None:
            self.name = name

        def exception(self, message: str, *args: object) -> None:
            calls.append((self.name, message % args))

    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(retained_sessions, "sweep", broken)
    monkeypatch.setattr(retained_sessions, "_LOGGER", Recorder("module"))

    retained_sessions.sweep_quietly(logger=Recorder("given"))  # type: ignore[arg-type]
    retained_sessions.sweep_quietly()

    assert calls == [
        ("given", "The sweep of kept sessions failed"),
        ("module", "The sweep of kept sessions failed"),
    ]


def test_an_expired_store_is_swept_at_its_expiry_and_not_before(base: Path, repo: Path) -> None:
    store = _write_store(base, repo)
    expires = NOW + RETAINED_SESSION_TTL_SECONDS

    early = retained_sessions.sweep(base, clock=lambda: expires - 1)
    assert early.kept == [store] and early.removed == [] and store.exists()

    due = retained_sessions.sweep(base, clock=lambda: expires)
    assert due.removed == [store] and not os.path.lexists(store)


@pytest.mark.parametrize("held", [fcntl.LOCK_SH, fcntl.LOCK_EX])
def test_a_store_in_use_is_never_swept(base: Path, repo: Path, held: int) -> None:
    store = _write_store(base, repo)
    holder = os.open(store / ".lock", os.O_RDWR)
    try:
        fcntl.flock(holder, held)
        report = retained_sessions.sweep(base, clock=lambda: NOW + RETAINED_SESSION_TTL_SECONDS + 5)
    finally:
        os.close(holder)
    assert report.locked == [store] and report.removed == []
    assert (store / "data" / ROLLOUT).exists()


@pytest.mark.parametrize(
    ("age", "removed"),
    [(ownership.LOCKLESS_GRACE_SECONDS - 5, False), (ownership.LOCKLESS_GRACE_SECONDS + 5, True)],
)
def test_a_store_that_never_got_a_record_is_swept_only_once_old(
    base: Path, repo: Path, age: float, removed: bool
) -> None:
    store = _write_store(base, repo)
    (store / "session.json").unlink()
    _age(store, age)

    report = retained_sessions.sweep(base)

    assert os.path.lexists(store) is not removed
    assert report.removed == ([store] if removed else [])
    assert report.young == ([] if removed else [store])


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


def test_both_kinds_of_store_are_swept(base: Path, repo: Path) -> None:
    codex = _write_store(base, repo, name="codex", expires_at=NOW)
    gemini = _write_store(base, repo, name="gemini", provider="gemini", expires_at=NOW)
    live = _write_store(base, repo, name="live", provider="gemini")

    report = retained_sessions.sweep(base, clock=lambda: NOW + 10)

    assert report.removed == [codex, gemini] and report.kept == [live]


def test_the_gemini_stores_are_swept_without_a_codex_store_directory(base: Path, repo: Path) -> None:
    gemini = _write_store(base, repo, provider="gemini", expires_at=NOW)
    assert not os.path.lexists(base / RETAINED_SESSIONS_DIRNAME)

    assert retained_sessions.sweep(base, clock=lambda: NOW + 10).removed == [gemini]


def test_a_gemini_store_loads_without_a_codex_store_directory_or_beside_one(base: Path, repo: Path) -> None:
    _write_store(base, repo, name="gemini", provider="gemini")
    assert retained_sessions.load("gemini", repo, clock=lambda: NOW).provider == Provider.GEMINI

    _write_store(base, repo, name="codex")
    assert retained_sessions.load("gemini", repo, clock=lambda: NOW).provider == Provider.GEMINI
    assert retained_sessions.load("codex", repo, clock=lambda: NOW).provider == Provider.CODEX
    with pytest.raises(NotContinuable) as caught:
        retained_sessions.load("neither", repo, clock=lambda: NOW)
    assert caught.value.kind == MISSING


def test_discard_removes_a_gemini_store(base: Path, repo: Path) -> None:
    gemini = _write_store(base, repo, provider="gemini")
    codex = _write_store(base, repo, name="other")

    assert retained_sessions.discard("run-1") is None

    assert not os.path.lexists(gemini) and codex.exists()


def test_a_server_from_before_gemini_follow_ups_leaves_the_gemini_stores_alone(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    """Its sweep removes a record it cannot read from ``.sessions`` alone, and its runtime sweep never a lockless one.

    The Gemini record has fields such a server rejects; being outside
    ``.sessions`` is what keeps it.
    """
    assert _keep_conversation(_gemini_spec(repo), _gemini_runtime(tmp_path)) is None

    assert not os.path.lexists(base / RETAINED_SESSIONS_DIRNAME)
    assert _gemini_store(base).is_dir()
    assert not os.path.lexists(base / GEMINI_SESSIONS_DIRNAME / ownership.LOCK_FILENAME)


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


@pytest.mark.parametrize("lock_kind", ["symlink", "directory"])
def test_a_lock_that_is_not_a_file_is_reported_and_left(base: Path, repo: Path, tmp_path: Path, lock_kind: str) -> None:
    store = _write_store(base, repo, expires_at=NOW)
    (store / ".lock").unlink()
    if lock_kind == "symlink":
        (tmp_path / "target").write_text("keep", encoding="utf-8")
        (store / ".lock").symlink_to(tmp_path / "target")
    else:
        (store / ".lock").mkdir()

    report = retained_sessions.sweep(base, clock=lambda: NOW + 10)

    assert store.exists() and report.removed == [] and len(report.left) == 1


def test_entries_that_are_not_real_directories_are_ignored(base: Path, repo: Path, tmp_path: Path) -> None:
    target = _write_store(base, repo, name="target", expires_at=NOW)
    elsewhere = tmp_path / "elsewhere"
    target.rename(elsewhere)
    sessions = base / RETAINED_SESSIONS_DIRNAME
    (sessions / "linked").symlink_to(elsewhere, target_is_directory=True)
    (sessions / "plain-file").write_text("x", encoding="utf-8")

    report = retained_sessions.sweep(base, clock=lambda: NOW + 10)

    assert report == retained_sessions.StoreSweepReport()
    assert (elsewhere / "session.json").exists() and (sessions / "plain-file").exists()


def test_a_symlinked_sessions_directory_or_base_is_never_swept(base: Path, repo: Path, tmp_path: Path) -> None:
    assert retained_sessions.sweep(base) == retained_sessions.StoreSweepReport()
    store = _write_store(base, repo, expires_at=NOW)
    real = tmp_path / "real-sessions"
    (base / RETAINED_SESSIONS_DIRNAME).rename(real)
    (base / RETAINED_SESSIONS_DIRNAME).symlink_to(real, target_is_directory=True)

    assert retained_sessions.sweep(base, clock=lambda: NOW + 10) == retained_sessions.StoreSweepReport()
    assert (real / store.name / "session.json").exists()

    (base / RETAINED_SESSIONS_DIRNAME).unlink()
    real.rename(base / RETAINED_SESSIONS_DIRNAME)
    real_base = tmp_path / "real-base"
    base.rename(real_base)
    base.symlink_to(real_base, target_is_directory=True)

    assert retained_sessions.sweep(base, clock=lambda: NOW + 10) == retained_sessions.StoreSweepReport()
    assert (real_base / RETAINED_SESSIONS_DIRNAME / store.name / "session.json").exists()


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _recording_logger(name: str) -> tuple[logging.Logger, _Records]:
    logger = logging.getLogger(name)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _Records()
    logger.addHandler(handler)
    return logger, handler


def test_keeping_a_session_also_sweeps_expired_ones(tmp_path: Path, base: Path, repo: Path) -> None:
    old = _write_store(base, repo, name="old", expires_at=NOW - 1)
    logger, records = _recording_logger("dobby-test-keep-ok")

    issue = retained_sessions.retain_and_sweep(
        _spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW, logger=logger
    )

    assert issue is None
    assert not os.path.lexists(old) and (_store(base) / "session.json").exists()
    assert not any(message.startswith(retained_sessions.RETENTION_ISSUE_PREFIX) for message in records.messages)


def test_a_session_that_could_not_be_kept_is_logged_and_returned(tmp_path: Path, base: Path, repo: Path) -> None:
    home = _runtime(tmp_path)
    os.mkfifo(home / "sessions" / "odd")
    logger, records = _recording_logger("dobby-test-keep-failed")

    issue = retained_sessions.retain_and_sweep(_spec(repo), SESSION, home, clock=lambda: NOW, logger=logger)

    assert issue is not None and issue in records.messages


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


def test_a_kept_session_needs_no_explaining(tmp_path: Path, repo: Path) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    assert retained_sessions.load_or_explain("run-1", repo, running=True, clock=lambda: NOW).session_id == SESSION


UNUSABLE_MESSAGE = (
    "Run run-1 cannot be continued: its kept session cannot be read: it is damaged, or another Dobby version wrote "
    "it. Start a new run."
)
MISSING_MESSAGE = (
    "Run run-1 cannot be continued: no kept session was found for it: its worker never started one, or the kept "
    "session has since been removed. Start a new run."
)
MISSING_CONVERSATION_MESSAGE = (
    "Run run-1 cannot be continued: no kept session was found for it: agy never reported a conversation or exited "
    "without finishing its turn, or the kept session has since been removed. Start a new run."
)


def test_a_store_dobby_cannot_use_reads_as_unreadable(base: Path, repo: Path) -> None:
    _finished(repo)
    _write_store(base, repo, format=2)
    assert _explained(repo) == UNUSABLE_MESSAGE


def test_a_retention_warning_says_why_before_the_store_does(base: Path, repo: Path) -> None:
    _finished(repo, warnings=[f"{retained_sessions.RETENTION_ISSUE_PREFIX}: no room."])
    kept = "Run run-1 cannot be continued: Dobby could not keep its session (see that run's warnings)."
    assert _explained(repo) == kept
    _write_store(base, repo, format=2)
    assert _explained(repo) == kept


def test_a_session_that_was_removed_is_not_blamed_on_the_worker(tmp_path: Path, repo: Path) -> None:
    """The run was kept and then removed; its records cannot say which, so neither does the message."""
    _finished(repo)
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path))
    assert retained_sessions.discard("run-1") is None
    assert _explained(repo) == MISSING_MESSAGE


@pytest.mark.parametrize("record", ["missing", "placeholder"])
def test_a_run_with_no_final_result_may_be_live_elsewhere_or_dead(repo: Path, record: str) -> None:
    from dobby_subagent_mcp.models import ResultArtifactState

    result_json = _finished(repo, result_state=ResultArtifactState.PLACEHOLDER)
    if record == "missing":
        result_json.unlink()
    # Not "still running": a server that died after this one started leaves
    # the same placeholder, and nothing in the run's records says which it is.
    assert _explained(repo) == (
        "Run run-1 has no final result yet: it is still running in another Dobby server, or that server died and "
        "left it unfinished, and a run that died cannot be continued. Check it with get_run; if it is running, "
        "wait for it with wait_run, then continue it."
    )


def test_a_live_run_is_running_whatever_its_records_say(repo: Path) -> None:
    _finished(repo)
    assert _explained(repo, running=True) == retained_sessions.running_message("run-1")
    assert _explained(repo, running=False) == MISSING_MESSAGE


def test_a_direct_review_is_no_multi_agent_review(repo: Path) -> None:
    from dobby_subagent_mcp.models import ReviewDetails

    _finished(repo, tool=ToolName.REVIEW, review_details=ReviewDetails())
    assert _explained(repo) == MISSING_MESSAGE


def test_an_unkept_run_reads_as_expired_from_exactly_a_ttl_after_it_ended(repo: Path) -> None:
    result_json = _finished(repo)
    os.utime(result_json, (NOW, NOW))
    expires = NOW + RETAINED_SESSION_TTL_SECONDS

    assert _explained(repo, clock=lambda: expires - 1) == MISSING_MESSAGE
    assert _explained(repo, clock=lambda: expires) == (
        f"Run run-1 cannot be continued: its session expired at {retained_sessions.utc_iso(expires)} "
        f"(sessions are kept {RETAINED_SESSION_TTL_SECONDS // 3600} hours)."
    )


@pytest.mark.parametrize("request_json", [{"request": "danger"}, {}, {"request": {"danger": "true"}}])
def test_only_a_real_danger_flag_reads_as_danger(repo: Path, request_json: dict) -> None:
    result_json = _finished(repo)
    write_json(result_json.parent / "request.json", request_json)
    assert _explained(repo) == MISSING_MESSAGE


def test_a_run_directory_that_is_not_one_reads_as_not_found(repo: Path, tmp_path: Path) -> None:
    runs = repo / ".dobby" / "runs"
    runs.mkdir(parents=True)
    (runs / "run-1").symlink_to(tmp_path, target_is_directory=True)
    assert _explained(repo) == retained_sessions.not_found_message("run-1")


# ------------------------------------------------------------------ follow-up identity


@pytest.mark.parametrize(("session_id", "valid"), [(SESSION, True), ("fake-thread", False), (SESSION.upper(), False)])
def test_a_follow_up_names_only_a_lowercase_session_uuid(session_id: str, valid: bool) -> None:
    from pydantic import ValidationError

    if valid:
        assert FollowUp(parent_task_id="p", session_id=session_id).session_id == session_id
    else:
        with pytest.raises(ValidationError):
            FollowUp(parent_task_id="p", session_id=session_id)


# ------------------------------------------------------------------ the shared lock's wait


def test_restore_waits_for_a_writer_then_copies(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    holder = os.open(_store(base) / ".lock", os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    pauses: list[float] = []

    def pause(seconds: float) -> None:
        pauses.append(seconds)
        os.close(holder)  # the writer lets go

    monkeypatch.setattr(retained_sessions, "_monotonic", lambda: 100.0)
    monkeypatch.setattr(retained_sessions, "_sleep", pause)
    home = tmp_path / "follow" / "codex-home"
    home.mkdir(parents=True)

    retained_sessions.restore("run-1", repo, home, clock=lambda: NOW)

    assert pauses == [retained_sessions._RESTORE_LOCK_INTERVAL_SECONDS]
    assert (home / ROLLOUT).exists()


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


def test_a_store_without_a_record_is_young_until_exactly_the_grace(base: Path, repo: Path) -> None:
    store = _write_store(base, repo)
    (store / "session.json").unlink()
    created = store.lstat().st_mtime

    early = retained_sessions.sweep(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS - 0.5)
    assert early.young == [store] and store.exists()
    due = retained_sessions.sweep(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS)
    assert due.removed == [store] and not os.path.lexists(store)


def test_a_lockless_store_is_reported_from_exactly_the_grace(base: Path, repo: Path) -> None:
    store = _write_store(base, repo)
    (store / ".lock").unlink()
    created = store.lstat().st_mtime

    early = retained_sessions.sweep(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS - 0.5)
    assert early.young == [store] and early.left == []
    due = retained_sessions.sweep(base, clock=lambda: created + ownership.LOCKLESS_GRACE_SECONDS)
    assert due.young == [] and len(due.left) == 1 and store.exists()


# ------------------------------------------------------------------ private trees


def _chain(root: Path, depth: int) -> Path:
    """``root/d1/d2/.../d<depth>/f``: a file ``depth`` directories below ``root``."""
    directory = root
    for level in range(1, depth + 1):
        directory = directory / f"d{level}"
    directory.mkdir(parents=True)
    (directory / "f").write_text("x", encoding="utf-8")
    return directory / "f"


@pytest.mark.parametrize(("depth", "allowed"), [(2, True), (3, False)])
def test_a_tree_nested_past_the_limit_is_neither_measured_nor_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int, allowed: bool
) -> None:
    from dobby_subagent_mcp import fsutil

    monkeypatch.setattr(fsutil, "_TREE_MAX_DEPTH", 2)
    # Measured from the entry itself (depth 0), copied from inside it (depth 0).
    _chain(tmp_path / "source" / "entry", depth - 1)
    (tmp_path / "copy").mkdir()
    source_fd = os.open(tmp_path / "source", os.O_RDONLY)
    dest_fd = os.open(tmp_path / "copy", os.O_RDONLY)
    try:
        if allowed:
            assert fsutil.private_tree_size(source_fd, "entry", max_bytes=100) == (1, 1)
            # The copy starts one level lower, so it reaches one level deeper:
            # a file ``depth`` directories below the copied directory, exactly at the limit.
            _chain(tmp_path / "copyable", depth)
            copyable_fd = os.open(tmp_path / "copyable", os.O_RDONLY)
            try:
                assert fsutil.copy_private_tree(copyable_fd, dest_fd, max_bytes=100) == 1
            finally:
                os.close(copyable_fd)
            assert (tmp_path / "copy" / "d1" / "d2" / "f").read_text(encoding="utf-8") == "x"
        else:
            with pytest.raises(fsutil.PrivateTreeError):
                fsutil.private_tree_size(source_fd, "entry", max_bytes=100)
            _chain(tmp_path / "deeper", 3)
            deeper_fd = os.open(tmp_path / "deeper", os.O_RDONLY)
            try:
                with pytest.raises(fsutil.PrivateTreeError):
                    fsutil.copy_private_tree(deeper_fd, dest_fd, max_bytes=100)
            finally:
                os.close(deeper_fd)
    finally:
        for fd in (source_fd, dest_fd):
            os.close(fd)


@pytest.mark.parametrize(("cap", "allowed"), [(10, True), (9, False)])
def test_a_copy_stops_past_its_size_cap(tmp_path: Path, cap: int, allowed: bool) -> None:
    from dobby_subagent_mcp import fsutil

    source = tmp_path / "source"
    (source / "a").mkdir(parents=True)
    (source / "a" / "one").write_bytes(b"12345")
    (source / "two").write_bytes(b"67890")
    (tmp_path / "copy").mkdir()
    source_fd = os.open(source, os.O_RDONLY)
    dest_fd = os.open(tmp_path / "copy", os.O_RDONLY)
    try:
        if allowed:
            assert fsutil.copy_private_tree(source_fd, dest_fd, max_bytes=cap) == 10
            assert _tree(tmp_path / "copy") == _tree(source)
        else:
            with pytest.raises(fsutil.PrivateTreeError):
                fsutil.copy_private_tree(source_fd, dest_fd, max_bytes=cap)
    finally:
        os.close(source_fd)
        os.close(dest_fd)


def test_a_copy_never_writes_through_a_linked_directory(tmp_path: Path) -> None:
    from dobby_subagent_mcp import fsutil

    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / "sub" / "file").write_text("x", encoding="utf-8")
    dest = tmp_path / "copy"
    (dest / "sub").mkdir(parents=True)
    target = tmp_path / "target"
    target.mkdir()
    source_fd = os.open(source, os.O_RDONLY)
    try:
        # A destination directory that is a link is refused, never written through.
        (dest / "sub").rmdir()
        (dest / "sub").symlink_to(target, target_is_directory=True)
        dest_fd = os.open(dest, os.O_RDONLY)
        try:
            with pytest.raises(OSError):
                fsutil.copy_private_tree(source_fd, dest_fd, max_bytes=100)
        finally:
            os.close(dest_fd)
        assert list(target.iterdir()) == []
    finally:
        os.close(source_fd)


# ------------------------------------------------------------------ an agy conversation


CONVERSATION = "5b1f8e0a-2c4d-4e6f-9a1b-3c5d7e9f1a2b"
DATABASE = f"{CONVERSATION}.db"
SQLITE = b"SQLite format 3\x00" + b"x" * 64
USAGE = TokenUsage(input_tokens=9, cached_input_tokens=4, output_tokens=2, reasoning_tokens=1)


def _gemini_runtime(tmp_path: Path, *, journals: tuple[str, ...] = ()) -> GeminiRuntime:
    """A finished agy run's private runtime: its conversation among the state agy keeps beside it."""
    root = tmp_path / "gemini-runtime"
    state = root / "home" / ".gemini" / "antigravity-cli"
    (state / "conversations").mkdir(parents=True)
    (state / "conversations" / DATABASE).write_bytes(SQLITE)
    for suffix in journals:
        (state / "conversations" / (DATABASE + suffix)).write_bytes(b"journal")
    (state / "brain" / CONVERSATION / "messages").mkdir(parents=True)
    (state / "brain" / CONVERSATION / "messages" / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    (state / "cache").mkdir()
    (state / "cache" / "state.bin").write_bytes(b"cache")
    (state / "presence").mkdir()
    (state / "presence" / f"{CONVERSATION}.lock").write_text("", encoding="utf-8")
    (state / "conversation_summaries.db").write_bytes(SQLITE)
    (root / "home" / ".gemini" / "config").mkdir()
    (root / "home" / ".gemini" / "config" / "mcp_config.json").write_text("{}", encoding="utf-8")
    (root / "home" / "Library").mkdir()
    (root / "home" / "Library" / "Keychains").symlink_to(tmp_path, target_is_directory=True)
    (root / "settings.json").write_text("{}", encoding="utf-8")
    (root / "scratch").mkdir()
    return GeminiRuntime(
        private_root=root,
        home=root / "home",
        workspace=root / "workspace",
        settings_path=root / "settings.json",
        output_schema_path=root / "output-schema.json",
        scratch_root=root / "scratch",
        user_home=tmp_path / "user-home",
        scratch_env={},
    )


def _gemini_spec(repo: Path, task_id: str = "run-1") -> ResolvedInvocation:
    return _spec(repo, task_id, provider=Provider.GEMINI)


def _worker() -> GeminiWorker:
    return GeminiWorker("agy", Path("schema.json"), Path("agents"))


def _keep_conversation(
    spec: ResolvedInvocation, runtime: GeminiRuntime, *, usage: TokenUsage | None = USAGE
) -> str | None:
    data = _worker().session_data(spec, runtime, CONVERSATION)
    return retained_sessions.retain(
        spec,
        CONVERSATION,
        data.source,
        entries=data.entries,
        prefix=data.prefix,
        required=data.required,
        usage=usage,
        clock=lambda: NOW,
    )


def test_a_conversation_is_kept_alone_where_a_follow_up_restores_it(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    runtime = _gemini_runtime(tmp_path)
    state = runtime.state_root

    assert _keep_conversation(_gemini_spec(repo), runtime) is None

    store = _gemini_store(base)
    # Only the one file, in the layout agy reads it from: brain, caches, presence, summaries and the keychain
    # link stay in the runtime, which Dobby removes whole.
    assert set(_tree(store)) == {".lock", "session.json", "data", "data/conversations", f"data/conversations/{DATABASE}"}
    assert (store / "data" / "conversations" / DATABASE).read_bytes() == SQLITE
    assert stat.S_IMODE((store / "data" / "conversations").lstat().st_mode) == 0o700
    assert not (state / "conversations" / DATABASE).exists()
    for left in ("brain", "cache/state.bin", f"presence/{CONVERSATION}.lock", "conversation_summaries.db"):
        assert (state / left).exists(), left
    assert (runtime.home / ".gemini" / "config" / "mcp_config.json").exists()
    assert (runtime.home / "Library" / "Keychains").is_symlink()
    assert json.loads((store / "session.json").read_text(encoding="utf-8")) == {
        "format": 1, "task_id": "run-1", "provider": "gemini", "tool": "plan", "model": "gpt-x",
        "reasoning_effort": "low", "session_id": CONVERSATION, "repo_root": str(repo), "extra_roots": [],
        "agents": [], "created_at": NOW, "expires_at": NOW + RETAINED_SESSION_TTL_SECONDS,
        "usage": {"input_tokens": 9, "cached_input_tokens": 4, "output_tokens": 2, "reasoning_tokens": 1},
        "workspace_task_id": "run-1",
    }


def test_a_follow_ups_conversation_keeps_the_workspace_of_the_run_that_started_it(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    follow_up = _gemini_spec(repo, "run-3").model_copy(
        update={"follow_up": FollowUp(parent_task_id="run-2", session_id=CONVERSATION, workspace_task_id="run-1")}
    )

    assert _keep_conversation(follow_up, _gemini_runtime(tmp_path)) is None

    assert retained_sessions.load("run-3", repo, clock=lambda: NOW).workspace_task_id == "run-1"


def test_a_codex_record_never_names_a_workspace(tmp_path: Path, base: Path, repo: Path) -> None:
    """An older server that reads a Codex store rejects a field it does not know."""
    follow_up = _spec(repo).model_copy(
        update={"follow_up": FollowUp(parent_task_id="run-0", session_id=SESSION, workspace_task_id="run-0")}
    )
    retained_sessions.retain(follow_up, SESSION, _runtime(tmp_path), clock=lambda: NOW)
    assert "workspace_task_id" not in json.loads((_store(base) / "session.json").read_text(encoding="utf-8"))


def test_a_codex_record_never_gains_a_usage_field(tmp_path: Path, base: Path, repo: Path) -> None:
    """An older server that reads a Codex store rejects a field it does not know."""
    retained_sessions.retain(_spec(repo), SESSION, _runtime(tmp_path), clock=lambda: NOW)
    assert "usage" not in json.loads((_store(base) / "session.json").read_text(encoding="utf-8"))


def test_a_conversation_whose_run_reported_no_usage_keeps_a_record_without_one(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    assert _keep_conversation(_gemini_spec(repo), _gemini_runtime(tmp_path), usage=None) is None
    assert "usage" not in json.loads((_gemini_store(base) / "session.json").read_text(encoding="utf-8"))
    assert retained_sessions.load("run-1", repo, clock=lambda: NOW).usage is None


@pytest.mark.parametrize("journals", [(), ("-wal",), ("-journal",), ("-wal", "-journal")])
def test_a_journal_a_run_left_goes_with_its_database(
    tmp_path: Path, base: Path, repo: Path, journals: tuple[str, ...]
) -> None:
    runtime = _gemini_runtime(tmp_path, journals=journals)

    assert _keep_conversation(_gemini_spec(repo), runtime) is None

    kept = sorted(path.name for path in (_gemini_store(base) / "data" / "conversations").iterdir())
    assert kept == sorted([DATABASE, *(DATABASE + suffix for suffix in journals)])
    # A shared-memory index is rebuilt by SQLite, so is never kept.
    assert not any(name.endswith("-shm") for name in kept)


def test_a_conversation_without_its_database_is_a_warning_not_nothing_to_keep(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    runtime = _gemini_runtime(tmp_path)
    (runtime.state_root / "conversations" / DATABASE).unlink()
    (runtime.state_root / "conversations" / (DATABASE + "-wal")).write_bytes(b"journal")

    issue = _keep_conversation(_gemini_spec(repo), runtime)

    assert issue == (
        f"{retained_sessions.RETENTION_ISSUE_PREFIX}: {DATABASE} is missing from "
        f"{runtime.state_root / 'conversations'}."
    )
    assert not os.path.lexists(_gemini_store(base))
    # Nothing moved.
    assert (runtime.state_root / "conversations" / (DATABASE + "-wal")).exists()


@pytest.mark.parametrize("planted", ["linked database", "linked conversations", "fifo database"])
def test_a_conversation_that_is_not_a_plain_file_is_not_kept(
    tmp_path: Path, base: Path, repo: Path, planted: str
) -> None:
    runtime = _gemini_runtime(tmp_path)
    conversations = runtime.state_root / "conversations"
    if planted == "linked database":
        (conversations / DATABASE).unlink()
        (conversations / DATABASE).symlink_to(runtime.state_root / "conversation_summaries.db")
    elif planted == "fifo database":
        (conversations / DATABASE).unlink()
        os.mkfifo(conversations / DATABASE)
    else:
        moved = runtime.state_root / "real-conversations"
        conversations.rename(moved)
        conversations.symlink_to(moved, target_is_directory=True)

    issue = _keep_conversation(_gemini_spec(repo), runtime)

    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
    assert not os.path.lexists(_gemini_store(base))


def test_a_conversation_over_the_size_cap_is_not_kept(
    tmp_path: Path, base: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _gemini_runtime(tmp_path)

    monkeypatch.setattr(retained_sessions, "RETAINED_SESSION_MAX_BYTES", len(SQLITE) - 1)
    issue = _keep_conversation(_gemini_spec(repo), runtime)
    assert issue is not None and issue.startswith(retained_sessions.RETENTION_ISSUE_PREFIX)
    assert not os.path.lexists(_gemini_store(base))

    monkeypatch.setattr(retained_sessions, "RETAINED_SESSION_MAX_BYTES", len(SQLITE))
    assert _keep_conversation(_gemini_spec(repo), runtime) is None


def test_restore_puts_the_conversation_where_agy_reads_it_and_never_changes_the_store(
    tmp_path: Path, base: Path, repo: Path
) -> None:
    assert _keep_conversation(_gemini_spec(repo), _gemini_runtime(tmp_path)) is None
    kept = _tree(_gemini_store(base))
    follow_up = _gemini_runtime(tmp_path / "follow-up")
    (follow_up.state_root / "conversations" / DATABASE).unlink()

    record = retained_sessions.restore("run-1", repo, follow_up.state_root, clock=lambda: NOW)

    assert (record.provider, record.session_id, record.usage) == (Provider.GEMINI, CONVERSATION, USAGE)
    restored = follow_up.state_root / "conversations" / DATABASE
    assert restored.read_bytes() == SQLITE and stat.S_IMODE(restored.lstat().st_mode) == 0o600
    # What agy writes into its own copy, as resuming does, is no change to the store.
    restored.write_bytes(SQLITE + b"a later turn")
    assert _tree(_gemini_store(base)) == kept


def test_follow_ups_of_one_conversation_each_get_their_own_copy(tmp_path: Path, base: Path, repo: Path) -> None:
    assert _keep_conversation(_gemini_spec(repo), _gemini_runtime(tmp_path)) is None
    copies = []
    for name in ("first", "second"):
        follow_up = tmp_path / name
        (follow_up / "antigravity-cli").mkdir(parents=True)
        retained_sessions.restore("run-1", repo, follow_up / "antigravity-cli", clock=lambda: NOW)
        copies.append(follow_up / "antigravity-cli" / "conversations" / DATABASE)

    copies[0].write_bytes(b"the first follow-up's turn")

    assert copies[1].read_bytes() == SQLITE
    assert (_gemini_store(base) / "data" / "conversations" / DATABASE).read_bytes() == SQLITE


def test_a_gemini_store_is_swept_like_any_other_once_it_expires(tmp_path: Path, base: Path, repo: Path) -> None:
    assert _keep_conversation(_gemini_spec(repo), _gemini_runtime(tmp_path)) is None
    expires = NOW + RETAINED_SESSION_TTL_SECONDS

    assert retained_sessions.sweep(base, clock=lambda: expires - 1).removed == []
    assert retained_sessions.sweep(base, clock=lambda: expires).removed == [_gemini_store(base)]


def test_a_session_data_layout_names_the_database_and_the_journals_agy_may_leave(tmp_path: Path, repo: Path) -> None:
    runtime = _gemini_runtime(tmp_path)

    data = _worker().session_data(_gemini_spec(repo), runtime, CONVERSATION)

    assert data.root == runtime.state_root and data.prefix == ("conversations",)
    assert data.source == runtime.state_root / "conversations"
    assert data.entries == (DATABASE, DATABASE + "-wal", DATABASE + "-journal")
    assert data.required == (DATABASE,)
    assert runtime.conversation_database(CONVERSATION) == data.source / DATABASE


def test_the_codex_layout_is_its_home_with_no_prefix_and_nothing_required(tmp_path: Path, repo: Path) -> None:
    from dobby_subagent_mcp.backends.codex.worker import CodexWorker

    home = _runtime(tmp_path)
    runtime = type("Runtime", (), {"codex_home": home})()

    data = CodexWorker("codex", Path("agents")).session_data(_spec(repo), runtime, SESSION)

    assert (data.root, data.source, data.prefix, data.required) == (home, home, (), ())
    assert data.entries == retained_sessions.CODEX_SESSION_ENTRIES
    CodexWorker("codex", Path("agents")).check_restored_session(_spec(repo), runtime, SESSION)


# ------------------------------------------------------------------ explaining a Gemini run that was not kept


def test_a_gemini_run_is_explained_by_what_it_lacks_not_by_a_codex_session(repo: Path) -> None:
    _finished(repo, provider=Provider.GEMINI)
    assert _explained(repo) == MISSING_CONVERSATION_MESSAGE


@pytest.mark.parametrize("stop_reason", [StopReason.TIMEOUT, StopReason.STALL])
def test_a_gemini_run_that_dobby_stopped_is_explained_as_such_and_a_codex_one_is_not(
    repo: Path, stop_reason: StopReason
) -> None:
    _finished(repo, provider=Provider.GEMINI, stop_reason=stop_reason)
    assert _explained(repo) == (
        "Run run-1 cannot be continued: it ended on a timeout, and Dobby cannot tell that agy left its "
        "conversation whole. Start a new run."
    )
    _finished(repo, "run-2", stop_reason=stop_reason)
    assert _explained(repo, "run-2") == MISSING_MESSAGE.replace("run-1", "run-2")


def test_an_unkept_gemini_run_reads_as_expired_from_exactly_a_ttl_after_it_ended(repo: Path) -> None:
    result_json = _finished(repo, provider=Provider.GEMINI)
    os.utime(result_json, (NOW, NOW))
    expires = NOW + RETAINED_SESSION_TTL_SECONDS

    assert _explained(repo, clock=lambda: expires - 1) == MISSING_CONVERSATION_MESSAGE
    assert _explained(repo, clock=lambda: expires) == (
        f"Run run-1 cannot be continued: its session expired at {retained_sessions.utc_iso(expires)} "
        f"(sessions are kept {RETAINED_SESSION_TTL_SECONDS // 3600} hours)."
    )


def test_a_gemini_store_that_loads_needs_no_explaining(tmp_path: Path, repo: Path) -> None:
    assert _keep_conversation(_gemini_spec(repo), _gemini_runtime(tmp_path)) is None
    record = retained_sessions.load_or_explain("run-1", repo, running=False, clock=lambda: NOW)
    assert (record.provider, record.session_id) == (Provider.GEMINI, CONVERSATION)
