"""``repo_root="no-repo"``: read-only runs on files that are in no repository.

In process, a real server, runner and background manager drive the fake workers
(``fixtures/stop_fake_worker.py``) against a plain folder of notes; the last
section drives the real stdio server. HOME, CODEX_HOME and the private runtime
base stay in pytest's temporary tree, and every worker group a test starts is
killed afterwards. The notes folder is no git repository by construction; a
mutation run can put pytest's tree inside a real worktree, which a no-repo run
never looks for.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import signal
import stat
import sys
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from conftest import call_unless_blocked
from dobby_subagent_mcp import no_repo_runs, ownership
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.backends.base import RunExit, WorkerOutcome
from dobby_subagent_mcp.backends.codex import runtime as codex_runtime
from dobby_subagent_mcp.backends.codex.command import build_codex_command
from dobby_subagent_mcp.backends.codex.worker import CodexWorker
from dobby_subagent_mcp.backends.gemini import worker as gemini_worker_module
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.finalize import blocked_response, finalize_run
from dobby_subagent_mcp.models import (
    NO_REPO_RECORD_TTL_SECONDS,
    NO_REPO_RUNS_DIRNAME,
    NO_REPO_SESSIONS_DIRNAME,
    RETAINED_SESSIONS_DIRNAME,
    AsyncRunState,
    Completeness,
    InvocationRequest,
    Provider,
    RepoSnapshot,
    ResultArtifactState,
    ReviewAgent,
    StopReason,
    ToolName,
    WorkerResult,
)
from dobby_subagent_mcp.runner import DobbyRunner
from stop_harness import (
    MODELS,
    DobbyServer,
    init_repo,
    kill_group_quietly,
    make_fake_bins,
    make_fake_codex_home,
    wait_for,
    worker_state,
)

SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
CONVERSATION = "5b1f8e0a-2c4d-4e6f-9a1b-3c5d7e9f1a2b"
GEMINI_ONLY_ON_MACOS = pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
PROVIDERS = [Provider.CODEX.value, pytest.param(Provider.GEMINI.value, marks=GEMINI_ONLY_ON_MACOS)]


def _notes(folder: Path) -> Path:
    """A folder of planning notes that is no git repository."""
    (folder / "plans").mkdir(parents=True)
    (folder / "plan.md").write_text("# Plan\nShip it.\n", encoding="utf-8")
    (folder / "risks.md").write_text("# Risks\nNone listed.\n", encoding="utf-8")
    (folder / "plans" / "q1.md").write_text("q1\n", encoding="utf-8")
    (folder / ".hidden").write_text("h\n", encoding="utf-8")
    return folder.resolve()


def _snapshot(folder: Path) -> dict[str, tuple[int, str]]:
    """Every entry below ``folder``, hidden ones included: its mode, and its content's hash."""
    found: dict[str, tuple[int, str]] = {}
    for path in sorted([folder, *folder.rglob("*")]):
        metadata = os.lstat(path)
        content = hashlib.sha256(path.read_bytes()).hexdigest() if stat.S_ISREG(metadata.st_mode) else ""
        found[str(path.relative_to(folder))] = (metadata.st_mode, content)
    return found


def _base() -> Path:
    return paths_module.private_runtime_base()


def _records() -> Path:
    return _base() / NO_REPO_RUNS_DIRNAME


def _record_names() -> list[str]:
    return sorted(path.name for path in _records().iterdir()) if _records().is_dir() else []


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _refusal(name: str, message: str) -> str:
    return f"Error executing tool {name}: {message}"


@dataclass
class World:
    notes: Path
    repo: Path
    tools: dict
    runner: DobbyRunner
    background: object
    groups: list[int] = field(default_factory=list)

    async def call(self, name: str, arguments: dict):  # type: ignore[no-untyped-def]
        return await self.tools[name].run(arguments, Context())

    async def start(self, repo_root: str = "no-repo", provider: str = "codex", **arguments: object):  # type: ignore[no-untyped-def]
        model = "gemini-test" if provider == "gemini" else "test-model"
        return await self.call(
            "start_run",
            {"repo_root": repo_root, "provider": provider, "model": model, "tool": "plan", "prompt": "p", **arguments},
        )

    def run_dir(self, task_id: str, repo_root: str = "no-repo") -> Path:
        return _records() / task_id if repo_root == "no-repo" else Path(repo_root) / ".dobby" / "runs" / task_id

    async def finish(self, task_id: str, repo_root: str = "no-repo"):  # type: ignore[no-untyped-def]
        lookup = await self.call("wait_run", {"repo_root": repo_root, "task_id": task_id, "timeout_seconds": 120})
        state = worker_state(self.run_dir(task_id, repo_root))
        if state is not None:
            self.groups.append(state["pgid"])
        assert lookup.state == AsyncRunState.FINISHED, lookup
        return lookup

    async def started(self, task_id: str, repo_root: str = "no-repo") -> dict:
        """The fake worker's state, once it has started."""
        for _ in range(3000):
            state = worker_state(self.run_dir(task_id, repo_root))
            if state is not None:
                self.groups.append(state["pgid"])
                return state
            await asyncio.sleep(0.02)
        raise AssertionError(f"the worker of {task_id} never started")

    async def parent(self, **arguments: object) -> str:
        """A finished no-repo run whose session was kept; its task id."""
        handle = await self.start(**arguments)
        lookup = await self.finish(handle.task_id)
        assert lookup.status.value == "success", lookup.result
        return handle.task_id

    async def follow(self, task_id: str, repo_root: str = "no-repo", **arguments: object):  # type: ignore[no-untyped-def]
        return await self.call(
            "continue_run", {"repo_root": repo_root, "task_id": task_id, "prompt": "and then", **arguments}
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bins = make_fake_bins(tmp_path / "bin")
    home = tmp_path / "user-home"
    (home / "Library" / "Keychains").mkdir(parents=True)
    (home / ".gemini" / "config").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_BINARY", str(bins["codex"]))
    monkeypatch.setenv("AGY_BINARY", str(bins["agy"]))
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", "0")
    monkeypatch.setenv("FAKE_SESSION_ID", SESSION)
    monkeypatch.setenv("FAKE_CONVERSATION_ID", CONVERSATION)
    # These flows also run on Linux CI; the platform check has its own tests.
    monkeypatch.setattr(gemini_worker_module, "ensure_gemini_platform", lambda: None)
    server, runner, background = server_module._build_server(advertise_catalog=False)
    created = World(
        _notes(tmp_path / "notes"),
        init_repo(tmp_path / "repo"),
        {tool.name: tool for tool in server._tool_manager.list_tools()},
        runner,
        background,
    )
    yield created
    for pgid in created.groups:
        kill_group_quietly(pgid)


def _request(**fields: object) -> InvocationRequest:
    return InvocationRequest(prompt="p", repo_root="no-repo", provider="codex", model="test-model", **fields)


def _nothing_created() -> None:
    assert not os.path.lexists(_records())
    base = _base()
    assert not base.exists() or [path.name for path in base.iterdir() if not path.name.startswith(".")] == []


# ------------------------------------------------------------------ choosing it


@pytest.mark.parametrize("value", ["no-repo", " no-repo "])
def test_only_the_exact_word_is_accepted_in_place_of_a_path(value: str) -> None:
    assert server_module._validate_repo_root_param(value) == "no-repo"


@pytest.mark.parametrize("value", ["No-Repo", "NO-REPO", "no_repo", "noRepo", "./no-repo", "no-repo/", "norepo"])
def test_any_other_spelling_is_a_relative_path_and_refused(value: str) -> None:
    with pytest.raises(ValueError, match='repo_root must be an absolute path \\(or "no-repo"\\)'):
        server_module._validate_repo_root_param(value)


def test_a_lookup_takes_the_word_itself_and_anything_else_as_a_repository(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")

    assert paths_module.resolve_caller_root("no-repo") == "no-repo"
    assert paths_module.resolve_caller_root(str(repo)) == repo.resolve()
    with pytest.raises(paths_module.PathResolutionError, match="repo_root must be an absolute path"):
        paths_module.resolve_caller_root("No-Repo")


@pytest.mark.asyncio
async def test_a_misspelling_is_refused_at_the_tool_boundary(world: World) -> None:
    with pytest.raises(ToolError, match="repo_root must be an absolute path"):
        await world.call("plan", {"repo_root": "No-Repo", "provider": "codex", "model": "test-model", "prompt": "p"})
    _nothing_created()


# ------------------------------------------------------------------ what it refuses


@pytest.mark.parametrize(
    ("tool", "extra"),
    [
        ("build", {}),
        ("validate", {}),
        ("reverse_engineer", {}),
        ("build", {"danger": True}),
        ("reverse_engineer", {"danger": True}),
        ("build", {"isolation": "worktree"}),
        ("build", {"isolation": "worktree", "start_point": "main"}),
    ],
)
@pytest.mark.asyncio
async def test_a_mutating_tool_is_refused_before_anything_is_created(world: World, tool: str, extra: dict) -> None:
    message = (
        'repo_root="no-repo" runs only plan, research, brainstorm and review, which are read-only; '
        f"{tool} needs a git repository."
    )

    with pytest.raises(ToolError) as refused:
        await world.start(tool=tool, **extra)
    with pytest.raises(ToolError) as direct:
        await world.call(
            tool, {"repo_root": "no-repo", "provider": "codex", "model": "test-model", "prompt": "p", **extra}
        )

    assert str(refused.value) == _refusal("start_run", message)
    assert str(direct.value) == _refusal(tool, message)
    _nothing_created()


@pytest.mark.parametrize(
    ("tool", "extra", "message"),
    [
        ("plan", {"danger": True}, "danger is only supported for build and reverse_engineer, not plan"),
        ("research", {"isolation": "worktree"}, "isolation is only supported for build, not research"),
        ("brainstorm", {"start_point": "main"}, "start_point is only used with isolation=worktree"),
        (
            "review",
            {"base": "HEAD"},
            'base needs git history, and repo_root="no-repo" has none; omit it and name what to review in files or '
            "extra_roots.",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_read_only_tool_is_refused_what_needs_a_repository(
    world: World, tool: str, extra: dict, message: str
) -> None:
    with pytest.raises(ToolError) as refused:
        await world.start(tool=tool, **extra)

    assert str(refused.value) == _refusal("start_run", message)
    _nothing_created()


def _named(world: World, tmp_path: Path, kind: str) -> str:
    notes = world.notes
    if kind == "relative":
        return "notes/plan.md"
    if kind == "missing":
        return str(notes / "gone.md")
    if kind == "through-missing":
        # Read lexically this would name plan.md; the file system finds nothing there.
        return str(notes) + "/gone/../plan.md"
    if kind == "directory":
        return str(notes / "plans")
    if kind == "file":
        return str(notes / "plan.md")
    if kind == "nul":
        return str(notes / "pl\0an.md")
    if kind == "loop":
        (tmp_path / "a").symlink_to(tmp_path / "b")
        (tmp_path / "b").symlink_to(tmp_path / "a")
        return str(tmp_path / "a")
    base = _base()
    (base / ".sessions").mkdir(parents=True)
    (base / ".sessions" / "x").write_text("x", encoding="utf-8")
    if kind == "base":
        return str(base)
    if kind == "above-base":
        return str(base.parent)
    if kind == "inside-base":
        return str(base / ".sessions" / "x")
    (tmp_path / "into-base").symlink_to(base / ".sessions" / "x")
    return str(tmp_path / "into-base")


@pytest.mark.parametrize(
    ("parameter", "kind", "message"),
    [
        ("files", "relative", 'files and extra_roots must be absolute with repo_root="no-repo": notes/plan.md'),
        ("extra_roots", "relative", 'files and extra_roots must be absolute with repo_root="no-repo"'),
        ("files", "missing", "files path does not exist: "),
        ("files", "through-missing", "files path does not exist: "),
        ("extra_roots", "missing", "extra_roots path does not exist: "),
        ("files", "directory", "files names a directory: "),
        ("extra_roots", "file", "Extra root is not a directory: "),
        ("files", "nul", "files path cannot be used: "),
        ("files", "loop", "files path cannot be used: "),
        ("extra_roots", "base", "holds, or lies inside, "),
        ("extra_roots", "above-base", "holds, or lies inside, "),
        ("files", "inside-base", "holds, or lies inside, "),
        ("files", "link-into-base", "holds, or lies inside, "),
    ],
)
@pytest.mark.asyncio
async def test_a_path_that_cannot_be_named_is_refused_before_anything_is_created(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parameter: str, kind: str, message: str
) -> None:
    # A relative path is never resolved against the server's directory.
    monkeypatch.chdir(tmp_path)
    item = _named(world, tmp_path, kind)

    with pytest.raises(ToolError) as refused:
        await world.start(**{parameter: [item]})

    assert message in str(refused.value), str(refused.value)
    assert not os.path.lexists(_records())


def test_a_named_fifo_is_refused_without_being_opened(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)

    outcome = call_unless_blocked(lambda: no_repo_runs.resolve_named_paths([str(fifo)], []), fifo)

    assert isinstance(outcome, paths_module.PathResolutionError)
    assert str(outcome) == f"files must name regular files: {fifo.resolve()}"


def test_named_paths_are_resolved_and_listed_once_in_the_order_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = _notes(tmp_path / "notes")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "linked").symlink_to(notes)

    files, roots = no_repo_runs.resolve_named_paths(
        ["~/notes/risks.md", str(tmp_path / "linked" / "plan.md"), str(notes / "risks.md")],
        [str(tmp_path / "linked" / "plans"), "~/notes/plans", "~/notes"],
    )

    assert files == [notes / "risks.md", notes / "plan.md"]
    assert roots == [notes / "plans", notes]


@pytest.mark.parametrize("parameter", ["files", "extra_roots"])
@pytest.mark.parametrize("name", ["draft (1)", "line\nbreak", "closing)"])
@pytest.mark.asyncio
async def test_a_path_agy_cannot_express_is_refused_for_gemini_alone(
    world: World, parameter: str, name: str
) -> None:
    target = world.notes / name
    if parameter == "files":
        target.write_text("x\n", encoding="utf-8")
    else:
        target.mkdir()

    with pytest.raises(ToolError) as refused:
        await world.start(provider="gemini", **{parameter: [str(target)]})

    assert "agy permission rules cannot express a path with parentheses or a newline" in str(refused.value)
    _nothing_created()
    spec = world.runner.prepare(ToolName.PLAN, _request(**{parameter: [str(target)]}))
    assert getattr(spec.request, parameter) == [str(target)]


@pytest.mark.parametrize("named", ["file", "folder", "temp-itself", "link-into-temp"])
@pytest.mark.asyncio
async def test_a_path_in_system_temp_is_refused_for_gemini_alone(world: World, tmp_path: Path, named: str) -> None:
    """One file there would open the whole temp directory to agy, which every Gemini run denies."""
    temp = Path(tempfile.gettempdir()).resolve()
    (temp / "dropped").mkdir()
    (temp / "dropped" / "plan.md").write_text("x\n", encoding="utf-8")
    parameter, target = "files", temp / "dropped" / "plan.md"
    if named == "folder":
        parameter, target = "extra_roots", temp / "dropped"
    elif named == "temp-itself":
        parameter, target = "extra_roots", temp
    elif named == "link-into-temp":
        (tmp_path / "into-temp").symlink_to(target)
    given = tmp_path / "into-temp" if named == "link-into-temp" else target

    with pytest.raises(ToolError) as refused:
        await world.start(provider="gemini", **{parameter: [str(given)]})

    assert str(refused.value) == _refusal(
        "start_run",
        f"A Gemini no-repo run cannot read {target}: it is in a system temp directory, and granting it would open "
        "that whole directory to the run. Copy it elsewhere, or use provider codex.",
    )
    _nothing_created()
    spec = world.runner.prepare(ToolName.PLAN, _request(**{parameter: [str(given)]}))
    assert getattr(spec.request, parameter) == [str(target)]


def _writable(world: World, tool: ToolName, provider: str, extra_root: Path, **fields: object):  # type: ignore[no-untyped-def]
    model = "gemini-test" if provider == "gemini" else "test-model"
    return world.runner.prepare(
        tool,
        InvocationRequest(
            prompt="p", repo_root=str(world.repo), provider=provider, model=model,
            extra_roots=[str(extra_root)], **fields,
        ),
    )


def _near_base(where: str) -> Path:
    base = _base()
    (base / NO_REPO_RUNS_DIRNAME).mkdir(parents=True, exist_ok=True)
    (base.parent / "beside").mkdir(exist_ok=True)
    return {
        "above": base.parent,
        "base": base,
        "inside": base / NO_REPO_RUNS_DIRNAME,
        "beside": base.parent / "beside",
    }[where]


@pytest.mark.parametrize("where", ["above", "base", "inside"])
@pytest.mark.parametrize("tool", [ToolName.BUILD, ToolName.VALIDATE, ToolName.REVERSE_ENGINEER])
@pytest.mark.parametrize("provider", ["codex", "gemini"])
def test_no_writable_extra_root_may_reach_what_dobby_keeps(
    world: World, provider: str, tool: ToolName, where: str
) -> None:
    """A worker there could rewrite the result get_run(repo_root="no-repo") returns, or a kept session."""
    root = _near_base(where)

    with pytest.raises(paths_module.PathResolutionError) as refused:
        _writable(world, tool, provider, root)

    assert str(refused.value) == (
        f"Extra root {root.resolve()} holds, or lies inside, {_base().resolve()}, where Dobby keeps its private "
        "runtimes, kept sessions and run records, which a worker could then rewrite; name a narrower directory."
    )
    assert not os.path.lexists(world.repo / ".dobby")


@pytest.mark.parametrize("provider", ["codex", "gemini"])
def test_a_writable_extra_root_beside_what_dobby_keeps_is_granted(world: World, provider: str) -> None:
    root = _near_base("beside")

    assert root.resolve() in _writable(world, ToolName.BUILD, provider, root).writable_roots


@pytest.mark.parametrize(
    ("tool", "fields"),
    [(ToolName.PLAN, {}), (ToolName.REVIEW, {}), (ToolName.BUILD, {"danger": True})],
)
def test_only_a_sandboxed_writable_root_is_refused_for_reaching_what_dobby_keeps(
    world: World, tool: ToolName, fields: dict
) -> None:
    """A read-only root is never written, and danger=true writes anywhere whatever the roots are."""
    root = _near_base("above")

    spec = _writable(world, tool, "codex", root, **fields)

    assert spec.request.extra_roots == [str(root)]


# ------------------------------------------------------------------ what a run is


@pytest.mark.parametrize("tool", [ToolName.PLAN, ToolName.RESEARCH, ToolName.BRAINSTORM, ToolName.REVIEW])
@pytest.mark.parametrize("named", ["files", "roots", "nothing"])
def test_a_no_repo_run_works_in_a_private_directory_and_is_granted_nothing_writable(
    world: World, tool: ToolName, named: str
) -> None:
    files = [str(world.notes / "plan.md")] if named == "files" else []
    roots = [str(world.notes / "plans")] if named == "roots" else []

    spec = world.runner.prepare(tool, _request(files=files, extra_roots=roots))

    task_id = spec.artifacts.run_dir.name
    assert spec.no_repo and spec.caller_root == "no-repo"
    assert spec.repo_root == _base() / task_id / "workspace"
    assert (spec.sandbox_roots, spec.writable_roots) == ([], [])
    assert spec.advisory_read_only_roots == [Path(root) for root in roots]
    assert spec.named_files == [Path(item) for item in files]
    assert spec.artifacts.run_dir == _records() / task_id
    # Nothing is made in the named folder, and nothing before the run in its runtime.
    assert not os.path.lexists(spec.repo_root.parent)


def test_request_json_records_the_resolved_paths(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "linked").symlink_to(world.notes)
    monkeypatch.setenv("HOME", str(tmp_path))
    spec = world.runner.prepare(
        ToolName.PLAN, _request(files=["~/linked/plan.md"], extra_roots=[str(tmp_path / "linked" / "plans")])
    )

    world.runner._persist_request(spec)

    request = _json(spec.artifacts.request_json)["request"]
    assert request["files"] == [str(world.notes / "plan.md")]
    assert request["extra_roots"] == [str(world.notes / "plans")]
    assert spec.request.files == request["files"]


def test_a_repository_run_names_no_files_as_grants(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    spec = server_module.create_runner().prepare(
        ToolName.PLAN,
        InvocationRequest(prompt="p", repo_root=str(repo), provider="codex", model="m", files=["README.md"]),
    )

    assert not spec.no_repo and spec.named_files == []
    assert spec.caller_root == repo.resolve()
    assert spec.request.files == ["README.md"]


def test_a_run_record_is_a_new_private_directory(world: World) -> None:
    old_umask = os.umask(0o000)
    try:
        _records().parent.mkdir(parents=True, exist_ok=True)
        _records().mkdir(mode=0o755)
        os.chmod(_records(), 0o755)
        spec = world.runner.prepare(ToolName.PLAN, _request())
    finally:
        os.umask(old_umask)

    for directory in (_records(), spec.artifacts.run_dir):
        assert stat.S_IMODE(os.lstat(directory).st_mode) == 0o700, directory
    metadata = os.lstat(spec.artifacts.run_dir)
    assert spec.artifacts.run_dir_identity == (metadata.st_dev, metadata.st_ino)
    # Nothing but run directories in the records tree, and nothing but artifacts in one: no lock, no owner file.
    assert _record_names() == [spec.artifacts.run_dir.name]
    assert list(spec.artifacts.run_dir.iterdir()) == []


def test_no_record_is_created_when_the_private_base_is_inside_temp(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths_module, "is_inside_temp", lambda path: True)

    with pytest.raises(paths_module.PathResolutionError, match="is inside a system temp directory"):
        world.runner.prepare(ToolName.PLAN, _request())

    assert not os.path.lexists(_base())


@pytest.mark.parametrize("planted", ["records-link", "records-file", "base-link"])
def test_a_record_is_never_created_through_a_link(world: World, tmp_path: Path, planted: str) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _base().parent.mkdir(parents=True, exist_ok=True)
    if planted == "base-link":
        _base().symlink_to(elsewhere)
    else:
        _base().mkdir()
        if planted == "records-link":
            _records().symlink_to(elsewhere)
        else:
            _records().write_text("x", encoding="utf-8")

    with pytest.raises(paths_module.PathResolutionError, match="Could not create the run record"):
        world.runner.prepare(ToolName.PLAN, _request())

    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("configured", [True, False])
def test_a_codex_run_offers_only_what_the_users_own_config_starts(
    world: World, tmp_path: Path, configured: bool
) -> None:
    config = tmp_path / "codex-home" / "config.toml"
    config.write_text('[mcp_servers.fetchaller]\ncommand = "fetchaller"\n' if configured else "", encoding="utf-8")

    spec = world.runner.prepare(ToolName.RESEARCH, _request())

    assert spec.fetchaller_available is configured


@pytest.mark.asyncio
async def test_a_codex_run_reads_the_notes_from_an_empty_private_directory_and_changes_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(*_args: object, **_kwargs: object) -> RepoSnapshot:
        raise AssertionError("a no-repo run has no repository to snapshot")

    monkeypatch.setattr(runner_module, "_capture_repo_snapshot_with_deadline", never)
    before = _snapshot(world.notes)

    response = await world.call(
        "plan",
        {
            "repo_root": "no-repo",
            "provider": "codex",
            "model": "test-model",
            "prompt": "an independent, skeptical review of these plans",
            "files": [str(world.notes / "plan.md")],
            "extra_roots": [str(world.notes / "plans")],
        },
    )

    task_id = response.task_id
    assert response.status.value == "success", response.warnings
    assert response.repo_root == "no-repo"
    assert (response.files_changed, response.file_diffs, response.sandbox_violations) == ([], [], [])
    assert response.warnings == []
    run_dir = _records() / task_id
    assert response.artifact_paths["run_dir"] == str(run_dir)
    state = worker_state(run_dir)
    workdir = _base() / task_id / "workspace"
    assert state["cwd"] == os.path.realpath(workdir)
    assert state["cwd_entries"] == []
    argv = state["argv"]
    flag = argv.index("-C")
    assert argv[flag + 1 : flag + 3] == [str(workdir), "--skip-git-repo-check"]
    assert argv[argv.index("-s") + 1] == "read-only"
    assert "--ignore-rules" in argv and "features.hooks=false" in argv
    prompt = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert "- Working root: (no repository; your current directory is empty and private)" in prompt
    assert f"- {world.notes / 'plan.md'}" in prompt and f"- {world.notes / 'plans'}" in prompt
    request = _json(run_dir / "request.json")
    assert request["resolved"]["repo_root"] == request["request"]["repo_root"] == "no-repo"
    assert request["resolved"]["sandbox_roots"] == request["resolved"]["writable_roots"] == []
    assert not os.path.lexists(_base() / task_id)
    assert _snapshot(world.notes) == before


@pytest.mark.parametrize("tool", ["research", "brainstorm", "review"])
@pytest.mark.asyncio
async def test_every_read_only_tool_runs_without_a_repository(world: World, tool: str) -> None:
    before = _snapshot(world.notes)

    response = await world.call(
        tool,
        {
            "repo_root": "no-repo",
            "provider": "codex",
            "model": "test-model",
            "prompt": "p",
            "extra_roots": [str(world.notes)],
        },
    )

    assert response.status.value == "success", response.warnings
    assert response.repo_root == "no-repo" and response.tool.value == tool
    assert _snapshot(world.notes) == before


@pytest.mark.parametrize("no_repo", [True, False])
def test_only_a_no_repo_codex_run_skips_the_git_check(tmp_path: Path, no_repo: bool) -> None:
    runner = server_module.create_runner()
    root = "no-repo" if no_repo else str(init_repo(tmp_path / "repo"))
    spec = runner.prepare(ToolName.PLAN, InvocationRequest(prompt="p", repo_root=root, provider="codex", model="m"))

    argv = build_codex_command(spec, "codex", spec.artifacts.output_schema_json, runner.review_agents_root).argv

    assert ("--skip-git-repo-check" in argv) is no_repo


@pytest.mark.asyncio
async def test_a_multi_lens_codex_review_launches_without_a_repository(world: World) -> None:
    spec = world.runner.prepare(
        ToolName.REVIEW,
        _request(
            files=[str(world.notes / "plan.md")], agents=[ReviewAgent.CORRECTNESS, ReviewAgent.ARCHITECTURE]
        ),
    )
    backend = CodexWorker("codex", world.runner.review_agents_root)
    runtime = backend.prepare_runtime(spec)
    try:
        rendered = world.runner.prompts.render_prompt(
            tool=spec.tool, request=spec.request, repo_root=spec.repo_root, sandbox_roots=spec.sandbox_roots,
            advisory_read_only_roots=spec.advisory_read_only_roots, model=spec.model,
            reasoning_effort=spec.reasoning_effort,
        )
        plan = backend.launch(spec, runtime, rendered, rendered.text)

        assert plan.cwd == spec.repo_root == runtime.private_root / "workspace"
        assert list(plan.cwd.iterdir()) == [] and stat.S_IMODE(os.lstat(plan.cwd).st_mode) == 0o700
        assert "--skip-git-repo-check" in plan.argv and "features.multi_agent_v2=true" in plan.argv
        assert all(
            json.loads(assignment.canonical_json)["repo_root"] == "no-repo"
            for assignment in rendered.review_subagent_assignments.values()
        )
    finally:
        ownership.cleanup_private_runtime(runtime.private_root)


def test_a_multi_lens_gemini_review_with_no_repository_names_none(world: World) -> None:
    plan = world.notes / "plan.md"
    spec = world.runner.prepare(
        ToolName.REVIEW,
        InvocationRequest(
            prompt="p", repo_root="no-repo", provider="gemini", model="gemini-test", files=[str(plan)],
            agents=[ReviewAgent.CORRECTNESS, ReviewAgent.ARCHITECTURE],
        ),
    )
    backend = world.runner._backend(Provider.GEMINI)
    runtime = backend.prepare_runtime(spec)
    try:
        rendered = world.runner.prompts.render_prompt(
            tool=spec.tool, request=spec.request, repo_root=spec.repo_root, sandbox_roots=spec.sandbox_roots,
            advisory_read_only_roots=spec.advisory_read_only_roots, model=spec.model,
            reasoning_effort=spec.reasoning_effort, provider=spec.provider, worker_name="Gemini",
        )

        text = backend.worker_prompt(spec, runtime, rendered)

        assert text.startswith(
            "You coordinate a multi-lens review of the files and folders each reviewer's assignment names."
        )
        assert "There is no repository." in text and str(spec.repo_root) not in text
        lens = (runtime.home / ".gemini/config/agents/dobby_review_correctness.md").read_text(encoding="utf-8")
        assert "There is no repository." in lens and str(plan) in lens
    finally:
        ownership.cleanup_private_runtime(runtime.private_root)


@pytest.mark.parametrize("through", ["worker", "default"])
def test_a_repository_codex_runtime_has_no_working_directory_of_its_own(tmp_path: Path, through: str) -> None:
    repo = init_repo(tmp_path / "repo")
    spec = server_module.create_runner().prepare(
        ToolName.PLAN, InvocationRequest(prompt="p", repo_root=str(repo), provider="codex", model="m")
    )
    if through == "worker":
        runtime = CodexWorker("codex", tmp_path).prepare_runtime(spec)
    else:
        runtime = codex_runtime._prepare_child_runtime(spec.artifacts)
    try:
        assert not os.path.lexists(runtime.private_root / "workspace")
    finally:
        ownership.cleanup_private_runtime(runtime.private_root)


@pytest.mark.asyncio
async def test_a_gemini_run_may_read_only_what_it_names_and_runs_in_an_empty_directory(world: World) -> None:
    before = _snapshot(world.notes)
    plan = world.notes / "plan.md"

    handle = await world.start(provider="gemini", files=[str(plan)])
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success", lookup.result.warnings
    state = worker_state(_records() / handle.task_id)
    assert state["cwd"] == os.path.realpath(_base() / handle.task_id / "workspace")
    assert state["cwd_entries"] == []
    allow = state["settings"]["permissions"]["allow"]
    assert f"read_file({plan})" in allow
    assert not any(rule.endswith(f"({world.notes})") for rule in allow)
    assert f"write_file({plan})" in state["settings"]["permissions"]["deny"]
    prompt = (_records() / handle.task_id / "prompt.txt").read_text(encoding="utf-8")
    assert "There is no repository." in prompt and "The repository is at" not in prompt
    assert _snapshot(world.notes) == before


# ------------------------------------------------------------------ results


@pytest.mark.parametrize("no_repo", [True, False])
@pytest.mark.asyncio
async def test_a_claimed_change_is_a_warning_worded_for_what_dobby_checked(tmp_path: Path, no_repo: bool) -> None:
    runner = server_module.create_runner()
    root = "no-repo" if no_repo else str(init_repo(tmp_path / "repo"))
    spec = runner.prepare(ToolName.PLAN, InvocationRequest(prompt="p", repo_root=root, provider="codex", model="m"))
    claimed = WorkerResult(
        summary="done", completeness=Completeness.FULL, important_facts=[], next_steps=[],
        files_changed=["/notes/plan.md"], warnings=[],
    )

    response = await finalize_run(
        spec,
        RunExit(exit_code=0, timeout_hit=False, stall_hit=False, duration_ms=1),
        WorkerOutcome(worker_result=claimed),
        write_guard="blocked",
        baseline=RepoSnapshot(),
        after=RepoSnapshot(),
        baseline_dirty_contents={},
    )

    assert response.status.value == "success" and response.files_changed == []
    assert response.warnings == [
        "Worker reported file changes in a read-only run, and Dobby does not check files without a repository: "
        "/notes/plan.md"
        if no_repo
        else "Worker reported file changes that wrapper did not observe: /notes/plan.md"
    ]


# ------------------------------------------------------------------ lookups


@pytest.mark.asyncio
async def test_each_kind_of_run_is_invisible_to_the_other(world: World) -> None:
    repo = str(world.repo)
    in_repo = (await world.start(repo_root=repo)).task_id
    await world.finish(in_repo, repo)
    bare = (await world.start()).task_id
    await world.finish(bare)

    for root, own, other, missing in (
        ("no-repo", bare, in_repo, "among this user's no-repo runs"),
        (repo, in_repo, bare, "under this repository"),
    ):
        found = await world.call("get_run", {"repo_root": root, "task_id": own})
        assert found.state == AsyncRunState.FINISHED and found.continuable_until is not None
        assert found.repo_root == ("no-repo" if root == "no-repo" else str(world.repo.resolve()))
        assert (await world.call("get_run", {"repo_root": root, "task_id": other})).state == AsyncRunState.NOT_FOUND
        waited = await world.call("wait_run", {"repo_root": root, "task_id": other})
        assert waited.state == AsyncRunState.NOT_FOUND
        both = await world.call("wait_run", {"repo_root": root, "task_ids": [other, own]})
        assert both.task_id == own
        listed = await world.call("list_runs", {"repo_root": root})
        assert [run.task_id for run in listed.runs] == [own]
        assert listed.repo_root == found.repo_root
        with pytest.raises(ToolError) as refused:
            await world.follow(other, repo_root=root)
        assert str(refused.value) == _refusal(
            "continue_run",
            f"Run {other} was not found {missing}. Lookups are keyed by repo_root + task_id; call list_runs.",
        )


@pytest.mark.asyncio
async def test_an_empty_list_of_no_repo_runs(world: World) -> None:
    listed = await world.call("list_runs", {"repo_root": "no-repo"})

    assert listed.repo_root == "no-repo" and listed.runs == []
    missing = await world.call("get_run", {"repo_root": "no-repo", "task_id": "0" * 32})
    assert missing.state == AsyncRunState.NOT_FOUND


@pytest.mark.parametrize("no_repo", [True, False])
@pytest.mark.asyncio
async def test_a_lookup_that_finds_nothing_speaks_of_a_repository_only_when_there_is_one(
    world: World, no_repo: bool
) -> None:
    root = "no-repo" if no_repo else str(world.repo)

    missing = await world.call("get_run", {"repo_root": root, "task_id": "0" * 32})
    waited = await world.call("wait_run", {"repo_root": root, "task_id": "0" * 32})
    unusable = await world.call("get_run", {"repo_root": root, "task_id": "../x"})
    idle = await world.call("wait_run", {"repo_root": root})

    summaries = [missing.summary, waited.summary, unusable.summary, idle.summary]
    if no_repo:
        found_nothing = (
            f"Run {'0' * 32} not found among this user's no-repo runs, whose records are kept 7 days. Call "
            'list_runs with repo_root="no-repo" to see them; a repository\'s run is looked up with that repository '
            "as repo_root."
        )
        assert summaries[:3] == [
            found_nothing,
            found_nothing,
            "Run not found: could not resolve a run directory among this user's no-repo runs. Check the task_id; "
            "a repository's run is looked up with that repository as repo_root.",
        ]
        assert idle.summary.startswith("No live background runs found among this user's no-repo runs. After ")
    else:
        assert missing.summary.startswith(f"Run {'0' * 32} not found under this repo. ")
        assert waited.summary == missing.summary
        assert unusable.summary.startswith(
            f"Run not found: could not resolve a runs directory for repo_root {world.repo.resolve()}. "
        )
        assert idle.summary.startswith("No live background runs found for this repo. After ")
        assert not any("no-repo" in summary for summary in summaries)


@pytest.mark.parametrize("no_repo", [True, False])
@pytest.mark.asyncio
async def test_a_follow_up_of_a_violating_run_is_refused_in_words_that_fit_it(world: World, no_repo: bool) -> None:
    root = "no-repo" if no_repo else str(world.repo)
    spec = world.runner.prepare(
        ToolName.PLAN, InvocationRequest(prompt="p", repo_root=root, provider="codex", model="test-model")
    )
    violating = blocked_response(spec, "denied", stop_reason=StopReason.SANDBOX_VIOLATION, sandbox_violation=True)
    runner_module._persist(spec, violating)
    task_id = spec.artifacts.run_dir.name

    with pytest.raises(ToolError) as refused:
        await world.follow(task_id, repo_root=root)

    reason = (
        "Check what its sandbox_violations report, then start a new run."
        if no_repo
        else "Inspect the files it names before running a worker in this repository again."
    )
    assert str(refused.value) == _refusal(
        "continue_run", f"Run {task_id} cannot be continued: it ended in sandbox_violation. {reason}"
    )


@pytest.mark.asyncio
async def test_a_live_run_is_waited_for_followed_and_cancelled_only_through_its_own_kind(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SILENCE", "120")
    repo = str(world.repo)
    in_repo = (await world.start(repo_root=repo)).task_id
    bare = (await world.start()).task_id
    await world.started(in_repo, repo)
    await world.started(bare)

    for root, own, other in (("no-repo", bare, in_repo), (repo, in_repo, bare)):
        waited = await world.call("wait_run", {"repo_root": root, "timeout_seconds": 1})
        assert waited.state == AsyncRunState.RUNNING and waited.pending_task_ids == [own]
        with pytest.raises(ToolError, match=f"Run {own} is still running"):
            await world.follow(own, repo_root=root)
        with pytest.raises(ToolError) as refused:
            await world.follow(other, repo_root=root)
        assert "was not found" in str(refused.value) and "still running" not in str(refused.value)
        untouched = await world.call("cancel_run", {"repo_root": root, "task_id": other})
        assert untouched.state == AsyncRunState.NOT_FOUND

    cancelled = await world.call("cancel_run", {"repo_root": "no-repo", "task_id": bare})
    assert cancelled.state == AsyncRunState.FINISHED and cancelled.stop_reason == StopReason.CANCELLED
    stored = _json(_records() / bare / "result.json")
    assert (stored["result_state"], stored["repo_root"]) == ("final", "no-repo")
    assert (await world.call("get_run", {"repo_root": repo, "task_id": in_repo})).state == AsyncRunState.RUNNING
    await world.call("cancel_run", {"repo_root": repo, "task_id": in_repo})


@pytest.mark.parametrize("root_is_bare", [True, False])
@pytest.mark.parametrize("live_is_bare", [True, False])
@pytest.mark.asyncio
async def test_a_direct_run_counts_as_running_only_for_its_own_kind(
    world: World, root_is_bare: bool, live_is_bare: bool
) -> None:
    """A direct worker call is in the runner's registry alone, which is keyed by task id."""
    live = SimpleNamespace(spec=SimpleNamespace(no_repo=live_is_bare))
    world.runner.active_run = lambda task_id: live  # type: ignore[method-assign]

    with pytest.raises(ToolError) as refused:
        await world.follow("a" * 32, repo_root="no-repo" if root_is_bare else str(world.repo))

    assert ("is still running" in str(refused.value)) is (root_is_bare == live_is_bare)


# ------------------------------------------------------------------ follow-ups


def _store(task_id: str) -> Path:
    return _base() / NO_REPO_SESSIONS_DIRNAME / task_id


@pytest.mark.asyncio
async def test_a_follow_up_reads_what_its_parent_read_and_what_it_adds(world: World) -> None:
    plan, risks, quarter = world.notes / "plan.md", world.notes / "risks.md", world.notes / "plans" / "q1.md"
    folder = world.notes / "plans"
    before = _snapshot(world.notes)
    parent = await world.parent(files=[str(plan), str(risks)], extra_roots=[str(folder)])

    record = _json(_store(parent) / "session.json")
    assert (record["repo_root"], record["files"], record["extra_roots"]) == (
        "no-repo",
        [str(plan), str(risks)],
        [str(folder)],
    )
    assert not os.path.lexists(_base() / RETAINED_SESSIONS_DIRNAME)
    assert (await world.call("get_run", {"repo_root": "no-repo", "task_id": parent})).continuable_until is not None

    first = await world.follow(parent, files=[str(risks), str(quarter)])
    lookup = await world.finish(first.task_id)

    assert lookup.status.value == "success" and lookup.parent_task_id == parent
    assert first.repo_root == "no-repo"
    run_dir = _records() / first.task_id
    request = _json(run_dir / "request.json")
    assert request["request"]["files"] == [str(plan), str(risks), str(quarter)]
    assert request["resolved"]["advisory_read_only_roots"] == [str(folder)]
    state = worker_state(run_dir)
    argv = state["argv"]
    assert argv[-3:] == ["fork", SESSION, "-"]
    assert argv.index("--skip-git-repo-check") < argv.index("fork")
    assert state["cwd"] == os.path.realpath(_base() / first.task_id / "workspace") and state["cwd_entries"] == []
    prompt = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert "- There is still no repository." in prompt and f"- {plan}\n- {risks}\n- {quarter}\n" in prompt

    second = await world.follow(first.task_id)
    await world.finish(second.task_id)
    assert _json(_records() / second.task_id / "request.json")["request"]["files"] == [
        str(plan), str(risks), str(quarter)
    ]
    assert _json(_store(second.task_id) / "session.json")["files"] == [str(plan), str(risks), str(quarter)]
    assert _snapshot(world.notes) == before


@pytest.mark.asyncio
async def test_a_follow_up_of_a_run_that_named_no_files_may_add_some(world: World) -> None:
    parent = await world.parent()
    assert _json(_store(parent) / "session.json")["files"] == []

    handle = await world.follow(parent, files=[str(world.notes / "plan.md")])
    await world.finish(handle.task_id)

    assert _json(_records() / handle.task_id / "request.json")["request"]["files"] == [str(world.notes / "plan.md")]


@pytest.mark.parametrize("gone", ["file", "root"])
@pytest.mark.asyncio
async def test_a_follow_up_is_refused_when_what_its_parent_read_is_gone(world: World, gone: str) -> None:
    plan, folder = world.notes / "plan.md", world.notes / "plans"
    parent = await world.parent(files=[str(plan)], extra_roots=[str(folder)])
    records = _record_names()
    if gone == "file":
        plan.unlink()
        message = f"files path does not exist: {plan}"
    else:
        (folder / "q1.md").unlink()
        folder.rmdir()
        message = f"extra_roots path does not exist: {folder}"

    with pytest.raises(ToolError) as refused:
        await world.follow(parent)

    # The caller of continue_run passed no path, so the refusal says whose it is.
    assert str(refused.value) == _refusal("continue_run", _inherited(parent, message))
    assert _record_names() == records


def _inherited(parent: str, message: str) -> str:
    return (
        f"Run {parent} cannot be continued: a path its follow-up inherits is no longer usable. Restore it, or start "
        f"a new run. {message}"
    )


@pytest.mark.parametrize("named_nothing_before", [True, False])
@pytest.mark.asyncio
async def test_a_missing_file_the_follow_up_adds_is_not_called_inherited(
    world: World, named_nothing_before: bool
) -> None:
    plan, absent = world.notes / "plan.md", world.notes / "absent.md"
    parent = await world.parent(files=[] if named_nothing_before else [str(plan)])
    records = _record_names()

    with pytest.raises(ToolError) as refused:
        await world.follow(parent, files=[str(absent)])

    assert str(refused.value) == _refusal("continue_run", f"files path does not exist: {absent}")
    assert _record_names() == records


@GEMINI_ONLY_ON_MACOS
@pytest.mark.asyncio
async def test_what_gemini_cannot_read_any_more_is_refused_as_inherited(world: World) -> None:
    """A rule of the provider's own, not only a missing path: an inherited file that now leads into system temp."""
    plan = world.notes / "plan.md"
    parent = await world.parent(provider="gemini", files=[str(plan)])
    moved = Path(tempfile.gettempdir()) / "moved.md"
    moved.write_text("moved\n", encoding="utf-8")
    plan.unlink()
    plan.symlink_to(moved)

    with pytest.raises(ToolError) as refused:
        await world.follow(parent)

    assert str(refused.value).startswith(
        _refusal("continue_run", _inherited(parent, f"A Gemini no-repo run cannot read {moved.resolve()}: "))
    ), str(refused.value)


@pytest.mark.asyncio
async def test_a_repository_follow_up_says_its_missing_extra_root_is_inherited(world: World, tmp_path: Path) -> None:
    repo = str(world.repo)
    folder = tmp_path / "shared"
    folder.mkdir()
    parent = (await world.start(repo_root=repo, extra_roots=[str(folder)])).task_id
    await world.finish(parent, repo)
    folder.rmdir()
    message = f"Extra root does not exist: {folder.resolve()}"

    with pytest.raises(ToolError) as refused:
        await world.follow(parent, repo_root=repo)
    # A new run that names it is told only what is wrong.
    with pytest.raises(ToolError) as fresh:
        await world.start(repo_root=repo, extra_roots=[str(folder)])

    assert str(refused.value) == _refusal("continue_run", _inherited(parent, message))
    assert str(fresh.value) == _refusal("start_run", message)


@pytest.mark.asyncio
async def test_a_gemini_follow_up_reads_its_parents_files_in_the_first_runs_directory(world: World) -> None:
    plan, folder = world.notes / "plan.md", world.notes / "plans"
    parent = await world.parent(provider="gemini", files=[str(plan)], extra_roots=[str(folder)])
    assert _store(parent).is_dir()

    handle = await world.follow(parent)
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == "success", lookup.result.warnings
    state = worker_state(_records() / handle.task_id)
    assert state["resume_id"] == CONVERSATION
    permissions = state["settings"]["permissions"]
    assert f"read_file({plan})" in permissions["allow"] and f"read_file({folder})" in permissions["allow"]
    assert f"write_file({plan})" in permissions["deny"]
    first_workspace = _base() / parent / "workspace"
    assert state["command_directory"] == os.path.realpath(first_workspace)
    assert state["command_directory_entries"] == []
    assert not os.path.lexists(first_workspace.parent)


@pytest.mark.asyncio
async def test_a_repository_follow_up_inherits_no_files(world: World) -> None:
    repo = str(world.repo)
    parent = (await world.start(repo_root=repo, files=["README.md"])).task_id
    await world.finish(parent, repo)
    record = _json(_base() / RETAINED_SESSIONS_DIRNAME / parent / "session.json")
    assert "files" not in record and record["repo_root"] == str(world.repo.resolve())

    handle = await world.follow(parent, repo_root=repo)
    await world.finish(handle.task_id, repo)

    assert _json(world.run_dir(handle.task_id, repo) / "request.json")["request"]["files"] == []
    assert not os.path.lexists(_base() / NO_REPO_SESSIONS_DIRNAME)


# ------------------------------------------------------------------ the records sweep


NOW = 2_000_000_000.0


def _record(base: Path, name: str, age: float, *, now: float = NOW) -> Path:
    directory = base / NO_REPO_RUNS_DIRNAME / name
    directory.mkdir(parents=True)
    (directory / "result.json").write_text("{}", encoding="utf-8")
    os.utime(directory, (now - age, now - age))
    return directory


def test_a_record_goes_once_it_is_as_old_as_it_is_kept_and_not_before(tmp_path: Path) -> None:
    base = tmp_path / "base"
    young = _record(base, "young", NO_REPO_RECORD_TTL_SECONDS - 1)
    old = _record(base, "old", NO_REPO_RECORD_TTL_SECONDS)

    assert no_repo_runs.sweep(base, clock=lambda: NOW) == [old]

    assert young.is_dir() and not os.path.lexists(old)


def test_a_record_whose_runtime_exists_is_live_however_old(tmp_path: Path) -> None:
    base = tmp_path / "base"
    record = _record(base, "live", 10 * NO_REPO_RECORD_TTL_SECONDS)
    (base / "live").mkdir()

    assert no_repo_runs.sweep(base, clock=lambda: NOW) == []
    assert record.is_dir()

    (base / "live").rmdir()
    assert no_repo_runs.sweep(base, clock=lambda: NOW) == [record]


def test_only_real_directories_named_as_task_ids_are_swept(tmp_path: Path) -> None:
    base = tmp_path / "base"
    hidden = _record(base, ".hidden", 2 * NO_REPO_RECORD_TTL_SECONDS)
    records = base / NO_REPO_RUNS_DIRNAME
    (records / "a-file").write_text("x", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep").write_text("x", encoding="utf-8")
    (records / "a-link").symlink_to(elsewhere)
    old = NOW - 2 * NO_REPO_RECORD_TTL_SECONDS
    os.utime(records / "a-file", (old, old))
    os.utime(records / "a-link", (old, old), follow_symlinks=False)

    assert no_repo_runs.sweep(base, clock=lambda: NOW) == []

    assert hidden.is_dir() and (records / "a-file").is_file() and (records / "a-link").is_symlink()
    assert (elsewhere / "keep").is_file()


@pytest.mark.parametrize("planted", ["records", "base"])
def test_a_linked_records_directory_or_base_is_never_swept(tmp_path: Path, planted: str) -> None:
    elsewhere = tmp_path / "elsewhere"
    record = _record(elsewhere, "old", 2 * NO_REPO_RECORD_TTL_SECONDS)
    base = tmp_path / "base"
    if planted == "base":
        base.symlink_to(elsewhere)
    else:
        base.mkdir()
        (base / NO_REPO_RUNS_DIRNAME).symlink_to(elsewhere / NO_REPO_RUNS_DIRNAME)

    assert no_repo_runs.sweep(base, clock=lambda: NOW) == []
    assert record.is_dir()


@pytest.mark.parametrize("exists", [True, False])
def test_sweeping_a_base_with_no_records_does_nothing(tmp_path: Path, exists: bool) -> None:
    base = tmp_path / "base"
    if exists:
        base.mkdir()

    assert no_repo_runs.sweep(base, clock=lambda: NOW) == []
    assert base.exists() is exists


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def collected():
    logger = logging.getLogger("dobby-test-no-repo")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _Collect()
    logger.addHandler(handler)
    yield logger, handler.records
    logger.removeHandler(handler)


def test_a_record_that_cannot_be_removed_is_reported_and_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collected
) -> None:
    logger, records = collected
    base = tmp_path / "base"
    record = _record(base, "stuck", 2 * NO_REPO_RECORD_TTL_SECONDS)
    monkeypatch.setattr(ownership, "_remove_tree", lambda path: OSError("busy"))

    assert no_repo_runs.sweep(base, clock=lambda: NOW, logger=logger) == []

    assert [entry.getMessage() for entry in records] == [f"Could not fully remove the old run record {record}: busy"]


def test_a_failing_background_sweep_only_logs(monkeypatch: pytest.MonkeyPatch, collected) -> None:
    logger, records = collected

    def explode(_base: Path, **_kwargs: object) -> None:
        raise RuntimeError("records boom")

    monkeypatch.setattr(no_repo_runs, "sweep", explode)

    thread = no_repo_runs.sweep_in_background(logger=logger)
    thread.join(timeout=30)

    assert thread.daemon and not thread.is_alive()
    assert any(entry.exc_info and "records boom" in str(entry.exc_info[1]) for entry in records)


def test_the_startup_sweep_removes_old_records_and_logs_its_own_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collected
) -> None:
    logger, records = collected
    base = tmp_path / "base"
    old = _record(base, "old", 2 * NO_REPO_RECORD_TTL_SECONDS, now=time.time())

    ownership.start_startup_sweep(base, logger=logger).join(timeout=30)
    assert not os.path.lexists(old)

    def explode(_base: Path, **_kwargs: object) -> None:
        raise RuntimeError("records boom")

    monkeypatch.setattr(no_repo_runs, "sweep", explode)
    ownership.start_startup_sweep(base, logger=logger).join(timeout=30)
    assert any(entry.exc_info and "records boom" in str(entry.exc_info[1]) for entry in records)


def _orphaned(world: World, run_dir: Path | None = None) -> tuple[Path, Path]:
    """A no-repo run's record with its placeholder, and its runtime, whose server is gone."""
    spec = world.runner.prepare(ToolName.PLAN, _request())
    DobbyRunner._write_aborted_stub(spec)
    root = paths_module.private_runtime_root(spec.artifacts.run_dir.name, run_dir=run_dir or spec.artifacts.run_dir)
    ownership.release_runtime(root)
    return spec.artifacts.run_dir, root


def test_an_orphaned_no_repo_runs_placeholder_is_marked_before_its_runtime_goes(world: World) -> None:
    run_dir, runtime = _orphaned(world)
    old = time.time() - 2 * NO_REPO_RECORD_TTL_SECONDS
    os.utime(run_dir, (old, old))

    ownership.start_startup_sweep(_base()).join(timeout=30)

    result = _json(run_dir / "result.json")
    assert (result["result_state"], result["stop_reason"]) == ("final", "cancelled")
    assert result["summary"] == ownership.INTERRUPTED_SUMMARY
    assert not os.path.lexists(runtime)
    # Marking it wrote into it, so it is kept its time from now.
    assert run_dir.is_dir()


@pytest.mark.parametrize("named", ["another-base", "another-name"])
def test_only_the_runtimes_own_base_may_hold_its_no_repo_record(world: World, tmp_path: Path, named: str) -> None:
    spec = world.runner.prepare(ToolName.PLAN, _request())
    task_id = spec.artifacts.run_dir.name
    if named == "another-base":
        planted = tmp_path / "other" / NO_REPO_RUNS_DIRNAME / task_id
    else:
        planted = _base() / "records" / task_id
    planted.mkdir(parents=True)
    placeholder = spec.model_copy(update={"artifacts": paths_module.run_artifacts_in(planted)})
    DobbyRunner._write_aborted_stub(placeholder)
    root = paths_module.private_runtime_root(task_id, run_dir=planted)
    ownership.release_runtime(root)

    report = ownership.sweep_private_runtimes(_base())

    assert report.marked == []
    assert _json(planted / "result.json")["result_state"] == ResultArtifactState.PLACEHOLDER.value
    assert not os.path.lexists(root)


def _old_record() -> Path:
    return _record(_base(), "an-old-run", 2 * NO_REPO_RECORD_TTL_SECONDS, now=time.time())


@pytest.fixture
def sweeps(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    """The threads of the sweeps that runs start, to count and to join."""
    started: list[threading.Thread] = []
    real = no_repo_runs.sweep_in_background

    def recorded(**kwargs: object) -> threading.Thread:
        started.append(real(**kwargs))
        return started[-1]

    monkeypatch.setattr(no_repo_runs, "sweep_in_background", recorded)
    return started


@pytest.mark.parametrize("ending", ["success", "failure"])
@pytest.mark.asyncio
async def test_old_records_are_swept_after_every_no_repo_run(
    world: World, monkeypatch: pytest.MonkeyPatch, sweeps: list[threading.Thread], ending: str
) -> None:
    if ending == "failure":
        monkeypatch.setenv("FAKE_EXIT_CODE", "1")
    old = _old_record()

    handle = await world.start()
    lookup = await world.finish(handle.task_id)

    assert lookup.status.value == ("success" if ending == "success" else "error")
    assert len(sweeps) == 1
    sweeps[0].join(timeout=30)
    assert not os.path.lexists(old)
    assert (_records() / handle.task_id).is_dir()


@pytest.mark.asyncio
async def test_old_records_are_swept_after_a_cancelled_no_repo_run(
    world: World, monkeypatch: pytest.MonkeyPatch, sweeps: list[threading.Thread]
) -> None:
    monkeypatch.setenv("FAKE_SILENCE", "120")
    handle = await world.start()
    await world.started(handle.task_id)
    old = _old_record()

    await world.call("cancel_run", {"repo_root": "no-repo", "task_id": handle.task_id})

    assert len(sweeps) == 1
    sweeps[0].join(timeout=30)
    assert not os.path.lexists(old)
    assert _json(_records() / handle.task_id / "result.json")["stop_reason"] == "cancelled"


@pytest.mark.parametrize("background", [True, False])
@pytest.mark.asyncio
async def test_a_run_never_waits_for_the_sweep_of_old_records(
    world: World, monkeypatch: pytest.MonkeyPatch, sweeps: list[threading.Thread], background: bool
) -> None:
    """The loop streams other runs meanwhile, and a cancel_run then finds the run finished, not cancelled."""
    release = threading.Event()
    released: list[bool] = []
    monkeypatch.setattr(no_repo_runs, "sweep", lambda base, **_kwargs: released.append(release.wait(timeout=60)))
    try:
        if background:
            task_id = (await world.start()).task_id
            await world.finish(task_id)
            cancelled = await world.call("cancel_run", {"repo_root": "no-repo", "task_id": task_id})
            assert cancelled.status.value == "success" and cancelled.stop_reason != StopReason.CANCELLED
            assert any("had already finished" in warning for warning in cancelled.warnings)
        else:
            response = await world.runner.run(ToolName.PLAN, _request())
            assert response.status.value == "success", response.warnings
        # Still held: nothing above waited for it to end.
        assert released == []
        assert len(sweeps) == 1 and sweeps[0].is_alive()
    finally:
        release.set()
    sweeps[0].join(timeout=30)
    assert released == [True]


@pytest.mark.asyncio
async def test_a_repository_run_sweeps_no_records(world: World, sweeps: list[threading.Thread]) -> None:
    old = _old_record()
    repo = str(world.repo)

    handle = await world.start(repo_root=repo)
    await world.finish(handle.task_id, repo)

    assert sweeps == []
    assert old.is_dir()


def test_a_run_whose_runtime_cannot_be_prepared_still_leaves_its_record(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise RunnerError("no runtime today")

    monkeypatch.setattr(CodexWorker, "prepare_runtime", refuse)

    response = asyncio.run(world.runner.run(ToolName.PLAN, _request()))

    assert response.status.value == "error" and response.summary == "no runtime today"
    assert response.repo_root == "no-repo"
    assert _json(_records() / response.task_id / "result.json")["result_state"] == "final"


# ------------------------------------------------------------------ the real stdio server


def _server(root: Path, **env: str) -> DobbyServer:
    server = DobbyServer(root, env=env)
    server.initialize()
    return server


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_no_repo_run_over_stdio_leaves_the_notes_as_they_were_and_is_found(tmp_path: Path, provider: str) -> None:
    notes = _notes(tmp_path / "notes")
    before = _snapshot(notes)
    server = _server(tmp_path / "world", FAKE_SILENCE="0")
    try:
        handle = server.result(
            server.call(
                "start_run",
                {
                    "tool": "plan",
                    "repo_root": "no-repo",
                    "provider": provider,
                    "model": MODELS[provider],
                    "prompt": "Give an independent, skeptical review of these planning documents.",
                    "files": [str(notes / "plan.md")],
                    "extra_roots": [str(notes / "plans")],
                },
            ),
            timeout=60,
        )
        task_id = handle["task_id"]
        waited = server.result(
            server.call("wait_run", {"repo_root": "no-repo", "task_id": task_id, "timeout_seconds": 120}), timeout=180
        )
        found = server.result(server.call("get_run", {"repo_root": "no-repo", "task_id": task_id}))
        listed = server.result(server.call("list_runs", {"repo_root": "no-repo"}))
    finally:
        server.close()

    assert handle["repo_root"] == "no-repo"
    assert waited["state"] == found["state"] == "finished", (waited, server.stderr())
    assert found["result"]["status"] == "success", found["result"]
    assert (found["result"]["repo_root"], found["result"]["files_changed"]) == ("no-repo", [])
    assert found["artifact_paths"]["run_dir"] == str(server.runtime_base.resolve() / NO_REPO_RUNS_DIRNAME / task_id)
    assert [(run["task_id"], run["state"], run["provider"]) for run in listed["runs"]] == [
        (task_id, "finished", provider)
    ]
    assert listed["repo_root"] == "no-repo"
    # Byte for byte as it was, with nothing new in it, hidden entries included.
    assert _snapshot(notes) == before
    assert not os.path.lexists(server.runtime_base / task_id)


def test_a_run_another_server_is_still_running_is_not_reported_dead(tmp_path: Path) -> None:
    """Every client shares the no-repo list, so another session often meets a live run."""
    first = _server(tmp_path / "world", FAKE_SILENCE="120")
    second = None
    state = None
    try:
        handle = first.result(
            first.call(
                "start_run",
                {
                    "tool": "brainstorm", "repo_root": "no-repo", "provider": "codex", "model": MODELS["codex"],
                    "prompt": "p",
                },
            ),
            timeout=60,
        )
        task_id = handle["task_id"]
        run_dir = first.runtime_base.resolve() / NO_REPO_RUNS_DIRNAME / task_id
        state = wait_for(lambda: worker_state(run_dir), 60)
        second = _server(tmp_path / "world", FAKE_SILENCE="0")
        found = second.result(second.call("get_run", {"repo_root": "no-repo", "task_id": task_id}))
        [listed] = second.result(second.call("list_runs", {"repo_root": "no-repo"}))["runs"]
        # The probe took nothing from the server that runs it.
        cancelled = first.result(first.call("cancel_run", {"repo_root": "no-repo", "task_id": task_id}), timeout=60)
    finally:
        first.close()
        if second is not None:
            second.close()
        if state is not None:
            kill_group_quietly(state["pgid"])

    still_running = f"brainstorm run {task_id} has no result yet: a Dobby server is still running it,"
    assert (found["state"], found["result_state"]) == ("unknown", "placeholder")
    assert found["summary"].startswith(still_running), found
    assert not any("cancelled or killed" in text for text in [found["summary"], *found["warnings"]]), found
    assert listed["summary"] == found["summary"]
    assert (cancelled["state"], cancelled["stop_reason"]) == ("finished", "cancelled")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_killed_servers_no_repo_run_is_marked_final_by_the_next(tmp_path: Path, provider: str) -> None:
    notes = _notes(tmp_path / "notes")
    first = _server(tmp_path / "world", FAKE_SILENCE="120")
    second = None
    state = None
    try:
        handle = first.result(
            first.call(
                "start_run",
                {
                    "tool": "plan", "repo_root": "no-repo", "provider": provider, "model": MODELS[provider],
                    "prompt": "p", "files": [str(notes / "plan.md")],
                },
            ),
            timeout=60,
        )
        task_id = handle["task_id"]
        run_dir = first.runtime_base.resolve() / NO_REPO_RUNS_DIRNAME / task_id
        state = wait_for(lambda: worker_state(run_dir), 60)
        os.kill(first.process.pid, signal.SIGKILL)
        first.wait_exit(timeout=10)
        assert _json(run_dir / "result.json")["result_state"] == "placeholder"

        second = _server(tmp_path / "world", FAKE_SILENCE="0")

        def final() -> bool:
            with suppress(OSError, ValueError, KeyError):
                return (
                    _json(run_dir / "result.json")["result_state"] == "final"
                    and not os.path.lexists(first.runtime_base / task_id)
                )
            return False

        wait_for(final, 60)
        found = second.result(second.call("get_run", {"repo_root": "no-repo", "task_id": task_id}))
    finally:
        first.close()
        if second is not None:
            second.close()
        if state is not None:
            kill_group_quietly(state["pgid"])

    assert (found["state"], found["stop_reason"]) == ("finished", "cancelled")
    assert found["result"]["summary"] == ownership.INTERRUPTED_SUMMARY
