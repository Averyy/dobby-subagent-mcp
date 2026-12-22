from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import os
from pathlib import Path
import pwd
import shutil
import tempfile
import threading

import pytest

from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp.backends.codex import command as codex_command_module
from dobby_subagent_mcp.backends.codex import worker as codex_worker_module
from dobby_subagent_mcp.catalog import Catalog, CatalogService, ModelOption
from dobby_subagent_mcp.models import RECURSION_GUARD_ENV, Provider
from dobby_subagent_mcp.usage import UsageService


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    """How many processes ``-n auto`` starts. Most tests launch subprocesses of their own, so one per
    core swamps a developer's machine and fails the tests that watch real processes stop."""
    return min(4, os.cpu_count() or 1)


def call_unless_blocked(call: Callable[[], object], fifo: Path, timeout: float = 10.0) -> object:
    """``call()``'s result, or the exception it raised, failing the test if it blocks on ``fifo``.

    A read of a FIFO with no writer waits forever, so the call runs in a
    thread: a regression fails in seconds instead of hanging pytest. The
    timeout is far above the milliseconds a non-blocking call takes, so a
    loaded machine does not fail it. On a timeout the FIFO is opened for
    writing and closed, which releases the blocked reader.
    """
    outcome: list[object] = []

    def target() -> None:
        try:
            outcome.append(call())
        except BaseException as exc:  # handed back to the test
            outcome.append(exc)

    thread = threading.Thread(target=target, name="call-unless-blocked", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        with suppress(OSError):
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        thread.join(timeout)
        pytest.fail(f"blocked on the FIFO {fifo} for {timeout:g} s")
    return outcome[0]


# Root reads and searches whatever the mode bits say, so a test that makes
# a path unreadable with chmod cannot fail anything when run as root.
needs_enforced_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores the permission bits this test removes"
)


def _live_lane_required() -> bool:
    """True when the environment demands the live codex tests actually run.

    CI's live lane sets ``DOBBY_REQUIRE_LIVE=1``. The lane exists because the
    ``--full-auto`` regression hid behind exactly one behaviour: tests that
    validate against the real codex CLI skipping when the CLI is absent, while
    the suite still reports green. Under this flag, "codex is missing" is a
    broken lane, not an excusable skip.
    """
    return os.environ.get("DOBBY_REQUIRE_LIVE") == "1"


@pytest.fixture
def codex_binary() -> str:
    """The real codex CLI, resolved at test time.

    Without ``DOBBY_REQUIRE_LIVE=1`` (a contributor's machine), a missing
    binary skips the test exactly as before. With it (CI's live lane), a
    missing binary is a hard failure — an uninstalled or unlocatable codex
    must never masquerade as a green lane. A binary that resolves but does
    not run correctly fails the test in both modes via the subprocess call.
    """
    binary = os.environ.get("CODEX_BINARY") or shutil.which("codex")
    if binary is None:
        if _live_lane_required():
            pytest.fail(
                "DOBBY_REQUIRE_LIVE=1 but no codex CLI was found: CODEX_BINARY "
                "is unset and 'codex' is not on PATH. The live lane must fail, "
                "not skip, when the binary it exists to exercise is missing."
            )
        pytest.skip("codex CLI not on PATH")
    return binary


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Under DOBBY_REQUIRE_LIVE=1, a skipped no-auth live test is a failure.

    The ``codex_binary`` fixture already fails loud, but only for tests that
    use it. This hook closes the remaining hole structurally: any test marked
    ``live`` (and not ``live_auth``, which legitimately skips without
    credentials) that reports *skipped* for any reason — a new skipif, an
    importorskip, a stray ``pytest.skip`` — is converted into a failure, so
    the lane can never silently degrade back into the pre-``--full-auto``
    state where "never ran" looked identical to "passed".
    """
    report = yield
    if (
        report.skipped
        and _live_lane_required()
        and item.get_closest_marker("live") is not None
        and item.get_closest_marker("live_auth") is None
    ):
        reason = (
            report.longrepr[2]
            if isinstance(report.longrepr, tuple)
            else report.longrepr
        )
        report.outcome = "failed"
        report.longrepr = (
            f"DOBBY_REQUIRE_LIVE=1: live test {item.nodeid} was skipped "
            f"instead of running ({reason}). The live lane treats any skip "
            "of a no-auth live test as a failure."
        )
    return report


@pytest.fixture(autouse=True)
def _clear_ambient_recursion_guard(monkeypatch: pytest.MonkeyPatch):
    """Let the suite run inside a Dobby worker.

    ``ensure_not_recursive`` reads the ambient environment, so running these
    tests inside a Dobby child — exactly what ``validate`` on this repository
    does — made every test that drives a runner fail with RecursionGuardError.
    Seventy failures that say nothing about the code under test.

    Running the suite is not a nested Dobby invocation, and the guard's own
    behaviour is covered by passing explicit environments to
    ``ensure_not_recursive`` and ``child_environment``, so clearing the
    inherited variable costs no coverage.
    """
    monkeypatch.delenv(RECURSION_GUARD_ENV, raising=False)


_REAL_USER_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
# The real functions, taken before any test runs. A test's own
# ``monkeypatch.setattr`` of either is undone after this guard's teardown, so
# it puts back the guard's wrapper, bound to that test's base: reading the
# attribute at setup would chain every later test to that one stale base.
_ORIGINAL_PRIVATE_RUNTIME_BASE = paths_module.private_runtime_base
_ORIGINAL_IS_INSIDE_TEMP = paths_module.is_inside_temp


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


@pytest.fixture(autouse=True)
def _contained_private_runtime(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
):
    """Keep private runtimes and temp files out of the real user's directories.

    ``tempfile.tempdir`` is redirected so nothing a test creates through
    ``tempfile`` lands in the machine's shared temp. Only ``tempfile.tempdir``,
    not ``TMPDIR``: some tests assert on ``TMPDIR`` directly when resolving
    reverse-engineer writable roots.

    Both providers put a credential-bearing runtime under the user's cache
    directory (``~/Library/Caches/dobby``). A test that does not fake HOME gets
    a test-owned base instead. One that names the real home explicitly (only
    the Gemini runtime does, and it would link the real keychain folder)
    fails. pytest's own temp tree stands in for the user's cache directory, so
    it is exempt from the temp refusal (on Linux it lives under /tmp); the
    redirected ``tempfile`` directory still is not.

    The guard uses its own ``MonkeyPatch`` so a test calling
    ``monkeypatch.undo()`` (which also reverts a fixture's ``HOME``) cannot
    remove it.
    """
    redirected_temp = tmp_path_factory.mktemp("private-runtime")
    monkeypatch.setattr(tempfile, "tempdir", str(redirected_temp))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    # Whatever an earlier test's teardown left behind, start from the real ones.
    paths_module.private_runtime_base = _ORIGINAL_PRIVATE_RUNTIME_BASE
    paths_module.is_inside_temp = _ORIGINAL_IS_INSIDE_TEMP
    if request.node.get_closest_marker("live") is not None:
        yield
        return
    contained_base = tmp_path_factory.mktemp("runtime-cache") / "dobby"
    basetemp = tmp_path_factory.getbasetemp().resolve()
    redirected_temp = redirected_temp.resolve()
    original_base = _ORIGINAL_PRIVATE_RUNTIME_BASE
    original_inside_temp = _ORIGINAL_IS_INSIDE_TEMP

    def guarded_base(user_home: Path | None = None) -> Path:
        base = original_base(user_home)
        if _within(base.resolve(), _REAL_USER_HOME):
            if user_home is not None:
                pytest.fail(f"test reached the real user's private runtime base under {_REAL_USER_HOME}")
            return contained_base
        return base

    def inside_temp(path: Path) -> bool:
        resolved = path.resolve()
        if _within(resolved, basetemp) and not _within(resolved, redirected_temp):
            return False
        return original_inside_temp(path)

    guard = pytest.MonkeyPatch()
    guard.setattr(paths_module, "private_runtime_base", guarded_base)
    guard.setattr(paths_module, "is_inside_temp", inside_temp)
    try:
        yield
    finally:
        guard.undo()


def static_catalogs() -> CatalogService:
    """Fixed catalogs, so server tests never run a worker CLI."""
    efforts = ("low", "medium", "high")

    def catalog(provider: Provider, *models: str):
        options = tuple(ModelOption(model, efforts, f"{model} description") for model in models)
        return lambda: Catalog(provider, options, models[0])

    return CatalogService(
        {
            Provider.CODEX: catalog(Provider.CODEX, "test-model", "gpt-x"),
            Provider.GEMINI: catalog(Provider.GEMINI, "gemini-test"),
        }
    )


def static_usage() -> UsageService:
    """Providers that report no usage limits, so server tests never run a worker CLI to read them."""
    return UsageService({provider: lambda: None for provider in Provider})


@pytest.fixture(autouse=True)
def _static_model_catalogs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server_module, "create_catalogs", static_catalogs)
    monkeypatch.setattr(server_module, "create_usage", static_usage)


@pytest.fixture(autouse=True)
def _accepted_codex_version(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Skip the ``codex --version`` gate and the ``codex mcp list`` probe the Codex worker runs before every run.

    Runner tests launch fake processes (or patch subprocess creation globally),
    which would otherwise answer the probes. Only the worker's references are
    replaced: tests of the probes themselves call them from their own module,
    or put them back on the worker. The listing reports no server, so a run
    turns off exactly the servers its config files name.
    """
    if request.node.get_closest_marker("live") is not None:
        return

    async def accepted(*_args, **_kwargs) -> None:
        return None

    async def no_servers(*_args, **_kwargs) -> dict:
        return {}

    monkeypatch.setattr(codex_worker_module, "ensure_codex_ready", accepted)
    monkeypatch.setattr(codex_worker_module, "list_codex_mcp_servers", no_servers)


@pytest.fixture(autouse=True)
def _isolated_codex_home(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
):
    """Point CODEX_HOME at an empty test directory unless a test sets its own.

    Codex runs copy ``$CODEX_HOME/config.toml`` into their private runtime and
    read it (MCP servers, credential storage), so without this a test would
    read the user's real ``~/.codex`` and behave differently on every machine.
    """
    if request.node.get_closest_marker("live") is not None:
        return
    monkeypatch.setenv("CODEX_HOME", str(tmp_path_factory.mktemp("codex-home")))


@pytest.fixture(autouse=True)
def _isolated_claude(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
):
    """Keep tests off the user's Claude Code: its config is an empty directory and its binary a missing one."""
    if request.node.get_closest_marker("live") is not None:
        return
    home = tmp_path_factory.mktemp("claude-config")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    monkeypatch.setenv("CLAUDE_BINARY", str(home / "no-claude"))


@pytest.fixture(autouse=True)
def _contained_slash_tmp(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
):
    """Stand a test-owned directory in for the /tmp a Codex profile makes writable.

    A Codex build protects git's hooks and config files under /tmp, and on
    Linux pytest's own temp tree, every test's repository and HOME, is under
    /tmp: the profiles and snapshots would differ by platform. A test of /tmp
    itself sets ``SLASH_TMP`` again; live tests keep the real one.
    """
    if request.node.get_closest_marker("live") is not None:
        return
    monkeypatch.setattr(codex_command_module, "SLASH_TMP", tmp_path_factory.mktemp("slash-tmp"))
