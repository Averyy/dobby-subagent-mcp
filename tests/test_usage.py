"""Usage limits: reading them from each CLI, caching, and refusing or warning before a run."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import textwrap
import time

import pytest

from dobby_subagent_mcp import catalog as catalog_module
from dobby_subagent_mcp import runner as runner_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp import usage as usage_module
from dobby_subagent_mcp.catalog import CatalogError
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import (
    AsyncRunHandle,
    InvocationRequest,
    Provider,
    ProviderUsage,
    ToolName,
    ToolResponse,
    UsageWindow,
)
from dobby_subagent_mcp.usage import (
    USAGE_TTL_SECONDS,
    UsageError,
    UsageService,
    parse_agy_usage,
    parse_codex_usage,
)
from conftest import static_catalogs
from stop_harness import MODELS, DobbyServer, init_repo, kill_group_quietly, worker_state

CHATGPT = {"id": 1, "result": {"account": {"type": "chatgpt", "planType": "plus"}, "requiresOpenaiAuth": True}}


def _limits(
    *,
    primary: dict | None = None,
    secondary: dict | None = None,
    allowed: bool | None = True,
    reached: str | None = None,
    credits: dict | None = None,
) -> dict:
    snapshot = {
        "limitId": "codex",
        "primary": primary if primary is not None else {"usedPercent": 6, "windowDurationMins": 300, "resetsAt": 1796515121},
        "secondary": secondary if secondary is not None else {
            "usedPercent": 5, "windowDurationMins": 10080, "resetsAt": 1796941765,
        },
        "credits": credits if credits is not None else {"hasCredits": False, "unlimited": False, "balance": "0"},
        "rateLimitReachedType": reached,
    }
    return {"id": 2, "result": {"ordinaryUsageAllowed": allowed, "rateLimits": snapshot}}


# ---------------------------------------------------------------- Codex


def test_codex_usage_reports_each_window_left_and_when_it_resets() -> None:
    usage = parse_codex_usage(CHATGPT, _limits())

    assert usage == ProviderUsage(
        windows=[
            UsageWindow(window="5h", remaining_percent=94, resets_at="2026-12-05T23:58:41Z"),
            UsageWindow(window="weekly", remaining_percent=95, resets_at="2026-12-10T22:29:25Z"),
        ],
        limit_reached=False,
    )


@pytest.mark.parametrize(
    "account",
    [
        {"account": {"type": "apiKey"}, "requiresOpenaiAuth": True},
        {"account": None, "requiresOpenaiAuth": True},
        {"account": "chatgpt", "requiresOpenaiAuth": True},
        # Signed in, but the configured model provider does not use the sign-in.
        {"account": {"type": "chatgpt"}, "requiresOpenaiAuth": False},
    ],
)
def test_codex_without_chatgpt_limits_reports_none(account: dict) -> None:
    # The limits reply is not even read: an API key has no ChatGPT limits to report.
    assert parse_codex_usage({"id": 1, "result": account}, {"id": 2, "error": {"message": "no"}}) is None


def test_codex_sign_in_needed_but_unknown_still_reads_limits() -> None:
    account = {"id": 1, "result": {"account": {"type": "chatgpt"}}}

    assert parse_codex_usage(account, _limits()) is not None


@pytest.mark.parametrize(
    "limits",
    [
        _limits(allowed=False),
        _limits(reached="rate_limit_reached"),
        _limits(primary={"usedPercent": 100, "windowDurationMins": 300, "resetsAt": 1796515121}, allowed=None),
        _limits(secondary={"usedPercent": 100, "windowDurationMins": 10080}, allowed=None),
    ],
)
def test_codex_limit_is_used_up_when_the_backend_or_a_window_says_so(limits: dict) -> None:
    assert parse_codex_usage(CHATGPT, limits).limit_reached is True


@pytest.mark.parametrize("credits", [{"hasCredits": True, "unlimited": False}, {"hasCredits": False, "unlimited": True}])
def test_codex_credits_cover_a_used_up_limit(credits: dict) -> None:
    limits = _limits(allowed=False, reached="rate_limit_reached", credits=credits)

    assert parse_codex_usage(CHATGPT, limits).limit_reached is False


@pytest.mark.parametrize("credits", [{"hasCredits": "yes", "unlimited": 1}, "plenty", {}])
def test_codex_credits_count_only_when_reported_true(credits: object) -> None:
    limits = _limits(allowed=False)
    limits["result"]["rateLimits"]["credits"] = credits

    assert parse_codex_usage(CHATGPT, limits).limit_reached is True


def test_codex_usage_open_unless_withheld() -> None:
    # Null means the backend did not say: only an explicit false withholds usage.
    assert parse_codex_usage(CHATGPT, _limits(allowed=None)).limit_reached is False


def test_codex_window_names_and_missing_windows() -> None:
    limits = _limits(
        primary={"usedPercent": 150},
        secondary={"usedPercent": -3, "windowDurationMins": 1440, "resetsAt": True},
    )
    limits["result"]["rateLimits"]["tertiary"] = {"usedPercent": 1}

    usage = parse_codex_usage(CHATGPT, limits)

    assert usage.windows == [
        UsageWindow(window="primary", remaining_percent=0, resets_at=None),
        UsageWindow(window="daily", remaining_percent=100, resets_at=None),
    ]
    odd = _limits(primary={"usedPercent": 1, "windowDurationMins": 60})
    odd["result"]["rateLimits"]["secondary"] = None
    assert parse_codex_usage(CHATGPT, odd).windows == [UsageWindow(window="60 min", remaining_percent=99)]


@pytest.mark.parametrize(
    "account, limits, message",
    [
        ({"id": 1, "error": {"message": "auth broke"}}, _limits(), "`account/read` failed: auth broke"),
        ({"id": 1, "error": "plain"}, _limits(), "`account/read` failed: plain"),
        ({"id": 1, "result": []}, _limits(), "`account/read` returned no result"),
        (CHATGPT, {"id": 2, "error": {"message": "backend down"}}, "`account/rateLimits/read` failed: backend down"),
        (CHATGPT, {"id": 2, "result": {"rateLimits": None}}, "returned no rateLimits"),
        (CHATGPT, _limits(primary={"usedPercent": "6"}), "unreadable primary window"),
        (CHATGPT, _limits(secondary={"usedPercent": True}), "unreadable secondary window"),
        (CHATGPT, _limits(primary=["6"]), "unreadable primary window"),  # type: ignore[arg-type]
    ],
)
def test_unreadable_codex_replies_raise(account: dict, limits: dict, message: str) -> None:
    with pytest.raises(UsageError, match=message.replace("[", r"\[")):
        parse_codex_usage(account, limits)


# ---------------------------------------------------------------- agy

AGY_USAGE = {
    "conversation_id": "",
    "status": "SUCCESS",
    "command": {
        "name": "usage",
        "data": {
            "groups": [
                {
                    "name": "Claude and GPT models",
                    "buckets": [{"id": "3p-5h", "window": "5h", "remaining_fraction": 0, "reset_time": "x"}],
                },
                {
                    "name": "Gemini Models",
                    "buckets": [
                        {"window": "weekly", "remaining_fraction": 0.6896258592605591, "reset_time": "2026-12-10T21:36:41Z"},
                        {"window": "5h", "remaining_fraction": 0.9962445497512817, "reset_time": "2026-12-05T21:02:11Z"},
                    ],
                },
                {"name": "Gemini Later", "buckets": [{"window": "5h", "remaining_fraction": 0}]},
            ]
        },
    },
}


def _agy(**changes) -> str:  # type: ignore[no-untyped-def]
    payload = json.loads(json.dumps(AGY_USAGE))
    gemini = payload["command"]["data"]["groups"][1]
    for key, value in changes.items():
        gemini[key] = value
    return json.dumps(payload)


def test_agy_usage_reports_only_the_first_gemini_group() -> None:
    assert parse_agy_usage(json.dumps(AGY_USAGE)) == ProviderUsage(
        windows=[
            UsageWindow(window="weekly", remaining_percent=69, resets_at="2026-12-10T21:36:41Z"),
            UsageWindow(window="5h", remaining_percent=100, resets_at="2026-12-05T21:02:11Z"),
        ],
        limit_reached=False,
    )


def test_agy_usage_matches_the_gemini_group_whatever_its_case() -> None:
    assert parse_agy_usage(_agy(name="GEMINI models")).windows[0].remaining_percent == 69


def test_agy_rounds_up_so_only_an_empty_limit_reads_zero() -> None:
    nearly = parse_agy_usage(_agy(buckets=[{"window": "5h", "remaining_fraction": 0.001, "reset_time": "t"}]))
    empty = parse_agy_usage(_agy(buckets=[{"window": "5h", "remaining_fraction": 0, "reset_time": "t"}]))
    over = parse_agy_usage(_agy(buckets=[{"window": "5h", "remaining_fraction": 1.5}, {"window": "w", "remaining_fraction": -1}]))

    assert (nearly.windows[0].remaining_percent, nearly.limit_reached) == (1, False)
    assert (empty.windows[0].remaining_percent, empty.limit_reached) == (0, True)
    assert [w.remaining_percent for w in over.windows] == [100, 0]


def test_agy_epoch_reset_means_the_window_has_not_started() -> None:
    usage = parse_agy_usage(
        _agy(buckets=[
            {"window": "5h", "remaining_fraction": 1, "reset_time": "1970-01-01T00:00:00Z"},
            {"window": "weekly", "remaining_fraction": 1, "reset_time": 7},
        ])
    )

    assert [w.resets_at for w in usage.windows] == [None, None]


@pytest.mark.parametrize(
    "payload, message",
    [
        ("not json", "printed no JSON"),
        ("[]", "listed no usage groups"),
        ('{"command": {"data": {"groups": {}}}}', "listed no usage groups"),
        ('{"command": "usage"}', "listed no usage groups"),
        ('{"command": {"data": []}}', "listed no usage groups"),
        ('{"command": {"data": {"groups": [{"name": "Claude"}, "Gemini", {"name": 7}]}}}', "no Gemini usage group"),
        (_agy(buckets={}), "listed no Gemini limits"),
        (_agy(buckets=["5h"]), "unreadable Gemini limit"),
        (_agy(buckets=[{"window": "5h", "remaining_fraction": True}]), "unreadable Gemini limit"),
        (_agy(buckets=[{"window": "5h", "remaining_fraction": "1"}]), "unreadable Gemini limit"),
        (_agy(buckets=[{"window": 5, "remaining_fraction": 1}]), "unreadable Gemini limit"),
    ],
)
def test_unreadable_agy_usage_raises(payload: str, message: str) -> None:
    with pytest.raises(UsageError, match=message):
        parse_agy_usage(payload)


def test_gemini_usage_runs_agy_usage_json(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = []
    monkeypatch.setattr(usage_module.sys, "platform", "darwin")
    monkeypatch.setattr(usage_module, "run_catalog_command", lambda argv: ran.append(argv) or json.dumps(AGY_USAGE))

    assert usage_module.load_gemini_usage("/bin/agy").windows[0].window == "weekly"
    assert ran == [["/bin/agy", "usage", "--json"]]


def test_gemini_usage_is_none_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(usage_module.sys, "platform", "linux")
    monkeypatch.setattr(usage_module, "run_catalog_command", lambda argv: pytest.fail("ran agy"))

    assert usage_module.load_gemini_usage("/bin/agy") is None


# ---------------------------------------------------------------- the app server


def _fake_app_server(tmp_path: Path, body: str) -> str:
    """An executable answering like ``codex app-server``: ``body`` runs once per stdin line."""
    script = tmp_path / "fake_app_server.py"
    script.write_text(
        "import json, os, sys, time\n"
        f"open({str(tmp_path / 'cwd.txt')!r}, 'w').write(json.dumps([os.getcwd(), os.getsid(0) == os.getpid()]))\n"
        "def reply(message_id, result):\n"
        "    print(json.dumps({'id': message_id, 'result': result}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        + textwrap.indent(textwrap.dedent(body), "    "),
        encoding="utf-8",
    )
    wrapper = tmp_path / "codex"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return str(wrapper)


def test_app_server_replies_are_collected_by_id_from_a_neutral_directory(tmp_path: Path) -> None:
    binary = _fake_app_server(
        tmp_path,
        """
        if request.get("id") == 0:
            print("not json", flush=True)
            print(json.dumps({"method": "account/updated", "params": {}}), flush=True)
            print(json.dumps({"id": "1", "result": "a string id"}), flush=True)
            print(json.dumps([1, 2]), flush=True)
            reply(0, {})
        elif request.get("id") == 1:
            # One reply split across writes.
            sys.stdout.write('{"id": 1, "res'); sys.stdout.flush(); time.sleep(0.05)
            sys.stdout.write('ult": {"ok": 1}}\\n'); sys.stdout.flush()
        elif request.get("id") == 2:
            reply(2, {"ok": 2})
        """,
    )

    replies = usage_module._app_server_replies(binary, 10)

    assert replies == {1: {"id": 1, "result": {"ok": 1}}, 2: {"id": 2, "result": {"ok": 2}}}
    neutral, own_session = json.loads((tmp_path / "cwd.txt").read_text())
    # Its own session, so the kill reaches its whole process group and no one else.
    assert own_session is True
    assert Path(neutral).name.startswith("dobby-usage-")
    assert not Path(neutral).exists()
    assert not catalog_module._running_probes()


def test_a_directory_that_cannot_be_removed_never_costs_the_reading(tmp_path: Path) -> None:
    # The app server leaves a file where its directory was, so the removal fails.
    binary = _fake_app_server(
        tmp_path,
        """
        if request.get("id") == 0:
            cwd = os.getcwd()
            os.rmdir(cwd)
            open(cwd, "w").close()
            open(%r, "w").write(cwd)
        if request.get("id") in (1, 2):
            reply(request["id"], {})
        """ % str(tmp_path / "left-behind.txt"),
    )

    replies = usage_module._app_server_replies(binary, 10)

    left_behind = Path((tmp_path / "left-behind.txt").read_text())
    try:
        assert sorted(replies) == [1, 2]
        assert left_behind.is_file()
    finally:
        left_behind.unlink()


def test_no_time_left_means_no_reading(tmp_path: Path) -> None:
    # The app server answers at once, but a zero timeout on a stopped clock has no time to read it.
    binary = _fake_app_server(tmp_path, "if request.get('id') in (1, 2):\n    reply(request['id'], {})\n")

    with pytest.raises(UsageError, match="did not answer within 0 seconds"):
        usage_module._app_server_replies(binary, 0, clock=lambda: 100.0)


def test_app_server_requests_never_spend_a_reset_credit() -> None:
    methods = [json.loads(line).get("method") for line in usage_module._APP_SERVER_REQUESTS.splitlines()]

    assert methods == ["initialize", "initialized", "account/read", "account/rateLimits/read"]


def test_an_app_server_that_exits_early_is_an_error(tmp_path: Path) -> None:
    binary = _fake_app_server(tmp_path, "reply(1, {})\nsys.exit(0)\n")

    with pytest.raises(UsageError, match="exited before answering"):
        usage_module._app_server_replies(binary, 10)


def test_a_silent_app_server_times_out_and_is_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ignores stdin closing too, so only the kill stops it.
    binary = _fake_app_server(tmp_path, "time.sleep(60)\n")
    monkeypatch.setattr(usage_module, "_APP_SERVER_EXIT_SECONDS", 0.2)

    with pytest.raises(UsageError, match="did not answer within 0.5 seconds"):
        usage_module._app_server_replies(binary, 0.5)
    assert not catalog_module._running_probes()


def test_a_missing_codex_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="Could not run"):
        usage_module._app_server_replies(str(tmp_path / "no-codex"), 1)


def test_codex_usage_reads_both_replies(tmp_path: Path) -> None:
    binary = _fake_app_server(
        tmp_path,
        f"""
        if request.get("id") == 1:
            print({json.dumps(json.dumps(CHATGPT))}, flush=True)
        elif request.get("id") == 2:
            print({json.dumps(json.dumps(_limits()))}, flush=True)
        """,
    )

    assert usage_module.load_codex_usage(binary).windows[0] == UsageWindow(
        window="5h", remaining_percent=94, resets_at="2026-12-05T23:58:41Z"
    )


# ---------------------------------------------------------------- the service


def test_usage_is_cached_for_a_minute() -> None:
    now = [0.0]
    loads = []

    def load() -> ProviderUsage:
        loads.append(now[0])
        return ProviderUsage()

    service = UsageService({Provider.CODEX: load}, clock=lambda: now[0])
    service.get(Provider.CODEX)
    now[0] = USAGE_TTL_SECONDS - 1
    service.get(Provider.CODEX)
    now[0] = USAGE_TTL_SECONDS
    service.get(Provider.CODEX)

    assert loads == [0.0, USAGE_TTL_SECONDS]


@pytest.mark.parametrize(
    "error", [UsageError("u"), CatalogError("c"), OSError("o"), ValueError("v")]
)
def test_a_failed_reading_is_reported_and_cached_not_raised(error: Exception) -> None:
    calls = []

    def load() -> ProviderUsage:
        calls.append(1)
        raise error

    service = UsageService({Provider.GEMINI: load})

    assert service.get(Provider.GEMINI) == ProviderUsage(error=str(error))
    assert service.get(Provider.GEMINI) == ProviderUsage(error=str(error))
    assert calls == [1]


def test_a_provider_without_a_reader_has_no_usage() -> None:
    assert UsageService({}).get(Provider.CODEX) is None
    assert UsageService({}).check(Provider.CODEX) == []
    assert UsageService({}).refresh(Provider.CODEX) is None
    assert UsageService({}).reading(Provider.CODEX) is None


def _counting(clock: list[float]) -> tuple[UsageService, list[int]]:
    loads: list[int] = []

    def load() -> ProviderUsage:
        loads.append(1)
        return ProviderUsage(windows=[UsageWindow(window="5h", remaining_percent=100 - len(loads))])

    return UsageService({Provider.CODEX: load}, clock=lambda: clock[0]), loads


def test_a_reading_is_the_fresh_cached_one_and_never_loads() -> None:
    now = [10.0]
    service, loads = _counting(now)

    assert service.reading(Provider.CODEX) is None
    assert loads == []
    usage = service.get(Provider.CODEX)
    now[0] = 10.0 + USAGE_TTL_SECONDS - 1
    assert service.reading(Provider.CODEX) == usage_module.UsageReading(usage, 10.0)
    now[0] = 10.0 + USAGE_TTL_SECONDS
    assert service.reading(Provider.CODEX) is None
    assert loads == [1]


def test_a_reading_never_waits_for_a_load_in_progress() -> None:
    service, _loads = _counting([0.0])
    service.get(Provider.CODEX)

    # A load holds only its provider's loading lock while it reads.
    with service._loading[Provider.CODEX]:
        assert service.reading(Provider.CODEX) is not None


def test_a_refresh_always_loads_and_caches_what_it_read() -> None:
    now = [0.0]
    service, loads = _counting(now)
    first = service.get(Provider.CODEX)

    refreshed = service.refresh(Provider.CODEX)

    assert loads == [1, 1]
    assert refreshed != first and refreshed.windows[0].remaining_percent == 98
    assert service.get(Provider.CODEX) == refreshed
    assert service.reading(Provider.CODEX) == usage_module.UsageReading(refreshed, 0.0)
    assert loads == [1, 1]


@pytest.mark.parametrize(
    "error", [UsageError("u"), CatalogError("c"), OSError("o"), ValueError("v")]
)
def test_a_failed_refresh_is_reported_and_cached_not_raised(error: Exception) -> None:
    def load() -> ProviderUsage:
        raise error

    service = UsageService({Provider.GEMINI: load})

    assert service.refresh(Provider.GEMINI) == ProviderUsage(error=str(error))
    assert service.reading(Provider.GEMINI).usage == ProviderUsage(error=str(error))


def test_forgetting_makes_the_next_check_read_again() -> None:
    service, loads = _counting([0.0])
    service.get(Provider.CODEX)

    service.forget(Provider.CODEX)
    service.forget(Provider.GEMINI)

    assert service.reading(Provider.CODEX) is None
    service.get(Provider.CODEX)
    assert loads == [1, 1]


def _service(usage: ProviderUsage | None) -> UsageService:
    return UsageService({Provider.CODEX: lambda: usage, Provider.GEMINI: lambda: usage})


def test_check_allows_a_provider_with_room_or_no_limits() -> None:
    roomy = ProviderUsage(windows=[UsageWindow(window="5h", remaining_percent=10)])

    assert _service(None).check(Provider.CODEX) == []
    assert _service(roomy).check(Provider.CODEX) == []


def test_check_warns_about_each_window_under_ten_percent() -> None:
    usage = ProviderUsage(
        windows=[
            UsageWindow(window="5h", remaining_percent=9, resets_at="2026-12-05T23:58:41Z"),
            UsageWindow(window="weekly", remaining_percent=0),
            UsageWindow(window="daily", remaining_percent=50),
        ]
    )

    assert _service(usage).check(Provider.GEMINI) == [
        "Gemini has 9% of its 5h usage limit left (resets 2026-12-05T23:58:41Z); a long run may stop when it runs out.",
        "Gemini has 0% of its weekly usage limit left; a long run may stop when it runs out.",
    ]


def test_check_refuses_a_used_up_limit_naming_when_each_spent_window_resets() -> None:
    usage = ProviderUsage(
        windows=[
            UsageWindow(window="5h", remaining_percent=0, resets_at="2026-12-05T23:58:41Z"),
            UsageWindow(window="weekly", remaining_percent=0),
            UsageWindow(window="daily", remaining_percent=40, resets_at="2026-12-06T00:00:00Z"),
        ],
        limit_reached=True,
    )

    with pytest.raises(InvocationValidationError) as refused:
        _service(usage).check(Provider.CODEX)

    assert str(refused.value) == (
        "Codex's usage limit is used up, so Dobby did not start the run. The 5h limit resets at "
        "2026-12-05T23:58:41Z. Use the other provider or wait; list_models shows each provider's remaining usage."
    )


def test_check_lets_a_run_go_ahead_when_usage_cannot_be_read() -> None:
    assert _service(ProviderUsage(error="agy is not signed in", limit_reached=True)).check(Provider.GEMINI) == [
        "Dobby could not read Gemini's usage limits (agy is not signed in), so it started the run unchecked."
    ]


# ---------------------------------------------------------------- the server and runner


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[ToolName, list[str]]] = []

    async def run(self, tool, request, *, event_sink=None, warnings=()):  # type: ignore[no-untyped-def]
        self.calls.append((tool, list(warnings)))
        return ToolResponse(
            task_id="t", tool=tool, status="success", summary="ok", completeness="full",
            provider=request.provider, model=request.model, reasoning_effort="medium",
            artifact_paths={}, repo_root=request.repo_root,
        )

    async def prepare_async(self, tool, request, *, warnings=(), follow_up=None):  # type: ignore[no-untyped-def]
        self.calls.append((tool, list(warnings)))
        return request

    def active_run(self, task_id):  # type: ignore[no-untyped-def]
        return None


class _Background:
    def __init__(self, runner) -> None:  # type: ignore[no-untyped-def]
        pass

    def is_running(self, repo_root, task_id) -> bool:  # type: ignore[no-untyped-def]
        return False

    def start(self, request: InvocationRequest) -> AsyncRunHandle:
        return AsyncRunHandle(
            task_id="bg", tool=ToolName.PLAN, state="running", summary="started", repo_root=request.repo_root,
            artifact_paths={}, provider=request.provider, model=request.model, reasoning_effort="medium",
        )


def _wired_tools(monkeypatch: pytest.MonkeyPatch, usage: ProviderUsage | None) -> tuple[dict, _Recorder]:
    recorder = _Recorder()
    monkeypatch.setattr(server_module, "create_runner", lambda usage=None: recorder)
    monkeypatch.setattr(server_module, "BackgroundRunManager", _Background)
    server = server_module.create_server(catalogs=static_catalogs(), usage=_service(usage))
    return {tool.name: tool for tool in server._tool_manager.list_tools()}, recorder


_WORKER_TOOLS = [tool.value for tool in ToolName]


def _continue_run_arguments(tmp_path: Path) -> dict:
    """A repository with a kept plan session to continue (always Codex), and the continue_run call."""
    from dobby_subagent_mcp import retained_sessions
    from dobby_subagent_mcp.models import ResolvedInvocation
    from dobby_subagent_mcp.paths import create_run_artifacts

    repo = init_repo(tmp_path / "repo")
    spec = ResolvedInvocation(
        tool=ToolName.PLAN,
        request=InvocationRequest(prompt="p", repo_root=str(repo), provider="codex", model="test-model"),
        requested_timeout_seconds=600, repo_root=repo, provider=Provider.CODEX, model="test-model",
        reasoning_effort="medium", artifacts=create_run_artifacts(repo, task_id="parent"),
    )
    home = tmp_path / "runtime" / "codex-home"
    session = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
    rollout = home / "sessions" / "2026" / "12" / "05" / f"rollout-x-{session}.jsonl"
    rollout.parent.mkdir(parents=True)
    rollout.write_text("{}\n", encoding="utf-8")
    assert retained_sessions.retain(spec, session, home) is None
    return {"prompt": "again", "repo_root": str(repo), "task_id": "parent"}


@pytest.mark.parametrize("tool", [*_WORKER_TOOLS, "start_run", "continue_run"])
@pytest.mark.asyncio
async def test_every_worker_tool_passes_its_usage_warnings_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    from mcp.server.mcpserver import Context

    low = ProviderUsage(windows=[UsageWindow(window="5h", remaining_percent=3)])
    tools, recorder = _wired_tools(monkeypatch, low)
    arguments = {"prompt": "p", "repo_root": str(tmp_path), "provider": "codex", "model": "test-model"}
    if tool == "start_run":
        arguments["tool"] = "plan"
    if tool == "continue_run":
        arguments = _continue_run_arguments(tmp_path)

    await tools[tool].run(arguments, Context())

    ran = ToolName.PLAN if tool == "continue_run" else ToolName(arguments.get("tool", tool))
    assert recorder.calls == [
        (ran, ["Codex has 3% of its 5h usage limit left; a long run may stop when it runs out."])
    ]


@pytest.mark.parametrize("tool", [*_WORKER_TOOLS, "start_run", "continue_run"])
@pytest.mark.asyncio
async def test_every_worker_tool_refuses_a_provider_whose_limit_is_used_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver.exceptions import ToolError

    tools, recorder = _wired_tools(monkeypatch, ProviderUsage(limit_reached=True))
    arguments = {"prompt": "p", "repo_root": str(tmp_path), "provider": "gemini", "model": "gemini-test"}
    if tool == "start_run":
        arguments["tool"] = "plan"
    if tool == "continue_run":
        # A follow-up runs on the continued run's provider, which is always Codex.
        arguments = _continue_run_arguments(tmp_path)

    provider = "Codex" if tool == "continue_run" else "Gemini"
    with pytest.raises(ToolError, match=f"{provider}'s usage limit is used up"):
        await tools[tool].run(arguments, Context())
    assert recorder.calls == []


@pytest.mark.asyncio
async def test_list_models_reports_each_providers_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp.server.mcpserver import Context

    usage = ProviderUsage(windows=[UsageWindow(window="weekly", remaining_percent=69, resets_at="r")])
    tools, _recorder = _wired_tools(monkeypatch, usage)

    listed = await tools["list_models"].run({}, Context())

    assert [(p.provider, p.usage) for p in listed.providers] == [(Provider.CODEX, usage), (Provider.GEMINI, usage)]


def test_list_models_reports_usage_even_when_the_catalog_fails() -> None:
    def broken():  # type: ignore[no-untyped-def]
        raise CatalogError("agy is not signed in")

    usage = ProviderUsage(error="agy is not signed in")
    listed = server_module._list_models(
        catalog_module.CatalogService({Provider.GEMINI: broken}), _service(usage), (Provider.GEMINI,)
    )

    assert (listed.providers[0].error, listed.providers[0].usage) == ("agy is not signed in", usage)


def test_the_servers_runner_measures_runs_with_the_servers_own_usage_service() -> None:
    service = _service(None)

    _server, runner, _background = server_module._build_server(usage=service, advertise_catalog=False)

    assert runner._usage is service
    assert server_module.create_runner()._usage is None


def test_launch_warnings_reach_every_persisted_response_once(tmp_path: Path) -> None:
    subprocess_repo = init_repo(tmp_path / "repo")
    runner = server_module.create_runner()
    request = InvocationRequest(prompt="p", repo_root=str(subprocess_repo), provider="codex", model="m")
    spec = runner.prepare(ToolName.PLAN, request, warnings=["usage is low"])
    runner._persist_request(spec)
    response = ToolResponse(
        task_id="t", tool=ToolName.PLAN, status="success", summary="ok", completeness="full",
        provider=Provider.CODEX, model="m", reasoning_effort="medium", artifact_paths={},
        repo_root=str(subprocess_repo), warnings=["run warning"],
    )

    first = runner_module._persist(spec, response)
    again = runner_module._persist(spec, first)

    assert spec.launch_warnings == ["usage is low"]
    assert first.warnings == again.warnings == ["run warning", "usage is low"]
    assert json.loads(spec.artifacts.result_json.read_text())["warnings"] == ["run warning", "usage is low"]
    assert runner.prepare(ToolName.PLAN, request).launch_warnings == []


# ---------------------------------------------------------------- end to end


@pytest.fixture
def harness(tmp_path: Path):  # type: ignore[no-untyped-def]
    servers: list[DobbyServer] = []
    groups: list[int] = []

    def start(**env: str) -> DobbyServer:
        server = DobbyServer(tmp_path / f"world-{len(servers)}", env={"FAKE_SILENCE": "0", **env})
        servers.append(server)
        server.initialize()
        return server

    yield start, groups
    for server in servers:
        server.close()
    for pgid in groups:
        kill_group_quietly(pgid)


def test_a_used_up_codex_limit_refuses_the_run_before_it_starts(harness, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    start, _groups = harness
    server = start(FAKE_CODEX_USED_PERCENT="100")
    repo = init_repo(tmp_path / "repo")

    reply = server.response(
        server.call("plan", {"prompt": "p", "repo_root": str(repo), "provider": "codex", "model": MODELS["codex"]})
    )

    assert reply["result"]["isError"] is True
    assert reply["result"]["content"][0]["text"] == (
        "Error executing tool plan: "
        "Codex's usage limit is used up, so Dobby did not start the run. The 5h limit resets at "
        "2026-12-05T23:58:41Z. Use the other provider or wait; list_models shows each provider's remaining usage."
    )
    assert not (repo / ".dobby" / "runs").exists()


def test_a_low_codex_limit_runs_with_a_warning_and_list_models_shows_it(harness, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    start, groups = harness
    server = start(FAKE_CODEX_USED_PERCENT="95")
    repo = init_repo(tmp_path / "repo")

    result = server.result(
        server.call("plan", {"prompt": "p", "repo_root": str(repo), "provider": "codex", "model": MODELS["codex"]}),
        timeout=60,
    )
    for run_dir in (repo / ".dobby" / "runs").iterdir():
        state = worker_state(run_dir)
        if state is not None:
            groups.append(state["pgid"])
    listed = server.result(server.call("list_models", {"provider": "codex"}))

    assert result["status"] == "success", result
    assert (
        "Codex has 5% of its 5h usage limit left (resets 2026-12-05T23:58:41Z); a long run may stop when it runs out."
        in result["warnings"]
    )
    assert listed["providers"][0]["usage"] == {
        "windows": [
            {"window": "5h", "remaining_percent": 5, "resets_at": "2026-12-05T23:58:41Z"},
            {"window": "weekly", "remaining_percent": 99, "resets_at": "2026-12-10T22:29:25Z"},
        ],
        "limit_reached": False,
        "error": None,
    }


def _hours_ahead() -> int:
    """A reset time no run in the test can reach, so each window's use is measured."""
    return int(time.time()) + 5 * 3600


def _run_to_the_end(server: DobbyServer, groups: list[int], repo: Path, provider: str) -> tuple[dict, dict, dict]:
    """(the response, result.json, get_run's result) of one plan run."""
    result = server.result(
        server.call("plan", {"prompt": "p", "repo_root": str(repo), "provider": provider, "model": MODELS[provider]}),
        timeout=60,
    )
    for run_dir in (repo / ".dobby" / "runs").iterdir():
        state = worker_state(run_dir)
        if state is not None:
            groups.append(state["pgid"])
    persisted = json.loads(Path(result["artifact_paths"]["result_json"]).read_text(encoding="utf-8"))
    looked_up = server.result(server.call("get_run", {"repo_root": str(repo), "task_id": result["task_id"]}))
    return result, persisted, looked_up["result"]


def test_a_codex_run_reports_what_it_cost_and_leaves_a_fresh_reading(harness, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    start, groups = harness
    ledger = tmp_path / "ledger"
    resets = _hours_ahead()
    server = start(
        FAKE_CODEX_USED_PERCENT="10", FAKE_CODEX_RUN_PERCENT="3", FAKE_USAGE_LEDGER=str(ledger),
        FAKE_RESETS_AT=str(resets),
    )
    repo = init_repo(tmp_path / "repo")

    result, persisted, looked_up = _run_to_the_end(server, groups, repo, "codex")
    listed = server.result(server.call("list_models", {"provider": "codex"}))

    assert result["status"] == "success", result
    assert ledger.read_text(encoding="utf-8") == "codex\n"
    run_usage = result["run_usage"]
    assert run_usage["windows"][0] == {
        "window": "5h", "used_percent": 3, "remaining_percent": 87, "resets_at": usage_module._utc(resets),
    }
    assert run_usage["windows"][1]["used_percent"] == 0
    # The fake writes no rollout, so the stream's turn.completed is counted.
    assert run_usage["tokens"] == {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1, "reasoning_tokens": None}
    assert (run_usage["tokens_complete"], run_usage["note"], run_usage["concurrent_runs"]) == (True, None, False)
    assert persisted["run_usage"] == run_usage == looked_up["run_usage"]
    # The reading taken after the run, not the one from before it, though that is under a minute old.
    assert listed["providers"][0]["usage"]["windows"][0]["remaining_percent"] == 87


@pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
def test_a_gemini_run_reports_what_it_cost(harness, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    start, groups = harness
    ledger = tmp_path / "ledger"
    server = start(
        FAKE_GEMINI_REMAINING="0.9", FAKE_GEMINI_RUN_FRACTION="0.04", FAKE_USAGE_LEDGER=str(ledger),
        FAKE_RESETS_AT=str(_hours_ahead()),
    )
    repo = init_repo(tmp_path / "repo")

    result, persisted, looked_up = _run_to_the_end(server, groups, repo, "gemini")
    listed = server.result(server.call("list_models", {"provider": "gemini"}))

    assert result["status"] == "success", result
    run_usage = result["run_usage"]
    assert [(w["window"], w["used_percent"], w["remaining_percent"]) for w in run_usage["windows"]] == [
        ("weekly", 0, 100), ("5h", 4, 86),
    ]
    # agy's input count leaves out its cache reads.
    assert run_usage["tokens"] == {"input_tokens": 7, "cached_input_tokens": 4, "output_tokens": 2, "reasoning_tokens": 1}
    assert (run_usage["tokens_complete"], run_usage["note"], run_usage["concurrent_runs"]) == (True, None, False)
    assert persisted["run_usage"] == run_usage == looked_up["run_usage"]
    assert listed["providers"][0]["usage"]["windows"][1]["remaining_percent"] == 86


@pytest.mark.skipif(sys.platform != "darwin", reason="the gemini provider is macOS only")
def test_a_used_up_gemini_limit_refuses_the_run(harness, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    start, _groups = harness
    server = start(FAKE_GEMINI_REMAINING="0")
    repo = init_repo(tmp_path / "repo")

    reply = server.response(
        server.call("plan", {"prompt": "p", "repo_root": str(repo), "provider": "gemini", "model": MODELS["gemini"]})
    )

    assert reply["result"]["isError"] is True
    assert "Gemini's usage limit is used up" in reply["result"]["content"][0]["text"]
    assert "The 5h limit resets at 2026-12-05T21:02:11Z." in reply["result"]["content"][0]["text"]


def test_the_docs_restate_the_usage_threshold_and_cache_time() -> None:
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    llms = (root / "llms.txt").read_text(encoding="utf-8")

    assert usage_module.LOW_USAGE_PERCENT == 10 and USAGE_TTL_SECONDS == 60
    assert "Readings are cached for a minute" in readme
    assert "A window under 10% left lets the run go ahead with a warning" in readme
    assert "cached 1 min" in llms and "under 10% left runs with a warning" in llms


def test_the_docs_describe_what_a_run_used() -> None:
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    llms = (root / "llms.txt").read_text(encoding="utf-8")

    assert usage_module.USAGE_AFTER_RUN_WAIT_SECONDS == 10
    for document in (readme, llms):
        assert "`run_usage`" in document and "whole percents" in document
    assert "at most 10 seconds" in readme
    assert "refreshed right after each run" in llms
    server = server_module.create_server(catalogs=static_catalogs(), usage=_service(None))
    assert (
        "carries a warning. Every worker response's run_usage reports how much of each usage window the run took, "
        "in whole percents, and the tokens behind it; it is usage, not money." in server.instructions
    )
    plan_output = {tool.name: tool for tool in server._tool_manager.list_tools()}["plan"].output_schema
    assert set(plan_output["$defs"]["RunUsage"]["properties"]) == {
        "tokens", "tokens_complete", "windows", "note", "concurrent_runs",
    }
    assert "run_usage" in plan_output["properties"]
