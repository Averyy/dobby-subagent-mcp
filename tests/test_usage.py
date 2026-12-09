"""Usage limits: reading them from each CLI, caching, and refusing or warning before a run."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import textwrap

import pytest

from dobby_subagent_mcp import catalog as catalog_module
from dobby_subagent_mcp import usage as usage_module
from dobby_subagent_mcp.catalog import CatalogError
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import (
    Provider,
    ProviderUsage,
    UsageWindow,
)
from dobby_subagent_mcp.usage import (
    UsageError,
    UsageService,
    parse_agy_usage,
    parse_codex_usage,
)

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
def test_credits_cover_a_used_up_codex_limit_but_not_the_premium_model(credits: dict) -> None:
    """Credits are money: ordinary runs go on spending them, the model that spends them fastest does not."""
    usage = parse_codex_usage(CHATGPT, _limits(allowed=False, reached="rate_limit_reached", credits=credits, primary={
        "usedPercent": 100, "windowDurationMins": 300}))

    assert usage.limit_reached is False
    assert _service(usage).check(Provider.CODEX)  # goes ahead, warning that the window is empty
    with pytest.raises(InvocationValidationError):
        _service(usage).check(Provider.CODEX, premium_model="gpt-6.2-astra")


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


def test_app_server_requests_never_spend_a_reset_credit() -> None:
    methods = [json.loads(line).get("method") for line in usage_module._APP_SERVER_REQUESTS.splitlines()]

    assert methods == ["initialize", "initialized", "account/read", "account/rateLimits/read"]


def test_a_missing_codex_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="Could not run"):
        usage_module._app_server_replies(str(tmp_path / "no-codex"), 1)


# ---------------------------------------------------------------- the service


@pytest.mark.parametrize(
    "error", [UsageError("u"), CatalogError("c"), OSError("o"), ValueError("v")]
)
def test_a_failed_refresh_is_reported_and_cached_not_raised(error: Exception) -> None:
    def load() -> ProviderUsage:
        raise error

    service = UsageService({Provider.GEMINI: load})

    assert service.refresh(Provider.GEMINI) == ProviderUsage(error=str(error))
    assert service.reading(Provider.GEMINI).usage == ProviderUsage(error=str(error))


def _service(usage: ProviderUsage | None) -> UsageService:
    return UsageService({Provider.CODEX: lambda: usage, Provider.GEMINI: lambda: usage})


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
    """A failed reading never blocks a run, the premium model included: it warns instead."""
    unread = _service(ProviderUsage(error="agy is not signed in", limit_reached=True))

    assert len(unread.check(Provider.GEMINI)) == 1
    assert len(unread.check(Provider.GEMINI, premium_model="gemini-4-carbon")) == 1
