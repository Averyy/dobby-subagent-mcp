"""Each provider's remaining usage limits, read without spending any.

Codex reports them through ``codex app-server`` (``account/read``, then
``account/rateLimits/read``) for a ChatGPT sign-in; ``agy usage --json``
reports Gemini's. Both have a 5-hour and a weekly window. DeepSeek is
prepaid: its API reports the balance left instead. Readings are
cached for ``USAGE_TTL_SECONDS``. A run's ``run_usage`` compares the reading its
check used with a fresh one taken right after its worker exits.

Only a limit the provider reports as used up refuses a run, before any
worker starts, and so does a request for the provider's premium model while
any window has under ``PREMIUM_USAGE_PERCENT`` left, unless the caller sets
allow_premium. A reading that fails never blocks one: the run goes ahead
with a warning saying its limits went unchecked.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import tempfile
from threading import Lock
import time

from dobby_subagent_mcp import deepseek
from dobby_subagent_mcp._version import __version__
from dobby_subagent_mcp.catalog import CatalogError, run_catalog_command, tracked_probe
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import PREMIUM_USAGE_PERCENT, Provider, ProviderUsage, UsageWindow

USAGE_TTL_SECONDS = 60.0
USAGE_COMMAND_TIMEOUT_SECONDS = 15.0
# How long a finished run waits for the reading that measures what it used.
# The reading itself goes on past this, and still refreshes the cache.
USAGE_AFTER_RUN_WAIT_SECONDS = 10.0
# A window with less than this much left draws a warning on every run.
LOW_USAGE_PERCENT = 10
_WINDOW_NAMES = {300: "5h", 1440: "daily", 10080: "weekly"}
_ACCOUNT_ID = 1
_LIMITS_ID = 2
# The app server answers a request only while its stdin stays open: send
# everything at once, then hold stdin until both replies arrive. Never send
# account/rateLimitResetCredit/consume, which spends the user's free resets.
_APP_SERVER_REQUESTS = b"".join(
    json.dumps(message).encode() + b"\n"
    for message in (
        {
            "method": "initialize",
            "id": 0,
            "params": {"clientInfo": {"name": "dobby", "title": "Dobby", "version": __version__}},
        },
        {"method": "initialized"},
        {"method": "account/read", "id": _ACCOUNT_ID, "params": {}},
        {"method": "account/rateLimits/read", "id": _LIMITS_ID},
    )
)
# How long the app server gets to exit after its stdin closes before it is killed.
_APP_SERVER_EXIT_SECONDS = 2.0


class UsageError(RuntimeError):
    """A provider's usage could not be read or understood."""


def _utc(epoch: object) -> str | None:
    if type(epoch) is not int:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _window_name(minutes: object, slot: str) -> str:
    if type(minutes) is not int:
        return slot
    return _WINDOW_NAMES.get(minutes, f"{minutes} min")


def _result(reply: dict, method: str) -> dict:
    error = reply.get("error")
    if error is not None:
        message = error.get("message") if isinstance(error, dict) else error
        raise UsageError(f"`{method}` failed: {message}")
    result = reply.get("result")
    if not isinstance(result, dict):
        raise UsageError(f"`{method}` returned no result")
    return result


def parse_codex_usage(account_reply: dict, limits_reply: dict) -> ProviderUsage | None:
    """Codex's limits from the two app-server replies, or None when no ChatGPT limits apply.

    An API-key sign-in, a model provider that does not use Codex's sign-in,
    and a signed-out CLI have none. The limit counts as used up when the
    backend withholds ordinary usage, names a reached limit, or reports a
    window fully used, unless credits cover what comes next.
    """
    account = _result(account_reply, "account/read")
    signed_in = account.get("account")
    if (
        account.get("requiresOpenaiAuth") is False
        or not isinstance(signed_in, dict)
        or signed_in.get("type") != "chatgpt"
    ):
        return None
    limits = _result(limits_reply, "account/rateLimits/read")
    snapshot = limits.get("rateLimits")
    if not isinstance(snapshot, dict):
        raise UsageError("`account/rateLimits/read` returned no rateLimits")
    windows = []
    for slot in ("primary", "secondary"):
        window = snapshot.get(slot)
        if window is None:
            continue
        used = window.get("usedPercent") if isinstance(window, dict) else None
        if type(used) is not int:
            raise UsageError(f"`account/rateLimits/read` returned an unreadable {slot} window")
        windows.append(
            UsageWindow(
                window=_window_name(window.get("windowDurationMins"), slot),
                remaining_percent=min(100, max(0, 100 - used)),
                resets_at=_utc(window.get("resetsAt")),
            )
        )
    credits = snapshot.get("credits")
    covered = isinstance(credits, dict) and (credits.get("hasCredits") is True or credits.get("unlimited") is True)
    blocked = (
        limits.get("ordinaryUsageAllowed") is False
        or snapshot.get("rateLimitReachedType") is not None
        or any(window.remaining_percent == 0 for window in windows)
    )
    return ProviderUsage(windows=windows, limit_reached=blocked and not covered)


def parse_agy_usage(payload: str) -> ProviderUsage:
    """Gemini's limits from ``agy usage --json``.

    agy groups models that share limits; Dobby offers only Gemini models,
    so only the Gemini group counts. A reset time at the epoch means the
    window has not started.
    """
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise UsageError(f"`agy usage --json` printed no JSON: {exc}") from exc
    command = data.get("command") if isinstance(data, dict) else None
    details = command.get("data") if isinstance(command, dict) else None
    groups = details.get("groups") if isinstance(details, dict) else None
    if not isinstance(groups, list):
        raise UsageError("`agy usage --json` listed no usage groups")
    gemini = [
        group for group in groups
        if isinstance(group, dict) and str(group.get("name", "")).lower().startswith("gemini")
    ]
    if not gemini:
        raise UsageError("`agy usage --json` listed no Gemini usage group")
    buckets = gemini[0].get("buckets")
    if not isinstance(buckets, list):
        raise UsageError("`agy usage --json` listed no Gemini limits")
    windows = []
    for bucket in buckets:
        fraction = bucket.get("remaining_fraction") if isinstance(bucket, dict) else None
        name = bucket.get("window") if isinstance(bucket, dict) else None
        if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not isinstance(name, str):
            raise UsageError("`agy usage --json` listed an unreadable Gemini limit")
        reset = bucket.get("reset_time")
        windows.append(
            UsageWindow(
                window=name,
                # Rounded up, so 0% means used up rather than nearly so.
                remaining_percent=min(100, max(0, math.ceil(fraction * 100))),
                resets_at=reset if isinstance(reset, str) and not reset.startswith("1970-") else None,
            )
        )
    return ProviderUsage(windows=windows, limit_reached=any(window.remaining_percent == 0 for window in windows))


def _json_object(line: bytes) -> dict | None:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def _app_server_replies(
    binary: str, timeout: float, *, clock: Callable[[], float] = time.monotonic
) -> dict[int, dict]:
    """The app server's replies to ``account/read`` and ``account/rateLimits/read``, by id.

    Run from a fresh empty directory, never the server's cwd, like the
    catalog commands. stdin closes once both replies are in, or the time is
    up; the app server then exits, or is killed with its process group.
    """
    wanted = {_ACCOUNT_ID, _LIMITS_ID}
    replies: dict[int, dict] = {}
    with tempfile.TemporaryDirectory(prefix="dobby-usage-", ignore_cleanup_errors=True) as neutral:
        try:
            process = subprocess.Popen(
                [binary, "app-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=neutral,
                start_new_session=True,
            )
        except OSError as exc:
            raise UsageError(f"Could not run `{binary} app-server`: {exc}") from exc
        assert process.stdin is not None
        assert process.stdout is not None
        with tracked_probe(process):
            try:
                process.stdin.write(_APP_SERVER_REQUESTS)
                process.stdin.flush()
                deadline = clock() + timeout
                pending = b""
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while wanted - replies.keys():
                        remaining = deadline - clock()
                        if remaining <= 0:
                            raise UsageError(f"`codex app-server` did not answer within {timeout:g} seconds")
                        if not selector.select(remaining):
                            continue
                        chunk = os.read(process.stdout.fileno(), 65536)
                        if not chunk:
                            raise UsageError("`codex app-server` exited before answering")
                        *lines, pending = (pending + chunk).split(b"\n")
                        for line in lines:
                            message = _json_object(line)
                            reply_id = message.get("id") if message is not None else None
                            if type(reply_id) is int and reply_id in wanted:
                                replies[reply_id] = message
            except OSError as exc:
                raise UsageError(f"`codex app-server` failed: {exc}") from exc
            finally:
                _stop_app_server(process)
    return replies


def _stop_app_server(process: subprocess.Popen) -> None:
    with suppress(OSError):
        process.stdin.close()  # type: ignore[union-attr]
    try:
        process.wait(timeout=_APP_SERVER_EXIT_SECONDS)
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    with suppress(OSError):
        process.stdout.close()  # type: ignore[union-attr]


def load_codex_usage(binary: str) -> ProviderUsage | None:
    replies = _app_server_replies(binary, USAGE_COMMAND_TIMEOUT_SECONDS)
    return parse_codex_usage(replies[_ACCOUNT_ID], replies[_LIMITS_ID])


def load_gemini_usage(binary: str) -> ProviderUsage | None:
    if sys.platform != "darwin":
        return None
    return parse_agy_usage(run_catalog_command([binary, "usage", "--json"]))


def parse_deepseek_balance(payload: dict) -> ProviderUsage:
    """What is left of the prepaid balance, from ``GET /user/balance``."""
    available, balances = payload.get("is_available"), payload.get("balance_infos")
    try:
        amounts = [f"{info['total_balance']} {info['currency']}" for info in balances]
    except (TypeError, KeyError) as exc:
        raise UsageError("DeepSeek returned an unreadable balance") from exc
    if type(available) is not bool:
        raise UsageError("DeepSeek did not say whether the balance is available")
    return ProviderUsage(balance=", ".join(amounts) or None, limit_reached=not available)


def load_deepseek_usage() -> ProviderUsage | None:
    if not deepseek.has_key():
        return None
    try:
        return parse_deepseek_balance(deepseek.get_json("/user/balance"))
    except deepseek.DeepSeekError as exc:
        raise UsageError(str(exc)) from exc


def _resets(window: UsageWindow) -> str:
    return f" (resets {window.resets_at})" if window.resets_at else ""


@dataclass(frozen=True)
class UsageReading:
    """A cached reading and when it was taken, on the service's clock."""

    usage: ProviderUsage | None
    taken_at: float


class UsageService:
    """Cache each provider's usage and refuse runs whose limit is used up.

    Lock order: a caller holding the runner's registry lock may take
    ``_lock``, never ``_loading``; nothing here takes the runner's.
    """

    def __init__(
        self,
        loaders: dict[Provider, Callable[[], ProviderUsage | None]],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._loaders = loaders
        self._clock = clock
        self._cache: dict[Provider, tuple[float, ProviderUsage | None]] = {}
        self._lock = Lock()
        self._loading = {provider: Lock() for provider in loaders}

    def get(self, provider: Provider) -> ProviderUsage | None:
        """The provider's usage, or None when it has no limits to report. Never raises."""
        if provider not in self._loaders:
            return None
        with self._loading[provider]:
            with self._lock:
                cached = self._cache.get(provider)
                if cached is not None and self._clock() - cached[0] < USAGE_TTL_SECONDS:
                    return cached[1]
            return self._load(provider)

    def reading(self, provider: Provider) -> UsageReading | None:
        """The cached reading while it is fresh, else None. Never loads, so it never blocks for long."""
        with self._lock:
            cached = self._cache.get(provider)
            if cached is not None and self._clock() - cached[0] < USAGE_TTL_SECONDS:
                return UsageReading(cached[1], cached[0])
        return None

    def refresh(self, provider: Provider) -> ProviderUsage | None:
        """A fresh reading, cached however fresh the last one was. Never raises."""
        if provider not in self._loaders:
            return None
        with self._loading[provider]:
            return self._load(provider)

    def forget(self, provider: Provider) -> None:
        """Drop the cached reading, so the next one is taken anew."""
        with self._lock:
            self._cache.pop(provider, None)

    def _load(self, provider: Provider) -> ProviderUsage | None:
        """Read and cache the provider's usage; the caller holds its ``_loading`` lock."""
        try:
            usage = self._loaders[provider]()
        except (UsageError, CatalogError, OSError, ValueError) as exc:
            usage = ProviderUsage(error=str(exc))
        with self._lock:
            self._cache[provider] = (self._clock(), usage)
        return usage

    def check(
        self,
        provider: Provider,
        *,
        premium_model: str | None = None,
        alternatives: Sequence[str] = (),
        allow_premium: bool = False,
    ) -> list[str]:
        """Warnings for a run on ``provider``; an InvocationValidationError when its limit is used up.

        ``premium_model`` names the provider's premium model when the run
        asks for it: under ``PREMIUM_USAGE_PERCENT`` left in any window, that
        is refused too, pointing at ``alternatives``, unless ``allow_premium``.
        """
        usage = self.get(provider)
        if usage is None:
            return []
        name = provider.label
        prepaid = provider is Provider.DEEPSEEK
        if usage.error is not None:
            what = "balance" if prepaid else "usage limits"
            return [f"Dobby could not read {name}'s {what} ({usage.error}), so it started the run unchecked."]
        if usage.limit_reached and prepaid:
            left = f" ({usage.balance} left)" if usage.balance else ""
            raise InvocationValidationError(
                f"{name}'s prepaid balance is used up{left}, so Dobby did not start the run. Top up at "
                f"{deepseek.TOP_UP_URL} or use another provider."
            )
        if usage.limit_reached:
            resets = "".join(
                f" The {window.window} limit resets at {window.resets_at}."
                for window in usage.windows
                if window.remaining_percent == 0 and window.resets_at
            )
            raise InvocationValidationError(
                f"{name}'s usage limit is used up, so Dobby did not start the run.{resets} Use another "
                "provider or wait; list_models shows each provider's remaining usage."
            )
        warnings = [
            f"{name} has {window.remaining_percent}% of its {window.window} usage limit left{_resets(window)}; "
            "a long run may stop when it runs out."
            for window in usage.windows
            if window.remaining_percent < LOW_USAGE_PERCENT
        ]
        low = [window for window in usage.windows if window.remaining_percent < PREMIUM_USAGE_PERCENT]
        if premium_model is None or not low:
            return warnings
        left = " and ".join(f"{window.remaining_percent}% of its {window.window}" for window in low)
        if allow_premium:
            return [
                *warnings,
                f"{name} has {left} usage limit left; {premium_model}, its premium model, ran because "
                "allow_premium was set.",
            ]
        options = " or ".join(f"`{model}`" for model in alternatives)
        instead = (
            f"Use {options} instead"
            if options
            else "Use a model list_models does not mark premium, another provider, or wait for the limit to reset"
        )
        raise InvocationValidationError(
            f"{name} has {left} usage limit left, so Dobby did not start `{premium_model}`, its premium model, "
            f"which spends the limit fastest. {instead}. Pass allow_premium=true only if the user asked for "
            f"`{premium_model}` or a cheaper model already fell short on this task."
        )
