"""DeepSeek's API as Dobby uses it: the key, the model on offer, the balance, the prices, and Codex's settings for it.

The reasons behind this module are in ``docs/internals/deepseek.md``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re

import httpx2

from dobby_subagent_mcp.models import TokenUsage

API_URL = "https://api.deepseek.com"
KEYS_URL = "https://platform.deepseek.com/api_keys"
TOP_UP_URL = "https://platform.deepseek.com/top_up"
KEY_VARIABLE = "DEEPSEEK_API_KEY"
MINIMUM_CODEX_VERSION = (0, 179, 0)
MODEL = "deepseek-flash"
CODEX_PROVIDER_ID = "dobby_deepseek"
CODEX_MODELS_PATH = Path(__file__).resolve().parent / "assets" / "deepseek" / "codex-models.json"
REQUEST_TIMEOUT_SECONDS = 5.0
OFF_PEAK_USD_PER_MILLION = {"cached_input": 0.003, "input": 0.15, "output": 0.60}
PEAK_MULTIPLIER = 2
PEAK_HOURS_UTC = ((1, 4), (6, 10))
_KEY_RE = re.compile(r"[\x21-\x7e]+")
logging.getLogger("httpx2").setLevel(logging.WARNING)


class DeepSeekError(RuntimeError):
    """DeepSeek cannot be used as things stand: no key, or one it rejects."""


class DeepSeekUnreachable(DeepSeekError):
    """DeepSeek's API gave no usable answer; the key may still be good."""


def has_key() -> bool:
    return bool(os.environ.get(KEY_VARIABLE, "").strip())


def api_key() -> str:
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if not key:
        raise DeepSeekError(
            f"{KEY_VARIABLE} is not set in the environment Dobby started in. Create a key at {KEYS_URL}, set it "
            "there, and restart the MCP client"
        )
    if not _KEY_RE.fullmatch(key):
        raise DeepSeekError(f"{KEY_VARIABLE} holds spaces or characters no key has; copy it again from {KEYS_URL}")
    return key


def get_json(path: str) -> dict:
    """The JSON object a free, read-only endpoint of DeepSeek's API returns."""
    headers = {"Authorization": f"Bearer {api_key()}", "Accept": "application/json"}
    try:
        response = httpx2.get(f"{API_URL}{path}", headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        if response.status_code == 401:
            raise DeepSeekError(f"DeepSeek rejected {KEY_VARIABLE}; check the key at {KEYS_URL}")
        if response.status_code != 200:
            raise DeepSeekUnreachable(f"DeepSeek answered {path} with HTTP {response.status_code}")
        payload = response.json()
    except (httpx2.HTTPError, ValueError, OSError, ImportError) as exc:
        raise DeepSeekUnreachable(f"DeepSeek did not answer {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DeepSeekUnreachable(f"DeepSeek answered {path} with something other than a JSON object")
    return payload


def codex_models_text() -> str:
    return CODEX_MODELS_PATH.read_text(encoding="utf-8")


def codex_overrides(models_path: Path) -> list[str]:
    """The ``-c`` values that point one ``codex exec`` run at DeepSeek and change nothing in the user's config."""
    provider = ",".join(
        f"{name}={json.dumps(value)}"
        for name, value in (
            ("name", "DeepSeek"),
            ("base_url", API_URL),
            ("wire_api", "responses"),
            ("env_key", KEY_VARIABLE),
        )
    )
    return [
        f"model_provider={json.dumps(CODEX_PROVIDER_ID)}",
        f"model_providers.{CODEX_PROVIDER_ID}={{{provider}}}",
        f"model_catalog_json={json.dumps(str(models_path))}",
    ]


def is_peak(moment: datetime) -> bool:
    """Whether DeepSeek bills ``moment`` at its peak price; Chinese public holidays, billed off-peak, are not known."""
    utc = moment.astimezone(timezone.utc)
    return utc.weekday() < 5 and any(start <= utc.hour < end for start, end in PEAK_HOURS_UTC)


def estimated_cost_usd(tokens: TokenUsage, moment: datetime) -> float:
    prices = OFF_PEAK_USD_PER_MILLION
    uncached = max(0, tokens.input_tokens - tokens.cached_input_tokens)
    cost = (
        uncached * prices["input"]
        + tokens.cached_input_tokens * prices["cached_input"]
        + tokens.output_tokens * prices["output"]
    ) / 1_000_000
    return round(cost * (PEAK_MULTIPLIER if is_peak(moment) else 1), 4)


def explain_error(message: str) -> str:
    """A failed run's error, with what to do about a rejected key or an empty balance."""
    lowered = message.lower()
    if "402 payment required" in lowered or "insufficient balance" in lowered:
        return f"{message} [Dobby] The DeepSeek balance is used up. Top up at {TOP_UP_URL}, then retry."
    if "401 unauthorized" in lowered or "authentication fails" in lowered:
        return f"{message} [Dobby] DeepSeek rejected {KEY_VARIABLE}. Check the key at {KEYS_URL}."
    return message
