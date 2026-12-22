"""Live model catalogs, read from each worker CLI, or from DeepSeek's API.

Dobby carries no model list but DeepSeek's one model. Every other model and
effort level comes from the CLI that will run it, so a new release needs no
Dobby change. Only the newest
models are offered: one the same catalog lists in a newer version, or that the
CLI itself calls legacy, is not. The "suggested" model
comes from the user's own CLI settings, falling back to the catalog's ordering,
and is never the premium model while another is offered.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import tempfile
from threading import Lock, Thread
import time
from typing import NamedTuple

from dobby_subagent_mcp import claude_cli, deepseek
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import PROVIDER_REASONING_EFFORTS, Provider
from dobby_subagent_mcp.paths import parse_toml_config, read_user_config, user_codex_config_path


CATALOG_TTL_SECONDS = 600.0
CATALOG_COMMAND_TIMEOUT_SECONDS = 30.0
EXCHANGE_EXIT_SECONDS = 2.0
# How long server startup waits for the catalogs it advertises in its
# instructions. A provider still loading is named as such; its load finishes
# in the background and fills the cache list_models reads.
STARTUP_CATALOG_TIMEOUT_SECONDS = 10.0
_GEMINI_LINE_RE = re.compile(r"^(?P<slug>[a-z0-9][a-z0-9.\-]*)\s+(?P<label>\S.*?)\s*$")
_GEMINI_EFFORT_SUFFIX_RE = re.compile(r"^(?P<family>.+)-(?P<effort>minimal|low|medium|high|xhigh|max|ultra)$")
_GEMINI_LABEL_EFFORT_RE = re.compile(r"^(?P<name>.*?)\s*\([^()]*\)$")
_EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")
# A model slug that names its version, such as gpt-6.2-sol or gemini-4-neon:
# a maker prefix, a dotted version, then the model line, which a slug such as
# gpt-5.5 leaves out.
_VERSIONED_SLUG_RE = re.compile(r"^(?P<prefix>[a-z]+)-(?P<version>\d+(?:\.\d+)*)(?:-(?P<line>[a-z][a-z0-9-]*))?$")
_CLAUDE_SLUG_RE = re.compile(
    r"^(?P<prefix>claude)-(?P<line>[a-z]+)-(?P<version>\d{1,2}(?:-\d{1,2})*)(?:-\d{8})?$"
)
# The Codex levels Dobby offers: the ones that only set how deeply one worker
# reasons. Codex also lists modes as efforts, so a level not named here stays
# out until someone has checked what it does. `ultra` is "Maximum reasoning
# with automatic task delegation": it runs at the catalog's multi-agent effort
# (xhigh, below max) and lets the model spawn subagents of its own, which a
# multi-agent review's evidence check rejects as unexpected children.
# `persistent` (gpt-6.3-astra) keeps working on one request for hours, past
# any Dobby timeout.
_OFFERED_CODEX_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
# What each Gemini model is for, from Google's "Choosing a model" guide
# (aistudio.google.com/docs/choosing-a-model, December 2026). `agy models`
# gives only display names. Named by line, so a new version keeps its note. A
# note never decides what is offered: a model without one is listed as usual,
# and a note for a line agy no longer lists is never shown.
_GEMINI_LINE_PURPOSES = {
    "hydrogen": "Fastest and cheapest, Google's choice for everyday coding and routine edits.",
    "neon": (
        "Deeper reasoning than Hydrogen and faster than Carbon, for complex work such as multi-file "
        "refactoring and repository-wide debugging."
    ),
    "carbon": (
        "Slowest and most thorough, for long, deep work such as security audits and "
        "deep research, or when Neon gets stuck."
    ),
}
# Each provider's premium model line: its most capable model, which spends the
# usage limits fastest. Named by line, so a new version (gpt-6.4-astra) is
# covered. A line renamed in a new generation is covered for Codex by its
# description; a renamed Gemini line is not premium until named here, since
# `agy models` describes nothing.
_PREMIUM_LINES = {
    Provider.CODEX: frozenset({"astra"}),
    Provider.GEMINI: frozenset({"carbon"}),
    Provider.CLAUDE: frozenset({"fable"}),
}
# How Codex has described every premium model at its launch, and no other one
# (its stable releases from 0.132 to 0.177.3). It adds to the lines above: the
# wording was dropped from gpt-6-astra while that was still the top model.
_CODEX_PREMIUM_DESCRIPTION = "our most capable"

_DEEPSEEK_PURPOSE = (
    "Low-cost model for everyday coding, research and reverse engineering, paid per token from a prepaid balance."
)


class _Slug(NamedTuple):
    prefix: str
    version: tuple[int, ...]
    line: str


def _versioned(model: str) -> _Slug | None:
    """The maker, version and line a model's slug names; None for a slug without a version.

    Claude puts the line first, then a dashed version and sometimes a date: ``claude-haiku-4-5-20251001``.
    """
    match = _CLAUDE_SLUG_RE.match(model) or _VERSIONED_SLUG_RE.match(model)
    if match is None:
        return None
    version = tuple(int(part) for part in re.split(r"[.-]", match["version"]))
    return _Slug(match["prefix"], version, match["line"] or "")


def is_premium(provider: Provider, option: ModelOption) -> bool:
    """Whether ``option`` is ``provider``'s premium model, which low usage refuses."""
    slug = _versioned(option.model)
    if slug is not None and slug.line in _PREMIUM_LINES.get(provider, frozenset()):
        return True
    return provider is Provider.CODEX and option.description.lower().startswith(_CODEX_PREMIUM_DESCRIPTION)


def _suggested(provider: Provider, options: tuple[ModelOption, ...], configured: str | None) -> str:
    """The user's configured model, else the first listed; a premium one only when nothing else is offered.

    Callers are told to use the suggested model for most work, so suggesting
    the premium model would spend usage fastest on routine runs.
    """
    names = [option.model for option in options]
    candidates = [option.model for option in options if not is_premium(provider, option)] or names
    return configured if configured in candidates else candidates[0]


class CatalogError(RuntimeError):
    """A provider's catalog could not be read or understood."""


@dataclass(frozen=True)
class ModelOption:
    model: str
    efforts: tuple[str, ...]
    description: str
    # What the model is for, when anything says: Codex's own description, or
    # Google's guidance for a Gemini model. Empty when nothing does.
    purpose: str = ""


@dataclass(frozen=True)
class Catalog:
    provider: Provider
    models: tuple[ModelOption, ...]
    suggested_model: str
    # Models the CLI still lists that a newer one in the same catalog replaces.
    older_models: frozenset[str] = frozenset()
    # Why a newer model may be missing from this catalog, when something in it says so.
    update_hint: str | None = None

    def find(self, model: str) -> ModelOption | None:
        return next((option for option in self.models if option.model == model), None)

    def non_premium_models(self) -> list[str]:
        """The models low usage never refuses, the suggested one first."""
        names = [option.model for option in self.models if not is_premium(self.provider, option)]
        return sorted(names, key=lambda name: name != self.suggested_model)

    def describe(self) -> str:
        parts = []
        for option in self.models:
            marker = " (suggested)" if option.model == self.suggested_model else ""
            if is_premium(self.provider, option):
                marker += " (premium)"
            purpose = f": {option.purpose.rstrip('.')}" if option.purpose else ""
            parts.append(f"{option.model}{marker} [{', '.join(option.efforts)}]{purpose}")
        return f"{self.provider.value}: " + "; ".join(parts)


def _replaced_by_newer(provider: Provider, options: Iterable[ModelOption]) -> set[str]:
    """The models a newer one in the same catalog replaces.

    A slug such as ``gpt-6.1-sol`` or ``gemini-4-neon`` names a version and a
    model line. It is replaced when the catalog lists a newer version of the
    same line (``gpt-6.2-sol``), or a newer major version under the same
    prefix (``gpt-6-sol`` replaces every everyday ``gpt-5.x``), since lines are
    renamed between generations. A new major version replaces premium models
    only with a premium one and the rest only with another that is not: a
    generation can start with either (gpt-6-astra came 19 days before
    gpt-6-sol), and the other kind must stay on offer until its own successor
    ships. A slug without a version is never replaced. Claude's lines (Opus,
    Sonnet, Haiku) keep their names and reach a new major version apart, so
    there only a newer version of the same line counts.
    """
    parsed: dict[str, tuple[str, tuple[int, ...], str, bool]] = {}
    for option in options:
        slug = _versioned(option.model)
        if slug is not None:
            parsed[option.model] = (*slug, is_premium(provider, option))
    newest_line: dict[tuple[str, str], tuple[int, ...]] = {}
    newest_major: dict[tuple[str, bool], int] = {}
    for prefix, version, line, premium in parsed.values():
        newest_line[(prefix, line)] = max(newest_line.get((prefix, line), version), version)
        newest_major[(prefix, premium)] = max(newest_major.get((prefix, premium), version[0]), version[0])
    return {
        model
        for model, (prefix, version, line, premium) in parsed.items()
        if version < newest_line[(prefix, line)]
        or (provider is not Provider.CLAUDE and version[0] < newest_major[(prefix, premium)])
    }


def _newer_than_listed(model: str, catalog: Catalog) -> bool:
    """Whether ``model`` names a newer version of its line than ``catalog`` lists, or of its maker's models."""
    wanted = _versioned(model)
    if wanted is None:
        return False
    listed = [slug for option in catalog.models if (slug := _versioned(option.model)) is not None]
    same_maker = [slug for slug in listed if slug.prefix == wanted.prefix]
    same_line = [slug for slug in same_maker if slug.line == wanted.line]
    versions = [slug.version for slug in same_line or same_maker]
    return bool(versions) and wanted.version > max(versions)


def _described_as_older(option: ModelOption) -> bool:
    """Whether Codex's own description retires ``option``.

    "Legacy" always does. "Previous generation" does so only for a slug
    ``_replaced_by_newer`` cannot compare: OpenAI relabels a model the day its
    successor ships, but lists the successor only to a CLI new enough to run
    it, so on an older CLI the relabelled model is still the newest there is.
    """
    return option.description.lower().startswith("legacy") or (
        _described_as_previous(option) and _VERSIONED_SLUG_RE.match(option.model) is None
    )


def _described_as_previous(option: ModelOption) -> bool:
    return option.description.lower().startswith("previous generation")


def _codex_update_hint(options: Iterable[ModelOption]) -> str | None:
    """Say that a newer model may exist when Codex calls one still on offer previous-generation.

    Its successor is missing from the same catalog, so the CLI is too old to
    be told of it, or the account may not use it: the newest Sol and Astra
    open to a free plan are previous-generation ones.
    """
    relabelled = [f"`{option.model}`" for option in options if _described_as_previous(option)]
    if not relabelled:
        return None
    return (
        f"Codex describes {', '.join(relabelled)} as previous-generation but lists no successor: the installed "
        "codex CLI may be too old for it, or the plan may not include it. Updating the codex CLI may add it."
    )


def _newest(
    options: tuple[ModelOption, ...], older: set[str]
) -> tuple[tuple[ModelOption, ...], frozenset[str]]:
    """``options`` without the ``older`` ones, unless that would leave none."""
    current = tuple(option for option in options if option.model not in older)
    if not current:
        return options, frozenset()
    return current, frozenset(older)


def _ordered_efforts(efforts: set[str] | list[str]) -> tuple[str, ...]:
    unique = list(dict.fromkeys(efforts))
    return tuple(
        sorted(unique, key=lambda e: _EFFORT_ORDER.index(e) if e in _EFFORT_ORDER else len(_EFFORT_ORDER))
    )


def _codex_priority_key(entry: dict) -> tuple[int, float]:
    """Numeric priorities first, ascending; missing or non-numeric ones last."""
    priority = entry.get("priority")
    if isinstance(priority, (int, float)) and not isinstance(priority, bool):
        return (0, priority)
    return (1, 0.0)


def parse_codex_catalog(payload: str, configured_model: str | None = None) -> Catalog:
    """Parse the JSON printed by ``codex debug models``."""
    try:
        entries = json.loads(payload)["models"]
        listed = [entry for entry in entries if entry.get("visibility") != "hide"]
        listed.sort(key=_codex_priority_key)
        options = tuple(
            ModelOption(
                model=str(entry["slug"]),
                efforts=_ordered_efforts(
                    [
                        effort
                        for level in entry["supported_reasoning_levels"]
                        if (effort := str(level["effort"])) in _OFFERED_CODEX_EFFORTS
                    ]
                ),
                description=str(entry.get("description") or ""),
                purpose=str(entry.get("description") or ""),
            )
            for entry in listed
        )
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise CatalogError(f"Unrecognised `codex debug models` output: {type(exc).__name__}: {exc}") from exc
    if not options:
        raise CatalogError("`codex debug models` listed no visible models")
    older = _replaced_by_newer(Provider.CODEX, options) | {
        option.model for option in options if _described_as_older(option)
    }
    options, older_models = _newest(options, older)
    return Catalog(
        Provider.CODEX,
        options,
        _suggested(Provider.CODEX, options, configured_model),
        older_models,
        _codex_update_hint(options),
    )


def _gemini_purpose(family: str) -> str:
    match = _VERSIONED_SLUG_RE.match(family)
    return _GEMINI_LINE_PURPOSES.get(match["line"] or "", "") if match is not None else ""


def parse_gemini_catalog(payload: str, configured_label: str | None = None) -> Catalog:
    """Parse the two-column text printed by ``agy models``.

    Each Gemini model appears once per effort as ``<family>-<effort>``. Entries
    without an effort suffix are orchestrators that run their own subagents,
    and non-Gemini models are not offered. The format is plain text, so any
    line that does not fit is an error, not something to skip over.
    """
    efforts: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    label_families: dict[str, str] = {}
    for raw in payload.splitlines():
        line = raw.strip()
        if not line or line.startswith("Fetching "):
            continue
        match = _GEMINI_LINE_RE.match(line)
        if match is None:
            raise CatalogError(f"Unrecognised `agy models` line: {line!r}")
        slug, label = match["slug"], match["label"]
        suffix = _GEMINI_EFFORT_SUFFIX_RE.match(slug)
        if suffix is None or not slug.startswith("gemini-"):
            continue
        family = suffix["family"]
        efforts.setdefault(family, []).append(suffix["effort"])
        named = _GEMINI_LABEL_EFFORT_RE.match(label)
        labels.setdefault(family, named["name"] if named else label)
        label_families[label] = family
    if not efforts:
        raise CatalogError("`agy models` listed no Gemini models with effort levels")
    listed = tuple(
        ModelOption(
            model=family,
            efforts=_ordered_efforts(levels),
            description=labels[family],
            purpose=_gemini_purpose(family),
        )
        for family, levels in efforts.items()
    )
    options, older_models = _newest(listed, _replaced_by_newer(Provider.GEMINI, listed))
    configured = label_families.get(configured_label or "")
    return Catalog(Provider.GEMINI, options, _suggested(Provider.GEMINI, options, configured), older_models)


def _configured_codex_model() -> str | None:
    config = user_codex_config_path()
    payload, _issue = parse_toml_config(read_user_config(config), str(config))
    value = payload.get("model") if payload is not None else None
    return value if isinstance(value, str) else None


def _configured_gemini_label() -> str | None:
    settings = Path("~/.gemini/antigravity-cli/settings.json").expanduser()
    read = read_user_config(settings)
    if read.data is None:
        return None
    try:
        value = json.loads(read.data.decode("utf-8")).get("model")
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        return None
    return value if isinstance(value, str) else None


# Catalog CLIs running right now. They run in threads that cannot be
# cancelled, so a server shutting down kills them instead of waiting.
_probes: set[subprocess.Popen] = set()
_probes_lock = Lock()


def _running_probes() -> list[subprocess.Popen]:
    with _probes_lock:
        return list(_probes)


def kill_catalog_probes() -> None:
    """Kill every catalog or usage CLI still running; its caller then sees an error."""
    for process in _running_probes():
        with suppress(OSError):
            process.kill()


@contextmanager
def tracked_probe(process: subprocess.Popen) -> Iterator[None]:
    """Let a server shutting down kill ``process`` while it runs."""
    with _probes_lock:
        _probes.add(process)
    try:
        yield
    finally:
        with _probes_lock:
            _probes.discard(process)


def run_catalog_command(argv: list[str]) -> str:
    """Run a catalog command from a fresh empty private directory.

    Never the server's cwd, which is usually the user's repository: ``agy``
    starts MCP servers its workspace declares, outside any sandbox.
    """
    spelled = " ".join(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="dobby-catalog-", ignore_cleanup_errors=True) as neutral:
            process = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=neutral,
            )
            with tracked_probe(process):
                try:
                    stdout, stderr = process.communicate(timeout=CATALOG_COMMAND_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CatalogError(f"Could not run `{spelled}`: {exc}") from exc
    if process.returncode != 0:
        detail = (stderr.strip() or stdout.strip()).splitlines()[-1:] or ["no output"]
        raise CatalogError(f"`{spelled}` exited {process.returncode}: {detail[0]}")
    return stdout


def load_codex_catalog(binary: str) -> Catalog:
    return parse_codex_catalog(run_catalog_command([binary, "debug", "models"]), _configured_codex_model())


def load_gemini_catalog(binary: str) -> Catalog:
    if sys.platform != "darwin":
        raise CatalogError("the gemini provider is macOS only")
    return parse_gemini_catalog(run_catalog_command([binary, "models"]), _configured_gemini_label())


def parse_deepseek_catalog(listing: dict | None) -> Catalog:
    """The one DeepSeek model Dobby offers, as ``GET /models`` describes it.

    Without a listing, or for what it leaves out, Codex's settings for the
    model that ship with Dobby stand in.
    """
    settings = json.loads(deepseek.codex_models_text())["models"][0]
    entries = listing.get("data") if listing is not None else []
    if not isinstance(entries, list):
        raise CatalogError("DeepSeek's model list has no `data` list")
    listed = next(
        (entry for entry in entries if isinstance(entry, dict) and entry.get("id") == deepseek.MODEL), None
    )
    entry = listed or {}
    effort = entry.get("effort")
    levels = effort.get("supported_levels") if isinstance(effort, dict) else None
    if not isinstance(levels, list) or not levels:
        levels = [level["effort"] for level in settings["supported_reasoning_levels"]]
    offered = _ordered_efforts([level for level in map(str, levels) if level in _OFFERED_CODEX_EFFORTS])
    if not offered:
        raise CatalogError(f"DeepSeek lists no effort level Dobby knows for `{deepseek.MODEL}`")
    name = " ".join(filter(None, (str(entry.get("name") or settings["display_name"]), _deepseek_release(entry))))
    return Catalog(
        Provider.DEEPSEEK,
        (ModelOption(deepseek.MODEL, offered, name, f"{name}. {_DEEPSEEK_PURPOSE}"),),
        deepseek.MODEL,
        update_hint=(
            f"DeepSeek's own model list no longer names `{deepseek.MODEL}`; Dobby may need an update."
            if listing is not None and listed is None
            else None
        ),
    )


def _deepseek_release(entry: dict) -> str | None:
    """The dated release DeepSeek's own CLI shows beside the model's name, such as ``1214``."""
    value: object = entry
    for key in ("client_metadata", "deepseek-harness", "badge", "text"):
        value = value.get(key) if isinstance(value, dict) else None
    return f"({value})" if isinstance(value, str) and value.strip() else None


def load_deepseek_catalog() -> Catalog:
    try:
        listing = deepseek.get_json("/models")
    except deepseek.DeepSeekUnreachable:
        listing = None
    except deepseek.DeepSeekError as exc:
        raise CatalogError(str(exc)) from exc
    return parse_deepseek_catalog(listing)


def exchange(
    argv: list[str],
    requests: bytes,
    wanted: Collection[object],
    reply_id: Callable[[dict], object],
    *,
    name: str,
    timeout: float,
    env: dict[str, str] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[object, dict]:
    """The replies ``argv`` prints to ``requests``, by ``reply_id``, once every ``wanted`` one is in.

    Run from a fresh empty directory, never the server's cwd, like the
    catalog commands. stdin closes once the replies are in, or the time is
    up; the process then has ``EXCHANGE_EXIT_SECONDS`` to exit before it is
    killed with its process group.
    """
    replies: dict[object, dict] = {}
    with tempfile.TemporaryDirectory(prefix="dobby-usage-", ignore_cleanup_errors=True) as neutral:
        try:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=neutral,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            raise CatalogError(f"Could not run `{name}`: {exc}") from exc
        assert process.stdin is not None
        assert process.stdout is not None
        with tracked_probe(process):
            try:
                process.stdin.write(requests)
                process.stdin.flush()
                deadline = clock() + timeout
                pending = b""
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while any(wanted_id not in replies for wanted_id in wanted):
                        remaining = deadline - clock()
                        if remaining <= 0:
                            raise CatalogError(f"`{name}` did not answer within {timeout:g} seconds")
                        if not selector.select(remaining):
                            continue
                        chunk = os.read(process.stdout.fileno(), 65536)
                        if not chunk:
                            raise CatalogError(f"`{name}` exited before answering")
                        *lines, pending = (pending + chunk).split(b"\n")
                        for message in filter(None, map(_json_object, lines)):
                            found = reply_id(message)
                            if found in wanted:
                                replies[found] = message
            except OSError as exc:
                raise CatalogError(f"`{name}` failed: {exc}") from exc
            finally:
                _stop_exchange(process)
    return replies


def _json_object(line: bytes) -> dict | None:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def _stop_exchange(process: subprocess.Popen) -> None:
    with suppress(OSError):
        process.stdin.close()  # type: ignore[union-attr]
    try:
        process.wait(timeout=EXCHANGE_EXIT_SECONDS)
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    with suppress(OSError):
        process.stdout.close()  # type: ignore[union-attr]


def claude_reply(binary: str, subtype: str, *, timeout: float) -> dict:
    """Claude Code's answer to one SDK control request, which spends nothing."""
    name = f"claude {subtype}"
    replies = exchange(
        [binary, *claude_cli.PROBE_ARGUMENTS],
        claude_cli.control_requests(*dict.fromkeys(("initialize", subtype))),
        (subtype,),
        claude_cli.control_reply_id,
        name=name,
        timeout=timeout,
        env=claude_cli.environment(),
    )
    response = replies[subtype]["response"]
    answer = response.get("response")
    if response.get("subtype") != "success" or not isinstance(answer, dict):
        raise CatalogError(f"`{name}` failed: {response.get('error') or 'no answer'}")
    return answer


def parse_claude_catalog(reply: dict, configured_model: str | None = None) -> Catalog:
    """The models Claude Code offers this sign-in, from its ``initialize`` reply.

    Each is listed under an alias (``opus``) and the id it stands for, and Dobby offers the id: an alias moves
    to the next release. A ``[1m]`` variant of a model and one without effort levels are left out. Now and then
    the reply is a short list, with the release in the description instead of the name; both read the same here.
    """
    aliases: dict[str, str] = {}
    listed: dict[str, ModelOption] = {}
    try:
        for entry in reply["models"]:
            alias = str(entry["value"])
            model = aliases[alias] = str(entry.get("resolvedModel") or alias)
            efforts = _ordered_efforts([str(level) for level in entry.get("supportedEffortLevels") or ()])
            if alias == "default" or model.endswith("]") or not efforts:
                continue
            name, about = str(entry["displayName"]), str(entry.get("description") or "").split(" \u00b7 ")
            told = about if about[0].startswith(name) else [name, *about]
            listed.setdefault(model, ModelOption(model, efforts, told[0], ". ".join(filter(None, told))))
    except (KeyError, TypeError, AttributeError) as exc:
        raise CatalogError(f"Unrecognised model list from Claude Code: {type(exc).__name__}: {exc}") from exc
    if not listed:
        raise CatalogError("Claude Code listed no models with effort levels")
    offered = tuple(listed.values())
    options, older_models = _newest(offered, _replaced_by_newer(Provider.CLAUDE, offered))
    configured = aliases.get(configured_model or "default", configured_model)
    return Catalog(Provider.CLAUDE, options, _suggested(Provider.CLAUDE, options, configured), older_models)


def _configured_claude_model() -> str | None:
    read = read_user_config(claude_cli.config_dir() / "settings.json")
    if read.data is None:
        return None
    try:
        value = json.loads(read.data).get("model")
    except (ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else None


def load_claude_catalog(binary: str) -> Catalog:
    reply = claude_reply(binary, "initialize", timeout=CATALOG_COMMAND_TIMEOUT_SECONDS)
    return parse_claude_catalog(reply, _configured_claude_model())


class CatalogService:
    """Cache each provider's catalog and validate callers' choices against it."""

    def __init__(
        self,
        loaders: dict[Provider, Callable[[], Catalog]],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._loaders = loaders
        self._clock = clock
        self._cache: dict[Provider, tuple[float, Catalog]] = {}
        self._lock = Lock()
        # One load per provider at a time: a caller arriving mid-load waits
        # for that load's result instead of starting another CLI.
        self._loading = {provider: Lock() for provider in loaders}

    @property
    def providers(self) -> tuple[Provider, ...]:
        return tuple(self._loaders)

    def get(self, provider: Provider) -> Catalog:
        with self._loading[provider]:
            with self._lock:
                cached = self._cache.get(provider)
                if cached is not None and self._clock() - cached[0] < CATALOG_TTL_SECONDS:
                    return cached[1]
            catalog = self._loaders[provider]()
            with self._lock:
                self._cache[provider] = (self._clock(), catalog)
            return catalog

    def is_premium(self, provider: Provider, model: str) -> bool:
        """Whether ``model`` is the provider's premium model; by its name alone when the catalog cannot be read."""
        try:
            option = self.get(provider).find(model)
        except CatalogError:
            option = None
        return is_premium(provider, option or ModelOption(model, (), ""))

    def _describe_one(self, provider: Provider) -> str:
        try:
            return self.get(provider).describe()
        except CatalogError as exc:
            return f"{provider.value}: unavailable ({exc})"

    def describe(self) -> str:
        return "\n".join(self._describe_one(provider) for provider in self.providers)

    def describe_at_startup(self, timeout_seconds: float = STARTUP_CATALOG_TIMEOUT_SECONDS) -> str:
        """Describe every provider, loading all of them at once for at most ``timeout_seconds``.

        A provider not ready by then is named as still loading, with a pointer
        to list_models; its load carries on in a daemon thread and fills the
        cache.
        """
        described: dict[Provider, str] = {}
        guard = Lock()

        def load(provider: Provider) -> None:
            line = self._describe_one(provider)
            with guard:
                described[provider] = line

        threads = [
            Thread(target=load, args=(provider,), name=f"dobby-catalog-{provider.value}", daemon=True)
            for provider in self.providers
        ]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + timeout_seconds
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        with guard:
            return "\n".join(
                described.get(
                    provider,
                    f"{provider.value}: still loading when the server started; call list_models for its options",
                )
                for provider in self.providers
            )

    def resolve_provider(self, provider: str, *, show_options: bool) -> Provider:
        """The configured provider named ``provider``, or a validation error saying why not."""
        try:
            chosen: Provider | None = Provider(provider)
        except ValueError:
            chosen = None
        if chosen is not None and chosen in self._loaders:
            return chosen
        problem = (
            f"Unknown provider `{provider}`"
            if chosen is None
            else f"Provider `{provider}` is not available in this server"
        )
        known = ", ".join(f"`{p.value}`" for p in self.providers)
        options = f" Options:\n{self.describe()}" if show_options else ""
        raise InvocationValidationError(f"{problem}. Choose one of {known}.{options}")

    def choose(
        self,
        provider: str | None,
        model: str | None,
        reasoning_effort: str | None,
        *,
        default_effort: str,
    ) -> tuple[Provider, str, str]:
        """Validate one caller's choice. Nothing is inferred or substituted.

        ``default_effort`` is the calling tool's default, checked against the
        model's levels when the caller passed no effort; a provider with a
        default of its own uses that instead.
        """
        known = ", ".join(f"`{p.value}`" for p in self.providers)
        if not provider:
            raise InvocationValidationError(
                f"provider is required. Choose one of {known}, then a model. Options:\n{self.describe()}"
            )
        chosen = self.resolve_provider(provider, show_options=True)
        try:
            catalog = self.get(chosen)
        except CatalogError as exc:
            raise InvocationValidationError(f"The {chosen.value} model catalog is unavailable: {exc}") from exc
        if not model:
            raise InvocationValidationError(f"model is required. Options:\n{catalog.describe()}")
        option = catalog.find(model)
        if option is None and model in catalog.older_models:
            raise InvocationValidationError(
                f"`{model}` is an older {chosen.value} model, and Dobby offers only the newest. "
                f"Options:\n{catalog.describe()}"
            )
        if option is None:
            cli = chosen.cli
            too_old = (
                f" It is newer than any the catalog lists: the installed {cli} CLI may be too old for it, or the "
                f"plan may not include it. Updating the {cli} CLI may add it."
                if _newer_than_listed(model, catalog)
                else ""
            )
            problem = (
                f"Dobby offers only `{deepseek.MODEL}` of DeepSeek's models, not `{model}`."
                if chosen is Provider.DEEPSEEK
                else f"Unknown {chosen.value} model `{model}`."
            )
            raise InvocationValidationError(f"{problem}{too_old} Options:\n{catalog.describe()}")
        effort = reasoning_effort or PROVIDER_REASONING_EFFORTS.get(chosen, default_effort)
        if effort not in option.efforts:
            levels = ", ".join(f"`{e}`" for e in option.efforts)
            source = "" if reasoning_effort else " (the default)"
            raise InvocationValidationError(
                f"`{model}` does not support reasoning_effort `{effort}`{source}. Supported: {levels}."
            )
        return chosen, model, effort
