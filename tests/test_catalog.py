"""Live model catalogs and the caller's explicit worker choice."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time

import pytest

from conftest import call_unless_blocked, static_catalogs, static_usage
from dobby_subagent_mcp import catalog as catalog_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.catalog import (
    Catalog,
    CatalogError,
    CatalogService,
    ModelOption,
    parse_codex_catalog,
    parse_gemini_catalog,
)
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import Provider


GEMINI_TEXT = """Fetching available models...
gemini-4-neon-high\tGemini 4 Neon (High)
gemini-4-neon-low\tGemini 4 Neon (Low)
gemini-4-carbon-medium\tGemini 4 Carbon (Medium)
gemini-pro-orchestrator\tOrchestrator (Carbon)
claude-opus-5-5-high\tClaude Opus 5.5 (High)
"""


def _versioned_codex_payload() -> str:
    """Shaped like codex-cli 0.174's catalog, which still lists earlier generations."""

    def entry(slug: str, priority: int, description: str) -> dict:
        return {
            "slug": slug,
            "priority": priority,
            "visibility": "list",
            "description": description,
            "supported_reasoning_levels": [{"effort": "medium"}],
        }

    return json.dumps(
        {
            "models": [
                entry("gpt-6.2-sol", 1, "Fast, go-to model for coding and everyday work."),
                entry("gpt-6.2-astra", 2, "Our most capable model for complex coding and professional work."),
                entry("gpt-6.1-terra", 3, "Efficient model that excels at visual understanding and computer use."),
                entry("gpt-6.1-sol", 5, "Previous generation model for coding and everyday work."),
                entry("gpt-6-astra", 6, "Previous generation model for complex coding and professional work."),
                entry("gpt-6-sol", 7, "Legacy model for coding and everyday work."),
                entry("gpt-6-luna", 8, "Fast and affordable model for easier tasks."),
                entry("gpt-5.6-luna", 11, "Legacy fast model for simpler tasks."),
            ]
        }
    )


def test_each_model_says_what_it_is_for() -> None:
    """Codex describes each model itself; agy gives only display names, so Gemini
    models carry Google's guidance, and one Google has not described carries none."""
    codex = parse_codex_catalog(_versioned_codex_payload()).describe()
    gemini_catalog = parse_gemini_catalog(GEMINI_TEXT + "gemini-4-boron-low\tGemini 4 Boron (Low)\n")

    assert codex.startswith(
        "codex: gpt-6.2-sol (suggested) [medium]: Fast, go-to model for coding and everyday work; gpt-6.2-astra (premium) [medium]: "
    )
    assert codex.endswith("gpt-6-luna [medium]: Fast and affordable model for easier tasks")
    assert gemini_catalog.describe() == (
        "gemini: gemini-4-neon (suggested) [low, high]: Deeper reasoning than Hydrogen and faster than Carbon, for "
        "complex work such as multi-file refactoring and repository-wide debugging; gemini-4-carbon (premium) [medium]: "
        "Slowest and most thorough, for long, deep work such as security audits and deep research, "
        "or when Neon gets stuck; gemini-4-boron [low]"
    )
    assert [m.description for m in gemini_catalog.models] == ["Gemini 4 Neon", "Gemini 4 Carbon", "Gemini 4 Boron"]
    # A model with no purpose gets no separator, whatever its description.
    bare = Catalog(Provider.CODEX, (ModelOption("m", ("low",), "M"), ModelOption("n", ("low",), "N.", "N.")), "m")
    assert bare.describe() == "codex: m (suggested) [low]; n [low]: N"


def test_a_premium_model_is_never_suggested() -> None:
    """Callers use the suggested model for most work, so a premium model in the user's
    settings, or first in the catalog, gives way to the first cheaper one."""
    assert parse_codex_catalog(_versioned_codex_payload(), "gpt-6.2-astra").suggested_model == "gpt-6.2-sol"
    assert parse_codex_catalog(_versioned_codex_payload(), "gpt-6-luna").suggested_model == "gpt-6-luna"
    assert parse_gemini_catalog(GEMINI_TEXT, "Gemini 4 Carbon (Medium)").suggested_model == "gemini-4-neon"
    carbon_first = "gemini-4-carbon-medium\tGemini 4 Carbon (Medium)\n" + GEMINI_TEXT
    assert parse_gemini_catalog(carbon_first).suggested_model == "gemini-4-neon"


def test_a_codex_cli_too_old_for_the_newest_model_still_offers_the_one_before_it() -> None:
    """OpenAI relabels a model the day its successor ships, but lists the successor only to
    CLIs new enough to run it: codex-cli 0.174 was left with no Astra when GPT-6.3 came out."""
    payload = json.loads(_versioned_codex_payload())
    astra = next(entry for entry in payload["models"] if entry["slug"] == "gpt-6.2-astra")
    astra["description"] = "Previous generation model for complex coding and professional work."
    before_upgrade = parse_codex_catalog(json.dumps(payload))

    payload["models"].append({**astra, "slug": "gpt-6.3-astra", "description": "Our most capable and intuitive model."})
    after_upgrade = parse_codex_catalog(json.dumps(payload))

    assert [m.model for m in before_upgrade.models] == ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna"]
    assert "gpt-6.3-astra" in [m.model for m in after_upgrade.models]
    assert "gpt-6.2-astra" in after_upgrade.older_models

    # Asked for by name, or only listing models, the caller learns the CLI may be the reason.
    service = CatalogService({Provider.CODEX: lambda: before_upgrade})
    with pytest.raises(InvocationValidationError, match="newer than any .* codex CLI may be too old"):
        service.choose("codex", "gpt-6.3-astra", None, default_effort="medium")
    listed = server_module._list_models(service, static_usage(), (Provider.CODEX,)).providers[0]
    assert "gpt-6.2-astra" in listed.update_hint
    assert after_upgrade.update_hint is None


@pytest.mark.parametrize(
    "top_model, description",
    [
        ("gpt-7-astra", "Frontier intelligence for the most demanding work."),
        ("gpt-7-nova", "Our most capable model."),
        ("gpt-7", "Our most capable model."),
    ],
)
def test_a_new_generation_that_starts_with_its_top_model_keeps_the_everyday_models(top_model: str, description: str) -> None:
    """gpt-6-astra shipped 19 days before gpt-6-sol. The top model is premium whatever its line
    is called, and only an everyday model of the new generation retires the older ones."""
    payload = json.loads(_versioned_codex_payload())
    new = {**payload["models"][0], "slug": top_model, "priority": 0, "description": description}
    payload["models"].append(new)
    service = CatalogService({Provider.CODEX: lambda: parse_codex_catalog(json.dumps(payload))})
    first = server_module._list_models(service, static_usage(), (Provider.CODEX,)).providers[0]

    assert first.suggested_model == "gpt-6.2-sol"
    assert {m.model: m.premium for m in first.models if m.premium} == {top_model: True}
    assert {"gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"} <= {m.model for m in first.models}
    assert service.is_premium(Provider.CODEX, top_model)

    payload["models"].append({**new, "slug": "gpt-7-sol", "description": "Fast, go-to model for everyday work."})
    complete = parse_codex_catalog(json.dumps(payload))
    assert (complete.suggested_model, [m.model for m in complete.models]) == ("gpt-7-sol", [top_model, "gpt-7-sol"])


def test_only_codex_efforts_that_set_reasoning_depth_are_offered() -> None:
    """GPT-6.3 Astra lists `persistent`, which works for hours on one request, beside `ultra`,
    which spawns subagents. A mode Dobby has not checked is not offered either."""
    payload = json.loads(_versioned_codex_payload())
    payload["models"][0]["supported_reasoning_levels"] = [
        {"effort": effort} for effort in ("low", "medium", "high", "xhigh", "max", "ultra", "persistent", "some-new-mode")
    ]
    assert parse_codex_catalog(json.dumps(payload)).models[0].efforts == ("low", "medium", "high", "xhigh", "max")


def test_a_fifo_in_place_of_either_providers_settings_never_blocks_the_suggestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("HOME", str(tmp_path))
    codex_config = codex_home / "config.toml"
    os.mkfifo(codex_config)
    agy_settings = tmp_path / ".gemini" / "antigravity-cli" / "settings.json"
    agy_settings.parent.mkdir(parents=True)
    os.mkfifo(agy_settings)

    assert call_unless_blocked(catalog_module._configured_codex_model, codex_config) is None
    assert call_unless_blocked(catalog_module._configured_gemini_label, agy_settings) is None


@pytest.mark.parametrize(
    "provider, model, effort, message",
    [
        (None, "test-model", None, "provider is required"),
        ("mistral", "test-model", None, "Unknown provider `mistral`"),
        ("codex", None, None, "model is required"),
        ("codex", "gemini-test", None, "Unknown codex model `gemini-test`"),
        ("codex", "test-model", "ultra", "does not support reasoning_effort `ultra`"),
    ],
)
def test_invalid_choice_names_the_options(provider, model, effort, message: str) -> None:
    with pytest.raises(InvocationValidationError, match=message) as caught:
        static_catalogs().choose(provider, model, effort, default_effort="medium")

    assert "low" in str(caught.value)


def test_list_models_describes_a_model_by_its_purpose_else_its_name() -> None:
    catalog = parse_gemini_catalog(GEMINI_TEXT + "gemini-4-boron-low\tGemini 4 Boron (Low)\n")
    service = CatalogService({Provider.GEMINI: lambda: catalog})

    listed = server_module._list_models(service, static_usage(), (Provider.GEMINI,))

    assert [(m.model, m.description) for m in listed.providers[0].models] == [
        ("gemini-4-neon", catalog_module._GEMINI_LINE_PURPOSES["neon"]),
        ("gemini-4-carbon", catalog_module._GEMINI_LINE_PURPOSES["carbon"]),
        ("gemini-4-boron", "Gemini 4 Boron"),
    ]


# ------------------------------------------------------------ catalog commands


def test_a_running_catalog_probe_is_killed_on_shutdown() -> None:
    """Probe threads cannot be cancelled; shutdown kills their CLIs so none outlives the server."""
    outcome: dict[str, object] = {}

    def probe() -> None:
        try:
            catalog_module.run_catalog_command([sys.executable, "-c", "import time; time.sleep(30)"])
        except CatalogError as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=probe)
    thread.start()
    deadline = time.monotonic() + 10
    while not catalog_module._running_probes() and time.monotonic() < deadline:
        time.sleep(0.01)
    probes = catalog_module._running_probes()
    assert len(probes) == 1

    started = time.monotonic()
    catalog_module.kill_catalog_probes()
    thread.join(timeout=5)

    assert not thread.is_alive() and time.monotonic() - started < 3
    assert "exited -9" in str(outcome["error"])
    assert probes[0].poll() == -9
    assert catalog_module._running_probes() == []
    # Nothing left to kill is not an error.
    catalog_module.kill_catalog_probes()


# --------------------------------------------------------------- startup


def test_startup_serves_while_the_catalogs_load_side_by_side(monkeypatch: pytest.MonkeyPatch) -> None:
    serving = threading.Event()
    side_by_side = threading.Barrier(2, timeout=5)
    served_first: list[bool] = []

    def load(provider: Provider):
        def loader() -> Catalog:
            side_by_side.wait()
            served_first.append(serving.wait(timeout=5))
            return Catalog(provider, (ModelOption("m", ("medium",), ""),), "m")
        return loader

    service = CatalogService({p: load(p) for p in (Provider.CODEX, Provider.GEMINI)})
    monkeypatch.setattr(server_module, "create_catalogs", lambda: service)
    monkeypatch.setattr(server_module, "start_startup_sweep", lambda base: None)
    monkeypatch.setattr(server_module, "serve_stdio", lambda *_args: serving.set())

    server_module.main()

    assert [service.get(p).provider for p in service.providers] == [Provider.CODEX, Provider.GEMINI]
    assert served_first == [True, True]
