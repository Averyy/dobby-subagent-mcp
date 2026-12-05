"""Live model catalogs and the caller's explicit worker choice."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from conftest import call_unless_blocked, static_catalogs, static_usage
from dobby_subagent_mcp import catalog as catalog_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.catalog import (
    CATALOG_TTL_SECONDS,
    Catalog,
    CatalogError,
    CatalogService,
    ModelOption,
    parse_codex_catalog,
    parse_gemini_catalog,
)
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import Provider


def _codex_payload() -> str:
    def entry(slug: str, priority: int, visibility: str = "list") -> dict:
        return {
            "slug": slug,
            "priority": priority,
            "visibility": visibility,
            "description": f"{slug} text",
            "supported_reasoning_levels": [{"effort": "high"}, {"effort": "low"}],
        }

    return json.dumps({"models": [entry("second", 2), entry("hidden", 0, "hide"), entry("first", 1)]})


GEMINI_TEXT = """Fetching available models...
gemini-4-neon-high\tGemini 4 Neon (High)
gemini-4-neon-low\tGemini 4 Neon (Low)
gemini-4-carbon-medium\tGemini 4 Carbon (Medium)
gemini-pro-orchestrator\tOrchestrator (Carbon)
claude-opus-5-5-high\tClaude Opus 5.5 (High)
"""


def test_codex_catalog_orders_by_priority_and_hides_hidden_models() -> None:
    catalog = parse_codex_catalog(_codex_payload())

    assert [m.model for m in catalog.models] == ["first", "second"]
    assert catalog.models[0].efforts == ("low", "high")
    assert catalog.suggested_model == "first"


def test_codex_model_descriptions_are_kept_and_a_missing_one_is_empty() -> None:
    """list_models shows each model's description; a missing or null one is blank, never "None"."""
    levels = [{"effort": "medium"}]
    payload = json.dumps(
        {
            "models": [
                {"slug": "described", "priority": 1, "description": "Fast and cheap", "supported_reasoning_levels": levels},
                {"slug": "null", "priority": 2, "description": None, "supported_reasoning_levels": levels},
                {"slug": "absent", "priority": 3, "supported_reasoning_levels": levels},
            ]
        }
    )

    catalog = parse_codex_catalog(payload)

    assert [(m.model, m.description) for m in catalog.models] == [
        ("described", "Fast and cheap"),
        ("null", ""),
        ("absent", ""),
    ]


@pytest.mark.parametrize("configured, suggested", [("second", "second"), ("hidden", "first"), ("gone", "first")])
def test_codex_suggestion_follows_the_users_config_when_listed(configured: str, suggested: str) -> None:
    assert parse_codex_catalog(_codex_payload(), configured).suggested_model == suggested


@pytest.mark.parametrize("payload", ["nope", "{}", '{"models": []}', '{"models": [{"visibility": "list"}]}'])
def test_unreadable_codex_catalog_is_an_error(payload: str) -> None:
    with pytest.raises(CatalogError):
        parse_codex_catalog(payload)


def test_gemini_catalog_groups_efforts_by_family_and_offers_only_gemini() -> None:
    catalog = parse_gemini_catalog(GEMINI_TEXT)

    assert [(m.model, m.efforts, m.description) for m in catalog.models] == [
        ("gemini-4-neon", ("low", "high"), "Gemini 4 Neon"),
        ("gemini-4-carbon", ("medium",), "Gemini 4 Carbon"),
    ]
    assert catalog.suggested_model == "gemini-4-neon"


def test_gemini_suggestion_matches_the_label_in_agy_settings() -> None:
    assert parse_gemini_catalog(GEMINI_TEXT, "Gemini 4 Carbon (Medium)").suggested_model == "gemini-4-carbon"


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


def test_codex_offers_only_the_newest_version_of_each_model_line() -> None:
    catalog = parse_codex_catalog(_versioned_codex_payload())

    assert [m.model for m in catalog.models] == ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna"]
    assert catalog.older_models == {"gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-5.6-luna"}
    assert catalog.suggested_model == "gpt-6.2-sol"


@pytest.mark.parametrize("configured, suggested", [("gpt-6.2-astra", "gpt-6.2-astra"), ("gpt-6-sol", "gpt-6.2-sol")])
def test_an_older_configured_codex_model_is_never_suggested(configured: str, suggested: str) -> None:
    assert parse_codex_catalog(_versioned_codex_payload(), configured).suggested_model == suggested


@pytest.mark.parametrize(
    "description, offered",
    [
        ("Legacy model for coding.", False),
        ("Previous generation model for coding.", False),
        ("PREVIOUS GENERATION model.", False),
        ("Fast model, replacing the legacy one.", True),
        ("", True),
    ],
)
def test_a_model_codex_calls_legacy_or_previous_generation_is_not_offered(description: str, offered: bool) -> None:
    """The newest of its line, but Codex itself says a newer model replaces it."""
    levels = [{"effort": "medium"}]
    payload = json.dumps(
        {
            "models": [
                {"slug": "gpt-7-sol", "priority": 1, "description": "Current", "supported_reasoning_levels": levels},
                {"slug": "gpt-7-terra", "priority": 2, "description": description, "supported_reasoning_levels": levels},
            ]
        }
    )

    catalog = parse_codex_catalog(payload)

    assert ("gpt-7-terra" in [m.model for m in catalog.models]) is offered
    assert ("gpt-7-terra" in catalog.older_models) is not offered


@pytest.mark.parametrize(
    "slugs, offered",
    [
        # Versions compare as numbers, not text.
        (["gpt-6.9-sol", "gpt-6.10-sol"], ["gpt-6.10-sol"]),
        (["gpt-6-sol", "gpt-6.2-sol"], ["gpt-6.2-sol"]),
        # A newer major version replaces every line of an older one.
        (["gpt-6-luna", "gpt-5.6-luna", "gpt-5.9-nova"], ["gpt-6-luna"]),
        # Separate prefixes and lines never replace each other.
        (["gpt-6.2-sol", "gpt-6.1-terra", "o-9-mini"], ["gpt-6.2-sol", "gpt-6.1-terra", "o-9-mini"]),
        # A slug without a version is never replaced.
        (["gpt-reserve", "codex-auto-review", "gpt-6-sol"], ["gpt-reserve", "codex-auto-review", "gpt-6-sol"]),
    ],
)
def test_only_a_newer_version_in_the_same_catalog_replaces_a_model(slugs: list[str], offered: list[str]) -> None:
    levels = [{"effort": "medium"}]
    payload = json.dumps(
        {"models": [{"slug": s, "priority": i, "supported_reasoning_levels": levels} for i, s in enumerate(slugs)]}
    )

    catalog = parse_codex_catalog(payload)

    assert [m.model for m in catalog.models] == offered
    assert catalog.older_models == set(slugs) - set(offered)


def test_a_catalog_of_only_older_models_still_offers_them() -> None:
    """Better an older model than none: the CLI may label its only model legacy."""
    levels = [{"effort": "medium"}]
    payload = json.dumps(
        {"models": [{"slug": "gpt-6-sol", "description": "Legacy model.", "supported_reasoning_levels": levels}]}
    )

    catalog = parse_codex_catalog(payload)

    assert [m.model for m in catalog.models] == ["gpt-6-sol"]
    assert catalog.older_models == frozenset()


def test_gemini_offers_only_the_newest_generation() -> None:
    text = GEMINI_TEXT + "gemini-3-pro-high\tGemini 3 Pro (High)\ngemini-3.5-flash-low\tGemini 3.5 Flash (Low)\n"

    catalog = parse_gemini_catalog(text, "Gemini 3 Pro (High)")

    assert [m.model for m in catalog.models] == ["gemini-4-neon", "gemini-4-carbon"]
    assert catalog.older_models == {"gemini-3-pro", "gemini-3.5-flash"}
    # The model in agy's settings is older, so the newest is suggested instead.
    assert catalog.suggested_model == "gemini-4-neon"


def test_an_older_model_is_refused_with_the_current_options() -> None:
    service = CatalogService({Provider.CODEX: lambda: parse_codex_catalog(_versioned_codex_payload())})

    with pytest.raises(InvocationValidationError) as raised:
        service.choose("codex", "gpt-6-sol", None, default_effort="medium")

    message = str(raised.value)
    assert message.startswith("`gpt-6-sol` is an older codex model, and Dobby offers only the newest. Options:\n")
    assert "gpt-6.2-astra [medium]: Our most capable model for complex coding and professional work;" in message
    assert "gpt-6-sol [" not in message
    # A model the CLI never listed is still just unknown.
    with pytest.raises(InvocationValidationError, match="Unknown codex model `gpt-9-sol`"):
        service.choose("codex", "gpt-9-sol", None, default_effort="medium")


def test_each_model_says_what_it_is_for() -> None:
    """Codex describes each model itself; agy gives only display names, so Gemini
    models carry Google's guidance, and one Google has not described carries none."""
    codex = parse_codex_catalog(_versioned_codex_payload()).describe()
    gemini_catalog = parse_gemini_catalog(GEMINI_TEXT + "gemini-4-boron-low\tGemini 4 Boron (Low)\n")

    assert codex.startswith(
        "codex: gpt-6.2-sol (suggested) [medium]: Fast, go-to model for coding and everyday work; gpt-6.2-astra [medium]: "
    )
    assert codex.endswith("gpt-6-luna [medium]: Fast and affordable model for easier tasks")
    assert gemini_catalog.describe() == (
        "gemini: gemini-4-neon (suggested) [low, high]: Deeper reasoning than Hydrogen and faster than Carbon, for "
        "complex work such as multi-file refactoring and repository-wide debugging; gemini-4-carbon [medium]: "
        "Slowest and most thorough, for long, deep work such as security audits and deep research, "
        "or when Neon gets stuck; gemini-4-boron [low]"
    )
    assert [m.description for m in gemini_catalog.models] == ["Gemini 4 Neon", "Gemini 4 Carbon", "Gemini 4 Boron"]
    # A model with no purpose gets no separator, whatever its description.
    bare = Catalog(Provider.CODEX, (ModelOption("m", ("low",), "M"), ModelOption("n", ("low",), "N.", "N.")), "m")
    assert bare.describe() == "codex: m (suggested) [low]; n [low]: N"


def test_codex_ultra_is_not_offered() -> None:
    """`ultra` runs at xhigh and delegates to subagents of the model's own choosing."""
    levels = [{"effort": e} for e in ("low", "max", "ultra")]
    payload = json.dumps({"models": [{"slug": "gpt-7-sol", "supported_reasoning_levels": levels}]})

    catalog = parse_codex_catalog(payload)

    assert catalog.models[0].efforts == ("low", "max")
    service = CatalogService({Provider.CODEX: lambda: catalog})
    with pytest.raises(InvocationValidationError, match="does not support reasoning_effort `ultra`"):
        service.choose("codex", "gpt-7-sol", "ultra", default_effort="medium")


def test_the_configured_codex_model_comes_from_the_users_config_even_through_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    assert catalog_module._configured_codex_model() is None

    dotfiles = tmp_path / "dotfiles.toml"
    dotfiles.write_text('model = "second"\n', encoding="utf-8")
    (codex_home / "config.toml").symlink_to(dotfiles)

    assert catalog_module._configured_codex_model() == "second"


def test_the_configured_gemini_label_comes_from_agy_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert catalog_module._configured_gemini_label() is None

    settings = tmp_path / ".gemini" / "antigravity-cli" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"model": "Gemini 4 Carbon (Medium)"}), encoding="utf-8")

    assert catalog_module._configured_gemini_label() == "Gemini 4 Carbon (Medium)"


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


@pytest.mark.parametrize("payload", ["", "claude-opus-5-5-high\tClaude", "something went wrong!"])
def test_unreadable_gemini_catalog_is_an_error(payload: str) -> None:
    with pytest.raises(CatalogError):
        parse_gemini_catalog(payload)


@pytest.mark.parametrize(
    "provider, model, effort, message",
    [
        (None, "test-model", None, "provider is required"),
        ("claude", "test-model", None, "Unknown provider `claude`"),
        ("codex", None, None, "model is required"),
        ("codex", "gemini-test", None, "Unknown codex model `gemini-test`"),
        ("codex", "test-model", "ultra", "does not support reasoning_effort `ultra`"),
    ],
)
def test_invalid_choice_names_the_options(provider, model, effort, message: str) -> None:
    with pytest.raises(InvocationValidationError, match=message) as caught:
        static_catalogs().choose(provider, model, effort, default_effort="medium")

    assert "low" in str(caught.value)


def test_valid_choice_defaults_only_the_effort() -> None:
    catalogs = static_catalogs()
    assert catalogs.choose("gemini", "gemini-test", None, default_effort="medium") == (
        Provider.GEMINI, "gemini-test", "medium"
    )
    assert catalogs.choose("gemini", "gemini-test", None, default_effort="high") == (
        Provider.GEMINI, "gemini-test", "high"
    )
    # A caller's own effort beats the tool's default.
    assert catalogs.choose("codex", "gpt-x", "low", default_effort="high") == (Provider.CODEX, "gpt-x", "low")


def test_model_without_the_default_effort_asks_for_one() -> None:
    service = CatalogService(
        {Provider.CODEX: lambda: Catalog(Provider.CODEX, (ModelOption("m", ("high",), ""),), "m")}
    )

    with pytest.raises(InvocationValidationError, match=r"`medium` \(the default\). Supported: `high`"):
        service.choose("codex", "m", None, default_effort="medium")


def test_one_broken_catalog_does_not_take_down_the_other() -> None:
    def broken() -> Catalog:
        raise CatalogError("agy is not signed in")

    working = static_catalogs()
    service = CatalogService({Provider.CODEX: lambda: working.get(Provider.CODEX), Provider.GEMINI: broken})

    assert "gemini: unavailable (agy is not signed in)" in service.describe()
    assert service.choose("codex", "test-model", None, default_effort="medium")[1] == "test-model"
    with pytest.raises(InvocationValidationError, match="gemini model catalog is unavailable"):
        service.choose("gemini", "gemini-test", None, default_effort="medium")


def test_catalog_is_cached_until_it_expires() -> None:
    now = [0.0]
    loads = []

    def load() -> Catalog:
        loads.append(now[0])
        return Catalog(Provider.CODEX, (ModelOption("m", ("medium",), ""),), "m")

    service = CatalogService({Provider.CODEX: load}, clock=lambda: now[0])
    service.get(Provider.CODEX)
    now[0] = CATALOG_TTL_SECONDS - 1
    service.get(Provider.CODEX)
    now[0] = CATALOG_TTL_SECONDS
    service.get(Provider.CODEX)

    assert loads == [0.0, CATALOG_TTL_SECONDS]


@pytest.mark.asyncio
async def test_list_models_tool_reports_options_and_the_effort_default() -> None:
    from mcp.server.mcpserver import Context

    server = server_module.create_server()
    tool = {t.name: t for t in server._tool_manager.list_tools()}["list_models"]

    listed = await tool.run({"provider": "gemini"}, Context())

    assert listed.default_reasoning_effort == "medium"
    assert listed.review_default_reasoning_effort == "high"
    assert [(p.provider, p.suggested_model) for p in listed.providers] == [(Provider.GEMINI, "gemini-test")]


def test_list_models_describes_a_model_by_its_purpose_else_its_name() -> None:
    catalog = parse_gemini_catalog(GEMINI_TEXT + "gemini-4-boron-low\tGemini 4 Boron (Low)\n")
    service = CatalogService({Provider.GEMINI: lambda: catalog})

    listed = server_module._list_models(service, static_usage(), (Provider.GEMINI,))

    assert [(m.model, m.description) for m in listed.providers[0].models] == [
        ("gemini-4-neon", catalog_module._GEMINI_MODEL_PURPOSES["gemini-4-neon"]),
        ("gemini-4-carbon", catalog_module._GEMINI_MODEL_PURPOSES["gemini-4-carbon"]),
        ("gemini-4-boron", "Gemini 4 Boron"),
    ]


def test_only_an_advertising_server_puts_options_in_its_instructions() -> None:
    quiet = server_module.create_server()
    loud = server_module.create_server(advertise_catalog=True)

    assert "gemini-test" not in quiet.instructions
    assert "gemini-test" in loud.instructions


def test_gemini_catalog_accepts_minimal_and_ultra_efforts() -> None:
    payload = (
        "gemini-4-neon-ultra\tGemini 4 Neon (Ultra)\n"
        "gemini-4-neon-minimal\tGemini 4 Neon (Minimal)\n"
        "gemini-4-neon-medium\tGemini 4 Neon (Medium)\n"
    )
    catalog = parse_gemini_catalog(payload)

    assert catalog.models == (
        ModelOption(
            model="gemini-4-neon",
            efforts=("minimal", "medium", "ultra"),
            description="Gemini 4 Neon",
            purpose=catalog_module._GEMINI_MODEL_PURPOSES["gemini-4-neon"],
        ),
    )


def test_codex_catalog_sorts_null_and_missing_priority_last_without_failing() -> None:
    payload = json.dumps(
        {
            "models": [
                {
                    "slug": "null-prio",
                    "priority": None,
                    "visibility": "list",
                    "supported_reasoning_levels": [{"effort": "medium"}],
                },
                {
                    "slug": "second",
                    "priority": 1,
                    "visibility": "list",
                    "supported_reasoning_levels": [{"effort": "medium"}],
                },
                {
                    "slug": "zero-prio",
                    "priority": 0,
                    "visibility": "list",
                    "supported_reasoning_levels": [{"effort": "medium"}],
                },
                {
                    "slug": "missing-prio",
                    "visibility": "list",
                    "supported_reasoning_levels": [{"effort": "medium"}],
                },
            ]
        }
    )

    catalog = parse_codex_catalog(payload)

    assert [m.model for m in catalog.models] == ["zero-prio", "second", "null-prio", "missing-prio"]
    assert catalog.suggested_model == "zero-prio"


def test_choose_raises_validation_error_for_unconfigured_provider() -> None:
    service = CatalogService(
        {Provider.CODEX: lambda: Catalog(Provider.CODEX, (ModelOption("m", ("medium",), ""),), "m")}
    )

    with pytest.raises(InvocationValidationError, match="Provider `gemini` is not available in this server") as caught:
        service.choose("gemini", "gemini-test", None, default_effort="medium")

    assert "`codex`" in str(caught.value)
    assert "Unknown provider" not in str(caught.value)


def test_codex_catalog_sorts_non_numeric_priorities_last_without_failing() -> None:
    def entry(slug: str, priority: object) -> dict:
        return {
            "slug": slug,
            "priority": priority,
            "visibility": "list",
            "supported_reasoning_levels": [{"effort": "medium"}],
        }

    payload = json.dumps(
        {
            "models": [
                entry("string-prio", "high"),
                entry("bool-prio", True),
                entry("late", 5),
                entry("float-prio", 0.5),
                entry("dict-prio", {"x": 1}),
                entry("first", 0),
            ]
        }
    )

    catalog = parse_codex_catalog(payload)

    assert [m.model for m in catalog.models] == [
        "first", "float-prio", "late", "string-prio", "bool-prio", "dict-prio"
    ]


def test_resolve_provider_shows_options_only_when_asked() -> None:
    service = CatalogService(
        {Provider.CODEX: lambda: Catalog(Provider.CODEX, (ModelOption("m", ("medium",), ""),), "m")}
    )

    assert service.resolve_provider("codex", show_options=False) == Provider.CODEX
    with pytest.raises(InvocationValidationError) as quiet:
        service.resolve_provider("gemini", show_options=False)
    with pytest.raises(InvocationValidationError) as loud:
        service.resolve_provider("claude", show_options=True)

    assert str(quiet.value) == "Provider `gemini` is not available in this server. Choose one of `codex`."
    assert str(loud.value).startswith("Unknown provider `claude`. Choose one of `codex`. Options:\ncodex: m")


@pytest.mark.asyncio
async def test_list_models_tool_rejects_an_unknown_provider_without_listing_options() -> None:
    from mcp.server.mcpserver import Context

    server = server_module.create_server()
    tool = {t.name: t for t in server._tool_manager.list_tools()}["list_models"]

    with pytest.raises(Exception, match="Unknown provider `claude`") as caught:
        await tool.run({"provider": "claude"}, Context())

    assert "Options" not in str(caught.value)


# ------------------------------------------------------------ catalog commands


def test_catalog_commands_run_in_a_neutral_empty_private_directory() -> None:
    """agy starts a workspace's MCP servers from its cwd, which must never be the user's repository."""
    script = (
        "import json, os, stat; "
        "print(json.dumps([os.getcwd(), os.listdir('.'), stat.S_IMODE(os.stat('.').st_mode)]))"
    )

    cwd, listing, mode = json.loads(catalog_module.run_catalog_command([sys.executable, "-c", script]))

    assert Path(cwd).resolve() != Path.cwd().resolve()
    assert listing == []
    assert mode == 0o700
    assert not Path(cwd).exists()


def test_a_scratch_directory_that_cannot_be_removed_never_costs_the_catalog() -> None:
    """The catalog is the CLI's output; failing to delete its throwaway cwd afterwards is no reason to lose it."""
    # The CLI leaves a file where its directory was, so the removal fails.
    script = "import os; cwd = os.getcwd(); os.rmdir(cwd); open(cwd, 'w').close(); print(cwd)"

    output = catalog_module.run_catalog_command([sys.executable, "-c", script])

    left_behind = Path(output.strip())
    try:
        assert left_behind.is_file()
    finally:
        left_behind.unlink()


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


def test_a_timed_out_catalog_probe_is_killed_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog_module, "CATALOG_COMMAND_TIMEOUT_SECONDS", 0.2)

    with pytest.raises(CatalogError, match="timed out after 0.2 seconds"):
        catalog_module.run_catalog_command([sys.executable, "-c", "import time; time.sleep(30)"])
    assert catalog_module._running_probes() == []


@pytest.mark.parametrize(
    "stdout, stderr, reported",
    [
        ("progress\nout: last words\n", "", "out: last words"),
        ("out: last words\n", "err: first\nerr: last words\n", "err: last words"),
        ("", "", "no output"),
    ],
)
def test_a_failing_catalog_probe_reports_the_last_line_of_stderr_else_stdout(
    stdout: str, stderr: str, reported: str
) -> None:
    script = f"import sys; sys.stdout.write({stdout!r}); sys.stderr.write({stderr!r}); sys.exit(3)"

    with pytest.raises(CatalogError) as raised:
        catalog_module.run_catalog_command([sys.executable, "-c", script])

    assert str(raised.value).endswith(f"exited 3: {reported}")


def test_a_missing_catalog_binary_is_a_catalog_error() -> None:
    with pytest.raises(CatalogError, match="Could not run"):
        catalog_module.run_catalog_command(["/nonexistent/dobby-catalog-cli", "models"])
    assert catalog_module._running_probes() == []


@pytest.mark.parametrize("platform, offered", [("darwin", True), ("linux", False)])
def test_gemini_catalog_is_macos_only(monkeypatch: pytest.MonkeyPatch, platform: str, offered: bool) -> None:
    monkeypatch.setattr(catalog_module.sys, "platform", platform)
    monkeypatch.setattr(catalog_module, "run_catalog_command", lambda argv: GEMINI_TEXT)
    monkeypatch.setattr(catalog_module, "_configured_gemini_label", lambda: None)

    if offered:
        assert catalog_module.load_gemini_catalog("agy").provider == Provider.GEMINI
    else:
        with pytest.raises(CatalogError, match="macOS only"):
            catalog_module.load_gemini_catalog("agy")


# ------------------------------------------------------- startup description


def _one_model(provider: Provider) -> Catalog:
    return Catalog(provider, (ModelOption(f"{provider.value}-m", ("medium",), ""),), f"{provider.value}-m")


def test_startup_loads_catalogs_concurrently() -> None:
    # Each loader waits for the other to start: serial loading would break the barrier.
    barrier = threading.Barrier(2, timeout=5)

    def load(provider: Provider):
        def loader() -> Catalog:
            barrier.wait()
            return _one_model(provider)
        return loader

    service = CatalogService({p: load(p) for p in (Provider.CODEX, Provider.GEMINI)})

    described = service.describe_at_startup(5.0)

    assert described == "codex: codex-m (suggested) [medium]\ngemini: gemini-m (suggested) [medium]"


def test_startup_description_does_not_wait_past_its_cap_for_a_slow_catalog() -> None:
    release = threading.Event()
    loads: list[Provider] = []

    def slow() -> Catalog:
        loads.append(Provider.GEMINI)
        release.wait(10)
        return _one_model(Provider.GEMINI)

    def broken() -> Catalog:
        raise CatalogError("not signed in")

    service = CatalogService({Provider.CODEX: broken, Provider.GEMINI: slow})
    started = time.monotonic()
    try:
        described = service.describe_at_startup(0.2)
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert elapsed < 2.0
    assert described.splitlines() == [
        "codex: unavailable (not signed in)",
        "gemini: still loading when the server started; call list_models for its options",
    ]
    # The startup load finishes in the background and is the one list_models uses.
    assert service.get(Provider.GEMINI).suggested_model == "gemini-m"
    assert loads == [Provider.GEMINI]


def test_a_catalog_still_loading_at_startup_does_not_keep_the_server_from_exiting(tmp_path: Path) -> None:
    """The startup loads run in daemon threads: a catalog CLI that hangs must
    not keep the interpreter alive once the server is done."""
    script = (
        "import threading\n"
        "from dobby_subagent_mcp.catalog import CatalogService\n"
        "from dobby_subagent_mcp.models import Provider\n"
        "service = CatalogService({Provider.CODEX: lambda: threading.Event().wait()})\n"
        "print(service.describe_at_startup(0.05), flush=True)\n"
    )
    env = {key: value for key, value in os.environ.items() if key not in {"VIRTUAL_ENV", "PYTHONPATH"}}
    env.update(
        PYTHONPATH=str(Path(catalog_module.__file__).resolve().parents[1]),
        PYTHONDONTWRITEBYTECODE="1",
        HOME=str(tmp_path),
    )

    # Generous: exiting takes well under a second; only a thread that keeps
    # the interpreter alive comes anywhere near this.
    finished = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )

    assert finished.returncode == 0, finished.stderr
    assert finished.stdout == "codex: still loading when the server started; call list_models for its options\n"


def test_concurrent_requests_for_one_catalog_load_it_once() -> None:
    entered = threading.Event()
    release = threading.Event()
    loads: list[int] = []

    def load() -> Catalog:
        loads.append(1)
        entered.set()
        release.wait(5)
        return _one_model(Provider.CODEX)

    service = CatalogService({Provider.CODEX: load})
    first = threading.Thread(target=service.get, args=(Provider.CODEX,))
    first.start()
    assert entered.wait(5)
    second_result: list[Catalog] = []
    second = threading.Thread(target=lambda: second_result.append(service.get(Provider.CODEX)))
    second.start()
    release.set()
    first.join(5)
    second.join(5)

    assert loads == [1]
    assert second_result[0].suggested_model == "codex-m"


def test_advertising_server_uses_the_capped_startup_description(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []

    def describe_at_startup(self, timeout_seconds: float) -> str:
        seen.append(timeout_seconds)
        return "codex: still loading when the server started; call list_models for its options"

    monkeypatch.setattr(CatalogService, "describe_at_startup", describe_at_startup)

    server = server_module.create_server(advertise_catalog=True)

    assert seen == [catalog_module.STARTUP_CATALOG_TIMEOUT_SECONDS]
    assert catalog_module.STARTUP_CATALOG_TIMEOUT_SECONDS == 10.0
    assert "codex: still loading when the server started; call list_models" in server.instructions


# ------------------------------------------------------------- list_models


@pytest.mark.asyncio
async def test_list_models_accepts_and_ignores_repo_root() -> None:
    from mcp.server.mcpserver import Context

    server = server_module.create_server()
    tool = {t.name: t for t in server._tool_manager.list_tools()}["list_models"]

    with_root = await tool.run({"provider": "codex", "repo_root": "/not/a/repo"}, Context())
    without_root = await tool.run({"provider": "codex"}, Context())

    assert with_root == without_root
    schema = tool.parameters["properties"]["repo_root"]
    assert "ignored" in schema["description"].lower()
    assert "repo_root" not in tool.parameters.get("required", [])
