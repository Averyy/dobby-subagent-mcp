"""The deepseek provider: what it offers, when it refuses, what reaches its worker, and what a run costs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import httpx2
import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from dobby_subagent_mcp import deepseek
from dobby_subagent_mcp import paths as paths_module
from dobby_subagent_mcp import server as server_module
from dobby_subagent_mcp.backends.base import RunExit
from dobby_subagent_mcp.backends.codex.deepseek_worker import DeepSeekWorker
from dobby_subagent_mcp.backends.codex.worker import summary_hints
from dobby_subagent_mcp.catalog import CatalogError, CatalogService, load_deepseek_catalog
from dobby_subagent_mcp.errors import InvocationValidationError
from dobby_subagent_mcp.models import (
    DEEPSEEK_SESSIONS_DIRNAME,
    RETAINED_SESSIONS_DIRNAME,
    Provider,
    ProviderUsage,
    RunStatus,
    TokenUsage,
)
from dobby_subagent_mcp.server import create_usage
from dobby_subagent_mcp.usage import UsageError, UsageService, load_deepseek_usage
from stop_harness import init_repo, kill_group_quietly, make_fake_bins, make_fake_codex_home, worker_state

KEY = "sk-test-0123456789"
SESSION = "0199a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
MODELS = json.loads((Path(__file__).parent / "fixtures" / "deepseek-models.json").read_text(encoding="utf-8"))
RUN_TOKENS = {"input_tokens": 62026, "cached_input_tokens": 49152, "output_tokens": 3934, "reasoning_output_tokens": 3017}


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(deepseek.KEY_VARIABLE, KEY)


def _answer(monkeypatch: pytest.MonkeyPatch, status: int, payload: object) -> list[httpx2.Request]:
    """Answer every request to DeepSeek with ``payload``; the requests made."""
    asked: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        asked.append(request)
        return httpx2.Response(status, json=payload)

    def get(url: str, **options: object) -> httpx2.Response:
        with httpx2.Client(transport=httpx2.MockTransport(handle)) as client:
            return client.get(url, **options)

    monkeypatch.setattr(deepseek.httpx2, "get", get)
    return asked


def test_only_flash_is_offered_as_deepseek_lists_it_now(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _answer(monkeypatch, 200, MODELS)
    service = CatalogService({Provider.DEEPSEEK: load_deepseek_catalog})

    listed = server_module._list_models(service, UsageService({}), (Provider.DEEPSEEK,)).providers[0]

    assert [(m.model, m.reasoning_efforts, m.premium) for m in listed.models] == [
        ("deepseek-flash", ["low", "high", "max"], False)
    ]
    assert "V4.1-Flash (1214)" in listed.models[0].description
    assert (listed.default_reasoning_effort, listed.update_hint) == ("high", None)
    assert service.choose("deepseek", "deepseek-flash", None, default_effort="medium")[2] == "high"
    with pytest.raises(InvocationValidationError, match="offers only `deepseek-flash`"):
        service.choose("deepseek", "deepseek-v4-pro", None, default_effort="medium")
    assert [request.url.path for request in asked] == ["/models"]


@pytest.mark.parametrize(
    "failure", [None, httpx2.ConnectError("down"), ImportError("socksio"), FileNotFoundError("no CA file")]
)
def test_an_api_that_does_not_answer_leaves_flash_on_offer(
    monkeypatch: pytest.MonkeyPatch, failure: Exception | None
) -> None:
    _answer(monkeypatch, 503, {})
    if failure is not None:
        def fail(*_args: object, **_options: object) -> None:
            raise failure

        monkeypatch.setattr(deepseek.httpx2, "get", fail)

    assert load_deepseek_catalog().models[0].efforts == ("low", "high", "max")
    with pytest.raises(UsageError, match="DeepSeek"):
        load_deepseek_usage()


def test_a_balance_that_ran_out_mid_run_is_named_even_after_a_reconnect() -> None:
    events = [
        {"type": "error", "message": "Reconnecting... 1/5 (stream disconnected before completion)"},
        {"type": "error", "message": "unexpected status 402 Payment Required: Insufficient Balance"},
    ]
    stdout = "".join(json.dumps(event) + "\n" for event in events)

    lead, _fallback = summary_hints(stdout, "", RunExit(1, False, False, 10), deepseek.explain_error)

    assert "Insufficient Balance" in lead and deepseek.TOP_UP_URL in lead


@pytest.mark.parametrize("key, message", [("", "is not set"), ("sk-two words", "characters no key has"), (KEY, "rejected")])
def test_a_missing_or_bad_key_is_explained_and_never_shown(
    monkeypatch: pytest.MonkeyPatch, key: str, message: str
) -> None:
    monkeypatch.setenv(deepseek.KEY_VARIABLE, key)
    _answer(monkeypatch, 401, {"error": {"message": "Authentication Fails"}})

    with pytest.raises(CatalogError, match=message) as refused:
        load_deepseek_catalog()

    assert deepseek.KEY_VARIABLE in str(refused.value)
    assert not key or key not in str(refused.value)


@pytest.mark.parametrize("available, left", [(True, "19.95"), (False, "0.00")])
def test_only_a_used_up_balance_refuses_a_run(monkeypatch: pytest.MonkeyPatch, available: bool, left: str) -> None:
    _answer(monkeypatch, 200, {
        "is_available": available,
        "balance_infos": [{"currency": "USD", "total_balance": left, "granted_balance": "0.00", "topped_up_balance": left}],
    })
    service = create_usage()

    assert service.get(Provider.DEEPSEEK) == ProviderUsage(balance=f"{left} USD", limit_reached=not available)
    if available:
        assert service.check(Provider.DEEPSEEK) == []
    else:
        with pytest.raises(InvocationValidationError, match="balance is used up"):
            service.check(Provider.DEEPSEEK)


@pytest.mark.parametrize(
    "moment, cost",
    [
        (datetime(2026, 12, 21, 16, 20, tzinfo=timezone.utc), 0.0044),
        (datetime(2026, 12, 21, 3, 59, tzinfo=timezone.utc), 0.0089),
        (datetime(2026, 12, 21, 4, 0, tzinfo=timezone.utc), 0.0044),
        (datetime(2026, 12, 20, 2, 0, tzinfo=timezone.utc), 0.0044),
    ],
    ids=["off-peak", "peak", "peak just over", "weekend"],
)
def test_a_run_costs_double_at_peak(moment: datetime, cost: float) -> None:
    tokens = TokenUsage(input_tokens=62026, cached_input_tokens=49152, output_tokens=3934)

    assert deepseek.estimated_cost_usd(tokens, moment) == cost


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A real server and runner with the fake Codex, offering only DeepSeek."""
    _answer(monkeypatch, 200, MODELS)
    monkeypatch.setenv("CODEX_BINARY", str(make_fake_bins(tmp_path / "bin")["codex"]))
    monkeypatch.setenv("CODEX_HOME", str(make_fake_codex_home(tmp_path / "codex-home")))
    monkeypatch.setenv("FAKE_SILENCE", "0")
    monkeypatch.setenv("FAKE_SESSION_ID", SESSION)
    monkeypatch.setenv("FAKE_ROLLOUT_TOKENS", json.dumps(RUN_TOKENS))
    server, _runner, _background = server_module._build_server(
        catalogs=CatalogService({Provider.DEEPSEEK: load_deepseek_catalog}), advertise_catalog=False
    )
    repo = init_repo(tmp_path / "repo")
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    yield repo, tools
    for run_dir in (repo / ".dobby" / "runs").glob("*"):
        state = worker_state(run_dir)
        kill_group_quietly(state["pgid"] if state is not None else None)


@pytest.mark.asyncio
async def test_a_run_goes_to_deepseek_without_the_codex_sign_in_and_can_be_continued(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, tools = world
    runtimes = []
    prepare = DeepSeekWorker.prepare_runtime

    def record(self: DeepSeekWorker, spec):  # type: ignore[no-untyped-def]
        runtime = prepare(self, spec)
        runtimes.append(((runtime.codex_home / "auth.json").exists(), runtime.env_overrides[deepseek.KEY_VARIABLE]))
        return runtime

    monkeypatch.setattr(DeepSeekWorker, "prepare_runtime", record)
    request = {"repo_root": str(repo), "provider": "deepseek", "model": "deepseek-flash", "prompt": "first"}

    first = await tools["plan"].run(request, Context())
    handle = await tools["continue_run"].run(
        {"repo_root": str(repo), "task_id": first.task_id, "prompt": "and then"}, Context()
    )
    second = await tools["wait_run"].run(
        {"repo_root": str(repo), "task_id": handle.task_id, "timeout_seconds": 120}, Context()
    )

    assert (first.status, first.provider, first.reasoning_effort) == (RunStatus.SUCCESS, Provider.DEEPSEEK, "high")
    assert first.run_usage.windows is None and first.run_usage.cost_usd in (0.0044, 0.0089)
    assert second.result.status == RunStatus.SUCCESS
    assert runtimes == [(False, KEY), (False, KEY)]
    argv = worker_state(repo / ".dobby" / "runs" / first.task_id)["argv"]
    assert 'model_provider="dobby_deepseek"' in argv
    assert any(part.startswith("model_providers.dobby_deepseek={") and deepseek.API_URL in part for part in argv)
    assert any(part.startswith('model_catalog_json="') for part in argv)
    records = [path for path in (repo / ".dobby").rglob("*") if path.is_file()]
    assert records and not any(KEY.encode() in path.read_bytes() for path in records)
    base = paths_module.private_runtime_base()
    assert (base / DEEPSEEK_SESSIONS_DIRNAME / first.task_id).is_dir()
    assert not (base / RETAINED_SESSIONS_DIRNAME / first.task_id).exists()


@pytest.mark.asyncio
async def test_a_multi_lens_review_is_refused_before_anything_is_created(world) -> None:
    repo, tools = world

    with pytest.raises(ToolError, match="one lens at most"):
        await tools["review"].run(
            {
                "repo_root": str(repo), "provider": "deepseek", "model": "deepseek-flash", "prompt": "review",
                "agents": ["correctness", "security"],
            },
            Context(),
        )

    assert not (repo / ".dobby").exists()
