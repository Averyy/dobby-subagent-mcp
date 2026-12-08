import asyncio
from pathlib import Path

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from dobby_subagent_mcp.server import (
    create_server,
)


def test_event_sink_is_built_only_when_the_caller_asked_for_progress() -> None:
    from types import SimpleNamespace

    from dobby_subagent_mcp.server import _build_event_sink

    assert _build_event_sink(None) is None
    no_token = SimpleNamespace(
        _request_context=object(), request_context=SimpleNamespace(meta=None)
    )
    assert _build_event_sink(no_token) is None

    sent: list = []

    class _Session:
        async def send_notification(self, notification):  # type: ignore[no-untyped-def]
            sent.append(notification)

    with_token = SimpleNamespace(
        _request_context=object(),
        request_context=SimpleNamespace(
            meta={"progress_token": "tok-2"}, session=_Session()
        ),
    )
    sink = _build_event_sink(with_token)
    assert sink is not None

    asyncio.run(sink({"type": "tool_call", "title": "rg TODO"}, 1))

    assert len(sent) == 1
    params = sent[0].params
    assert params.progress_token == "tok-2"
    assert params.progress == 1.0
    assert params.message == "rg TODO"
    # _meta.acpEvent is a client-visible contract.
    assert params.meta["acpEvent"] == {"type": "tool_call", "title": "rg TODO"}


# ------------------------------------------------------------ review with base


@pytest.mark.asyncio
async def test_an_invalid_base_is_a_tool_error(tmp_path: Path) -> None:
    server = create_server()
    review_tool = {tool.name: tool for tool in server._tool_manager.list_tools()}["review"]

    with pytest.raises(ToolError, match="base must not start with '-'"):
        await review_tool.run(
            {"prompt": "review it", "repo_root": str(tmp_path / "missing"), "provider": "codex",
             "model": "test-model", "base": "--output=/tmp/x"},
            Context(),
        )


# ------------------------------------------------------------ second opinion
