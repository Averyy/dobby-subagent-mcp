"""A live DeepSeek run and its follow-up. Opt in with ``DOBBY_RUN_LIVE_DEEPSEEK=1``; it costs about a cent."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dobby_subagent_mcp.models import Provider
from test_live_codex_build import check_a_live_follow_up


@pytest.mark.live
@pytest.mark.live_auth
@pytest.mark.skipif(
    os.environ.get("DOBBY_RUN_LIVE_DEEPSEEK") != "1", reason="set DOBBY_RUN_LIVE_DEEPSEEK=1 and DEEPSEEK_API_KEY"
)
@pytest.mark.asyncio
async def test_a_live_deepseek_follow_up_remembers_its_session_and_keeps_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await check_a_live_follow_up(tmp_path, monkeypatch, Provider.DEEPSEEK)
