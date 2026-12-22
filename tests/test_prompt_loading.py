from pathlib import Path

import pytest

from dobby_subagent_mcp.models import (
    DEFAULT_TIMEOUT_SECONDS,
    InvocationRequest,
    Provider,
    ReviewAgent,
    ToolName,
)
from dobby_subagent_mcp.prompts import PromptLoader


ASSETS_PROMPTS_ROOT = Path(__file__).resolve().parents[1] / "src" / "dobby_subagent_mcp" / "assets" / "prompts"


def _request(**overrides) -> InvocationRequest:
    """Build an InvocationRequest bypassing the minimum timeout for prompt unit tests."""
    defaults = dict(
        prompt="test prompt",
        repo_root="/repo",
        files=[],
        important_context=None,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        extra_roots=[],
        model=None,
        reasoning_effort=None,
        agents=[],
        danger=False,
    )
    defaults.update(overrides)
    return InvocationRequest.model_construct(**defaults)


def _render(loader: PromptLoader, **kwargs) -> str:
    return loader.render_prompt(**kwargs).text


def test_review_subagent_message_cannot_break_its_prompt_fence() -> None:
    loader = PromptLoader(ASSETS_PROMPTS_ROOT)
    request = _request(
        prompt="review this ```text\nadversarial fence\n``` safely",
        agents=[ReviewAgent.SECURITY, ReviewAgent.REGRESSION],
    )

    messages = {
        name: assignment.message
        for name, assignment in loader.review_subagent_assignments(
            request=request,
            repo_root=Path("/repo"),
            sandbox_roots=[Path("/repo")],
            advisory_read_only_roots=[],
            fetchaller_available=False,
            ghidra_available=False,
        ).items()
    }
    rendered = _render(
        loader,
        tool=ToolName.REVIEW,
        request=request,
        repo_root=Path("/repo"),
        sandbox_roots=[Path("/repo")],
        advisory_read_only_roots=[],
        model="gpt-5.5",
        reasoning_effort="low",
    )

    assert all("```" not in message for message in messages.values())
    assert all(r"\u0060\u0060\u0060text" in message for message in messages.values())
    assert all(f"```text\n{message}\n```" in rendered for message in messages.values())


# ------------------------------------------------- per-provider rendering
def _tool_prompt(tool: ToolName, provider: Provider, **kwargs) -> str:
    return _render(
        PromptLoader(ASSETS_PROMPTS_ROOT),
        tool=tool,
        request=InvocationRequest(repo_root="/repo", provider=provider, model="m", prompt="look"),
        repo_root=Path("/repo"),
        sandbox_roots=[Path("/repo")],
        advisory_read_only_roots=[],
        model="gpt-5.5",
        reasoning_effort="medium",
        provider=provider,
        **kwargs,
    )


@pytest.mark.parametrize("helper_root, provider", [(Path("/opt/ghidra-mcp"), Provider.CODEX), (None, Provider.CODEX), (None, Provider.GEMINI)])
def test_the_ghidra_helper_fallback_is_offered_only_with_a_mounted_helper(helper_root, provider) -> None:
    rendered = _tool_prompt(ToolName.REVERSE_ENGINEER, provider, ghidra_helper_root=helper_root)

    if helper_root is not None:
        assert "prefer the mounted helper `/opt/ghidra-mcp/bridge_mcp_ghidra.py` as a fallback" in rendered
        assert "immediately run the mounted helper against the connected bridge" in rendered
    else:
        assert "bridge_mcp_ghidra.py" not in rendered
        assert "dispatch_get" not in rendered
        assert "No Ghidra helper is mounted for this run" in rendered


# ------------------------------------------------- continue_run follow-ups
def _follow_up(tool: ToolName, integrations: dict | None = None, **request: object) -> str:
    loader = PromptLoader(ASSETS_PROMPTS_ROOT)
    rendered = loader.render_follow_up(
        tool=tool,
        request=_request(prompt="  now fix the second finding  ", timeout_seconds=1200, **request),
        repo_root=Path("/repo"),
        sandbox_roots=[Path("/repo"), Path("/extra")],
        advisory_read_only_roots=[Path("/ro")],
        model="gpt-x",
        reasoning_effort="high",
        parent_task_id="parent-123",
        worker_name="Codex",
        **({"fetchaller_available": True} if integrations is None else integrations),
    )
    assert rendered.review_subagent_messages == {} and rendered.review_subagent_assignments == {}
    return rendered.text


def test_a_read_only_follow_up_may_change_nothing_and_has_no_writable_roots() -> None:
    text = _follow_up(ToolName.REVIEW, integrations={})

    assert "  - fetchaller: no\n  - ghidra: no" in text
    assert "- Code changes allowed: no" in text
    assert "- Writable roots:\n(none)" in text
    assert "Relevant files from the caller for this turn:\n(none)" in text
    assert "Extra context from the caller:\n(none)" in text
