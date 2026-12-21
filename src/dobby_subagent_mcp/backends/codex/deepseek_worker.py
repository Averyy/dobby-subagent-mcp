"""The DeepSeek provider: the Codex worker, pointed at DeepSeek's API for one run."""

from __future__ import annotations

from collections.abc import Sequence

from dobby_subagent_mcp import deepseek
from dobby_subagent_mcp.backends.codex.runtime import ChildRuntimeContext
from dobby_subagent_mcp.backends.codex.worker import CodexWorker
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.models import ResolvedInvocation

_PRIVATE_MODELS_NAME = "deepseek-models.json"


class DeepSeekWorker(CodexWorker):
    prompt_name = "DeepSeek"
    uses_codex_sign_in = False
    minimum_version = deepseek.MINIMUM_CODEX_VERSION
    version_needed_for = "provider=deepseek"

    def prepare_runtime(self, spec: ResolvedInvocation) -> ChildRuntimeContext:
        try:
            key = deepseek.api_key()
        except deepseek.DeepSeekError as exc:
            raise RunnerError(f"{exc}.") from exc
        runtime = super().prepare_runtime(spec)
        runtime.env_overrides[deepseek.KEY_VARIABLE] = key
        return runtime

    def provider_overrides(self, runtime: ChildRuntimeContext) -> Sequence[str]:
        models_path = runtime.private_root / _PRIVATE_MODELS_NAME
        try:
            write_private_text(models_path, deepseek.codex_models_text())
        except OSError as exc:
            raise RunnerError(f"Could not write DeepSeek's model settings for Codex to {models_path}: {exc}") from exc
        return deepseek.codex_overrides(models_path)

    def explain_error(self, message: str) -> str:
        return deepseek.explain_error(message)
