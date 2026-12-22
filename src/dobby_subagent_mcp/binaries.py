"""Where each provider's worker CLI is found, and the minimum version Dobby accepts."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil

from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.models import Provider
from dobby_subagent_mcp.process import _communicate_with_deadline, _create_process_with_deadline


_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def worker_binary(provider: Provider) -> str:
    """The CLI that runs the provider: its override variable, then ``PATH``, then where it is usually installed."""
    if provider == Provider.GEMINI:
        variable, name, fallback = "AGY_BINARY", "agy", Path.home() / ".local" / "bin" / "agy"
    elif provider == Provider.CLAUDE:
        variable, name, fallback = "CLAUDE_BINARY", "claude", Path.home() / ".local" / "bin" / "claude"
    else:
        variable, name, fallback = "CODEX_BINARY", "codex", Path("/opt/homebrew/bin/codex")
    if override := os.environ.get(variable):
        return override
    if discovered := shutil.which(name):
        return discovered
    return str(fallback)


def parse_version(text: str) -> tuple[int, int, int] | None:
    """The first ``major.minor.patch`` in a CLI's ``--version`` output."""
    match = _VERSION_RE.search(text)
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def _short_output_excerpt(text: str, *, limit: int = 200) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    excerpt = " | ".join(lines)
    if len(excerpt) <= limit:
        return excerpt
    return excerpt[:limit] + "…"


async def ensure_minimum_version(
    binary: str,
    *,
    minimum: tuple[int, int, int],
    product: str,
    missing_message: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float,
    needed_for: str | None = None,
) -> None:
    """Run ``<binary> --version`` from ``cwd`` and refuse a CLI older than ``minimum``.

    ``needed_for`` names what asked for a newer minimum than every run needs,
    and is added to the refusal.

    ``cwd`` must be a neutral directory, never the repository: a CLI started
    there may load the repository's own configuration. A probe that outlives
    ``deadline`` raises ``asyncio.TimeoutError``, so the run reports a timeout.
    """
    try:
        process = await _create_process_with_deadline([binary, "--version"], cwd, env, deadline)
    except FileNotFoundError as exc:
        raise RunnerError(missing_message) from exc
    stdout, stderr = await _communicate_with_deadline(process, deadline, b"")
    stdout_text = stdout.decode("utf-8", errors="replace")
    stderr_text = stderr.decode("utf-8", errors="replace")
    version = parse_version(stdout_text)
    if process.returncode != 0 or version is None:
        excerpt = _short_output_excerpt(stderr_text) or _short_output_excerpt(stdout_text) or "no output"
        raise RunnerError(f"Could not read the version of {binary} (exit {process.returncode}): {excerpt}")
    if version < minimum:
        needed = ".".join(map(str, minimum))
        reason = f" for {needed_for}" if needed_for is not None else ""
        raise RunnerError(f"{product} {'.'.join(map(str, version))} is too old; Dobby needs {needed} or newer{reason}")
