"""One Claude run's private directory, its sign-in check, and its transcript."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shlex
import shutil
import stat

from dobby_subagent_mcp import claude_cli
from dobby_subagent_mcp.backends.gemini.runtime import _prepare_scratch
from dobby_subagent_mcp.binaries import ensure_minimum_version
from dobby_subagent_mcp.errors import RunnerError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.models import RunArtifacts
from dobby_subagent_mcp.ownership import WORKSPACE_DIRNAME, remove_private_runtime
from dobby_subagent_mcp.paths import private_runtime_root
from dobby_subagent_mcp.process import _communicate_with_deadline, _create_process_with_deadline

MINIMUM_CLAUDE_VERSION = (2, 1, 341)
TRANSCRIPT_SUFFIX = ".jsonl"


@dataclass(frozen=True)
class ClaudeRuntime:
    """``sign_in`` holds the credential variable the run needs; it stays empty for a stored sign-in."""

    private_root: Path
    scratch_root: Path
    scratch_env: dict[str, str]
    session_id: str
    sign_in: dict[str, str] = field(default_factory=dict)

    @property
    def workspace(self) -> Path:
        return self.private_root / WORKSPACE_DIRNAME

    @property
    def session_dir(self) -> Path:
        return self.private_root / "session"

    @property
    def settings_path(self) -> Path:
        return self.private_root / "settings.json"

    @property
    def mcp_config_path(self) -> Path:
        return self.private_root / "mcp.json"

    @property
    def shell_env_path(self) -> Path:
        return self.private_root / "shell-env.sh"

    @property
    def claude_temp(self) -> Path:
        return self.scratch_root / "claude"

    def transcript(self, session_id: str) -> Path:
        return self.session_dir / f"{session_id}{TRANSCRIPT_SUFFIX}"


def prepare_claude_runtime(artifacts: RunArtifacts) -> ClaudeRuntime:
    try:
        root = private_runtime_root(artifacts.run_dir.name, run_dir=artifacts.run_dir)
    except OSError as exc:
        raise RunnerError(f"Could not prepare the private Claude runtime: {exc}") from exc
    try:
        scratch = root / "scratch"
        session_id = claude_cli.run_session_id(artifacts.run_dir.name)
        runtime = ClaudeRuntime(root, scratch, _prepare_scratch(scratch), session_id)
        for directory in (runtime.workspace, runtime.session_dir, runtime.claude_temp):
            directory.mkdir(mode=0o700)
        exports = " ".join(f"{name}={shlex.quote(runtime.scratch_env[name])}" for name in ("TMPDIR", "TMP", "TEMP"))
        write_private_text(runtime.shell_env_path, f"export {exports}\n")
    except Exception as exc:
        left = remove_private_runtime(root)
        kept = f"; {root} could not be fully removed" if left is not None else ""
        raise RunnerError(f"Could not prepare the private Claude runtime at {root}: {exc}{kept}") from exc
    return runtime


async def ensure_claude_ready(binary: str, cwd: Path, env: dict[str, str], deadline: float) -> dict[str, str]:
    """Check the CLI's version and sign-in; the credential variable the run needs, empty for a stored sign-in."""
    await ensure_minimum_version(
        binary,
        minimum=MINIMUM_CLAUDE_VERSION,
        product="Claude Code",
        missing_message=f"Claude Code not found: {binary}. Set CLAUDE_BINARY or install `claude`.",
        cwd=cwd,
        env=env,
        deadline=deadline,
    )
    process = await _create_process_with_deadline([binary, "auth", "status"], cwd, env, deadline)
    stdout, _stderr = await _communicate_with_deadline(process, deadline, b"")
    with suppress(ValueError, AttributeError):
        if json.loads(stdout).get("loggedIn") is True:
            return {}
    for name in claude_cli.SIGN_IN_VARIABLES:
        if value := os.environ.get(name):
            return {name: value}
    raise RunnerError(
        "Claude Code is not signed in. Run `claude auth login`, or set CLAUDE_CODE_OAUTH_TOKEN (from `claude "
        "setup-token`) or ANTHROPIC_API_KEY where your MCP client starts Dobby, then restart the client."
    )


def check_transcript(path: Path) -> None:
    try:
        found = os.lstat(path)
    except OSError as exc:
        raise RunnerError(f"The restored session {path.name} cannot be read: {exc.strerror or exc}.") from None
    if not stat.S_ISREG(found.st_mode) or found.st_size == 0:
        raise RunnerError(f"The restored session {path.name} is empty or not a regular file.")


def collect_transcript(runtime: ClaudeRuntime) -> bool:
    """Move the finished run's transcript into its private runtime; whether there was one."""
    kept = runtime.transcript(runtime.session_id)
    for path in (claude_cli.config_dir() / "projects").glob(f"*/{kept.name}"):
        with suppress(OSError):
            shutil.move(path, kept)
            claude_cli.remove_if_empty(path.parent)
            return True
    return False


def missing_sandbox_folders(checkouts: Iterable[Path]) -> tuple[Path, ...]:
    """The folders Claude Code makes in each of ``checkouts`` for every sandboxed command, where not there yet.

    Deepest first, as ``claude_cli.remove_run_traces`` removes them.
    """
    staging = [checkout / ".claude" / ".cc-writes" for checkout in checkouts]
    return tuple(path for folder in staging for path in (folder, folder.parent) if not os.path.lexists(path))
