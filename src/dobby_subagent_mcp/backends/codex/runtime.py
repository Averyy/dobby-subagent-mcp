"""The private per-run Codex home and CLI capability checks."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dobby_subagent_mcp.backends.codex.diagnostics import _codex_home_access_message
from dobby_subagent_mcp.binaries import _short_output_excerpt, ensure_minimum_version
from dobby_subagent_mcp.errors import RunnerError, UnreadableConfigError
from dobby_subagent_mcp.fsutil import write_private_text
from dobby_subagent_mcp.models import RunArtifacts
from dobby_subagent_mcp.ownership import WORKSPACE_DIRNAME, cleanup_private_runtime
from dobby_subagent_mcp.process import _communicate_with_deadline, _create_process_with_deadline
from dobby_subagent_mcp.paths import (
    parse_toml_config,
    private_runtime_base,
    private_runtime_root,
    read_user_config,
)


# The oldest codex-cli Dobby runs: project trust (0.169), the multi-agent v2
# rollout shapes the review validator reads (child sessions in v2 mode), and
# a spawned child thread keeping its parent's sandbox restrictions, such as
# the permission profile's read-only .git (0.170, #60936 and #61134).
MINIMUM_CODEX_VERSION = (0, 170, 0)


_GLOBAL_CLAUDE_DIR = Path("~/.claude").expanduser()
_GLOBAL_CODEX_DIR = Path("~/.codex").expanduser()
_CONFIG_PATH_DELIMITERS = " \t\r\n\"',[](){}"
_CONFIG_PATH_TRAILING_PUNCTUATION = ",.;:)]}>"
# EXEC_DEFAULT_LOG_FILTER in codex-rs/exec/src/lib.rs, used when RUST_LOG is
# unset, as of codex-cli 0.174. Its codex_mcp_startup=warn directive keeps the
# "MCP server unavailable" warnings; the target does not exist before 0.174,
# where the directive matches nothing and the filter is 0.170's. Setting
# RUST_LOG also drops the McpWorkerFilter codex exec adds to its default
# (exec_stderr_env_filter), which hides rmcp transport-worker failures that
# can quote an HTTP MCP server's URL, credentials included, and that the
# server's own startup and tool-call errors already report. stderr.log lives
# in the repository's .dobby/runs, so the target is turned off instead.
_CODEX_EXEC_DEFAULT_LOG_FILTER = (
    "error,codex_mcp_startup=warn,opentelemetry_sdk=off,opentelemetry_otlp=off,rmcp::transport::worker=off"
)


@dataclass(frozen=True)
class ChildRuntimeContext:
    private_root: Path
    codex_home: Path
    claude_config_dir: Path
    home_config_path: Path
    env_overrides: dict[str, str]
    # The child's TMPDIR and cache roots, ``<private_root>/scratch``: outside
    # the repository, beside but never inside the copied credentials. It can
    # grow large, so it is removed separately, and its removal failing is only
    # a warning.
    scratch_root: Path
    # Every MCP server Codex loads for the run, from every config layer, with
    # its transport (``list_codex_mcp_servers``). The worker fills it before
    # launch; the launch turns off each one the role does not use.
    listed_mcp_servers: dict[str, dict[str, object]] = field(default_factory=dict)

    @property
    def workspace(self) -> Path:
        """An empty directory no worker writes: where MCP servers start, and where a no-repo run works."""
        return self.private_root / WORKSPACE_DIRNAME


async def ensure_codex_ready(
    codex_binary: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float,
    *,
    home_config_path: Path | None = None,
    needs_sign_in: bool = True,
    minimum_version: tuple[int, int, int] = MINIMUM_CODEX_VERSION,
    needed_for: str | None = None,
) -> None:
    """Refuse a Codex CLI older than ``minimum_version``, or one that cannot sign in.

    The gate is the CLI version, not ``codex features list``: every supported
    release has ``multi_agent_v2``, which Dobby enables explicitly for a
    multi-agent review. Then ``codex login status`` runs the same way, so the
    run fails before launch with an explanation rather than at its first model
    request. ``home_config_path`` is the private copy of the user's config,
    which says whether the run's model provider needs Codex's own sign-in;
    ``needs_sign_in`` is False when Dobby chose a provider that does not.
    """
    await ensure_minimum_version(
        codex_binary,
        minimum=minimum_version,
        needed_for=needed_for,
        product="codex-cli",
        missing_message=f"Codex executable not found: {codex_binary}",
        cwd=cwd,
        env=env,
        deadline=deadline,
    )
    if needs_sign_in:
        await ensure_codex_signed_in(codex_binary, cwd, env, deadline, home_config_path=home_config_path)


async def ensure_codex_signed_in(
    codex_binary: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float,
    *,
    home_config_path: Path | None,
) -> None:
    """Refuse a run whose private ``CODEX_HOME`` holds no credentials Codex can load.

    ``codex login status`` (codex-rs/cli/src/login.rs, run_login_status, the
    same in 0.169, 0.171 and 0.174) loads the config and the stored
    credentials and exits 1 with "Not logged in" when there are none. That
    covers every way the credential store can point away from the copied
    ``auth.json``: ``cli_auth_credentials_store`` set to ``keyring``, ``auto``
    or ``ephemeral`` by ``config.toml``, ``/etc/codex/config.toml``,
    ``/etc/codex/requirements.toml`` or a managed profile. It sends no model
    request, and for file or keyring ChatGPT and API-key credentials no
    request at all. It ignores ``CODEX_API_KEY``, which authenticates
    ``codex exec`` by itself, so that skips the check, as does a model
    provider that does not use Codex's sign-in.

    Run from ``cwd``, the private scratch directory, with the child's
    environment, and bounded by ``deadline``: a probe that outlives it raises
    ``asyncio.TimeoutError``, so the run reports a timeout.
    """
    if env.get("CODEX_API_KEY"):
        return
    if home_config_path is not None and not _provider_uses_codex_sign_in(home_config_path):
        return
    try:
        process = await _create_process_with_deadline([codex_binary, "login", "status"], cwd, env, deadline)
    except FileNotFoundError as exc:
        raise RunnerError(f"Codex executable not found: {codex_binary}") from exc
    stdout, stderr = await _communicate_with_deadline(process, deadline, b"")
    if process.returncode == 0:
        return
    reported = (
        _short_output_excerpt(stderr.decode("utf-8", errors="replace"))
        or _short_output_excerpt(stdout.decode("utf-8", errors="replace"))
        or f"exit {process.returncode}"
    )
    raise RunnerError(
        f"Codex cannot sign in from Dobby's private per-run CODEX_HOME (`codex login status`: {reported}). "
        "Dobby copies only the auth.json from your CODEX_HOME, so credentials Codex keeps in the system "
        "keyring or in memory are not there: Codex keys keyring credentials by the CODEX_HOME path. Check "
        'cli_auth_credentials_store, which can be "keyring", "auto" or "ephemeral" in your config.toml, '
        "/etc/codex/config.toml, /etc/codex/requirements.toml or a managed profile. Dobby requires file-based "
        'credentials: set cli_auth_credentials_store = "file" and run `codex login` again, or provide '
        "CODEX_API_KEY."
    )


async def list_codex_mcp_servers(
    codex_binary: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float,
    overrides: Sequence[str],
) -> dict[str, dict[str, object]]:
    """Every MCP server Codex loads for this run, from every config layer, with its transport, by name.

    Dobby reads only the user's config and the repository's
    ``.codex/config.toml`` itself, but Codex also loads ``/etc/codex/
    config.toml``, a macOS managed profile and a cloud-managed bundle, and a
    server defined only there would otherwise stay on. ``codex mcp list
    --json`` (codex-rs/cli/src/mcp_cmd.rs, run_list, the same in 0.169, 0.171
    and 0.174) loads the configuration the way ``codex exec`` does and prints
    a JSON array of ``{"name", "enabled", "transport": {"type": "stdio",
    "command", ...} or {"type": "streamable_http", "url", ...}, ...}``.

    It never starts a stdio server or runs an ``http_headers_helper``
    (codex-rs/codex-mcp/src/mcp/auth.rs, compute_auth_status). It does ask
    an *enabled* streamable HTTP server for its OAuth metadata when Codex
    holds no token, header or bearer variable for it, so ``overrides`` (the
    run's own ``-c`` values, which turn off every server Dobby already knows
    of, and the ``apps`` and ``plugins`` connectors) keep that to the servers
    the run would connect to anyway and to those Dobby has not seen yet.

    Run from ``cwd``, the private scratch directory, with the child's
    environment, and bounded by ``deadline`` like ``codex login status``. A
    listing that fails or cannot be read stops the run: launching anyway
    would leave a server Dobby could not see running outside the sandbox.
    """
    argv = [codex_binary, *(part for override in overrides for part in ("-c", override)), "mcp", "list", "--json"]
    try:
        process = await _create_process_with_deadline(argv, cwd, env, deadline)
    except FileNotFoundError as exc:
        raise RunnerError(f"Codex executable not found: {codex_binary}") from exc
    stdout, stderr = await _communicate_with_deadline(process, deadline, b"")
    text = stdout.decode("utf-8", errors="replace")
    servers = _parse_mcp_listing(text) if process.returncode == 0 else None
    if servers is None:
        error_text = stderr.decode("utf-8", errors="replace")
        reported = _short_output_excerpt(error_text) or _short_output_excerpt(text) or "no output"
        raise RunnerError(
            f"Dobby could not list the MCP servers Codex would start (`codex mcp list --json`, exit "
            f"{process.returncode}: {reported}), so it did not start Codex: a server it cannot see would run "
            "outside the sandbox."
        )
    return servers


def _parse_mcp_listing(text: str) -> dict[str, dict[str, object]] | None:
    """``codex mcp list --json`` as ``{name: transport}``, or None when it is not that shape."""
    try:
        entries = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(entries, list):
        return None
    servers: dict[str, dict[str, object]] = {}
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str):
            return None
        transport = entry.get("transport")
        servers[name] = transport if isinstance(transport, dict) else {}
    return servers


# The built-in provider that uses Codex's own sign-in (requires_openai_auth in
# codex-rs/model-provider-info). The other built-ins (Bedrock, GCP, Ollama,
# LM Studio) authenticate without it.
_CODEX_SIGN_IN_PROVIDER = "openai"


def _provider_uses_codex_sign_in(config_path: Path) -> bool:
    """Whether the run's model provider needs Codex's sign-in.

    The provider is the active legacy profile's ``model_provider``, else the
    top-level one, else ``openai``. A custom provider needs it only when it
    sets ``requires_openai_auth = true``. A config Dobby cannot read or parse
    counts as needing it: the check then runs, and Codex reports the problem.
    """
    payload, _issue = parse_toml_config(read_user_config(config_path), str(config_path))
    if payload is None:
        return True
    provider = payload.get("model_provider")
    profiles = payload.get("profiles")
    profile_name = payload.get("profile")
    # Checked before the lookup: a list or table there is unhashable.
    profile = profiles.get(profile_name) if isinstance(profiles, dict) and isinstance(profile_name, str) else None
    if isinstance(profile, dict) and isinstance(profile.get("model_provider"), str):
        provider = profile["model_provider"]
    if not isinstance(provider, str) or provider == _CODEX_SIGN_IN_PROVIDER:
        return True
    providers = payload.get("model_providers")
    custom = providers.get(provider) if isinstance(providers, dict) else None
    return isinstance(custom, dict) and custom.get("requires_openai_auth") is True


def _prepare_child_runtime(
    artifacts: RunArtifacts,
    env: Mapping[str, str] | None = None,
    *,
    copy_sign_in: bool = True,
) -> ChildRuntimeContext:
    """The run's private runtime.

    ``copy_sign_in`` is False for a run that does not use Codex's own sign-in,
    which then never reaches it.
    """
    current_env = env or os.environ
    source_codex_home = Path(current_env.get("CODEX_HOME", "~/.codex")).expanduser()
    source_claude_config = Path(current_env.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser()
    if source_codex_home.exists() and (
        not source_codex_home.is_dir() or not os.access(source_codex_home, os.R_OK | os.X_OK)
    ):
        raise RunnerError(
            _codex_home_access_message(
                str(source_codex_home),
                subject="the parent Codex home directory",
                verb="cannot read",
            )
        )
    private_root: Path | None = None
    try:
        private_root = private_runtime_root(artifacts.run_dir.name, run_dir=artifacts.run_dir)
        _ensure_artifact_subdirectory(private_root / WORKSPACE_DIRNAME, "child workspace directory")
        scratch_root = _child_scratch_root(private_root)
        codex_home = _ensure_artifact_subdirectory(private_root / "codex-home", "child Codex home directory")
        _ensure_artifact_subdirectory(codex_home / "sessions", "child Codex sessions directory")
        claude_config_dir = _ensure_artifact_subdirectory(private_root / "claude-config", "child Claude config directory")
        home_config_path = codex_home / "config.toml"
        if copy_sign_in:
            _copy_codex_home_seed_file(
                source_codex_home / "auth.json",
                codex_home / "auth.json",
                subject="the parent Codex auth file",
            )
        _seed_child_codex_config(
            source_codex_home / "config.toml",
            home_config_path,
            source_codex_home=source_codex_home,
            source_claude_config=source_claude_config,
            codex_home=codex_home,
            claude_config_dir=claude_config_dir,
        )
        return ChildRuntimeContext(
            private_root=private_root,
            codex_home=codex_home,
            claude_config_dir=claude_config_dir,
            home_config_path=home_config_path,
            env_overrides=_child_runtime_environment_overrides(
                scratch_root,
                codex_home=codex_home,
                claude_config_dir=claude_config_dir,
                caller_rust_log=current_env.get("RUST_LOG"),
            ),
            scratch_root=scratch_root,
        )
    except RunnerError as exc:
        # The run never starts. Removing the private root also removes the
        # scratch tree inside it.
        if private_root is not None:
            cleanup_issue = cleanup_private_runtime(private_root)
            if cleanup_issue is not None:
                raise type(exc)(f"{exc}. {cleanup_issue}") from exc
        raise
    except Exception as exc:
        cleanup_issue = None
        if private_root is not None:
            cleanup_issue = cleanup_private_runtime(private_root)
        target = private_root / "codex-home" if private_root is not None else private_runtime_base()
        access_message = _codex_home_access_message(
            str(target),
            subject="its private runtime home",
            verb="cannot create",
        )
        if cleanup_issue is not None:
            access_message = f"{access_message}. {cleanup_issue}"
        raise RunnerError(access_message) from exc


def _rewrite_path_prefix(text: str, prefix: str, replacement: str) -> str:
    r"""Replace a path reference in ``text`` only when it ends at a path boundary.

    A bare ``str.replace("~/.codex", ...)`` (or the absolute equivalent) also
    rewrites unrelated sibling names such as ``~/.codex-backup`` →
    ``<codex_home>-backup``, corrupting the mirrored child config. Anchor the
    match so the next character is end-of-string or not a path-name character
    (``[\w-]``). A function replacement keeps characters in ``replacement`` from
    being interpreted as regex backreferences.
    """
    pattern = re.escape(prefix) + r"(?![\w-])"
    return re.sub(pattern, lambda _match: replacement, text)


def _copy_codex_home_seed_file(source: Path, destination: Path, *, subject: str) -> None:
    if not source.exists():
        return
    if not source.is_file() or not os.access(source, os.R_OK):
        raise RunnerError(_codex_home_access_message(str(source), subject=subject, verb="cannot read"))
    try:
        shutil.copy2(source, destination)
    except OSError as exc:
        raise RunnerError(
            _codex_home_access_message(
                str(destination),
                subject=f"the private runtime copy of {subject.removeprefix('the ')}",
                verb="cannot write",
            )
        ) from exc


def _seed_child_codex_config(
    source: Path,
    destination: Path,
    *,
    source_codex_home: Path,
    source_claude_config: Path,
    codex_home: Path,
    claude_config_dir: Path,
) -> None:
    # The user's own config: a symlink to it is followed, but only a regular
    # file within the cap is read, so a FIFO cannot block the server.
    read = read_user_config(source)
    if read.data is None and read.issue is None:
        return
    cannot_read = _codex_home_access_message(str(source), subject="the parent Codex config file", verb="cannot read")
    if read.data is None:
        raise UnreadableConfigError(f"{cannot_read} {read.issue}")
    try:
        payload = read.data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnreadableConfigError(f"{cannot_read} It is not valid UTF-8.") from exc

    source_codex_home = _absolute_path(source_codex_home)
    source_claude_config = _absolute_path(source_claude_config)

    try:
        _mirror_runtime_config_references(payload, source_root=source_codex_home, target_root=codex_home)
        _mirror_runtime_config_references(payload, source_root=source_claude_config, target_root=claude_config_dir)
    except OSError as exc:
        failing_target = getattr(exc, "filename", None) or str(destination)
        raise RunnerError(
            _codex_home_access_message(
                str(failing_target),
                subject="the private runtime copy of the parent Codex config file",
                verb="cannot write",
            )
        ) from exc

    rewritten = _rewrite_path_prefix(payload, str(source_codex_home), str(codex_home))
    rewritten = _rewrite_path_prefix(rewritten, str(source_claude_config), str(claude_config_dir))
    if _same_path(source_codex_home, _GLOBAL_CODEX_DIR):
        rewritten = _rewrite_path_prefix(rewritten, "~/.codex", str(codex_home))
    if _same_path(source_claude_config, _GLOBAL_CLAUDE_DIR):
        rewritten = _rewrite_path_prefix(rewritten, "~/.claude", str(claude_config_dir))

    try:
        write_private_text(destination, rewritten)
    except OSError as exc:
        raise RunnerError(
            _codex_home_access_message(
                str(destination),
                subject="the private runtime copy of the parent Codex config file",
                verb="cannot write",
            )
        ) from exc


def _mirror_runtime_config_references(payload: str, *, source_root: Path, target_root: Path) -> None:
    if not source_root.exists():
        return

    tilde_prefix: str | None = None
    if _same_path(source_root, _GLOBAL_CLAUDE_DIR):
        tilde_prefix = "~/.claude"
    elif _same_path(source_root, _GLOBAL_CODEX_DIR):
        tilde_prefix = "~/.codex"

    mirrored: set[Path] = set()
    for reference in _iter_config_path_references(payload, source_root=source_root, tilde_prefix=tilde_prefix):
        _mirror_runtime_path_reference(reference, source_root=source_root, target_root=target_root, mirrored=mirrored)


def _iter_config_path_references(payload: str, *, source_root: Path, tilde_prefix: str | None) -> list[Path]:
    discovered: list[Path] = []
    seen: set[Path] = set()
    prefixes = [str(source_root)]
    if tilde_prefix is not None:
        prefixes.append(tilde_prefix)

    for prefix in prefixes:
        start = 0
        while True:
            idx = payload.find(prefix, start)
            if idx == -1:
                break
            end = idx + len(prefix)
            while end < len(payload) and payload[end] not in _CONFIG_PATH_DELIMITERS:
                end += 1
            raw = payload[idx:end].rstrip(_CONFIG_PATH_TRAILING_PUNCTUATION)
            if raw:
                if tilde_prefix is not None and raw.startswith(tilde_prefix):
                    relative = raw.removeprefix(tilde_prefix).lstrip("/")
                    resolved = _absolute_path(source_root / relative)
                else:
                    resolved = _absolute_path(Path(raw))
                if resolved not in seen:
                    seen.add(resolved)
                    discovered.append(resolved)
            start = idx + len(prefix)

    return discovered


# Never mirrored out of a parent runtime home: the child gets a fresh
# sessions root, and Dobby's rollout evidence depends on it containing exactly
# one root session — this run's.
# Compared case-folded; see _is_excluded_runtime_reference.
_UNMIRRORABLE_RUNTIME_SUBTREES = frozenset({"sessions"})


def _mirror_runtime_path_reference(
    reference: Path,
    *,
    source_root: Path,
    target_root: Path,
    mirrored: set[Path],
) -> None:
    try:
        relative = reference.relative_to(source_root)
    except ValueError:
        return
    if not reference.exists():
        return
    # Every containment and exclusion decision below is made on the *resolved*
    # path. A lexical check is bypassable three ways that all end in the same
    # place — cloning credentials, caches, or the parent's rollout history into
    # the child runtime: a symlink alias to the home or to sessions/, a `..`
    # segment, or a case variant like `Sessions` on a case-insensitive
    # filesystem.
    if _is_excluded_runtime_reference(reference, source_root=source_root):
        return

    if reference.is_dir():
        source_item = reference
        target_item = target_root / relative
    elif reference.parent == source_root:
        source_item = reference
        target_item = target_root / relative
    else:
        source_item = reference.parent
        try:
            target_item = target_root / source_item.relative_to(source_root)
        except ValueError:
            return
        if _is_excluded_runtime_reference(source_item, source_root=source_root):
            return

    if source_item in mirrored:
        return
    mirrored.add(source_item)

    target_item.parent.mkdir(parents=True, exist_ok=True)
    if source_item.is_dir():
        # The ignore callback resolves each entry, so a symlink nested inside
        # an allowed directory cannot pull the home root or a sessions tree in.
        shutil.copytree(
            source_item,
            target_item,
            dirs_exist_ok=True,
            ignore=lambda directory, names: _excluded_runtime_names(
                Path(directory), names, source_root=source_root
            ),
        )
    else:
        shutil.copy2(source_item, target_item)


def _is_excluded_runtime_reference(reference: Path, *, source_root: Path) -> bool:
    """Whether a config path reference must never be mirrored.

    Decided on resolved paths so a symlink alias, a ``..`` segment, or a case
    variant cannot reach an excluded subtree. Resolving *outside* the runtime
    home is not itself excluded: a symlinked helper directory (for example
    ``~/.claude/mcp-servers`` pointing at a shared checkout) is a supported
    layout, and the caller has already required the reference to be lexically
    inside the home.
    """
    try:
        resolved = reference.resolve()
        resolved_root = source_root.resolve()
    except OSError:
        return True
    try:
        relative = resolved.relative_to(resolved_root)
    except ValueError:
        return False
    if relative == Path("."):
        # A bare reference to the runtime home itself (a plain "~/.codex"
        # mentioned anywhere in config.toml) is not a mirrorable artifact.
        # Copying it would clone the whole parent home into the child's private
        # runtime — auth.json, caches, and every historical session rollout —
        # which is both enormous and enough to break the review: extra rollouts
        # under the child's sessions root make Dobby observe more than one root
        # session and quarantine the run. The seeding path already copies the
        # specific files a child needs.
        return True
    # Case-folded: macOS filesystems are case-insensitive by default, so
    # "Sessions" and "sessions" name the same directory.
    return bool(relative.parts) and relative.parts[0].casefold() in _UNMIRRORABLE_RUNTIME_SUBTREES


def _excluded_runtime_names(
    directory: Path,
    names: list[str],
    *,
    source_root: Path,
) -> set[str]:
    return {
        name
        for name in names
        if _is_excluded_runtime_reference(directory / name, source_root=source_root)
    }


def _absolute_path(path: Path) -> Path:
    expanded = path.expanduser()
    return Path(os.path.abspath(os.fspath(expanded)))


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.samefile(right)
    except OSError:
        return _absolute_path(left) == _absolute_path(right)


def _child_scratch_root(private_root: Path) -> Path:
    return _ensure_artifact_subdirectory(private_root / "scratch", "child scratch directory")


def _child_runtime_environment_overrides(
    runtime_root: Path,
    *,
    codex_home: Path,
    claude_config_dir: Path,
    caller_rust_log: str | None,
) -> dict[str, str]:
    tmp_root = _ensure_artifact_subdirectory(runtime_root / "tmp", "child temp directory")
    cache_root = _ensure_artifact_subdirectory(runtime_root / "cache", "child cache directory")
    uv_cache_root = _ensure_artifact_subdirectory(cache_root / "uv", "child uv cache directory")
    xdg_cache_root = _ensure_artifact_subdirectory(cache_root / "xdg", "child xdg cache directory")

    return {
        "TMPDIR": str(tmp_root),
        "TMP": str(tmp_root),
        "TEMP": str(tmp_root),
        "CODEX_HOME": str(codex_home),
        "CLAUDE_CONFIG_DIR": str(claude_config_dir),
        "CLAUDE_CODE_DISABLE_CRON": "1",
        "UV_CACHE_DIR": str(uv_cache_root),
        "XDG_CACHE_HOME": str(xdg_cache_root),
        "PYTHONDONTWRITEBYTECODE": "1",
        # Works around Codex CLI issue #14048: response.in_progress SSE events
        # are unhandled and produce no visible stderr output during long
        # reasoning phases (especially xhigh), which looks like a hang. Forcing
        # trace-level logging on the SSE response module makes the silent
        # thinking phase emit regular stderr activity so our stall detector
        # can distinguish a real hang from an in-flight response. RUST_LOG
        # replaces codex exec's default filter rather than adding to it, so
        # the default is restated first: without it Codex's own ERROR lines,
        # which Dobby's error summaries read, would vanish from stderr.
        "RUST_LOG": caller_rust_log or f"{_CODEX_EXEC_DEFAULT_LOG_FILTER},codex_api::sse::responses=trace",
    }


def _ensure_artifact_subdirectory(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise RunnerError(f"{label} must not be a symlink: {path}")
    if path.exists():
        if not path.is_dir():
            raise RunnerError(f"{label} is not a directory: {path}")
        return path
    # 0700: child codex-home / sessions / claude-config hold mirrored auth and
    # config that can embed secrets; the runtime cache dirs are private too.
    # Every caller creates the parent first, so no intermediate directory is
    # ever made here with a mode other than 0700.
    path.mkdir(mode=0o700)
    return path
