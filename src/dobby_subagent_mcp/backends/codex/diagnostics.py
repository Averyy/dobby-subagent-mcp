"""Reading Codex output: sandbox violations, error messages and stalls."""

from __future__ import annotations

import json
import re

from dobby_subagent_mcp.jsonl import parse_jsonl_text


_STALL_LINE_MAX_CHARS = 240


def _collect_sandbox_violations(stdout: str) -> list[str]:
    """Sandbox violations the ``--json`` stream reports, first seen first.

    Structural where the stream allows (codex-rs/exec/src/exec_events.rs,
    the same in 0.169, 0.171 and 0.174): a command item that ends
    ``declined`` was rejected rather than run, and a ``file_change`` item
    that ends ``failed`` is a patch that did not apply. A command the sandbox
    stops is reported as an ordinary ``failed`` command
    (codex-rs/core/src/tools/events.rs maps ``SandboxErr::Denied`` to its
    output), so only a failed command's own output is read for the denial.
    Nothing else in the stream, and nothing on stderr, is: under ``--json``
    exec writes no command output to stderr.
    """
    violations: list[str] = []
    for payload in parse_jsonl_text(stdout):
        item = payload.get("item")
        if payload.get("type") != "item.completed" or not isinstance(item, dict):
            continue
        found: list[str] = []
        if item.get("type") == "file_change":
            if item.get("status") == "failed":
                found.append(_failed_patch_violation(item))
        elif item.get("type") == "command_execution":
            output = item.get("aggregated_output")
            output_text = output if isinstance(output, str) else ""
            if item.get("status") == "declined":
                command = item.get("command")
                reason = output_text.strip().splitlines()[0] if output_text.strip() else "no reason given"
                found.append(f"Codex declined to run {command!r}: {reason}")
            elif item.get("status") == "failed":
                found.extend(
                    violation
                    for violation in (_sandbox_violation_from_text(line) for line in output_text.splitlines())
                    if violation is not None
                )
        for violation in found:
            if violation not in violations:
                violations.append(violation)
    return violations


def _failed_patch_violation(item: dict) -> str:
    """A ``failed`` patch, named by the paths it changes.

    The item carries only ``changes[{path, kind}]`` and its status, never the
    reason, and exec reports a ``declined`` patch as ``failed`` too
    (event_processor_with_jsonl_output.rs). A patch gets an item only once
    Codex's own path check has let it through (codex-rs/core/src/tools/
    handlers/apply_patch.rs), so in a sandboxed run the usual cause is the
    sandbox refusing the write: "Failed to create parent directories" or
    "Failed to write file" from the sandboxed writer. A patch the path check
    itself rejects ("patch rejected: writing outside of the project") emits
    no item at all.
    """
    changes = item.get("changes")
    paths = [
        change["path"]
        for change in (changes if isinstance(changes, list) else [])
        if isinstance(change, dict) and isinstance(change.get("path"), str)
    ]
    return (
        f"Codex could not apply a patch to {', '.join(paths) or 'unnamed files'}: the sandbox denied the write, "
        "or it failed another way the --json stream does not tell apart"
    )


def _sandbox_violation_from_text(line: str) -> str | None:
    """A sandbox denial a command printed, or None for any other line."""
    normalized = " ".join(line.split())
    if not normalized or _looks_like_json_fragment(normalized) or _looks_like_code_or_test_snippet(normalized):
        return None
    lower = normalized.lower()
    if _contains_word(lower, "sandbox") and (
        any(_contains_word(lower, token) for token in ("blocked", "denied", "forbidden", "disallowed"))
        or "sandbox violation" in lower
        or "sandbox not permitted" in lower
    ):
        return normalized
    if any(token in lower for token in ("permission denied", "operation not permitted", "read-only file system")):
        if any(token in lower for token in ("sandbox", "write", "writing", "creating", "opening", "mkdir", "network", "exec", "access", "socket", "/")):
            return normalized
    return None


def _codex_project_trust_warning(stderr: str) -> str | None:
    """Surface the CLI's trust diagnostic even when the worker succeeds.

    Codex 0.169 no longer implicitly trusts project config in workspace-write
    exec runs. Match its own stderr warning, rather than task output on stdout,
    and point callers to the persistent parent config: trust saved inside a
    Dobby child's private runtime disappears when that runtime is deleted.
    """
    if not any(
        line.startswith("warning: Untrusted project-local configuration is disabled.")
        for line in stderr.splitlines()
    ):
        return None
    return (
        "Codex disabled untrusted project-local configuration and MCP servers. "
        "If you intend to enable them, save project trust in your normal Codex configuration "
        "by running `codex exec --trust` in the target repo before rerunning Dobby. "
        "Dobby copies that configuration into a temporary runtime; trust saved only inside "
        "a Dobby run is discarded. Explicitly untrusted projects require updating their saved "
        "trust setting first."
    )


def _codex_home_access_message(path: str, *, subject: str, verb: str) -> str:
    return (
        f"Codex CLI {verb} {subject} at {path}. "
        "Dobby seeds a private per-run Codex home for child runs, so the server process needs read access "
        "to the parent Codex auth/config files and read/write access to the private runtime home it creates "
        "under the user's cache directory (~/Library/Caches/dobby on macOS)."
    )


def _contains_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _looks_like_json_fragment(line: str) -> bool:
    if line in {"{", "}", "[", "]", "},", "],"}:
        return True
    if line.startswith('"') and ":" not in line:
        return True
    return False


def _looks_like_code_or_test_snippet(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False

    stripped = re.sub(r"^[^:\s][^:]*:\d+:\s+", "", stripped, count=1)
    stripped = re.sub(r"^\d+(?::|\s+)", "", stripped, count=1).lstrip()
    if re.match(r"^[\"'].*[\"'],?$", stripped):
        return True

    code_prefixes = (
        "assert ",
        "return ",
        "def ",
        "class ",
        "if ",
        "elif ",
        "else:",
        "for ",
        "while ",
        "with ",
        "try:",
        "except ",
        "raise ",
        "from ",
        "import ",
        "or ",
        "and ",
    )
    if stripped.startswith(code_prefixes):
        return True

    if "->" in stripped or "==" in stripped or "!=" in stripped:
        return True

    if stripped.startswith(("(", "[", "{")) and stripped.endswith((")", "]", "}")):
        return True

    return False


def _first_meaningful_output_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        if isinstance(payload, dict) and payload.get("type"):
            # Codex --json wraps API errors in events. Surface them so the
            # final ToolResponse summary doesn't bury the actual reason in
            # the events.jsonl artifact while showing only stderr trace
            # noise to the caller.
            payload_type = payload.get("type")
            if payload_type in ("error", "turn.failed"):
                extracted = _extract_codex_error_message(payload)
                if extracted:
                    return extracted
            continue
        return stripped
    return None


# Substrings that identify a codex authentication/token failure in a
# top-level error message. Codex surfaces these when the saved login can no
# longer be used or refreshed (expired access token, rotated/"reused" refresh
# token, 401 from the ChatGPT backend or the built-in ``codex_apps``
# connector). None of these are recoverable by retrying — the user must
# re-authenticate — so we attach an explicit, actionable hint.
_AUTH_FAILURE_SIGNATURES = (
    "refresh token",
    "refresh_token_reused",
    "access token",
    "authentication token",
    "token_expired",
    "token expired",
    "sign in again",
    "signing in again",
    "sign back in",
    "log back in",
    "not authenticated",
    "401 unauthorized",
)

_CODEX_AUTH_HINT = (
    "Codex authentication has expired and cannot be refreshed automatically — "
    "run `codex logout && codex login` to re-authenticate, then retry."
)


def _augment_codex_error(message: str) -> str:
    """Append an actionable re-login hint when a codex error is an auth failure.

    ``codex login status`` reports "Logged in" even with a dead token, and a
    spent refresh token cannot self-heal, so without this hint callers retry a
    permanently failing run instead of re-authenticating.
    """
    lowered = message.lower()
    if any(signature in lowered for signature in _AUTH_FAILURE_SIGNATURES):
        return f"{message} [Dobby] {_CODEX_AUTH_HINT}"
    return message


def _extract_codex_error_message(payload: dict) -> str | None:
    candidate = payload.get("message")
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip()
    error_obj = payload.get("error")
    if isinstance(error_obj, dict):
        for key in ("message", "summary"):
            value = error_obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    elif isinstance(error_obj, str) and error_obj.strip():
        return error_obj.strip()
    return None


_RECONNECT_NOTICE = "Reconnecting..."


def _first_codex_stdout_error(stdout: str) -> str | None:
    """The first top-level error event in Codex's JSONL stdout, or the first reconnect notice when it logs no other.

    Codex reports each retry as an error event, ``Reconnecting... 1/5 (...)``,
    so a passing network fault can come before the error that ended the run.
    """
    if not stdout:
        return None
    reconnecting = None
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("type") in ("error", "turn.failed"):
            extracted = _extract_codex_error_message(payload)
            if extracted and not extracted.startswith(_RECONNECT_NOTICE):
                return extracted
            reconnecting = reconnecting or extracted
    return reconnecting


def _stall_diagnostics(stderr: str, stdout: str, threshold_seconds: float) -> str:
    stderr_bytes = len(stderr.encode("utf-8")) if stderr else 0
    stdout_bytes = len(stdout.encode("utf-8")) if stdout else 0
    last_line = _last_non_trace_line(stderr)
    last_line_ts = _last_trace_timestamp(stderr)
    parts = [
        f"Codex produced no stdout or stderr activity for {int(threshold_seconds)} seconds and was killed as stalled.",
        f"Totals at kill: stderr {stderr_bytes} bytes, stdout {stdout_bytes} bytes.",
    ]
    if last_line_ts:
        parts.append(f"Last trace timestamp: {last_line_ts}.")
    if last_line:
        snippet = last_line.strip()
        if len(snippet) > _STALL_LINE_MAX_CHARS:
            snippet = snippet[:_STALL_LINE_MAX_CHARS].rstrip() + "…"
        parts.append(f"Last stderr non-trace line: {snippet!r}.")
    if stderr_bytes == 0:
        parts.append("No SSE activity was observed — the request likely stalled before the model opened its response stream.")
    return " ".join(parts)


def _last_non_trace_line(stderr: str) -> str | None:
    if not stderr:
        return None
    for line in reversed(stderr.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if "codex_api::" in stripped or " TRACE " in stripped or " DEBUG " in stripped:
            continue
        return stripped
    return None


_TRACE_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)")


def _last_trace_timestamp(stderr: str) -> str | None:
    if not stderr:
        return None
    for line in reversed(stderr.splitlines()):
        match = _TRACE_TS_RE.match(line)
        if match:
            return match.group(1)
    return None
