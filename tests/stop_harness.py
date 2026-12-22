"""Shared helpers for the stop, shutdown and sweep tests: fake workers and a real stdio server.

The fake ``agy``/``codex`` are shell wrappers around ``fixtures/stop_fake_worker.py``.
``DobbyServer`` starts ``dobby-subagent-mcp`` in its own session, the way an MCP
client does, with HOME, TMPDIR, the private runtime base and CODEX_HOME all
inside the test's temporary directory, and speaks JSON-RPC over its stdio.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import dobby_subagent_mcp

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FAKE_WORKER = FIXTURES / "stop_fake_worker.py"
SERVER_BOOT = FIXTURES / "stop_server.py"
# The directory the package under test was imported from, so a server
# subprocess runs the same code (another checkout's, an installed wheel's).
PACKAGE_PARENT = Path(dobby_subagent_mcp.__file__).resolve().parents[1]
MODELS = {"codex": "gpt-fake", "gemini": "gemini-3-pro"}


def make_fake_bins(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    bins: dict[str, Path] = {}
    for name in ("agy", "codex"):
        wrapper = directory / name
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" -I "{FAKE_WORKER}" {name} "$@"\n', encoding="utf-8"
        )
        wrapper.chmod(0o755)
        bins[name] = wrapper
    return bins


def make_fake_codex_home(directory: Path) -> Path:
    (directory / "sessions").mkdir(parents=True, exist_ok=True)
    (directory / "auth.json").write_text('{"auth_mode": "fake"}\n', encoding="utf-8")
    (directory / "config.toml").write_text("", encoding="utf-8")
    return directory


def init_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "README.md").write_text("stop test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "README.md"], check=True)
    subprocess.run(
        ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "i"],
        check=True,
    )
    return path


def wait_for(predicate, timeout: float, interval: float = 0.02):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {getattr(predicate, '__name__', predicate)}")
        time.sleep(interval)


def pid_alive(pid: int) -> bool:
    """True for a live process; a zombie awaiting its parent counts as dead."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def worker_state(run_dir: Path) -> dict | None:
    try:
        return json.loads((run_dir / "fake-worker.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def kill_group_quietly(pgid: int | None) -> None:
    # A worker reports its own group. If a regression ever launched it without
    # its own session, that group is pytest's, and killing it would take down
    # the test run and whatever started it.
    if pgid is not None and pgid > 1 and pgid != os.getpgrp():
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)


class DobbyServer:
    """A real Dobby stdio server in its own session, driven over JSON-RPC."""

    def __init__(self, root: Path, *, env: dict[str, str] | None = None, runtime_base: Path | None = None) -> None:
        self.root = root
        self.home = root / "home"
        self.runtime_base = runtime_base or root / "runtime-base"
        bins = make_fake_bins(root / "bin")
        self.stderr_path = root / f"server-{time.monotonic_ns()}.stderr"
        self.home.mkdir(parents=True, exist_ok=True)
        (root / "server-tmp").mkdir(exist_ok=True)
        full_env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"VIRTUAL_ENV", "DOBBY_ACTIVE", "XDG_CACHE_HOME", "PYTHONPATH", "AGY_BINARY", "CODEX_BINARY"}
            and not key.startswith(("CLAUDE", "ANTHROPIC"))
        }
        full_env.update(
            HOME=str(self.home),
            TMPDIR=str(root / "server-tmp"),
            PYTHONPATH=str(PACKAGE_PARENT),
            PYTHONDONTWRITEBYTECODE="1",
            AGY_BINARY=str(bins["agy"]),
            CODEX_BINARY=str(bins["codex"]),
            CLAUDE_BINARY=str(root / "bin" / "no-claude"),
            CODEX_HOME=str(make_fake_codex_home(root / "codex-home")),
            DOBBY_TEST_RUNTIME_BASE=str(self.runtime_base),
            FAKE_SILENCE="60",
        )
        full_env.update(env or {})
        self._stderr = open(self.stderr_path, "wb")  # noqa: SIM115 - closed in close()
        self.process = subprocess.Popen(
            [sys.executable, str(SERVER_BOOT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env=full_env,
            start_new_session=True,
        )
        self.responses: dict[int, dict] = {}
        self._next_id = 1
        self._condition = threading.Condition()
        self._eof = False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    # ------------------------------------------------------------ JSON-RPC
    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if "id" in message and ("result" in message or "error" in message):
                with self._condition:
                    self.responses[message["id"]] = message
                    self._condition.notify_all()
        with self._condition:
            self._eof = True
            self._condition.notify_all()

    def send(self, payload: dict) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def request(self, method: str, params: dict) -> int:
        request_id = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        return request_id

    def response(self, request_id: int, timeout: float = 30.0) -> dict:
        deadline = time.monotonic() + timeout
        with self._condition:
            while request_id not in self.responses:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._eof:
                    raise AssertionError(f"no response to {request_id}; stderr:\n{self.stderr()}")
                self._condition.wait(remaining)
            return self.responses[request_id]

    def initialize(self) -> None:
        request_id = self.request(
            "initialize",
            {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "stoptest", "version": "0"}},
        )
        self.initialize_response = self.response(request_id, timeout=60)
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call(self, name: str, arguments: dict) -> int:
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def result(self, request_id: int, timeout: float = 30.0) -> dict:
        response = self.response(request_id, timeout)
        assert "result" in response, response
        return response["result"].get("structuredContent") or {}

    def cancel(self, request_id: int) -> None:
        self.send(
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": request_id, "reason": "t"}}
        )

    def close_stdin(self) -> None:
        assert self.process.stdin is not None
        with suppress(OSError):
            self.process.stdin.close()

    # ------------------------------------------------------------ lifecycle
    def wait_exit(self, timeout: float) -> int:
        return self.process.wait(timeout=timeout)

    def stderr(self) -> str:
        with suppress(OSError):
            return self.stderr_path.read_text(encoding="utf-8", errors="replace")
        return ""

    def close(self) -> None:
        if self.process.poll() is None:
            kill_group_quietly(self.process.pid)
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=10)
        self.close_stdin()
        self._reader.join(timeout=5)
        if self.process.stdout is not None:
            self.process.stdout.close()
        self._stderr.close()
