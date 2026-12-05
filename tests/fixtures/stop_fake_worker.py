"""Fake ``agy`` / ``codex`` for the stop and sweep tests. Never contacts a model.

Invoked as ``python stop_fake_worker.py <agy|codex> <cli args...>`` by a tiny
shell wrapper the tests write. Catalog, version, sign-in and MCP listing probes answer at once. A
worker run reads its prompt, starts a grandchild in its own process group
(like an MCP server or a shell command), records its pids in
``<run_dir>/fake-worker.json`` and then stays silent for ``FAKE_SILENCE``
seconds before answering.

``FAKE_IGNORE_TERM=1`` makes the worker and its grandchild ignore SIGTERM, so
only a SIGKILL stops them. ``FAKE_PROBE_SLEEP`` delays the catalog probes.
The usage probes report ``FAKE_CODEX_USED_PERCENT`` of Codex's 5-hour window
used and ``FAKE_GEMINI_REMAINING`` of Gemini's left.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time

NAME = sys.argv[1]
ARGS = sys.argv[2:]
RESULT = {
    "summary": "fake done",
    "completeness": "full",
    "important_facts": ["fake"],
    "next_steps": [],
    "files_changed": [],
    "warnings": [],
    "refused": False,
    "file_diffs": [],
}


def _probe_pause() -> None:
    time.sleep(float(os.environ.get("FAKE_PROBE_SLEEP", "0")))


if NAME == "agy":
    if ARGS[:1] == ["--version"]:
        print("agy 1.5.24")
        sys.exit(0)
    if ARGS[:1] == ["usage"]:
        print(json.dumps({"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [{
            "name": "Gemini Models",
            "buckets": [
                {"window": "weekly", "remaining_fraction": 1, "reset_time": "2026-12-10T21:36:41Z"},
                {"window": "5h", "remaining_fraction": float(os.environ.get("FAKE_GEMINI_REMAINING", "1")),
                 "reset_time": "2026-12-05T21:02:11Z"},
            ],
        }]}}}))
        sys.exit(0)
    if ARGS[:1] == ["models"]:
        _probe_pause()
        print("Fetching models...")
        for effort, label in (("low", "Low"), ("medium", "Medium"), ("high", "High")):
            print(f"gemini-3-pro-{effort}   Gemini 3 Pro ({label})")
        sys.exit(0)
else:
    if ARGS[:2] == ["debug", "models"]:
        _probe_pause()
        print(json.dumps({"models": [{
            "slug": "gpt-fake", "description": "fake", "priority": 1, "visibility": "list",
            "supported_reasoning_levels": [{"effort": e} for e in ("low", "medium", "high")],
        }]}))
        sys.exit(0)
    if ARGS[:1] == ["app-server"]:
        # Answers while stdin stays open, like the real app server.
        used = int(os.environ.get("FAKE_CODEX_USED_PERCENT", "0"))
        replies = {
            0: {"userAgent": "fake"},
            1: {"account": {"type": "chatgpt", "planType": "plus"}, "requiresOpenaiAuth": True},
            2: {"ordinaryUsageAllowed": used < 100, "rateLimits": {
                "limitId": "codex",
                "primary": {"usedPercent": used, "windowDurationMins": 300, "resetsAt": 1796515121},
                "secondary": {"usedPercent": 1, "windowDurationMins": 10080, "resetsAt": 1796941765},
                "credits": {"hasCredits": False, "unlimited": False, "balance": "0"},
                "rateLimitReachedType": "rate_limit_reached" if used >= 100 else None,
            }},
        }
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("id") in replies:
                print(json.dumps({"id": request["id"], "result": replies[request["id"]]}), flush=True)
        sys.exit(0)
    if ARGS[:2] == ["features", "list"]:
        print("multi_agent_v2                     experimental       true")
        sys.exit(0)
    if ARGS[:1] == ["--version"]:
        print("codex-cli 0.170.0")
        sys.exit(0)
    if ARGS[:2] == ["login", "status"]:
        print("Logged in using ChatGPT", file=sys.stderr)
        sys.exit(0)
    if ARGS[-3:] == ["mcp", "list", "--json"]:
        print("[]")
        sys.exit(0)


def _arg_after(flag: str) -> str:
    return ARGS[ARGS.index(flag) + 1]


prompt = sys.stdin.buffer.read()
if NAME == "agy":
    # agy reads a private copy of the schema, so the run directory comes from
    # the repository the prompt names and the run id Dobby exports.
    _content = json.loads(prompt)["message"]["content"]
    _repo = re.search(r"The repository is at (.+?)\. Use absolute paths", _content).group(1)
    RUN_DIR = os.path.join(_repo, ".dobby", "runs", os.environ["DOBBY_RUN_ID"])
else:
    RUN_DIR = os.path.dirname(_arg_after("--output-last-message"))
LOG = os.path.join(RUN_DIR, "fake-worker.log")


def log(message: str) -> None:
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(f"{time.time():.3f} {message}\n")


IGNORE_TERM = os.environ.get("FAKE_IGNORE_TERM") == "1"
if IGNORE_TERM:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    def _on_term(signum, _frame):  # type: ignore[no-untyped-def]
        log(f"worker got {signal.Signals(signum).name}")
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)

# Inherits SIG_IGN for SIGTERM when the worker ignores it.
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-c", "import time; time.sleep(600)", "stoptest-grandchild", RUN_DIR],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
state = {
    "name": NAME,
    "pid": os.getpid(),
    "pgid": os.getpgrp(),
    "sid": os.getsid(0),
    "grandchild_pid": grandchild.pid,
    "argv": sys.argv,
    "home": os.environ.get("HOME"),
    "run_id": os.environ.get("DOBBY_RUN_ID"),
    "prompt_bytes": len(prompt),
}
temporary = os.path.join(RUN_DIR, ".fake-worker.json.tmp")
with open(temporary, "w", encoding="utf-8") as handle:
    json.dump(state, handle)
os.replace(temporary, os.path.join(RUN_DIR, "fake-worker.json"))
log(f"started pid={state['pid']} grandchild={grandchild.pid}")


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


if NAME == "agy":
    emit({"event": "init", "session_id": "fake"})
    emit({"event": "step_update", "step_update": {"step_index": 0, "step_type": "agent_response",
                                                   "text_delta": "Looking at the repo."}})
else:
    emit({"type": "thread.started", "thread_id": "fake-thread"})
    emit({"type": "turn.started"})

time.sleep(float(os.environ.get("FAKE_SILENCE", "60")))
if NAME == "agy":
    emit({"event": "result", "result": {"status": "SUCCESS", "structured_output": RESULT}})
else:
    with open(_arg_after("--output-last-message"), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(RESULT))
    emit({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}})
log("normal exit")
grandchild.terminate()
sys.exit(0)
