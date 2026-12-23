"""Fake ``agy`` / ``codex`` for the stop and sweep tests. Never contacts a model.

Invoked as ``python stop_fake_worker.py <agy|codex> <cli args...>`` by a tiny
shell wrapper the tests write. Catalog, version, sign-in and MCP listing probes answer at once. A
worker run reads its prompt, starts a grandchild in its own process group
(like an MCP server or a shell command), records its pids in
``<run_dir>/fake-worker.json`` and then stays silent for ``FAKE_SILENCE``
seconds before answering.

``FAKE_IGNORE_TERM=1`` makes the worker and its grandchild ignore SIGTERM, so
only a SIGKILL stops them. ``FAKE_PROBE_SLEEP`` delays the catalog probes.
``FAKE_DETACHED=1`` also starts a process in a session of its own, as Codex
starts each command, and leaves it running: the state file's ``detached_pid``.
``FAKE_DETACHED=hidden`` starts it without the run's environment, which macOS
hides for its own programs, and stops it on SIGTERM, as the real workers do.
The usage probes report ``FAKE_CODEX_USED_PERCENT`` of Codex's 5-hour window
used and ``FAKE_GEMINI_REMAINING`` of Gemini's left; the run-usage knobs below
make each finished worker run use some more.

continue_run: ``FAKE_SESSION_ID`` makes a Codex run report that thread id and
write its rollout under ``$CODEX_HOME/sessions``, as Codex does. A run whose
argv ends ``fork <id> -`` exits 1 with Codex's "Session not found" unless that
rollout is in its ``CODEX_HOME``, and otherwise reports and writes a new
thread of its own. ``FAKE_FORK_SILENCE`` replaces ``FAKE_SILENCE`` for a fork,
``FAKE_WRITES`` (a JSON object of path to text) writes files relative to the
worker's working directory, and ``FAKE_EXIT_CODE`` ends the run with that
status and no answer. ``FAKE_ROLLOUT_TOKENS`` and ``FAKE_FORK_ROLLOUT_TOKENS``
(JSON usage objects) are what a new session and a fork use; each adds a
``token_count`` total to its rollout, as Codex logs them. A fork's running
total starts from the continued session's last one, as Codex's does, so its
rollout holds that plus ``FAKE_FORK_ROLLOUT_TOKENS``.

continue_run for agy: ``FAKE_CONVERSATION_ID`` makes an ``agy`` run keep a
conversation, as agy does, in ``$HOME/.gemini/antigravity-cli/conversations/
<id>.db`` (an SQLite file holding its step count, its running usage, its last
answer, the HOME it ran in and its workspace), with a ``brain/`` transcript,
caches and a presence lock beside it that a follow-up must not need. The
workspace is the directory it was started in, where agy runs its commands even
when resumed elsewhere: the state file's ``command_directory`` names it and
``command_directory_entries`` lists it, null when it does not exist and a
command could not start. Its ``init`` event names
the id, its steps continue the conversation's count, a ``finish`` step ends each
answered turn, and its result carries the id, the answer as ``response`` and
``structured_output``, and the conversation's whole usage and duration so far,
as agy's does. ``agy --conversation <id>`` resumes that file in place; with no
such file in the HOME it silently starts a new conversation instead, as does
``FAKE_AGY_COLD_START=1`` with one, and ``FAKE_AGY_STEP_RESET=1`` resumes it
but numbers its steps from 0. ``FAKE_AGY_DENY=1`` ends the turn on a denied
permission: the result then has an empty ``response`` and the conversation's
previous ``structured_output``, and so does ``FAKE_AGY_FINISH_ERROR=1``, whose
``finish`` call starts and then fails, with no denial. ``FAKE_AGY_TURN_USAGE`` (JSON) is one turn's
usage, ``FAKE_AGY_TURN_SECONDS`` its duration, ``FAKE_AGY_WAL=1`` leaves a
journal file beside the database, ``FAKE_AGY_NO_DATABASE=1`` leaves none at all, and ``FAKE_AGY_VERSION`` replaces
``--version``'s answer (``1.5.25``).
"""

from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
import uuid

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


# ---------------------------------------------------------------- run-usage knobs
# All unset by default. ``FAKE_USAGE_LEDGER`` names a file each worker run
# appends a line to when it exits normally; the usage probes then report
# ``FAKE_CODEX_RUN_PERCENT`` more of Codex's 5-hour window used, and
# ``FAKE_GEMINI_RUN_FRACTION`` less of Gemini's left, per line.
# ``FAKE_RESETS_AT`` (epoch seconds) replaces every window's fixed reset time.
def _ledger_lines() -> int:
    ledger = os.environ.get("FAKE_USAGE_LEDGER")
    if not ledger or not os.path.exists(ledger):
        return 0
    with open(ledger, encoding="utf-8") as handle:
        return sum(1 for _line in handle)


def _record_run_usage() -> None:
    ledger = os.environ.get("FAKE_USAGE_LEDGER")
    if ledger:
        with open(ledger, "a", encoding="utf-8") as handle:
            handle.write(f"{NAME}\n")


def _codex_reset(fixed: int) -> int:
    return int(os.environ.get("FAKE_RESETS_AT", fixed))


def _agy_reset(fixed: str) -> str:
    epoch = os.environ.get("FAKE_RESETS_AT")
    if epoch is None:
        return fixed
    return datetime.fromtimestamp(int(epoch), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


CODEX_RUN_PERCENT = int(os.environ.get("FAKE_CODEX_RUN_PERCENT", "0"))
GEMINI_RUN_FRACTION = float(os.environ.get("FAKE_GEMINI_RUN_FRACTION", "0"))
# What agy's result reports the run used.
AGY_RESULT_USAGE = {
    "input_tokens": 3, "output_tokens": 2, "thinking_tokens": 1, "cache_read_tokens": 4, "total_tokens": 5,
}
# ---------------------------------------------------------------- end of run-usage knobs


def _probe_pause() -> None:
    time.sleep(float(os.environ.get("FAKE_PROBE_SLEEP", "0")))


if NAME == "agy":
    if ARGS[:1] == ["--version"]:
        print("agy " + os.environ.get("FAKE_AGY_VERSION", "1.5.25"))
        sys.exit(0)
    if ARGS[:1] == ["usage"]:
        remaining = float(os.environ.get("FAKE_GEMINI_REMAINING", "1")) - GEMINI_RUN_FRACTION * _ledger_lines()
        print(json.dumps({"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [{
            "name": "Gemini Models",
            "buckets": [
                {"window": "weekly", "remaining_fraction": 1, "reset_time": _agy_reset("2026-12-10T21:36:41Z")},
                {"window": "5h", "remaining_fraction": remaining, "reset_time": _agy_reset("2026-12-05T21:02:11Z")},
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
        used = int(os.environ.get("FAKE_CODEX_USED_PERCENT", "0")) + CODEX_RUN_PERCENT * _ledger_lines()
        replies = {
            0: {"userAgent": "fake"},
            1: {"account": {"type": "chatgpt", "planType": "plus"}, "requiresOpenaiAuth": True},
            2: {"ordinaryUsageAllowed": used < 100, "rateLimits": {
                "limitId": "codex",
                "primary": {"usedPercent": used, "windowDurationMins": 300, "resetsAt": _codex_reset(1796515121)},
                "secondary": {"usedPercent": 1, "windowDurationMins": 10080, "resetsAt": _codex_reset(1796941765)},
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
    _named = re.search(r"The repository is at (.+?)\. Use absolute paths", _content)
    if _named is None:
        # A no-repo run: its records are under the private runtime base, two levels above agy's HOME.
        _base = os.path.dirname(os.path.dirname(os.environ["HOME"]))
        RUN_DIR = os.path.join(_base, ".no-repo-runs", os.environ["DOBBY_RUN_ID"])
    else:
        # An isolated build works in <caller>/.dobby/worktrees/<id>; its records are in the caller's checkout.
        _repo = _named.group(1).split(os.sep + ".dobby" + os.sep + "worktrees" + os.sep)[0]
        RUN_DIR = os.path.join(_repo, ".dobby", "runs", os.environ["DOBBY_RUN_ID"])
else:
    RUN_DIR = os.path.dirname(_arg_after("--output-last-message"))
LOG = os.path.join(RUN_DIR, "fake-worker.log")


def log(message: str) -> None:
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(f"{time.time():.3f} {message}\n")


# ---- continue_run: FAKE_SESSION_ID and `codex exec fork` ----
FORK_ID = ARGS[-2] if NAME == "codex" and len(ARGS) >= 3 and ARGS[-3] == "fork" else None
CODEX_HOME_DIR = os.environ.get("CODEX_HOME", "")
THREAD_ID = "fake-thread"


def _rollouts(thread_id: str) -> list[str]:
    pattern = os.path.join(CODEX_HOME_DIR, "sessions", "**", f"rollout-*-{thread_id}.jsonl")
    return sorted(glob.glob(pattern, recursive=True))


def _last_total(thread_id: str) -> dict:
    """The running total the last ``token_count`` in a thread's rollout reports; empty when it has none."""
    total: dict = {}
    for path in _rollouts(thread_id):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line).get("payload") or {}
                if payload.get("type") == "token_count":
                    total = payload["info"]["total_token_usage"]
    return total


def _write_rollout(thread_id: str) -> None:
    day = os.path.join(CODEX_HOME_DIR, "sessions", "2026", "12", "05")
    os.makedirs(day, exist_ok=True)
    usage = os.environ.get("FAKE_FORK_ROLLOUT_TOKENS" if FORK_ID is not None else "FAKE_ROLLOUT_TOKENS")
    if usage and FORK_ID is not None:
        inherited = _last_total(FORK_ID)
        own = json.loads(usage)
        usage = json.dumps({key: own.get(key, 0) + inherited.get(key, 0) for key in {*own, *inherited}})
    with open(os.path.join(day, f"rollout-2026-12-05T00-00-00-{thread_id}.jsonl"), "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "session_meta", "payload": {"id": thread_id, "forked_from": FORK_ID}}) + "\n")
        if usage:
            handle.write(json.dumps({"type": "event_msg", "payload": {
                "type": "token_count", "info": {"total_token_usage": json.loads(usage)},
            }}) + "\n")
    with open(os.path.join(CODEX_HOME_DIR, "session_index.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": thread_id}) + "\n")


# ---- continue_run for agy: FAKE_CONVERSATION_ID and `agy --conversation <id>` ----
AGY_RESUME = _arg_after("--conversation") if NAME == "agy" and "--conversation" in ARGS else None
AGY_HOME = os.environ.get("HOME", "")
AGY_STATE = os.path.join(AGY_HOME, ".gemini", "antigravity-cli")
CONVERSATION: dict = {}


def _read_json(path: str):  # type: ignore[no-untyped-def]
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _database(conversation_id: str) -> str:
    return os.path.join(AGY_STATE, "conversations", conversation_id + ".db")


def _tree(root: str) -> list[str]:
    return sorted(
        os.path.relpath(os.path.join(directory, name), root)
        for directory, directories, names in os.walk(root)
        for name in [*directories, *names]
    )


def _load_conversation(conversation_id: str) -> dict:
    connection = sqlite3.connect(_database(conversation_id))
    try:
        return {key: json.loads(value) for key, value in connection.execute("SELECT key, value FROM meta")}
    finally:
        connection.close()


def _save_conversation(conversation: dict) -> None:
    os.makedirs(os.path.dirname(_database(conversation["id"])), exist_ok=True)
    connection = sqlite3.connect(_database(conversation["id"]))
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        connection.executemany(
            "INSERT OR REPLACE INTO meta VALUES (?, ?)", [(key, json.dumps(value)) for key, value in conversation.items()]
        )
        connection.commit()
    finally:
        connection.close()


# What was restored, listed before the conversation is opened (SQLite drops a journal it cannot use).
AGY_STATE_BEFORE = _tree(AGY_STATE) if NAME == "agy" and os.path.isdir(AGY_STATE) else []
if NAME == "agy" and (AGY_RESUME or os.environ.get("FAKE_CONVERSATION_ID")):
    _found = AGY_RESUME is not None and os.path.isfile(_database(AGY_RESUME))
    if _found and not os.environ.get("FAKE_AGY_COLD_START"):
        CONVERSATION = _load_conversation(AGY_RESUME)
    else:
        # A fresh conversation; one that was asked to resume a missing file starts silently as well.
        CONVERSATION = {
            "id": os.environ.get("FAKE_CONVERSATION_ID") if AGY_RESUME is None else str(uuid.uuid4()),
            "steps": 0, "turns": 0, "usage": {}, "seconds": 0, "result": None, "homes": [], "workspace": os.getcwd(),
        }
# Where agy would start this turn's commands: the conversation's own workspace.
COMMAND_DIRECTORY = CONVERSATION.get("workspace")
COMMAND_DIRECTORY_ENTRIES = (
    sorted(os.listdir(COMMAND_DIRECTORY)) if COMMAND_DIRECTORY and os.path.isdir(COMMAND_DIRECTORY) else None
)
# ---- end of the agy block ----

if NAME == "codex":
    log("argv " + json.dumps(ARGS))
    if FORK_ID is not None and not _rollouts(FORK_ID):
        print(f"Error: Session not found: {FORK_ID}", file=sys.stderr)
        sys.exit(1)
    if FORK_ID is not None:
        THREAD_ID = str(uuid.uuid4())
    elif os.environ.get("FAKE_SESSION_ID"):
        THREAD_ID = os.environ["FAKE_SESSION_ID"]
    if THREAD_ID != "fake-thread":
        _write_rollout(THREAD_ID)
SILENCE = os.environ.get("FAKE_FORK_SILENCE") if FORK_ID is not None or AGY_RESUME is not None else None
CONTINUE_STATE = {
    "thread_id": THREAD_ID,
    "fork_id": FORK_ID,
    "fork_rollouts": _rollouts(FORK_ID) if FORK_ID is not None else [],
    "cwd": os.getcwd(),
    "cwd_entries": sorted(os.listdir(".")),
    "resume_id": AGY_RESUME,
    "conversation_id": CONVERSATION.get("id"),
    "conversation_steps_before": CONVERSATION.get("steps"),
    "agy_state_before": AGY_STATE_BEFORE,
    "command_directory": COMMAND_DIRECTORY,
    "command_directory_entries": COMMAND_DIRECTORY_ENTRIES,
    # What agy was given to enforce, which a follow-up must have worked out again.
    "settings": _read_json(_arg_after("--settings")) if NAME == "agy" and "--settings" in ARGS else None,
    "mcp_config": _read_json(os.path.join(AGY_HOME, ".gemini", "config", "mcp_config.json")) if NAME == "agy" else None,
}
# ---- end of the continue_run block ----


IGNORE_TERM = os.environ.get("FAKE_IGNORE_TERM") == "1"
HIDDEN = os.environ.get("FAKE_DETACHED") == "hidden"
detached = None
if IGNORE_TERM:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    def _on_term(signum, _frame):  # type: ignore[no-untyped-def]
        log(f"worker got {signal.Signals(signum).name}")
        if HIDDEN and detached is not None:
            detached.kill()
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)

# Inherits SIG_IGN for SIGTERM when the worker ignores it.
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-c", "import time; time.sleep(600)", "stoptest-grandchild", RUN_DIR],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
if os.environ.get("FAKE_DETACHED"):
    # Its command line names nothing of the run: only its environment shows whose it is.
    detached = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(600)", "stoptest-detached"],
        env={} if HIDDEN else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


if NAME == "agy" and CONVERSATION:
    emit({"event": "init", "conversation_id": CONVERSATION["id"]})
    # Steps continue the conversation's own count, unless a fake says they restart.
    _first_step = 0 if os.environ.get("FAKE_AGY_STEP_RESET") else CONVERSATION["steps"]
    emit({"event": "step_update", "step_update": {"step_index": _first_step, "step_type": "agent_response",
                                                   "text_delta": "Looking at the repo."}})
elif NAME == "agy":
    emit({"event": "init", "session_id": "fake"})
    emit({"event": "step_update", "step_update": {"step_index": 0, "step_type": "agent_response",
                                                   "text_delta": "Looking at the repo."}})
else:
    emit({"type": "thread.started", "thread_id": THREAD_ID})
    emit({"type": "turn.started"})

# The state file tells a test the worker has started, so it is written after the first output: a test may SIGKILL
# the server as soon as it appears, and a print after that would meet a closed pipe and end this worker, which the
# test expects to outlive its server.
state = {
    "name": NAME,
    "pid": os.getpid(),
    "pgid": os.getpgrp(),
    "sid": os.getsid(0),
    "grandchild_pid": grandchild.pid,
    "detached_pid": detached.pid if detached is not None else None,
    "argv": sys.argv,
    "home": os.environ.get("HOME"),
    "run_id": os.environ.get("DOBBY_RUN_ID"),
    "prompt_bytes": len(prompt),
    **CONTINUE_STATE,
}
temporary = os.path.join(RUN_DIR, ".fake-worker.json.tmp")
with open(temporary, "w", encoding="utf-8") as handle:
    json.dump(state, handle)
os.replace(temporary, os.path.join(RUN_DIR, "fake-worker.json"))
log(f"started pid={state['pid']} grandchild={grandchild.pid}")

time.sleep(float(SILENCE or os.environ.get("FAKE_SILENCE", "60")))
for _path, _text in json.loads(os.environ.get("FAKE_WRITES", "{}")).items():
    with open(_path, "w", encoding="utf-8") as _handle:
        _handle.write(_text)
if os.environ.get("FAKE_EXIT_CODE"):
    log(f"exit {os.environ['FAKE_EXIT_CODE']}")
    grandchild.terminate()
    sys.exit(int(os.environ["FAKE_EXIT_CODE"]))
if NAME == "agy" and CONVERSATION:
    _turn_usage = json.loads(os.environ["FAKE_AGY_TURN_USAGE"]) if os.environ.get("FAKE_AGY_TURN_USAGE") else AGY_RESULT_USAGE
    CONVERSATION["turns"] += 1
    CONVERSATION["seconds"] += float(os.environ.get("FAKE_AGY_TURN_SECONDS", "3600"))
    CONVERSATION["usage"] = {
        key: CONVERSATION["usage"].get(key, 0) + _turn_usage.get(key, 0) for key in {*CONVERSATION["usage"], *_turn_usage}
    }
    CONVERSATION["homes"] = [*CONVERSATION["homes"], os.environ.get("HOME")]
    _previous = CONVERSATION["result"]
    if os.environ.get("FAKE_AGY_DENY"):
        # The denial ends the turn: no answer, and the last turn's structured output still on the conversation.
        emit({"event": "step_update", "step_update": {
            "step_index": CONVERSATION["steps"], "step_type": "tool", "state": "ERROR",
            "tool_info": {"name": "write_file", "error": {"message": "permission check failed: write_file denied"}},
        }})
        CONVERSATION["steps"] += 1
        _answer = {"response": "", "structured_output": _previous, "denied_actions": [{"action": "write_file"}]}
    elif os.environ.get("FAKE_AGY_FINISH_ERROR"):
        # The model's finish call starts and then fails: the turn gives no answer, and the conversation still holds
        # the last turn's.
        for _state, _error in (("ACTIVE", None), ("ERROR", {"message": "output does not match the schema"})):
            emit({"event": "step_update", "step_update": {
                "step_index": CONVERSATION["steps"] + 1, "step_type": "tool", "state": _state,
                "tool_info": {"name": "finish", **({"error": _error} if _error else {})},
            }})
        CONVERSATION["steps"] += 2
        _answer = {"response": "", "structured_output": _previous}
    else:
        _answered = {**RESULT, "summary": f"fake done, turn {CONVERSATION['turns']}"}
        emit({"event": "step_update", "step_update": {
            "step_index": CONVERSATION["steps"] + 1, "step_type": "finish", "state": "DONE"}})
        CONVERSATION["steps"] += 2
        CONVERSATION["result"] = _answered
        _answer = {"response": json.dumps(_answered), "structured_output": _answered}
    # Written as agy does, once the turn is over: the conversation is this one file.
    if os.environ.get("FAKE_AGY_NO_DATABASE"):
        os.makedirs(os.path.dirname(_database(CONVERSATION["id"])), exist_ok=True)
    else:
        _save_conversation(CONVERSATION)
    if os.environ.get("FAKE_AGY_WAL"):
        with open(_database(CONVERSATION["id"]) + "-wal", "wb") as _handle:
            _handle.write(b"journal")
    for _extra in (
        os.path.join("brain", CONVERSATION["id"], "messages", "transcript.jsonl"),
        os.path.join("cache", "state.bin"),
        os.path.join("presence", CONVERSATION["id"] + ".lock"),
        "conversation_summaries.db",
    ):
        os.makedirs(os.path.dirname(os.path.join(AGY_STATE, _extra)), exist_ok=True)
        with open(os.path.join(AGY_STATE, _extra), "w", encoding="utf-8") as _handle:
            _handle.write(f"{_extra} of {CONVERSATION['id']}\n")
    emit({"event": "result", "result": {
        "status": "SUCCESS", "conversation_id": CONVERSATION["id"], "usage": CONVERSATION["usage"],
        "num_turns": CONVERSATION["turns"], "duration_seconds": CONVERSATION["seconds"], **_answer,
    }})
elif NAME == "agy":
    emit({"event": "result", "result": {"status": "SUCCESS", "structured_output": RESULT, "usage": AGY_RESULT_USAGE}})
else:
    with open(_arg_after("--output-last-message"), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(RESULT))
    emit({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}})
_record_run_usage()
log("normal exit")
grandchild.terminate()
sys.exit(0)
