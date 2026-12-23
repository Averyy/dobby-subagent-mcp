"""Fake ``claude`` for the Claude provider's tests. Never contacts a model.

Invoked as ``python fake_claude.py <cli args...>`` by a shell wrapper the tests write. It answers ``--version``,
``auth status`` (signed out with ``FAKE_SIGNED_OUT=1``) and SDK control requests, whose replies come from
``claude-2.1.355-replies.json``. A worker run does what Claude Code 2.1.355 was seen to do:

- its transcript goes to ``$CLAUDE_CONFIG_DIR/projects/<directory>/<session id>.jsonl``, beside a ``session-env`` folder;
- ``--resume <transcript> --fork-session`` starts from that transcript, and fails when the file is not there;
- it starts every MCP server of ``--mcp-config`` in its working directory, here only to see what that runs;
- a sandboxed command leaves an empty ``.claude/.cc-writes`` in the working directory, and in the main checkout when
  that is a linked worktree;
- on Linux its sandbox keeps empty files in the working directory while a command runs, and it removes them itself when
  it is stopped with SIGTERM. Here ``FAKE_HANG=1`` does that with ``.mcp.json``, on every platform.

The answer's facts are every ``word:<x>`` in the transcript, so a follow-up shows what it remembers. What it was started
with goes to ``FAKE_LOG``, one JSON line per run. ``FAKE_RESULT`` (JSON) replaces fields of the final ``result`` event,
``FAKE_SERVERS`` (JSON) is the server list of its first event,
``FAKE_ANSWERED_BY`` names the model that answered, and with ``FAKE_HANG=1`` the worker starts and never answers. With
``FAKE_HELPER=1`` too it leaves a helper in its process group that ignores SIGTERM, as an MCP server's can, and writes
the helper's pid to ``helper.pid`` beside the log.
"""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ARGS = sys.argv[1:]
PLACEHOLDER = Path(".mcp.json")
REPLIES = json.loads((Path(__file__).parent / "claude-2.1.355-replies.json").read_text(encoding="utf-8"))


def option(name: str) -> str | None:
    return ARGS[ARGS.index(name) + 1] if name in ARGS else None


def emit(payload: dict) -> None:
    print(json.dumps(payload), flush=True)


def answer_control_requests() -> None:
    replies = {"initialize": {"models": REPLIES["models"]}, "get_usage": REPLIES["usage"]}
    for line in sys.stdin:
        asked = json.loads(line)
        response = {"subtype": "success", "request_id": asked["request_id"], "response": replies[asked["request"]["subtype"]]}
        emit({"type": "control_response", "response": response})


def staging_folders() -> list[Path]:
    listed = subprocess.run(["git", "worktree", "list", "--porcelain"], capture_output=True, text=True).stdout
    main = [Path(line.removeprefix("worktree ")) for line in listed.splitlines()[:1]]
    return [checkout / ".claude" / ".cc-writes" for checkout in (Path.cwd(), *main)]


def stop_politely(*_: object) -> None:
    """As slowly as the real Claude Code removes its sandbox's files."""
    time.sleep(0.13)
    PLACEHOLDER.unlink(missing_ok=True)
    sys.exit(143)


def work() -> None:
    prompt, session, resumed = sys.stdin.read(), option("--session-id"), option("--resume")
    told = Path(resumed).read_text(encoding="utf-8") if resumed and Path(resumed).is_file() else ""
    settings = json.loads(Path(option("--settings")).read_text(encoding="utf-8"))
    servers = json.loads(Path(option("--mcp-config")).read_text(encoding="utf-8"))["mcpServers"]
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
        started = {"argv": ARGS, "cwd": os.getcwd(), "env": dict(os.environ), "settings": settings, "servers": servers}
        log.write(json.dumps(started) + "\n")
    for server in servers.values():
        if "command" in server:
            subprocess.run([server["command"], *server["args"]], stdin=subprocess.DEVNULL, capture_output=True)
    if resumed and not told:
        sys.exit(f"No conversation found with session ID: {resumed}")
    config = Path(os.environ["CLAUDE_CONFIG_DIR"])
    project = config / "projects" / re.sub(r"[^A-Za-z0-9]", "-", os.getcwd())
    for directory in (project, config / "session-env" / session, *staging_folders()):
        directory.mkdir(parents=True, exist_ok=True)
    transcript = told + json.dumps({"type": "user", "sessionId": session, "message": prompt}) + "\n"
    (project / f"{session}.jsonl").write_text(transcript, encoding="utf-8")
    words = list(dict.fromkeys(re.findall(r"word:(\w+)", transcript)))
    result = {
        "summary": "fake done", "completeness": "full", "important_facts": words, "next_steps": [], "files_changed": [],
        "warnings": [], "refused": False, "file_diffs": [],
    }
    model = os.environ.get("FAKE_ANSWERED_BY") or option("--model")
    connected = json.loads(os.environ.get("FAKE_SERVERS", "[]"))
    emit({"type": "system", "subtype": "init", "session_id": session, "model": option("--model"), "mcp_servers": connected})
    if os.environ.get("FAKE_HANG") == "1":
        if os.environ.get("FAKE_HELPER") == "1":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            helper = subprocess.Popen(["/bin/sleep", "600"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            Path(os.environ["FAKE_LOG"]).with_name("helper.pid").write_text(str(helper.pid), encoding="utf-8")
        signal.signal(signal.SIGTERM, stop_politely)
        PLACEHOLDER.touch()
        time.sleep(600)
    call = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}
    emit({"type": "assistant", "session_id": session, "message": {"id": "msg_1", "model": model, "content": [call]}})
    done = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "README.md"}
    emit({"type": "user", "session_id": session, "message": {"role": "user", "content": [done]}})
    usage = {
        "input_tokens": 10, "cache_creation_input_tokens": 300, "cache_read_input_tokens": 2000, "output_tokens": 50,
        "output_tokens_details": {"thinking_tokens": 7},
    }
    final = {
        "type": "result", "subtype": "success", "is_error": False, "session_id": session, "result": "",
        "structured_output": result, "usage": usage, "permission_denials": [],
    }
    emit({**final, **json.loads(os.environ.get("FAKE_RESULT", "{}"))})


if "--version" in ARGS:
    print("2.1.355 (Claude Code)")
elif ARGS[:2] == ["auth", "status"]:
    signed_in = os.environ.get("FAKE_SIGNED_OUT") != "1"
    print(json.dumps({"loggedIn": signed_in}))
    sys.exit(0 if signed_in else 1)
elif option("--input-format") == "stream-json":
    answer_control_requests()
else:
    work()
