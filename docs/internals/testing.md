# Tests

`uv run pytest` runs everything in up to four processes (`-n auto`, capped in
`tests/conftest.py`); pass `-n 0` to run in one. It should stay under a minute.

## What gets a test

- One test per behaviour that a caller can see, plus the safety rules under
  "Invariants" in `AGENTS.md`. A bug fix adds the one test that would have
  caught it.
- Do not add a test for each branch, spelling or parameter combination of a
  behaviour that already has one.
- Do not pin wording in docs, prompts or descriptions.
- Do not chase a coverage or mutation score.
- Start a real server or worker process only when the behaviour is about real
  processes. Everything else calls the function.

## Writing them

- A timing-dependent test treats a missed window as inconclusive and retries
  with a longer one, as `tests/test_subprocess_cancellation.py` does: it must
  pass on a busy machine.
- A grandchild killed with its group can still answer `kill(pid, 0)` for a
  moment, until launchd or init reaps it: poll for it to go.
- Invalid-repository tests use a path guaranteed to be missing or invalid:
  `tmp_path` may sit inside a real git worktree and launch a worker.
- Stop tests run the real stdio server through `tests/stop_harness.py` with the
  fake workers in `tests/fixtures/stop_fake_worker.py`. They keep HOME, TMPDIR,
  CODEX_HOME and the private runtime base inside pytest's temporary tree, and
  kill every process group they start, never their own: a worker that lost its
  session reports pytest's group, which `kill_group_quietly` refuses.
- Before every Codex run the worker runs `codex --version`, `codex login status`
  and `codex mcp list --json`. An autouse fixture in `tests/conftest.py`
  replaces the worker's `ensure_codex_ready` and `list_codex_mcp_servers`
  outside `live` tests; a test of either probe calls it from
  `backends/codex/runtime.py` or puts it back on the worker. The stop fake
  answers all three.
- No test may reach the installed `claude` or the user's Claude config. An
  autouse fixture sets an empty `CLAUDE_CONFIG_DIR` and a missing
  `CLAUDE_BINARY`, and the stop harness does the same for its server.
  `tests/test_claude.py` runs `tests/fixtures/fake_claude.py` instead.
