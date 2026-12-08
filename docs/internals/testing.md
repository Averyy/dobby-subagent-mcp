# Tests and mutation testing

- Invalid-repository tests must use a guaranteed missing or invalid path: mutation runs place pytest's temporary directory inside a real git worktree, so `tmp_path` alone may be a valid repository and launch a worker.
- Stop and sweep tests run the real stdio server through `tests/stop_harness.py` with the fake workers in `tests/fixtures/stop_fake_worker.py`. They must keep HOME, TMPDIR, CODEX_HOME and the private runtime base inside pytest's temporary tree, and kill every process group they start, never their own: a worker that lost its session reports pytest's group, which `kill_group_quietly` refuses.
- Before every Codex run the worker runs `codex --version`, `codex login status` and `codex mcp list --json`. An autouse fixture in `tests/conftest.py` replaces the worker's `ensure_codex_ready` and `list_codex_mcp_servers` outside `live` tests; a test of either probe calls it from `backends/codex/runtime.py` or puts it back on the worker. The stop fake answers all three.

## Mutation testing

The suite's strength is scored by `scripts/mutation_test.py`: it flips one
executed comparison, boolean operator, `not`, or bool constant at a time, and
some test must fail. Each mutant first runs only the test files that execute
its statement, then the whole suite if they all pass, so every test file must
pass when run on its own. The recorded full-sweep baseline lives in
`scripts/mutation_baseline.json`; survivors listed there are expected, and the
subset proven semantically unkillable is documented in TODO.md under
"Known-equivalent mutants". Both tools snapshot the exact working tree —
uncommitted changes included — into throwaway git worktrees and never modify
the real checkout.

- One-time setup: `uv sync --group mutation` (adds `coverage`).
- Changed lines only, what CI runs on every pull request:
  `uv run python scripts/mutation_test.py sweep --since origin/main --check`
- Full sweep (about 2,300 mutants and several hours; `mutation-sweep.yml` runs
  it on GitHub by hand only, split into six `--shard K/6` jobs):
  `uv run python scripts/mutation_test.py sweep --check`
- Refresh the recorded baseline after a full sweep — never from a `--since`
  run: `uv run python scripts/mutation_test.py sweep --update-baseline`
- Prove that named tests kill hand-written mutations:
  `uv run python scripts/mutation_test.py verify spec.json tests/test_file.py`,
  where `spec.json` is a JSON list of `{"file", "line", "new", "label"}`
  objects (file is a path relative to `src/dobby_subagent_mcp`).

`uv run pytest` runs the suite in up to four processes (`-n auto`, capped in
`tests/conftest.py`); pass `-n 0` to run it in one.

Tests must hold under load: a sweep runs eight suites at once, and a test that
fails only because the machine is slow scores as a kill for whatever mutant was
applied, hiding real survivors. A timing-dependent test should treat a missed
window as inconclusive and retry with a longer one, as
`tests/test_subprocess_cancellation.py` does. A grandchild killed with its
group can still answer `kill(pid, 0)` for a moment after a run returns, until
launchd or init reaps it (macOS's `killpg(pgid, 0)` already fails with EPERM
for a group whose last member is exiting): poll for it to go, as both files'
`_assert_gone` do, rather than check once.

A new survivor on lines you changed fails the CI lane: add a test that kills
it, or — only if the mutant is provably equivalent — add the proof to TODO.md
and refresh the baseline in the same change. Baseline matching keys on the
survivor's source-line text, not its line number, so refactors that move
known-weak lines do not fail the lane, while edits that rewrite one do.

Code that runs in a helper process is invisible to the coverage that picks
each mutant's tests. Test the review-scope helper's work by calling
`review_scope.collect_review_scope` and its parsers in-process
(`tests/test_review_scope.py`), and in runner tests patch
`runner.capture_review_scope_with_deadline` to call it in-process too.
