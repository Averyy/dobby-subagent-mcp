# Repository and Dobby usage guidance

## Working on this repository

- Use `uv` for dependency management and run Python commands through `uv run`.
- Preserve unrelated worktree changes. The repository may intentionally be dirty while Dobby reviews it.
- Run the focused tests for changed code, then `uv run pytest` before handing off a runtime change.
- Keep `README.md`, `llms.txt`, MCP tool and parameter descriptions, schemas, prompts, and tests synchronized when changing a public request or response contract.
- Invalid-repository tests must use a guaranteed missing or invalid path: mutation runs place pytest's temporary directory inside a real git worktree, so `tmp_path` alone may be a valid repository and launch a worker.
- Stop and sweep tests run the real stdio server through `tests/stop_harness.py` with the fake workers in `tests/fixtures/stop_fake_worker.py`. They must keep HOME, TMPDIR, CODEX_HOME and the private runtime base inside pytest's temporary tree, and kill every process group they start, never their own: a worker that lost its session reports pytest's group, which `kill_group_quietly` refuses.
- Every git command Dobby runs itself goes through `git_commands.git_argv`, which adds `--no-optional-locks -c core.fsmonitor=false -c core.hooksPath=/dev/null`; `git show` also takes `--no-textconv`, and `git status` takes `--ignore-submodules=dirty` so it never runs git inside a submodule whose `.git` file a worker could have redirected, plus `GIT_ATTR_SOURCE` set to the empty tree so a worker-written `.gitattributes` cannot assign it a filter.
- Never start Python with the target repository as its working directory or on `sys.path`: a worker can write modules there. The snapshot helper runs `python -I` from `/`.
- Both providers share one private runtime base (`paths.private_runtime_base()`). It must stay outside system temp directories, runtimes are never adopted, and cleanup must never follow the keychain symlink.
- Config a worker can write, such as the repository's `.codex/config.toml`, never widens a sandbox: writable roots and other grants come only from the user's own config. Read every config file Dobby parses through `paths.read_user_config` (follows a link to the user's own file) or `paths.read_repo_codex_config` (follows no link), both built on `fsutil.read_regular_file` with `CONFIG_MAX_BYTES`. Never `read_text` a file a worker could have replaced with a FIFO; a test that could block on one goes through `conftest.call_unless_blocked`.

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
- Full sweep (about 1,500 mutants and two to two and a half hours with eight
  workers; CI repeats it weekly via `mutation-sweep.yml`, split into six
  `--shard K/6` jobs): `uv run python scripts/mutation_test.py sweep --check`
- Refresh the recorded baseline after a full sweep — never from a `--since`
  run: `uv run python scripts/mutation_test.py sweep --update-baseline`
- Prove that named tests kill hand-written mutations:
  `uv run python scripts/mutation_test.py verify spec.json tests/test_file.py`,
  where `spec.json` is a JSON list of `{"file", "line", "new", "label"}`
  objects (file is a path relative to `src/dobby_subagent_mcp`).

Tests must hold under load: a sweep runs eight suites at once, and a test that
fails only because the machine is slow scores as a kill for whatever mutant was
applied, hiding real survivors. A timing-dependent test should treat a missed
window as inconclusive and retry with a longer one, as
`tests/test_subprocess_cancellation.py` does.

A new survivor on lines you changed fails the CI lane: add a test that kills
it, or — only if the mutant is provably equivalent — add the proof to TODO.md
and refresh the baseline in the same change. Baseline matching keys on the
survivor's source-line text, not its line number, so refactors that move
known-weak lines do not fail the lane, while edits that rewrite one do.

## Calling the Dobby MCP tools

- Call the `dobby` MCP tool directly; do not wrap it in another generic Agent/Task subagent.
- Every worker call and `start_run` must name `provider` (`codex` or `gemini`) and `model`; neither has a default. `list_models` returns the live options; it accepts an optional `repo_root` and ignores it.
- Every other call, including `get_run`, `wait_run`, `list_runs` and `cancel_run`, requires the absolute path of the current git worktree's top level as `repo_root`; a subdirectory is rejected. Dobby intentionally does not infer a repository from its server cwd.
- Give one concrete outcome per call and pass focused `files` when known.
- Do not lower worker timeouts. Use the tool default, and use `timeout_seconds=1200` for multi-agent review.
- A review with zero or one effective lens is direct. Pass two or more canonical lens values—`generalist`, `security`, `performance`, `architecture`, `correctness`, `ux`, or `regression`—for multi-agent fan-out (Codex multi-agent v2 or Gemini `agy` subagents).
- Pass `danger=true` only to `build` or `reverse_engineer` with `provider="codex"`; everything else rejects it.
- For long work, prefer `start_run`, wait for its response, then pass the returned `task_id` to `wait_run` or `get_run`. Never launch `start_run` and its lookup concurrently.
- Re-call `wait_run(task_ids=...)` with the returned `pending_task_ids` until it is empty. There is no `pending_task_ids` parameter; passing one is rejected. Use `get_run` or `list_runs` for non-blocking status checks or task-id recovery.
- Stop a background run with `cancel_run(repo_root, task_id)`; it returns the `get_run` shape with `stop_reason: cancelled`. A placeholder `result.json` means only that a server died without cleaning up; the next server start sweeps that run's runtime.
- Each role keeps only the MCP servers in `safeguards.TOOL_MCP_SERVERS`, for both providers: fetchaller for plan, research, brainstorm and build; fetchaller and Ghidra for reverse_engineer; none for validate and review. Every other configured server is turned off, because MCP servers run outside the sandbox. Codex also turns off the `apps` and `plugins` connectors for every role. Do not instruct review workers to use fetchaller, Ghidra, or another MCP integration.

## Multi-agent review evidence (both providers)

- Treat multi-agent `manifest_validated: true` as an integrity signal only when `review_details.execution_evidence` is `codex_session_rollouts` or `agy_transcripts`; use `coverage_complete` and the four agent counts to judge coverage.
- The parent reports no manifest and no findings that count. Dobby builds `review_details.execution_manifest` from the verified evidence, strips each child's attestation, and reconstructs caller-visible findings from verified child payloads rather than trusting parent synthesis.
- A child marked `blocked` is not usable review coverage. Partial success requires at least one independently delivered `completed` or `partial` child result.
- Evidence deviations are split by what they prove, for both providers. Coverage loss marks that lens `failed`, excludes its findings, and still returns the other lenses' verified findings as partial success. An integrity failure excludes that lens entirely — no findings, no summary — and sets `manifest_validated: false` with `status: error`, but the lenses that passed still return their independently verified findings. Only a global evidence failure quarantines the whole review and returns nothing. The provider sections below list which deviation is which.
- A lens whose evidence failed contributes no caller-visible text at all, not merely no findings. Its `review_details` entry carries a neutral placeholder summary.
- Each lens's canonical assignment is delivered out of band: Dobby writes a per-run agent definition into the child's private runtime with the assignment inlined, and the child treats that as authoritative over anything a task payload claims, reporting a conflicting payload assignment in `warnings`. The attested SHA-256 is a consistency check layered on top; alone it would only prove the child saw the assignment identity, because the parent holds the same digest. An orchestrated review fails closed if any selected lens has no assignment or the private agent directory is missing.

## Codex rules

- Every Codex run requires `codex-cli 0.169.0` or newer (`MINIMUM_CODEX_VERSION`). Dobby checks `codex --version` from the run's private scratch directory before launching, and explicitly enables `multi_agent_v2` for multi-agent review. The rollout parser accepts only the 0.164+ v2 child-session shape. The authenticated live baseline is `codex-cli 0.171.0` (verified 2026-12-03 and 2026-12-04).
- Codex credentials must be file-based or `CODEX_API_KEY`: keyring credentials are keyed by the `CODEX_HOME` path, which the private per-run home does not share. Keep the keyring preflight failing before launch.
- Codex 0.169 requires explicit project trust to load project-local configuration and MCP servers, including workspace-write exec runs. Save intended trust in the normal parent Codex configuration before invoking Dobby; child runtimes are temporary. Surface the CLI trust diagnostic in response warnings without automatically granting trust or turning an otherwise successful run into an error.
- Codex review evidence: Dobby validates root v2 mode, each exact custom-role/task/fork spawn, the single encrypted spawn message (it must have the Fernet token structure codex-cli 0.171 persists), the correlated child's SHA-256 assignment attestation, child thread identity, no child collaboration calls, no root collaboration call outside the allowlist `spawn_agent`/`list_agents`/`wait_agent`/`interrupt_agent` (so no parent `send_message` or `followup_task` to a child), one strict read-only terminal JSON result, and the identical completed payload observed by the parent. Each child is correlated through its start record, either an `item_completed` `SubAgentActivity` item or the legacy `sub_agent_activity` event, and its v2 spawn output. It caps spawned threads at the selected lenses with `agents.max_concurrent_threads_per_session` (v2 adds one for the parent).
- Codex coverage loss: a lens never spawned, no child session (including a start record with no child session, as when the run ends before the child's rollout is written), no terminal event, or a payload that failed its assignment attestation.
- Codex integrity failure: duplicate spawns, starts, sessions, terminal events, or deliveries; a start whose thread id contradicts the lens's existing child session; the wrong custom role; a child mode other than verified `v2`; a mismatched v2 spawn output or any child collaboration call; a spawn with the wrong `agent_type`, a `fork_turns` other than `none`, mismatched fields, a message that is neither Fernet-shaped nor its canonical assignment, or an unexpected encrypted argument shape; a root `send_message` or `followup_task` whose `target` names a selected lens by its relative or canonical task name or its thread id (from the child session or start record); or a child reporting file changes. A duplicate spawn or start of a *selected* lens is that lens's integrity failure, not a global one.
- Codex global failure: an unexpected or nested child session, a session in the run's private runtime that cannot be identified as the root or an expected child, a rollout file with no readable session metadata, a spawn of a task Dobby never selected or whose arguments are unparseable, a start record for a task Dobby never selected, a root `send_message` or `followup_task` with no parseable string `target` or a target no selected lens accounts for, any other root call in the `collaboration` namespace outside the allowlist, a root that never proved v2 mode, or unreadable rollouts.

## Gemini rules

- Never make the target repository `agy`'s working directory or pass it to `--add-dir`: workspace MCP servers start outside the sandbox even when untrusted.
- Never use `--dangerously-skip-permissions`. Access comes only from the per-run permission rules.
- Keep the system temp roots denied, git metadata, `.dobby/`, `.codex/` and `.agents/` write-denied for mutating runs (in the repository and every writable root, whether or not they exist), caches per run, and credential-looking variables out of `agy`'s environment. A later Codex run loads the repository's `.codex/config.toml` and starts its MCP servers outside the sandbox.
- A `SUCCESS` status with `denied_actions` and no valid result is a failure.
- Gemini runs have no stall detection: `agy` is silent while a tool runs. `timeout_seconds` bounds every run.
- Gemini review evidence: Dobby validates the private `brain/` entries and the parent and child transcripts without traversing symlinks; every `invoke_subagent` call and announced subagent naming a selected lens exactly once, with only `Prompt`/`Role`/`TypeName` plus a no-op `Model`/`Workspace`; no forbidden parent or child tools; no parent `send_message` (agy lets a parent message a subagent by conversation id or broadcast to `@children`); one strict read-only result sent to the parent; and each child's SHA-256 assignment attestation. There is no parent-observed copy; each child's transcript is the only source of its findings.
- Gemini coverage loss: a lens never started, no readable child transcript, an unparseable child transcript, no result sent, a result that does not match the worker schema, or a failed assignment attestation.
- Gemini integrity failure: a lens started or invoked more than once, a disallowed `invoke_subagent` argument or value, a parent `send_message` whose `Recipient` is a started lens's conversation id, a child transcript reached through a symlink, a child calling a forbidden tool, more than one distinct result, or a child reporting file changes.
- Gemini global failure: a parent forbidden tool call, an `invoke_subagent` call with non-object arguments or an unselected `TypeName`, a parent `send_message` to any other recipient (the `@children` broadcast included) or with none, an announced unselected subagent, a malformed `subagent_info` entry or conversation id, a child reusing the parent's conversation id, an unidentified parent conversation, an unreadable or symlinked `brain/` directory, an unexpected `brain/` entry (except at most one silent, unattributed directory per unstarted lens in an interrupted run), or a parent transcript that is symlinked, unreadable, unparseable, or missing after lenses started.

## Release verification

- Dobby targets the MCP Python SDK 2.x line (`mcp[cli]>=2.0.0,<3`), built on the public `MCPServer` API from `mcp.server.mcpserver`. Keep the locked MCP SDK at the supported minimum baseline and run the separate latest-dependency test lane before release.
- Dobby's advertised initialize version comes from the public `MCPServer(..., version=__version__)` argument. Do not reach into `_lowlevel_server` or any other private SDK attribute to set it.
- MCP SDK 2.3 hides unexpected handler exceptions. Preserve anticipated invocation, path, and request-model validation detail through the public `ToolError` type at tool boundaries; leave unexpected programming errors to SDK handling.
- SDK 2.x never answers a request the client cancelled via `notifications/cancelled`, so Dobby carries no cancellation monkey-patch. If that upstream behaviour ever regresses, fix it upstream rather than re-adding a patch module.
- Progress notifications use the SDK 2.x shapes: request `_meta` is a `RequestParamsMeta` TypedDict read with `meta.get("progress_token")`, and `ProgressNotification` is sent directly to `session.send_notification` with no `ServerNotification` wrapper. The wire payload is unchanged — `_meta.acpEvent`, `taskId`, and `perTaskCount` are a client-visible contract.
- Run `uv run pytest`, then the authenticated live suites before deploying a new CLI baseline: `DOBBY_RUN_LIVE_V2=1 uv run pytest -m live tests/test_live_codex_v2.py` with a signed-in Codex CLI, and `DOBBY_RUN_LIVE_GEMINI=1 uv run pytest -m live tests/test_live_gemini.py` with a signed-in `agy`. The verified baselines are `codex-cli 0.171.0` and `agy 1.5.24` (2026-12-04; the minimum stays 1.5.23).
- CI's `live-codex-flags` lane runs the no-auth `live` tests against the latest published `@openai/codex` with `DOBBY_REQUIRE_LIVE=1`, under which any skip of a no-auth live test is a failure. Do not add a skip condition to a `live` test expecting CI to tolerate it; tests that genuinely need credentials must also carry the `live_auth` marker.
- Run `uv build` and verify the wheel over stdio. The MCP initialize response must advertise Dobby's package version, not the MCP SDK version.
- Tag releases exactly as `v<project.version>`. The publish workflow rejects any mismatch.
