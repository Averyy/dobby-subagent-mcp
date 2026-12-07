# TODO

Open work only. Finished work is in CHANGELOG.md and git history.

## Release 0.2.0

- Register a PyPI trusted publisher for `dobby-subagent-mcp` (repository `Averyy/dobby-subagent-mcp`, workflow `publish.yml`, no environment), tag `v0.2.0` to publish, then change the README and `llms.txt` install sections to the published package and point the GitHub repository's homepage at the new PyPI project.

## Gemini backend — open items

As built:

- No stall detection: `agy` is silent while a tool runs, so a hung `agy` is caught only by `timeout_seconds`.
- Multi-lens review has no parent-observed copy to compare against; each child's transcript is the only source of its findings.
- The multi-lens parent runs at the caller's `reasoning_effort`, not `low`: `agy` takes one `--effort` per session and subagents inherit it.
- `danger` is rejected. What it should map to on `agy` is undecided.
- `search_web` runs without a permission check in every run, review included. Lens subagents exclude it through their `tools` list; the parent cannot be restricted yet.

Open:

- Repo-supplied `.agents/` hooks, plugins and skills: only MCP servers were shown not to load from a scratch workspace.
- `.env` readability inside a granted repository, and elsewhere, is untested (a local hook blocked commands naming `.env` files during the spike).
- Toolchains other than uv and git (cargo, rustup, npm, Go) are untested under the sandbox.
- Seeded MCP servers run outside the sandbox with the user's real `HOME`. fetchaller has no live Gemini test, and Ghidra on Gemini is untested.
- One child shell write was refused by an unexplained "pre-tool hook" security policy that ended the child's turn.
- No `live_agy` CI lane. Gemini live tests are `live_auth` and run only locally with `DOBBY_RUN_LIVE_GEMINI=1`.
- No captured `agy` stream or transcript corpus is checked in; Gemini tests use hand-built streams.
- `agy` 1.5.24 quarantines a 0-byte or truncated JSON file left by an interrupted write. Where the quarantined copy goes is unverified: if it lands in `brain/`, a review interrupted mid-write would fail its "unexpected `brain/` entry" check and lose every finding.
- `--print-timeout` could end a run that reaches its deadline with a clean `result` event (status, usage, conversation id) before Dobby's own kill. Untested with `--input-format stream-json`.
- The `init` event names the run's `permission_mode`, `model` and `tools`, and `result.usage` its token counts. Dobby reads none of them: it could refuse a run whose mode is not the one it set or whose tools include an MCP server it turned off, and report token use.
- The protected-path spellings cover letter case and every single code point APFS treats as ASCII text (`ſ`, the Kelvin sign, `ß`, `ẞ`, the Latin ligatures, U+037E and U+1FEF; probed on macOS 26 over every assigned code point, and no code point APFS ignores). HFS+ volumes also ignore some code points in names, such as U+200C, so a name holding one can reach a protected path past every rule there. A future APFS with newer Unicode tables could fold more.

Related, not Gemini-specific:

- Codex: the Ghidra socket directories `reverse_engineer` mounts are writable roots; read access may be enough.
- Codex: the per-run permission profile carries over only the user's own `[sandbox_workspace_write]` grants. Grants in `/etc/codex/config.toml` no longer apply to mutating runs.
- Codex: an administrator's `allowed_permission_profiles` requirement that does not allow `dobby_<task id>` makes Codex fall back to another profile, without Dobby's read-only entries. Dobby does not detect it.
- Codex: `sandbox_violations` misses two denials the `--json` stream never shows: a patch Codex's own path check rejects ("patch rejected: writing outside of the project") and a shell command Codex reports as sandbox-denied as it starts. The session rollout holds both as tool output; reading it for every run would mean forcing `history.persistence` on, as multi-agent review already does.
- Codex: `codex mcp list` fetches the OAuth metadata of an enabled streamable HTTP server Codex holds no credentials for. Dobby turns off the servers it already knows of for the listing, so this reaches only allowlisted servers, which the run contacts anyway, and servers defined only in a layer Dobby does not read, before launch turns those off. No Codex command lists servers without that check (0.169 to 0.174).
- Codex: whether the prompt offers fetchaller or Ghidra is read from the user's and the repository's config files only, so an allowlisted server defined only in `/etc/codex/config.toml` or a managed profile stays on but is not offered.
- Protected-path detection does not fingerprint submodule git directories (`<common>/modules/*`), another linked worktree's `config.worktree` that held no setting when the snapshot was taken, or the checkouts under `.claude/worktrees/`. `.claude/` or `CLAUDE.md` in a subdirectory are out of its reach.
- git's hooks, template and config paths are found for the repository, each writable root that is a git worktree, and every other worktree of their repositories. A nested repository of its own or a submodule's worktree inside a writable root keeps its own `.git` and `core.hooksPath` (a submodule's `.husky/_`) writable to both providers and out of detection; a submodule's `.git` file matters most, since your next `git status` in the superproject runs git inside it. Also not covered: a path named through `%(prefix)`, a system config file that does not exist yet or holds no setting (`git config --list` names the system file, and follows its includes, only once it holds one), and the includes and settings of an include git skips now that it cannot parse. A relative `init.templateDir` or `GIT_TEMPLATE_DIR` is taken as relative to each worktree's top level, though git reads it from wherever `git init` or `git clone` runs.
- More than 32 include targets git does not read now (an `includeIf` whose condition does not hold, or a file with no settings), or includes nested deeper than 10 levels, refuse every run, read-only ones included, because detection runs the same lookup. Fail-closed is intended: past the bound Dobby cannot say which files git might read.
- Gemini: a protected path deep inside a writable root needs more spellings than the 4096-rule cap, so every Gemini mutating run in that repository is refused: a linked worktree at `.worktrees/feat` (147,456 spellings of its `.git`), or a hooks path such as `tools/release-hooks`. Denying a shorter prefix in every spelling would fit, but would deny the whole worktree or directory.
- Codex: `:workspace` makes `/tmp` writable, and its read-only names apply only to workspace roots, so a worker can create `.git` in `/tmp` or in any directory there that holds no repository; git run in such a directory would then read that `.git/config`. Dobby protects only git paths your configuration names under `/tmp`.
- Codex: a hooks directory or config file whose absolute path holds `*`, `?`, `[` or `]` refuses a mutating run, since a profile reads such a key as a pattern, even when only the repository's own path holds one (a checkout under `[work]/`). A `:workspace_roots`-relative entry would leave the root's part out of the key.
- Neither sandbox stops a worker re-pointing a symlinked directory above a protected path, such as a `.husky` link above `core.hooksPath = .husky/_`, and then writing where it now leads. Detection reports it, because it compares the path as configured, but only after the run. Both sandboxes read the protected set at launch.
- Only a hook itself is protected, not what it runs. A hook that is a symlink to a repository file (`.git/hooks/pre-commit -> ../../scripts/pre-commit`), or that runs repository code (husky's `npx lint-staged` reading `lint-staged.config.js`, a hook calling `./scripts/check.sh`), runs a worker's edit to that file at your next commit. Detection lists a hooks directory's entries without following links, so it misses the change too. Protecting each symlinked hook's target, as `protected_paths.resolved_target` does for protected paths, would close the first case. The second cannot be closed: Dobby cannot tell what a hook will execute.
- Protected-path false positives: `git push -u`, `gh pr checkout` and `git config` during a run write `.git/config`, and an extra writable root of `$HOME`, the caller's or, for Codex, one in your own `[sandbox_workspace_write]` `writable_roots`, makes `~/.claude`, which Claude Code writes in normal use, a protected path. Each fails a mutating run that is not `danger=true`; a read-only run only warns.
- The authenticated live tests try writing `.dobby`, `.claude`, `.mcp.json`, `.codex`, `.agents` and `.git` in another letter case, but not `.gemini`, which became a protected name after they last ran.
- continue_run: a Codex follow-up's kept session holds every ancestor's rollout too (the restored ones plus its own fork), so a long chain of follow-ups grows each store; nothing prunes ancestors.
- continue_run: a user `writable_roots` entry or an extra root that holds the private runtime base makes the kept sessions writable to a mutating worker, as it already does every other run's runtime. Neither is refused.
- continue_run for Gemini is built and tested against a fake `agy` only; nothing of it has run against a real one yet. Still to probe live on agy 1.5.25 or newer: MCP servers and `agentMode` on a resumed conversation (Dobby writes both as for a new run, and the follow-up must not start a server its role does not keep); the shape of the `finish` step_update a finished turn emits (`results._finish_step` accepts `step_type: "finish"` or a tool named `finish`, and `_finish_completed` counts it only when its last report has `state: "DONE"` and no `tool_info.error`; both are guesses from the `ACTIVE`/`DONE`/`ERROR` states other tool steps report, and a wrong one makes `_answered_this_turn` rely on its other proof, a `response` that parses to the structured output, alone, so a follow-up whose `response` is not exactly that JSON fails with "agy returned no output matching the worker schema"); whether a resumed turn's step indexes continue the conversation's count (`results._resume_problem` fails a follow-up whose first `step_update` is step 0, so an `agy` that restarts the count for each invocation, or replays the conversation's earlier steps, would fail every follow-up); whether `result.conversation_id` and `result.response` are always present; whether agy 1.5.24 can resume too (follow-ups require 1.5.25, `runtime.FOLLOW_UP_MINIMUM_AGY_VERSION`); whether agy leaves a `-wal` or `-journal` after a clean exit (Dobby keeps one with the database if it does) and what a killed agy leaves (Gemini runs Dobby stopped on a timeout are refused); and whether the conversation database is always plain SQLite (`check_conversation_database` fails a follow-up whose copy does not start with its header).
- continue_run: a Gemini follow-up runs in the first run's put-back workspace with `write_file` denied on it. One live `agy` 1.5.25 follow-up showed its command being started in the first run's workspace; not yet run live (`tests/test_live_gemini.py::test_live_build_follow_ups_run_commands_in_the_first_runs_workspace`): that commands start there under the deny rule, that a refused write there does not end the turn, that `agy` itself writes nothing into its workspace (a follow-up that takes the directory alone empties it), and that a follow-up of a follow-up still uses the first run's.
- continue_run: a server from before Gemini follow-ups logs `Private runtime .../.gemini-sessions has no ownership lock; left in place for inspection` at each start. It never removes anything there.
- continue_run: a Gemini follow-up's kept conversation grows with every turn, and a follow-up of a follow-up copies the whole file again; the 512 MiB cap refuses a store past it. A Gemini follow-up cannot be continued after a multi-lens review (each subagent keeps a conversation database of its own).
- continue_run: a Gemini follow-up that agy started cold is judged by `results.read_outcome` once agy has exited, so a mutating one has already changed the repository when the error is reported (README says so, and the error response's `files_changed` lists the changes). Stopping it on the first `init` event that names another conversation would need the runner's stream pump to watch for it and kill the worker group, and a new `RunExit` field for that stop; the step-0 half should wait for the live probe above to show what real step indexes look like. The pre-launch database check is what makes a cold start unlikely until then.
- A no-repo mode for the read-only tools (the user's design, 2026-12-06). A plain folder of notes cannot be a `repo_root` today: Dobby needs git to detect a run's changes and to place its records in `<repo_root>/.dobby/`, which the user does not want in a notes folder. `repo_root` stays required, and a caller must pick the no-repo option on purpose, for example `repo_root: "no-repo"`, never inferred and never the default, so nobody lands there by accident. Read-only tools only (`plan`, `research`, `brainstorm`; probably `review` of files; never `build`, `validate` or `reverse_engineer`). The worker would run from a private scratch directory and read only the absolute `files`/`extra_roots` the caller names. Open questions: where run records go (the private runtime base, keyed by task id, so `get_run`, `wait_run`, `list_runs` and `cancel_run` need a no-repo lookup form); how a write is noticed without git (the read-only sandbox already blocks it, a bounded fingerprint walk of the named roots could warn); whether `continue_run`, review lenses and the usage check apply unchanged; the sandbox profile and MCP-server policy must stay identical to a repo run. Once it exists, the not-a-repository error should point at this option.
- continue_run: a cancelled run cannot be continued, even when its worker had started a session and the cancel came late; start a new run.
- A git worktree per `build` run.
- Quota tracking per provider.

## Codex

### Runs stall before their first output item (seen 2026-10-26, codex-cli 0.164.0)

Five of six concurrent read-only `review` runs, and one solo retry, produced only `thread.started` and `turn.started`, then no output for 180 s until the stall watchdog killed them (`stop_reason: stall`). Their stderr ended at the first response's `response.in_progress`. A 2026-11-01 investigation on codex-cli 0.165.0 could not reproduce it with plain `codex exec` or through Dobby, and the traces point at the Codex websocket transport or the provider rather than Dobby's command or config. If it recurs, capture it with plain `codex exec` first. Mitigations, all unproven:

- Retry once, automatically, a read-only run that stalled before any output item, and say so in `warnings`.
- A shorter first-output deadline than the stall threshold (`_STALL_THRESHOLD_SECONDS = 180.0` in `backends/codex/worker.py`).
- Name the condition in the stall error: the model stream never got past `response.in_progress`.
- A concurrency cap or queue for `start_run`.

### A child's collaboration call costs that lens its review (seen 2026-10-26)

Codex 0.165+ gives every review child the full collaboration toolset and a prompt to use it, even with `features.multi_agent_v2 = false` and `agents.enabled = false` in the child's agent config; no config hides the tools. A child that calls one fails its lens's integrity check, correctly. The lost lens now gets a `next_steps` entry naming the single-lens re-run (`rerun_lens_next_steps` in `review_common.py`). Not done: an automatic retry, because folding a second run's findings into a manifest that vouches for one run would blur what the evidence verified.

### The verification chain rests on one property Dobby cannot enforce

Every rollout check assumes the read-only-sandboxed parent Codex process cannot write under the private `CODEX_HOME/sessions`. That is Codex/Seatbelt sandbox behaviour, not something this repo controls, and Codex writes its own root rollout there. If a future Codex ever made `CODEX_HOME` agent-writable, a prompt-injected parent could fabricate a child rollout and defeat every check at once. Re-check the sandbox policy against each Codex baseline (currently `codex-cli 0.174.0`).

### Smaller open items

- `-c`/`--config` is deprecated in the codex-cli 0.176 alphas (#65357): unknown keys are rejected even inside inline tables, and new keys will not be accepted through `-c` at all. Every key Dobby passes today is on the frozen allowlist (`codex-rs/utils/cli/src/legacy_fields.rs`). Before Dobby needs a new one, move its overrides into the private `config.toml` or a `-p` profile, after checking how those rank against a trusted project's config, which `-c` beats today.
- A non-review worker can still spawn subagents through the `multi_agent` feature, on by default though deprecated; since 0.170 they keep the parent's sandbox. Turning it off (`features.multi_agent=false`) for every other role is untested live.
- A saved Fast speed (`service_tier`) carries into every worker, since Dobby copies your config, and costs more usage per run. Dobby neither pins nor reports it.
- `sandbox_mode`, `agents.enabled` and `features.multi_agent_v2` in Dobby's review child agent files probably do nothing: Codex's subagent docs say custom agent files cannot override `sandbox_mode`, `approval_policy`, `model_provider` or `mcp_servers`, and list only a few feature keys. Harmless while the parent runs read-only and the rollout checks reject nested sessions.
- The catalog gives each model a `default_reasoning_level` (`low` for gpt-6.2-sol and astra, `medium` for gpt-6-luna) that Dobby ignores in favour of its flat `medium`.

- Capture a codex-cli 0.171 multi-agent review with a partial failure. The
  sanitized capture in `tests/fixtures/codex-0.171-v2-review` is a fully
  successful two-lens run, so the never-delivered paths (a lens that started
  but never wrote a child session, never reached a terminal event, or never
  delivered) are tested only against tampered copies of it and the synthetic
  writer.

- `result_with_verified_assignment_attestation` (`review_common.py`) proves the
  child *saw* the correct assignment identity, not that it reviewed that scope,
  and it does not bind the parent's spawn-message plaintext. The load-bearing
  scope defence is the out-of-band agent definition plus the child's
  instruction to prefer it. Keep the distinction in mind before treating the
  digest as a scope binding.

- Scope substitution is bound by instruction, not made impossible. The child
  holds the authoritative assignment and is told to report a conflicting task
  payload, but a reviewer model persuaded by a crafted payload while still
  echoing the expected digest would pass every mechanical check. Closing that
  needs provider-side verification of the delivered plaintext.

## Tooling

- `_reject_unknown_tool_arguments` (`server.py`) reaches into `server._tool_manager`, `tool.fn_metadata.arg_model` and `tool.parameters`. The SDK exposes no public hook for `extra="forbid"` (python-sdk #3067), and dropping the guard would silently restore whole-repo runs from a misspelled `files`. A compatible 2.x release could change those internals and break `create_server()` at import; the latest-dependency CI lane exercises exactly this path. Revisit if the SDK adds a supported hook.
- Consider widening the ruff rule selection (import sorting, `UP`, `SIM`, `ASYNC`) in a dedicated change. `ASYNC240`/`ASYNC221` report ~130 findings that need individual judgement about which blocking calls are deliberate.
- The mutation tool sees only in-process coverage. Lines that run only inside a subprocess the suite starts (the stdio server in the stop tests, the snapshot worker) are never mutated, and a test that reaches a line only that way is found only by the whole-suite fallback. Measuring subprocesses too (coverage's `patch = subprocess`) would close both gaps.

### Known-equivalent mutants (do not "fix" with tests)

Mutation testing (`scripts/mutation_test.py`, see AGENTS.md) over every
executed comparison, boolean operator, `not`, and bool constant reports these
as surviving. Each was checked and is genuinely unkillable, so a test for it
would assert nothing. The machine-readable survivor list that the CI mutation
lane consults — these equivalents and the not-yet-killed remainder alike — is
`scripts/mutation_baseline.json`; this section stays the home of the proofs.
When a new survivor is genuinely equivalent, record the proof here and refresh
the baseline with `uv run python scripts/mutation_test.py sweep
--update-baseline`. A survivor with no entry here is presumed a test gap:

- `@dataclass(frozen=True)` -> `frozen=False`. Nothing mutates these
  instances, so immutability has no observable effect.
- Two branch guards in the rollout reader (`backends/codex/rollouts.py`), both
  made unreachable by `_is_consumed_rollout_record`, which admits only
  `session_meta` and `turn_context` records, `response_item` payloads
  `function_call` / `function_call_output` / `agent_message`, `event_msg`
  `task_complete` payloads, and child start records in either shape
  (`sub_agent_activity` events and `item_completed` items of type
  `SubAgentActivity`):
  `item.get("type") == "response_item" and payload.get("type") ==
  "agent_message"` — the only records that differ under `or` are either
  `continue`d by an earlier branch or never consumed; and
  `isinstance(call_id, str) and isinstance(call_name, str)` when building the
  call-id map, because the lookup that reads it re-checks both the key type and
  the exact name, so a malformed entry can never be retrieved.
- `emitter is not None and event_sink is not None` -> `or` where
  `_execute_process_with_streaming_logs` starts live event delivery
  (`runner.py`). The guard only decides whether a delivery task exists, and
  the two cases `or` adds deliver nothing either: without a sink the emitter
  has no live queue, so `_deliver_live_events` returns at once; without an
  emitter (no `events_jsonl`) the task fails on its first line, before any
  sink call, and `_drain_event_sink` retrieves that failure so asyncio never
  logs it. No event reaches a sink and the run's result is unchanged.
- `sort_keys=True` -> `False` in the canonical review assignment
  (`PromptLoader._render_review_subagent_assignment`, `prompts.py`). Every key
  comes from a fixed dict literal, the shared assignment plus three per-lens
  keys; a request supplies only values (strings, lists of strings, booleans,
  an int, null), never a key or a nested object. So either setting gives every
  run one fixed order. Nothing builds the assignment a second time to compare
  it. Children receive the rendered text and attest the digest Dobby computed
  from that same text. Codex rollout validation compares the parsed object,
  and `json.loads` equality ignores key order. The flag stays so that
  reordering the literal does not change the canonical form.

As of the 2026-12-05 sweep every recorded survivor is one of the equivalents
above: 18 `frozen=True` flips plus the four proofs, 1,643 of 1,665 mutants
killed (98.7%). Any other survivor is a test gap.
