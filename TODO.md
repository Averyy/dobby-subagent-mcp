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

Related, not Gemini-specific:

- Codex: the Ghidra socket directories `reverse_engineer` mounts are writable roots; read access may be enough.
- Codex: credential storage managed through `requirements.toml` is not detected by the keyring preflight, which reads only `config.toml`.
- `.claude/` in the repository: should Gemini mutating runs be write-denied it, as they are `.codex/` and `.agents/`? Probably yes, but not yet done. Claude Code runs the hooks in a repository's `.claude/settings.json` outside any sandbox once the folder is trusted, so a worker that plants one gets code run with the user's full rights in their next Claude Code session there; `.mcp.json` at the repository root (project MCP servers, run once approved) is the same shape. Against denying: a `build` asked to edit the project's `.claude/` commands, agents or skills would then fail, so it may need to be opt-in. And it would close the hole only for Gemini: Codex's `workspace-write` protects `.git`, `.codex` and `.agents`, not `.claude/` or `.mcp.json`, and has no per-path deny rule, so the Codex side would need detection instead, such as flagging any change under them in a mutating run's snapshot diff as a warning or sandbox violation.
- Gemini: the `.dobby/`, `.codex/` and `.agents/` write denials name one spelling of each path. macOS volumes are case-insensitive by default, so a worker writing a `.CODEX/config.toml` that does not exist yet reaches the same file Codex reads as `.codex/config.toml`. Whether `agy`'s rules and its terminal sandbox match a differently cased path is unverified; check it in a live run before relying on these denials on a case-insensitive volume. It matters most for `.codex/` and `.agents/`, which usually do not exist yet, so no matcher that resolves the real path could recover the denied spelling; `.dobby/` and `.git` always exist by the time a mutating run starts.
- Codex: a mutating worker (`build`, `validate`, `reverse_engineer`, all `workspace-write`) can edit every run's artifacts under `<repo>/.dobby/runs/`, not just its own. `workspace-write` protects only `.git`, `.codex` and `.agents` inside a writable root, and Codex has no per-path deny rule, so nothing stops it. `get_run` and `list_runs` return another run's `result.json` as written, so such a worker can forge a finished run's result, including a review's `manifest_validated: true` and its findings. It can also edit a concurrent run's `prompt.txt` or `output-schema.json` in the moment between Dobby writing them and that run's CLI reading them at launch. Dobby's own reads and writes are safe against this (regular files only, never through a link, only in the run directory it created), so the exposure is integrity, not escape. Options: keep run records outside the repository (for example under the private runtime base, keyed by repository), or authenticate `result.json` with a key no worker can read. Gemini mutating runs are write-denied `.dobby/`.
- Follow-up or resume for a finished run.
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

Every rollout check assumes the read-only-sandboxed parent Codex process cannot write under the private `CODEX_HOME/sessions`. That is Codex/Seatbelt sandbox behaviour, not something this repo controls, and Codex writes its own root rollout there. If a future Codex ever made `CODEX_HOME` agent-writable, a prompt-injected parent could fabricate a child rollout and defeat every check at once. Re-check the sandbox policy against each Codex baseline (currently `codex-cli 0.171.0`).

### Smaller open items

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

As of the 2026-12-04 sweep every recorded survivor is one of the equivalents
above: 16 `frozen=True` flips plus the four proofs, 1,505 of 1,525 mutants
killed (98.7%). Any other survivor is a test gap.
