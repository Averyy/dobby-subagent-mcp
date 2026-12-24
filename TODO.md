# TODO

Open work only. Finished work is in CHANGELOG.md and git history.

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
- Gemini live tests are all `live_auth`: they need a signed-in `agy` and run only with `DOBBY_RUN_LIVE_GEMINI=1`.
- No captured `agy` stream or transcript corpus is checked in; Gemini tests use hand-built streams.
- `agy` 1.5.24 quarantines a 0-byte or truncated JSON file left by an interrupted write. Where the quarantined copy goes is unverified: if it lands in `brain/`, a review interrupted mid-write would fail its "unexpected `brain/` entry" check and lose every finding.
- `--print-timeout` could end a run that reaches its deadline with a clean `result` event (status, usage, conversation id) before Dobby's own kill. Untested with `--input-format stream-json`.
- The `init` event names the run's `permission_mode`, `model` and `tools`. Dobby reads none of them: it could refuse a run whose mode is not the one it set or whose tools include an MCP server it turned off.
- The protected-path spellings cover letter case and every single code point APFS treats as ASCII text (`ſ`, the Kelvin sign, `ß`, `ẞ`, the Latin ligatures, U+037E and U+1FEF; probed on macOS 26 over every assigned code point, and no code point APFS ignores). HFS+ volumes also ignore some code points in names, such as U+200C, so a name holding one can reach a protected path past every rule there. A future APFS with newer Unicode tables could fold more.

## Claude backend: open items

- Multi-lens review. It needs one subagent per lens and evidence that each ran as assigned, like Codex's rollouts or `agy`'s transcripts. Until then a caller runs one review per lens.
- Linux was checked by hand, once (see `docs/internals/claude-code.md`). A real sign-in, x86-64 and a distribution that restricts user namespaces are untested. That check needs no credentials, so it could run in a local Linux container.
- On Linux a `.claude.json` that is replaced while a command runs becomes readable to that command. Only denying the whole folder would hold, and that is the user's home.
- `CLAUDE_CODE_OAUTH_TOKEN` and `ANTHROPIC_API_KEY` were tried only with dummies against a stand-in for the API, never with a real one.
- `reverse_engineer` with a program open in Ghidra is untested.
- A repository inside Claude Code's temp folder (`/tmp/claude-<uid>`): the worker's shell can create new files beside it, because Claude Code always leaves that folder writable and a denied path cannot have a writable one inside it.

## Other open items

- Dobby answers `initialize` only once its model lists are in, or after 10 seconds. Codex does not wait for an optional server, so its first turn can miss Dobby's tools. Answering at once would fix that, but the instructions could then no longer list the model options.
- A process a worker leaves outside its process group is found by the environment it inherited (`leftovers.py`), which macOS hides for Apple's own programs. One made of nothing else (a `zsh` loop around `sleep`) still outlives its run there. Recording the worker's descendants while it runs would catch it.
- `.dobby/runs/` is swept only when a run ends in that repository, so one Dobby is no longer used in keeps its last logs.
- Codex: the Ghidra socket directories `reverse_engineer` mounts are writable roots; read access may be enough.
- Codex: the per-run permission profile carries over only the user's own `[sandbox_workspace_write]` grants. Grants in `/etc/codex/config.toml` no longer apply to mutating runs.
- Codex: an administrator's `allowed_permission_profiles` requirement that does not allow `dobby_<task id>` makes Codex fall back to another profile, without Dobby's read-only entries. Dobby does not detect it.
- Codex: `sandbox_violations` misses two denials the `--json` stream never shows: a patch Codex's own path check rejects ("patch rejected: writing outside of the project") and a shell command Codex reports as sandbox-denied as it starts. The session rollout holds both as tool output; reading it for every run would mean forcing `history.persistence` on, as multi-agent review already does.
- Codex: `codex mcp list` fetches the OAuth metadata of an enabled streamable HTTP server Codex holds no credentials for. Dobby turns off the servers it already knows of for the listing, so this reaches only allowlisted servers, which the run contacts anyway, and servers defined only in a layer Dobby does not read, before launch turns those off. No Codex command lists servers without that check (0.169 to 0.174).
- Codex: whether the prompt offers fetchaller or Ghidra is read from the user's and the repository's config files only, so an allowlisted server defined only in `/etc/codex/config.toml` or a managed profile stays on but is not offered.
- Protected-path detection does not fingerprint submodule git directories (`<common>/modules/*`), another linked worktree's `config.worktree` that held no setting when the snapshot was taken, or the checkouts under `.claude/worktrees/`. `.claude/` or `CLAUDE.md` in a subdirectory are out of its reach.
- git's hooks, template and config paths are found for the repository, each writable root that is a git worktree, and every other worktree of their repositories. A nested repository of its own or a submodule's worktree inside a writable root keeps its own `.git` and `core.hooksPath` (a submodule's `.husky/_`) writable to every provider's workers and out of detection; a submodule's `.git` file matters most, since your next `git status` in the superproject runs git inside it. Also not covered: a path named through `%(prefix)`, a system config file that does not exist yet or holds no setting (`git config --list` names the system file, and follows its includes, only once it holds one), and the includes and settings of an include git skips now that it cannot parse. A relative `init.templateDir` or `GIT_TEMPLATE_DIR` is taken as relative to each worktree's top level, though git reads it from wherever `git init` or `git clone` runs.
- More than 32 include targets git does not read now (an `includeIf` whose condition does not hold, or a file with no settings), or includes nested deeper than 10 levels, refuse every run, read-only ones included, because detection runs the same lookup. Fail-closed is intended: past the bound Dobby cannot say which files git might read.
- Gemini: a protected path deep inside a writable root needs more spellings than the 4096-rule cap, so every Gemini mutating run in that repository is refused: a linked worktree at `.worktrees/feat` (147,456 spellings of its `.git`), or a hooks path such as `tools/release-hooks`. Denying a shorter prefix in every spelling would fit, but would deny the whole worktree or directory.
- Codex: `:workspace` makes `/tmp` writable, and its read-only names apply only to workspace roots, so a worker can create `.git` in `/tmp` or in any directory there that holds no repository; git run in such a directory would then read that `.git/config`. Dobby protects only git paths your configuration names under `/tmp`.
- Codex: a hooks directory or config file whose absolute path holds `*`, `?`, `[` or `]` refuses a mutating run, since a profile reads such a key as a pattern, even when only the repository's own path holds one (a checkout under `[work]/`). A `:workspace_roots`-relative entry would leave the root's part out of the key.
- No provider's sandbox stops a worker re-pointing a symlinked directory above a protected path, such as a `.husky` link above `core.hooksPath = .husky/_`, and then writing where it now leads. Detection reports it, because it compares the path as configured, but only after the run. Each reads the protected set at launch.
- Only a hook itself is protected, not what it runs. A hook that is a symlink to a repository file (`.git/hooks/pre-commit -> ../../scripts/pre-commit`), or that runs repository code (husky's `npx lint-staged` reading `lint-staged.config.js`, a hook calling `./scripts/check.sh`), runs a worker's edit to that file at your next commit. Detection lists a hooks directory's entries without following links, so it misses the change too. Protecting each symlinked hook's target, as `protected_paths.resolved_target` does for protected paths, would close the first case. The second cannot be closed: Dobby cannot tell what a hook will execute.
- Protected-path false positives: `git push -u`, `gh pr checkout` and `git config` during a run write `.git/config`, and an extra writable root of `$HOME`, the caller's or, for Codex, one in your own `[sandbox_workspace_write]` `writable_roots`, makes `~/.claude`, which Claude Code writes in normal use, a protected path. Each fails a mutating run that is not `danger=true`; a read-only run only warns.
- The authenticated live tests try writing `.dobby`, `.claude`, `.mcp.json`, `.codex`, `.agents` and `.git` in another letter case, but not `.gemini`, which became a protected name after they last ran.
- continue_run: a Codex follow-up's kept session holds every ancestor's rollout too (the restored ones plus its own fork), so a long chain of follow-ups grows each store; nothing prunes ancestors.
- A caller's writable extra root that reaches the private runtime base is refused, but a user `writable_roots` entry above it, or a repository whose worktree holds it (a repository of `HOME`), still makes kept sessions, no-repo run records and every run's runtime writable to a mutating Codex worker (a repository there does the same for Gemini). Refusing those would stop every mutating run in such a setup; protecting the base inside the root would have to leave the run's own scratch directory, which is in it, writable.
- continue_run for Gemini has run live on agy 1.5.25: a follow-up resumed its own conversation, sibling follow-ups never saw each other, tokens were the follow-up's own, step indexes continued the conversation's count, and the `finish` step_update reported `state: "DONE"`. Still to probe live: MCP servers and `agentMode` on a resumed conversation (Dobby writes both as for a new run, and the follow-up must not start a server its role does not keep); how a real denial on a resumed turn is reported (the one live attempt declined without trying); whether agy 1.5.24 can resume too (follow-ups require 1.5.25, `runtime.FOLLOW_UP_MINIMUM_AGY_VERSION`); and what a killed agy leaves (Gemini runs Dobby stopped on a timeout are refused).
- continue_run: a Gemini follow-up runs in the first run's put-back workspace with `write_file` denied on it. Live on agy 1.5.25, commands started there, a follow-up of a follow-up used the same one, and a `touch` there was refused without ending the turn. Not checked: that `agy` itself writes nothing into its workspace (a follow-up that takes the directory alone empties it).
- continue_run: a server from before Gemini follow-ups logs `Private runtime .../.gemini-sessions has no ownership lock; left in place for inspection` at each start. It never removes anything there.
- continue_run: a Gemini follow-up's kept conversation grows with every turn, and a follow-up of a follow-up copies the whole file again; the 512 MiB cap refuses a store past it. A Gemini follow-up cannot be continued after a multi-lens review (each subagent keeps a conversation database of its own).
- continue_run: a Gemini follow-up that agy started cold is judged by `results.read_outcome` once agy has exited, so a mutating one has already changed the repository when the error is reported (docs/reference.md says so, and the error response's `files_changed` lists the changes). Stopping it on the first `init` event that names another conversation would need the runner's stream pump to watch for it and kill the worker group, and a new `RunExit` field for that stop; the step-0 half should wait for the live probe above to show what real step indexes look like. The pre-launch database check is what makes a cold start unlikely until then.
- no-repo runs have not run live. First: whether `agy` honours a `read_file` rule that names a single file, in its file tools and its terminal sandbox (`tests/test_live_gemini.py::test_live_no_repo_run_reads_the_file_it_names_alone_and_so_do_its_follow_ups`). If it does not, ask the user whether Gemini should require folders; never widen the grant to the file's folder silently. Then a Codex run and its follow-up, which forks from another working directory than the history names (`tests/test_live_codex_v2.py`), and a multi-lens review on each provider.
- no-repo: codex-cli 0.170, the minimum, is assumed to accept `--skip-git-repo-check` before `fork`; the live flags lane checks only the latest CLI.
- no-repo: a server from 0.2.3 or earlier logs `no ownership lock` for `.no-repo-runs` and `.no-repo-sessions` at each start, and one that sweeps a dead server's no-repo runtime first cannot mark its record, which stays a placeholder.
- no-repo: a private cache directory inside a git worktree (a dotfiles repository of `HOME`) makes Codex treat it as the project of the private working directory and load its `AGENTS.md`. `project_root_markers=[]` might stop that; unverified on codex-cli 0.170.
- continue_run: a cancelled run cannot be continued, even when its worker had started a session and the cancel came late; start a new run.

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

Every rollout check assumes the read-only-sandboxed parent Codex process cannot write under the private `CODEX_HOME/sessions`. That is Codex/Seatbelt sandbox behaviour, not something this repo controls, and Codex writes its own root rollout there. If a future Codex ever made `CODEX_HOME` agent-writable, a prompt-injected parent could fabricate a child rollout and defeat every check at once. Re-check the sandbox policy against each Codex baseline (currently `codex-cli 0.179.0`, where `codex sandbox -P :read-only` refused the write).

### Smaller open items

- `-c`/`--config` is deprecated since codex-cli 0.175.0 (#65357): unknown keys are rejected even inside inline tables, and new keys will not be accepted through `-c` at all. Every key Dobby passes today is on the frozen allowlist (`codex-rs/utils/cli/src/legacy_fields.rs`, read at 0.177.3). Before Dobby needs a new one, move its overrides into the private `config.toml` or a `-p` profile, after checking how those rank against a trusted project's config, which `-c` beats today.
- A non-review worker can still spawn subagents through the `multi_agent` feature, on by default though deprecated; since 0.170 they keep the parent's sandbox. Turning it off (`features.multi_agent=false`) for every other role is untested live.
- A saved Fast speed (`service_tier`) carries into every worker, since Dobby copies your config, and costs more usage per run. Dobby neither pins nor reports it.
- `sandbox_mode`, `agents.enabled` and `features.multi_agent_v2` in Dobby's review child agent files probably do nothing: Codex's subagent docs say custom agent files cannot override `sandbox_mode`, `approval_policy`, `model_provider` or `mcp_servers`, and list only a few feature keys. Harmless while the parent runs read-only and the rollout checks reject nested sessions.
- The catalog gives each model a `default_reasoning_level` (`low` for gpt-6.2-sol and gpt-6.3-astra, `medium` for gpt-6-luna) that Dobby ignores in favour of its flat `medium`.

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

- Nothing runs the test suite on Linux since GitHub CI was removed, though the Codex, DeepSeek and Claude providers support it. A local Linux container could.
- `_reject_unknown_tool_arguments` (`server.py`) reaches into `server._tool_manager`, `tool.fn_metadata.arg_model` and `tool.parameters`. The SDK exposes no public hook for `extra="forbid"` (python-sdk #3067), and dropping the guard would silently restore whole-repo runs from a misspelled `files`. A compatible 2.x release could change those internals and break `create_server()` at import; the latest-dependency run in `docs/internals/release.md` exercises exactly this path. Revisit if the SDK adds a supported hook.
- Consider widening the ruff rule selection (import sorting, `UP`, `SIM`, `ASYNC`) in a dedicated change. `ASYNC240`/`ASYNC221` report ~130 findings that need individual judgement about which blocking calls are deliberate.
