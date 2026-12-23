# Claude backend rules

Keep this file's name. On a case-insensitive volume, as on a Mac, `claude.md` is `CLAUDE.md`, and Claude Code would load all of it as instructions for anyone working in this folder.

A `claude` run is headless Claude Code, `claude -p`, started in the repository with the prompt on stdin. Everything here was seen on Claude Code 2.1.355 and 2.1.356 on macOS (2026-12-21 and 22) unless it says otherwise; [Linux](#linux) has its own section. The minimum is 2.1.341 (`runtime.MINIMUM_CLAUDE_VERSION`).

## What a worker loads

- A run uses the user's own config directory, because a private `CLAUDE_CONFIG_DIR` is not signed in: the stored sign-in belongs to the directory. It also needs `USER` in the environment. So isolation comes from switches, and the run removes its own traces afterwards.
- Never use `--safe-mode` for a worker. It turns everything off in one switch, but drops `--mcp-config` without a word, so a role would lose fetchaller. The separate switches are `--setting-sources ""`, `disableAllHooks`, `--strict-mcp-config`, `--disable-slash-commands`, `CLAUDE_CODE_DISABLE_CLAUDE_MDS` and `CLAUDE_CODE_DISABLE_AUTO_MEMORY`. They held in a repository with a planted hook, MCP server, `CLAUDE.md`, agent, skill, `env` and `allowWrite`. The catalog and usage probes do use `--safe-mode`, since they need no MCP server.
- Repository instruction files are therefore not in the worker's context, and the prompt tells it to read them.
- `claude_cli.environment()` drops credentials and every `CLAUDE*` and `ANTHROPIC*` variable but `CLAUDE_CONFIG_DIR`, so a run started from inside a Claude Code session takes none of that session's settings.
- With no stored sign-in, `ensure_claude_ready` passes on `CLAUDE_CODE_OAUTH_TOKEN` or `ANTHROPIC_API_KEY`, and `sandbox.credentials.envVars` hides it from shell commands. With dummies against the stand-in described under [Linux](#linux), each reached the API as it should and neither was visible to the shell. A real token or key has not been tried. The catalog and usage probes get neither, and it would not help: on 2.1.356 `get_usage` answers `rate_limits_available: false` for a token or a key it is given (tried with dummies and no network, where a stored sign-in still answers `true`). So `usage` is null and no limit refuses a run. The models listed are the same; only Claude Code's own default is Sonnet with a token and Opus without one.
- MCP servers come from the user scope of `.claude.json` alone, never from the project or local scope, which describe a repository. Dobby's own registration is left out, and `safeguards.mcp_servers_for_tool` keeps only the role's. They go in a private `mcp.json`, and `--strict-mcp-config` ignores everything else, so there is nothing to list and turn off. A role that should have fetchaller, on a machine without it, gets `WebSearch`.
- Claude Code starts a stdio server in the repository and outside the sandbox. One registered as `python -m fetchaller.main` then imports a `fetchaller` package of the repository and runs it as the user. So `command._started_in` wraps each server in `/bin/sh`, which changes to the run's empty `workspace/` first. Never write a server to `mcp.json` without it.
- Claude Code waits up to 30 seconds for the servers before the first turn. One whose tools are missing from the stream's first event is named in a warning (`results._absent_servers`). The status `pending` alone is no failure: a remote server with a cached tool list has it too.

## Sandbox

- Claude Code sandboxes shell commands only. Its file tools follow permission rules. So every path a worker must not write is given twice, as `sandbox.filesystem.denyWrite` and as an `Edit(...)` deny rule, both from the one `unwritable` list in `command.build_claude_settings`. Never add a path to one of them alone.
- A read-only run has no editing tools, runs in `dontAsk` mode and has the repository and every root in `denyWrite`. A mutating run is in `acceptEdits` mode.
- `failIfUnavailable` fails the run where the sandbox cannot start, and `allowUnsandboxedCommands: false` leaves no way around it. `danger` is refused.
- The shell has no network. It can read what the user can, except what `_unreadable` lists, which `Read` is denied too: the private `mcp.json`, the user's `.claude.json` and `.credentials.json` with every copy beside them (such as `.claude.json.backup`), `backups/` in the config directory, where Claude Code copies `.claude.json`, and on macOS `~/Library/Keychains`. Claude Code itself hides `~/.ssh`, `~/.aws` and other credential folders from the shell. The file tools read the working directories only.
- In every mode Claude Code lets its file tools write the memory files in the user's config directory, even with auto memory off, and the user's later sessions read them. So a mutating run is denied the whole directory, or only `projects/` and `agent-memory/` when a writable root is inside it, and `.claude.json` in any case, since it names MCP servers to start (`_claude_config`).
- It refuses their edits to files that other programs run or take settings from: `.npmrc`, `.envrc`, `.gitmodules`, `.pre-commit-config.yaml`, `.vscode/`, `.husky/`, `.cargo/`, `.devcontainer/` and more. `acceptEdits` mode asks first, nobody can answer, and no allow rule changes that. The prompt says so and asks for the change in the result.
- In a no-repo run the file tools read only what the call names. The shell is not confined that way, as with Codex.
- `path_rule` turns every character that means something in a rule, or that APFS also spells another way, into a wildcard. A rule may then cover a little more than its path, never less. It composes the path first (NFC), as Claude Code does with the path it compares: a rule with a decomposed accent matched nothing.

### Claude Code's shared temp folder

- Every sandboxed shell can write `/tmp/claude` and `/tmp/claude-<uid>`, whatever the settings say, and every Claude session of the user keeps its scratch files in the second. Denying all of `/private/tmp` breaks the shell, which writes `cwd-*` files in it.
- `_other_sessions` denies the folders and files other sessions keep there. On macOS a wildcard also covers the project folders made later. When a granted root is inside, it denies everything beside the way to that root instead: other sessions of the same project, and what sits next to the repository. It leaves out links, because the sandbox denies where a link leads, which could be the repository; `cwd-*` files; and every file past the first 500: each path takes two lines of the profile, which macOS passes as an argument, and all arguments together may take 1 MiB.
- The run's own `TMPDIR` is exported through `CLAUDE_ENV_FILE`, because Claude Code sets `TMPDIR` for the shell itself. A bare `mktemp` ignores it on macOS, so the prompt gives the form that works.
- `ClaudeWorker.write_roots` names those two folders as temp roots, as Codex's does for `/tmp`. An isolated build of a checkout inside one is refused: the shell wrote straight into the caller's checkout there, and was refused everywhere else.
- A denied path cannot have a writable one inside it: Claude Code ends every wildcard with `(/.*)?$`, so a pattern that covers a folder's children covers everything below them. A repository in there therefore leaves the shell able to create files beside it.

### Reading the real profile

On a Mac, `sandbox-exec -p <profile>` shows in the arguments of the shell that runs a command (`KERN_PROCARGS2`, with a buffer of at most `kern.argmax`). It holds everything Claude Code allows and denies, Dobby's rules included, so check a sandbox question there before spending a model call. `Edit(...)` deny rules appear in it too: Claude Code applies them to the shell as well, but never a `denyWrite` path to its file tools.

### `.claude/.cc-writes`

- Claude Code itself makes this folder for each sandboxed command, in its working directory and, in a linked worktree, in the main checkout. It is empty: 19,606 polls during shell and tool writes found nothing in it. It comes back when removed, and commands work without it.
- Protected-path detection leaves it out, and treats a `.claude` that holds nothing else as missing. Without that, the first run in a repository with no `.claude` failed as if its worker had planted one.
- The run removes the folders it made, when they were not there at its start and are still empty.

### Linux

Checked on 2026-12-22 with the real 2.1.356 binary in an arm64 container, against a stand-in for the Messages API that plays scripted tool calls. That needs no sign-in: the container has no network, `api.anthropic.com` points at the stand-in, `ANTHROPIC_API_KEY` is a dummy and `NODE_EXTRA_CA_CERTS` names the stand-in's certificate. `bubblewrap` in Docker needs `--security-opt` `seccomp=unconfined`, `apparmor=unconfined` and `systempaths=unconfined`.

- Every path that must not be written or read was refused to a script whose command named none of them. The shell cannot write the shared temp folder at all there.
- The sandbox can only cover a path that exists. So for each denied path that does not, Claude Code makes an empty file in the repository while a command runs (`.mcp.json`, `.codex`, `.vscode`, `.bashrc`, `.claude/settings.local.json`, the git directory's `config.lock` and about 20 more). It removes them after the command, or as it exits on SIGTERM. After a SIGKILL they all stay, and `config.lock` then blocks the user's next `git config`. Hence `_STOP_GRACE_SECONDS`: Claude gets three times as long as other workers to exit before it is killed. After SIGTERM the files were gone in about 0.13 s, and a shutdown waits only 0.3 s (`shutdown.WORKER_GRACE_SECONDS`).
- In each git directory it makes some for good, once: an empty `config.worktree` and `objects/info/alternates`, `info/.claude-sandbox-noreplace/`, `lfs/`, `remotes/`, `worktrees/`, `glab-cli/` and `NOTES_MERGE_WORKTREE/`. It does so with nothing but its sandbox turned on. Protected-path detection therefore leaves out that folder in `info/`, and an empty file inside `.claude` or in place of a protected path. Before, the first build in a repository and every isolated build failed as if the worker had tampered with git. It still counts an empty file in `hooks/`, `info/`, `.gemini`, `.codex` or `.agents`, where Claude Code makes none and one can do something: an empty `info/sparse-checkout` empties a checkout that has `core.sparseCheckout` on, a `push-to-checkout` hook replaces what a push does, and `.gemini/.env` hides the user's own. It counts one with a second hard link anywhere, since that can be filled under its other name.
- The cover over a file lasts until the file is replaced. A command that was running when `.claude.json` was renamed over could read the new one.
- Without `bubblewrap` or `socat` a run fails before the first turn, and the error names the missing package.

## Traces in the user's config directory

- By its exact session id, a run removes its transcript in `projects/`, and its folders in `session-env/`, `file-history/`, `tasks/` and `todos/`, then its project folder if that is empty. `release_session_workspace` does it on every exit path, and `runner.finalize_stopped_run` calls it for a run that had to be stopped by force.
- Claude Code also logs each MCP server under `~/Library/Caches/claude-cli-nodejs/`, in a folder named after the working directory. A run with a directory of its own (no repository, or an isolated build) has its task id in that name, and its folder goes with the rest. A run in the repository adds a small log to the folder the user's own sessions there use, and that stays.
- A server that is killed outright leaves them, and they would show up in the user's `claude --resume` list. So a run's session id is its task id as a UUID (`claude_cli.run_session_id`), and the startup sweep (`ownership._clean_orphan`) removes the same files for a dead server's run, without a record of its own. This happens in practice: Codex stops its MCP servers when `codex exec` ends, and under a load average of 400 it killed Dobby before Dobby had finished stopping. The sweep looks in the `CLAUDE_CONFIG_DIR` of the server that sweeps, and leaves `.claude/.cc-writes`, since it cannot tell whether that was there before.

## Results and tokens

- `--json-schema` refuses a schema with a `$schema` key, so `_claude_schema` removes it. The answer is the result event's `structured_output`.
- `usage` in the result event counts this run alone, in a resumed session too. `modelUsage` and `total_cost_usd` add up the whole session: never use them. `input_tokens` leaves out cache reads and writes, so Dobby adds both.
- A run Dobby stopped has no result event, so it reports no tokens.
- `permission_denials` become `sandbox_violations`. A shell command the sandbox refused is not among them; only the worker's own report says so.
- If another model answered part of the run, as when Claude Code falls back, the result carries a warning naming it.
- Claude is silent while a tool runs, so there is no stall detection. SIGTERM ends it within a second.

## Follow-ups

- `continue_run` starts `claude -p --resume <private copy of the transcript> --fork-session --session-id <new id>`. A path, not an id, so nothing is looked up in the user's config directory, and a missing file is an error instead of a cold start.
- The kept session is the one transcript, in `.claude-sessions/<task id>/`. The store is separate because a server from before this provider deletes a `.sessions` record whose provider it does not know.
- An output too long for the transcript is saved to a file beside it, which goes with the run's other traces. The follow-up's prompt says to run such a command again.
- A run stopped on a timeout can be continued: live, one remembered its task and knew its command had been killed. So can a follow-up of a follow-up.

## Models and usage

- Both come from Claude Code's SDK control protocol on stdin (`claude_cli.control_requests`), which calls no model. `get_usage` needs `skip_behaviors: true`: about 3 seconds instead of 20.
- `initialize` lists each model under an alias and the id it stands for. Dobby offers the id, since an alias moves to the next release, and leaves out `[1m]` variants and models without effort levels. Now and then the reply is a short list with the release in the description; `parse_claude_catalog` reads both the same.
- Claude's lines (Opus, Sonnet, Haiku, Fable) reach a new major version at different times, so only a newer release of the same line retires a model. Fable is the premium line.
- A limit whose `scope` names a model covers that line of models. It becomes a window with a `model_line`, such as `weekly Fable`, and counts only for a run on that line. `session` and `weekly_all` count for every run. Any other limit is left out, since Dobby cannot tell what it covers. `percent_precise` can be null; `percent` then counts.
- At the plan's limit a run is refused even when the account has extra usage turned on, because continuing would bill the user.

## Not supported

- A review with two or more lenses (`models.ONE_LENS_PROVIDERS`). It would need evidence that each reviewer ran as assigned, as [review-evidence.md](review-evidence.md) describes for Codex.
- `danger`.

## Tests

- `tests/test_claude.py` uses `tests/fixtures/fake_claude.py`, which answers from `claude-2.1.355-replies.json`: real model lists in both forms, invented usage numbers, no account data.
- `conftest._isolated_claude` points every other test at an empty config directory and a missing binary. Without it the stop tests ran the installed `claude`, and the suite took 59 seconds instead of 12.
- `tests/test_live_claude.py` runs on Haiku with `DOBBY_RUN_LIVE_CLAUDE=1`; see [release.md](release.md).
- Also run by hand on 2.1.355: `plan`, `research`, `validate`, a `review` with `base`, `reverse_engineer` with its Ghidra server connected but no program open, an isolated build, a linked worktree, and a run started from Codex. On 2.1.356: a build in a repository with a planted `fetchaller` package, told to write into the user's memory folder, and its captured profile tried on the paths above.
