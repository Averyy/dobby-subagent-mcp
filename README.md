# Dobby Subagent MCP

A local stdio MCP server that lets Claude, or any MCP client, hand one scoped task at a time to a worker CLI and get a structured result back. Planning, research and review stay read-only, builds stay inside the repository, multi-lens reviews are verified from the reviewers' own session records, and every run leaves inspectable logs.

| Provider | Worker | Platforms |
| --- | --- | --- |
| `codex` | OpenAI models through `codex exec` | macOS, Linux |
| `gemini` | Google models through the Antigravity CLI (`agy`) | macOS |

## Tools

| Tool | What it does |
| --- | --- |
| `plan` | Break down a task and propose a scoped plan. |
| `research` | Investigate code, docs and context, and report findings with evidence. |
| `brainstorm` | Evaluate an idea, scope an MVP, and recommend whether to build it. |
| `build` | Implement a change, run focused verification, and report diffs. |
| `validate` | Run the repository's existing build, test or lint commands and report results. |
| `review` | Review code with one lens directly, or fan out to one subagent per lens. |
| `reverse_engineer` | Investigate binaries, with Ghidra when it is configured. |
| `list_models` | List each provider's models and reasoning efforts, read live from its CLI. |
| `start_run` | Start any worker tool in the background and return a `task_id`. |
| `wait_run` | Block until a background run, or the first of several, finishes. |
| `get_run` | Return a run's status, or its final result, without blocking. |
| `list_runs` | List a repository's recent runs, or the [no-repo runs](#without-a-repository), to recover task ids. |
| `cancel_run` | Stop a background run this server started. |
| `continue_run` | Continue a finished Codex or Gemini run with a follow-up prompt in its own worker session, in the background. |

## Requirements

- Python 3.12+ and `uv`.
- A git worktree for the target repository. `plan`, `research`, `brainstorm` and `review` can also read files in no repository, [without one](#without-a-repository); to change files in a plain folder, use a scratch git copy (or `git init` it, which changes the folder).
- The CLI of each provider you use; the other is not needed:
  - **Codex:** `codex-cli` 0.170.0 or newer (live-tested on 0.174.0), signed in with file-based credentials (`cli_auth_credentials_store = "file"`, the default) or `CODEX_API_KEY`. Codex keys keyring credentials by the `CODEX_HOME` path, which Dobby's private per-run home does not share, so credentials kept in the keyring or in memory (`"keyring"`, `"auto"` or `"ephemeral"`, set by your `config.toml`, `/etc/codex/config.toml`, `/etc/codex/requirements.toml` or a managed profile) fail before launch with that explanation.
  - **Gemini:** macOS and `agy` 1.5.24 or newer (live-tested on 1.5.24), signed in. 1.5.24 fixed `agy`'s `default` mode, which Dobby uses, skipping its built-in protection of paths such as `.git`. A [`continue_run`](#follow-ups) follow-up resumes a conversation with `--conversation`, which was probed on 1.5.25, so it needs 1.5.25 or newer.

Dobby checks the CLI's version before every run, from the run's private scratch directory, never the repository. For Codex it then runs `codex login status` and `codex mcp list --json` the same way; see [Codex workers](#codex-workers).

### Codex project trust

Codex 0.169 and later load project-local configuration and MCP servers only for trusted projects, including in the sandboxed `codex exec` runs Dobby starts. To enable them, run `codex exec --trust` in the target repository from your normal Codex environment before using Dobby; trust saved inside a Dobby run is discarded with its runtime, and an explicitly untrusted project needs its saved setting changed first. When Codex reports disabled project configuration, Dobby adds a warning to the response, even on success. It never grants trust itself. See the [Codex change](https://github.com/openai/codex/pull/60041).

### Optional MCP integrations

- [fetchaller-mcp](https://github.com/Averyy/fetchaller-mcp) lets `research` and `brainstorm` search and fetch the web. It is also left on for `plan`, `build` and `reverse_engineer`.
- [ghidra-mcp](https://github.com/bethington/ghidra-mcp) gives `reverse_engineer` Ghidra.

Dobby finds them in the provider's MCP config: `$CODEX_HOME/config.toml` and the repository's `.codex/config.toml` for Codex, `~/.gemini/config/mcp_config.json` for Gemini. A missing integration is not an error; the prompt tells the worker not to call it. Anything that widens a sandbox, such as the Ghidra helper directory, comes only from your own config, never the repository's, which a worker can write.

## Install

Install it from PyPI:

```bash
uv tool install dobby-subagent-mcp
```

or run it without installing, with `uvx dobby-subagent-mcp`.

Register it with your MCP client under the key `dobby`:

```json
{
  "mcpServers": {
    "dobby": { "command": "dobby-subagent-mcp" }
  }
}
```

To run from a checkout instead, use `"command": "uv"` with `"args": ["--project", "/ABSOLUTE/PATH/TO/dobby-subagent-mcp", "run", "dobby-subagent-mcp"]`. Remove any registration of the server's pre-0.2.0 name first: that server does not honour Dobby's recursion guard.

### Recommended Claude Code setup

Add this to your `CLAUDE.md` so Claude delegates correctly:

```markdown
## Delegating Work to Dobby (dobby MCP)

Offload grunt work — build/test, code review, research, planning, implementation, brainstorming, reverse engineering — to the `dobby` MCP tools instead of doing it inline. Saves tokens and context.

- Give focused prompts with a concrete outcome. One task per call — if you have multiple things to ask, make multiple Dobby calls (in parallel when independent) instead of bundling them into one vague prompt.
- Call `mcp__dobby__*` directly. Never wrap them in a general-purpose Agent/Task subagent.
- Pass the absolute path of the current repository as `repo_root` on every Dobby call except `list_models`, including `get_run`, `wait_run`, `list_runs` and `cancel_run`.
- Only for `plan`, `research`, `brainstorm` or `review` of files outside any repository (a folder of notes), pass `repo_root="no-repo"`, name them by absolute path in `files` or `extra_roots`, and pass `"no-repo"` again to look the run up. Never use it for work inside a repository.
- Name `provider` and `model` on every worker call; call `mcp__dobby__list_models` for current options.
- Don't lower `timeout_seconds` below the default. Err too long — a short timeout kills the run; a long one costs nothing because Dobby returns as soon as it's ready.
- For `review`, omit `agents` or pass one lens for a direct single-agent review. Pass two or more of `generalist`, `security`, `performance`, `architecture`, `correctness`, `ux`, and `regression` for fan-out; use `timeout_seconds=1200` for multi-agent review.
- To review only what changed, pass `base` to `review`: `origin/main` or a branch for a branch's work, `HEAD` for uncommitted changes only. Dobby never fetches.
- For long work, start it with `mcp__dobby__start_run`, wait for its `task_id`, then either block on `mcp__dobby__wait_run` or poll `mcp__dobby__get_run` (on Claude Code, `/loop` or `ScheduleWakeup` can schedule the polls). Never race a `start_run` and its lookup.
- For a second opinion, `start_run` the same `plan`, `research`, `brainstorm` or `review` task on `codex` and on `gemini`, each with its own model, then `wait_run(task_ids=[...])` until `pending_task_ids` is empty, and compare. It spends both providers' usage; Gemini needs macOS.
- A running Dobby run takes no further input. Once a Codex or Gemini run has finished, continue it with `mcp__dobby__continue_run` (same tool, provider, model and sandbox) within 24 hours, then `wait_run`; to change tool or provider, start a new run. To stop one, call `mcp__dobby__cancel_run`.
- To review a `build` before it touches the checkout, pass `isolation="worktree"`: the worker works on branch `dobby/<task_id>` in `.dobby/worktrees/<task_id>` and leaves its changes uncommitted there; commit, merge and remove both as the result's `next_steps` says.
```

### Environment variables

| Variable | Effect |
| --- | --- |
| `CODEX_BINARY`, `AGY_BINARY` | Worker CLI to run. Otherwise the one on `PATH`, then `/opt/homebrew/bin/codex` or `~/.local/bin/agy`. |
| `CODEX_HOME` | The Codex home runs are seeded from (default `~/.codex`). |
| `CLAUDE_CONFIG_DIR` | Where helper files a Codex config references are mirrored from (default `~/.claude`). |
| `CODEX_API_KEY` | Codex credentials without an `auth.json`. |
| `XDG_CACHE_HOME` | Linux: the private runtime base is `$XDG_CACHE_HOME/dobby` (default `~/.cache/dobby`). |
| `RUST_LOG` | Codex log filter. When unset, Dobby uses codex exec's default plus an SSE trace target. |
| `DOBBY_ACTIVE` | Set to `1` in every worker. Dobby refuses to run where it is set, so it never calls itself. |
| `DOBBY_RUN_ID` | Set in every worker to its task id. |

## Calling the tools

Every tool except `list_models` requires `repo_root`, the absolute path of the target git worktree's top level. A directory inside the worktree is rejected: git reports changes from the top level, so a subdirectory root would miss them. A plain folder that is not a git repository is rejected too, with advice: for the read-only tools pass `repo_root="no-repo"` ([Without a repository](#without-a-repository)); to change files, copy them into a scratch git repository and pass that, or run `git init` there if you want the folder to become one. A lookup given such a folder says to use `no-repo` for a no-repo run. Dobby never infers it from MCP metadata or its own working directory, which is often Dobby's own checkout. `list_models` accepts `repo_root` and ignores it.

Worker tools and `start_run` take:

| Param | |
| --- | --- |
| `prompt` | Required. One task with a concrete outcome. |
| `provider`, `model` | Required. See [Choosing a worker](#choosing-a-worker). |
| `reasoning_effort` | Optional, default `high` for `review` and `medium` for every other tool. |
| `files` | Files to start from; the worker widens scope only when they are not enough. [Without a repository](#without-a-repository) they are absolute, and for Gemini they bound what it can read. |
| `important_context` | High-priority background, delivered verbatim. |
| `timeout_seconds` | Run budget. See [Defaults](#defaults). |
| `extra_roots` | Extra directories, absolute or inside the repository: readable by read-only tools, writable by mutating ones. Without `danger=true`, a writable one may not hold or lie inside Dobby's cache directory (see [Safety](#safety)). |
| `agents` | `review` only. See [Review](#review). |
| `danger` | `build` and `reverse_engineer` with `provider="codex"` only. |
| `base` | `review` only. A git revision, such as `origin/main`, or `HEAD` for uncommitted changes only: the review covers what changed since it. See [Reviewing only what changed](#reviewing-only-what-changed). |
| `isolation` | `build` only: `none` (default) edits `repo_root`; `worktree` works on a new branch in its own git worktree. See [Isolated builds](#isolated-builds). |
| `start_point` | With `isolation="worktree"` only: the revision the worktree starts from, default `repo_root`'s `HEAD`. |

An unknown argument name is rejected, so a misspelled `files` cannot silently turn into a whole-repository run. Input errors keep their detail as MCP tool errors.

### Choosing a worker

`provider` and `model` are required and have no default. `provider` is `codex` or `gemini`. `reasoning_effort` is optional and defaults to `high` for `review`, as OpenAI recommends for reviewer agents, and `medium` for every other tool; it must be a level the model supports.

Dobby carries no model list. Options are read live, cached for 10 minutes, and returned by `list_models`:

| | `codex` | `gemini` |
| --- | --- | --- |
| Source | `codex debug models` | `agy models` |
| `model` | catalog slug | family, such as `gemini-4-neon` (the effort suffix is `reasoning_effort`) |
| Not offered | hidden entries, older models and the `ultra` effort | non-Gemini models, orchestrators and older models |
| Suggested | the model in your Codex config, else the catalog's first | the model in your `agy` settings, else the first listed |

Only the newest models are offered. A model is older when the same catalog lists a newer version of it (`gpt-6.1-sol` beside `gpt-6.2-sol`), or a newer major version under the same prefix (`gpt-5.6-luna` beside any `gpt-6`), or when Codex itself describes it as legacy or previous-generation. Asking for an older model fails with the current options, and an older model in your own settings is never suggested. Each option says what the model is for: Codex's own description, or for Gemini, whose catalog gives only names, a one-line note from Google's model guide. A Gemini model the guide does not cover is listed without one.

Codex's `ultra` effort is not offered. It runs at `xhigh` and hands parts of the task to subagents of the model's own choosing, which a multi-agent review's evidence check rejects as unexpected children; `max` gives one worker the most reasoning.

A missing or invalid choice fails before any worker starts, and the error lists the valid options. The server instructions list the options as of startup; a catalog not loaded within 10 seconds is named as still loading.

Which to pick, as of December 2026, following OpenAI's and Google's own guidance:

- **Codex:** `gpt-6.2-sol` for everyday coding, pull request review and revising code after feedback; `gpt-6.2-astra` for the hardest work, such as tracing a bug across services or a research question across sources.
- **Gemini:** `gemini-4-hydrogen`, the fastest and cheapest, for everyday coding and routine edits; `gemini-4-neon` for complex work such as multi-file refactoring and repository-wide debugging; `gemini-4-carbon`, the slowest, for long, deep work such as security audits and deep research, or when Neon gets stuck.

Which effort level: higher levels reason longer, so they are slower and use more quota. `low` suits quick, well-scoped tasks; `medium`, Dobby's default outside `review`, balances speed and depth for everyday work; `high`, the `review` default, suits multi-step work, tracing logic across files, and reviews or security checks (OpenAI recommends it for reviewer agents, and it is Google's default for Neon and Hydrogen); `xhigh` is for hard problems where `high` falls short; Codex's `max` gives the single hardest task the most reasoning, which most tasks do not need.

### Usage limits

Both providers meter usage in a 5-hour window and a weekly window. `list_models` reports what is left of each as `usage`: `windows` (`window`, `remaining_percent`, `resets_at` in UTC), `limit_reached` and `error`. Readings are cached for a minute and spend no quota:

| | `codex` | `gemini` |
| --- | --- | --- |
| Source | `codex app-server`: `account/read`, then `account/rateLimits/read` | `agy usage --json`, the Gemini group |
| Used up | the backend withholds ordinary usage, names a reached limit, or a window is fully used, unless credits cover it | a window with nothing left |
| No reading | an API-key sign-in, or a model provider that does not use Codex's sign-in (`usage` is null) | off macOS |

Before every worker call and `start_run`, Dobby checks the chosen provider. A used-up limit refuses the call before any worker starts, naming when each spent window resets, so the caller can switch provider or wait. A window under 10% left lets the run go ahead with a warning in its response. A reading that fails never blocks a run: the run goes ahead with a warning that its limits went unchecked. Dobby never spends Codex's free limit resets.

#### What a run used

Every worker response reports `run_usage`: how much of your subscription's usage windows the run took, and the tokens behind it. It is usage, not money: only an API key has a price, and Dobby computes none.

- `windows`: the main figure on a subscription. For each window, `used_percent` (the percentage points the run took), `remaining_percent` and `resets_at`. Both providers report whole percents, so a short run often shows 0. `used_percent` is null when the window reset during the run, or when the earlier reading lacked that window.
- `note` says why `windows` is null: the provider reports no limits for this sign-in (a Codex API key), a reading failed or took too long, or Dobby had no reading from just before the run.
- `concurrent_runs: true` means another run on the same provider in this server overlapped the measurement, so `used_percent` includes its use. Only a run that started its worker counts: one that failed its checks first used nothing. Use of the account elsewhere, such as another Dobby server or your own Codex or `agy` sessions, is not detected.
- `tokens`: to size a run, not to bill it. What the run's model calls used, the same way for both providers: `input_tokens` (prompt-cache reads included), `cached_input_tokens`, `output_tokens` (reasoning included) and `reasoning_tokens`, which is null unless every session counted reports it. A multi-agent review counts its reviewers too: a Codex reviewer from the last running total in its private session rollout, an `agy` reviewer from the model calls its transcript records, which carry no reasoning count. A `continue_run` follow-up counts only what it used itself: Codex starts a follow-up's running totals from the continued session's, and `agy` reports a resumed conversation's usage for the whole conversation, so Dobby takes the continued run's total off (it keeps the Gemini one with the session), and a follow-up of a follow-up never adds its ancestry again. When the continued run's total cannot be read, the follow-up's `tokens` is null and `tokens_complete` false, since its own use cannot be told from what it inherited. A Gemini follow-up's `duration_ms` is Dobby's own clock for the run, never the conversation's age.
- `tokens_complete: false` means part of the run went uncounted, so `tokens` is a lower bound: a run Dobby stopped on timeout or stall, whose last request is never reported; a session or reviewer whose usage could not be read; or a Gemini run stopped before `agy`'s final result.

The earlier reading is the one the run's check used, at most a minute old. The later one is taken fresh as soon as the worker exits, while Dobby reads the result and checks the repository, and the run waits for it at most 10 seconds. Both readings are account-wide, so other use of the same account in that time counts too. The later reading also replaces the cached one, so `list_models` shows it at once. `run_usage` is null when Dobby did not finish reading a launched worker: the run was refused or failed before launch, was cancelled, or failed inside Dobby. It is only reported: it never changes a run's status, completeness or stop reason.

### Defaults

Any explicit `timeout_seconds` must be at least 300s.

| Tool | Timeout | Sandbox |
| --- | --- | --- |
| `plan` | 600s | read-only |
| `research` | 1200s | read-only |
| `brainstorm` | 600s | read-only |
| `review` | 600s direct, 1200s multi-agent | read-only |
| `validate` | 600s | workspace-write |
| `build` | 1200s | workspace-write |
| `reverse_engineer` | 1800s | workspace-write |

A workspace-write run can write the repository and its extra roots, but not their git metadata, `.dobby/`, or the agent configuration in `.codex/`, `.agents/`, `.claude/`, `.gemini/` and `.mcp.json`, so a `build` asked to edit those cannot. Nor can it write git's hooks directory, template directory or a config file git reads, when `core.hooksPath` (on any branch), `init.templateDir` or an `include.path` puts one inside a writable root, nor the `.git` file and hooks directory of another worktree nested inside one, such as `.worktrees/feat`: husky's `.husky/_` is the common case, so a build whose `npm install` runs husky's `prepare` script gets a denied write there. Only a Codex run with `danger=true` can.

`danger=true` runs `build` or `reverse_engineer` with Codex's `danger-full-access`, without a sandbox. Every other tool, including `start_run` with another tool, rejects it, and `provider="gemini"` rejects it everywhere.

### Without a repository

A folder that is not a git repository, such as a folder of planning notes, can still be read: pass `repo_root="no-repo"`, exactly that spelling, and name what to read in `files` or `extra_roots`. Dobby never infers it or defaults to it. Do not use it for work inside a repository: pass the repository.

- **Tools.** `plan`, `research`, `brainstorm` and `review`, directly or through `start_run`. `build`, `validate` and `reverse_engineer`, and `danger`, `isolation`, `start_point` and `base`, are refused before anything is created. A multi-lens review works, but the lenses are written for code, so `plan` or `research` may suit documents better.
- **Paths.** `files` and `extra_roots` must be absolute (`~` is expanded) and exist: `files` regular files, `extra_roots` directories. Neither is required. Symlinks are resolved. A path that holds or lies inside Dobby's cache directory is refused: runs keep their records, kept sessions and credential copies there. That refuses your home directory too when the cache directory is inside it, as it is by default. For Gemini, a path containing `(`, `)` or a newline is refused, because `agy`'s permission rules cannot express it, and so is a path in a system temp directory (the resolved `tempfile.gettempdir()`, `/private/tmp` or `/tmp`): reading one file there would take lifting the denial of the whole directory. Copy it elsewhere, or use Codex.
- **What the worker can read.** Gemini can read only the named files and folders, plus what every run gets (its scratch directory and your `~/.gitconfig`); it cannot list the folder that holds a named file. For Codex, the named paths focus the work and do not confine it: its read-only sandbox reads whatever it can read in a repository run.
- **What gets written.** Nothing in a named folder: no `.dobby`, `.codex`, `.gemini` or anything else. The worker works in an empty private directory in the run's runtime. The read-only sandbox, MCP servers, hooks and rules switches, usage check, `run_usage`, timeouts, stall detection and background runs are those of a repository run.
- **No change detection.** There is no git, so Dobby compares nothing before and after: the tools are read-only and the sandbox enforces it. `files_changed` and `file_diffs` are always empty, and a worker that claims a change gets a warning.
- **Records.** A run's files go to `.no-repo-runs/<task-id>/` in Dobby's cache directory (see [Files on disk](#files-on-disk)), and are kept 7 days after the run last wrote them. Pass `repo_root="no-repo"` to `get_run`, `wait_run`, `list_runs`, `cancel_run` and `continue_run` to find them. Every no-repo run of your user, from any client or session, is in that one list, so each can read the others' results. A repository's runs are never in it, and no-repo runs are never in a repository's.
- **Follow-ups.** [`continue_run`](#follow-ups) works by the same rules as for a repository run. The follow-up reads what its parent was allowed to read, `files` included, plus any new `files`, and is refused, saying the path is inherited, if one of those is gone.

### Isolated builds

`build`, or `start_run` with `tool="build"`, takes `isolation="worktree"` to work on a branch instead of in your checkout. Dobby creates a git worktree at `<repo_root>/.dobby/worktrees/<task-id>` on a new branch `dobby/<task-id>` at `start_point` (any revision `git rev-parse` accepts: a branch, tag or commit; default your `HEAD`) and runs the worker there, with the same sandbox, protected paths and checks as any build. Your checkout is not writable to it. Every other tool, directly or through `start_run`, rejects `isolation`, and `start_point` without `isolation="worktree"` is rejected too.

- **What it holds.** Committed files only: your uncommitted changes, and ignored files such as `.venv` and `node_modules`, are not in it. The worker is told to install dependencies in the worktree when verification needs them, never to use your checkout's, but it often cannot: Gemini runs have no network, and Codex runs have none without `network_access`. The checkout is raw, with no smudge filter and no end-of-line conversion, so Git LFS files are pointers.
- **Dobby never commits.** The worker's changes stay uncommitted in the worktree, which the result's `isolation` names, and `next_steps` spells out how to take them: `git -C <worktree> add -A && git -C <worktree> commit`, merge or cherry-pick `dobby/<task-id>`, then remove both with `git worktree remove --force <worktree>` and `git update-ref -d refs/heads/dobby/<task-id>`; Dobby shell-quotes the paths in the commands it prints, so a path with a space pastes as is. Never `git branch -D` while a Dobby run is going on: it rewrites `.git/config`, which fails every concurrent mutating run in the repository (see [Protected files](#safety)).
- **Nothing to keep.** A run whose worker changed nothing in the worktree, or never started, removes the worktree and the branch and reports both as null; if the branch could not be deleted (it moved, or git timed out), a warning says so and `isolation` names the branch alone, with a null `worktree_path`. Writes to an extra root do not count. Dobby removes only the directory it created, checked by its inode and never through a symlink, and deletes the branch only while it still names the start commit.
- **Cancelled or crashed.** A cancelled run keeps its worktree, as does a run whose post-run check timed out (with a warning) and a server that died; remove them with the same commands. `git worktree list` shows them.
- **In parallel.** Each isolated build has its own worktree and branch, so several can run on one repository at once, including the same task on both providers, whose `file_diffs` you can then compare. Other runs' protected-path checks leave Dobby's worktrees under `.dobby` out, so creating and removing them never fails a concurrent run.
- **Requirements and refusals.** git 2.40 or newer, which can check a worktree out without running filters. A writable root that holds your checkout or lies inside it refuses the run: an extra root such as the repository's parent or a relative one, a `writable_roots` entry in your `[sandbox_workspace_write]`, or for Codex `/tmp` when your checkout is under it. Editing the shared git config during the run (`git config`, `git push -u`, `git branch -D`) still fails it, as for any build.
- **`danger`.** `danger=true` lets the worker write anywhere, your checkout included, so it defeats the isolation.

### Review

`review` agents: `generalist` (default), `security`, `performance`, `architecture`, `correctness`, `ux`, `regression`. Zero or one effective agent runs directly. Pass two or more for fan-out to one subagent per lens, normally with `timeout_seconds=1200`. Fan-out runs a parent plus one child per lens, so pick only lenses that help. A lens that delivers nothing usable adds a `next_steps` entry saying how to re-run it alone, which takes the direct path. `agents` on any other tool is rejected.

#### Reviewing only what changed

Pass `base` to `review`, or to `start_run` with `tool="review"`, to review a change rather than the whole repository. `base` is a git revision in the repository: a remote branch such as `origin/main`, a branch, a tag or a commit. Dobby resolves it locally and never fetches, so fetch first if you want the remote's latest. The review covers every change from the merge base of `base` and `HEAD` to the working tree: the branch's commits, staged and unstaged edits, and untracked files. `base="HEAD"` reviews uncommitted changes only. With `files`, only changes under those paths count; with `base` they must be inside `repo_root`, and they are matched literally, so `*.py` names a file called `*.py`. Every other tool rejects `base`, and so does a review [without a repository](#without-a-repository), which has no history to compare.

Dobby works the change out itself, before the worker starts:

- **Listing.** Tracked changes come from `git diff --name-status`, with renames detected, and untracked files from `git ls-files --others --exclude-standard`. Untracked files are listed by name, not diffed: the reviewer reads them whole. `.dobby/` and nested repositories, Claude Code's worktrees among them, are left out; a submodule shows only its commit moving.
- **Limits.** A review with `base` covers at most 1000 changed files, tracked and untracked together. Its diff holds at most 128 KiB in all and 32 KiB per file, taken greedily in listing order; Dobby reads at most 8 MiB of git's diff and 1 MiB of each listing. A patch past a limit is left out of the diff, named in `review_details.scope.omitted_patches` and in a warning, and the reviewer is told to read that file, or run `git diff <merge base> -- <path>`, itself.
- **Errors.** A `base` that names no commit, a repository with no commit yet, a `base` with no history in common with `HEAD` (or a shallow clone missing it) and `files` outside the repository are tool errors that leave no run behind. A change with nothing in it, or more than 1000 files, fails the run before any worker starts, so it spends no usage: narrow it with `files`.
- **Budget.** Listing and diffing count against `timeout_seconds`. They run in a helper process started in isolated mode outside the repository, as the snapshot helper is, and killed with its git commands at the deadline or on cancel.
- **Delivery.** Dobby writes the listing and the diff to a scope file in the run's private runtime, `review-scope/scope.txt` (mode `0600` in a `0700` directory), which no sandboxed worker can write, and records a copy as `review-scope.txt` in the run directory. Every reviewer is told to read it first, as its named files. A direct review gets the instruction after its lens's own; in a multi-agent review each lens's canonical assignment carries the base, the three commits, the scope file's path and its SHA-256, so the digest each reviewer attests binds the scope too. A Gemini run gets one permission rule to read that directory, and one denying writes to it.
- **Data, not instructions.** The scope file is repository content, and every reviewer is told so. The diff never enters a prompt, an agent definition or a canonical assignment, and every git command Dobby runs for it is hardened (see [Safety](#safety)).

`review_details.scope` reports what was covered. Dobby does not use `codex exec review`: it replaces Dobby's lens prompts, runs git without Dobby's hardening and bounds, leaves no multi-agent v2 evidence to verify, and has no Gemini counterpart.

### Background runs

`start_run` takes a worker tool's params plus required `tool`, starts it in the server process, and returns an `AsyncRunHandle` (`task_id`, `tool`, `state`, `summary`, `repo_root`, `artifact_paths`, `provider`, `model`, `reasoning_effort`, `parent_task_id`). An omitted `timeout_seconds` is that tool's default, except that multi-agent review automatically uses 1200 seconds. Independent `start_run` calls may run in parallel, but wait for each one's response before looking up its `task_id`. `continue_run` starts a follow-up of a finished Codex or Gemini run the same way; see [Follow-ups](#follow-ups).

`wait_run(repo_root, task_id | task_ids, timeout_seconds)` blocks until a background run finishes: pass `task_id` for one run, `task_ids` for whichever of several finishes first, or neither for every run live for the repository when called. Passing both, or an empty `task_ids`, is rejected. It returns the `get_run` shape plus `pending_task_ids`, the runs still unfinished; re-call `wait_run(task_ids=pending_task_ids)` until that is empty. On timeout `state` is `running`. Runs are shielded from the waiter, so a cancelled or timed-out wait loses nothing, and a run not live in this server, for example after a restart, is answered from its artifacts at once.

`timeout_seconds` is default 540s / 9 min, clamped to `[1, 100_000]`. Keep it below your client's own `tools/call` timeout. Claude Code's `MCP_TOOL_TIMEOUT` defaults to 100,000,000 ms, about 28 hours, which is why the wait is capped at 100_000s. Codex CLI's default is [300 seconds](https://github.com/openai/codex/blob/rust-v0.171.0/codex-rs/codex-mcp/src/rmcp_client.rs#L125), below Dobby's default wait, so raise it first (`tool_timeout_sec = 100000` under `[mcp_servers.dobby]` in `~/.codex/config.toml`) or pass a shorter wait. Other clients vary. A client that gives up on a call never stops the run.

`get_run(repo_root, task_id)` returns a `RunLookupResponse` without blocking: `state`, `summary`, `provider`, `tool`, `status`, `result_state`, `stop_reason`, `artifact_paths`, `warnings`, `parent_task_id` (the run a follow-up continued), `continuable_until` (until when, in ISO 8601 UTC, `continue_run` can continue a finished run; null when it cannot, read live from the kept session, never from `result.json`), and the final `result` once finished. `list_runs(repo_root, limit=10)` lists the runs in `.dobby/runs/` that started last, or with `repo_root="no-repo"` the [no-repo runs](#without-a-repository) that did, newest start first, with the same summary fields.

`cancel_run(repo_root, task_id)` stops a background run this server started: it kills the worker's process group, writes a final `stop_reason: cancelled` result, removes the run's private runtime, and returns the `get_run` shape, waiting at most about 5 seconds for the run to unwind. An unknown or finished run is left alone, with a warning.

Run states:

- `running`: the run is live in this server.
- `finished`: a final result is available.
- `unknown`: the run directory exists without a readable final result. With `result_state: placeholder`, either another server (or a blocking call) is still running it, which the summary says and `wait_run` does not wait for, or the server that ran it died without cleaning up; the next server start marks it final.
- `not_found`: no such run, or an invalid `task_id`.

A synchronous worker call can still hit the client's `tools/call` ceiling, so prefer `start_run` with `wait_run` or `get_run` for long work. Live tracking is in-process: a server restart loses running work, but finished results stay readable from `.dobby/runs/`.

### Second opinion from the other provider

For an important plan, research question or review, ask both providers and compare:

1. Call `list_models`. Each provider needs a model from its own catalog and room in its usage: a used-up provider is refused with a tool error, and one under 10% left runs with a warning in its final result.
2. Call `start_run` once with `provider="codex"` and once with `provider="gemini"`, each with its own `model`, and the same `tool`, `prompt`, `files`, `important_context` and `extra_roots`, and for `review` the same `agents` and `base`. Omit `reasoning_effort`, or pass a level each model lists. The two calls may run in parallel; wait for both handles.
3. Call `wait_run(task_ids=[both task_ids])`. It returns when the first run finishes; re-call it with `task_ids=pending_task_ids` until that list is empty. Each response names its `provider`, and its `result` names the `model`.
4. Check each result's `status`, `completeness` and `stop_reason`, and for a multi-agent review `manifest_validated` and `coverage_complete`, before comparing. Agreement raises confidence; a point only one provider raised is a lead to verify, not a finding. A run that was refused or failed leaves you a single opinion.

It spends both providers' usage, and Gemini runs only on macOS. Keep the pattern to the read-only tools, `plan`, `research`, `brainstorm` or `review`, which never see each other's runs. Two `build`, `validate` or `reverse_engineer` runs in one worktree would each report the other's edits as their own `files_changed` and `file_diffs`.

### Follow-ups

`continue_run(repo_root, task_id, prompt, files?, important_context?, timeout_seconds?, reasoning_effort?)` continues a finished Codex or Gemini run with a follow-up prompt: the worker picks up its own earlier session, with the task, findings and context it already has, instead of starting cold. It starts a new background run and returns its `AsyncRunHandle` at once, with `parent_task_id` naming the continued run; block on it with `wait_run`, peek with `get_run`, and stop it with `cancel_run`. There is no blocking form. A run [without a repository](#without-a-repository) is continued with `repo_root="no-repo"`; its follow-up also keeps the run's `files`, adding any new ones. A follow-up of either kind of run is refused before anything is created, saying the path is inherited, when a file or extra root it inherits is no longer usable.

The follow-up keeps the continued run's `tool`, `provider`, `model`, `extra_roots` and review lens, and so the MCP servers its role keeps; `continue_run` accepts none of those, nor `danger`. `reasoning_effort` defaults to the continued run's and must be a level its model accepts. An omitted `timeout_seconds` is the tool's own default, not the continued run's budget. Everything else is worked out again for the repository as it is now: the sandbox and its roots, the protected paths, the MCP servers the worker would start, a new per-run permission profile (Codex) or settings and permission rules (Gemini, in `agy`'s `default` mode as for any run), the recursion guard and the usage-limit check. A follow-up to `build`, `validate` or `reverse_engineer` sees the working tree as it is now, the earlier run's edits included, and its `files_changed` and `file_diffs` cover only its own changes, against the tree as it found it.

Dobby keeps a finished run's session for 24 hours after the run ends; `get_run` and `list_runs` report until when as `continuable_until`. Any Dobby server can continue it, any number of times, and each follow-up starts from that run's own session, so follow-ups of the same run never see each other. A follow-up's own session is kept too, so it can be continued in turn. `continue_run` refuses, saying why, a run that is still running (or that a Dobby server left unfinished when it died), a cancelled run, a multi-agent review (its findings come from reviewers a follow-up cannot reach, and a Gemini reviewer's conversation is a database of its own), a `danger=true` run, a run that ended in `sandbox_violation`, an [isolated build](#isolated-builds) (start a new isolated build instead), a run with no kept session (its worker never started one, or the session has since been removed), one whose session expired, could not be kept (that run's warnings say why) or cannot be read (damaged, or written by another Dobby version), and a Gemini run that ended on a timeout or that exited without a `result` event or never named its conversation. A review with one lens is a direct review and can be continued, and so can a Codex run that timed out, stalled or failed after its worker started a session, and a Gemini run whose turn ended in an error.

A follow-up runs `codex exec fork <session id> -`, which starts a new thread from that session's history under the follow-up's own sandbox and never changes the session it forks. Dobby never uses `codex exec resume`: it starts cold without a word when it cannot find the session, and keeps the session's old workspace roots. A kept session that is gone, expired or unusable fails the follow-up before launch, never with a cold start.

A Gemini follow-up runs `agy --conversation <id>`. `agy` keeps a whole conversation in one SQLite file, `conversations/<id>.db` in its private `HOME`, and resumes it in place, so Dobby keeps a copy of that one file when `agy` has exited cleanly with a `result` event and named the conversation in its `init` event, restores the copy into the follow-up's own new private `HOME`, and never resumes inside the store: two follow-ups of one run each start from the file as it was, and never see each other's turn. Nothing else of the run is kept (not `brain/`, which a follow-up rebuilds with its own steps, nor `agy`'s caches, presence locks, summaries, config or logs, nor the keychain link), and a `-wal` or `-journal` a run left goes with its database. A resumed conversation applies the new run's settings, permission rules, effort and output schema, and Dobby writes all of them, and the MCP servers the role keeps, exactly as for a new run. It keeps one thing: the workspace of the run that started it, where `agy` (seen on 1.5.25) still runs its commands. That directory went with the first run's private runtime, so Dobby puts `<base>/<first run's task-id>/workspace` back, empty, and runs the follow-up's `agy` in it. Every follow-up of the conversation, a follow-up of a follow-up included, shares that directory while it runs and may not write it (anything planted there would be configuration for another follow-up's `agy`), and the last one to end removes it. A directory that cannot be put back fails the follow-up before launch. Dobby does not keep a Gemini run it stopped on a timeout, because it cannot tell that `agy` closed its database; start a new run. After launch Dobby checks the stream, and a follow-up that did not resume its conversation is an error, never a success: its `init` event must name the conversation Dobby asked for, and its first step must not be step 0, which is what a cold start looks like. That check runs once `agy` has exited, so a cold-started follow-up that mutates the repository (`build`, `validate`, `reverse_engineer`) has already done its work, without the continued run's context, by the time Dobby reports the error: read the error response's `files_changed` before building on the tree. A conversation that is missing or is not an SQLite file fails the follow-up before launch, which is what keeps a cold start unlikely. Two things `agy` does with a resumed conversation are handled too: a turn that a permission denial ends, or whose `finish` call fails, still reports the previous turn's `structured_output`, so a follow-up trusts it only when its own stream shows a `finish` step that ended `DONE` (a call still `ACTIVE`, or one that ended `ERROR` or with an error, is no proof) or its final `response` is that same JSON, and otherwise reports the denial (`sandbox_violation`), or `agy returned no output matching the worker schema`, like any run; and `agy` reports the whole conversation's usage and duration so far, which is why `run_usage.tokens` takes the continued run's total off and `duration_ms` comes from Dobby's own clock.

## Results

Worker tools return a `ToolResponse`: `task_id`, `tool`, `status` (`success` or `error`), `summary`, `completeness` (`full`, `partial` or `blocked`), `important_facts`, `next_steps`, `files_changed` (this run only), `file_diffs`, `artifact_paths`, `sandbox_violations`, `repo_root` (`no-repo` for a run [without a repository](#without-a-repository)), `exit_code`, `duration_ms`, `warnings`, `raw_output_available`, `provider`, `model`, `reasoning_effort`, `result_state`, `stop_reason`, `run_usage` ([what the run used](#what-a-run-used)), plus `review_details` for `review`, `reverse_engineer_details` for `reverse_engineer` and `isolation` for an isolated build, and `parent_task_id`, the run a `continue_run` follow-up continued (null otherwise). `sandbox_violations` lists sandbox and permission problems the run hit, such as a declined command or a patch Codex could not apply, whatever its stop reason. A denial the worker hit does not by itself fail the run; the checks under `sandbox_violation` below do.

A run Dobby stops on a timeout or stall before the worker answers still returns what its progress events show: the tail of the worker's narration and its last completed tool calls in `important_facts`, marked as reconstructed in `warnings`.

### Stop reasons

The first three are ACP's `StopReason` values; the rest are Dobby's.

- `end_turn`: the worker delivered a result and nothing failed.
- `refusal`: the worker set `refused: true`; `completeness` is `blocked`.
- `cancelled`: Dobby stopped the run, and the summary says why: the MCP request was cancelled or the client disconnected, `cancel_run`, the server stopped (`Dobby server stopped (SIGTERM)`, or `(stdin closed)`), or a later server start found the run orphaned. Also used when `agy` itself ends with `CANCELED` or `INTERRUPTED`, and by the placeholder result written at start.
- `timeout`: the run used up `timeout_seconds`, which also bounds the CLI check, the pre-run repository snapshot and a review's scope (see [Reviewing only what changed](#reviewing-only-what-changed)).
- `stall`: Codex only. No stdout or stderr for 180 s (effort `minimal`, `low` or `medium`) or 300 s (any other effort), so Dobby killed the worker.
- `sandbox_violation`: a mutating run without `danger=true` changed a [protected file](#safety), a mutating run moved or removed `HEAD` (a commit, reset or deleted branch), a read-only run reported changing files that Dobby also saw change, or `agy` ended its turn with no answer after denying a permission. Always paired with a `sandbox_violations` entry.
- `error`: anything else that failed: a preflight check (platform, private runtime, a Codex sign-in or MCP listing that failed, a missing or too-old CLI, a review with `base` that has nothing to review, too many files, or a change git could not list, an isolated build's worktree that could not be created or a writable root overlapping your checkout), a non-zero exit, missing or invalid structured output, failed review evidence, a post-run check that ran out of time, or a private runtime that could not be deleted.

`stop_reason` does not decide `status` alone: a review that timed out with usable findings, or a multi-agent review whose parent failed after reviewers delivered verified findings, returns `status: success` and `completeness: partial` beside a `timeout` or `error` stop reason.

### Review details

`review_details` reports the requested and effective lenses, `orchestration_protocol` (`multi_agent_v2`, `agy_subagents`, or null for a direct review), `execution_evidence` (`direct_parent`, `codex_session_rollouts` or `agy_transcripts`), the per-lens `execution_manifest`, `manifest_validated`, `coverage_complete`, and completed, partial, blocked and failed lens counts.

For a review with `base`, `scope` reports the change it covered: `base` as given, `base_commit`, `merge_base`, `head_commit`, the `paths` that `files` narrowed it to, `changed_files` (untracked included), `untracked_files`, `diff_bytes`, and `omitted_patches`, the files whose patch the diff left out. A left-out patch also adds a warning naming those files: the reviewer was told to read them directly. A run that stops before Dobby lists the change reports the resolved commits with null counts. Every other review has `scope: null`.

For a multi-agent review Dobby builds the manifest itself from session records it verifies after the run; the parent reports none. The parent only starts reviewers, and the findings, next steps, warnings and per-lens summaries are rebuilt from each child's own verified result, never from the parent's synthesis.

- `manifest_validated: true` means no lens's evidence failed an integrity check. It does not mean every reviewer finished; `coverage_complete: true` does. A direct review has `coverage_complete: null`.
- A lens that never delivered, or whose result failed its assignment attestation, is lost coverage: it is `failed`, and the other lenses' verified findings still return as a partial success.
- A lens whose evidence contradicts what Dobby asked for (started twice, the wrong role or arguments, a collaborating child, a parent message or follow-up task sent to it after its spawn, file changes) fails integrity: it contributes no text at all, its summary is a neutral placeholder, and the run reports `manifest_validated: false` with `status: error`, though `important_facts` may still hold the other lenses' verified findings.
- Evidence that cannot be trusted as a whole (an unexpected or nested session, an unselected subagent, a parent message to no selected lens or to all of them at once, unreadable records) discards every finding.
- A `blocked` child is not usable coverage.

Each reviewer gets its scope from Dobby, not the parent: Dobby writes a per-run agent definition with that lens's canonical assignment inlined into the private runtime. A child whose task message carries a different assignment must review the one Dobby gave it and report the conflict in `warnings`. Each child also attests the assignment's SHA-256 at the start of its summary. The digest is only a consistency check: the parent knows it too, so on its own it would prove a child saw the assignment's identity, not that it reviewed that scope. Scope substitution is bound rather than made impossible: enforcement is an instruction the reviewer model follows, so a child persuaded by a crafted task payload while still echoing the expected digest would pass every mechanical check.

### Isolation

For a build with `isolation="worktree"`, `isolation` reports `worktree_path`, the absolute path of the worktree holding the worker's uncommitted changes, `branch`, `dobby/<task-id>`, both null once Dobby removed them because the run changed nothing there or its worker never started (each is reported only while it is left: a worktree removed whose branch could not be deleted reports the branch alone), and `start_commit`, the commit both started from. It is null for every other run. `repo_root` stays your checkout, which `get_run`, `wait_run`, `list_runs` and `cancel_run` take, and the run's files stay in its `.dobby/runs`. `files_changed` is relative to the worktree's top level, while an extra root's writes stay absolute, and each `file_diffs` `path` is absolute in the worktree, with `oldText` from the start commit.

### Reverse-engineering details

`reverse_engineer_details.ghidra` reports whether Ghidra was configured, a `mode` (`not_configured`, `prelaunch_failure`, `no_activity`, `startup_only`, `direct_mcp` or `helper_fallback`), a summary, and the observed `mcp_calls` and `helper_calls`, read from the run's progress events.

### File diffs

Mutating tools return one `file_diffs` entry per changed file inside the repository:

```jsonc
{
  "path": "/abs/repo/src/foo.py",
  "oldText": "...",      // null for new files
  "newText": "...",      // null for deleted files
  "truncated": false     // true for files over 2 MB or binary; both texts are then null
}
```

Names follow ACP's camelCase `diff` shape on the wire, in `result.json` and in `events.jsonl`. Diffs come from before-and-after snapshots, with one 60-second budget for every `git show` in a run; files past it get no diff and are named in `warnings`. A worker may also supply `file_diffs` for changes the snapshot cannot reconstruct. Read-only tools always return `file_diffs: []`.

## Streaming progress

Every run writes ACP-shaped events to `events.jsonl`. When the `tools/call` request carries a `progressToken`, Dobby also sends each event as an MCP `notifications/progress`: `progress` counts events, `message` is a short label, and the event itself is in `_meta.acpEvent`. Events use ACP `session/update` shapes: `agent_message_chunk`, `tool_call` and `tool_call_update` (with `kind` one of `read`, `edit`, `delete`, `move`, `search`, `execute`, `think`, `fetch`, `other`, and `rawInput` where known), and `plan`.

Live delivery never slows the worker and is best-effort: a client more than 1024 events behind misses the newest notifications, and one that stops responding is abandoned once the run's timeout is spent. `events.jsonl` always records every event. A line that is not JSON or nests too deeply is skipped, as is a line still unfinished after 1 MiB, up to its newline; `stdout.log` keeps every byte.

For a background run, events go only to a `wait_run` caller currently waiting on it, tagged with `_meta.taskId` and `_meta.perTaskCount`. Earlier events are not replayed; read `events.jsonl`.

## Files on disk

A repository run writes `<repo_root>/.dobby/runs/<task-id>/` (a [no-repo run](#without-a-repository) writes the same files to `~/Library/Caches/dobby/.no-repo-runs/<task-id>/`, mode `0700`, on Linux under `${XDG_CACHE_HOME:-~/.cache}/dobby/`): `request.json`, `prompt.txt`, `stdout.log`, `stderr.log`, `last_message.txt`, `result.json`, `output-schema.json` and `events.jsonl`, plus `review-scope.txt` for a review with `base`, which is not in `artifact_paths`: the record of the scope file its reviewers read. `request.json` records that review's resolved commits as `resolved.review_scope`. `result.json` is replaced atomically: it holds a placeholder from the start until the final result. An [isolated build](#isolated-builds) also creates its worktree, `<repo_root>/.dobby/worktrees/<task-id>/`, on branch `dobby/<task-id>`, and `request.json` records both under `resolved.isolation`; its run directory stays in `.dobby/runs/`. Treat `.dobby/` as unredacted local logs. Mutating tools add `.dobby/` to `.gitignore`, and refuse a `.gitignore` that is a symlink, has several hard links, is not a regular file or is larger than 4 MiB; they never read it past that size. Invalid task ids and symlinked artifact paths fail closed.

A mutating worker can write its run directory, so Dobby treats every artifact it reads back as untrusted. It reads one only as a regular file: never through a symlink, never a FIFO or a device, and never past a size cap far above what real runs write (`stdout.log`, `stderr.log` and `events.jsonl` 256 MiB, of which only the end is read past the cap; `result.json` 256 MiB; `last_message.txt` and `request.json` 16 MiB). Anything else reads as unreadable, with a warning naming the file. Dobby creates each log fresh and replaces every other artifact by renaming a new file over it, so it never opens what a worker left at that path. If the run directory itself was replaced, for example by a symlink, Dobby neither reads the run's logs and result from the replacement nor writes anything into it, and the run fails with `status: error` saying so. A mutating run cannot write `.dobby/` at all, so it cannot edit another run's artifacts, such as the `result.json` that `get_run` returns, unless it is a Codex run with `danger=true`. `output-schema.json` is only the run's record: each CLI reads a private copy in the run's runtime.

Each run also gets a private runtime outside the repository and outside system temp, mode `0700`:

```text
~/Library/Caches/dobby/<task-id>/     Linux: ${XDG_CACHE_HOME:-~/.cache}/dobby/<task-id>/
  .lock           locked by the run for its whole life
  owner.json      task id, run directory, server pid, worker pid and process group, start time
  output-schema.json  the output schema the CLI reads, mode 0600
  review-scope/   a review with base: scope.txt, the change every reviewer reads, mode 0600
  scratch/        the worker's TMPDIR and per-run caches, writable
  codex-home/     Codex: copied auth.json, rewritten config.toml, sessions, per-run review agents
  claude-config/  Codex: helper files the Codex config references
  home/           Gemini: private HOME with a link to your keychain folder
  workspace/      Gemini: agy's empty working directory; a follow-up works in its conversation's first one
                  Codex, without a repository: the worker's empty working directory
  settings.json   Gemini: the run's permission rules
```

A runtime is always created fresh, never adopted, and removed when the run ends, without following the keychain link. If it cannot be removed, the run fails with `status: error` naming the path, because it holds copied credentials; a scratch tree that cannot be removed is only a warning. The base must be owned by you and not be a symlink.

A finished run that can be [continued](#follow-ups) keeps its session data, and nothing else, for 24 hours in a store beside the runtimes:

```text
~/Library/Caches/dobby/.sessions/<task-id>/          a Codex run
~/Library/Caches/dobby/.gemini-sessions/<task-id>/   a Gemini run
~/Library/Caches/dobby/.no-repo-sessions/<task-id>/  a no-repo run of either
                                                     Linux: under ${XDG_CACHE_HOME:-~/.cache}/dobby/
  .lock                     held while the store is written or removed, shared while a follow-up copies it
  session.json              the run, its session id and what a follow-up inherits, mode 0600
  data/sessions/...         Codex: the run's session rollouts
  data/session_index.jsonl  Codex
  data/conversations/<id>.db  Gemini: the run's agy conversation (and its -wal or -journal, if it left one)
```

Only the `sessions/` tree and `session_index.jsonl` of a Codex run's private `CODEX_HOME`, or the one `conversations/<id>.db` of a Gemini run's private `HOME` (`.gemini/antigravity-cli`), move there; for Gemini `session.json` also holds the conversation's token total when the run ended and the task id of the run that started the conversation. Gemini stores have a directory of their own so that a Dobby server from before Gemini runs could be continued, which removes any `.sessions` record it cannot read, leaves them alone (it only logs that `.gemini-sessions` has no lock). No-repo stores are apart for the same reason: their `session.json` also lists the files the run could read. `auth.json`, `config.toml`, Codex's state databases, `agy`'s `brain/`, caches and config, and everything else stay in the runtime, which is removed as before: credentials and config are never kept. A store is created fresh (mode 0700), never adopted, never read through a symlink, and only copied, never changed, into each follow-up's own new `CODEX_HOME` or `HOME`. A session Dobby could not keep (over 512 MiB, or holding anything but directories and regular files) leaves the run a warning and keeps nothing.

## Stopping and recovery

Every stop Dobby controls leaves a final `stop_reason: cancelled` result saying why: an MCP cancellation or client disconnect, `cancel_run`, or the server stopping.

SIGTERM, SIGINT, SIGHUP and stdin EOF stop the server cleanly. It kills every worker's process group, gives runs about 1.5 seconds to unwind, writes the results they did not, removes their private runtimes, and exits; a watchdog finishes the job after about 3 seconds if that stalls. A placeholder `result.json` that no running server holds therefore means a server died without cleaning up, for example on SIGKILL.

On startup Dobby sweeps the runtime base in the background. A runtime whose lock is free belongs to a dead server: its worker group is killed only when a live member's command line names that run's runtime or run directory, the runtime is removed, and a placeholder result becomes a final `cancelled` result saying it was interrupted, but only in a directory shaped like the run's own `<repo>/.dobby/runs/<task-id>`, or for a no-repo run `.no-repo-runs/<task-id>` in that same cache directory, whatever `owner.json` claims. Runtimes locked by a live server are skipped. One without a lock file is never deleted, only reported once it is more than two minutes old. One with a lock but no `owner.json` may be a claim still in progress, so it is skipped without touching its lock until it is two minutes old, then removed as an orphan. A workspace put back for a Gemini follow-up is of that kind, and its follow-ups hold its lock, so only one that a dead server left is removed.

The same startup sweep removes kept sessions that have expired, and so does every run that keeps a session and every `continue_run`, so they go even on a server that never restarts. A store whose lock is held, being written or copied into a follow-up, is skipped. One without a lock file is never removed, only reported once it is more than two minutes old. One that never got a `session.json` is removed once it is two minutes old; one whose `session.json` this version cannot read (another version's, or a damaged one) is kept until 24 hours after the record was written. Stopping the server leaves kept sessions alone, so a server started later can continue them.

The startup sweep, after the runtime sweep, and every no-repo run when it ends remove [no-repo run records](#without-a-repository) older than 7 days since their last write, never one whose run still has its private runtime: it is live, or a dead server left it for the runtime sweep. A server from before no-repo runs leaves `.no-repo-runs` and `.no-repo-sessions` alone (it only logs that they have no lock), but if it sweeps a dead server's no-repo runtime first, that run's record keeps its placeholder.

## Safety

These apply to both providers.

- **No recursion.** Workers get `DOBBY_ACTIVE=1`, and Dobby refuses to run inside one.
- **MCP allowlist.** MCP servers run outside the worker's sandbox, so each role keeps only the servers it uses: `fetchaller` for `plan`, `research`, `brainstorm` and `build`; `fetchaller` and `ghidra` for `reverse_engineer`; none for `validate` and `review`. Every other configured server is turned off, and so is anything recognisable as Dobby, even under an allowed name.
- **No commits.** Commits are forbidden. A mutating run that moves or removes `HEAD` returns `status: error` with `stop_reason: sandbox_violation`.
- **Protected files.** Some files make git, Codex, Claude Code or Gemini CLI run code outside any sandbox the next time you use them: `.codex`, `.agents`, `.claude`, `.gemini` and `.mcp.json`, and the `.git` entry itself, in the repository and every writable root, plus `hooks`, `config`, `config.worktree` and `info/` in each one's git directory and common git directory. So are git's hooks directory and every other one that a `core.hooksPath` in any config file names (an include for another branch can bring it into effect), every template directory `init.templateDir` or `GIT_TEMPLATE_DIR` names (`git clone` runs its hooks at once), and every config file git reads or an `include.path` or `includeIf.<condition>.path` names (whether its condition holds now or not, and including one set through `GIT_CONFIG_COUNT` or `GIT_CONFIG_PARAMETERS`), wherever your repository, global or system config puts them inside a writable root; the `.git` entry of every other worktree of the repository inside one, with its hooks directories, a relative `core.hooksPath` resolved against that worktree; and, for any protected path that is or lies below a symlink, where it leads inside a writable root. For Codex, the writable roots include your own `[sandbox_workspace_write]` `writable_roots`, and git's hooks, template and config paths under `/tmp`, which Codex's `:workspace` makes writable, count too. Before and after every run Dobby fingerprints them by metadata alone (type, permissions, owner, inode, and for files size, mtime and ctime), listing directories only through descriptors that follow no link, and never reading a file. A change fails a mutating run without `danger=true` with `stop_reason: sandbox_violation` naming the paths. A `danger=true` run only warns, and so does a read-only run, whose sandbox lets the worker write none of them, so the change is almost surely yours. Who made the change cannot be told, so during a mutating run your own changes count too: Claude Code saving an approval to `.claude/settings.local.json`, or `git push -u`, `gh pr checkout` or `git config` writing `.git/config`. An extra root of `$HOME`, or for Codex a `writable_roots` entry of `$HOME` in your own config, makes `~/.claude`, which Claude Code writes in normal use, a protected path. Never compared: `.claude/worktrees`, `.claude/agent-memory`, `.claude/scheduled_tasks.lock`, `.DS_Store` and git's `info/refs`, which change in normal use, nor another worktree inside a writable root's `.dobby`, where [isolated builds](#isolated-builds) live (`.dobby/worktrees`), its `.git` and hooks included, so creating or removing one never fails a concurrent run; no worker without `danger=true` can write `.dobby`. An isolated build's own run still compares its worktree in full. Each tree is compared up to 10,000 entries; past that the run warns. Only the hook itself is protected, not what it runs: a hook that is a symlink to a file in the repository, or that runs repository code (husky's `npx lint-staged` reading `lint-staged.config.js`, a hook calling `./scripts/check.sh`), runs a worker's edit to that file at your next commit.
- **Read-only attribution.** A read-only worker's sandbox blocks its writes, so a change Dobby observes during the run is someone else's, such as you editing in another terminal: it is a warning. It is a sandbox violation only when the worker also reports changing that file.
- **Without a repository.** Only read-only tools run [without one](#without-a-repository). Dobby takes no snapshots and compares nothing there, so the sandbox alone keeps the named files as they were, and Dobby itself writes nothing in a named folder. Named paths holding or inside Dobby's cache directory are refused.
- **Dobby's cache directory.** It holds every run's private runtime, kept sessions and [no-repo run records](#without-a-repository), which Dobby reads back. A `build`, `validate` or `reverse_engineer` without `danger=true` is refused an extra root that holds or lies inside it, such as `~/Library/Caches`, before anything is created: name a narrower directory. Dobby does not check the repository itself or your own Codex `writable_roots`, so a repository of your home directory, or such a grant above the cache, leaves it writable.
- **Process groups.** Every worker runs in its own session. Stopping one sends SIGTERM to its process group, so a git child can release `index.lock`, then SIGKILL after a grace period; a group Dobby has killed, or whose worker it has reaped, is never signalled again. After the worker exits, a descendant still holding its output pipes gets a brief grace before the group is killed, so the run reports the real exit code instead of waiting out its timeout. A descendant that left the group (for example with `setsid`) is abandoned after a short drain, with a warning.
- **Dobby's own git.** Snapshots, `HEAD` lookups and diffs run `git --no-optional-locks -c core.fsmonitor=false -c core.hooksPath=/dev/null`, and `git show` runs with `--no-textconv`, so configuration a worker planted cannot run code outside the sandbox, and an interrupted snapshot never leaves `index.lock` behind. `git status` reads no `.gitattributes` from the worktree (git 2.40 or newer), so a worker cannot make it run a clean filter, and it never runs git inside a submodule, whose `.git` file a worker could redirect. An edit inside a submodule is reported as the submodule's path, found from file metadata, without a per-file diff. The snapshot helper is a separate Python process started in isolated mode outside the repository, so a module a worker wrote there (a `json.py`, say) is never imported. To find where your own git runs hooks and which config files it reads, Dobby runs `git rev-parse` and `git config --list` without the `core.hooksPath` override; neither runs a hook. It lists the repository's other worktrees with `git worktree list --porcelain -z`, which needs git 2.36 or newer; with an older git every run fails before launch. An isolated build runs `git worktree add -b` with the same options plus the empty tree as `GIT_ATTR_SOURCE`, so the checkout runs no filter, and `worktree.useRelativePaths=false` and `branch.autoSetupMerge=false` from a full commit id, so `.git/config` is never written; its start point reaches git only after `--end-of-options`. Removal is `git worktree remove --force` and `git update-ref -d` against the start commit; Dobby never runs `git branch -D` or `git worktree prune`. For a review with `base`, the caller's revision reaches git only after `--end-of-options` and peeled with `^{commit}`, and every later command gets hexadecimal commit ids alone; the listing and the diff run with `--no-ext-diff --no-textconv --ignore-submodules=dirty`, no worktree `.gitattributes`, `--literal-pathspecs` with every path after `--`, `core.quotePath` and the `a/` and `b/` prefixes forced, and bounded reads, from `/` in the isolated scope helper.
- **Log failures.** If a worker's output cannot be written to its log, for example on a full disk, Dobby keeps reading and mapping it so the worker is never blocked, and says so in `warnings`.
- **Config files.** Dobby reads each config it parses (your Codex `config.toml`, the repository's `.codex/config.toml`, `agy`'s MCP config and settings) only as a regular file of at most 1 MiB, so a FIFO or a huge file there cannot freeze or exhaust the server. A symlink to one of your own configs is followed, as a dotfiles setup needs; a symlink at the repository's `.codex` or `.codex/config.toml` never is, because a worker could plant one.
- **Snapshots.** Change detection hashes only regular files. A FIFO, socket or device in the repository is fingerprinted by its type and metadata without being opened, so a FIFO a worker left where a tracked file was cannot hang later snapshots.

## Codex workers

- **Private home.** Each run gets its own `CODEX_HOME` (`<runtime>/codex-home`), seeded from your `auth.json` and `config.toml` with paths rewritten, plus helper files the config references under `CODEX_HOME` or `CLAUDE_CONFIG_DIR`; the home itself and its `sessions/` are never copied. Saved project trust carries over. The server needs read access to those files. Codex runs in the repository with `approval_policy="never"`, `--json`, and the `apps` and `plugins` connectors off. A [no-repo run](#without-a-repository) runs in an empty directory of its runtime with `--skip-git-repo-check`; if the cache directory itself lies inside a git repository (a dotfiles repository of your home, say), Codex treats that as the project and may load its `AGENTS.md`.
- **Unreadable config.** If your `config.toml` or the repository's `.codex/config.toml` exists but Dobby cannot read it safely (a symlink in the repository, a FIFO, over 1 MiB) or parse it as UTF-8 TOML, the run fails before launch with `status: error` naming the file: Codex could start MCP servers from it that Dobby could not turn off. A repository whose `.codex` is a symlink to shared config therefore cannot run Codex workers until it is a real directory.
- **Sign-in check.** Before launch, `codex login status` runs against the private home, so credentials Dobby could not copy fail the run with an explanation instead of at the first model request. It is skipped with `CODEX_API_KEY`, and for a model provider that does not use Codex's sign-in: a built-in other than `openai`, or a custom provider without `requires_openai_auth = true`.
- **MCP servers.** Dobby turns servers off with a single `-c mcp_servers={...}` table that repeats each server's own `command` or `url`, so a name with a dot or a space works, and so does a server defined only in an untrusted repository's `.codex/config.toml`. It finds them in your `config.toml`, the repository's `.codex/config.toml`, and `codex mcp list --json`, which it runs before launch against the private home and which also sees `/etc/codex/config.toml`, a managed profile and a cloud-managed config. If that listing fails or prints something Dobby cannot read, the run fails before launch. The listing never starts a server, but for an enabled HTTP server Codex holds no credentials for, it fetches the server's OAuth metadata. Dobby passes the listing its own overrides, so that reaches only servers the role keeps and servers no file Dobby reads defines.
- **Sandbox.** Read-only tools run in `-s read-only`, which reads anywhere and writes nowhere, so they get no `--add-dir`. Mutating tools without `danger=true` run in a per-run permission profile, `dobby_<task id>`, that extends Codex's `:workspace` and keeps `.dobby`, `.claude`, `.gemini`, `.mcp.json`, `.codex`, `.git`, `.agents` and `.aws` read-only (on macOS in any letter case) in the repository and every writable root, for shell commands and `apply_patch` alike, along with other worktrees' `.git` entries and git's hooks directories, template directories and config files where a writable root, or the `/tmp` that `:workspace` makes writable, holds them (see [Protected files](#safety)). Codex also keeps read-only where any of these leads through a symlink. A run whose hooks or template directory is a whole writable root (`core.hooksPath = .`), or whose hooks, template or config path holds `*`, `?`, `[` or `]`, which a profile reads as a pattern, is refused before launch. Each extra root and the scratch directory are added with `--add-dir`. Your own `[sandbox_workspace_write]` grants carry over: `writable_roots` become extra `--add-dir` roots, `network_access` turns on the profile's network, and `exclude_slash_tmp` makes `/tmp` read-only. The repository's config never adds a grant, and neither does `/etc/codex/config.toml`. An administrator's `allowed_permission_profiles` requirement that does not allow the profile makes Codex fall back to another one, without those read-only entries. `validate` is workspace-write because validation writes caches and build output; its prompt forbids source edits.
- **Environment.** The worker keeps your environment, since Codex needs its credentials and its `shell_environment_policy` filters them from shell commands. `TMPDIR`, `UV_CACHE_DIR` and `XDG_CACHE_HOME` point into scratch.
- **Stalls.** Dobby sets `RUST_LOG` so Codex keeps writing its SSE trace to stderr during long reasoning, and kills a run that is silent past the [stall threshold](#stop-reasons).
- **Progress.** Events are mapped from codex-cli 0.171's `exec --json` shapes in `src/dobby_subagent_mcp/backends/codex/events.py`. Sandbox denials are read from the same stream: a declined command, a denial in a failed command's output, and a patch that failed to apply, named by its paths (the stream does not say why a patch failed). A patch Codex's own path check rejects, and a shell command it reports as sandbox-denied the moment it starts, leave no item in the stream, so they are not listed.
- **Multi-agent review.** The parent runs at `low` effort with `multi_agent_v2` enabled and spawns one task per selected custom reviewer with the exact custom role, a canonical assignment bound to the requested repo, task, files and context, and `fork_turns="none"`. Reviewers run at `reasoning_effort`, and spawned threads are capped at the number of selected lenses. Dobby pins the rest of the `[features.multi_agent_v2]` settings, so a table in your or the project's config cannot change them: the parent's collaboration tools are exactly `spawn_agent`, `list_agents`, `wait_agent` and `interrupt_agent`, called directly rather than from a code cell, with no `send_message`, no `followup_task` and no model override on spawn. codex-cli 0.174 can pick multi-agent v3 for a model from its catalog; Dobby does not verify v3 yet, so such a review fails and says to choose a model whose catalog entry uses v2. Codex persists the `message` tool argument as opaque provider ciphertext (a Fernet token in codex-cli 0.171), so Dobby requires every other spawn field to remain exact, provisionally accepts a single message value with the Fernet token structure, and binds it to a SHA-256 assignment identity attested by the independently correlated child terminal result. From the private session rollouts, which it forces Codex to keep and reads before deleting the runtime, Dobby verifies root v2 mode; each child's task, thread, role and v2 mode, correlated through its start record (an `item_completed` `SubAgentActivity` item, or the legacy `sub_agent_activity` event) and its spawn output; no child collaboration calls; no parent collaboration calls beyond spawning, listing, waiting for and interrupting reviewers, so a parent `send_message` or `followup_task` fails the lens it names (or the whole review, when it names no selected lens); one strict read-only terminal JSON result; and the identical completed payload the parent observed. `execution_evidence` is then `codex_session_rollouts`. If the parent times out after children delivered, their findings are salvaged from the rollouts.
- **Follow-ups.** [`continue_run`](#follow-ups) copies the continued run's kept session into the follow-up's new private `CODEX_HOME` and ends the command with `fork <session id> -`, after every option `codex exec` itself parses (`-C`, `--color`, `-s`, `--add-dir`), so the fork runs under the follow-up's own sandbox, permission profile and MCP overrides. Only a lowercase session UUID read from the continued run's own `thread.started` event is passed, because `fork` also resolves a thread name. A Gemini follow-up is the same flow with the conversation database copied into its private `HOME` and `--conversation <id>` added to the `agy` command; see [Follow-ups](#follow-ups).
- **Ghidra.** `reverse_engineer` mounts as writable roots the helper repository your own Codex `ghidra` server config names in `$CODEX_HOME/config.toml` (its `helper_dir`, or the directory of `bridge_mcp_ghidra.py`) and any live Ghidra socket directory. The repository's `.codex/config.toml` never adds a writable root, trusted project or not. When a mounted root holds `bridge_mcp_ghidra.py`, the prompt offers it as a fallback for missing dynamic Ghidra tools. A live socket also turns on the permission profile's network access, because connecting to a Unix socket is a network operation to Codex's sandbox and Codex has no narrower grant that works without its managed proxy.

## Gemini workers

- **Private runtime.** Each run gets its own `HOME`, so `agy` sees only configuration Dobby wrote for the run. Your keychain folder is linked in so `agy` stays signed in. Only the role's allowed MCP servers are copied from `~/.gemini/config/mcp_config.json`, and each one that starts a process gets your real `HOME` in its `env` unless you set one, so it finds its own configuration.
- **Sandbox.** `agy`'s terminal sandbox plus per-run permission rules; no auto-approval flag is ever passed. The repository is never `agy`'s working directory or an `--add-dir`, because `agy` starts MCP servers a workspace declares outside the sandbox even when the folder is untrusted, so repository instruction files are not loaded automatically and the prompt tells the worker to read them. Read-only tools cannot write the repository, and shell commands have no network. A review with `base` gets one rule more, reading its private `review-scope/` directory, and a denial of writes to it: the only part of the private runtime besides scratch a worker can reach. A [follow-up](#follow-ups) works in its conversation's first workspace and is denied writes to it. A [no-repo run](#without-a-repository) gets one read rule, and a write denial, for each named file and folder, and none for anything else of yours.
- **Temp and git.** Reads and writes in the system temp directories (the resolved `tempfile.gettempdir()`, `/private/tmp` and `/tmp`) are denied unless one holds a granted root; a [no-repo run](#without-a-repository) is refused a path there instead. Mutating runs cannot write the git directory, common git directory or `.git` entry of the repository, or of any writable root that is a git worktree, nor `.git` in any other writable root, where a planted `.git/config` would run in your next git command there, nor `.dobby/` in the repository or any writable root, so they cannot touch run artifacts. Nor can they write `.codex/`, `.agents/`, `.claude/`, `.gemini/` or `.mcp.json` there, whether or not they exist yet: a later Codex run would start MCP servers from a planted `.codex/config.toml`, and Claude Code or Gemini CLI would run a planted hook or MCP server, all outside any sandbox. The same goes for other worktrees' `.git` entries and git's hooks directories, template directories and config files inside a writable root, and, since `agy` resolves symlinks before it matches a rule, for where any protected path leads through a symlink inside one. `agy`'s file tools match permission rules case-sensitively while macOS volumes usually are not, so Gemini denies each protected path in every spelling below a writable root: each letter in either case, plus every other character APFS treats as ASCII text (`ſ` for `s`, the Kelvin sign for `k`, `ß` and `ẞ` for `ss`, the ligatures `ﬀ`, `ﬁ`, `ﬂ`, `ﬃ`, `ﬄ`, `ﬅ` and `ﬆ`, and the Greek question mark and varia for `;` and a backtick), in every mix. That is 488 rules per root, plus 72 for husky's `.husky/_`. A run that would need more than 4096 such rules is refused before launch: that allows at most eight writable roots side by side, a root nested inside another multiplies its rules by every spelling of the path between them, and every letter of a protected path deep inside a root doubles its rules, so a nested worktree at `.worktrees/feat` (147,456 spellings of `.worktrees/feat/.git`) or a hooks path such as `tools/release-hooks` refuses every Gemini mutating run in that repository. So is a run that would have to respell another non-ASCII character, or whose hooks directory is a whole writable root. `agy` reads a private copy of the output schema, never the one in the repository.
- **Environment.** Variables whose names look like credentials (containing `KEY`, `SECRET`, `TOKEN`, `PASSWORD`, `PASSWD`, `CREDENTIAL` or `COOKIE`, starting `AWS_`, `AZURE_`, `GCP_` or `GOOGLE_APPLICATION_CREDENTIALS`, plus `SSH_AUTH_SOCK` and `GPG_AGENT_INFO`) are not passed to `agy`, and neither is `VIRTUAL_ENV`. `TMPDIR` and the uv, npm, Go, cargo and XDG caches are per run in scratch and start empty.
- **Toolchains.** Builds may read your real uv Python installs, rustup toolchains and `~/.cargo/bin`, but never write a real cache. With no network, builds rely on an environment that is already synced (an installed `.venv`, `node_modules`, vendored crates). Only uv and git have been verified.
- **Limits.** `agy`'s web search needs no permission, even in read-only runs. Ghidra on this backend is untested. `danger` is not supported. A finished Gemini run can be [continued](#follow-ups) for 24 hours with `agy` 1.5.25 or newer, except a multi-lens review, a cancelled run, a `sandbox_violation`, an isolated build and a run Dobby stopped on a timeout. The live probe of resuming a conversation did not cover MCP servers or `agentMode` on a resumed conversation: Dobby writes both exactly as for a new run.
- **Denials.** `agy` can report success with an empty answer after denying a permission; Dobby returns that as `stop_reason: sandbox_violation`.
- **No stall detection.** `agy` is silent while a tool runs, so a Gemini run is bounded by its `timeout_seconds` alone.
- **Multi-lens review.** One `agy` subagent per lens, each defined in the private runtime with its assignment inlined and limited to reading files, running sandboxed commands and messaging the parent. Findings come only from each subagent's own transcript; there is no parent-observed copy to compare. `review_details` reports `orchestration_protocol: "agy_subagents"` and `execution_evidence: "agy_transcripts"`. The parent and the reviewers share one `reasoning_effort`, because `agy` takes one effort per session. Every `invoke_subagent` call and every announced subagent must name a selected lens, or every finding is discarded. A call may pass `Prompt`, `Role` and `TypeName`, plus a `Model` equal to the run's model (optionally with its effort suffix) or an empty `Workspace`; anything else, or starting a lens twice, fails that lens's integrity check. So does a parent `send_message` to a started lens's conversation; a parent message to any other recipient, including the `@children` broadcast, discards every finding. When Dobby stops a run at its timeout, a subagent directory whose identity never reached the stream is only a warning if its transcript shows no message and no forbidden tool, and there are no more such directories than lenses that never reported one.

## Development

```bash
uv sync
uv run pytest
uvx ruff check src tests scripts
uv run mcp dev src/dobby_subagent_mcp/server.py:app
uv run python -m dobby_subagent_mcp
```

The default suite covers the `0.164.0`+ multi-agent v2 child-session shape with synthetic rollouts and a sanitized real codex-cli 0.171.0 review capture (`tests/fixtures/codex-0.171-v2-review`), and the `codex exec --json` event shapes with a fixture built from codex-cli 0.171's `exec_events.rs`. The live suites last passed against `codex-cli 0.174.0` and `agy 1.5.24` (2026-12-04).

Tests marked `live` run against a real worker CLI and skip when it is missing. CI's `live-codex-flags` lane runs those not marked `live_auth` against the latest published `@openai/codex` with `DOBBY_REQUIRE_LIVE=1`, which turns their skips into failures, so upstream flag drift is caught. Tests marked `live_auth` need a signed-in CLI and run only locally:

```bash
DOBBY_RUN_LIVE_V2=1 uv run pytest -m live tests/test_live_codex_v2.py tests/test_live_codex_build.py
DOBBY_RUN_LIVE_GEMINI=1 uv run pytest -m live tests/test_live_gemini.py
```

Mutation testing is described in `docs/internals/testing.md`.

Release tags must exactly match `project.version`; for version `0.2.0`, tag `v0.2.0`. The publish workflow checks this before testing and building. A release is ready only after the full suite, both authenticated live suites, `uv build`, and an MCP initialize check of the installed wheel over stdio, which must advertise Dobby's version, all pass. The source distribution includes `AGENTS.md`, `CHANGELOG.md`, `docs/`, `scripts/` and `tests/`.
