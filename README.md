<p align="center">
  <a href="https://www.dobbys.dev">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/Averyy/dobby-subagent-mcp/main/docs/images/dobby.jpg">
      <img src="https://raw.githubusercontent.com/Averyy/dobby-subagent-mcp/main/docs/images/dobby.webp" width="100%" alt="Dobby, an elderly house-elf in patched rags, waves from behind a red steel window. Beside him a note says: Your agent's agent.">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/dobby-subagent-mcp/"><img src="https://img.shields.io/pypi/v/dobby-subagent-mcp?color=brightgreen&label=PyPI" alt="Latest version on PyPI"></a>
  <a href="https://github.com/Averyy/dobby-subagent-mcp/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Averyy/dobby-subagent-mcp/ci.yml?branch=main&label=tests" alt="Test status"></a>
  <a href="https://github.com/Averyy/dobby-subagent-mcp/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-brightgreen" alt="MIT license"></a>
</p>

# Dobby Subagent MCP

**[www.dobbys.dev](https://www.dobbys.dev)**: meet Dobby, your agent's agent.

A local stdio MCP server that hands one task to a worker CLI and returns a structured result. Detailed behaviour is in [docs/reference.md](https://github.com/Averyy/dobby-subagent-mcp/blob/main/docs/reference.md).

| Provider | Worker | Platforms |
| --- | --- | --- |
| `codex` | OpenAI models through `codex exec` | macOS, Linux |
| `gemini` | Google models through the Antigravity CLI (`agy`) | macOS |
| `deepseek` | DeepSeek's Flash model through `codex exec`, paid per token from a prepaid balance | macOS, Linux |
| `claude` | Claude models through Claude Code (`claude -p`) | macOS, Linux |

Any MCP client can use any of them: Claude Code can start Codex workers, and [Codex can start Claude workers](#from-codex).

## Tools

<p align="center">
  <a href="https://www.dobbys.dev"><img src="https://raw.githubusercontent.com/Averyy/dobby-subagent-mcp/main/docs/images/tools.webp" width="100%" alt="Seven small scenes of Dobby at work: plan, research, brainstorm, build, validate, review and reverse engineer"></a>
</p>

| Tool | What it does |
| --- | --- |
| `plan` | Propose a scoped plan. |
| `research` | Investigate code and docs, and report findings with evidence. |
| `brainstorm` | Evaluate an idea and scope an MVP. |
| `build` | Implement a change, verify it and report diffs. |
| `validate` | Run the repository's build, test or lint commands. |
| `review` | Review with one lens, or one subagent per lens. |
| `reverse_engineer` | Investigate binaries, with Ghidra if configured. |
| `list_models` | List each provider's models, reasoning efforts and remaining usage or balance. |
| `start_run` | Start any worker tool in the background and return a `task_id`. |
| `wait_run` | Block until a background run, or the first of several, finishes. |
| `get_run` | Return a run's status or final result without blocking. |
| `list_runs` | List recent runs, to recover task ids. |
| `cancel_run` | Stop a background run this server started. |
| `continue_run` | Continue a finished run with a follow-up prompt in its own worker session, in the background. |

## Requirements

- Python 3.12+ and `uv`.
- git 2.36 or newer, and a git worktree as the target. The read-only tools can also work [without a repository](#without-a-repository).
- For each provider you use:
  - **Codex:** `codex-cli` 0.170.0 or newer, signed in with file-based credentials (the default) or `CODEX_API_KEY`. Keyring and in-memory credentials are refused.
  - **Gemini:** macOS and `agy` 1.5.24 or newer, signed in; [follow-ups](#follow-ups) need 1.5.25.
  - **DeepSeek:** `codex-cli` 0.179.0 or newer, and `DEEPSEEK_API_KEY` set in the environment Dobby starts in (see [DeepSeek setup](#deepseek-setup)). No ChatGPT sign-in is needed.
  - **Claude:** Claude Code 2.1.341 or newer, signed in (`claude auth login`), or `CLAUDE_CODE_OAUTH_TOKEN` or `ANTHROPIC_API_KEY` set in the environment Dobby starts in. On Linux its sandbox needs `bubblewrap` and `socat`; where the sandbox cannot start, the run fails.

Codex loads a project's own `.codex` config only for trusted projects. To enable it, run `codex exec --trust` in the repository once: it saves the trust, then stops because it has no prompt. Dobby warns when project config was skipped and never grants trust.

### DeepSeek setup

1. Create a key at [platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys) and add credit at [platform.deepseek.com/top_up](https://platform.deepseek.com/top_up). DeepSeek is prepaid.
2. Export `DEEPSEEK_API_KEY` where your MCP client starts Dobby, then restart the client. On zsh put it in `~/.zshrc`, not `~/.zshenv`: zsh reads `~/.zshenv` in every shell, so a worker's shell commands would see it. A desktop app that does not read your shell startup files needs the variable in the MCP server's own `env` setting. Codex passes an MCP server only the variables it is told to: when Codex is your MCP client, add `env_vars = ["DEEPSEEK_API_KEY"]` under `[mcp_servers.dobby]` in its `config.toml`.
3. Call `list_models`. `deepseek` shows its balance, or an error if the key is missing or rejected.

Dobby points `codex exec` at DeepSeek for each run and changes nothing in your Codex config.

Optional: [fetchaller-mcp](https://github.com/Averyy/fetchaller-mcp) gives workers web access, and [ghidra-mcp](https://github.com/bethington/ghidra-mcp) gives `reverse_engineer` Ghidra. Dobby reads them from each provider's own MCP config.

## Install

```bash
uv tool install dobby-subagent-mcp
```

or run it without installing, with `uvx dobby-subagent-mcp`. Register it with your MCP client under the key `dobby`:

```json
{
  "mcpServers": {
    "dobby": { "command": "dobby-subagent-mcp" }
  }
}
```

From a checkout, use `"command": "uv"` with `"args": ["--project", "/ABSOLUTE/PATH/TO/dobby-subagent-mcp", "run", "dobby-subagent-mcp"]`. Remove any registration of the pre-0.2.0 server first: it does not honour the recursion guard.

### From Codex

Codex reads MCP servers from `~/.codex/config.toml`:

```toml
[mcp_servers.dobby]
command = "dobby-subagent-mcp"
tool_timeout_sec = 100000

[mcp_servers.dobby.tools.start_run]
approval_mode = "approve"

[mcp_servers.dobby.tools.wait_run]
approval_mode = "approve"
```

- **`tool_timeout_sec`:** Codex gives up on a tool call after 300 seconds unless you raise this, and many runs take longer.
- **`approval_mode`:** Codex asks before each call to a tool you have not approved. Add a table for every tool you want it to use without asking, or approve them all with `default_tools_approval_mode = "approve"` under `[mcp_servers.dobby]`. Include `wait_run`: without it Codex can only poll, and a background run is cancelled when the Codex session that started it ends.
- **`env_vars`:** Codex passes Dobby only the variables you name. Add `env_vars = ["DEEPSEEK_API_KEY"]` under `[mcp_servers.dobby]` for DeepSeek, or the Claude sign-in variable if you use one. A normal Claude Code sign-in needs nothing here.
- **Tools missing from the first turn:** Codex does not wait for a server that starts slowly. Dobby reads each provider's model list first, which normally takes about 3 seconds and is soon enough. On a busy machine it can take longer, and a `codex exec` run then goes without Dobby. Setting `required = true` and `startup_timeout_sec = 60` under `[mcp_servers.dobby]` makes Codex wait, but it then refuses to start if Dobby cannot.

### CLAUDE.md snippet

The server's instructions already explain how to call it. This only tells your agent when to, and works in Codex's `AGENTS.md` too:

```markdown
## Delegating work to Dobby (dobby MCP)

- Offload build/test, review, research, planning and implementation to the `dobby` tools, one concrete task per call, called directly (not from inside a subagent).
- Keep the default timeouts; use `timeout_seconds=1200` for multi-agent review.
- For long work use `start_run`, then `wait_run`. Follow up on a finished run with `continue_run` within 24 hours, then `wait_run`.
- For a second opinion, `start_run` the same `plan`, `research`, `brainstorm` or `review` task on each provider you want (`codex`, `gemini`, `deepseek`, `claude`), each with its own model, then `wait_run(task_ids=[...])` until `pending_task_ids` is empty, and compare. It spends each provider's usage; Gemini needs macOS.
```

### Environment variables

| Variable | Effect |
| --- | --- |
| `CODEX_BINARY`, `AGY_BINARY`, `CLAUDE_BINARY` | Worker CLI to run (`codex` runs DeepSeek too). Otherwise the one on `PATH`, then `/opt/homebrew/bin/codex`, `~/.local/bin/agy` or `~/.local/bin/claude`. |
| `CODEX_HOME` | The Codex home runs are seeded from (default `~/.codex`). |
| `CLAUDE_CONFIG_DIR` | Your Claude Code config directory (default `~/.claude`). `claude` runs use its sign-in and MCP servers, and helper files a Codex config references are copied from it. |
| `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY` | Claude credentials, used only when Claude Code has no stored sign-in. |
| `CODEX_API_KEY` | Codex credentials without an `auth.json`. |
| `DEEPSEEK_API_KEY` | Your DeepSeek key. Required for `deepseek`. |
| `XDG_CACHE_HOME` | Linux: private data is under `$XDG_CACHE_HOME/dobby` (default `~/.cache/dobby`). |
| `RUST_LOG` | Codex log filter. Dobby sets one when it is unset. |
| `DOBBY_ACTIVE`, `DOBBY_RUN_ID` | Set in every worker. Dobby refuses to run where `DOBBY_ACTIVE` is set. |

## Calling the tools

Every tool except `list_models` needs `repo_root`: the absolute path of the git worktree's top level (a subdirectory is rejected), or `"no-repo"`. Dobby never guesses it.

Worker tools and `start_run` take:

| Param | |
| --- | --- |
| `prompt` | Required. One task with a concrete outcome. |
| `provider`, `model` | Required. |
| `reasoning_effort` | A level the model lists. |
| `files` | Files to start from. |
| `important_context` | Background, delivered verbatim. |
| `timeout_seconds` | Run budget. |
| `extra_roots` | Extra directories: readable by read-only tools, writable by mutating ones. |
| `agents` | `review` only: the lenses. |
| `base` | `review` only: review what changed since this git revision. |
| `isolation`, `start_point` | `build` only: work in a separate git worktree. |
| `danger` | `build` and `reverse_engineer` on `codex` and `deepseek` only: no sandbox. |
| `allow_premium` | Run the premium model even when usage is under 10%. |

Unknown argument names are rejected.

### Which provider

Every provider works from every client, its own brand included. Your client's built-in subagents are usually simpler for its own brand. Dobby is worth it there for the sandbox (a `plan` or `review` cannot change your repository), a build in a separate worktree, or a result to compare with another provider's.

### Models and effort

`provider` and `model` are required and have no default. `reasoning_effort` is optional and defaults to `high` for `review`, as OpenAI recommends for reviewer agents, and `medium` for every other tool. For `deepseek` it defaults to `high` for every tool, since DeepSeek has no `medium`.

`list_models` reads the catalogs live from each CLI, and DeepSeek's from its API, and offers only the newest models, so most new models need no Dobby update:

- **Codex:** Sol for everyday work, Terra for visual understanding and computer use, Luna (cheapest) for routine edits, Astra for the hardest. Codex lists a new model only to a CLI new enough to run it, so keep `codex-cli` up to date; `update_hint` says when yours looks too old.
- **Gemini:** Hydrogen (fastest, cheapest) for routine work, Neon for complex multi-file work, Carbon (slowest) for audits and deep research.
- **DeepSeek:** `deepseek-flash` only, a low-cost model for everyday coding and research. DeepSeek points that name at its newest Flash release by itself, so Dobby follows it without an update. Other DeepSeek models, such as `deepseek-v4-pro`, are refused before a run starts. Flash has no built-in web search; use the fetchaller MCP server for web research. It can miss things and still report a full answer, so check its findings on anything important.
- **Claude:** Opus for everyday and complex work, Sonnet for simpler tasks, Haiku (fastest) for quick answers and routine edits, Fable for the hardest.

Astra, Carbon and Fable are their providers' premium models, marked `premium` in `list_models`: they spend usage fastest, and none is suggested while another model is offered. Higher effort is slower and uses more quota.

### Usage limits

DeepSeek has no usage windows; see [DeepSeek balance and cost](#deepseek-balance-and-cost) below. For Codex, Gemini and Claude, `list_models` reports what is left of the 5-hour and weekly windows. Readings are cached for a minute. A provider whose limit is used up is refused before any worker starts. While any window has under 10% left, the premium model is refused unless the call sets `allow_premium`, and the error names the cheaper models; any other model runs with a warning. A `continue_run` follow-up keeps its run's model and is never refused for it. A sign-in by API key, or to Claude by `CLAUDE_CODE_OAUTH_TOKEN`, reports no limits, so Dobby cannot refuse a run at one. Claude can also have a weekly window for Fable alone, which limits only Fable runs. At Claude's limit a run is refused even if your account has extra usage turned on, because continuing would be billed.

Each result's `run_usage` gives the percentage points of each window the run took and its token counts. It is usage, not money, except for DeepSeek. Subscriptions report whole percents, so short runs often show 0. The reading after a run is waited for at most 10 seconds, and other use of the account in that time counts too.

### DeepSeek balance and cost

`list_models` shows the prepaid balance in `usage.balance`, such as `20.00 USD`, read within the last minute. Dobby refuses a `deepseek` run only when DeepSeek says the balance is not available; top up at [platform.deepseek.com/top_up](https://platform.deepseek.com/top_up).

A `deepseek` result has `run_usage.windows` null, a `note` saying why, and `run_usage.cost_usd`: an estimate from the run's tokens at DeepSeek's list prices when the run ended. Per 1M tokens off-peak: cached input $0.003, other input $0.15, output $0.60. Prices double at peak, 01:00-04:00 and 06:00-10:00 UTC Monday to Friday. Chinese public holidays are billed off-peak, which Dobby does not know, so it can overestimate then. The balance updates late, so it is not used to price a run. Nine small runs measured on 2026-12-21 took 18 to 75 seconds and about half a cent each.

### Defaults

An explicit `timeout_seconds` must be at least 300s.

| Tool | Timeout | Sandbox |
| --- | --- | --- |
| `plan` | 600s | read-only |
| `research` | 1200s | read-only |
| `brainstorm` | 600s | read-only |
| `review` | 600s direct, 1200s multi-agent | read-only |
| `validate` | 600s | workspace-write |
| `build` | 1200s | workspace-write |
| `reverse_engineer` | 1800s | workspace-write |

### Without a repository

`repo_root="no-repo"` runs `plan`, `research`, `brainstorm` or `review` on files that are in no git repository, such as a folder of notes.

- Name inputs by absolute path in `files` and `extra_roots`.
- Gemini reads only the named paths, and refuses ones in system temp or containing parentheses. Codex and DeepSeek can read whatever the read-only sandbox can. Claude's file tools read only the named paths, but its shell can read most of what you can.
- Nothing is written to the named folders.
- Records are kept privately for 7 days. Pass `"no-repo"` to look a run up or continue it. All your no-repo runs share one list.

Any other folder that is not a git repository is refused. To change files there, work in a scratch git copy, or `git init` it if you want it to be a repository.

### Isolated builds

`build` with `isolation="worktree"` works on a new branch `dobby/<task-id>` in `<repo_root>/.dobby/worktrees/<task-id>`, starting at `start_point` (default `HEAD`). Your checkout is not writable to it. Needs git 2.40+.

- The worktree holds committed files only, not `.venv` or `node_modules`.
- Dobby never commits. The result's `next_steps` gives the commands: commit in the worktree, merge the branch, `git worktree remove --force`, then `git update-ref -d refs/heads/dobby/<task-id>`.
- An unchanged worktree is removed. A cancelled or failed one is kept.
- With `claude`, a checkout inside `/tmp/claude` or `/tmp/claude-<uid>` is refused. Claude Code keeps its scratch folders there and always lets a worker's shell write to them.

### Review

Lenses: `generalist` (default), `security`, `performance`, `architecture`, `correctness`, `ux`, `regression`. Zero or one runs directly. Two or more run one subagent each, normally with `timeout_seconds=1200`; Dobby builds the findings from each subagent's own session records. `deepseek` and `claude` take one lens at most: for more, run one review per lens, or use `codex` or `gemini`.

With `base` (`origin/main`, a branch, a commit, or `HEAD` for uncommitted changes) the review covers what changed since it, including untracked files. Dobby never fetches. A change of more than 1000 files fails the run; narrow it with `files`. The diff holds at most 128 KiB, 32 KiB per file, and the reviewer reads what it leaves out directly.

### Background runs

`start_run` takes a worker tool's params plus `tool`, and returns a `task_id` at once. An omitted `timeout_seconds` is the tool's default; multi-agent review automatically uses 1200 seconds.

- `wait_run(repo_root, task_id | task_ids, timeout_seconds)` blocks until a run finishes. With several, re-call it with the returned `pending_task_ids` until empty. Its `timeout_seconds` is default 540s / 9 min, clamped to `[1, 100_000]`. Keep it under your client's tool-call limit: Codex CLI's is 300 seconds unless `tool_timeout_sec` is raised, Claude Code's is about 28 hours, so the wait is capped at 100_000s.
- `get_run` and `list_runs` check without blocking. `cancel_run` stops a run.
- A wait that times out or is cancelled does not stop the run. A server restart loses running work, not finished results.

### Second opinion from another provider

1. Call `list_models` and pick a model from each provider's catalog.
2. `start_run` the same `plan`, `research`, `brainstorm` or `review` task once per provider you want, such as `codex` and `gemini`.
3. `wait_run(task_ids=[...])` with all their task ids until `pending_task_ids` is empty.
4. Check each `status` and `completeness` (for multi-agent review, `manifest_validated` and `coverage_complete`), then compare. A point only one raised needs verifying.

It spends each provider's usage, and Gemini needs macOS. Do not do this with `build`, `validate` or `reverse_engineer`: two runs in one worktree report each other's edits.

### Follow-ups

`continue_run(repo_root, task_id, prompt)` starts a background follow-up in a finished run's worker session (`codex exec fork` for Codex and DeepSeek, `agy --conversation`, or `claude --resume --fork-session`). It keeps the run's tool, provider, model, extra roots and lens, applies the sandbox afresh, and reports only its own changes and tokens.

A run can be continued for 24 hours after the run ends (`continuable_until`), any number of times. It cannot be continued if it is still running, was cancelled, was a multi-agent review, `danger` or isolated build, ended in `sandbox_violation`, or was a Gemini run that timed out. Gemini follow-ups need `agy` 1.5.25 or newer.

## Results

Worker tools return: `task_id`, `tool`, `status` (`success` or `error`), `summary`, `completeness` (`full`, `partial` or `blocked`), `important_facts`, `next_steps`, `files_changed`, `file_diffs`, `artifact_paths`, `sandbox_violations`, `repo_root`, `exit_code`, `duration_ms`, `warnings`, `raw_output_available`, `provider`, `model`, `reasoning_effort`, `result_state`, `stop_reason`, `run_usage`, `review_details`, `reverse_engineer_details`, `isolation` and `parent_task_id`.

`stop_reason` is `end_turn`, `refusal`, `cancelled`, `timeout`, `stall` (a Codex or DeepSeek worker went silent), `sandbox_violation` or `error`.

Run files are in `<repo_root>/.dobby/runs/<task-id>/`, including `result.json` and the worker's logs. They are unredacted, and removed 30 days after the run by a later run in the same repository. A process the worker leaves in the background, such as a development server, is stopped when its run ends and named in `warnings`. Progress is also sent as MCP `notifications/progress` when the call carries a `progressToken`.

## Safety

- Read-only tools cannot write. Workspace-write tools can write the repository and extra roots, but not git metadata, `.dobby/`, `.codex/`, `.agents/`, `.claude/`, `.gemini/` or `.mcp.json`. `danger=true` removes the sandbox.
- No tool commits. A mutating run that moves `HEAD` fails.
- A change to git config, git hooks or agent config during a mutating run fails it, including your own edits made meanwhile. With `danger=true` it only warns.
- Workers get only these MCP servers: fetchaller for `plan`, `research`, `brainstorm` and `build`; fetchaller and ghidra for `reverse_engineer`; none for `validate` and `review`.
- Each Codex, DeepSeek or Gemini run uses a private copy of the CLI's home, removed afterwards. A Claude run uses your own Claude Code sign-in, but none of your settings, hooks, plugins, skills or `CLAUDE.md` files, and removes its session files from your Claude folder afterwards. Sessions kept for follow-ups hold no credentials. A DeepSeek run never receives your ChatGPT sign-in, and its shell commands do not see `DEEPSEEK_API_KEY`.
- A hook that runs repository code (for example `lint-staged`) will run a worker's edits at your next commit.
- Gemini and Claude workers have no shell network and no stall detection. `agy`'s web search needs no permission. Claude uses its own web search only for a tool that would get fetchaller, when that is not configured, and cannot edit files such as `.npmrc`, `.husky/` or `.vscode/`.

## Development

```bash
uv sync
uv run pytest
uvx ruff check src tests scripts
```

Tests marked `live` need a real CLI. Those marked `live_auth` need a signed-in one:

```bash
DOBBY_RUN_LIVE_V2=1 uv run pytest -n 0 -m live tests/test_live_codex_v2.py tests/test_live_codex_build.py
DOBBY_RUN_LIVE_GEMINI=1 uv run pytest -n 0 -m live tests/test_live_gemini.py
DOBBY_RUN_LIVE_DEEPSEEK=1 uv run pytest -n 0 -m live tests/test_live_deepseek.py
DOBBY_RUN_LIVE_CLAUDE=1 uv run pytest -n 0 -m live tests/test_live_claude.py
```

Release and testing notes are in [docs/internals](https://github.com/Averyy/dobby-subagent-mcp/tree/main/docs/internals). Release tags must match `project.version` (`v0.2.0` for 0.2.0).
