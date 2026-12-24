# Dobby repository guidance

Dobby (`dobby-subagent-mcp`) is a stdio MCP server that hands scoped tasks to the Codex CLI, the Antigravity CLI (`agy`, the `gemini` provider), DeepSeek's API (the `deepseek` provider, run through the Codex CLI) or Claude Code (`claude -p`, the `claude` provider). Any MCP client can call any of them. Source is in `src/dobby_subagent_mcp/` (`server.py` tools, `runner.py` run lifecycle, `backends/codex/`, `backends/gemini/`, `backends/claude/`, `claude_cli.py`, `deepseek.py`), tests in `tests/`.

## Working on this repository

- Use `uv` for dependency management and run Python commands through `uv run`.
- Preserve unrelated worktree changes. The repository may intentionally be dirty while Dobby reviews it.
- Run the focused tests for changed code, then `uv run pytest` before handing off a runtime change. Lint with `uvx ruff check src tests scripts`.
- Keep `README.md`, `docs/reference.md`, `llms.txt`, MCP tool and parameter descriptions, schemas, prompts, and tests synchronized when changing a public request or response contract. `llms.txt` is for callers: what to pass and what comes back, not internals.
- The default environment is Python 3.12; check process-handling changes on the newest 3.13 and 3.14 too, since there is no GitHub CI to do it.

## Read before changing

Most of these rules come from a real failure or a security review. Read the file for the area you touch.

| Changing | Read |
| --- | --- |
| Usage limits, `run_usage`, token counting | `docs/internals/usage.md` |
| Git commands, protected paths, reading config or files a worker can write | `docs/internals/git-and-sandbox.md` |
| Run lifecycle, private runtimes, `continue_run`, worktree builds, review scope, no-repo | `docs/internals/runs-and-sessions.md` |
| Multi-lens review evidence | `docs/internals/review-evidence.md` |
| `backends/codex/` | `docs/internals/codex.md` |
| `backends/gemini/` | `docs/internals/gemini.md` |
| `backends/claude/`, `claude_cli.py`, Claude's catalog or usage reading | `docs/internals/claude-code.md` |
| `deepseek.py`, `backends/codex/deepseek_worker.py`, DeepSeek's catalog, balance, cost or Codex settings | `docs/internals/deepseek.md` |
| Tests and fixtures | `docs/internals/testing.md` |
| Dependencies, MCP SDK use, releasing | `docs/internals/release.md` |

## Invariants

- Never start Python, or an MCP server a worker keeps, with the target repository as its working directory or on `sys.path`: the repository's own files would run outside any sandbox.
- Every git command Dobby runs goes through `git_commands.git_argv` (the one exception is in `git-and-sandbox.md`).
- Never `read_text` a file a worker could have written or replaced; use the bounded, link-safe readers. Config a worker can write never widens a sandbox.
- Never make the target repository `agy`'s working directory or `--add-dir`, never pass `--dangerously-skip-permissions`, and keep `"agentMode": ""` in every run's settings.
- Never start a Claude worker with `--safe-mode`, which drops its MCP servers without a word, and give every path it must not write as both a sandbox and a permission rule: its sandbox covers shell commands only.
- Never launch a worker with MCP servers Dobby could not list and turn off.
- Never send Codex's `account/rateLimitResetCredit/consume`: it spends the user's limit resets.
- A handler on the event loop calls `runner.prepare_async`; a new refusal goes in `check_request`, before anything is created. The usage-limit refusals (a used-up limit, a premium model under low usage) are the exception: `UsageService.check`, called from `server._launchable`, also before anything is created.
- The private runtime base stays outside system temp, runtimes are never adopted, and cleanup never follows the keychain link.
- A new field in a kept session record never reaches `.sessions`: older servers delete records they cannot read.

## Tests

Keep the suite small and under a minute: one test per caller-visible behaviour, plus the invariants above. Read `docs/internals/testing.md` before adding one.

## Calling the Dobby MCP tools

The server's own instructions and tool descriptions are the reference. The points that matter most here:

- Call the `dobby` tools directly, never from inside another subagent, with one concrete outcome per call and the default timeouts.
- Every worker call names `provider` and `model` (`list_models` has the options), and `repo_root` is the top level of the git worktree. Only for read-only work on files outside any repository, pass `repo_root="no-repo"`.
- Long work: `start_run`, wait for its `task_id`, then `wait_run` or `get_run`; stop it with `cancel_run`.
- Pass `isolation="worktree"` to `build` to work on a branch in `.dobby/worktrees/<task id>`.
- For a second opinion, `start_run` the same plan, research, brainstorm or review task once per provider, each with a model from its own catalog, then `wait_run(task_ids=[...])` until `pending_task_ids` is empty and compare. It spends each provider's usage, Gemini needs macOS, and two mutating runs must never share a worktree.
- Follow up on a finished run with `continue_run` within 24 hours (`continuable_until`): it uses `codex exec fork` (Codex and DeepSeek), `agy --conversation` (needs `agy` 1.5.25 or newer), or `claude --resume --fork-session`.

## Release verification

- Run `uv run pytest`, the authenticated live suites for a new CLI baseline, and `uv build`, then check over stdio that the wheel advertises its own version. Steps in `docs/internals/release.md`.
- Tag releases exactly as `v<project.version>`, and only after the local release checks in `docs/internals/release.md` pass: the tag publishes to PyPI without running a test. There is no GitHub CI, to save Actions usage; never add it back.
