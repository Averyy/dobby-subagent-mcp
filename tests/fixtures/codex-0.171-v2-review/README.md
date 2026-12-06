# codex-cli 0.171.0 multi-agent v2 review rollouts

A sanitized capture of a real, successful two-lens review (`correctness` and
`regression`) that Dobby ran through `codex-cli 0.171.0` on 2026-12-04. The
review covered one file, `src/dobby_subagent_mcp/_version.py`, and Dobby
reported `manifest_validated: true` and `coverage_complete: true`. The
session files are the private runtime's `sessions/` tree as Codex wrote it:
one root rollout and one rollout per child, with the original file names,
record order, record types and keys.

`expected_spawn_messages.json` holds the canonical spawn message for each
lens, taken from the orchestration prompt that Dobby rendered for the run.
These are the strings Dobby passes to `_review_rollout_evidence`.

`root-turn-completed.jsonl` is the `turn.completed` line the same run's
`codex exec --json` printed on stdout, copied unchanged from its
`stdout.log`. Its `usage` is the root thread's running total, equal to the
last `token_count` total in the root rollout, so it shows that the stream
and the rollout agree and that the stream leaves out the reviewers.

## What was changed

- The home directory was replaced with `/home/user` and the time zone with
  `Etc/UTC`. This covers `cwd`, workspace roots, `file://` URIs, and the
  repository and runtime paths in the canonical assignments.
- In `session_meta`, `creator_user_id`, `creator_account_id`, and the git
  commit and remote were replaced with placeholders, and
  `base_instructions.text` was omitted. Rate-limit `plan_type` was redacted.
- Records that the review evidence does not read
  (`_is_consumed_rollout_record` is false) keep their keys and short values.
  The `token_count` events among them keep their numbers unchanged: a run's
  `run_usage` sums the last `info.total_token_usage` in each rollout
  (`backends/codex/tokens.py`). Any string over 200 characters was
  replaced with `<omitted from fixture: N characters>`. That covers prompts,
  AGENTS.md text, skill lists, tool descriptions, command output with file
  contents, and encrypted reasoning.
- The records Dobby reads are unchanged apart from the path replacement:
  thread ids, call ids, spawn arguments, spawn outputs, `list_agents`
  snapshots, `agent_message` deliveries, child `task_complete` payloads, and
  each child's inbound `encrypted_content`.
- Each canonical assignment embeds the repository path, so its SHA-256
  digest was recomputed over the sanitized assignment JSON. The new digest
  replaced the old one everywhere it appeared, including the children's
  attested summaries. The spawn `message` values are the original provider
  ciphertext. They are opaque, so changing the paths and digests does not
  change them.

## What the capture shows

- `spawn_agent` calls have no `encrypted_function_args`. The `message`
  argument is a Fernet token: URL-safe base64 starting with `gAAAAAB`, about
  4 KB, and it decodes to version byte `0x80`. The only explicit marker is
  `"encrypted": true` on the `message` parameter of the `spawn_agent` schema
  in the root's `additional_tools` record. Each child receives the same
  token as an `encrypted_content` part of its inbound `NEW_TASK` message.
- Codex logs child start and finish as `event_msg` `item_completed` items of
  type `SubAgentActivity`, not as `sub_agent_activity` events, because the
  run uses paginated thread history. Dobby reads the `started` item as each
  child's start record and requires its `agent_thread_id` to name the child
  session; the spawn output still identifies the child.
- Each child result reaches the parent as a `FINAL_ANSWER` `agent_message`
  and in a completed `list_agents` snapshot. The correctness result appears
  in two snapshots, so the capture also covers duplicate deliveries of the
  same result.
- Every rollout logs `event_msg` `token_count` events whose
  `info.total_token_usage` is that thread's running total, so each file's
  last one counts its session once: 135243, 104879 and 60267 input tokens
  for the root and the two reviewers. The root's matches its `turn.completed`.

The fixture is static on purpose. Tests in
`tests/test_codex_v2_compatibility.py` run it through the production
evidence path, tamper with copies of it, and check that the synthetic
rollout writer still models every field the parser reads from it.
`tests/test_run_usage.py` counts its tokens.
