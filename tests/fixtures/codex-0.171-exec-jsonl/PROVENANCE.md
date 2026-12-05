# codex-cli 0.171.0 `exec --json` event shapes

`events.jsonl` is hand-built, one line per event shape, from the serde
definitions in `codex-rs/exec/src/exec_events.rs` at tag `rust-v0.171.0`
(`ThreadEvent` is tagged by `type`; `ThreadItem` flattens a `type`-tagged,
snake_case `ThreadItemDetails` beside its `id`) and the emission rules in
`codex-rs/exec/src/event_processor_with_jsonl_output.rs`:

- there is no `item.failed` event; failure is an item's `status`;
- command items carry `status` `in_progress` / `completed` / `failed` /
  `declined` (a rejected command, `ToolEventFailure::Rejected` in
  `codex-rs/core/src/tools/events.rs`);
- a sandbox denial is reported as a `failed` command whose
  `aggregated_output` holds the denial (`SandboxErr::Denied` maps to
  `ToolEventFailure::Output`);
- `file_change` items carry `changes[{path, kind}]` and `status` (`declined`
  patches are reported as `failed`), with no diff text;
- `mcp_tool_call` items carry `server`, `tool`, `arguments`, `result`,
  `error` and `status`;
- the to-do list starts with `item.started`, changes with `item.updated` and
  ends with `item.completed`, each carrying `items[{text, completed}]`;
- `web_search` serializes its own `id` after the item's, so the line carries
  `id` twice and the second wins when parsed.

It was not captured from a live run.
