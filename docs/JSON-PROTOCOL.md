# Driving Keel Code from another program

For GUIs and parent tools. `keel --acp` speaks the Agent Client Protocol (JSON-RPC 2.0
over stdio) and is what Keel Desktop uses. `keel run --json` prints one JSON event per
line and is described here.

## Resuming a conversation

`keel run --resume session.jsonl "continue"` loads the complete saved conversation
before mounting runtime plugins or calling the model. Missing, empty, malformed,
or oversized session logs fail explicitly; Keel does not silently start fresh or
use a truncated prefix. In `--json` mode, this returns a `done` event with
`status: "error"` and exits unsuccessfully. The source log is left unchanged.
Use a valid log, or omit `--resume` to deliberately start a new conversation.

## JSON approval requests (for GUIs and parent tools)

One-shot `keel run --json` advertises `approval_protocol: "stdio-line-v1"` in a
`capabilities` event. A `tool_call` event is progress, not a permission request.
When the active policy actually needs a decision, Keel emits and flushes:

```json
{"type":"approval_request","protocol":"stdio-line-v1","id":"approval-123-1","tool_call_id":"call-1","tool":"shell","arguments":{"command":"cargo test"},"choices":["allow","deny","always"]}
```

The parent responds with one line on stdin: `allow`, `deny`, or `always` (existing
`y`, `n`, and `a` responses remain supported). Exchanges are serialized; the
command waits for the decision. EOF or a failed request write denies the call.
Reads, policy-authorized calls, read-only rejections, and previously authorized
calls do not emit an approval request. Parents should scope every response to
its current subprocess/run and never infer a request from ordinary tool progress.

## JSON `file_edit` events (Diff / `--shadow`)

When `write_file`, `edit_file`, or `patch_file` successfully apply — including
under `--shadow` (in-memory VFS overlay) — `--json` emits a dedicated event with
a repo-relative path and unified diff. Parents (e.g. Keel Desktop Diff) must not
invent Diff rows from `tool_call` alone; wait for this event:

```json
{"type":"file_edit","path":"src/main.rs","diff":"--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n","tool_call_id":"call-1"}
```

`tool_call_id` is included when available. Failed or denied edits do not emit
`file_edit`. There is no parallel `patch` event type.
