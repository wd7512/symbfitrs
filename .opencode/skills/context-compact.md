---
name: Context Compact
description: Compact this session's context on request and verify the summary landed
---
Compact session `$OPENCODE_SESSION_ID`; confirm first unless the user asked or `context-check` said `compact now`.
1. Measure first with the `context-check` skill, and save anything exact to a file — compaction is lossy.
2. `opencode api post /api/session/$OPENCODE_SESSION_ID/compact --data '{}'` returns immediately and runs at the next step boundary.
3. Verify with `opencode api get /api/session/$OPENCODE_SESSION_ID/message/<returned id>` until `status` is `completed` (or `failed`).
4. Re-run `context-check`; report before/after tokens, summary length, and that ~15k recent tokens are kept by default.
