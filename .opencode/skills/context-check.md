---
name: Context Check
description: Measure this session's live context usage against the model limit and say whether to compact
---
Measure context for session `$OPENCODE_SESSION_ID`; never guess.
1. `opencode api get /api/session/$OPENCODE_SESSION_ID/context` lists live messages; take the last `type: "assistant"` entry.
2. Used = its `tokens.input + tokens.cache.read`; limit = `limit.context` for its `model.id` in `opencode api get /api/model`.
3. Note the newest `type: "compaction"` entry (`status`, `reason`, `time.created`) if there is one.
4. Reply in ≤5 lines: used, limit, percent, headroom, and `compact now` when ≥60% or inside the auto buffer (default 15%, min 16k).
