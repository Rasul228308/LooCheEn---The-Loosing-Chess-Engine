# Low-token agent protocol

Scope: agent-controller / context construction only. **No repository splitting, microservices,
localhost APIs, HTTP/gRPC boundaries, or package reorganization.** Runtime architecture is
unchanged.

Evidence base (measured, not assumed): `diagnostics/runs/deepseek_token_usage_audit/`.
The reported ~850:1 input/output figure is a **raw processed-token ratio** dominated by cache
reads (98.5% cache-hit rate), not a cost ratio. The largest measured waste was duplicated
fan-out: 31 identical fork sessions ≈ 62.5% of raw input tokens and 65.3% of measured cost.

## R1 — Duplicate fan-out prevention

- Hard limit: at most **3 active subagents per parent task** unless an exception is approved.
  Enforced by `.opencode/plugin/orchestration-guard.js` (set
  `OPENCODE_MAX_ACTIVE_SUBAGENTS` to change; `OPENCODE_ORCHESTRATION_GUARD=log` to downgrade,
  `=off` to disable).
- Request/task deduplication by stable hash: `dedupKey(taskId, promptHash, artifactVersion,
  operation)`. Identical requests reuse the stored result instead of re-dispatching.
- Log every fork/retry cause and parent→child relationship (stdout + app log).
- The repeated "fork #1" pattern is blocked unless explicitly approved.

## R2 — Compact task state

- One versioned artifact per bounded task: `.agent/state/current_task_state.md` (or JSON),
  target **1,000–3,000 tokens**, regenerated at each stage boundary.
- Fields only: task, purpose, approval scope, pinned SHA, clean/dirty, production invariants,
  scratch root, current failure status, known facts, forbidden actions, artifact paths, next
  decision gate.
- Never include full reports, full chat history, plans, raw logs, or source dumps.

## R3 — Artifact-first context

- Detailed reports live in files. Messages receive path + version/hash + 5–15 line summary +
  the exact question.
- Read by heading/search/range and use `git diff --stat`/traceback tails; never whole large
  documents, plans, or logs by default.

## R4 — Stable cache-friendly prompt construction

- System instructions, this protocol brief, and tool schemas stay **byte-identical** and at the
  **beginning** of the request.
- Timestamps, git status, task delta, dynamic logs, and the current request go **after** the
  prefix.
- Track `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` per request. Do not claim
  savings from raw counts; re-measure after deployment.

## R5 — Request and output budgets (dynamic input; stable prefix excluded)

| request type | max dynamic input | max output |
|---|---:|---:|
| status/update | 1,500 | 300 |
| focused code inspection | 4,000 | 700 |
| focused debugging | 8,000 | 1,200 |
| planning review | 12,000 | 1,800 |
| full report | 12,000 | 300 (artifact-first) |

Exceptions require reason, expected information gain, declared budget, and approval.

## R6 — Measurement

Record per request: request id, task id, agent role, parent/fork id, prompt hash, prefix hash,
prompt/output tokens, cache-hit tokens, cache-miss tokens, retries, fan-out count, component
breakdown, latency, estimated cost. Produce a post-deployment comparison report; never use the
raw input/output ratio alone as the cost metric. Deterministic local parsers live in
`diagnostics/runs/deepseek_token_usage_audit/` (read-only, no LLM calls).

## R7 — Handoff

After each stage emit facts, decisions, hashes, unresolved items, next action. Start the next
stage from the handoff plus this stable brief, not the full transcript. Archive long
transcripts as cold storage.

## R8 — Enforcement limits (honest)

opencode config cannot express a numeric active-subagent cap natively; the cap and dedup are
implemented in the orchestration plugin. If the plugin is disabled, the limit reverts to
instruction-level guidance only. Budgets are guidance enforced by the agents and the compact
state, not a hard tokenizer gate.
