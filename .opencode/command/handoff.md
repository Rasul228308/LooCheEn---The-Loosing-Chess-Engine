---
description: Emit a compact 1-3k-token stage handoff and update the task state.
agent: build
---

Produce a compact stage handoff (target 1,000–3,000 tokens) and write it to
`.agent/state/current_task_state.md`. Do **not** paste full reports, logs, plans, source, or
chat history into the response.

Use exactly these sections:

- task_id
- purpose
- approval_scope
- pinned_commit
- working_tree_status (clean | dirty + changed files)
- production_invariants (settings hash, checkpoint iter/status, failed roots untouched)
- scratch_root
- current_failure_status
- known_facts (<=10 bullets, measured only)
- forbidden_actions
- artifact_paths (path + version/hash)
- next_decision_gate

Then reply in chat with only: the state file path, its content hash, and a <=5 line summary.
The handoff must be sufficient to start a fresh agent session without the prior transcript.

Stage / task: $ARGUMENTS
