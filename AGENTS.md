# BetaChess — repository brief (stable prefix)

This file is a **stable, cache-friendly prefix**. Do not rewrite it per turn; put dynamic
state (git status, timestamps, task deltas, logs) in the task state, after this prefix.

## Layout

- Git root: this directory. All tracked source is under `BetaChess-main/`.
- Source: `BetaChess-main/beta_chess/`, `BetaChess-main/tools/`, `BetaChess-main/pipeline.py`.
- Tests: `BetaChess-main/tests/` (pytest, `testpaths = ["tests"]`).
- Lint/format: ruff, line-length 120 (`BetaChess-main/pyproject.toml`). CI runs
  `ruff check .` and `ruff format --check .` from this root.
- Generated/runtime data (`experiments/`, `diagnostics/`, `runs/`, `logs/`, `datasets/`,
  `model_data/`) is gitignored and must not be committed.

## Hard invariants

- Do not modify production settings, pointers, baselines, checkpoints, datasets, or restored
  sources. Do not touch failed experiment roots (v1/v2/v3).
- Do not modify concurrent uncommitted work without provenance and explicit approval.
- No training, self-play, evaluation, benchmark, or validation run without explicit approval.
- Keep replay telemetry scientifically quarantined unless a validation is revision-clean.

## Token discipline (summary; full rules in docs/agent/low_token_protocol.md)

- One agent, one bounded task. At most 3 active subagents per parent unless an exception is
  approved.
- Detailed output goes to artifact files; the chat carries path + hash + 5–15 line summary.
- Read targeted ranges/diffs/tails, never whole plans, logs, or sources by default.
- Respect request budgets (status 1500, inspect 4000, debug 8000, plan 12000 dynamic input
  tokens). Use the compact task state for handoffs.
