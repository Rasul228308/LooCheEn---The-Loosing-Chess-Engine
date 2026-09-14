# Next priorities (post-P0–P5)

Status after the P0–P5 pass (pre-commit, architecture verification, diagnostics
instrumentation, fast profile, matched control, replay measurement):

## P6 — Bot/engine Lichess source audit (deferred; separate source-mix experiment)

- Current state: `datasets/` has `human_antichess_strict`, `watkins`, `solved_val`,
  `holdout`, `_b4c48_run`. **No bot/engine source directories exist.** Do not
  describe bot sources as active until ingested, hashed, distribution-audited, and
  used in a controlled source-mix experiment.
- Ingest path: `data_generation/importer.py` with explicit `--source` tags.
- Prerequisite: P5 replay/source-mix regime understood; the source-mix experiment
  must vary only the source mix.

## P7 — Architecture scaling (deferred; last)

Only consider 10M/20M/40M parameters after all of:
1. active architecture verified (`tools/architecture_report.py`; done),
2. data/replay regime calibrated (P5 follow-up),
3. fast diagnostic profile cheap enough (P3; done),
4. activation/gradient diagnostics exist (P2; done),
5. sample40 causal behavior understood (P4 matched control; first block done).

Otherwise a larger model adds another unidentifiable variable. Any scaling starts
from a new shared immutable anchor and re-runs the fast profile first.

## Immediate follow-ups already identified

- **P3B correlation during matched control**: per-arm audits were captured; extend
  the diagnostics generator to correlate per-iteration recorded `grad_norm` state
  with non-finite attempts / GradScaler scale reductions / skipped steps.
- **Per-row replay age**: requires loader instrumentation (currently UNAVAILABLE).
- **Ply-range / game-length evaluator splits**: requires context-tagged evaluator
  rows in a future run.
- **Self-play inference bottleneck**: profile native MCTS batching and test one
  isolated efficiency change — not part of the matched control (recipe frozen).
