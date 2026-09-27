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

## Current operational status (2026-09-27)

Documentation-only status. No run, production change, or new tracking platform is authorized
by this section.

### Replay-contribution v4 — two independent roots, do not merge
- `experiments/replay_contribution_validation_v4_d9c9bbf` (this repository):
  **UNSAFE and NEVER EXECUTED.** Prepared only; its arm sources are NTFS hardlinks to a live
  worktree, so live edits would leak into both arms. A `QUARANTINE_DO_NOT_EXECUTE.md` marker
  was added. Do not execute or cite it. The datasets inside it are inherited, not produced.
- `…\BetaChess-v4-repair\…\replay_contribution_validation_v4_snapshot_1a2982c`:
  **EXECUTED / ATTRIBUTION VERIFIED.** Output isolation, production separation, and per-arm
  attribution were verified from its own immutable artifacts. Usable for operational
  attribution and isolation diagnostics only. It establishes no strength, promotion, or
  replay-policy conclusion.
- **Instrumentation overhead is NOT_MEASURED.** There is no compatible diagnostic-off
  baseline; the two arms differ in replay cap and optimizer-step count, so their wall-clock
  difference is not an overhead measurement.

### Code identities (intentionally different; do not collapse)
- Runner revision: `1a2982c` — supplied the physical-snapshot and production-separation tooling.
- Tagged arm-source commit: `d9c9bbf` (tag `replay-contribution-v4-repair-2026-09-24`) — the
  training code the arms actually executed.

### Working-tree state
Three production files under `beta_chess/` (`data_loader.py`, `replay_contribution.py`,
`trainer.py`) are modified but **uncommitted**. They are related to, but not identical with,
the tagged arm source. Treat them as **not authorized as run source**; their author and origin
are unproven. This tree is not revision-clean and must not be pinned until dispositioned.

### Replay policy and known caveats
- The legacy 15,000-position replay cap remains the production policy.
- The 244,496-position / 4-generation candidate remains rejected **only** for the fixed c20
  all-position recipe and its declared paired labeled-book endpoint. That result does not
  generalize to other recipes or endpoints.
- The c20 lineage carries a preserved metadata/mtime verification warning. Historical content
  identity is unresolved; do not describe the c20 lineage as byte-identical.

### Order of work
Establish correctness of the current setup — rules and value semantics, data, training,
search/self-play, evaluation, resources, tooling — **before** proposing any tuning change.
Report plumbing and any single-variable causal experiment follow that.

### Not authorized
Any training, evaluation, self-play, or replay run; any production, settings, pointer,
baseline, checkpoint, or dataset change; any new or hosted experiment-tracking platform
(W&B, MLflow, Aim, Neptune, Comet, ClearML, DVC, Hydra, Prometheus, Sentry, OpenTelemetry);
broad refactors or repository split; automatic parameter, temperature, or loss-weight
changes; architecture scaling; re-execution of any v4 root.
