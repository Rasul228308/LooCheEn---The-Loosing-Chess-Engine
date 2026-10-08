# RETENTION_POLICY

Single entry point for retention rules. It consolidates (does not replace) the
existing detailed documents:

- `docs/repository_retention_policy.md` — classification vocabulary + retention matrix.
- `docs/repository_cleanup_decisions.md` — prior cleanup pass decisions.
- `protocols/experiment_output_lifecycle.md` — per-run output lifecycle + finalizer.
- `protocols/externally_deleted_bundles.md` — registry of externally deleted bundles.

Machine-readable registries: `diagnostics/runs/externally_deleted_bundles.json`.

## 1. Vocabulary

`active`, `resumable`, `protected`, `quarantined`, `finalized`, `summary_only`,
`externally_deleted`, `unresolved` (see `docs/EXPERIMENT_INDEX.md`).

## 2. Always protected (never move/delete)

- Production `datasets/`, `model_data/` (anchors + production checkpoints).
- `training_checkpoint.json` (production pointer) and `settings.json`.
- Frozen evaluation inputs: `eval_pgns/`,
  `experiments/replay_weight_bc_2026-09-27_eval_capsule_2026-10-01/`.
- Quarantine roots: `experiments/replay_contribution_validation_v3_r1137f6e`,
  `experiments/replay_contribution_validation_v4_d9c9bbf`.
- Forensic evidence: `experiments/_evidence/`.
- The three OQ-3 modified files.

## 3. Retain in place, index instead of move

Any directory whose files embed absolute `C:\…` paths is **retained in place**.
**169** kept files embed such paths (experiment/diagnostics manifests); moving them
would break provenance. Bundles are indexed (`docs/EXPERIMENT_INDEX.md`) rather than
relocated. No new junctions/symlinks are created.

## 4. Summary-first output (per experiment)

Every future run produces a compact durable record under
`experiments/finalized/<run>/`: `REPORT.md`, `metrics.csv`, `summary.json`,
`manifest.json`, `lifecycle.json`, `plots/` (one chart per metric family),
`checkpoints/` (`anchor/final/evaluated`), `DISCARDED_FILES.csv`,
`NO_LONGER_RECOMPUTABLE.md`, and `FINALIZED.json`.

Per-batch/epoch/iteration logs are **temporary by default**. Raw retention is an
explicit per-experiment exception (with reason + expiry) only for a pre-declared
claim: paired-game statistics, per-position bootstrap, gradient-failure
investigation, replay/source attribution, active-run resumption, or unresolved
integrity incidents.

## 5. Finalizer contract

`tools/finalize_experiment.py` (dry-run default, fail-closed, junction-safe,
hardlink-aware). Cleanup requires the report, metrics, summary, manifest, all chart
families, selected-weight declarations with verified hashes, and the discard
manifest. Protected artifacts are never deleted by cleanup. After cleanup it writes
`NO_LONGER_RECOMPUTABLE.md`.

## 6. External deletion

Manual deletion is registered as `externally_deleted`; it cannot receive `FINALIZED`
retroactively. Missing bundles are not restored/recreated/finalized, and no recovery
tools are used.

## 7. Reproduction honesty

A random seed does **not** make a full GPU run exactly reproducible. Aggregate-only
results are described as such and never as fully recomputable.
