# EXPERIMENT_INDEX

Each run is classified as exactly one of: `active`, `resumable`, `protected`,
`quarantined`, `finalized`, `summary_only`, `externally_deleted`, `unresolved`.

## Classification counts

| class | count |
|---|---:|
| active | 0 |
| resumable | 0 |
| protected | 3 |
| quarantined | 2 |
| finalized | 1 |
| summary_only | 2 |
| externally_deleted | 4 |
| unresolved | 1 |

## Register

| run | class | evidence |
|---|---|---|
| `sample40_continuation_monitor60` | `externally_deleted` | manual delete 2026-10-08T16:21:11Z; seed anchor + 2026-09-09 diagnostics survive; iter301 gone |
| `sample40_continuation_smoke60` | `externally_deleted` | deleted same event; seed anchor only; no diagnostics bundle |
| `sample40_continuation_diagnostic_2iter` | `externally_deleted` | deleted; seed + `diagnostic_2iter_diag` + activation-probe summary survive |
| `sample40_continuation_p3b_grad_repro` | `externally_deleted` | deleted; seed + `p3b_grad_repro_diag` survive |
| `experiments/_evidence/position_sampling_ab_large_replay_c20_audited` | `protected` | `MANIFEST_COMPACT.json` (`schema betachess_evidence_manifest_v1`, created 2026-10-07, read-only forensic package) |
| `replay_weight_bc_2026-09-27_eval_capsule_2026-10-01` | `protected` | frozen eval capsule: `CAPSULE_MANIFEST.md`, `RESULTS.md` (verdict INCONCLUSIVE), `endpoint_results.json`, `code/ env/ data/`; corpus sha256 `b83d1366…` |
| `replay_contribution_validation_v3_r1137f6e` | `quarantined` | failed run (`exit_code 1` per prior inventory); candidate/control READMEs; not promoted |
| `replay_contribution_validation_v4_d9c9bbf` | `quarantined` | quarantined; hardlinked arms (0 reclaimable while links live) |
| `simple_recipe_control_2026-10-02` | `unresolved` | completed control (checkpoint `status=completed`, `last_completed_iteration=284`); has `manifest.json` + weights but **no** `metrics.csv`/`summary.json`/`REPORT.md`; not finalized |
| `arena_compare_v2_2026-10-02` | `summary_only` | superseded by v3; only `arena_v2_results.json` + partial survive; no compact record |
| `arena_compare_v3_2026-10-03` | `summary_only` | latest arena comparison; `arena_v2_results.json` only; no compact record |
| `experiments/replay_weight_bc…` evaluation inputs | `protected` | frozen suite / book corpus |

## Protected non-experiment roots

`datasets/`, `model_data/` (anchors + production checkpoints),
`training_checkpoint.json`, `eval_pgns/`, `test_results/` (referenced by
`tests/test_models.py`), and the three OQ-3 files.

## Notes

- The four `externally_deleted` bundles are **not** recreated and cannot be marked
  `finalized`. Their survivors are partial evidence only; see
  `protocols/externally_deleted_bundles.md`.
- `simple_recipe_control_2026-10-02` is the designated Phase 2 pilot candidate
  (non-protected). It currently **lacks required summary inputs**, so the finalizer
  fails closed; finalization needs a metrics/summary/chart-generation step first.
