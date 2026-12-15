# V4W_DIAGNOSE_FIX_PUSH report (2026-12-15)

## Diagnosis proofs

- B2 batch composition BEFORE: `diagnostics/logs/v4w_batch_composition_before.json`.
  Round-7 pool, segment 0 plan (2500 chunks, 240 oracle chunks), 500 batches
  with same seed/steps as training: histogram `{0: 468, 256: 32}`, zero-oracle
  468, full-oracle 32, partial 0, mean 16.384, share 0.064, all-or-none true.
- B5 CI recompute: `docs/ARENA_CI_RECOMPUTED.md`, 38 pairings, 0 CI changes,
  0 round-decision changes.
- B4 holdout balance: f3d5 316 all LOST (`won=0/lost=316`, stm_w=156/stm_b=160,
  AUC stm None); book 312 all LOST (stm_w=154/stm_b=158, AUC None);
  same_tree 2000 won=1000/lost=1000, cells won+stm_w=1000/lost+stm_b=1000,
  AUC stm=1.0; f3d5_v2 AUC stm=0.0. Oracle holdout is turn/label biased.
- B3 r7 pool repeats: 768000 rows, 254486 unique keys, mean 3.0178, max 4;
  repeat histogram `{1: 18889, 2: 60362, 3: 72553, 4: 102682}`; 410728 rows at
  cap 4; 249944 rows lost to cap vs 4x unique. Details in diagnostics logs.
- B1 regression: `tests/fixtures/v4w_b1_oracle_fixture.json` (12 rows, 6 WON /
  6 LOST from fixed r7 pool) plus `tests/test_v4w_b1_regression.py` and depth
  parity / legal-target assertions in `tests/test_watkins_pool.py`.

## Fixes

- B2 mixed batches: `beta_chess/mixed_pool.py` stratified per-segment plan
  (`top_rows=TOP_ROWS`, each segment exactly 250 oracle + 2250 human chunks);
  `beta_chess/data_loader.py` `MixedSourceBatchSampler` gives proportional
  per-batch oracle quota; `beta_chess/trainer.py` uses it for lazy pools with
  mixed top/replay data; `diagnostics/full_run5_driver.py` passes `top_rows`.
  AFTER proof `diagnostics/logs/v4w_batch_composition_after.json`: 500 batches
  `{25: 200, 26: 300}`, zero 0-oracle, zero 256-oracle, mean 25.6, share 0.1,
  all mixed; each of 6 segments has 250 top chunks.
- B6 KL recipe: `diagnostics/v4w_loop.py` `train_round` anchors to frozen
  `V2B_MODEL` (not current BEST); recipe log line shows v2b sha prefix.
- B6 disk check: `v4w_loop.py:disk_free_gb` uses repo filesystem plus `/mnt/c`
  only when present, accepts explicit path; driver `_prepare` likewise no
  longer requires `/mnt/c`.
- B6 driver defaults/gate: `full_run5_driver.py` defaults BASE_SHA/SIDECAR_SHA/
  SIDECAR_STEPS/EXPECTED_ENTRY_CE to None (derived/required); entry probe
  mismatch >0.003 logs WARN and continues instead of rc=6 REFUSING.
- B6 best_metrics cache: key now includes sha+path+sidecar_sha+sidecar_steps+
  probe_ce.
- B6 watchdog: `GRACE_S=0` (no startup grace for missing pid/stale log), phase
  validated against allowed phases; unknown phase stale-log check added.

## Tests

`/home/youpiter/work/venv/bin/python -m pytest -q` targeted:
54 passed in 33.17s (test_v4w_b1_regression, test_v4w_fixes, test_watkins_pool,
test_full5_segments, test_v4w_round4, test_v4w_loop_baseline,
test_arena_tournament). Full-suite run recorded below after round 10.
