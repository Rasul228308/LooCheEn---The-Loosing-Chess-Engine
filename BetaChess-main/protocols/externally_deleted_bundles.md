# Externally deleted experiment bundles (retention registry)

Machine-readable companion (full per-file hashes):
`diagnostics/runs/externally_deleted_bundles.json` (generated 2026-10-08, read-only search).

Terminology: records that still exist are **post-deletion survivors** (summary-only
diagnostic evidence). They are **not** "preserved results" and do not imply the run
is reproducible. Only the distinction below is claimed.

## Rule (normative)

- A bundle removed by hand (operator `del`/Explorer, not `tools/finalize_experiment.py`)
  is registered here as **`externally_deleted`**.
- `externally_deleted` bundles **cannot receive a `FINALIZED` status retroactively**.
  Absence of a bundle is **not** proof of safe finalization, and the existence of a
  pre-deletion manifest is **not** proof that the files still exist.
- Do not restore, recreate, or finalize a missing bundle. Do not use recovery tools.
- Pre-deletion inventories (e.g. corrected manifests) are retained as **historical
  records only**.

## Deletion event

- Status: **externally_deleted** (operator-confirmed manual deletion).
- Deletion time: **2026-10-08T16:21:11Z** (inferred from `experiments/` directory
  mtime; no exact operator timestamp available).

## Bundle register

### 1. `sample40_continuation_monitor60`
- Status: `externally_deleted`; deletion time above.
- Surviving seed checkpoint:
  `model_data/anchors/sample40_continuation_monitor60_seed_d7bdf8caedfa.pth.tar`
  size 11,054,055, sha256
  `d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8` (iter 241).
- Surviving diagnostics bundles (107 files total):
  - `diagnostics/runs/sample40_continuation_monitor60/` (2026-09-09) -
    INDEX.md `79be4095…`, SUMMARY.md `d16228c1…`,
    manifests/diagnostics_manifest.json `01fa4df1…`,
    tables/per_iteration_table.json `c9363185…` (size 144,545),
    tables/per_iteration_table.csv `9214f09c…`.
  - `diagnostics/runs/monitor60_p3v/` - INDEX.md `725774b7…`,
    per_iteration_table.json `c9363185…`.
  - `diagnostics/runs/sample40_monitor60_p3v_v2/` - INDEX.md `65fc9efe…`,
    per_iteration_table.json `c9363185…`.
- Reproducibility: **summary partially survives; endpoint and raw trajectory
  unrecoverable.**
- Historical pre-deletion record:
  `diagnostics/runs/monitor60_corrected_manifest_2026-10-08/` (does NOT prove
  current existence).
- Unrecoverable claims:
  - final/evaluated checkpoint **iter301** (declared sha256 `534964c7…aa307a`) gone.
  - 60-depth deterioration verdict `DECISION_REVIEW_REQUIRED` and endpoint results
    not recomputable.
  - `training_lifecycle.jsonl`, `history.jsonl`, `final_verification_record.json`
    and per-iteration raw logs gone.

### 2. `sample40_continuation_smoke60`
- Status: `externally_deleted`.
- Surviving seed checkpoint:
  `model_data/anchors/sample40_continuation_smoke60_seed_d7bdf8caedfa.pth.tar`
  sha256 `d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8`.
- Surviving diagnostics bundle: **NONE** (0 survivors).
- Reproducibility: **seed only; scientific result unavailable.**
- Unrecoverable claims: the entire 60-depth smoke run (weights, endpoint results,
  per-iteration records) is not recomputable; only the seed anchor survives.

### 3. `sample40_continuation_diagnostic_2iter`
- Status: `externally_deleted`.
- Surviving seed checkpoint:
  `model_data/anchors/sample40_continuation_diagnostic_2iter_seed_d7bdf8caedfa.pth.tar`
  sha256 `d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8`.
- Surviving diagnostics bundle (43 files):
  `diagnostics/runs/diagnostic_2iter_diag/` - INDEX.md `c2377036…`,
  SUMMARY.md `8a9d1159…`, CONCLUSION.md `19dcbacd…`,
  per_iteration_table.json `a9f90ef6…`, gradient_audit_summary.json `30d8fd28…`.
- Surviving probe summary:
  `diagnostics/reports/activation_probe_diagnostic_2iter.jsonl`
  sha256 `23bccf74fed06ee815251dddad4ce89e9b1ae1cd735fd77961f95d9200a12791`;
  manifest sha256 `c34f741f25d1c09a3d8ea23ef32dc9d07da8f912be2fc23d38811bc885acc435`.
- Reproducibility: **summary and diagnostic audit partially survive; exact
  continuation not reproducible.**
- Unrecoverable claims: 2-iter continuation weights and raw per-iteration records
  gone; activation summaries survive.

### 4. `sample40_continuation_p3b_grad_repro`
- Status: `externally_deleted`.
- Surviving seed checkpoint:
  `model_data/anchors/sample40_continuation_p3b_grad_repro_seed_d7bdf8caedfa.pth.tar`
  sha256 `d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8`.
- Surviving diagnostics bundle (36 files):
  `diagnostics/runs/p3b_grad_repro_diag/` - INDEX.md `25137884…`,
  SUMMARY.md `9a117518…`, CONCLUSION.md `b0739819…`,
  per_iteration_table.json `1af470e2…`, gradient_audit_summary.json `26fc5494…`.
- Reproducibility: **summary and gradient aggregate survive; raw run/checkpoint
  trajectory unrecoverable.**
- Unrecoverable claims: 3-depth gradient-reproduction weights and raw logs gone;
  gradient-audit summary/report survive.

## Common survivor

All four bundles share the **same iter241 seed**:
`sha256 d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8`,
size 11,054,055. This seed is **useful provenance only**; it is **not a replacement
for** generated games, optimizer state, exact checkpoints, or per-iteration records.
Its survival does **not** make any continuation claim recomputable.
