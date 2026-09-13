# P3B gradient-audit reproduction — root-cause classification

Status: **COMPLETE — classified.**
Scope: 2–5 isolated iterations, same effective recipe, throwaway root, audit enabled;
**no** optimizer/clipping/GradScaler/manual-skip changes; no production writes.

## Run

- experiment root: `experiments/sample40_continuation_p3b_grad_repro/` (local, gitignored)
- seed: sample40 iter241 sha256 `d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8`
- depths: c1–c3 (training inputs 241–243; outputs 242–244); all 3 verified; inputs/production byte-identical
- audit: `BETACHESS_GRADIENT_AUDIT=1`, schema `gradient_audit_v1`
- audit rows: **1,026 optimizer attempts** (1,024 applied, 2 not applied)
- note: an earlier interrupted attempt produced a partial audit preserved as
  `gradient_audit_interrupted_attempt1.jsonl` (264 rows) and was not used for the
  classification below.

## Evidence

| field | value |
|---|---|
| attempts total | 1,026 |
| attempts with ≥1 non-finite gradient tensor | **2** |
| optimizer steps applied (params changed) | 1,024 |
| optimizer steps not applied (params unchanged) | **2** |
| pre-clip norm finite | 1,024 / 1,026 |
| post-clip norm finite | 1,024 / 1,026 |
| post-step parameters finite | 1,026 / 1,026 |
| AMP enabled on non-finite events | true |

The two non-finite events (both in iteration 243):

| iter | epoch | batch | opt-step | scale before → after | pre-clip norm | non-finite grad tensors | step outcome | post-step params finite | loss finite |
|---|---:|---:|---:|---|---:|---:|---|---|---|
| 243 | 0 | 67 | 33 | 65536 → 32768 | inf | 1 | parameters_unchanged (skipped) | true | true |
| 243 | 1 | 11 | 62 | 32768 → 16384 | nan | 106 | parameters_unchanged (skipped) | true | true |

## Classification

**Expected AMP/GradScaler overflow with automatic step skip; non-finite gradients
were contained and never reached the optimizer.**

- `GradScaler` halved the loss scale on each event (65536→32768→16384), the standard
  overflow response.
- Both attempts are `parameters_unchanged` (the optimizer step did not apply), and
  post-step parameters remained finite.
- The recorded `grad_norm_mean`/`grad_norm_max` non-finite values in the long
  continuation are the **pre-clip total norm of such skipped overflow steps**
  (`clip_grad_norm_` return captured before `GradScaler.step` decides to skip), so a
  single skipped step makes that iteration's recorded mean/max non-finite. This is
  therefore primarily a **logging/interpretation artifact layered on a real but
  contained overflow event**, not weight-level numerical instability.

## Implications

- **Do not** add a naive driver hard-stop on non-finite recorded `grad_norm_*`: it
  would halt on expected GradScaler skips. If a gate is ever added, it must key on
  `step_applied_inferred == true` (i.e. a non-finite gradient that actually reached
  the optimizer), which did not occur here.
- No change to clipping, manual skipping, GradScaler handling, or production
  configuration is warranted by this evidence.
- The long continuation's 38/60 non-finite *iterations* are consistent with this
  mechanism (≥1 skipped overflow step in those iterations); the per-step rate here is
  2/1,026. Frequency varies by run; the mechanism did not poison weights in either.
- Residual uncertainty: this is a 3-iteration reproduction, not a full re-run; the
  classification is mechanism-level and matches all recorded evidence.

## Artifacts

- audit JSONL: `experiments/sample40_continuation_p3b_grad_repro/gradient_audit.jsonl`
- audit summary: `diagnostics/runs/p3b_grad_repro_diag/tables/gradient_audit_summary.json`
- audit report: `diagnostics/runs/p3b_grad_repro_diag/reports/gradient_audit_report.md`
- run diagnostics: `diagnostics/runs/p3b_grad_repro_diag/`
