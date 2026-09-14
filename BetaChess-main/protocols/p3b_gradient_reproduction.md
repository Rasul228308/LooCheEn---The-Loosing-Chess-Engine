# P3B gradient-audit reproduction — root-cause classification

Status: **COMPLETE — mechanism demonstrated; historical equivalence not proven.**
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

**Demonstrated mechanism: expected AMP/GradScaler overflow with automatic step
skip (contained). The historical 38/60 records are plausibly benign/contained, but
this short reproduction does not prove every historical non-finite iteration had
the same cause.**

What the reproduction establishes:

- `GradScaler` halved the loss scale on each event (65536→32768→16384), the standard
  overflow response.
- Both attempts are `parameters_unchanged` (the optimizer step did not apply), and
  post-step parameters remained finite.
- The recorded `grad_norm_mean`/`grad_norm_max` non-finite values are the **pre-clip
  total norm of such skipped overflow steps** (`clip_grad_norm_` return captured
  before `GradScaler.step` decides to skip), so a single skipped step can make that
  iteration's recorded mean/max non-finite.

What the reproduction does **not** establish:

- The historical continuation had **38 of 60 iterations** with non-finite recorded
  norms; this reproduction observed **2 non-finite attempts out of 1,026** across
  3 depths. Those rates are not equivalent, and the short run cannot prove that
  every historical non-finite iteration arose from the same mechanism.

To fully close this, enable the audit during the next real matched experiment and
directly correlate, per iteration: recorded `grad_norm` state vs non-finite optimizer
attempts vs GradScaler scale reductions vs actual skipped steps vs post-step
parameter finiteness.

## Implications

- **Do not** add a naive driver hard-stop on non-finite recorded `grad_norm_*`: it
  would halt on expected GradScaler skips. If a gate is ever added, it must key on
  `step_applied_inferred == true` (a non-finite gradient that actually reached the
  optimizer), which did not occur here.
- No change to clipping, manual skipping, GradScaler handling, or production
  configuration is warranted by this evidence.
- Residual uncertainty: 3-iteration mechanism-level reproduction, not a full re-run.

## Artifacts

- audit JSONL: `experiments/sample40_continuation_p3b_grad_repro/gradient_audit.jsonl`
- audit summary: `diagnostics/runs/p3b_grad_repro_diag/tables/gradient_audit_summary.json`
- audit report: `diagnostics/runs/p3b_grad_repro_diag/reports/gradient_audit_report.md`
- run diagnostics: `diagnostics/runs/p3b_grad_repro_diag/`
