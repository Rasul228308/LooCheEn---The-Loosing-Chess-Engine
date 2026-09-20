# Audited c11–c20 matched-control rerun — c20 result summary

Status: **DECISION_REVIEW_REQUIRED**

Audited c11–c20 rerun from verified c10 arm endpoints.

The prior c11/c12 outputs are preserved forensic artifacts only. They are
excluded from the primary c20 matched-control endpoint analysis because
gradient-audit evidence was absent and arm progress became unequal.

## Provenance

| item | value |
|---|---|
| run_id | `control_10iter_audited_c20` |
| experiment root | `experiments/position_sampling_ab_control_10iter_audited_c20` |
| source c1–c10 experiment | `experiments/position_sampling_ab_control_10iter` |
| shared anchor sha256 | `ed1a4c6447b76338ba2dbb8aee18796858bcdc6b3e0e4a60d00f95d16ba4398b` |
| sample40 c10 output (iter246) sha256 | `e80d35567f0016e3a0d9fc266683b6b02ae61d74f9cce0ef006ef85d6940ae97` |
| control c10 output (iter246) sha256 | `a20b9c9b89482c1872159be667e682d0d0182a7b9b25a06e9f975d3834fb2ee6` |
| sample40 c20 output (iter256) sha256 | `2c9bdfa6cb3f54770f9d31ceaf2acc5aec22d7a160cfe785f420a7ed4d39a53b` |
| control c20 output (iter256) sha256 | `dda0428a2320b2f721fd386c703a124b379c9bd3493c52f5e45def4f30389e49` |
| recipe | 1000 games/iter, reads pinned 300, 6 epochs, LR 0.002, b8c128, no arena gate |

## Observability (driver-owned, fail-closed)

- Gradient audit: `BETACHESS_GRADIENT_AUDIT=1` injected by the driver into both
  child-arm environments; distinct sinks
  `<root>/<arm>/gradient_audit.jsonl`; fresh-child preflight passed before any
  worker launched.
- Automatic paired-depth audit gate: **passed for c11–c20** (10/10 depths),
  verifying audit records, sampling ledgers, replay provenance, lineage, and
  production immutability after both arms completed each depth.
- Production settings and input manifest verified byte-identical after the run.

## Primary c20 endpoint

Direct arena (diagnostic-only, never a strength claim):
`sample40 vs control = 0.5035` over 1000 games — **inconclusive** (MAX_GAMES).

Full-corpus paired book bootstrap (10,000 resamples, seed 7, paired per FEN,
n=3026):

| comparison | mean Δ (sample40 − control) | 95% CI | interpretation |
|---|---|---|---|
| overall value accuracy | −0.0274 | [−0.0449, −0.0102] | resolved, **all-positions better** |
| won class | −0.0359 | [−0.0610, −0.0114] | resolved, **all-positions better** |
| lost class | −0.0170 | [−0.0406, +0.0066] | borderline / unresolved |

Value accuracy: sample40 0.8100 vs control 0.8374.

## Classification

`ALL_POSITIONS_BROADLY_FAVORABLE` on the pre-registered book endpoint: the
overall and won-class book comparisons resolve in favor of the all-position
control, while the lost class is borderline and the direct arena is
inconclusive (diagnostic-only). Won and lost class results are reported
separately and are not averaged into a single favourable narrative.

## Supporting analysis

- Gradient audit: control 4506 records (2 non-finite grad tensors, 2 elements,
  2 unchanged steps); sample40 3420 records (322 non-finite grad tensors,
  8,231,467 non-finite elements, 6 unchanged steps). Non-finite gradients were
  contained by GradScaler with finite post-step parameters; reported separately
  from loss/parameter instability.
- Sampling ledger: 10,000 rows per arm (1000 games × 10 depths).
- Replay provenance: `replay_provenance_v1` present for all c11–c20 depths for
  both arms.
- Activation probe: frozen probe set evaluated on both c20 checkpoints
  (732 rows / 183 layer-probe pairs each).
- Performance decomposition: network inference ≈97.2% of measured MCTS worker
  time for both arms; combined MCTS+NN is not presented as proof that Rust
  search or NN inference alone is the bottleneck.

## Required conclusion language

- No direct arena-strength claim is made; the direct arena is diagnostic-only.
- No automatic promotion, production adoption, or checkpoint selection occurs.
- A class tradeoff is not equivalent to overall model improvement.
- GradScaler-contained skipped steps are reported separately from loss or
  parameter instability.
- This is a matched 20-iteration comparison from one shared immutable anchor; it
  does not establish architecture-scale, replay-scale, or bot-data conclusions.

## Decision

**DECISION_REVIEW_REQUIRED.** No promotion, adoption, pointer update, replay
tuning, bot-data ingestion, architecture change, or performance optimization.
