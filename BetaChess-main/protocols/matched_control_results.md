# Matched sample40 vs all-position control — results (control_10iter)

Design: `protocols/matched_control_design.md`. Shared immutable anchor iter236
(`ed1a4c64…`), Arm A sample40 (knob 40) vs Arm B all-positions (knob 0), 10
iterations per arm, interleaved, everything else frozen.

## Operational

- 20/20 depths verified (10 per arm); production and frozen inputs byte-identical.
- No promotion, no adoption; state `DECISION_REVIEW_REQUIRED`.
- Instrumentation captured for all depths: observed sampling ledger (80 worker
  files), per-arm gradient audit (control 4,512 rows / sample40 3,396 rows),
  activation probes on both finals, diagnostics runs
  (`diagnostics/runs/control10_sample40_diag`, `control10_allpos_diag`).

## Direct arena (diagnostic only — not an adoption gate)

| comparison | rate | games | outcome |
|---|---:|---:|---|
| sample40 vs control (PRIMARY) | 0.544 | 1000 | inconclusive (MAX_GAMES) |
| sample40 vs anchor | 0.7167 | 300 | ACCEPT_H1 |
| control vs anchor | 0.5395 | 1000 | inconclusive |

The direct arena still does not resolve a sample40-vs-all-positions difference.

## Full-corpus book

Paired bootstrap (A/B eval): Δ(sample40 − control) **+0.0073** [−0.0116, +0.0271]
→ inconclusive. Full-corpus value accuracy 0.8407 vs 0.8334; win top-5 0.6969 vs
0.7018.

Class-stratified (`book_posthoc_compare compare-two`, n=3,026 labeled):

| stratum | mean Δ (sample40 − all-positions) | 95% CI |
|---|---:|---|
| value accuracy (all labeled) | +0.0073 | [−0.0132, +0.0268] |
| value accuracy **won** | **+0.0377** | [+0.0132, +0.0634] |
| value accuracy **lost** | −0.0303 | [−0.0598, +0.0007] |
| win top-1 | +0.0028 | [−0.0236, +0.0277] |
| win top-5 | −0.0049 | [−0.0298, +0.0208] |

## Interpretation

- No resolved overall external book advantage for sample40 at matched 10
  iterations; the direct arena is inconclusive.
- A **resolved won-class gain** for sample40 with a **borderline lost-class cost**
  — the opposite class direction to the 60-iteration continuation's final-vs-seed
  tradeoff (there: lost improved, won regressed). This reinforces that aggregate
  book accuracy must never be read alone and that the value-class behavior is
  regime/seed dependent.
- No causal strength claim beyond the frozen external book signal; no promotion.
- Next: P5 replay/data-exposure calibration (measure replay age/source mix first),
  then P6 bot-source audit, then P7 scaling. Bottleneck optimization (self-play
  inference) remains a separate isolated change.
