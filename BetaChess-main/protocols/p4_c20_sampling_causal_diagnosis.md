# P4 c20 sampling causal diagnosis (read-only)

Status: **DECISION_REVIEW_REQUIRED**
Generated: 2026-09-20 (read-only; no training launched)

Diagnosis generator: `tools/p4_c20_causal_diagnosis.py`
Local artifacts: `diagnostics/runs/p4_c20_causal_diagnosis/`
Primary evidence: audited c11–c20 rerun `experiments/position_sampling_ab_control_10iter_audited_c20`.

## Executive answer

Mechanism classification: **VALUE_CALIBRATION_MECHANISM_SUPPORTED**.

All-position training beat fixed evenly-spaced sample40 on the resolved overall
and won-position book value endpoints. The available evidence points to a
**value-side** effect rather than a move-selection (policy) effect: sample40 was
more pessimistic about true won positions and under-confident about true lost
positions, its value Brier score was worse on both classes, and its value
accuracy regressed in **every** book depth bin. Book winning-policy top-1/top-5
was **not** worse for sample40. Coverage differed only by uniform thinning with
near-identical phase shares, and replay/source/age structure was identical, so
neither coverage nor replay freshness is supported as the dominant mechanism.
The diagnosis does not convert correlation into causal proof.

## Primary matched result and limits

| endpoint | sample40 − control | 95% CI | status |
|---|---|---|---|
| overall labeled-book value accuracy | −0.0274 | [−0.0449, −0.0102] | resolved, all-positions better |
| won-class value accuracy | −0.0359 | [−0.0610, −0.0114] | resolved, all-positions better |
| lost-class value accuracy | −0.0170 | [−0.0406, +0.0066] | unresolved |
| direct arena | 0.5035 (1000 games) | — | inconclusive, diagnostic-only |

Book winning-policy top-1/top-5 remained unresolved as a strength signal and is
not used for a promotion claim.

## Coverage findings (Phase 1)

- Phase boundaries (ledger-defined): early `ply < len/3`, middle
  `len/3 <= ply < 2*len/3`, late `ply >= 2*len/3`.
- Phase share (early/middle/late): control 0.3202 / 0.3422 / 0.3376; sample40
  0.3190 / 0.3439 / 0.3371. Late-share delta = −0.0006.
- Selected-ratio (sample40 / control) by game-length bin: 1–40 → 0.6828,
  41–60 → 0.4579, 61–80 → 0.3288; 81–120 and 121+ had no games in this block.
- Game-length and termination-reason distributions were near-identical.
- Ledger caveat: `stored_positions` is the post-sampling count, so retention is
  compared via selected rows and selected-per-ply, not a stored ratio.
- Interpretation: sample40 **uniformly thins** positions (more so in longer
  games) but does not specifically under-represent a game phase or terminal
  class. Coverage is a difference, not a targeted mechanism.

## Value / policy / calibration findings (Phase 2)

| metric | control | sample40 |
|---|---|---|
| overall value accuracy | 0.8374 | 0.8100 |
| won-class value accuracy | 0.8343 | 0.7984 |
| lost-class value accuracy | 0.8412 | 0.8242 |
| median P(win) on true won | 0.5894 | 0.5666 |
| median P(loss) on true won | 0.3421 | 0.3520 |
| median P(loss) on true lost | 0.7748 | 0.6284 |
| Brier P(win), true won | 0.1921 | 0.2038 |
| Brier P(win), true lost | 0.0973 | 0.1115 |
| mean entropy, true won | 0.7868 | 0.8168 |
| mean entropy, true lost | 0.6235 | 0.7573 |
| book winning-policy top-1 | 0.3363 | 0.3544 |
| book winning-policy top-5 | 0.6713 | 0.6935 |

Value accuracy by book depth bin was lower for sample40 in every bin
(1–10: 0.7335 vs 0.7973; 11–20: 0.7413 vs 0.7834; 21–30: 0.8260 vs 0.8431;
31–50: 0.9016 vs 0.9065). The regression is therefore not late-game-specific.
Unproven positions are descriptive-only and were never scored as correct.

## Replay / source / freshness findings (Phase 3)

- `source_class` groups per arm: replay 40, external 10. Age buckets: 1–2 (20),
  3–5 (20), external (10). Identical structure across arms.
- Replay rows retained after cap: 15,000 per iteration per arm (same cap).
  External rows loaded: 2,354,750 per arm. Self-play rows available to load
  differed (control 1,506,199 vs sample40 999,886) because all-position games
  store more rows, but the retained training exposure is capped identically.
- c1–c10 legacy age is `LEGACY_AGE_UNAVAILABLE`; only c11–c20 age is observed.
- Interpretation: no freshness/age/source-mix divergence; mechanism not supported.

## Gradient / activation / training-dynamics findings (Phase 4)

| metric | control | sample40 |
|---|---|---|
| audit records | 4506 | 3420 |
| non-finite grad tensors | 2 | 322 |
| non-finite grad elements | 2 | 8,231,467 |
| optimizer steps applied | 4504 | 3414 |
| optimizer steps skipped | 2 | 6 |
| scale reductions | 2 | 6 |
| post-step non-finite parameters | 0 | 0 |

Contained GradScaler skip events are not failures by themselves; post-step
parameters were finite for both arms and there is no loss/parameter instability
evidence. Non-finite events are reported separately from loss stability.
Per-layer L2 norms and sparsity are **not** stored in `gradient_audit_v1`
records and are marked unavailable.

## Performance findings (Phase 5)

- MCTS worker profiler stage medians were available for c1–c10 and c11–c20.
- Network inference dominates measured worker time for both arms
  (≈257 s median in c1–c10; ≈97% of profiled worker time).
- The combined MCTS+NN figure is not presented as proof that Rust search or NN
  inference alone is the bottleneck.
- Unavailable subcomponents (explicit): native tree traversal time, callback
  wait time, leaf-deduplication cost, TT/eval-cache hit rates, GPU/CPU
  utilization per phase, and a separate self-play-vs-training wall split.

## Unavailable diagnostics

Per-layer L2 gradient norms / sparsity; mandatory-capture frequency;
repeated-prefix concentration; frozen-suite policy CE/KL/regret; holdout
policy/value metrics; and the performance subcomponents listed above were not
produced for this endpoint and are marked unavailable rather than estimated.

## Mechanism ranking

| hypothesis | supporting evidence | contradicting evidence | missing evidence | confidence |
|---|---|---|---|---|
| Value calibration | won-class Δ −0.0359; more pessimistic P(win) on won; under-confident on lost; worse Brier both classes; regression in every depth bin | policy top-1/top-5 not worse (policy-side neutral-to-better) | frozen-suite/holdout calibration | high |
| Coverage | uniform thinning (0.68 / 0.46 / 0.33 by game-length bin) | phase shares near-identical; regression not late-specific | per-ply selected histogram | low |
| Replay/freshness | none | source classes and age buckets identical; retained exposure capped identically | per-row age for c1–c10 | low |
| Representation/optimization | contained non-finite events (322 vs 2) | 0 post-step non-finite parameters in both arms | per-layer L2/sparsity | low |

No single hypothesis is presented as proven; the value-calibration hypothesis is
the only one with directly aligned, resolved evidence.

## Recommended next experimental question (design only — NOT launched)

- **Question:** Does a value-target/calibration change fix the won-position value
  pessimism with all-position sampling fixed?
- **Hypothesis:** The won-position regression is a value-target/calibration
  issue, independent of position sampling.
- **Single changed variable:** one value-target/calibration treatment (e.g. a
  class-weighted or temperature/calibration treatment of the WDL value targets).
  Sampling and all else held fixed.
- **Frozen variables:** all-position sampling (`max_positions_per_game=0`),
  1000 games/iteration, reads pinned 300, 6 epochs, LR 0.002, same source mix,
  replay behavior, b8c128 architecture, frozen evaluators, no arena gate.
- **Shared immutable anchor:** one content-addressed shared checkpoint seeding
  both arms (proposed: the audited control c20 endpoint, sha256
  `dda0428a2320b2f721fd386c703a124b379c9bd3493c52f5e45def4f30389e49`).
- **Arms:** Arm A = current all-position value targets (control); Arm B =
  all-position sampling with the single value-target/calibration change.
- **Iteration budget:** 10 iterations per arm (same block length as c1–c10).
- **Instrumentation:** driver-owned gradient audit, sampling ledger, replay
  provenance, activation probe at the final checkpoint, class-stratified book
  bootstrap.
- **Primary endpoint:** final-checkpoint full-corpus paired book value accuracy
  (overall and won class), 10,000 resamples, seed 7.
- **Class-specific endpoints:** won and lost class value accuracy, reported
  separately and never averaged into a favourable narrative when they disagree.
- **Stopping rules:** operational integrity only (lineage, audit/ledger/
  provenance presence, production unchanged).
- **No-arena / no-promotion rule:** direct arena is diagnostic-only; no
  automatic promotion, adoption, or pointer update.
- **Expected compute cost:** 2 arms × 10 iterations, approximately 3–5 hours
  based on observed per-depth wall time.
- **Accept:** the won-class value gap closes (CI excludes 0 in favour of no
  regression / improvement) with sampling fixed.
  **Reject:** no change or further regression.
  **Inconclusive:** CI includes 0.

## Statement

No next experiment was launched. No training, self-play, replay sweep, bot-data
ingestion, architecture scaling, adaptive sampling, arena match, or performance
optimization was performed. End state: **DECISION_REVIEW_REQUIRED**.
