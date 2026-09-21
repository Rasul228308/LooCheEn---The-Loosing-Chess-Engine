# Empirical Capacity & Training-Recipe Evidence Audit — Compact Decision Record

Generated (UTC): 2026-09-21. Read-only audit; planning record only.
Detailed local artifacts: `diagnostics/runs/capacity_recipe_evidence_audit/` (gitignored).
Code revision at audit time: `5b39c71` (behavior-neutral minibatch/source-age instrumentation).

## Artifact roots

- Local audit root: `diagnostics/runs/capacity_recipe_evidence_audit/`
  (INDEX.md, SUMMARY.md, tables/quantity_inventory.csv [37 quantities x refined status],
  tables/external_priors.csv, tables/backfillable_telemetry.csv,
  reports/capacity_ceiling_forecast.md, reports/test_priority_plan.md,
  reports/authoritative_plan_record.md)
- Authoritative development plan (identified per amendment 6, NOT git-tracked):
  `_project_support/docs/DEVELOPMENT_PLAN.md`; tracked priority list:
  `protocols/next_priorities.md`.

## Current architecture & recipe (resolved)

SE-ResNet 8x128 SE16, ~2.75M params, 16-plane input, 4672 actions; heads: sparse policy
(CSR), WDL value, Q-blend, moves-left. Recipe: legacy 15k-row loader-side replay cap,
250k train-row cap, 6 epochs + patience 2 (UTD-repair 2026-08-29), AdamW lr 2e-3 wd 0.01
cosine (5-epoch warmup, restarts per iteration), clip 1.0, AMP GradScaler, batch 512 x
accum 2 (adaptive), 1000 games/iter, 300 MCTS reads pinned, c_puct 1.5, reuse 0.25,
temperature 0.5 for 8 plies, source quotas selfplay 0.7 / lichess 0.1 (phase-35 steady).

## Proven (internal, controlled)

- 244k-row 4-generation full-contribution replay candidate is WORSE than legacy 15k under
  the fixed c20 all-position recipe on the declared book endpoint (overall -0.0588 CI
  [-0.081 -0.0373]; lost class -0.1337 resolved). Rejection is scoped to that recipe +
  endpoint; legacy 15k is retained policy, NOT globally proven optimal.
- sample40 (40-row evenly-spaced sampling) is not broadly favorable vs all-positions:
  resolved won/lost value-class tradeoff, not a broad gain (c20 matched control).
- Arena evaluation cannot discriminate strength (terminal-score saturated; evaluator
  integrity confirmed correct) — diagnostic-only standing rule is evidence-backed.
- AMP/GradScaler containment: pre-clip non-finite gradients occur; scaler skips unsafe
  steps; post-step parameters finite in 100% of audited steps (P3B + c10iter + large-replay).
- Replay exposure accounting: candidate performed 2.7x optimizer work (12,360 vs 4,506
  steps) at matched per-row exposure (5.07-5.12 examples/row; 0.00496-0.00499
  updates/unique-row). Measured, not an optimum.

## Supported but not proven

- UTD/epochs axis is the most promising single lever (offline source-mixture diagnosis
  c39458f blamed update-to-data ratio; 24-epoch overfit repaired by reducing
  updates-per-window) — direction supported, optimum unknown in current regime.
- 300 self-play reads retained on cost grounds (600-1600 ramp TESTED_INCONCLUSIVE/noisy).
- MCTS inference batching is a major throughput gap (realized batch mean 7, p50=1, fill
  1.8% of configured 512) — engineering evidence gap, NOT proof of strength gain.

## Historically justified

- epochs 6 + patience 2 (UTD-repair offline ablation); max_external_positions 150k
  (prior 500k spiked ~11.5GB RAM); legacy-replay retention under current recipe.

## Arbitrary / inherited / unknown (selected)

- c_puct 1.5, subtree reuse 0.25, move limit 80, global loss weights 1.5/0.5/0.2,
  q-loss blend schedule (rationale NOT_RECORDED), per-source loss weights, lichess
  fraction floor/cap, cosine schedule shape, lr 0.002 — NEVER_TESTED in current regime.
- Temperature 0.5/8: TESTED_OBSOLETE_REGIME (historical sweep covered tau 0.7-1.3 at
  moves_30 in an older regime; current value outside that grid).
- Architecture-capacity ceiling: NOT_RECORDED (never varied; attribution UNKNOWN).

## Rejected recipes & scope

- 244k/4-gen full-contribution replay: rejected ONLY for the fixed c20 all-position
  recipe + declared endpoint. Generation-aware loader retained as research capability.
- sample40 evenly-spaced sampling: not adopted (class tradeoff; production retains
  all-positions default).
- LR-flip augmentation: broken as implemented (target corruption); re-enable only after
  board-based symmetry fix + parity gate.

## Capacity forecast scenarios (no numeric ceiling claimed)

## Capacity forecast scenarios & uncertainty (no numeric ceiling claimed)

- A Current-regime continuation: LIKELY_PLATEAU_UNDER_CURRENT_RECIPE (band 0.74-0.87
  book value accuracy; low evidence of headroom; falsified only by 3+ consecutive matched
  checkpoints CI-above the 0.8268 reference with won AND lost non-inferior).
- B Data/replay-calibrated continuation: UNCERTAIN_HEADROOM (UTD axis favored by
  historical diagnosis; two resolved rejections cap optimism; falsified by two further
  resolved against-control results).
- C Architecture-limited: NOT_SUPPORTED_AS_LEADING_BOTTLENECK — four-part evidentiary
  bar defined (recipe ruled out, targets ruled out, data ruled out, capacity signature);
  far from met; P7 scaling gated.


## Ranked next-priority queue (top 5; full queue in local test_priority_plan.md)

1. MCTS inference batch-fill engineering fix (strength-neutral; unblocks cheaper tests).
2. UTD sweep: epochs {4, 8} single-variable from fresh anchor.
3. Intermediate replay horizon (~60k / 2-generation, weighted — NOT 4-gen full contribution).
4. Temperature/plies re-test at current regime (0.5/8 vs 1.0/30).
5. Reads 300 vs 600 paired A/B (target-quality probe).

## Prerequisites & stop conditions

- Every queued test: fresh immutable anchor; pre-registered manifest; per-arm gradient
  audit + sampling ledger + provenance; production snapshot before/after; one variable only.
- Stops: non-finite post-step params; missing required evidence; no-op checkpoint lineage;
  production mutation; recipe drift beyond declared variable. Non-stops: weak/flat book
  metrics, class tradeoff, inconclusive bootstrap, contained GradScaler skips, search/
  holdout regressions (recorded only).

## Production policy

No production adoption, promotion, pointer update, replay-policy change, source change,
architecture scaling, telemetry re-enable, or performance implementation resulted from
this audit. Legacy 15k replay and all-positions sampling remain the production defaults.

## c20 provenance caveat

The c20 historical input tree carries a preserved metadata/mtime verification warning;
historical content identity is unresolved. All conclusions conditional on the recorded
lineage; the tree is NOT asserted byte-identical.

