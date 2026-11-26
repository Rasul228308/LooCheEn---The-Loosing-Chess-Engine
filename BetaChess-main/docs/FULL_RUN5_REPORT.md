# Full run 5 (full5-lite B) — outcome report

Date: 2026-11-25/26. Approval: `APPROVE TRAIN full5-lite B`. Plan:
`docs/FULL_RUN5_PROPOSAL.md`; numbers: `docs/NUMERICAL_DECISIONS.md`
("Full run 5 (full5-lite B)"). Code commit `bda7860`.

## Outcome in one line

The run stopped itself on the pre-registered probe-abort rule after 15,000 of
50,000 steps (3 of 10 segments); the pre-registered success gate **FAILS**, so
pretraining stops. No promotion, no pointer change.

## What ran

- Base: `model_data/full4_iter1.pth.tar` (sha256 `f0f958a1...502721`) plus its
  optimizer/scaler sidecar `e375d904...4be`, `optimizer_steps` 52,000.
- Pool: 9,726,887 top-stratum v2 rows + 3,242,296 seeded replay rows =
  12,969,183 rows; 25,000 of 25,330 full 512-row chunks, 10 segments x 2,500
  chunks x 5,000 steps, batch 256. Above-cap stratum not built, not used.
- LR option B (3e-4 constant to step 35,000, then linear to 3e-5); the abort
  came before any decay step, so every step used 3e-4.
- Launched 15:06 UTC, segment 0 ended 15:14:03, segment 1 ended 15:18:59,
  segment 2 aborted at 15:23:52. Run wall 17.8 min.

## Boundary probes (20,000 validation rows, seed 235)

Baseline at step 0 (full4): CE 1.438111.

| Global step | Probe CE | Delta | King top-1 | King mean p | Steps/s |
|---|---|---|---|---|---|
| 5,000 | 1.447549 | +0.009438 | 0.647340 | 0.397406 | 14.981 |
| 10,000 | 1.446436 | +0.008325 | 0.633268 | 0.411949 | 17.416 |
| 15,000 | 1.459928 | +0.021817 | 0.665916 | 0.401339 | not recorded |
| full4 | 1.438111 | 0 | 0.582043 | 0.350814 | 16.279 |

The abort rule fired at the 15,000 boundary: probes at 10,000 and 15,000 were
both above the step-0 value after step 5,000. Worker exit 7, fatal, no retry.
Throughput never came near the 8 steps/s floor; the speed abort did not fire.
Major faults ~0.08-0.11/s; peak memory well inside the 8 GB card.

## Frozen-set evaluation (terminal model full5_seg02, step 15,000)

sha256 `7ab1fbd6c186e920dc03245e1799ebdff4723fe77b1ac9e7b0dfab1795c0079d`.

| Set | Rows | CE (decision) | Top-1 | Top-5 | Legal mass | King top-1 | King mean p |
|---|---|---|---|---|---|---|---|
| validation | 680,951 | 1.445534 | 0.510725 | 0.836803 | 0.996396 | 0.665916 | 0.401339 |
| account_validation | 676,301 | 1.452565 | 0.511001 | 0.833506 | 0.996446 | 0.669492 | 0.404804 |
| both_heldout | 425,602 | 1.478376 | 0.503865 | 0.823708 | 0.996691 | 0.595238 | 0.359910 |
| api_eval (exact) | 699,231 | 1.395073 | 0.527190 | 0.853733 | 0.995583 | 0.701807 | 0.411684 |
| api_eval (casefold) | 699,231 | 1.425846 | 0.515770 | 0.847027 | 0.995618 | 0.698270 | 0.411609 |
| top_mover | 336,569 | 1.347438 | 0.540469 | 0.863656 | 0.995569 | 0.668306 | 0.407011 |

Full4 reference on validation: CE 1.425459, top-1 0.515068, top-5 0.840714,
legal mass 0.996677, king top-1 0.582043, king mean p 0.350814.

Intermediate full5_seg01 (step 10,000, sha256 `fc1bf171...`): validation CE
1.435496, king top-1 0.633268, king mean p 0.411949. The policy CE is
monotonically worse after step 5,000; the king-row metrics are monotonically
better than full4 at every boundary.

Full JSON: `diagnostics/logs/full5_eval.json`, log `full5_eval.log`.

## Arena, full5_seg02 versus full4

Default 150-opening suite, reads 400, 4 workers, max 120 fullmoves, bootstrap
1,000. Two 300-game runs with opening seeds 235 and 236, pooled to 600 games
(pairs kept within each run).

| Run | Games | W/D/L | Score | Elo | 95% CI |
|---|---|---|---|---|---|
| seed 235 | 300 | 128/38/134 | 0.4900 | -6.9 | SPRT LLR -0.218, inconclusive |
| seed 236 | 300 | 116/45/139 | 0.4617 | -26.7 | SPRT LLR -0.609, inconclusive |
| pooled | 600 | 244/83/273 | 0.4758 | -16.8 | bootstrap [-40.1, +6.4]; Wilson pairs [-56.1, +22.5] |

Restricted tables (pooled 600): king promotion available 277 games, 107/54/116,
rate 0.4838, Elo -11.3 (bootstrap CI [-48.7, +25.6]); no king available 323
games, 137/29/157, rate 0.4690, Elo -21.5 (bootstrap CI [-52.3, +11.1]).

## Arena, full5_seg02 versus iter236

300 games, opening seed 235: 205/22/73, score 0.7200, Elo +164.1 (bootstrap CI
[+124.3, +205.1]), SPRT accept H1. No-king-available 175 games, 126/4/45, rate
0.7314 (Elo +175.6); king available 125 games, 79/18/28, rate 0.7040.

JSON: `diagnostics/logs/full5_arena_vs_full4_s235.json`,
`full5_arena_vs_full4_s236.json`, `full5_arena_vs_iter236.json`, pooled tables
`full5_arena_pooled_full4.json` and `full5_arena_pooled_iter236.json` (built by
`tools/full5_arena_pool.py`).

## Pre-registered gate

1. Validation CE <= 1.420459 (0.005 better than full4): **FAIL**, 1.445534.
2. Pooled 600-game bootstrap 95% CI lower bound > 0 for full5 Elo: **FAIL**,
   lower bound -40.1.
3. Guardrail CE <= 1.4285: **FAIL**, 1.445534 is +0.020075 over full4.

Gate outcome: **FAIL**. Per the pre-registration, pretraining stops. The 25%
replay mix plus a fresh 3e-4 run from a 52,000-step base degraded policy
calibration while improving king-promotion prediction; that trade-off is
recorded, not acted on. No above-cap stratum was built or used.

## Artifacts

Run dir `diagnostics/human_only_run/full_run5/` (117 MB): terminal model and
sidecar `model_data/full5_seg02_iter1.pth.tar(+.resume.pt)`, last verified
boundary `full5_seg01`, 3 model files total kept, boundaries with sha256
manifests for segments 0 and 1, `full5_probes.jsonl`, `full5_entry_probe.json`,
`full5_rate_1k.json`, `full5_eta_launch.json`, `full5_status.txt` =
`full5: FAILED resumes=0`, worker logs, `full5_nohup.log`.

No PAUSE file is present. No promotion and no pointer change was made; iter236
remains the pinned reference.
