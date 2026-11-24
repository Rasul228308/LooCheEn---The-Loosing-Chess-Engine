# Full run 1 report — 2026-11-24

Status: training complete, evaluation complete, arena complete. Inference and
search only; no promotion, no production pointer change.

Note on iter3: the first eval loaded `model_data/current_net_trained8_iter3.pth.tar`
(`23413c01...f800`), giving bogus CE 6.49-6.78. Tables use the correct
`diagnostics/human_only_run/model_data/current_net_b8c128_iter3.pth.tar`
(`cd47a2ba...b0597`). The mask was legal in both; the checkpoint was wrong.

## Run

| Item | Value |
|---|---|
| Pool rows | 26,417,420 |
| Optimizer steps | 206,000 |
| Resume point | 24,000 (crash checkpoint, SHA-256 `359bb7e8...de9569`) |
| Start | 2026-11-24T05:07:59+08:00 |
| End | 2026-11-24T07:55:40+08:00 |
| Wall | 2 h 47 m 41 s (10,061 s) |
| Average rate | 18.09 steps/s over 182,000 steps |
| Final checkpoint | `model_data/full1_iter1.pth.tar`, 10.5 MB |
| Final SHA-256 | `ed1655a6a12992ee5c5c38574a5301b6de10f6afc389a25a1bf3738e154918d6` |
| Milestones | 20 kept, `full1_step010000` ... `full1_step200000` |
| Probe CE | 2.381924 baseline -> 1.451075 at step 205,000 |

Resume sidecar: `model_data/full1_iter1.pth.tar.resume.pt`.

## Loader changes that made the run viable

- 512-row contiguous chunks, 512-chunk shuffle buffer (`BlockShuffleSampler`).
  This replaces the exact-uniform D6 order; registered as a deviation.
- Exact `pread` of chunk bytes with `POSIX_FADV_RANDOM`; this device reports
  `read_ahead_kb=8192`, and plain mmap over-read each 512 KB chunk by roughly
  100x.
- Lazy-pool resume no longer skips 21,998 batches when the block order restarts.
- Loader benchmark: 37.86 batches/s, 9,691 rows/s, PSS 3.5 GB, 3 major
  faults/s over 2,000 batches.

The proposed 8 steps/s gate over steps 28,000-32,000 did not trigger. The
earlier 15 steps/s gate was withdrawn before this relaunch.

## Evaluation (inference only)

Five frozen sets: `validation`, `account_validation`, `both_heldout`,
`api_eval` (casefold mask), `top_mover`. Lower CE is better.

| Set | full1 CE | iter235 CE | iter3 CE | pilotA CE |
|---|---:|---:|---:|---:|
| validation | 1.439963 | 2.421461 | 1.558792 | 1.504742 |
| account_validation | 1.446356 | 2.399697 | 1.571819 | 1.513012 |
| both_heldout | 1.459924 | 2.677174 | 1.582977 | 1.523753 |
| api_eval, casefold | 1.499767 | 2.342156 | 1.680368 | 1.590283 |
| top_mover | 1.409886 | 2.294234 | 1.615998 | 1.482735 |

Top-1 accuracy:

| Set | full1 | iter235 | iter3 | pilotA |
|---|---:|---:|---:|---:|
| validation | 0.511743 | 0.360088 | 0.472898 | 0.488549 |
| account_validation | 0.511887 | 0.363582 | 0.473121 | 0.490225 |
| both_heldout | 0.514976 | 0.349517 | 0.465942 | 0.486232 |
| api_eval, casefold | 0.496720 | 0.354666 | 0.441959 | 0.465481 |
| top_mover | 0.525172 | 0.362655 | 0.464853 | 0.499379 |

Top-5 accuracy and value CE:

| Set | full1 top5 | full1 value CE | pilotA top5 | pilotA value CE |
|---|---:|---:|---:|---:|
| validation | 0.835089 | 0.706920 | 0.815238 | 0.706602 |
| account_validation | 0.831775 | 0.707541 | 0.810349 | 0.703877 |
| both_heldout | 0.828099 | 0.788732 | 0.811550 | 0.768413 |
| api_eval, casefold | 0.829358 | 0.716119 | 0.800329 | 0.725845 |
| top_mover | 0.851680 | 0.677542 | 0.825566 | 0.689561 |

Legal mass and king-promotion detail. King rows are decision rows whose played
move is a king promotion; top-5 applies the legal-count > 5 rule.

| Set | Model | legal mass | king n | top-1 | top-5 | mean p |
|---|---|---:|---:|---:|---:|---:|
| validation | full1 | 0.996765 | 3,553 | 0.657191 | 0.985927 | 0.402385 |
| validation | pilotA | 0.997319 | 3,553 | 0.704475 | 0.990994 | 0.390981 |
| validation | iter235 | 0.995936 | 3,553 | 0.0 | 0.650155 | 1.07e-15 |
| api_eval casefold | full1 | 0.996056 | 3,122 | 0.671365 | 0.983024 | 0.408259 |
| api_eval casefold | pilotA | 0.996637 | 3,122 | 0.735746 | 0.988789 | 0.396356 |
| api_eval casefold | iter235 | 0.995117 | 3,122 | 0.0 | 0.606983 | 1.43e-13 |

iter235 has no king promotion under the encoding, so its king rank is never 1.

Where full1's king mass goes on validation: rank 1 2,335; rank 2 752;
rank 3-5 416; rank 6-10 43; rank >10 7; mean rank 1.585; mean played-move
probability 0.402. On the 1,218 wrong rows the argmax is another king
promotion in only 4.35%; the top-1 alternatives are ordinary moves (most
frequent actions 3568, 1159, 3860, 4079, 3714). On api_eval casefold:
1,026 wrong rows, mean rank 1.593, 5.07% another king promotion. King mass is
lost mostly to non-promotion moves.

`api_eval` exact-case: full1 CE 1.473446, top-1 0.507504, king top-1 0.685743.

## Arena (inference and search only)

Both matches: 200 games, 100 color-swapped pairs, 400 reads, tau 0.5 for the
first 8 plies, 120-fullmove cap, SPRT H0=0 / H1=8 Elo, alpha=beta=0.05
(A=+2.944, B=-2.944). The configured suite has 60 unique openings, not 100, so
all 60 were used and 40 openings repeat once.

| Match | W/D/L | Score | Elo | Wilson 95% (pairs) | LLR | SPRT |
|---|---|---:|---:|---|---:|---|
| full1 vs pilotA | 105/15/80 | 0.5625 | +43.7 | 0.465-0.656 | +0.523 | inconclusive |
| full1 vs iter235 | 103/13/84 | 0.5475 | +33.1 | 0.450-0.641 | +0.384 | inconclusive |

King-promotion games (available = at least one legal king promotion appeared):

| Match | played games | score | available games | score |
|---|---:|---:|---:|---:|
| full1 vs pilotA | 32 | 0.5625 | 100 | 0.5750 |
| full1 vs iter235 | 24 | 0.7500 | 90 | 0.6000 |

Both SPRT results are inconclusive at 200 games. Point estimates favor full1,
but pair-level Wilson intervals include 0.5. No promotion follows. iter235's
lower king count is expected: it cannot promote to a king under the new
encoding.

## Findings

full1 is best on every set; value CE ties pilot A; pilot A leads king top-1;
api casefold is lower than exact because its mask is larger (699,231 vs
238,904 rows).
## Artifacts

- Training log: `diagnostics/logs/full_run1_restart10.log`
- Monitor log: `diagnostics/logs/full_run1_restart10_monitor.log`
- ETA file: `diagnostics/logs/full_run1_eta.txt`
- Eval JSON: `diagnostics/logs/full_run1_eval.json` (iter3 rows superseded by
  the corrected table above)
- Eval log: `diagnostics/logs/full_run1_eval.log`
- King detail: `diagnostics/logs/full1_king_analysis.json`, SHA-256
  `ff79f1ea0778f7864b923567a06c9cd5fc79bf9d71b8ae61fbc6fc582693d791`
- Arena vs pilotA: `diagnostics/logs/arena_full1_vs_pilotA.json`, SHA-256
  `ac89c6fc192e0770d2ed66052b56c20d5dd03e4756e361128e01235fe6508dda`
- Arena vs iter235: `diagnostics/logs/arena_full1_vs_iter235.json`, SHA-256
  `ba9b8a68d2fa5e3f293c3ec161b5ca7772159002d02a9c43a616eae3a7af3fc2`
- Checkpoints: `model_data/full1_iter1.pth.tar` and 20 milestone files
## Caveats

- Block-shuffle order is a registered D6 deviation; coverage is exact, only
  order is block-local. Eval used `pilot_eval.py`; arena used
  `diagnostics/arena_full1.py`. No promotion, no pointer change.
- Builders were SIGSTOPped for run and arena. Resume hit the frozen `timeout`
  (rc=124, 2026-01), so the builder restarted as PID 951018; 2025-12 complete.
