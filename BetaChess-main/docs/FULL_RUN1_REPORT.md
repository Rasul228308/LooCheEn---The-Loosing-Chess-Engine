# Full run 1 report — 2026-11-24

Status: training complete, evaluation complete. Inference only; no arena, no
promotion, no production pointer change.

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
| validation | 1.439963 | 2.421461 | 6.541677 | 1.504742 |
| account_validation | 1.446356 | 2.399697 | 6.536691 | 1.513012 |
| both_heldout | 1.459924 | 2.677174 | 6.779878 | 1.523753 |
| api_eval, casefold | 1.499767 | 2.342156 | 6.553122 | 1.590283 |
| top_mover | 1.409886 | 2.294234 | 6.489919 | 1.482735 |

Top-1 accuracy:

| Set | full1 | iter235 | iter3 | pilotA |
|---|---:|---:|---:|---:|
| validation | 0.511743 | 0.360088 | 0.300380 | 0.488549 |
| account_validation | 0.511887 | 0.363582 | 0.297267 | 0.490225 |
| both_heldout | 0.514976 | 0.349517 | 0.277536 | 0.486232 |
| api_eval, casefold | 0.496720 | 0.354666 | 0.305159 | 0.465481 |
| top_mover | 0.525172 | 0.362655 | 0.311807 | 0.499379 |

Top-5 accuracy and value CE:

| Set | full1 top5 | full1 value CE | pilotA top5 | pilotA value CE |
|---|---:|---:|---:|---:|
| validation | 0.835089 | 0.706920 | 0.815238 | 0.706602 |
| account_validation | 0.831775 | 0.707541 | 0.810349 | 0.703877 |
| both_heldout | 0.828099 | 0.788732 | 0.811550 | 0.768413 |
| api_eval, casefold | 0.829358 | 0.716119 | 0.800329 | 0.725845 |
| top_mover | 0.851680 | 0.677542 | 0.825566 | 0.689561 |

Legal mass and king-promotion top-1:

| Set | full1 mass | full1 king top1 | pilotA mass | pilotA king top1 |
|---|---:|---:|---:|---:|
| validation | 0.996765 | 0.657191 | 0.997319 | 0.704475 |
| account_validation | 0.996825 | 0.660518 | 0.997363 | 0.719840 |
| both_heldout | 0.997109 | 0.595238 | 0.997450 | 0.619048 |
| api_eval, casefold | 0.996056 | 0.671365 | 0.996637 | 0.735746 |
| top_mover | 0.996026 | 0.665495 | 0.996591 | 0.723823 |

`api_eval` exact-case mask, for comparison: full1 CE 1.473446, top-1
0.507504, top-5 0.837504, value CE 0.721632, legal mass 0.995960, king top-1
0.685743.

## Findings

1. Full run 1 is the best policy model on every set: CE 1.410-1.500 and top-1
   0.497-0.525. It beats iter235 by about 0.95 CE and pilot A by 0.065-0.090.
2. Value CE is essentially tied with pilot A (full1 slightly better on two
   sets, slightly worse on three).
3. Pilot A remains better at king-promotion top-1 (0.70-0.74 vs 0.60-0.67).
   More king-promotion signal is the clearest remaining supervised gap.
4. API casefold scores are slightly lower than exact-case because the mask is
   larger (699,231 vs 238,904 rows); both are above pilot A.

## Artifacts

- Training log: `diagnostics/logs/full_run1_restart10.log`
- Monitor log: `diagnostics/logs/full_run1_restart10_monitor.log`
- ETA file: `diagnostics/logs/full_run1_eta.txt`
- Eval JSON: `diagnostics/logs/full_run1_eval.json`
- Eval log: `diagnostics/logs/full_run1_eval.log`
- Checkpoints: `model_data/full1_iter1.pth.tar` and 20 milestone files

## Caveats

- Block-shuffle order is a registered deviation from exact-uniform D6. Each
  row still appears exactly once per pass; only the order is block-local.
- Evaluation used `diagnostics/pilot_eval.py` with `PYTHONPATH=.`; no arena,
  no SPRT, no promotion, and `iter235` was not modified.
- Background monthly builds remained SIGSTOPped throughout and are still
  paused at the partial 2026-01 build.
