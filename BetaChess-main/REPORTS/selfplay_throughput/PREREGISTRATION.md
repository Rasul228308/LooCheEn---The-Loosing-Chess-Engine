# Self-play CPU/CUDA throughput — preregistration

Recorded before any throughput measurement: **2026-10-31T15:02:26Z**.

This file fixes the decision rule and analysis plan before results are seen.
The experiment itself is bounded and no-training; it does not modify weights,
production settings, search budgets, precision defaults, or Contract A.

## Question

For the tested single-worker self-play loop, is CUDA meaningfully faster than
CPU when the checkpoint, starting position, seed, search budget, batch size,
precision, and thread count are held fixed?

## Workload

- Checkpoint: `model_data/current_net_b8c128_iter236.pth.tar`
  (sha256 recorded in the run JSON; same bytes for every arm).
- Start: standard Antichess start position for every game.
- Search: native Rust MCTS + TT, self-play mode, `num_reads=64`.
- Batch size: 128.
- Game cap: 80 full moves (the production cap).
- Subtree reuse: 0.25; root noise and temperature use the production config.
- One worker; one process per run; no competing benchmark jobs.
- Warmup: one complete game per run, excluded from steady-state throughput.
- Measured: four complete games per run, after warmup.
- Five paired runs per device; order alternates by pair:
  `CPU,CUDA`, `CUDA,CPU`, `CPU,CUDA`, `CUDA,CPU`, `CPU,CUDA`.
- Within a pair, both devices use the same base seed and the same per-game
  seed sequence.
- Before the matrix, a CPU thread sweep (1, 2, 4) uses one warmup + two
  measured games per setting. The setting with the highest median steady-state
  plies/s is used for both devices. Exact tie -> lower thread count.

Precision is deliberately strict FP32 for this comparison: `float32` weights
and inputs, CUDA TF32 disabled (`matmul` and `cudnn`), cuDNN benchmark off,
`torch.set_float32_matmul_precision("highest")`. This is a controlled
experiment override, not a production-precision change. It makes the CUDA arm
conservative relative to the repository's current TF32-enabled CUDA defaults.

## Measurements

Primary: steady-state plies/s, computed as measured-game plies divided by the
wall time from the start of the first measured game through the end of the
last measured game. Startup, checkpoint load, model/device setup, and the
warmup game are excluded from this primary value but reported separately.

Also reported: games/hour, per-move latency median/p10/p90/spread, inference
calls and actual batch-size distribution, TT hits, subtree-reuse events,
per-game handle construction and fingerprint time/calls, game length,
termination mix, errors, setup time, and end-to-end wall time.

CUDA timing uses `torch.cuda.synchronize()` at the start and end of each move
boundary (CPU calls are no-ops) so the primary measurement is synchronized
wall-clock, not asynchronous kernel time. CUDA events, if used, are separate
diagnostics only.

## Decision rule (fixed before measurement)

Call CUDA **clearly and meaningfully better** only if all of the following hold:

1. **Practical effect:** median paired CUDA/CPU steady-state plies/s ratio is
   at least **1.20**.
2. **Uncertainty:** the lower bound of a 95% percentile bootstrap CI for the
   paired ratio is **greater than 1.05**. Resample the five pairs 10,000 times
   with a fixed bootstrap seed; use the 2.5th percentile.
3. **Consistency:** CUDA/CPU ratio exceeds **1.10** in at least **four of the
   five** paired runs.
4. **Latency:** CUDA median per-move latency is not worse than **1.10x** CPU,
   and CUDA p90 is not worse than **1.25x** CPU.
5. **Correctness:** zero illegal selected moves, zero unhandled errors, every
   game terminates by a rules outcome or the declared move cap, and the
   Contract A handle guard never reports a weight-generation failure.
6. **Workload comparability:** no termination category changes by more than
   **20 percentage points**, and median CUDA game length is not more than
   **1.25x** the CPU median. These are guardrails, not performance wins; if
   they fail, the result is workload-dependent/inconclusive even if raw
   throughput is higher.

If all six hold, implement the simple availability-based device policy:
`--device auto` selects CUDA when available, `--device cuda` requires CUDA and
fails clearly when unavailable, `--device cpu` forces CPU; resolve once at
startup and verify model/input placement. If any criterion fails, do not
implement automatic performance-based switching; report the result as
inconclusive or workload-dependent and propose a calibration/profile design
for review instead.

No per-move switching, duplicate CPU/GPU models, repeated weight transfer, or
production-pointer change is authorized by this experiment.
