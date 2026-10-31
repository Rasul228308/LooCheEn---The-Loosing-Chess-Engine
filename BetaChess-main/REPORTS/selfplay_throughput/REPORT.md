# CPU vs CUDA self-play throughput (bounded, no training)

**Decision: CUDA is clearly and meaningfully better for the tested self-play
workflow. Implemented the availability-based device policy.**

- Scope: native MCTS self-play, 64 reads, batch 128, one worker/process,
  standard Antichess start, checkpoint `current_net_b8c128_iter236`.
- The policy selects where neural inference runs. Rust board rules, move
  generation, MCTS, and TT remain on CPU.
- This is not evidence for training or every evaluation workload.

## Pre-registration and decision rule

Written before any throughput measurement:
[`PREREGISTRATION.md`](PREREGISTRATION.md), 2026-10-31T15:02:26Z, sha256
`ae29f906435708b8ea7ef2fb24287a0808ebf01d0d3cd0109097558d42866ccc`.

CUDA was called clearly better only if **all** held:

1. paired median CUDA/CPU steady plies/s ratio >= **1.20**;
2. 95% percentile-bootstrap lower bound > **1.05** (5 pairs, 10,000 resamples);
3. ratio > **1.10** in at least **4/5** pairs;
4. CUDA median move latency <= **1.10x** CPU and p90 <= **1.25x**;
5. zero illegal moves/errors, all games rules-or-cap terminated, Contract A intact;
6. termination-category shift <= **20 percentage points**, median game length
   <= **1.25x** CPU.

## Workload and controls

| Control | Value |
|---|---|
| Checkpoint bytes | `model_data/current_net_b8c128_iter236.pth.tar` |
| Checkpoint sha256 | `ed1a4c6447b76338ba2dbb8aee18796858bcdc6b3e0e4a60d00f95d16ba4398b` |
| State fingerprint | `026e36f47384bdeb3ff9f955936e8b63c99da25e2022cba7ed63551090aeb5d5` |
| Start / book | standard Antichess start, book disabled |
| Search | native MCTS self-play, 64 reads, batch 128 |
| Game cap / reuse | 80 fullmoves, subtree reuse 0.25 |
| Temperature / noise | production self-play 1.0 for 12 moves; root noise enabled |
| Precision | FP32; TF32 matmul off, cuDNN TF32 off, cuDNN benchmark off, matmul precision `highest` |
| Workers / threads | 1 process, 1 inference worker, 2 Torch threads (both devices) |
| Seeds | 5 pairs, same seeds for CPU/CUDA within a pair |
| Warmup / measured | 1 warmup game excluded, then 4 measured games/run |
| Ordering | CPU,CUDA / CUDA,CPU / CPU,CUDA / CUDA,CPU / CPU,CUDA |

CPU thread sweep (1 warmup + 2 games each, 64 reads):

| Threads | plies/s | games/hour |
|---:|---:|---:|
| 1 | 16.59 | 1,231.6 |
| **2** | **24.97** | **1,563.5** |
| 4 | 19.22 | 1,064.8 |

Threads 2 gave the highest median steady plies/s and were used for both arms.

Environment: WSL2 Linux, Python 3.14.4, PyTorch 2.14.1+cu126, CUDA 12.6,
Intel i5-7500 (4 logical/4 physical), 16 GB RAM, NVIDIA RTX 2070 8 GB.
Native extension: `betachess_native.abi3.so`, sha256
`bee3adb76e4c772c32e3a51ad1bceb518b0fdb48f609e1d5901c49ac16078dda`,
785,784 bytes, built with `maturin build --release` from the task source.
Source base revision at run time: `2a48743c74f30af2e580b5b77b422dd54127eb62`
plus only the task-owned changes committed as `c9aec6d`; the raw provenance
correctly records `2a48743-dirty`.

## Throughput and latency by pair

Steady-state = measured games only; setup and the excluded warmup are not in
these rates. Latency is per move, CPU/CUDA synchronized at the benchmark
boundary for CUDA.

| Pair | CPU plies/s | CUDA plies/s | CUDA/CPU | CPU games/h | CUDA games/h | CPU med/p90 ms | CUDA med/p90 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 27.48 | 64.63 | 2.35x | 1,735.6 | 4,081.7 | 25.76 / 65.89 | 14.76 / 18.76 |
| 1 | 28.17 | 64.76 | 2.30x | 1,616.0 | 3,715.2 | 25.88 / 62.49 | 14.51 / 18.77 |
| 2 | 28.97 | 65.30 | 2.25x | 1,610.8 | 3,630.6 | 27.23 / 61.10 | 14.52 / 18.74 |
| 3 | 27.10 | 65.41 | 2.41x | 1,408.9 | 3,400.2 | 33.11 / 66.03 | 14.63 / 18.53 |
| 4 | 25.54 | 64.59 | 2.53x | 1,281.6 | 3,240.7 | 33.35 / 74.80 | 14.64 / 19.12 |
| **median** | **27.10** | **64.76** | **2.35x** | **1,610.8** | **3,630.6** | **27.23 / 65.89** | **14.63 / 18.76** |

Bootstrap paired ratio: **2.352x**, 95% CI **[2.254, 2.529]**, 10,000
resamples, seed `20261031`; all 5 pairs exceeded 1.10x. CUDA latency ratios
were **0.537** (median) and **0.285** (p90).

## Work, cache, and overhead

Both arms performed exactly the same search work:

- 20 measured games per arm, 1,302 plies each;
- 2,317 inference calls, 13,668 evaluated positions, mean 5.9 positions/call;
- actual batch histogram identical: max 38; batch 1 = 1,406 calls (60.7%),
  2-4 = 208, 5-8 = 91, 9-16 = 230, 17-32 = 378, 33+ = 4;
- TT hits = **0** in both arms at 64 reads; subtree reuse = **267** successful
  promotions per arm (0.205/ply), identical;
- one handle per game: 20 handles/arm, 20 Contract A fingerprint calls/arm.

| Cost | CPU | CUDA |
|---|---:|---:|
| Setup median | 300.1 ms | 711.6 ms |
| Handle construction, per run / per handle | 112.4 / 27.4 ms | 200.6 / 49.5 ms |
| Fingerprint, per run / per handle | 109.5 / 27.4 ms | 197.8 / 49.5 ms |
| Warmup game median | 3,240 ms | 1,118 ms |
| Measured 4 games median | 8,940 ms | 3,966 ms |
| End-to-end median (setup + warmup + measured) | 12,735 ms | 5,781 ms |

CUDA pays roughly 412 ms more setup and about 22 ms more fingerprint time per
handle on this host, but its steady-state advantage is large enough that the
median 4-game end-to-end time is still **2.20x lower**. Fingerprint cost is
included in handle/end-to-end timings; it was not hidden or cached.

## Correctness, game shape, and errors

- All 20 games per arm completed; no illegal moves, exceptions, or Contract A
  failures. All aggregate checks `ok`.
- Game lengths were identical between arms (same paired seeds): median 66,
  range 45-91 plies. No game hit the 80-fullmove cap.
- Termination mix identical: 30% white wins, 70% black wins; 0.0 percentage
  point shift. Result mix: 6 white / 14 black in both arms.
- Matched-work signatures were identical across all five pairs.

## Decision

All pre-registered criteria passed:

| Criterion | Observed | Pass |
|---|---|---:|
| Median ratio >= 1.20 | 2.35x | yes |
| Bootstrap lower bound > 1.05 | 2.254x | yes |
| >1.10x in >= 4/5 pairs | 5/5 | yes |
| Median latency <= 1.10x | 0.537x | yes |
| p90 latency <= 1.25x | 0.285x | yes |
| Correctness | all checks | yes |
| Termination shift <= 20 pp | 0.0 pp | yes |
| Median game length <= 1.25x | 1.00x | yes |

The result supports a simple availability-based policy, not a runtime
scheduler. The experiment does not isolate transfer/setup from forward-pass
cost, and the 60.7% batch-1 share shows that the win is not limited to large
batches. It does not support claims about WSL scheduling or PCIe.

## Implemented policy

Commit **`4c06455`** — `feat(device): add availability-based self-play device policy`.

- `--device auto`: CUDA when available, otherwise CPU.
- `--device cpu`: explicitly CPU.
- `--device cuda` / `cuda:N`: require that device; fail with a clear error if
  unavailable or out of range.
- Resolved once at startup; model stays resident; requested/resolved device is
  logged; model parameter/buffer placement is verified.
- CUDA availability is only a selection condition. Runtime CUDA/OOM errors are
  not caught and converted to CPU.
- Rust board rules, move generation, MCTS, and TT are unchanged and stay on CPU.
- No production launch settings, checkpoints, budgets, weights, precision, or
  pointers changed.

Focused policy tests: `tests/test_device_policy.py` (10 tests) cover auto,
forced CPU, unavailable/out-of-range CUDA failure, placement verification,
input placement, and no runtime fallback.

## Tests and commits

| Commit | Change |
|---|---|
| `c9aec6d` | experiment tool, read-only native reuse counter, preregistration, aggregate, plots |
| `4c06455` | availability-based device policy and focused tests |
| `e12a89e` | LF pre-commit hook repair documentation (separate maintenance change) |

- `cargo test --release`: **38 passed**.
- Focused Python: **54 passed** — `test_device_policy.py` (10),
  `test_tt_clock_reuse.py` (9), `test_native.py` (18),
  `test_evaluator_generation.py` (17).
- `pre-commit run --files ...`: ruff hook passed; task commits used the hook,
  not `--no-verify`. The local hook was regenerated with
  `pre-commit install --overwrite --install-hooks`; `.git/hooks` is untracked,
  so `e12a89e` records the repair procedure.
- Benchmark checks: device placement, unavailable-device failure, strict FP32,
  expected game count, zero errors/illegal moves, one handle/game, reuse
  counter available, and batch sums all passed in every run.

## Artifacts and reproduction

- [`aggregate.json`](aggregate.json) — aggregate metrics and provenance.
- [`plots/throughput.png`](plots/throughput.png) — paired steady throughput.
- [`plots/latency.png`](plots/latency.png) — paired median/p90 latency.
- [`plots/batch_distribution.png`](plots/batch_distribution.png) — actual batch sizes.
- [`plots/startup.png`](plots/startup.png) — startup vs steady cost.
- [`make_plots.py`](make_plots.py) — regenerates the PNGs.

```bash
python tools/benchmark_selfplay_throughput.py matrix \
  --pairs 5 --games 4 --warmup-games 1 \
  --out-dir /tmp/opencode/selfplay_throughput
```

## Limitations

- One WSL2 host, one RTX 2070, one 4-vCPU CPU; not a Windows or multi-GPU study.
- 64 reads, batch 128, 4 measured games/run, 5 pairs; production uses larger
  read budgets and multiple workers, so this result does not establish the same
  ratio there.
- TT hits were zero at 64 reads; subtree reuse was measured, but TT-hit
  behavior at production budgets was not re-tested here.
- The benchmark measures full self-play moves including Python bookkeeping,
  handle/fingerprint cost, and synchronized device boundaries. It does not
  decompose transfer time.
- Policy scope is the tested self-play workflow. Training, arena/evaluation,
  and other inference workloads require their own measurement before relying
  on the same ratio.
