# WSL vs Windows native performance diagnostic

Date: 2026-10-31 · HEAD: `e46604d` · Artifact: `wsl_perf_diag.json`

## TL;DR

The earlier "WSL is slower than Windows" comparison did **not** measure CUDA. Both
runs used CPU inference. `tools/benchmark_search_fast_path.py` builds `ChessNet()`
and never moves it to CUDA; `_make_infer` selects the device from
`params[0].device`, which is CPU. The same is true at the baseline commit
`b4ef8a6`, so the Windows numbers in `REPORTS/metrics.csv` are CPU numbers too.

Measured on the same host and the same script (only `ChessNet().cuda()` added):

| scenario (medians, ms) | Windows CPU (baseline) | WSL CPU | WSL CUDA | CUDA vs WSL CPU |
|---|---:|---:|---:|---:|
| forced / 64 / cold | 115.0 | 284.6 | 33.3 | 8.5x |
| forced / 64 / warm | 44.1 | 62.0 | 21.6 | 2.9x |
| few / 64 / warm | 88.4 | 237.7 | 27.1 | 8.8x |
| many / 64 / warm | 197.6 | 386.6 | 29.3 | 13.2x |
| many / 200 / warm | 732.2 | 1066.4 | 96.6 | 11.0x |
| forced / 64 / fast-path cold | 12.7 | 5.5 | 7.7 | 0.7x |
| forced / 64 / fast-path warm | 0.02 | 0.58 | 0.70 | 0.9x |

Reading: WSL CPU is typically 1.4-2.7x slower than the recorded Windows CPU
medians on sustained warm searches (one `forced`/200 row is 4.6x; one cold
`many`/200 row is 0.78x, i.e. WSL faster — the variance is real). WSL CUDA is
3-13x faster than WSL CPU, and 1.6-7.6x faster than the old Windows CPU medians.
The single-forward fast path is the exception: with batch size 1, CPU avoids the
H2D/D2H/launch cost and beats the GPU.

## Environment

- Host CPU: Intel Core i5-7500, 4 cores / 4 threads, reported 3401/3401 MHz.
- WSL2 kernel 6.18.54.1; 4 vCPUs, 16 GB; host 32 GB; Windows power plan Balanced.
- GPU: NVIDIA RTX 2070 8 GB, driver 560.94, CUDA 12.6, PyTorch 2.14.1+cu126,
  cuDNN 91002.
- `nvidia-smi` reports PCIe gen3 **x4** current (max x16 reported). Real
  limitation for transfers, but secondary here.

## Evidence

### 1. The benchmark is CPU-only

- `tools/benchmark_search_fast_path.py`, `main()`:
  `net = ChessNet(); net.eval()` — no `.cuda()`, no `.to(device)`.
- `search/native_search.py`, `_make_infer()`:
  `device = params[0].device if params else ...`; `next(net.parameters()).device`
  is `cpu`.
- The same code is present at `b4ef8a6`, the commit that produced
  `REPORTS/metrics.csv`.
- Consequence: `REPORTS/REPORT.md` describes the benchmark as "on CUDA"; that
  statement is wrong. A correction note was added there.

### 2. CPU is the bottleneck

CPU forward pass, ChessNet, batch 16, same host:

| threads | median | min |
|---:|---:|---:|
| 1 | 73.3 ms | 71.0 ms |
| 2 | 39.3 ms | 38.2 ms |
| 4 | 56.8 ms | 28.4 ms |

Four-thread OpenMP on a 4c/4t guest is unstable and slower than two threads in
the median. The search loop issues ~4 batch-16 forwards for a 64-read search, so
CPU inference alone costs 150-250 ms; that matches the observed 200-400 ms walls.
The GPU forward is ~5.9 ms wall for the same batch (see below), so the CPU path is
the reason the numbers are large, not CUDA.

### 3. GPU is healthy, not throttled

GPU forward (Chrome trace-free wall + CUDA event, seeded net, 30 reps):

| batch | wall median | CUDA event median | per sample |
|---:|---:|---:|---:|
| 1 | 5.62 ms | 4.73 ms | 5.62 ms |
| 4 | 5.94 ms | 4.89 ms | 1.49 ms |
| 16 | 5.91 ms | 4.89 ms | 0.37 ms |
| 64 | 9.51 ms | 8.08 ms | 0.15 ms |

CPU batch-16 forward: **62.2 ms** (4 threads). GPU is ~10x faster per batch once
transfers are included.

During the runs: SM 1410 MHz (max 2100), memory 6801 MHz, 45-55 W of a 175 W
limit, 9-29% utilization, no thermal/power throttle. The GPU is underutilized
because the batches are small and the CPU/Python search loop dominates. Kernel
launch overhead is 63 µs when synchronized per op, 9.4 µs when queued; that is the
~4.5 ms floor visible even for batch 1.

### 4. Cold rows also carry a Contract A confound

`init_ms` per fresh handle (cold mode):

| build | median init |
|---|---:|
| Windows CPU baseline | 0.15 ms |
| WSL CPU | 32.2 ms |
| WSL CUDA | 50.1 ms |

The Windows baseline predates Contract A. A fresh handle now hashes the model
(`_state_fingerprint`), which costs 30-50 ms and, for CUDA tensors, includes a
device-to-host copy over the x4 link. The cost is excluded from `wall_ms` by the
benchmark, but it perturbs CPU caches and leaves the GPU idle immediately before
the timed search, so cold medians are not comparable across the two code versions.

### 5. Variance is large

Identical `forced`/64/cold work in one WSL run ranged from 101 to 600 ms. The
unseeded random `ChessNet` changes the search tree, the host Windows desktop
shares the four physical cores, and the WSL vCPUs are scheduled by the host.
Medians over 12 repeats are noisy; single rows are not evidence.

## Root causes, ranked

1. **Measurement error (dominant):** the benchmark never used CUDA, so the
   WSL-vs-Windows table compares CPU inference against CPU inference. There is no
   CUDA regression to explain.
2. **WSL CPU overhead:** CPU-only inference on the 4c/4t i5-7500 is the real
   bottleneck. WSL2 vCPU scheduling, host Windows load, and 4-thread OpenMP
   oversubscription make sustained CPU inference typically 1.4-2.7x slower than
   native Windows (one 4.6x outlier, one 0.78x reversal). Two threads are faster
   than four in the median.
3. **Code-version confound:** Contract A adds a 32-50 ms fingerprint per fresh
   handle. The Windows baseline has no such cost.
4. **Benchmark noise:** unseeded weights, host contention, and a reported x4
   PCIe link add variance; the x4 link is secondary to the CPU bottleneck.
5. **GPU is not the problem:** clocks, power, and thermals are normal; utilization
   is low because the workload is small-batch and CPU-bound.

## Recommended fixes

- Fix the benchmark before using it for environment claims: add a `--device`
  flag (or `net = ChessNet().cuda()`), seed the weights, warm up per batch size,
  and time with CUDA events plus an explicit synchronize.
- For CPU arms on this host, set `torch.set_num_threads(2)`; do not compare a
  4-thread WSL run against a 4-thread Windows run without checking scaling.
- Keep `init_ms` out of the search comparison and, for cross-version comparisons,
  measure or bypass the Contract A fingerprint (or compare warm rows only).
- Re-run the matched benchmark on Windows with the same patched script before
  making any WSL-vs-Windows claim. The existing `REPORTS/metrics.csv` cannot
  support one.
- Correct the "CUDA" wording in `REPORTS/REPORT.md` (done in the same commit).

## Reproduction

From `BetaChess-main/` with the venv:

```bash
# CPU-only benchmark (as recorded)
python tools/benchmark_search_fast_path.py > /tmp/bench_cpu.csv

# CUDA variant: one-line patch, then run
sed 's/net = ChessNet()/net = ChessNet().cuda()/' \
  tools/benchmark_search_fast_path.py > /tmp/bench_cuda.py
PYTHONPATH=. python /tmp/bench_cuda.py > /tmp/bench_cuda.csv

# GPU microbench and thread scaling
PYTHONPATH=. python REPORTS/tt_clock_fix/wsl_diag/gpu_microbench.py
PYTHONPATH=. python REPORTS/tt_clock_fix/wsl_diag/warm_diag.py
PYTHONPATH=. python REPORTS/tt_clock_fix/wsl_diag/net_shape_diag.py
```

No training, arena, production-pointer, encoding, or architecture change was
made. Diagnostics only.
