# Corrected native-search benchmark: Windows/WSL, CPU and CUDA

Date: 2026-10-31 · Measured at `b3de34e` plus this commit's benchmark-only files ·
Artifacts: `benchmark_corrected.json`, `fingerprint_overhead.json`,
`plots/corrected_*.png`

## TL;DR

The historical benchmark was **CPU-only on every platform**. It never moved
`ChessNet` to CUDA, so it was not a Windows-CUDA-versus-WSL-CUDA comparison.
The Windows rows in `REPORTS/metrics.csv` are CPU rows too.

A corrected four-arm run used the same checkpoint bytes, the same native source,
explicit device/thread settings, and matched search work. Under those controls:

- CUDA completed multi-read searches faster than CPU: cold 64-read medians were
  2.5–4.6x lower and cold 200-read medians 2.6–5.0x lower.
- Windows CPU cold medians were 2–16% lower than WSL CPU in the selected run;
  reuse was mixed and p10–p90 ranges overlap. This is far smaller than the old
  1.4–2.7x claim.
- The single-evaluation fast path was effectively device-independent, at
  6.6–8.2 ms cold and 0.60–0.85 ms warm across all four arms.
- CUDA setup and first-search latency were higher because device placement and
  first-use preflight dominate; this is separate from steady search time.
- The old “575–630 ms handle construction” was one-time configuration/resource
  plan resolution, not Contract A. The real per-handle fingerprint is about
  26–28 ms on CPU and 47–59 ms on CUDA, and is included in cold `full_ms`.

Unsupported causes from the old report — WSL scheduling, PCIe x4, fingerprint
cost as the dominant gap — are not retained as conclusions. They were not
isolated by these measurements.

## Correction table

| Old claim | Valid interpretation | Replacement measurement |
|---|---|---|
| Windows CUDA vs WSL CUDA benchmark | Script never called `.cuda()`; both sides were CPU | Four matched arms: WSL CPU, Windows CPU, WSL CUDA, Windows CUDA |
| WSL CPU 1.4–2.7x slower than Windows CPU | One unseeded old-code run; no matched work or thread sweep | Selected cold medians favored Windows by 2–16% (e.g. 64-read forced 88.6 WSL vs 85.8 Windows ms, 64-read few 151.5 vs 137.2 ms, 200-read many 524.9 vs 496.0 ms); reuse was mixed; spreads overlap |
| CUDA 8.5–13.2x faster than WSL CPU | Old warm rows, different code/weights/threads; not matched | Cold multi-read: 2.5–4.6x at 64 reads, 2.6–5.0x at 200 reads |
| 4 threads are unstable and slower than 2 | One old microbenchmark, no matched sweep | WSL CPU best at 2 threads (121.4 ms); Windows CPU best at 4 threads (117.3 ms). Choice is environment-specific |
| Contract A adds 32–50 ms per fresh handle; cold rows not comparable | Old artifact charged first `_params()` resolution to construction | `_params()` first resolution 652.1 ms, measured separately; mock handle construction 0.256 ms first / 0.09 ms steady; real fingerprint 26–28 ms CPU, 47–59 ms CUDA |
| PCIe x4 and WSL scheduling cause the slowdown | Not measured; link state alone does not establish causality | No consistent WSL CPU penalty in matched medians; transfer/scheduling effects were not isolated, so no cause is assigned |

## Method

Benchmark: `tools/benchmark_search_corrected.py`.

Controls:

- `--device` accepts `cpu`, `cuda`, or `cuda:N`. A missing CUDA runtime, an
  unavailable device, or an out-of-range index fails immediately.
- `--checkpoint` must exist and is loaded with `map_location="cpu"` and
  `weights_only=True`. The same file bytes are used in every arm.
- `--seed`, `--threads`, `--batch-size`, `--reads`, `--repeats`, `--warmup`,
  `--modes`, and `--label` are explicit. `workers=1`.
- Device placement is asserted after moving the model: model parameters, the
  input tensor, and all three outputs must be on the requested device.
- The recorder stores platform, Python, PyTorch, CUDA/cuDNN, dtype, precision
  flags, thread counts, worker count, CPU count, checkpoint path/sha256/size,
  native-extension path/sha256/size, git revision/status, and the command.
- CUDA arms call `torch.cuda.synchronize()` immediately before and after each
  timed search. The primary measurement is host wall time. CUDA events are used
  only by the separate `--gpu-diag` forward-pass diagnostic.
- The CPU thread sweep predates that synchronization wrapper, which is a no-op
  when `device.type == "cpu"`; the selected CPU search arms were rerun with the
  final script.

Timing boundaries:

- **model/device setup**: `ChessNet` construction, checkpoint load, `.to(device)`,
  placement preflight, then first `_params()` config/resource-plan resolution.
- **handle construction**: `NativeSearchHandle`, including Contract A fingerprint
  and native tree/TT allocation.
- **cold search**: fresh handle/tree/TT per repeat, no warmup for the scenario.
- **fresh_tree**: warm runtime only; a throwaway handle performs the warmup
  searches, but every timed repeat gets a fresh handle/tree/TT.
- **reuse**: one handle, warmup searches, then repeated searches of the same
  root with retained tree/TT.
- **full cycle**: `handle_ms + search_ms` for fresh handles.
- **first cold end-to-end**: total setup + first cold handle + first cold search.

Search medians exclude setup by construction. `full_ms` and the end-to-end row
keep handle/fingerprint cost visible. Warmup is two searches for
`fresh_tree`/`reuse`; cold has none. A fresh handle has an empty TT; reset is
checked by identical fresh-repeat signatures, not by requiring zero TT hits,
because one search can contain internal transposition hits.

## Environment and checkpoint

| arm | platform | Python / torch | device | threads | native extension sha256 |
|---|---|---|---|---:|---|
| wsl-cpu-t2 | WSL2 6.18.54.1, 4 vCPU | 3.14.4 / 2.14.1+cu126 | cpu | 2 | `ef08a137…70166d` |
| windows-cpu-t4 | Windows 10 19045 | 3.14.0 / 2.12.1+cu126 | cpu | 4 | `5702b849…be3443` |
| wsl-cuda | WSL2 6.18.54.1, 4 vCPU | 3.14.4 / 2.14.1+cu126 | cuda:0 RTX 2070 | 2 | `ef08a137…70166d` |
| windows-cuda | Windows 10 19045 | 3.14.0 / 2.12.1+cu126 | cuda:0 RTX 2070 | 2 | `5702b849…be3443` |

Both extensions were built from the same `native_core` source. The Windows
build was loaded through an overlay path, not installed into global
site-packages. Windows ran the script from the shared WSL tree; its JSON has null
git fields because git was unavailable from the UNC working directory. The WSL
arms recorded source revision `b3de34e` (dirty with these benchmark files).
Checkpoint sha256:
`e8a95bed14796e712a683ada422106b419ee2a4797023322bbd31763507c3641`
(11,044,407 bytes, seed 0). Reloading those bytes twice produced the same state
fingerprint:
`6fb5e373e4ed46aa5b81ba571ebb84292f844d16e7ec50113c04cb88ba3322ff`.
Model: 166 tensors, 2,748,385 parameters, float32.

CUDA precision: cuDNN benchmark `false`, cuDNN TF32 allowed `true`, matmul TF32
`false`, `float32_matmul_precision="highest"`. These flags were identical in
both CUDA arms.

## Setup and first-search cost

Medians or single setup measurements, milliseconds:

| arm | model setup | params resolution | total setup | handle med. | first cold end-to-end |
|---|---:|---:|---:|---:|---:|
| WSL CPU t2 | 94.9 | 219.9 | 314.8 | 28.7 | 440.5 |
| Windows CPU t4 | 235.1 | 200.4 | 435.5 | 27.9 | 555.5 |
| WSL CUDA t2 | 702.3 | 12.6 | 714.9 | 51.3 | 821.5 |
| Windows CUDA t2 | 719.9 | 32.4 | 752.3 | 48.2 | 842.5 |

CUDA model setup includes device move and placement preflight:
WSL 243.4 + 373.2 ms, Windows 202.4 + 301.5 ms. Windows CPU model setup includes
a slower checkpoint load (163.7 ms vs 60.9 ms WSL). The preflight is a first-use
CUDA cost, so setup is reported separately from steady search.

## Search results

Medians with p10–p90 in brackets, milliseconds. Normal path, 12 repeats,
`workers=1`, selected thread count per arm.

### 64 reads

| scenario / mode | WSL CPU t2 | Windows CPU t4 | WSL CUDA | Windows CUDA |
|---|---:|---:|---:|---:|
| forced / cold | 88.6 [84.2, 100.8] | 85.8 [81.0, 91.3] | 33.9 [30.9, 41.4] | 34.5 [32.1, 39.6] |
| forced / reuse | 59.8 [15.3, 84.1] | 53.4 [15.5, 69.2] | 18.8 [13.0, 33.0] | 23.1 [12.8, 34.3] |
| few / cold | 151.5 [146.8, 202.4] | 137.2 [134.2, 169.1] | 47.8 [40.3, 57.9] | 41.8 [38.6, 48.0] |
| few / reuse | 77.9 [67.0, 110.3] | 74.4 [65.4, 103.7] | 32.4 [26.1, 45.9] | 33.2 [27.8, 35.7] |
| many / cold | 181.7 [169.6, 245.7] | 157.1 [150.7, 164.9] | 39.8 [37.8, 43.6] | 41.7 [39.9, 44.7] |
| many / reuse | 162.2 [158.4, 169.1] | 148.8 [143.2, 162.3] | 29.7 [27.0, 34.7] | 30.8 [28.9, 35.8] |

Cold full cycle (`handle + search`) medians: WSL CPU 117.6 / 179.3 / 210.9 ms;
Windows CPU 114.0 / 165.6 / 184.7 ms; WSL CUDA 84.4 / 104.7 / 91.3 ms;
Windows CUDA 81.0 / 95.2 / 91.3 ms for forced / few / many.

### 200 reads

| scenario / mode | WSL CPU t2 | Windows CPU t4 | WSL CUDA | Windows CUDA |
|---|---:|---:|---:|---:|
| forced / cold | 263.5 [258.3, 283.9] | 254.5 [248.8, 294.3] | 96.4 [90.3, 115.5] | 97.5 [95.0, 117.4] |
| forced / reuse | 49.3 [16.8, 98.3] | 78.3 [21.9, 179.0] | 43.7 [18.9, 58.9] | 41.4 [15.4, 66.8] |
| few / cold | 363.5 [355.7, 373.1] | 355.0 [343.4, 375.3] | 101.0 [94.5, 116.0] | 105.4 [100.8, 111.1] |
| few / reuse | 153.2 [68.6, 220.7] | 179.4 [71.1, 237.0] | 81.5 [49.7, 87.1] | 89.7 [72.3, 96.3] |
| many / cold | 524.9 [513.3, 536.5] | 496.0 [484.2, 520.3] | 105.6 [94.7, 127.4] | 111.7 [104.0, 118.4] |
| many / reuse | 479.9 [413.5, 531.0] | 451.9 [406.9, 499.5] | 94.7 [89.9, 104.7] | 101.0 [97.2, 111.6] |

Fresh-tree medians are in `benchmark_corrected.json`; they use a fresh handle per
timed repeat after warm runtime, unlike cold, which has no scenario warmup.

### Fast path (forced, 64 reads)

| mode | WSL CPU | Windows CPU | WSL CUDA | Windows CUDA |
|---|---:|---:|---:|---:|
| cold | 7.84 | 7.91 | 6.64 | 8.02 |
| reuse | 0.60 | 0.77 | 0.62 | 0.78 |

The fast path issues one inference call on batch size 1; warm reuse has zero
inference calls and one TT hit in every arm. At 200 reads the cold/warm medians
were 7.97/0.70, 8.21/0.85, 7.95/0.62, and 7.83/0.82 ms in the same column order.

## Matched work and counters

All eight matched-work keys (forced/few/many × 64/200 × normal/fast) have
identical counters and best actions for cold and fresh-tree searches across all
four environments. `all_matched_work=true`; every fresh-repeat signature was
identical; reuse was observed in every arm; every run reported `checks_ok=true`.

Examples at 64 reads (cold NN evaluations / simulations / TT hits / actual
batch sizes): forced 27 / 64 / 0 / `[1, 5, 15]`; few 53 / 64 / 0 /
`[1, 5, 15, 16]`; many 64 / 64 / 0 / `[1, 15, 16]`. Reuse: forced 5 / 64 / 59,
few 24 / 64 / 40, many 62 / 64 / 2. At 200 reads cold NN evaluations were
82 / 127 / 200 and reuse 7.5 / 35.5 / 182. The full per-row batch lists are in
the aggregate. Best actions were identical across environments (64-read
examples: forced 838, few 4400, many 130).

Checks embedded in each JSON:

- requested device equals actual model/input/output device;
- checkpoint reload is repeatable and the file hash matches;
- requested threads/workers are the recorded values;
- requesting `cuda:9999` fails with
  `requested 'cuda:9999' but only 1 CUDA device(s) are visible`;
- cold and fresh-tree matched work agree;
- fresh-repeat signatures agree;
- reuse shows TT reuse or fewer NN evaluations.

There is no benchmark check that would hide fingerprint work: `handle_ms` is
timed, `full_ms` includes it, and the end-to-end row includes total setup.

## Fingerprint timing discrepancy

The old `fingerprint_overhead.py` reported construction at roughly 575–630 ms
and implied Contract A hashing caused it. The updated script resolves
`_params()` outside the construction boundary and measures first resolution
separately: **652.1 ms** (it varied across runs). Construction itself is
**0.256 ms first / 0.09 ms steady** for a mock tensor set; direct fingerprint
timing is 0.07–0.12 ms there. The old figure was a one-time config/resource-plan
cost, not per-handle hashing.

On the real 166-tensor network, `_state_fingerprint` takes **26.1–28.0 ms on
CPU** and **47.2–59.1 ms on CUDA**; real handle construction is **27.4–28.3 ms
CPU** and **50.2–57.5 ms CUDA**, consistent with the fingerprint plus native
allocation. Unchanged-model checks cost 0.41–1.76 ms per search; an identical
reload rehash costs 0.45 ms; the versionless content-hash fallback costs
0.61–0.72 ms. Contract A was not weakened, no check was removed, and no
fingerprint cache was added.

## Observations versus proposed explanations

Observed:

- CUDA cold medians are lower than CPU for every multi-read scenario, by
  2.5–4.6x at 64 reads and 2.6–5.0x at 200 reads.
- Windows CPU cold medians are 2–16% lower than WSL CPU in this run. Reuse is
  mixed: WSL is lower on 200-read forced and few, Windows is lower on the
  64-read reuse rows and 200-read many. Several rows overlap at p10–p90.
- Fast-path cold times are nearly identical across CPU and CUDA, while warm
  fast-path times are sub-millisecond.
- CUDA total setup and first-search end-to-end are higher than CPU; the steady
  search advantage remains.
- The selected CPU thread count differs: WSL 2 threads (t1 190.7, t2 121.4,
  t4 153.4 ms cold aggregate); Windows 4 threads (t1 214.3, t2 133.1,
  t4 117.3 ms).

Proposed explanations, not established as causes:

- The GPU advantage on multi-read searches is consistent with amortizing one
  H2D/D2H round trip over larger evaluator batches; the batch-size-1 fast path
  cannot amortize it.
- The CUDA setup delta is consistent with lazy CUDA context/module creation and
  first transfer/preflight, but that was not instrumented separately.
- CPU-arm differences are small enough relative to spread that they should not
  be assigned to WSL scheduling without a controlled, isolated experiment.
  PCIe link width was not varied and is not used here as an explanation.

## Superseded historical table

Retained as historical context only. It cannot support environment claims: it
was CPU-only on both sides, used unseeded weights, and predates the corrected
timing boundaries.

| scenario (medians, ms) | Windows CPU (baseline) | WSL CPU | WSL CUDA |
|---|---:|---:|---:|
| forced / 64 / cold | 115.0 | 284.6 | 33.3 |
| forced / 64 / warm | 44.1 | 62.0 | 21.6 |
| few / 64 / warm | 88.4 | 237.7 | 27.1 |
| many / 64 / warm | 197.6 | 386.6 | 29.3 |
| many / 200 / warm | 732.2 | 1066.4 | 96.6 |
| forced / 64 / fast-path cold | 12.7 | 5.5 | 7.7 |
| forced / 64 / fast-path warm | 0.02 | 0.58 | 0.70 |

Historical artifacts `wsl_perf_diag.json` and the old diagnostic notes are kept
for provenance. Use `benchmark_corrected.json` for current comparisons.

## Reproduction

From `BetaChess-main/`:

```bash
# WSL CPU (selected t2)
/home/youpiter/work/venv/bin/python tools/benchmark_search_corrected.py \
  --checkpoint /tmp/opencode/betachess_bench/checkpoint.pt \
  --device cpu --threads 2 --reads 64,200 --repeats 12 --warmup 2 \
  --label wsl-cpu --json /tmp/opencode/betachess_bench/wsl_cpu.json

# WSL CUDA (selected t2, separate GPU diagnostic)
/home/youpiter/work/venv/bin/python tools/benchmark_search_corrected.py \
  --checkpoint /tmp/opencode/betachess_bench/checkpoint.pt \
  --device cuda --threads 2 --reads 64,200 --repeats 12 --warmup 2 \
  --gpu-diag --label wsl-cuda --json /tmp/opencode/betachess_bench/wsl_cuda.json

# CPU thread sweep
for t in 1 2 4; do
  /home/youpiter/work/venv/bin/python tools/benchmark_search_corrected.py \
    --checkpoint /tmp/opencode/betachess_bench/checkpoint.pt \
    --device cpu --threads "$t" --reads 64 --repeats 6 --warmup 1 \
    --label "wsl-cpu-t$t" --json "/tmp/opencode/betachess_bench/sweep_wsl_cpu_t$t.json"
done

# Aggregate and plots
/home/youpiter/work/venv/bin/python REPORTS/tt_clock_fix/benchmark_corrected_aggregate.py \
  --input-dir /tmp/opencode/betachess_bench --out-dir REPORTS/tt_clock_fix

# Fingerprint boundary check
/home/youpiter/work/venv/bin/python REPORTS/tt_clock_fix/fingerprint_overhead.py \
  > REPORTS/tt_clock_fix/fingerprint_overhead.json
```

Windows arms use the same script with `--device cpu --threads 4` or
`--device cuda --threads 2` and the Windows extension overlay; see the aggregate
`environment.command` fields for the exact invocations. `--self-test` also runs
the device/checkpoint/check failure paths without a full matrix.

## Plots and aggregate

- `benchmark_corrected.json`: environments, setup, checks, 64/200 summaries,
   matched work, thread sweeps, fingerprint section.
- `plots/corrected_cold_64.png`: cold medians and spread, 64 reads.
- `plots/corrected_reuse_64.png`: reuse medians and spread, 64 reads.
- `plots/corrected_setup_breakdown.png`: setup components and first search.
- `plots/corrected_cpu_thread_sweep.png`: CPU thread sweep.

## Proposed next experiment: no-training self-play throughput

Not launched under this task. A short, controlled experiment would measure
frozen-model self-play throughput without training, an arena, or production
pointer changes:

- Same checkpoint hash and native build; fresh process per arm; seed fixed.
- Arms: WSL CPU with the selected thread count, Windows CPU with its selected
  thread count, WSL CUDA, Windows CUDA if available (otherwise unmeasured).
- Fixed opening set, fixed game count or ply budget, identical player count and
  inference batch setting; no gradients, no optimizer, no model updates.
- Warm up two games, then measure five independent runs; report synchronized
  wall time, games/hour, positions/s, NN calls, actual batch sizes, TT reuse,
  and matched position counts. Report medians and spread; fail on device or
  checkpoint mismatch.
- Keep competing builds and agents paused during the runs. Treat any throughput
  difference as an observation until transfer, scheduling, and batching are
  measured separately.
