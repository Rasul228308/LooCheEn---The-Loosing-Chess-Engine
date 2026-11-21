# Human-only shard pipeline

Status: implemented 2026-11-21. Mirrors the self-play shard flow
(`data_generation/writer.py` + `readers.py`) but stores states compactly and
memmaps them so the pool is a sliding window, never a full in-RAM copy.

## Why this replaced the full-corpus loader

The first loader parsed the whole P1 corpus into RAM as float32 CHW
(`3,866,847 x 16 x 8 x 8 x 4 B = 15.8 GB`) and then `np.stack` made a second
copy (peak ~31.6 GB). On a 24.5 GiB VM that was killed by the OOM killer.

## Storage format

One directory per pool (`train_shards_u8/`), all files written by
`beta_chess/human_shards.py::build_shards`:

| File | Dtype / shape | Bytes/row | Notes |
|---|---|---|---|
| `states.npy` | uint8 (N,16,8,8) CHW | 1,024 | memmap; ch14 = round(clamp(halfmove/100)·255), all others 0/1 |
| `legal_indices.npy` | int64 CSR | ~80 | legal-action CSR, same layout as policy |
| `legal_row_ptr.npy` | int64 (N+1) | small | |
| `moves.npy` | int64 | 8 | `encode_action` of the played move |
| `values.npy` | float32 | 4 | WDL from side-to-move (+1/0/-1) |
| `policy_weights.npy` | float32 | 4 | rating×length×speed |
| `value_weights.npy` | float32 | 4 | reliability × lambda_h |
| `sources.npy` | int8 | 1 | 6 = human |
| `manifest.json` | json | — | rows, capacity, seen, illegal, inputs, sha256 |

P1 train: 3,866,847 rows → **3.96 GB on disk**, vs 15.8 GB float32 in RAM.

Channel 14 is dequantized per item in `BoardData.__getitem__`
(`x[14] /= 255.0`), so the model still sees the float convention.

## Pipeline

1. **Build (one-time, ~14 min):**
   ```bash
   cd BetaChess-main
   PYTHONUNBUFFERED=1 /home/youpiter/work/venv/bin/python build_shards_p1.py \
     > logs/shard_build.log 2>&1
   ```
   Writes `datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB/train_shards_u8/`.
2. **Open pool (seconds):**
   ```python
   from beta_chess.human_shards import open_pool
   cd = open_pool(SHARDS)   # states is a read-only memmap; small arrays in RAM
   ```
3. **Serve batches:** trainer slices the pool (`_slice_columnar` is a
   zero-copy view), wraps it in `BoardData`, and the DataLoader (spawn, 2
   workers) pages memmap rows on demand. Workers read the shared memmap; they
   are never given a pickled copy of the dataset.
4. **Dedup is skipped** for the shard pool (`hr.skip_dedup=True`); the corpus
   was deduped at prepare time, and dedup would force a full copy.

## Sliding-window pool

`open_pool` memmaps the whole file but only touched pages are resident, so the
resident set stays near the batch/worker window (~tens of MB), not the corpus.
For P1 the 3.96 GB file fits the page cache; for P3 the same interface can
rotate over multiple shard directories without changing the trainer.

## Multiprocessing

- Start method: `mp.set_start_method("spawn", force=True)` at the top of the
  driver, before torch/CUDA import.
- `num_workers=2` (explicit; `runtime.force_num_workers`).
- Workers inherit the memmap path, not the arrays.

## Guards (step 5)

- **Preflight:** `preflight_check(estimate_peak_gb(...), fraction=0.80)`
  refuses to start if estimated peak RSS > 80% of MemAvailable.
  `estimate_peak_gb` ~0.42 GB for b8c128 / batch 256 / 2 workers and excludes
  the memmapped corpus.
- **Watchdog:** `MemoryWatchdog(floor_gb=2.0)` samples `/proc/meminfo`; the
  trainer calls `check_available(2.0)` every telemetry interval and raises to
  trigger a crash checkpoint + clean halt when MemAvailable drops below 2 GB.
  No `RLIMIT_AS` (breaks CUDA).
- **Isolation:** cgroup v2 `memory.max=max` (no limit); `earlyoom` and
  `systemd-oomd` are not active. Kernel OOM killer still decides which process
  dies, so the preflight/watchdog exist to stay well away from it.
- **One heavy job:** do not run P3 download/prep while training.

## Files

- `beta_chess/human_shards.py` — build/open.
- `beta_chess/memory_guard.py` — estimate/preflight/watchdog.
- `beta_chess/data_loader.py` — uint8 `X_u8` path, per-item dequantize.
- `beta_chess/human_run_config.py` — shard/guard knobs.
- `build_shards_p1.py` — one-time build driver.
- `run_iter1.py` — shard pool + preflight + watchdog + train.
- `test_shards.py` — build/open/batch/forward smoke.

## Verified build — 2026-11-21

P1 train cache `datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB/train_shards_u8/`:

- rows 3,866,847; seen 3,866,847; illegal 0; all-zero rows 0.
- `states.npy` 3,776.2 MiB (3,959,651,456 B); legal CSR 287.8 + 29.5 MiB;
  moves 29.5 MiB; values/weights 3 x 14.8 MiB; sources 3.7 MiB.
- `states_sha256` `504bf70ce297015891779b57e082a9f8aea91d4767776e41854b2419af718045`.
- `manifest_sha256` `feb318d2af1753a90bda67cb03ce46c76785d0c77a104618ecbc8405b7abf929`.
- marker `completed_at` `2026-11-21T08:32:56Z`.

`verify_shards_p1.py` checks A-F pass on the full cache (5m38s): marker and
manifest identity, array alignment (legal rows 1..65, mean 9.75), all
binary channels across every row, halfmove clocks 0..100 within the
quantization bound, 2,000-row byte-exact state comparison against
`train.jsonl.gz` plus move legality, WDL, policy weight, value weight and
legal-mask equality, and the all-zero recheck.

Measured on this cache (RTX 2070, batch 256, cuda:0, 2 spawn workers):

| Check | Result |
|---|---|
| 50-step smoke, 12,800 rows | 6.35 steps/s, 157.5 ms/step, peak RSS 1.55 GB, swap 0, no tripwire |
| LR 1e-4, 600 steps | final 0.9169, post-warmup slope -2.47e-5 |
| LR 3e-4, 600 steps | final 0.8430, slope -2.91e-4 (chosen) |
| LR 1e-3, 600 steps | final 0.8277, slope -1.06e-4 |
| 3 LR runs | ~13.9 steps/s, peak RSS ~1.90 GB, swap 0 |

`run_iter_chunks.py` runs three one-epoch iterations from the iter235 base in
an isolated working directory (`diagnostics/human_only_run`), keeping
`model_data/`, `runs/`, crash checkpoints and logs out of the tracked tree.

Additional files: `verify_shards_p1.py`, `smoke_shard.py`, `lr_check_shard.py`,
`run_iter_chunks.py`, `test_crash_resume.py`.

## Three-iteration run - 2026-11-21

Run root: `diagnostics/human_only_run` (gitignored). Base: iter235
`b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88`.
One epoch per iteration, batch 256, LR 3e-4 constant after 250-step warmup,
human rows only, legal-masked policy CE, `lambda_h` 0.035.

| Iteration | Wall | Train loss | Val loss | Steps | Samples/s | Checkpoint sha256 (16) |
|---|---|---|---|---|---|---|
| 1 | 549.0 s | 0.4678 | 0.7567 | 12,840 | 6,171.2 | `2c3ce6e3951876cd` |
| 2 | 702.4 s | 0.7563 | 0.7348 | 12,840 | 4,772.8 | `79b18641714b8731` |
| 3 | 456.3 s | 0.2669 | 0.7225 | 12,840 | 7,474.7 | `cd47a2ba415bf71c` |

All three checkpoints: 11,053,775 B, 2,748,385 params, `encoding_version` 1,
keys `model_state_dict` + `model_config` + `encoding_version` (no optimizer
state). Validation improved monotonically 0.7567 -> 0.7348 -> 0.7225.

Iteration 1 and 2 metrics record `grad_norm_mean`/`max` as NaN because those
runs predate the finite-only aggregation; iteration 3 records mean 0.7319,
max 2.7127 and one non-finite norm out of 12,840 steps. The grad-norm alarm is
50 x the rolling median of finite norms, with 20 consecutive non-finite norms
as the fatal condition; `grad_clip_norm` 1.0 bounds every update.

Crash checkpoints remain under `model_data/crash_resume_iter{1,2,3}.pth.tar.*`;
iteration 3's slot 0 was deleted on clean completion. Crash-resume was
exercised twice for real (step 5,170 and step 8,101) and restored model,
optimizer, scheduler, scaler, counters, RNG and manifest identity.
