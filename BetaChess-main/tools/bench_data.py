"""Training-data-path micro-benchmark (real data, no training).

Times the suspected training-loop bottlenecks in isolation:
1. BoardData.__getitem__ conversion cost over the full split
2. One DataLoader epoch at num_workers=0 (no IPC) vs N (IPC pickling)
3. Dataset build + dedup cost (once-per-training-call)

The forward/backward cost is known (~6ms/batch at 512 on the dev box, see
resource_calibration.jsonl); the loader fetch ms/batch measured here is the
data-path attribution. Usage:

    python -m tools.bench_data [--iteration 19] [--workers 0 2 4]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from beta_chess import _cap_rows, _iter_shard_files, _load_training_shard
from beta_chess.data_loader import BoardData, load_external_training_rows, load_some_previous_games
from resources import get_plan


def _build_rows(iteration, max_rows):
    """Replicate trainer row assembly: iter shards + replay + external, capped."""
    t0 = time.perf_counter()
    data_path = f"./datasets/iter{iteration}/"
    rows = []
    for shard in _iter_shard_files(data_path):
        rows.extend(_load_training_shard(shard, fallback_source="selfplay"))
    print(f"[bench] {len(rows)} rows from iter{iteration} shards ({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    prev = load_some_previous_games(iteration - 1)
    if len(prev) > 0:
        rows.extend(prev.tolist())
    print(f"[bench] +{len(prev)} replay rows ({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    ext, _ = load_external_training_rows()
    if ext:
        rows.extend(ext)
    print(f"[bench] +{len(ext) if ext else 0} external rows ({time.perf_counter() - t0:.1f}s)")
    rows = _cap_rows(rows, max_rows)
    return rows


def _bench_dedup(rows):
    t0 = time.perf_counter()
    seen = set()
    deduped = []
    for row in rows:
        key = np.asarray(row[0]).tobytes()
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    dt = time.perf_counter() - t0
    print(f"[bench] dedup: {len(rows)} -> {len(deduped)} rows in {dt:.1f}s")
    return deduped


def _bench_getitem(dataset):
    train_set = BoardData(dataset)
    t0 = time.perf_counter()
    total = 0
    for idx in range(len(train_set)):
        total += len(train_set[idx])
    dt = time.perf_counter() - t0
    ms_per_sample = dt * 1000.0 / max(1, len(train_set))
    print(f"[bench] __getitem__ full pass: {len(train_set)} samples in {dt:.1f}s "
          f"({ms_per_sample:.4f} ms/sample)")
    return ms_per_sample


def _bench_sampler(dataset, batch_size, source_quotas, max_batches=None):
    """Time SourceQuotaBatchSampler.__iter__ consumption (no loader, no getitem)."""
    from beta_chess.data_loader import SourceQuotaBatchSampler

    train_set = BoardData(dataset)
    sampler = SourceQuotaBatchSampler(train_set, batch_size, source_quotas)
    batches = len(sampler)
    window = min(batches, max_batches or batches)
    t0 = time.perf_counter()
    emitted = 0
    for _batch in sampler:
        emitted += 1
        if emitted >= window:
            break
    dt = time.perf_counter() - t0
    ms_per_batch = dt * 1000.0 / max(1, emitted)
    extrap = ms_per_batch * batches / 1000.0
    print(f"[bench] sampler: {emitted}/{batches} batches (window) in {dt:.1f}s "
          f"({ms_per_batch:.1f} ms/batch, full epoch ~{extrap:.0f}s)")
    return ms_per_batch


def _bench_loader(dataset, batch_size, nw, pin_memory=True, max_batches=None, source_quotas=None):
    from torch.utils.data import DataLoader

    train_set = BoardData(dataset)
    prefetch = 4 if nw > 0 else None
    if source_quotas is not None:
        from beta_chess.data_loader import SourceQuotaBatchSampler

        batch_sampler = SourceQuotaBatchSampler(train_set, batch_size, source_quotas)
        loader = DataLoader(
            train_set,
            batch_sampler=batch_sampler,
            num_workers=nw,
            pin_memory=pin_memory,
            prefetch_factor=prefetch,
            persistent_workers=nw > 0,
        )
        batches = len(batch_sampler)
    else:
        loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin_memory,
            prefetch_factor=prefetch,
            persistent_workers=nw > 0,
        )
        batches = max(1, (len(train_set) + batch_size - 1) // batch_size)
    if nw > 0:
        _ = next(iter(loader))
    batches = max(1, (len(train_set) + batch_size - 1) // batch_size)
    window = min(batches, max_batches or batches)
    t0 = time.perf_counter()
    fetched = 0
    for _data in loader:
        fetched += 1
        if fetched >= window:
            break
    dt = time.perf_counter() - t0
    ms_per_batch = dt * 1000.0 / max(1, fetched)
    extrap = ms_per_batch * batches / 1000.0
    print(f"[bench] DataLoader nw={nw}: {fetched}/{batches} batches (window) in {dt:.1f}s "
          f"({ms_per_batch:.1f} ms/batch, full epoch ~{extrap:.0f}s)")
    return ms_per_batch


def main():
    parser = argparse.ArgumentParser(description="Training data-path micro-benchmark")
    parser.add_argument("--iteration", type=int, default=19)
    parser.add_argument("--workers", nargs="+", type=int, default=[0, 4])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-batches", type=int, default=100, help="window for nw>0 runs (0 = full epoch)")
    parser.add_argument("--out", default="bench_data.jsonl")
    args = parser.parse_args()

    from config import load_config

    cfg = load_config()
    plan = get_plan(cfg)
    max_rows = plan.max_train_positions if plan is not None else 120_000

    rows = _build_rows(args.iteration, max_rows)
    rows = _bench_dedup(rows)
    dataset = np.array(rows, dtype=object)
    np.random.shuffle(dataset)
    print(f"[bench] dataset: {len(dataset)} rows, "
          f"{np.asarray(dataset[0][0]).nbytes / 1024:.0f}KB state / sample")

    getitem_ms = _bench_getitem(dataset)
    results = {"iteration": args.iteration, "rows": len(dataset), "getitem_ms_sample": round(getitem_ms, 4)}
    quotas = None
    if cfg.data.per_batch_source_quotas:
        quotas = {str(k): float(v) for k, v in (cfg.data.source_batch_quotas or {}).items()}
    if quotas:
        results["sampler_ms_batch"] = round(
            _bench_sampler(dataset, args.batch_size, quotas, max_batches=args.max_batches), 1
        )
    for nw in args.workers:
        max_b = None if nw == 0 else (args.max_batches or None)
        results[f"loader_nw{nw}_ms_batch"] = round(
            _bench_loader(dataset, args.batch_size, nw, max_batches=max_b, source_quotas=quotas), 1
        )

    print(json.dumps(results, sort_keys=True))
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(results, sort_keys=True) + "\n")
    # Some torch/numpy handles keep the interpreter alive on Windows; the
    # measurements are done, so exit unconditionally.
    os._exit(0)


if __name__ == "__main__":
    main()
