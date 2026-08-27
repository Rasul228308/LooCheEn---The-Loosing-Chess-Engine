"""Training-data-path micro-benchmark (real data, no training).

Times the suspected training-loop bottlenecks in isolation:
1. Columnar shard load vs the legacy per-row bridge (the object tax)
2. Vectorized dedup vs the legacy tobytes() loop
3. One DataLoader epoch at num_workers=0 (no IPC) vs N (IPC pickling)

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

from beta_chess import _cap_columnar, _concat_columnar, _iter_shard_files, _load_training_shard
from beta_chess.data_loader import (
    BoardData,
    _rows_from_npz,
    dedup_columnar,
    load_external_training_rows,
    load_some_previous_games,
    rows_to_columnar,
)
from resources import get_plan


def _build_cd(iteration, max_rows):
    """Replicate trainer row assembly: iter shards + replay + external, capped."""
    t0 = time.perf_counter()
    data_path = f"./datasets/iter{iteration}/"
    shards = []
    for shard in _iter_shard_files(data_path):
        cd = _load_training_shard(shard, fallback_source="selfplay")
        if cd is not None and len(cd) > 0:
            shards.append(cd)
    cd = _concat_columnar(shards)
    n = len(cd) if cd is not None else 0
    print(f"[bench] {n} rows from iter{iteration} shards ({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    prev = load_some_previous_games(iteration - 1)
    if prev is not None and len(prev) > 0:
        cd = _concat_columnar([cd, prev]) if cd is not None else prev
    print(f"[bench] +{len(prev) if prev is not None else 0} replay rows ({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    ext, _ = load_external_training_rows()
    if ext is not None and len(ext) > 0:
        cd = _concat_columnar([cd, ext]) if cd is not None else ext
    print(f"[bench] +{len(ext) if ext is not None else 0} external rows ({time.perf_counter() - t0:.1f}s)")
    cd = _cap_columnar(cd, max_rows)
    return cd


def _bench_columnar_vs_legacy_load(iteration):
    """Time the columnar load against the legacy per-row bridge on the same files."""
    results = {}
    files = _iter_shard_files(f"./datasets/iter{iteration}/")[:6]
    for path in files:
        t0 = time.perf_counter()
        cd = _load_training_shard(path, fallback_source="selfplay")
        dt_c = time.perf_counter() - t0
        t0 = time.perf_counter()
        legacy = rows_to_columnar(_rows_from_npz(path, "selfplay"))
        dt_l = time.perf_counter() - t0
        same = cd is not None and legacy is not None and np.array_equal(cd.states, legacy.states)
        results[os.path.basename(path)] = {
            "rows": len(cd) if cd is not None else 0,
            "columnar_ms": round(dt_c * 1000, 1),
            "legacy_ms": round(dt_l * 1000, 1),
            "bitmatch": bool(same),
        }
    col = sum(r["columnar_ms"] for r in results.values())
    leg = sum(r["legacy_ms"] for r in results.values())
    print(f"[bench] columnar vs legacy load: {col:.0f}ms vs {leg:.0f}ms "
          f"({leg / max(1, col):.1f}x) on {len(files)} shards")
    return results


def _bench_dedup(cd):
    t0 = time.perf_counter()
    deduped = dedup_columnar(cd)
    dt = time.perf_counter() - t0
    print(f"[bench] dedup (vectorized): {len(cd)} -> {len(deduped)} rows in {dt:.2f}s")
    return deduped, dt


def _bench_getitem(dataset):
    train_set = BoardData.from_columns(dataset)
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

    train_set = BoardData.from_columns(dataset)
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

    train_set = BoardData.from_columns(dataset)
    prefetch = 4 if nw > 0 else None
    if source_quotas is not None:
        from beta_chess.data_loader import SourceQuotaBatchSampler, collate_sparse_batch

        batch_sampler = SourceQuotaBatchSampler(train_set, batch_size, source_quotas)
        loader = DataLoader(
            train_set,
            batch_sampler=batch_sampler,
            num_workers=nw,
            pin_memory=pin_memory,
            prefetch_factor=prefetch,
            persistent_workers=nw > 0,
            collate_fn=collate_sparse_batch,
        )
        batches = len(batch_sampler)
    else:
        from beta_chess.data_loader import collate_sparse_batch

        loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin_memory,
            prefetch_factor=prefetch,
            persistent_workers=nw > 0,
            collate_fn=collate_sparse_batch,
        )
        batches = max(1, (len(train_set) + batch_size - 1) // batch_size)
    if nw > 0:
        _ = next(iter(loader))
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

    results = {"iteration": args.iteration}
    results["load_compare"] = _bench_columnar_vs_legacy_load(args.iteration)

    cd = _build_cd(args.iteration, max_rows)
    deduped, dedup_s = _bench_dedup(cd)
    cd = deduped
    print(f"[bench] dataset: {len(cd)} rows, "
          f"{cd.states[0].nbytes / 1024:.0f}KB state / sample")
    results["rows"] = len(cd)
    results["dedup_s"] = round(dedup_s, 2)
    # Sparse policy memory (CSR triple) vs the dense 18.7 KB/row it replaces.
    policy_bytes = (
        cd.policy_indices.nbytes + cd.policy_probs.nbytes + cd.policy_row_ptr.nbytes
    )
    dense_bytes = len(cd) * 4672 * 4
    results["policy_sparse_bytes"] = policy_bytes
    results["policy_dense_bytes"] = dense_bytes
    print(
        f"[bench] policy targets: {policy_bytes / 1024 ** 2:.1f}MB sparse "
        f"vs {dense_bytes / 1024 ** 2:.1f}MB dense ({dense_bytes / max(1, policy_bytes):.0f}x)"
    )

    cd = _slice_shuffle(cd)
    getitem_ms = _bench_getitem(cd)
    results["getitem_ms_sample"] = round(getitem_ms, 4)
    quotas = None
    if cfg.data.per_batch_source_quotas:
        quotas = {str(k): float(v) for k, v in (cfg.data.source_batch_quotas or {}).items()}
    if quotas:
        results["sampler_ms_batch"] = round(
            _bench_sampler(cd, args.batch_size, quotas, max_batches=args.max_batches), 1
        )
    for nw in args.workers:
        max_b = None if nw == 0 else (args.max_batches or None)
        results[f"loader_nw{nw}_ms_batch"] = round(
            _bench_loader(cd, args.batch_size, nw, max_batches=max_b, source_quotas=quotas), 1
        )

    print(json.dumps(results, sort_keys=True))
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(results, sort_keys=True) + "\n")
    # Some torch/numpy handles keep the interpreter alive on Windows; the
    # measurements are done, so exit unconditionally.
    os._exit(0)


def _slice_shuffle(cd):
    """Shuffle rows by index permutation (mirrors the train() path)."""
    from beta_chess import _slice_columnar

    return _slice_columnar(cd, np.random.permutation(len(cd)))


if __name__ == "__main__":
    main()
