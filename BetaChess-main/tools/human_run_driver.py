#!/usr/bin/env python3
"""Generalized human-only training driver (N iterations, one epoch each).

Runs in an isolated namespace: checkpoint and TensorBoard paths in the trainer
are CWD-relative, so run from a scratch run root. Nothing outside that run root
is written except the log under BetaChess-main/logs.

Usage (from a scratch run root):
    cd diagnostics/<run_name>
    PYTHONPATH=<app_root> python <app_root>/tools/human_run_driver.py \
        --shards <shards_dir> --base-ckpt <iter235.pth.tar> \
        [--iterations 3] [--lr 3e-4] [--batch 256] [--manifest-hash <sha256>]

No promotion, no production-pointer change, no dataset mutation.
Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

DEFAULT_ARCH = {
    "num_residual_blocks": 8,
    "conv_channels": 128,
    "se_channels": 16,
    "policy_channels": 32,
    "value_fc_size": 64,
    "moves_left_fc_size": 64,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv):
    p = argparse.ArgumentParser(description="Human-only training driver")
    p.add_argument("--shards", required=True, nargs="+", help="one or more shard cache directories")
    p.add_argument("--top-mover-multiplier", type=float, default=1.0, help="T3 mask multiplier applied at load")
    p.add_argument("--base-ckpt", required=True, help="base checkpoint (.pth.tar)")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--disk-floor-gb", type=float, default=50.0)
    p.add_argument("--manifest-hash", default=None, help="BETACHESS_SOURCE_INPUT_MANIFEST_HASH")
    return p.parse_args(argv)


def main(argv) -> int:
    args = parse_args(argv)
    mp.set_start_method("spawn", force=True)
    if args.manifest_hash:
        os.environ["BETACHESS_SOURCE_INPUT_MANIFEST_HASH"] = args.manifest_hash

    from beta_chess.checkpoint import load_model_checkpoint
    from beta_chess.human_run_config import HumanRunConfig
    from beta_chess.human_shards import open_pool_dataset
    from beta_chess.memory_guard import MemoryWatchdog, estimate_peak_gb, preflight_check
    from beta_chess.model import ChessNet
    from beta_chess.trainer import train
    from config import load_config

    shards = [Path(p) for p in args.shards]
    base_ckpt = Path(args.base_ckpt)
    run_root = Path.cwd()
    (run_root / "logs").mkdir(parents=True, exist_ok=True)
    (run_root / "model_data").mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(run_root).free / 1e9
    if free_gb < args.disk_floor_gb:
        print(f"[driver] refusing: only {free_gb:.1f} GB free (< {args.disk_floor_gb})")
        return 2

    hr = HumanRunConfig(num_workers=args.num_workers, mp_start_method="spawn")
    cfg = load_config()
    for key, value in DEFAULT_ARCH.items():
        setattr(cfg.training, key, value)
    cfg.training.num_epochs = 1
    cfg.training.batch_size = args.batch
    cfg.training.learning_rate = args.lr
    cfg.training.max_train_positions_auto = False
    cfg.training.max_train_positions = 5_000_000
    cfg.runtime.ablation_pool = "mixture"
    cfg.runtime.max_train_positions = 5_000_000
    cfg.runtime.force_num_workers = hr.num_workers
    cfg.human_run = hr

    est = estimate_peak_gb(batch_size=args.batch, num_workers=hr.num_workers)
    preflight_check(est, fraction=hr.preflight_mem_fraction, label="human-run")

    print(f"[driver] run_root={run_root}", flush=True)
    print(f"[driver] shards={shards} base={base_ckpt}", flush=True)
    print(f"[driver] arch b8c128 lr={args.lr} epochs=1 batch={args.batch} "
          f"iterations={args.iterations}", flush=True)

    cd = open_pool_dataset(shards, top_mover_multiplier=args.top_mover_multiplier)
    print(f"[driver] pool rows={len(cd)} states={cd.states.shape} {cd.states.dtype}", flush=True)

    watchdog = MemoryWatchdog(floor_gb=hr.watchdog_mem_floor_gb, on_breach=print)
    watchdog.start()
    results = []
    try:
        for n in range(1, args.iterations + 1):
            prev = base_ckpt if n == 1 else (run_root / "model_data" /
                                             f"current_net_b8c128_iter{n - 1}.pth.tar")
            produced = run_root / "model_data" / f"current_net_b8c128_iter{n}.pth.tar"
            meta = run_root / f"iteration_{n}.json"
            if produced.exists() and meta.exists():
                print(f"[driver] iteration {n} already complete; skipping", flush=True)
                results.append(json.loads(meta.read_text()))
                continue
            net = ChessNet(input_channels=16, **DEFAULT_ARCH)
            if not load_model_checkpoint(net, str(prev), strict=True):
                print(f"[driver] failed to load {prev}", flush=True)
                return 3
            print(f"[driver] iteration {n}: base={prev.name} sha256={_sha256(prev)[:12]}", flush=True)

            t0 = time.perf_counter()
            path, metrics = train(net, cd, n - 1, cfg)
            wall = time.perf_counter() - t0

            if not produced.exists():
                print(f"[driver] missing expected checkpoint {produced}", flush=True)
                return 4
            record = {
                "iteration": n,
                "base_checkpoint": str(prev),
                "checkpoint": str(produced),
                "checkpoint_sha256": _sha256(produced),
                "checkpoint_bytes": produced.stat().st_size,
                "wall_seconds": round(wall, 2),
                "metrics": metrics,
            }
            results.append(record)
            (run_root / f"iteration_{n}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(f"[driver] iteration {n} done in {wall / 60:.1f} min "
                  f"ckpt={produced.name} sha256={record['checkpoint_sha256'][:12]}", flush=True)
            if metrics:
                keys = ("final_train_loss", "best_val_loss", "optimizer_steps",
                        "samples_per_s", "peak_vram_mb", "grad_norm_max", "nan")
                print("[driver]   " + " ".join(f"{k}={metrics.get(k)}" for k in keys), flush=True)
    finally:
        watchdog.stop()

    (run_root / "run_summary.json").write_text(json.dumps(
        {"iterations": results, "shards": [str(p) for p in shards], "base": str(base_ckpt),
         "top_mover_multiplier": args.top_mover_multiplier}, indent=2) + "\n")
    print("[driver] all iterations complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
