#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Human-only iteration chunks: N iterations of one epoch each, isolated namespace.

Run with the working directory set to a scratch run root (all checkpoint and
TensorBoard paths in the trainer are CWD-relative), e.g.

    cd diagnostics/human_only_run
    PYTHONPATH=/home/youpiter/work/betachess/BetaChess-main \
        /home/youpiter/work/venv/bin/python run_iter_chunks.py

Nothing outside that run root is written except the log under BetaChess-main/logs.
No promotion, no production-pointer change, no dataset mutation.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

APP_ROOT = Path("/home/youpiter/work/betachess/BetaChess-main")
BASE = APP_ROOT / "datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB"
SHARDS = BASE / "train_shards_u8"
BASE_CKPT = APP_ROOT / "model_data/current_net_b8c128_iter235.pth.tar"
MANIFEST_HASH = "1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db"
ITERATIONS = 3
DISK_FLOOR_GB = 50.0
ARCH = {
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


def main() -> int:
    mp.set_start_method("spawn", force=True)
    os.environ["BETACHESS_SOURCE_INPUT_MANIFEST_HASH"] = MANIFEST_HASH

    from beta_chess.checkpoint import load_model_checkpoint
    from beta_chess.human_run_config import HumanRunConfig
    from beta_chess.human_shards import open_pool
    from beta_chess.memory_guard import (
        MemoryWatchdog,
        estimate_peak_gb,
        preflight_check,
    )
    from beta_chess.model import ChessNet
    from beta_chess.trainer import train
    from config import load_config

    run_root = Path.cwd()
    log_dir = run_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (run_root / "model_data").mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(run_root).free / 1e9
    if free_gb < DISK_FLOOR_GB:
        print(f"[chunks] refusing: only {free_gb:.1f} GB free (< {DISK_FLOOR_GB})")
        return 2

    hr = HumanRunConfig(num_workers=2, mp_start_method="spawn")
    cfg = load_config()
    for key, value in ARCH.items():
        setattr(cfg.training, key, value)
    cfg.training.num_epochs = 1
    cfg.training.batch_size = 256
    cfg.training.learning_rate = 3e-4
    cfg.training.max_train_positions_auto = False
    cfg.training.max_train_positions = 5_000_000
    cfg.runtime.ablation_pool = "mixture"
    cfg.runtime.max_train_positions = 5_000_000
    cfg.runtime.force_num_workers = hr.num_workers
    cfg.human_run = hr

    est = estimate_peak_gb(batch_size=256, num_workers=hr.num_workers)
    preflight_check(est, fraction=hr.preflight_mem_fraction, label="iter-chunks")

    print(f"[chunks] run_root={run_root}", flush=True)
    print(f"[chunks] shards={SHARDS}", flush=True)
    print(f"[chunks] load config arch b8c128 lr={cfg.training.learning_rate} "
          f"epochs={cfg.training.num_epochs} batch={cfg.training.batch_size}", flush=True)

    cd = open_pool(SHARDS)
    print(f"[chunks] pool rows={len(cd)} states={cd.states.shape} {cd.states.dtype}", flush=True)

    watchdog = MemoryWatchdog(floor_gb=hr.watchdog_mem_floor_gb, on_breach=print)
    watchdog.start()
    results = []
    try:
        for n in range(1, ITERATIONS + 1):
            prev = BASE_CKPT if n == 1 else (run_root / "model_data" /
                                             f"current_net_b8c128_iter{n - 1}.pth.tar")
            produced = run_root / "model_data" / f"current_net_b8c128_iter{n}.pth.tar"
            meta = run_root / f"iteration_{n}.json"
            if produced.exists() and meta.exists():
                print(f"[chunks] iteration {n} already complete; skipping", flush=True)
                results.append(json.loads(meta.read_text()))
                continue
            net = ChessNet(input_channels=16, **ARCH)
            if not load_model_checkpoint(net, str(prev), strict=True):
                print(f"[chunks] failed to load {prev}", flush=True)
                return 3
            print(f"[chunks] iteration {n}: base={prev.name} "
                  f"sha256={_sha256(prev)[:12]}", flush=True)

            t0 = time.perf_counter()
            path, metrics = train(net, cd, n - 1, cfg)
            wall = time.perf_counter() - t0

            if not produced.exists():
                print(f"[chunks] missing expected checkpoint {produced}", flush=True)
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
            print(f"[chunks] iteration {n} done in {wall / 60:.1f} min "
                  f"ckpt={produced.name} sha256={record['checkpoint_sha256'][:12]}", flush=True)
            if metrics:
                keys = ("final_train_loss", "best_val_loss", "optimizer_steps",
                        "samples_per_s", "peak_vram_mb", "grad_norm_max", "nan")
                print("[chunks]   " + " ".join(f"{k}={metrics.get(k)}" for k in keys), flush=True)
    finally:
        watchdog.stop()

    (run_root / "run_summary.json").write_text(json.dumps(
        {"iterations": results, "shards": str(SHARDS), "base": str(BASE_CKPT)}, indent=2) + "\n")
    print("[chunks] all iterations complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
