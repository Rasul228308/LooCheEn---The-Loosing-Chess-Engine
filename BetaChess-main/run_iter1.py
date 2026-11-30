"""Bounded human-only iteration-1 driver (shard path).

Builds (once) a compact uint8 shard cache of the P1 train corpus, then trains
from a memmapped sliding window. No whole-corpus load, no /tmp artifacts.

The `__main__` guard is required: DataLoader workers use the `spawn` start
method, and a spawned child re-imports this module. Without the guard the whole
driver would re-run (build + train) inside every worker.
"""
import multiprocessing as mp
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB"
TRAIN = BASE / "train.jsonl.gz"
SHARDS = BASE / "train_shards_u8"
CKPT = ROOT / "model_data/current_net_b8c128_iter235.pth.tar"
MANIFEST_HASH = "1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db"


def main() -> None:
    # Must be set before torch/CUDA is imported and before any DataLoader.
    mp.set_start_method("spawn", force=True)
    os.environ["BETACHESS_SOURCE_INPUT_MANIFEST_HASH"] = MANIFEST_HASH

    from beta_chess.checkpoint import load_model_checkpoint
    from beta_chess.human_run_config import HumanRunConfig
    from beta_chess.human_shards import build_shards, open_pool
    from beta_chess.memory_guard import MemoryWatchdog, estimate_peak_gb, preflight_check
    from beta_chess.model import ChessNet
    from beta_chess.trainer import train
    from config import load_config

    hr = HumanRunConfig(num_workers=2, mp_start_method="spawn")
    cfg = load_config()
    cfg.human_run = hr
    cfg.training.num_residual_blocks = 8
    cfg.training.conv_channels = 128
    cfg.training.se_channels = 16
    cfg.training.policy_channels = 32
    cfg.training.value_fc_size = 64
    cfg.training.moves_left_fc_size = 64
    cfg.training.num_epochs = 1
    cfg.training.batch_size = 256
    cfg.training.learning_rate = 3e-4
    cfg.training.max_train_positions_auto = False
    cfg.training.max_train_positions = 5_000_000
    cfg.runtime.ablation_pool = "mixture"
    cfg.runtime.max_train_positions = 5_000_000
    cfg.runtime.force_num_workers = hr.num_workers

    print(
        f"[iter1] config arch b{cfg.training.num_residual_blocks}c{cfg.training.conv_channels} "
        f"lr={cfg.training.learning_rate} epochs={cfg.training.num_epochs} "
        f"batch={cfg.training.batch_size} workers={hr.num_workers} "
        f"start={hr.mp_start_method}",
        flush=True,
    )

    # 1. Build compact shards once; restarts only memmap them.
    if not (SHARDS / "_COMPLETE.json").exists():
        print(f"[iter1] building shards -> {SHARDS}", flush=True)
        build_shards([TRAIN], SHARDS, lambda_h=hr.lambda_h)
    else:
        print(f"[iter1] shards present -> {SHARDS}", flush=True)

    # 2. Preflight against MemAvailable.
    est = estimate_peak_gb(
        model_params=2_743_821,
        batch_size=cfg.training.batch_size,
        num_workers=hr.num_workers,
    )
    info = preflight_check(est, fraction=hr.preflight_mem_fraction, label="iter1")
    print(f"[iter1] preflight {info}", flush=True)

    # 3. Open memmapped pool + runtime watchdog.
    cd = open_pool(SHARDS)
    print(f"[iter1] opened shard pool rows={len(cd)} states_dtype={cd.states.dtype}", flush=True)
    watchdog = MemoryWatchdog(
        floor_gb=hr.watchdog_mem_floor_gb,
        on_breach=lambda a: print(
            f"[iter1] watchdog breach MemAvailable={a:.2f} GB", flush=True
        ),
    )
    watchdog.start()

    net = ChessNet(
        input_channels=16,
        num_residual_blocks=8,
        conv_channels=128,
        se_channels=16,
        policy_channels=32,
        value_fc_size=64,
        moves_left_fc_size=64,
    )
    ok = load_model_checkpoint(net, str(CKPT), strict=True)
    assert ok
    print(f"[iter1] loaded {CKPT}", flush=True)

    path, metrics = train(net, cd, 0, cfg)
    watchdog.stop()
    print(f"[iter1] done path={path}", flush=True)
    print(f"[iter1] metrics={metrics}", flush=True)


if __name__ == "__main__":
    main()
