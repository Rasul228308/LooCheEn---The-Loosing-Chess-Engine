"""Small-model resource calibration (per-step overhead reference).

Measures the per-step cost of MCTS + NN inference with the *small* (current)
model before resource planning kicks in:

- reads/s and games/s (the per-step throughput reference)
- ms per NN batch at [64, 128, 256, 512] and VRAM bytes/sample
- reads per NN call (dedup ratio — TT/batching efficiency)

Appends one JSONL entry per run to ``resource_calibration.jsonl`` so per-step
overhead can be compared across runs and future improvements (bigger models,
async batching, Rust threads, ...). The pipeline calls :func:`calibrate` at
startup in auto mode; standalone usage:

    python -m tools.calibrate --games 24 --reads 50
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import torch

from beta_chess import load_model_checkpoint
from resources import CalibrationResult, detect_hardware
from search import MCTSProfiler, UCT_search
from tools.checkpoint_util import checkpoint_path

BATCH_PROBE_SIZES = [64, 128, 256, 512]


def _probe_batch(calib_net, device):
    """Measure ms/batch and VRAM bytes/sample for a range of batch sizes."""
    results = {}
    bytes_per_sample = 0.0
    with torch.inference_mode():
        for size in BATCH_PROBE_SIZES:
            batch = torch.randn(size, 16, 8, 8, device=device)
            # warmup (also allocates any lazy buffers / cuDNN workspaces)
            for _ in range(3):
                calib_net(batch)
            torch.cuda.reset_peak_memory_stats(device) if torch.cuda.is_available() else None
            peak_before = torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0
            t0 = time.perf_counter()
            for _ in range(5):
                calib_net(batch)
            dt = (time.perf_counter() - t0) / 5.0
            results[size] = round(dt * 1000.0, 3)
            if torch.cuda.is_available():
                peak_after = torch.cuda.max_memory_allocated(device)
                sample_bytes = (peak_after - peak_before) / size
                if sample_bytes > 0:
                    bytes_per_sample = max(bytes_per_sample, float(sample_bytes))
            del batch
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return results, bytes_per_sample


def calibrate(cfg=None, device=None, games=16, reads=200, out="resource_calibration.jsonl"):
    """Run the small-model calibration; returns CalibrationResult or None.

    Uses the current checkpoint (the small POC/MVP 8x128 arch) so all runs
    share the same per-step reference. Falls back to random weights of the
    same arch if no checkpoint exists (inference speed is identical).
    """
    if cfg is None:
        from config import load_config

        cfg = load_config()
    if device is None:
        from beta_chess import get_device

        device = get_device()

    from beta_chess.model import ChessNet

    calib_net = ChessNet().to(device)
    ckpt = checkpoint_path(0)
    loaded = False
    try:
        loaded = load_model_checkpoint(calib_net, ckpt, strict=True)
    except Exception as exc:
        print(f"[CALIB] checkpoint {ckpt} not usable ({exc}); using random weights of the same arch")
    if loaded:
        print(f"[CALIB] reference model: {ckpt}")
    else:
        print("[CALIB] reference model: random weights (small arch)")
    calib_net.eval()

    import chess.variant

    import encoding

    profiler = MCTSProfiler()
    searches = 0
    games_played = 0
    t0 = time.perf_counter()
    for _ in range(games):
        board = chess.variant.AntichessBoard()
        while True:
            try:
                outcome = board.outcome(claim_draw=True)
            except TypeError:
                outcome = board.outcome()
            if outcome is not None or board.fullmove_number > 120:
                break
            action, _ = UCT_search(board, reads, calib_net, root=None, search_mode="eval", profiler=profiler)
            searches += 1
            move = encoding.decode_action(action, board)
            if move not in board.legal_moves:
                import random

                move = random.choice(list(board.legal_moves))
            board.push(move)
        games_played += 1
    wall = max(time.perf_counter() - t0, 1e-9)

    # NN leaf evaluations: legacy records per-batch increments; the native
    # backend exposes the Rust inference_count through the profiler's
    # timing dict. reads/NN-call = reads/leaf-eval = dedup + TT efficiency.
    leaves = profiler.counts.get("network_leaf_evaluations", 0)
    if not leaves:
        leaves = int(profiler.seconds.get("inference_count", 0))
    reads_per_sec = (searches * reads) / wall
    games_per_sec = games_played / wall
    moves_per_game = searches / max(1, games_played)
    reads_per_nn_call = (searches * reads) / max(1, leaves)
    model_params = sum(p.numel() for p in calib_net.parameters())

    batch_ms, bytes_per_sample = _probe_batch(calib_net, device)

    result = CalibrationResult(
        reads_per_sec=reads_per_sec,
        games_per_sec=games_per_sec,
        moves_per_game=moves_per_game,
        reads_per_nn_call=reads_per_nn_call,
        batch_sizes_ms=batch_ms,
        bytes_per_sample=bytes_per_sample,
        model_params=model_params,
        reads_used=reads,
        games_used=games_played,
    )

    hw = detect_hardware(device)
    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "hardware": {
            "cpu": f"{hw.cpu_cores}C/{hw.cpu_threads}T",
            "ram_total_mb": hw.ram_total_mb,
            "ram_available_mb": hw.ram_available_mb,
            "gpu": hw.gpu_name,
            "gpu_vram_mb": hw.gpu_vram_mb,
            "device": hw.device,
        },
        "model_params": model_params,
        "games": games_played,
        "reads": reads,
        "wall_seconds": round(wall, 2),
        "reads_per_second": round(reads_per_sec, 1),
        "games_per_second": round(games_per_sec, 4),
        "moves_per_game": round(moves_per_game, 2),
        "reads_per_nn_call": round(reads_per_nn_call, 3),
        "batch_ms": batch_ms,
        "bytes_per_sample": round(bytes_per_sample, 1),
    }
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")

    print(f"[CALIB] {games_played} games @ {reads} reads in {wall:.1f}s")
    print(f"[CALIB] reads/s={reads_per_sec:.0f}  games/s={games_per_sec:.3f}  "
          f"moves/game={moves_per_game:.1f}  reads/NN-call={reads_per_nn_call:.2f}")
    print(f"[CALIB] batch ms: {dict(batch_ms)}  " f"bytes/sample={bytes_per_sample / 1024:.0f}KB")
    return result


def main():
    parser = argparse.ArgumentParser(description="Small-model resource calibration")
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--reads", type=int, default=200)
    parser.add_argument("--out", default="resource_calibration.jsonl")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    from beta_chess import get_best_available_device

    device = get_best_available_device(args.device or "auto")
    calibrate(games=args.games, reads=args.reads, out=args.out, device=device)


if __name__ == "__main__":
    main()
