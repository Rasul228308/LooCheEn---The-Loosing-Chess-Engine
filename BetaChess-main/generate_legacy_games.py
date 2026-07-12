#!/usr/bin/env python

import os
import sys

import torch
import torch.multiprocessing as mp

from beta_chess import ChessNet, get_device, load_model_checkpoint
from MCTS import MCTS_self_play
from MCTS import load_settings as mcts_load_settings


def get_legacy_model_info(checkpoint_path=None):
    if checkpoint_path is None:
        from config import load_config

        cfg = load_config().legacy_generation
        checkpoint_path = cfg.checkpoint_path

    info = {
        "checkpoint_path": checkpoint_path,
        "exists": False,
        "blocks": "?",
        "channels": "?",
        "params": "?",
        "iterations": "?",
        "status": "not found",
    }

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return info

    info["exists"] = True
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        config = ckpt.get("model_config", {})
        sd = ckpt.get("model_state_dict", {})
        info["blocks"] = config.get("num_residual_blocks", "?")
        info["channels"] = config.get("conv_channels", "?")
        info["params"] = f"{sum(v.numel() for v in sd.values()) / 1e6:.1f}M"
        info["status"] = "loaded OK"
    except Exception as e:
        info["status"] = f"load error: {e}"

    return info


def run_legacy_generation(checkpoint_path=None, output_dir=None, num_iterations=1, num_workers=4):
    if checkpoint_path is None:
        from config import load_config

        cfg = load_config().legacy_generation
        checkpoint_path = cfg.checkpoint_path
        output_dir = cfg.output_dir
        num_iterations = int(cfg.num_iterations)
        num_workers = int(cfg.num_workers)

    if output_dir is None:
        output_dir = "./datasets/legacy_selfplay/"

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print(f"Legacy checkpoint not found: {checkpoint_path}")
        return False

    mcts_load_settings()

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    arch_config = ckpt.get("model_config", {})

    net = ChessNet(
        num_residual_blocks=int(arch_config.get("num_residual_blocks", 8)),
        conv_channels=int(arch_config.get("conv_channels", 128)),
        se_channels=int(arch_config.get("se_channels", 16)),
        policy_channels=int(arch_config.get("policy_channels", 32)),
        value_fc_size=int(arch_config.get("value_fc_size", 64)),
        moves_left_fc_size=int(arch_config.get("moves_left_fc_size", 64)),
    )
    net.to(get_device())
    ok = load_model_checkpoint(net, checkpoint_path, strict=True)

    if not ok:
        print(f"Failed to load legacy checkpoint: {checkpoint_path}")
        return False

    net.share_memory()
    net.eval()

    for iteration in range(num_iterations):
        print(f"Generating legacy self-play games for iteration {iteration} -> {output_dir} ...")
        processes = []
        for worker_id in range(num_workers):
            p = mp.Process(target=MCTS_self_play, args=(net, worker_id, iteration, output_dir))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
            if p.exitcode != 0:
                print(f"Legacy worker exited with code {p.exitcode}")
                return False

        print(f"Legacy iteration {iteration} complete")

    print(f"Legacy self-play complete. Games saved to {output_dir}")
    return True


def main():
    if not run_legacy_generation():
        sys.exit(1)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
