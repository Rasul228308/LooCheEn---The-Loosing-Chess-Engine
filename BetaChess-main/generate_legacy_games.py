#!/usr/bin/env python

import json
import os
import sys

import torch
import torch.multiprocessing as mp

from beta_chess import ChessNet, get_device, load_model_checkpoint
from MCTS import MCTS_self_play, load_settings as mcts_load_settings


def run_legacy_generation(checkpoint_path=None, output_dir=None, num_iterations=1, num_workers=4):
    if checkpoint_path is None:
        with open("settings.json") as f:
            cfg = json.load(f).get("legacy_generation", {})
        checkpoint_path = cfg.get("checkpoint_path")
        output_dir = cfg.get("output_dir", "./datasets/legacy_selfplay/")
        num_iterations = int(cfg.get("num_iterations", 1))
        num_workers = int(cfg.get("num_workers", 4))

    if output_dir is None:
        output_dir = "./datasets/legacy_selfplay/"

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print(f"Legacy checkpoint not found: {checkpoint_path}")
        return False

    mcts_load_settings()

    net = ChessNet()
    net.to(get_device())
    if not load_model_checkpoint(net, checkpoint_path, strict=True):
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
