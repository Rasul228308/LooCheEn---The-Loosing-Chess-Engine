#!/usr/bin/env python

import json
import os
import sys

import torch
import torch.multiprocessing as mp

import beta_chess
from beta_chess import ChessNet, get_device, load_model_checkpoint
from MCTS import MCTS_self_play, load_settings as mcts_load_settings


_ARCH_GLOBALS = [
    "NUM_RESIDUAL_BLOCKS", "CONV_CHANNELS", "SE_CHANNELS",
    "POLICY_CHANNELS", "VALUE_FC_SIZE", "MOVES_LEFT_FC_SIZE",
]


def _override_arch(config_dict):
    saved = {}
    for key in _ARCH_GLOBALS:
        saved[key] = getattr(beta_chess, key)
    mapping = {
        "num_residual_blocks": "NUM_RESIDUAL_BLOCKS",
        "conv_channels": "CONV_CHANNELS",
        "se_channels": "SE_CHANNELS",
        "policy_channels": "POLICY_CHANNELS",
        "value_fc_size": "VALUE_FC_SIZE",
        "moves_left_fc_size": "MOVES_LEFT_FC_SIZE",
    }
    _FALLBACK_DEFAULTS = {
        "moves_left_fc_size": 64,
    }
    for config_key, global_name in mapping.items():
        if config_key in config_dict:
            setattr(beta_chess, global_name, int(config_dict[config_key]))
        elif config_key in _FALLBACK_DEFAULTS:
            setattr(beta_chess, global_name, int(_FALLBACK_DEFAULTS[config_key]))
    return saved


def _restore_arch(saved):
    for key, value in saved.items():
        setattr(beta_chess, key, value)


def get_legacy_model_info(checkpoint_path=None):
    if checkpoint_path is None:
        with open("settings.json") as f:
            cfg = json.load(f).get("legacy_generation", {})
        checkpoint_path = cfg.get("checkpoint_path", "")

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

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    config = ckpt.get("model_config", {})

    saved = _override_arch(config)

    net = ChessNet()
    net.to(get_device())
    ok = load_model_checkpoint(net, checkpoint_path, strict=True)

    _restore_arch(saved)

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
