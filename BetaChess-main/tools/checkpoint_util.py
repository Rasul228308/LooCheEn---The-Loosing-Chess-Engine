"""Checkpoint path helpers + crash-resume state (extracted from pipeline.py)."""

import json
import os
import time

from beta_chess import ChessNet, create_beta_net, get_device, load_model_checkpoint
from storage_paths import asset_path, storage_config_active


def checkpoint_prefix():
    from config import load_config

    t = load_config().training
    return f"current_net_b{t.num_residual_blocks}c{t.conv_channels}"


def checkpoint_path(iteration):
    """Read/resume path for a checkpoint.

    Resolution order: an existing local checkpoint, else an existing supplied
    weight under ASSET_ROOT (read-only supply, e.g. F:), else the default local
    write location. Never returns a not-yet-existing ASSET_ROOT path.
    """
    name = f"{checkpoint_prefix()}_iter{iteration}.pth.tar"
    local = os.path.join("./model_data/", name)
    if os.path.exists(local):
        return local
    if storage_config_active():
        supplied = asset_path(f"model_data/{name}")
        if os.path.exists(supplied):
            return supplied
    return local


def checkpoint_output_path(iteration):
    """Write path for a new run checkpoint.

    Always the mutable working directory — never the read-only ASSET_ROOT, so a
    new run can never overwrite an immutable backup/anchor asset even when
    ASSET_ROOT is configured.
    """
    name = f"{checkpoint_prefix()}_iter{iteration}.pth.tar"
    return os.path.join("./model_data/", name)


def save_checkpoint(iteration, status="paused"):
    checkpoint = {
        "last_completed_iteration": iteration,
        "status": status,
        "timestamp": time.time(),
        "device": str(get_device()),
    }
    with open("training_checkpoint.json", "w") as f:
        json.dump(checkpoint, f, indent=4)
    print(f"\nCheckpoint saved: completed up to iteration {iteration}")


def load_checkpoint():
    if os.path.exists("training_checkpoint.json"):
        with open("training_checkpoint.json") as f:
            checkpoint = json.load(f)
        if int(checkpoint.get("last_completed_iteration", -1)) < 0:
            return None
        return checkpoint
    return None


def ensure_checkpoint(iteration):
    path = checkpoint_path(iteration)
    net = ChessNet()

    if os.path.exists(path) and load_model_checkpoint(net, path, strict=True):
        return path

    if iteration == 0:
        print("Creating a fresh initial checkpoint for the current architecture")
        create_beta_net(iteration=0)
        return path

    raise RuntimeError(
        f"Checkpoint {path} is missing or incompatible. Restart from iteration 0 "
        "or provide a compatible model checkpoint."
    )
