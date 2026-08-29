"""BetaChess checkpoint I/O — model save/load, crash-resume support."""

import os

import torch


def _get_checkpoint_defaults():
    """Lazy-load architecture metadata from cached config."""
    from config import load_config

    t = load_config().training
    return {
        "input_channels": t.input_channels,
        "num_residual_blocks": t.num_residual_blocks,
        "conv_channels": t.conv_channels,
        "se_channels": t.se_channels,
        "policy_channels": t.policy_channels,
        "value_fc_size": t.value_fc_size,
        "moves_left_fc_size": t.moves_left_fc_size,
    }


def get_model_config():
    d = _get_checkpoint_defaults()
    return {
        "input_channels": d["input_channels"],
        "move_representation_size": 4672,
        "num_residual_blocks": d["num_residual_blocks"],
        "conv_channels": d["conv_channels"],
        "se_channels": d["se_channels"],
        "policy_channels": d["policy_channels"],
        "value_fc_size": d["value_fc_size"],
        "moves_left_fc_size": d["moves_left_fc_size"],
        "value_head": "wdl",
        "policy_head": "conv_8x8x73",
    }


def save_model_checkpoint(net, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "model_config": get_model_config(),
        },
        path,
    )


def load_model_checkpoint(net, path, strict=True):
    if not os.path.exists(path):
        return False

    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    current_state = net.state_dict()
    compatible = {}
    skipped = []

    for key, value in state_dict.items():
        if key in current_state and current_state[key].shape == value.shape:
            compatible[key] = value
        else:
            skipped.append(key)

    missing = [key for key in current_state if key not in compatible]
    if strict and (skipped or missing):
        print(
            f"Checkpoint {path} is not compatible with the current model "
            f"({len(skipped)} mismatched, {len(missing)} missing tensors)."
        )
        return False

    current_state.update(compatible)
    net.load_state_dict(current_state)
    if skipped or missing:
        print(
            f"Loaded compatible subset from {path}; skipped {len(skipped)} "
            f"mismatched and {len(missing)} missing tensors."
        )
    return True


def _crash_path(iteration):
    return f"model_data/crash_resume_iter{iteration + 1}.pth.tar"


def _save_crash_checkpoint(
    net,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    counter,
    ema_val,
    train_losses,
    val_losses,
    saved_best,
    scaler,
    iteration,
    train_policy_losses=None,
    train_value_losses=None,
    train_moves_left_losses=None,
    val_policy_losses=None,
    val_value_losses=None,
    val_moves_left_losses=None,
):
    path = _crash_path(iteration)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "model_state_dict": net.state_dict(),
        "model_config": get_model_config(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "counter": int(counter),
        "ema_val": None if ema_val is None else float(ema_val),
        "train_losses": [float(x) for x in train_losses],
        "val_losses": [float(x) for x in val_losses],
        "saved_best": bool(saved_best),
    }
    if train_policy_losses is not None:
        state["train_policy_losses"] = [float(x) for x in train_policy_losses]
        state["train_value_losses"] = [float(x) for x in train_value_losses]
        state["train_moves_left_losses"] = [float(x) for x in train_moves_left_losses]
        state["val_policy_losses"] = [float(x) for x in val_policy_losses]
        state["val_value_losses"] = [float(x) for x in val_value_losses]
        state["val_moves_left_losses"] = [float(x) for x in val_moves_left_losses]
    torch.save(state, path)
    print(f"[Crash] Checkpoint saved at epoch {epoch} -> {path}")


def _load_crash_checkpoint(net, optimizer, scheduler, scaler, iteration):
    path = _crash_path(iteration)
    if not os.path.exists(path):
        return None
    try:
        state = torch.load(path, map_location="cpu")
        saved_config = state.get("model_config")
        if saved_config is not None:
            current_config = get_model_config()
            if saved_config != current_config:
                print(
                    f"[Crash] Skip stale resume checkpoint — model config changed:\n"
                    f"  saved:   {saved_config}\n"
                    f"  current: {current_config}"
                )
                os.remove(path)
                return None
        net.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        state_dict_scaler = state.get("scaler_state_dict", {})
        if state_dict_scaler:
            scaler.load_state_dict(state_dict_scaler)
        result = {
            "epoch": state["epoch"],
            "best_val_loss": state["best_val_loss"],
            "counter": state["counter"],
            "ema_val": state.get("ema_val"),
            "train_losses": state.get("train_losses", []),
            "val_losses": state.get("val_losses", []),
            "train_policy_losses": state.get("train_policy_losses", []),
            "train_value_losses": state.get("train_value_losses", []),
            "train_moves_left_losses": state.get("train_moves_left_losses", []),
            "val_policy_losses": state.get("val_policy_losses", []),
            "val_value_losses": state.get("val_value_losses", []),
            "val_moves_left_losses": state.get("val_moves_left_losses", []),
            "saved_best": state.get("saved_best", False),
        }
        print(f"[Crash] Resuming from epoch {result['epoch']} ({path})")
        return result
    except Exception as exc:
        print(f"[Crash] Failed to load crash checkpoint {path}: {exc}")
        return None


def _delete_crash_checkpoint(iteration):
    path = _crash_path(iteration)
    if os.path.exists(path):
        try:
            os.remove(path)
            print(f"[Crash] Deleted resume checkpoint {path}")
        except OSError:
            pass


def _cleanup_old_checkpoints(keep_last=10, protected=None):
    """Delete old bXcY checkpoints, keeping the newest ``keep_last``.

    ``protected``: iterable of absolute paths that must NEVER be deleted —
    the pinned SPRT baseline and the current iteration's input/output
    checkpoints. Default 3 wiped the pinned baseline + benchmark anchors
    mid-block (2026-08-29 incident: iter28 baseline deleted -> gate crash;
    iter23 anchor and iter28 reference destroyed).
    """
    import glob
    import re

    protected = {os.path.abspath(p) for p in (protected or [])}
    d = _get_checkpoint_defaults()
    prefix = f"current_net_b{d['num_residual_blocks']}c{d['conv_channels']}"
    pattern = f"model_data/{prefix}_iter*.pth.tar"

    def iter_num(path):
        m = re.search(r"_iter(\d+)\.pth\.tar$", path)
        return int(m.group(1)) if m else -1

    # Numeric sort: lexicographic order makes iter10 < iter2, which kept the
    # wrong checkpoints and deleted the just-trained newest one (2026-08
    # incident: iter20 + iter18/19/0 deleted, only 7/8/9 survived).
    files = sorted(glob.glob(pattern), key=iter_num)
    keep_last = max(1, keep_last)
    candidates = [p for p in files if os.path.abspath(p) not in protected]
    if len(candidates) <= keep_last:
        return
    for path in candidates[:-keep_last]:
        try:
            os.remove(path)
            print(f"Cleaned up old checkpoint: {path}")
        except OSError:
            pass
