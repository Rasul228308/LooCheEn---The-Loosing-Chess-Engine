"""Endgame (solved) validation — shard loading, sampling, WDL accuracy.

Extracted from pipeline.py. Config is read lazily via ``load_config()``;
``apply_promotion_gate`` (evaluation/promotion) drives the gate.
"""

import random
import sys

import numpy as np
import torch

from beta_chess import (
    ChessNet,
    _apply_fallback_source,
    _coerce_dataset_rows,
    _coerce_policy,
    _iter_shard_files,
    _source_weights,
    get_device,
    load_model_checkpoint,
)


def ensure_solved_val_data():
    from config import load_config

    e = load_config().evaluation
    if not e.endgame_validation_enabled:
        return
    shards = _iter_shard_files(e.solved_val_dir)
    if shards:
        print(f"Found {len(shards)} existing solved validation shards in {e.solved_val_dir}")
        return
    print(f"No solved validation data found in {e.solved_val_dir}; auto-generating...")
    cmd = (
        "python -c \"import sys; sys.path.insert(0,'_project_support/extensions/data'); "
        "from game_generation import generate_all_val_data; generate_all_val_data('"
        + e.solved_val_dir
        + "')\""
    )
    print(f"[warn] No solved validation data found — generate manually with: {cmd}", file=sys.stderr)
    print("Endgame validation will be skipped. Generate manually with the command above.")


def _sample_rows_from_solved_npz(shard_path, num_samples):
    """Memory-efficient: sample rows from a solved npz shard without loading all rows into memory."""
    with np.load(shard_path, allow_pickle=True, encoding="latin1") as shard:
        if "rows" in shard:
            raw_rows = _apply_fallback_source(shard["rows"].tolist(), "solved")
            rows = _coerce_dataset_rows(raw_rows)
            n = min(num_samples, len(rows))
            return random.sample(rows, n)

        if "states" not in shard:
            return []

        states = shard["states"]
        num_total = states.shape[0] if states.ndim >= 2 else states.shape[0] // (8 * 8 * 16)

        if "policies" in shard:
            policies_arr = shard["policies"]
        elif "moves" in shard:
            policies_arr = shard["moves"]
        elif "move_indices" in shard:
            policies_arr = shard["move_indices"]
        else:
            return []

        values = shard["values"] if "values" in shard else np.zeros(num_total)
        q_values = shard.get("q_values", None)

        n_sample = min(num_samples, num_total)
        indices = random.sample(range(num_total), n_sample)
        spw, svw, _ = _source_weights("solved")

        rows = []
        for idx in indices:
            if states.ndim == 1:
                start = idx * 8 * 8 * 16
                state = states[start : start + 8 * 8 * 16].reshape(8, 8, 16).astype(np.float32)
            else:
                state = np.asarray(states[idx], dtype=np.float32)

            policy = _coerce_policy(policies_arr[idx])
            val = float(values[idx])
            q_v = float(q_values[idx]) if q_values is not None else val
            rows.append(
                [
                    state,
                    policy.astype(np.float32),
                    val,
                    q_v,
                    float(spw),
                    float(svw),
                    "solved",
                    float("nan"),
                ]
            )
        return rows


def evaluate_endgame_accuracy(model_path, solved_val_dir, sample_size):
    shards = _iter_shard_files(solved_val_dir)
    if not shards:
        print(f"No solved validation shards found in {solved_val_dir}; skipping endgame check")
        return None, 0

    device = get_device()
    net = ChessNet()
    net.to(device)
    if not load_model_checkpoint(net, model_path, strict=True):
        raise RuntimeError(f"Could not load {model_path}")
    net.eval()

    # Only load a few shards to avoid OOM (each shard contains ~20K positions)
    # We need at most `sample_size` positions (default 10K); 2-3 shards is plenty
    num_shards_to_load = min(len(shards), max(2, sample_size // 20000 + 2))
    selected_shards = random.sample(shards, num_shards_to_load)

    sampled_rows = []
    for shard in selected_shards:
        if len(sampled_rows) >= sample_size:
            break
        try:
            remaining = sample_size - len(sampled_rows)
            shard_rows = _sample_rows_from_solved_npz(shard, remaining)
            sampled_rows.extend(shard_rows)
        except Exception as e:
            print(f"Error loading solved shard {shard}: {e}")

    if len(sampled_rows) == 0:
        return None, 0

    random.shuffle(sampled_rows)

    correct = 0
    with torch.no_grad():
        for i in range(0, len(sampled_rows), 256):
            batch = sampled_rows[i : i + 256]
            states_np = np.stack([np.asarray(row[0], dtype=np.float32) for row in batch])
            states = torch.from_numpy(states_np).permute(0, 3, 1, 2).to(device)
            values_true = np.array([float(row[2]) for row in batch])

            _, value_out, _ = net(states)
            pred_classes = torch.argmax(value_out, dim=1).cpu().numpy()
            true_classes = _wdl_true_classes(values_true)
            correct += (pred_classes == true_classes).sum()

    accuracy = correct / len(sampled_rows)
    return accuracy, len(sampled_rows)


def _wdl_true_classes(values):
    # Class encoding matches the value head: 0=win, 1=draw, 2=loss.
    return np.where(values > 0.5, 0, np.where(values < -0.5, 2, 1))
