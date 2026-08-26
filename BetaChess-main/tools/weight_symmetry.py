"""Weight-symmetry / duplicate-neuron detector (Phase 5).

For each conv layer: pairwise filter cosine similarity (duplicate filters),
per-channel gradient cosine across a batch (lockstep channels), and gradient
degeneracy (dying vs redundant channels). Writes a JSON report plus a
heatmap of the most-redundant layer.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from beta_chess import diagnostics as diag
from evaluation.metrics import _net_from_checkpoint, load_holdout_rows

BATCH = 64


def _worst_layer(stats, key):
    best_name, best_val = None, -1.0
    for name, v in stats.items():
        if v.get(key, 0.0) > best_val:
            best_name, best_val = name, v[key]
    return best_name, best_val


def _heatmap(sim, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim, cmap="viridis", vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("filter index")
    ax.set_ylabel("filter index")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Duplicate/weight-symmetry detector for a checkpoint.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--holdout-dir", default="datasets/holdout")
    parser.add_argument("--out", default="diagnostics")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    from beta_chess import get_device

    device = get_device()
    net = _net_from_checkpoint(args.ckpt)
    rows = load_holdout_rows(args.holdout_dir)
    if len(rows) < 2:
        print("[weight_symmetry] need >= 2 holdout rows for the gradient batch")
        return
    states = torch.from_numpy(
        np.stack([np.asarray(r[0], dtype=np.float32) for r in rows[:BATCH]])
    ).permute(0, 3, 1, 2)
    states = states[: min(BATCH, len(rows))].to(device)

    filters = diag.filter_cosine_similarity(net, threshold=args.threshold, top_k=args.top_k)
    grads = diag.channel_grad_similarity(net, states, device, threshold=args.threshold, top_k=args.top_k)
    degen = diag.channel_grad_degeneracy(net, states, device)

    report = {
        "ckpt": args.ckpt,
        "threshold": args.threshold,
        "filter_duplicates": filters,
        "channel_grad_lockstep": grads,
        "channel_grad_degeneracy": degen,
        "worst": {
            "filter_layer": _worst_layer(filters, "max_sim"),
            "grad_lockstep_layer": _worst_layer(grads, "max_sim"),
        },
    }
    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "weight_symmetry.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[weight_symmetry] {args.ckpt}")
    print(f"  duplicate filter pairs (> {args.threshold}):")
    for name, v in filters.items():
        if v["duplicate_pairs"]:
            top = v["top_pairs"][:2]
            print(f"    {name}: {v['duplicate_pairs']} pairs ({v['dup_pct']}%) max_sim={v['max_sim']} top={top}")
    print(f"  lockstep channel-grad pairs (> {args.threshold}):")
    for name, v in grads.items():
        if v["duplicate_pairs"]:
            print(f"    {name}: {v['duplicate_pairs']} pairs max_sim={v['max_sim']}")
    print("  gradient degeneracy:")
    for name, v in degen.items():
        if v["zero_norm_channels"] or v["max_pairwise_corr"] > 0.9:
            print(f"    {name}: zero-norm={v['zero_norm_channels']} max_corr={v['max_pairwise_corr']}")

    worst_name, worst_val = _worst_layer(filters, "max_sim")
    if worst_name is not None and worst_val > 0.5:
        w = dict(net.named_modules())[worst_name].weight.detach().float().cpu()
        w_n = w.view(w.size(0), -1)
        sim = (w_n / w_n.norm(dim=1).clamp_min(1e-12)[:, None]) @ (w_n / w_n.norm(dim=1).clamp_min(1e-12)[:, None]).T
        heat_path = os.path.join(args.out, "filter_sim_heatmap.png")
        _heatmap(sim.numpy(), f"{worst_name} filter cosine similarity", heat_path)
        print(f"  heatmap -> {heat_path} (worst layer {worst_name}, max_sim={worst_val:.3f})")
    print(f"  report -> {json_path}")


if __name__ == "__main__":
    main()
