#!/usr/bin/env python
"""activation_analysis.py — visualize how ChessNet neurons fire and learn.

Runs forward-hook activation statistics (dead %, participation ratio),
weight/gradient norms, and value/policy calibration on saved checkpoints and
renders matplotlib figures into diagnostics/. Pure inference plus one
diagnostic backward — no training and no repo state is modified.

Usage:
  python activation_analysis.py --ckpts model_data/current_net_trained8_iter0.pth.tar \
      model_data/current_net_trained8_iter5.pth.tar \
      model_data/current_net_trained8_iter10.pth.tar --out diagnostics
"""

import argparse
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from beta_chess import _iter_shard_files, _load_training_shard, get_device
from beta_chess import diagnostics as diag
from evaluation.arena import load_net_from_checkpoint

matplotlib.use("Agg")

DEVICE = get_device()
LICHESS_DIR = "datasets/human_antichess_strict"
SELFPLAY_DIR = "datasets/iter9"


def load_states(shard_files, source, max_rows, device):
    """Load up to max_rows states (and values for lichess) as one tensor.

    Columnar slices straight from the shard arrays — the legacy version
    stacked per-row Python objects.
    """
    state_chunks, value_chunks = [], []
    total = 0
    for path in shard_files:
        if total >= max_rows:
            break
        try:
            cd = _load_training_shard(path, source)
            if cd is None or len(cd) == 0:
                continue
            take = min(len(cd), max_rows - total)
            state_chunks.append(cd.states[:take])
            if source == "lichess":
                value_chunks.append(cd.values[:take])
            total += take
        except Exception as exc:
            print(f"  skip {path}: {exc}")
    if not state_chunks:
        return None, None
    states = torch.from_numpy(np.concatenate(state_chunks)).permute(0, 3, 1, 2).to(device)
    values = np.concatenate(value_chunks) if value_chunks else None
    return states, values


def short_name(name):
    return name.replace("res_blocks.", "r").replace("outblock.", "o").replace("net.", "")


def collect_activations(net, states):
    hooks, store = diag.register_activation_hooks(net)
    net.eval()
    with torch.no_grad():
        net(states)
    for h in hooks:
        h.remove()
    net.train()
    return {name: act.detach().float().cpu().numpy() for name, act in store.items()}


def save_fig(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=130)
    plt.close(fig)


def calibration_curve(q_pred, y_true, bins=10):
    edges = np.linspace(-1.0, 1.0, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    y_true = np.clip(y_true, -1.0, 1.0)
    means = []
    trues = []
    for i in range(bins):
        mask = (q_pred >= edges[i]) & (q_pred < edges[i + 1])
        means.append(q_pred[mask].mean() if np.any(mask) else np.nan)
        trues.append(y_true[mask].mean() if np.any(mask) else np.nan)
    return centers, np.array(means), np.array(trues)


def plot_bars(ax, labels, data, title, log=False):
    for label, vals in data.items():
        ax.plot(labels, vals, marker="o", markersize=4, linewidth=1.2, label=label)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)
    ax.tick_params(axis="x", rotation=90, labelsize=6)


def main():
    parser = argparse.ArgumentParser(description="Activation/weight diagnostics for ChessNet checkpoints.")
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--out", default="diagnostics")
    parser.add_argument("--max-rows", type=int, default=2048)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    lichess_files = _iter_shard_files(LICHESS_DIR)
    selfplay_files = _iter_shard_files(SELFPLAY_DIR)
    print(f"shards: lichess={len(lichess_files)} selfplay={len(selfplay_files)}")
    states_l, values_l = load_states(lichess_files, "lichess", args.max_rows, DEVICE)
    states_s, _ = load_states(selfplay_files, "selfplay", args.max_rows // 2, DEVICE)
    if states_l is None:
        print("no lichess data loaded; aborting")
        return
    print(f"loaded positions: lichess={len(states_l)} selfplay={0 if states_s is None else len(states_s)}")

    per_ckpt = {}
    for ckpt in args.ckpts:
        name = os.path.splitext(os.path.basename(ckpt))[0]
        print(f"analyzing {name}")
        net = load_net_from_checkpoint(ckpt)
        acts = collect_activations(net, states_l)
        stats = {n: diag.activation_stats(torch.from_numpy(a)) for n, a in acts.items()}
        grads = diag.grads_by_layer(net, states_l[: min(len(states_l), 256)], DEVICE)
        grads = {short_name(n): v for n, v in grads.items()}
        wns = {short_name(n): v for n, v in diag.param_norms(net).items() if v > 0}
        df = {short_name(n): v for n, v in diag.dead_filters(net).items()}

        with torch.no_grad():
            net.eval()
            policy, value, _ = net(states_l)
            net.train()
        q_pred = (value[:, 0] - value[:, 2]).cpu().numpy()
        top1 = policy.max(dim=1)[0].cpu().numpy()
        entropy = -(policy * (policy + 1e-8).log()).sum(dim=1).cpu().numpy()

        per_ckpt[name] = {
            "acts": acts,
            "stats": stats,
            "grads": grads,
            "weight_norms": wns,
            "dead_filters": df,
            "q_pred": q_pred,
            "top1": top1,
            "entropy": entropy,
        }

    first_name = os.path.splitext(os.path.basename(args.ckpts[0]))[0]
    last = args.ckpts[-1]
    last_name = os.path.splitext(os.path.basename(last))[0]
    layer_labels = [short_name(k) for k in list(per_ckpt[first_name]["stats"])]

    def series(field, fn=lambda v: v):
        return {c: [fn(per_ckpt[c]["stats"][k][field]) for k in per_ckpt[c]["stats"]] for c in per_ckpt}

    fig, ax = plt.subplots(figsize=(16, 5))
    plot_bars(ax, layer_labels, series("participation_ratio"), "Participation ratio per layer (lower = collapsed)")
    save_fig(fig, args.out, "participation_ratio.png")

    fig, ax = plt.subplots(figsize=(16, 5))
    plot_bars(ax, layer_labels, series("dead_pct"), "Dead-neuron % per layer")
    save_fig(fig, args.out, "dead_pct.png")

    wn_labels = list(per_ckpt[first_name]["weight_norms"])
    wn_series = {c: [per_ckpt[c]["weight_norms"][k] for k in wn_labels] for c in per_ckpt}
    fig, ax = plt.subplots(figsize=(16, 5))
    plot_bars(ax, wn_labels, wn_series, "Weight L2 norms per module", log=True)
    save_fig(fig, args.out, "weight_norms.png")

    g_labels = list(per_ckpt[first_name]["grads"])
    g_series = {c: [per_ckpt[c]["grads"][k] for k in g_labels] for c in per_ckpt}
    fig, ax = plt.subplots(figsize=(16, 5))
    plot_bars(ax, g_labels, g_series, "Gradient L2 norms per module", log=True)
    save_fig(fig, args.out, "grad_norms.png")

    chosen = list(per_ckpt[last_name]["acts"])[:12]
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, layer in enumerate(chosen):
        a = per_ckpt[last_name]["acts"][layer]
        axes[i].hist(a.ravel(), bins=80, color="#1f77b4", alpha=0.7)
        axes[i].set_title(short_name(layer), fontsize=8)
        axes[i].tick_params(labelsize=6)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Activation histograms - {last_name}", fontsize=12)
    save_fig(fig, args.out, "activation_histograms.png")

    centers, means, trues = calibration_curve(per_ckpt[last_name]["q_pred"], values_l)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(centers, trues, marker="o", label="actual outcome")
    ax.plot(centers, means, marker="s", label="predicted q")
    ax.plot([-1, 1], [-1, 1], "--", color="gray", linewidth=0.8)
    ax.set_xlabel("predicted q bin")
    ax.set_ylabel("mean value")
    ax.set_title(f"Value calibration - {last_name}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    save_fig(fig, args.out, "value_calibration.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(per_ckpt[last_name]["top1"], bins=50, color="#2ca02c", alpha=0.7)
    axes[0].set_title("policy top-1 probability")
    axes[1].hist(per_ckpt[last_name]["entropy"], bins=50, color="#9467bd", alpha=0.7)
    axes[1].set_title("policy entropy")
    fig.suptitle(f"Policy internals - {last_name}", fontsize=11)
    save_fig(fig, args.out, "policy_stats.png")

    summary = {
        ckpt: {
            "dead_pct": {k: round(v["dead_pct"], 2) for k, v in per_ckpt[ckpt]["stats"].items()},
            "participation_ratio": {k: round(v["participation_ratio"], 2) for k, v in per_ckpt[ckpt]["stats"].items()},
            "dead_filters": per_ckpt[ckpt]["dead_filters"],
            "grad_norms": {k: round(v, 4) for k, v in per_ckpt[ckpt]["grads"].items()},
        }
        for ckpt in per_ckpt
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"figures + summary written to {args.out}")


if __name__ == "__main__":
    main()
