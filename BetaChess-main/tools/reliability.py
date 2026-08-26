"""Reliability diagram + Brier score for the value head (Phase 5).

Bins predicted q = value[:,0] - value[:,2] against holdout outcomes and plots
the binned mean prediction vs the true outcome frequency (perfect
calibration = the diagonal).
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluation.metrics import _net_from_checkpoint, load_holdout_rows

BATCH = 256


def main():
    parser = argparse.ArgumentParser(description="Reliability diagram + Brier for the value head.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--holdout-dir", default="datasets/holdout")
    parser.add_argument("--out", default="diagnostics")
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    from beta_chess import get_device

    device = get_device()
    rows = [r for r in load_holdout_rows(args.holdout_dir) if r[6] == "lichess"]
    if len(rows) < 2:
        print("[reliability] no lichess-outcome rows in holdout")
        return

    net = _net_from_checkpoint(args.ckpt)
    qs, ys = [], []
    with torch.no_grad():
        for i in range(0, len(rows), BATCH):
            chunk = rows[i : i + BATCH]
            states = np.stack([np.asarray(r[0], dtype=np.float32) for r in chunk])
            vals = np.array([float(r[2]) for r in chunk])
            _, value, _ = net(torch.from_numpy(states).permute(0, 3, 1, 2).to(device))
            qs.append((value[:, 0] - value[:, 2]).cpu().numpy())
            ys.append(np.clip(vals, -1.0, 1.0))
    q = np.concatenate(qs)
    y = np.concatenate(ys)
    brier = float(np.mean((q - y) ** 2))
    corr = float(np.corrcoef(q, y)[0, 1])

    edges = np.linspace(-1.0, 1.0, args.bins + 1)
    centers, means, trues = [], [], []
    for i in range(args.bins):
        mask = (q >= edges[i]) & (q < edges[i + 1])
        centers.append((edges[i] + edges[i + 1]) / 2)
        means.append(float(q[mask].mean()) if np.any(mask) else float("nan"))
        trues.append(float(y[mask].mean()) if np.any(mask) else float("nan"))

    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([-1, 1], [-1, 1], "k--", linewidth=0.8, label="perfect calibration")
    ax.plot(centers, trues, marker="o", markersize=4, linewidth=1.2, label="observed")
    ax.set_title(f"Value-head reliability — Brier {brier:.4f}, corr {corr:.3f}")
    ax.set_xlabel("predicted q")
    ax.set_ylabel("observed outcome")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig_path = os.path.join(args.out, "reliability.png")
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    bins_out = []
    for i in range(args.bins):
        n_bin = int(np.sum((q >= edges[i]) & (q < edges[i + 1])))
        bins_out.append(
            {
                "edge_lo": float(edges[i]),
                "edge_hi": float(edges[i + 1]),
                "n": n_bin,
                "pred_mean": means[i],
                "true_mean": trues[i],
            }
        )
    report = {
        "ckpt": args.ckpt,
        "n": int(len(q)),
        "brier": round(brier, 4),
        "corr": round(corr, 4),
        "bins": bins_out,
    }
    json_path = os.path.join(args.out, "reliability.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[reliability] n={report['n']} brier={report['brier']} corr={report['corr']}")
    print(f"  figure -> {fig_path}")
    print(f"  report -> {json_path}")


if __name__ == "__main__":
    main()
