"""Error slices for the value head (Phase 5).

Value sign-acc + Brier sliced by source (lichess/self-play), game phase
(from the normalized moves-left target), and side-to-move (plane 12 of the
encoded state). Shows WHERE the value head fails.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluation.metrics import SOURCE_CODES, _net_from_checkpoint, load_holdout_rows

BATCH = 256


def _predict(cd, net, device):
    """Columnar-vectorized prediction (2026-08-29 fix: legacy row objects no
    longer exist; load_holdout_rows returns a ColumnarData)."""
    code_to_name = {v: k for k, v in SOURCE_CODES.items()}
    qs, ys, sources, mls, stms = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(cd), BATCH):
            states = np.ascontiguousarray(cd.states[i : i + BATCH], dtype=np.float32)
            x = torch.from_numpy(states).permute(0, 3, 1, 2).to(device)
            _, value, _ = net(x)
            qs.append((value[:, 0] - value[:, 2]).cpu().numpy())
            ys.append(np.clip(np.asarray(cd.values[i : i + BATCH], dtype=np.float32), -1.0, 1.0))
            sources.extend(code_to_name.get(int(c), "unknown") for c in cd.sources[i : i + BATCH])
            mls.extend(float(m) for m in cd.moves_left[i : i + BATCH])
            stms.extend(bool(s[:, :, 12].mean() > 0.5) for s in states)
    return {
        "q": np.concatenate(qs),
        "y": np.concatenate(ys),
        "source": np.array(sources),
        "ml": np.array(mls, dtype=np.float64),
        "stm_white": np.array(stms),
    }


def _slice_metrics(q, y, mask):
    if int(mask.sum()) < 2:
        return None
    qq, yy = q[mask], y[mask]
    brier = float(np.mean((qq - yy) ** 2))
    sign_acc = float(np.mean(np.sign(qq) == np.sign(yy)))
    return {"n": int(mask.sum()), "brier": round(brier, 4), "sign_acc": round(sign_acc, 4)}


def main():
    parser = argparse.ArgumentParser(description="Value-head error slices by source / phase / side-to-move.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--holdout-dir", default="datasets/holdout")
    parser.add_argument("--out", default="diagnostics")
    args = parser.parse_args()

    from beta_chess import get_device

    device = get_device()
    rows = load_holdout_rows(args.holdout_dir)
    if rows is None or len(rows) < 2:
        print("[error_slices] no holdout rows")
        return
    net = _net_from_checkpoint(args.ckpt)
    p = _predict(rows, net, device)

    slices = {
        "source": {src: _slice_metrics(p["q"], p["y"], p["source"] == src) for src in ("lichess", "selfplay")},
        "phase": {
            "opening (ml>0.66)": _slice_metrics(p["q"], p["y"], p["ml"] > 0.66),
            "middlegame (0.33-0.66)": _slice_metrics(p["q"], p["y"], (p["ml"] >= 0.33) & (p["ml"] <= 0.66)),
            "endgame (ml<0.33)": _slice_metrics(p["q"], p["y"], p["ml"] < 0.33),
        },
        "side_to_move": {
            "white": _slice_metrics(p["q"], p["y"], p["stm_white"]),
            "black": _slice_metrics(p["q"], p["y"], ~p["stm_white"]),
        },
    }

    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (group, items) in zip(axes, slices.items(), strict=True):
        labels = [k for k, v in items.items() if v]
        briers = [v["brier"] for v in items.values() if v]
        signs = [v["sign_acc"] for v in items.values() if v]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, briers, width=0.36, label="Brier")
        ax.bar(x + 0.18, signs, width=0.36, label="sign-acc")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, fontsize=8)
        ax.set_title(group)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = os.path.join(args.out, "error_slices.png")
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    json_path = os.path.join(args.out, "error_slices.json")
    with open(json_path, "w") as f:
        json.dump({"ckpt": args.ckpt, "slices": slices}, f, indent=2)

    print(f"[error_slices] {args.ckpt}")
    for group, items in slices.items():
        for label, v in items.items():
            if v:
                print(f"  {group:10s} {label:24s} n={v['n']:6d} brier={v['brier']:.3f} sign_acc={v['sign_acc']:.3f}")
    print(f"  figure -> {fig_path}")
    print(f"  report -> {json_path}")


if __name__ == "__main__":
    main()
