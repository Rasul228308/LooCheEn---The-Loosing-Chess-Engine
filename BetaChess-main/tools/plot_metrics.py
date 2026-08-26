"""Phase 4 charts — one line chart per metric from poc_metrics.jsonl.

Each metric is judged independently (no composite). The benchmark score vs
random stays a sanity line only (bench_opponent=random rows).
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRIC_FIELDS = [
    "score_vs_best5",
    "score_vs_best20",
    "sprt_result",
    "sprt_games",
    "policy_top1_holdout",
    "policy_loss_holdout",
    "value_brier_holdout",
    "value_corr_holdout",
    "value_sign_acc_holdout",
    "value_zeroed_delta",
]


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _series(rows, field, where=lambda r: True):
    pts = [(r["iteration"], r[field]) for r in rows if where(r) and r.get(field) is not None]
    pts.sort()
    return ([p[0] for p in pts], [p[1] for p in pts])


def main():
    parser = argparse.ArgumentParser(description="Plot per-metric line charts from poc_metrics.jsonl.")
    parser.add_argument("--metrics", default="poc_metrics.jsonl")
    parser.add_argument("--out", default="diagnostics/metrics")
    parser.add_argument("--sprt-results", action="store_true", help="plot sprt_result (categorical) too")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load_rows(args.metrics)
    if not rows:
        print(f"no rows in {args.metrics}")
        return
    iters = [r["iteration"] for r in rows]
    print(f"loaded {len(rows)} metric rows (iterations {min(iters)}-{max(iters)})")

    numeric = [f for f in METRIC_FIELDS if f not in ("sprt_result",)]
    if args.sprt_results:
        numeric.append("sprt_result")

    for field in numeric:
        x, y = _series(rows, field)
        if not y:
            print(f"  (no data for {field})")
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.2)
        ax.set_title(f"{field} per iteration")
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{field}.png"), dpi=130)
        plt.close(fig)
        print(f"  {field}: {len(y)} points -> {os.path.join(args.out, f'{field}.png')}")

    x, y = _series(rows, "bench_score", where=lambda r: str(r.get("bench_opponent", "")) == "random")
    if y:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.2, label="vs random (sanity only)")
        ax.set_title("bench_score vs random per iteration (sanity line)")
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "bench_vs_random.png"), dpi=130)
        plt.close(fig)
        print(f"  bench_vs_random: {len(y)} points")


if __name__ == "__main__":
    main()
