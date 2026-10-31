"""Render compact CPU/CUDA self-play comparison plots from aggregate.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _throughput(data: dict, out: Path) -> None:
    pairs = data["paired"]
    x = np.arange(len(pairs))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title, ylabel in (
        (axes[0], "plies_per_s", "Steady-state throughput", "plies / second"),
        (axes[1], "games_per_hour", "Self-play game rate", "games / hour"),
    ):
        cpu = [p[f"cpu_{key}"] for p in pairs]
        cuda = [p[f"cuda_{key}"] for p in pairs]
        ax.bar(x - width / 2, cpu, width, label="CPU", color="#4477aa")
        ax.bar(x + width / 2, cuda, width, label="CUDA", color="#cc6677")
        ax.set_xticks(x, [f"pair {p['pair']}" for p in pairs])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    median_ratio = data["bootstrap"]["median"]
    ci_low = data["bootstrap"]["ci95_low"]
    axes[0].text(
        0.02,
        0.96,
        f"paired median ratio {median_ratio:.2f}x\n95% bootstrap CI low {ci_low:.2f}x",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
    )
    fig.suptitle("BetaChess self-play: CPU vs CUDA (same checkpoint, seeds, 64 reads, 4 games/run)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _latency(data: dict, out: Path) -> None:
    pairs = data["paired"]
    x = np.arange(len(pairs))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(x - width / 2, [p["cpu_move_median_ms"] for p in pairs], width, label="CPU", color="#4477aa")
    axes[0].bar(x + width / 2, [p["cuda_move_median_ms"] for p in pairs], width, label="CUDA", color="#cc6677")
    axes[0].set_title("Move latency: median")
    axes[0].set_ylabel("milliseconds / move")
    axes[0].set_xticks(x, [f"pair {p['pair']}" for p in pairs])
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, [p["cpu_move_p90_ms"] for p in pairs], width, label="CPU", color="#4477aa")
    axes[1].bar(x + width / 2, [p["cuda_move_p90_ms"] for p in pairs], width, label="CUDA", color="#cc6677")
    axes[1].set_title("Move latency: p90")
    axes[1].set_xticks(x, [f"pair {p['pair']}" for p in pairs])
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle("Move latency by paired run (end-to-end search, synchronized CUDA)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _batch_distribution(data: dict, out: Path) -> None:
    hist = data["measurement"]["cpu"]["batch_histogram"]
    sizes = [int(k) for k in hist]
    counts = [hist[k] for k in hist]
    cuda_hist = data["measurement"]["cuda"]["batch_histogram"]
    cuda_counts = [cuda_hist.get(str(s), 0) for s in sizes]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(sizes, counts, width=0.9, label="CPU", color="#4477aa")
    ax.plot(sizes, cuda_counts, color="#cc6677", marker=".", linewidth=1.2, label="CUDA")
    ax.set_yscale("log")
    ax.set_xlabel("actual inference batch size")
    ax.set_ylabel("calls (log scale)")
    ax.set_title("Actual inference batch-size distribution (identical matched work)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _startup(data: dict, out: Path) -> None:
    labels = ["setup", "warmup", "measured 4 games", "end-to-end"]
    cpu = data["overhead"]["cpu"]
    cuda = data["overhead"]["cuda"]
    # Per-run medians; warmed/measured values come from the raw run records.
    cpu_values = [
        cpu["setup_ms_median"],
        np.median([r["warmup_wall_ms"] for r in data["runs"]["cpu"]]),
        np.median([r["end_to_end_ms"] - r["warmup_wall_ms"] - r["setup_ms"] for r in data["runs"]["cpu"]]),
        np.median([r["end_to_end_ms"] for r in data["runs"]["cpu"]]),
    ]
    cuda_values = [
        cuda["setup_ms_median"],
        np.median([r["warmup_wall_ms"] for r in data["runs"]["cuda"]]),
        np.median([r["end_to_end_ms"] - r["warmup_wall_ms"] - r["setup_ms"] for r in data["runs"]["cuda"]]),
        np.median([r["end_to_end_ms"] for r in data["runs"]["cuda"]]),
    ]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x - width / 2, cpu_values, width, label="CPU", color="#4477aa")
    ax.bar(x + width / 2, cuda_values, width, label="CUDA", color="#cc6677")
    ax.set_xticks(x, labels)
    ax.set_yscale("log")
    ax.set_ylabel("milliseconds (log scale)")
    ax.set_title("Startup and steady-state cost (median per 4-game run)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    for i, value in enumerate(cpu_values):
        ax.text(i - width / 2, value * 1.08, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
    for i, value in enumerate(cuda_values):
        ax.text(i + width / 2, value * 1.08, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, default=Path(__file__).with_name("aggregate.json"))
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).with_name("plots"))
    args = parser.parse_args()
    data = _load(args.aggregate)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _throughput(data, args.out_dir / "throughput.png")
    _latency(data, args.out_dir / "latency.png")
    _batch_distribution(data, args.out_dir / "batch_distribution.png")
    _startup(data, args.out_dir / "startup.png")


if __name__ == "__main__":
    main()
