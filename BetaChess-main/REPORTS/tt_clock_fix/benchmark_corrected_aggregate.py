"""Aggregate corrected native-search benchmark runs and draw comparison plots.

Inputs are the JSON files written by ``tools/benchmark_search_corrected.py``.
Only aggregate medians/spreads and matched-work signatures are emitted; raw
per-repeat rows stay in the run files.

Usage (from BetaChess-main/):
    python REPORTS/tt_clock_fix/benchmark_corrected_aggregate.py \
        --input-dir /tmp/opencode/betachess_bench \
        --out-dir REPORTS/tt_clock_fix
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = {
    "wsl-cpu-t2": "wsl_cpu.json",
    "windows-cpu-t4": "win_cpu_t4.json",
    "wsl-cuda": "wsl_cuda.json",
    "windows-cuda": "win_cuda.json",
}
SWEEPS = {
    "wsl-cpu": {1: "sweep_wsl_cpu_t1.json", 2: "sweep_wsl_cpu_t2.json", 4: "sweep_wsl_cpu_t4.json"},
    "windows-cpu": {1: "sweep_win_cpu_t1.json", 2: "sweep_win_cpu_t2.json", 4: "sweep_win_cpu_t4.json"},
}
SCENARIOS = ("forced", "few", "many")
MODES = ("cold", "reuse")
COLORS = {
    "wsl-cpu-t2": "#4c78a8",
    "windows-cpu-t4": "#9ecae9",
    "wsl-cuda": "#f58518",
    "windows-cuda": "#ffbf79",
}
LABELS = {
    "wsl-cpu-t2": "WSL CPU (t2)",
    "windows-cpu-t4": "Windows CPU (t4)",
    "wsl-cuda": "WSL CUDA",
    "windows-cuda": "Windows CUDA",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _selected_environment(run: dict) -> dict:
    env = run["environment"]
    return {
        "label": run["label"],
        "platform": env["platform"],
        "device": env["device"],
        "dtype": env["dtype"],
        "python": env["python"],
        "torch": env["torch"],
        "cuda": env.get("cuda", {}),
        "threads": env["threads"],
        "interop_threads": env["interop_threads"],
        "workers": env["workers"],
        "cpu_count": env["cpu_count"],
        "checkpoint_sha256": env["checkpoint"]["sha256"],
        "extension": env["extension"],
        "git": env["git"],
        "command": env["command"],
    }


def _compact_summary(summary: dict) -> dict:
    keep = (
        "n",
        "search_ms",
        "full_ms",
        "handle_ms",
        "nn_evals",
        "simulations",
        "tt_hits",
        "inference_batches",
        "batch_sizes_observed",
        "statuses",
        "best_actions",
    )
    return {key: {field: value for field, value in row.items() if field in keep} for key, row in summary.items()}


def _scenario_medians(run: dict, reads: int) -> dict:
    out = {}
    for scenario in SCENARIOS:
        for mode in MODES:
            key = f"{scenario}/{reads}/0/{mode}"
            row = run["summary"].get(key)
            if row is None:
                continue
            out[f"{scenario}/{mode}"] = {
                "median": row["search_ms"]["median"],
                "p10": row["search_ms"]["p10"],
                "p90": row["search_ms"]["p90"],
                "spread": row["search_ms"]["spread"],
                "full_median": row["full_ms"]["median"],
                "nn_evals": row["nn_evals"]["median"],
                "simulations": row["simulations"]["median"],
                "tt_hits": row["tt_hits"]["median"],
                "inference_batches": row["inference_batches"]["median"],
                "batch_sizes": row["batch_sizes_observed"],
            }
    return out


def _matched_across_env(runs: dict) -> dict:
    keys = set()
    for run in runs.values():
        keys.update(run["checks"]["matched_work"])
    out = {}
    for key in sorted(keys):
        per_env = {}
        for name, run in runs.items():
            item = run["checks"]["matched_work"].get(key)
            if item is not None:
                per_env[name] = {
                    "cold": item["cold"],
                    "fresh_tree": item["fresh_tree"],
                    "same_counters_and_best": item["same_counters_and_best"],
                }
        signatures = {json.dumps(v["cold"], sort_keys=True) for v in per_env.values()}
        out[key] = {
            "per_environment": per_env,
            "cold_signature_identical_across_environments": len(signatures) == 1,
        }
    return out


def _setup(run: dict) -> dict:
    phase = run["phase_summary"]
    return {
        "model_setup_ms": run["model_setup_ms"],
        "params_resolution_ms": run["params_resolution_ms"],
        "total_setup_ms": run["total_setup_ms"],
        "breakdown_ms": run["setup_breakdown_ms"],
        "handle_construction_ms": phase["handle_construction_ms"],
        "cold_first_search_end_to_end_ms": phase["cold_first_search_end_to_end_ms"],
        "definitions": phase["definitions"],
    }


def build(input_dir: Path) -> dict:
    runs = {name: _load(input_dir / filename) for name, filename in RUNS.items()}
    sweeps = {
        platform: {
            str(threads): {
                "total_setup_ms": run["total_setup_ms"],
                "cold_median": run["phase_summary"]["cold_search_ms"]["median"],
                "fresh_median": run["phase_summary"]["fresh_tree_warm_runtime_search_ms"]["median"],
                "reuse_median": run["phase_summary"]["reuse_search_ms"]["median"],
                "checks_ok": run["checks"]["ok"],
            }
            for threads, filename in files.items()
            for run in (_load(input_dir / filename),)
        }
        for platform, files in SWEEPS.items()
    }
    fingerprint_path = input_dir / "fingerprint_overhead.json"
    if not fingerprint_path.exists():
        fingerprint_path = Path(__file__).with_name("fingerprint_overhead.json")
    fingerprint = _load(fingerprint_path)

    out = {
        "task": "corrected-native-search-benchmark",
        "correction": {
            "historical_claim": "Windows vs WSL performance comparison",
            "valid_interpretation": (
                "Both historical arms ran CPU inference. The script never called .cuda(); "
                "_make_infer selected the device from CPU model parameters."
            ),
            "replacement": "Explicit device/checkpoint/seed/threads, matched checkpoint bytes, "
            "device-placement and reset checks, synchronized wall-clock search timing.",
        },
        "checkpoint": {
            "sha256": runs["wsl-cpu-t2"]["environment"]["checkpoint"]["sha256"],
            "size": runs["wsl-cpu-t2"]["environment"]["checkpoint"]["size"],
            "state_fingerprint": runs["wsl-cpu-t2"]["loaded_state_fingerprint"],
            "seed": runs["wsl-cpu-t2"]["seed"],
            "note": "identical bytes used by every selected run",
        },
        "runs": {
            name: {
                "environment": _selected_environment(run),
                "setup": _setup(run),
                "checks": {
                    "ok": run["checks"]["ok"],
                    "device_placement": run["checks"]["device_placement"],
                    "checkpoint_repeatability": run["checks"]["checkpoint_repeatability"],
                    "unavailable_device_fails": run["checks"]["unavailable_device_fails"],
                    "threads": run["checks"]["threads"],
                    "workers": run["checks"]["workers"],
                },
                "scenarios_64": _scenario_medians(run, 64),
                "scenarios_200": _scenario_medians(run, 200),
                "summary": _compact_summary(run["summary"]),
                "gpu_diag": run.get("gpu_diag"),
            }
            for name, run in runs.items()
        },
        "matched_work_across_environments": _matched_across_env(runs),
        "thread_sweeps": sweeps,
        "fingerprint_overhead": fingerprint,
        "plot_files": [
            "plots/corrected_cold_64.png",
            "plots/corrected_reuse_64.png",
            "plots/corrected_setup_breakdown.png",
            "plots/corrected_cpu_thread_sweep.png",
        ],
    }
    return out


def _bar_labels(ax, bars, values):
    for bar, value in zip(bars, values, strict=False):
        x = bar.get_width() + max(values) * 0.01
        y = bar.get_y() + bar.get_height() / 2
        ax.text(x, y, f"{value:.1f}", va="center", fontsize=8)


def plot_search(data: dict, out_dir: Path, mode: str) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    height = 0.19
    y = range(len(SCENARIOS))
    for offset, (name, run) in zip((-1.5, -0.5, 0.5, 1.5), data["runs"].items(), strict=False):
        values = [run["scenarios_64"][f"{scenario}/{mode}"]["median"] for scenario in SCENARIOS]
        positions = [i + offset * height for i in y]
        bars = ax.barh(positions, values, height=height, label=LABELS[name], color=COLORS[name])
        _bar_labels(ax, bars, values)
    ax.set_yticks(list(y), [f"{s} (64 reads)" for s in SCENARIOS])
    ax.set_xlabel("synchronized wall-clock search median (ms)")
    ax.set_title("Cold search" if mode == "cold" else "TT/tree reuse search")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"corrected_{mode}_64.png", dpi=160)
    plt.close(fig)


def plot_setup(data: dict, out_dir: Path) -> None:
    parts = ("model_init", "checkpoint_load", "device_move", "placement_preflight", "params_resolution")
    names = list(data["runs"])
    values = {part: [data["runs"][name]["setup"]["breakdown_ms"][part] for name in names] for part in parts}
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bottom = [0.0] * len(names)
    colors = ("#4c78a8", "#72b7b2", "#f58518", "#b279a2", "#54a24b")
    for part, color in zip(parts, colors, strict=False):
        ax.bar(names, values[part], bottom=bottom, label=part.replace("_", " "), color=color)
        bottom = [b + v for b, v in zip(bottom, values[part], strict=False)]
    for i, total in enumerate(bottom):
        ax.text(i, total + max(bottom) * 0.015, f"{total:.0f}", ha="center", fontsize=8)
    ax.set_ylabel("milliseconds")
    ax.set_title("Setup before first search (explicit, not hidden)")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "corrected_setup_breakdown.png", dpi=160)
    plt.close(fig)


def plot_sweep(data: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for platform, sweep in data["thread_sweeps"].items():
        threads = sorted(int(t) for t in sweep)
        values = [sweep[str(t)]["cold_median"] for t in threads]
        color = "#4c78a8" if platform.startswith("wsl") else "#f58518"
        ax.plot(threads, values, marker="o", label=platform, color=color)
        for t, value in zip(threads, values, strict=False):
            ax.annotate(f"{value:.0f}", (t, value), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("torch CPU threads")
    ax.set_ylabel("aggregate cold search median (ms)")
    ax.set_title("CPU thread sweep (selected: WSL t2, Windows t4)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "corrected_cpu_thread_sweep.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    data = build(args.input_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "plots").mkdir(exist_ok=True)
    (args.out_dir / "benchmark_corrected.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    plot_search(data, args.out_dir / "plots", "cold")
    plot_search(data, args.out_dir / "plots", "reuse")
    plot_setup(data, args.out_dir / "plots")
    plot_sweep(data, args.out_dir / "plots")
    result = {
        "aggregate": str(args.out_dir / "benchmark_corrected.json"),
        "plots": data["plot_files"],
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
