#!/usr/bin/env python
"""Read-only replay-capacity preflight (P4 replay-horizon workstream).

Measures the real on-disk replay generations of one all-position arm:
fresh rows per generation, on-disk bytes, load/select/dedup cost, and estimated
resident RAM for candidate capacities expressed in *recent generations*.

It is strictly read-only: it loads/slices/deduplicates shards but never writes,
evicts, or mutates any replay store, dataset, checkpoint, or production file.

Usage:
  python tools/replay_capacity_preflight.py \
      --exp experiments/position_sampling_ab_control_10iter_audited_c20 \
      --arm control_all_positions \
      --out diagnostics/replay_capacity_preflight
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from beta_chess import replay_capacity as rc  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rss_mb():
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def _generation_shards(arm_root: str, iteration: int) -> list:
    folder = os.path.join(arm_root, "datasets", f"iter{iteration}")
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".npz", ".pkl"))
    )


def _generation_rows(shards: list) -> int:
    """Row count from npz headers (states/length key) without materializing states."""
    import numpy as np

    total = 0
    for path in shards:
        try:
            if path.lower().endswith(".npz"):
                with np.load(path, allow_pickle=False) as data:
                    if "states" in data:
                        total += int(data["states"].shape[0])
                    elif "values" in data:
                        total += int(data["values"].shape[0])
            else:
                import pickle

                with open(path, "rb") as f:
                    obj = pickle.load(f)
                total += len(obj) if obj is not None else 0
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] could not count rows in {path}: {exc}")
    return total


def _disk_bytes(shards: list) -> int:
    return sum(os.path.getsize(p) for p in shards if os.path.exists(p))


def _discover_generations(arm_root: str, newest: int, scan: int) -> list:
    gens = []
    for it in range(newest, newest - scan, -1):
        shards = _generation_shards(arm_root, it)
        if not shards:
            continue
        gens.append(
            {
                "iteration": it,
                "shards": len(shards),
                "rows": _generation_rows(shards),
                "disk_bytes": _disk_bytes(shards),
                "paths": shards,
            }
        )
    return gens


def _load_and_measure(paths: list, cap: int, arm_root: str) -> dict:
    """Load real shards, concat, cap, dedup; return wall time + estimated RAM."""
    from beta_chess import data_loader as dl

    rss0 = _rss_mb()
    t0 = time.perf_counter()
    cd = None
    loaded_rows = 0
    for p in paths:
        shard = dl._load_training_shard(p, "self_play")
        if shard is None or len(shard) == 0:
            continue
        loaded_rows += len(shard)
        cd = shard if cd is None else dl._concat_columnar([cd, shard])
    t_load = time.perf_counter() - t0
    rss1 = _rss_mb()
    if cd is None:
        return {"loaded_rows": 0}
    t1 = time.perf_counter()
    cd = dl._cap_columnar(cd, cap) if cap and len(cd) > cap else cd
    t_cap = time.perf_counter() - t1
    t2 = time.perf_counter()
    deduped = dl.dedup_columnar(cd)
    t_dedup = time.perf_counter() - t2
    mem = dl._estimate_columnar_memory(deduped)
    return {
        "loaded_rows": loaded_rows,
        "capped_rows": len(cd),
        "deduped_rows": len(deduped),
        "load_s": round(t_load, 3),
        "cap_s": round(t_cap, 3),
        "dedup_s": round(t_dedup, 3),
        "total_s": round(t_load + t_cap + t_dedup, 3),
        "est_columnar_mb": round(mem / (1024 * 1024), 1),
        "rss_delta_mb": (round(rss1 - rss0, 1) if (rss1 is not None and rss0 is not None) else None),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="experiments/position_sampling_ab_control_10iter_audited_c20")
    ap.add_argument("--arm", default="control_all_positions")
    ap.add_argument("--out", default="diagnostics/replay_capacity_preflight")
    ap.add_argument("--newest-iter", type=int, default=255)
    ap.add_argument("--scan-generations", type=int, default=8)
    ap.add_argument("--current-cap", type=int, default=15000)
    ap.add_argument("--target-generations", type=float, default=4.0)
    ap.add_argument("--hard-max-rows", type=int, default=250000)
    ap.add_argument("--benchmark", action="store_true", help="load/dedup real shards for the recommended capacity")
    args = ap.parse_args(argv)

    arm_root = os.path.abspath(os.path.join(args.exp, args.arm))
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)

    gens = _discover_generations(arm_root, args.newest_iter, args.scan_generations)
    if not gens:
        blocked = {
            "classification": "BLOCKED_REPLAY_PREFLIGHT_NO_GENERATIONS",
            "arm_root": arm_root.replace("\\", "/"),
            "note": "No replay generations (datasets/iterN shards) found.",
        }
        with open(os.path.join(out, "BLOCKED_REPLAY_PREFLIGHT.md"), "w", encoding="utf-8") as f:
            f.write("# BLOCKED_REPLAY_PREFLIGHT\n\n" + json.dumps(blocked, indent=2) + "\n")
        print(json.dumps(blocked, indent=2))
        return 2

    fresh_sizes = [g["rows"] for g in gens]
    fresh_median = int(statistics.median(fresh_sizes))

    candidates = [
        ("current", args.current_cap),
        ("1_generation", rc.capacity_for_generations(fresh_median, 1, args.hard_max_rows)),
        ("3_generations", rc.capacity_for_generations(fresh_median, 3, args.hard_max_rows)),
        ("4_generations", rc.capacity_for_generations(fresh_median, 4, args.hard_max_rows)),
        ("6_generations", rc.capacity_for_generations(fresh_median, 6, args.hard_max_rows)),
    ]
    # dedupe identical caps, keep order
    seen = set()
    uniq = []
    for name, cap in candidates:
        if cap in seen:
            continue
        seen.add(cap)
        uniq.append((name, cap))
    candidates = uniq

    rows = []
    for name, cap in candidates:
        selection = rc.select_generation_aware(
            rc.generation_inventory({g["iteration"]: g["rows"] for g in gens}),
            current_iteration=args.newest_iter + 1,
            global_cap=cap,
        )
        gens_used = selection.generations_used
        rows.append(
            [
                name,
                cap,
                selection.total_rows,
                gens_used,
                selection.oldest_age_iterations,
                rc.generations_for_capacity(fresh_median, cap),
            ]
        )

    with open(os.path.join(out, "tables", "capacity_preflight.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "global_cap_rows", "selected_rows", "generations_used",
                    "oldest_age_iterations", "approximate_generations"])
        w.writerows(rows)

    benchmark = None
    recommended_cap = dict(candidates).get("4_generations", fresh_median * 4)
    recommended_cap = min(recommended_cap, args.hard_max_rows)
    if args.benchmark:
        paths = []
        selected = rc.select_generation_aware(
            rc.generation_inventory({g["iteration"]: g["rows"] for g in gens}),
            current_iteration=args.newest_iter + 1,
            global_cap=recommended_cap,
            per_generation_cap=0,
        )
        want = {s.insertion_iteration for s in selected.selected}
        for g in gens:
            if g["iteration"] in want:
                paths.extend(g["paths"])
        benchmark = _load_and_measure(paths, recommended_cap, arm_root)

    recommended = {
        "schema": "recommended_large_replay_capacity_v1",
        "generated_utc": _now(),
        "arm_root": arm_root.replace("\\", "/"),
        "observed_generations": len(gens),
        "fresh_rows_per_generation_median": fresh_median,
        "fresh_rows_per_generation_min": min(fresh_sizes),
        "fresh_rows_per_generation_max": max(fresh_sizes),
        "current_cap_rows": args.current_cap,
        "recommended_global_cap_rows": recommended_cap,
        "recommended_target_generations": args.target_generations,
        "recommended_generations_retained": rc.generations_for_capacity(fresh_median, recommended_cap),
        "hard_max_rows": args.hard_max_rows,
        "per_generation_cap_rows": 0,
        "benchmark": benchmark,
        "note": (
            "Generation-aware capacity: retain explicit recent generations under the global cap; "
            "no arbitrary raw row count. The recommended cap stays within the declared hard ceiling."
        ),
    }
    with open(os.path.join(out, "recommended_large_replay_capacity.json"), "w", encoding="utf-8") as f:
        json.dump(recommended, f, indent=2, sort_keys=True)

    # plots
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ages = [args.newest_iter + 1 - g["iteration"] for g in gens]
    ax.bar([str(a) for a in ages], [g["rows"] for g in gens])
    ax.set_xlabel("generation age (iterations)")
    ax.set_ylabel("rows available")
    ax.set_title("Replay rows per generation (all-position arm)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "plots", "replay_age_baseline.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [r[0] for r in rows]
    ax.bar(labels, [r[1] for r in rows])
    ax.set_ylabel("rows (global cap)")
    ax.set_title("Candidate replay capacities (row cap)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "plots", "replay_memory_loader_cost.png"), dpi=110)
    plt.close(fig)

    md = [
        "# Replay capacity preflight (read-only)",
        "",
        f"Generated (UTC): {recommended['generated_utc']}",
        f"Arm: `{arm_root.replace(chr(92), '/')}`",
        "",
        "## Observed generations",
        "",
        f"- generations scanned: {len(gens)}",
        f"- fresh rows per generation: median {fresh_median}, min {min(fresh_sizes)}, max {max(fresh_sizes)}",
        "",
        "## Candidate capacities",
        "",
        "| candidate | global cap (rows) | selected rows | generations used | approx generations |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[5]} |")
    md += [
        "",
        "## Recommendation",
        "",
        f"- global cap: {recommended_cap} rows",
        f"- retained recent generations (at observed fresh size): {recommended['recommended_generations_retained']}",
        f"- hard ceiling (rows): {args.hard_max_rows}",
    ]
    if benchmark:
        md += [
            "",
            "## Benchmark (real shards, recommended capacity)",
            "",
            f"- loaded {benchmark.get('loaded_rows')} rows; capped {benchmark.get('capped_rows')}; "
            f"deduped {benchmark.get('deduped_rows')}",
            f"- load {benchmark.get('load_s')}s, cap {benchmark.get('cap_s')}s, dedup {benchmark.get('dedup_s')}s, "
            f"total {benchmark.get('total_s')}s",
            f"- estimated ColumnarData RAM {benchmark.get('est_columnar_mb')} MB "
            f"(process RSS delta {benchmark.get('rss_delta_mb')} MB)",
        ]
    md += ["", "Read-only: no replay store, dataset, checkpoint, or production file was modified.", ""]
    with open(os.path.join(out, "capacity_preflight.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(json.dumps({"recommended": recommended, "candidates": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
