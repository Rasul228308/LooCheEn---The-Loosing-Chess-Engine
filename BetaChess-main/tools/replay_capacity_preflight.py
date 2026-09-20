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


def _fingerprint(cd) -> str:
    """Cheap deterministic fingerprint of a ColumnarData (first/last row bytes)."""
    import hashlib

    import numpy as np

    if cd is None or len(cd) == 0:
        return "empty"
    states = np.ascontiguousarray(cd.states)
    head = states[: min(64, len(states))].tobytes()
    tail = states[-min(64, len(states)) :].tobytes()
    h = hashlib.sha256()
    h.update(str(len(states)).encode())
    h.update(head)
    h.update(tail)
    return h.hexdigest()[:16]


def _measure_generation_aware(
    arm_root: str,
    iteration: int,
    cap: int,
    generation_count: int,
    per_gen: int = 0,
    seed: int = 7,
    hard: int = 0,
    allow_above: bool = False,
) -> dict:
    """Measure the ACTUAL generation-aware loader path (read-only).

    ``generation_count`` is the TOTAL number of generation directories eligible
    (including the newest). Builds a minimal cfg namespace and calls the
    production helper so the measured selection is exactly the training path
    (seeded per-generation cap).
    """
    import types

    from beta_chess import data_loader as dl

    cfg = types.SimpleNamespace(
        training=types.SimpleNamespace(
            max_replay_positions=cap,
            replay_recent_generation_count=generation_count,
            replay_per_generation_positions=per_gen,
            replay_hard_max_positions=hard,
            replay_allow_above_hard_max=allow_above,
            replay_selection_seed=seed,
        )
    )
    rss0 = _rss_mb()
    prev = os.getcwd()
    os.chdir(arm_root)
    try:
        t0 = time.perf_counter()
        cd, gens_used = dl._load_replay_generation_aware(iteration, cfg, cap, None)
        load_s = time.perf_counter() - t0
    finally:
        os.chdir(prev)
    rss1 = _rss_mb()
    if cd is None:
        return {"loaded_rows": 0, "generations_used": gens_used}
    t1 = time.perf_counter()
    deduped = dl.dedup_columnar(cd)
    dedup_s = time.perf_counter() - t1
    mem = dl._estimate_columnar_memory(deduped)
    return {
        "cap_rows": cap,
        "generation_count": generation_count,
        "per_generation_cap_rows": per_gen,
        "seed": seed,
        "generations_used": gens_used,
        "selected_rows": len(cd),
        "deduped_rows": len(deduped),
        "load_s": round(load_s, 3),
        "dedup_s": round(dedup_s, 3),
        "total_s": round(load_s + dedup_s, 3),
        "est_columnar_mb": round(mem / (1024 * 1024), 1),
        "rss_delta_mb": (round(rss1 - rss0, 1) if (rss1 is not None and rss0 is not None) else None),
        "fingerprint": _fingerprint(deduped),
    }


def _legacy_measure(arm_root: str, iteration: int) -> dict:
    """Measure the actual legacy loader at the production cap (read-only)."""
    from beta_chess import data_loader as dl

    prev = os.getcwd()
    os.chdir(arm_root)
    try:
        t0 = time.perf_counter()
        cd = dl.load_some_previous_games(iteration)
        elapsed = time.perf_counter() - t0
        return {
            "rows": (len(cd) if cd is not None else 0),
            "elapsed_s": round(elapsed, 3),
            "fingerprint": _fingerprint(cd),
        }
    finally:
        os.chdir(prev)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="experiments/position_sampling_ab_control_10iter_audited_c20")
    ap.add_argument("--arm", default="control_all_positions")
    ap.add_argument("--out", default="diagnostics/replay_capacity_preflight")
    ap.add_argument("--newest-iter", type=int, default=255)
    ap.add_argument("--scan-generations", type=int, default=8)
    ap.add_argument(
        "--candidate-generation-count",
        type=int,
        default=4,
        help="TOTAL generation directories eligible for the configured candidate (including the newest)",
    )
    ap.add_argument("--current-cap", type=int, default=15000)
    ap.add_argument("--target-generations", type=float, default=4.0)
    ap.add_argument("--hard-max-rows", type=int, default=250000)
    ap.add_argument("--benchmark", action="store_true", help="load/dedup real shards for the recommended capacity")
    ap.add_argument("--benchmark-all", action="store_true", help="benchmark every candidate capacity")
    ap.add_argument("--repeat", type=int, default=1, help="repeat the recommended benchmark to prove determinism")
    ap.add_argument(
        "--legacy-compare",
        action="store_true",
        help="also measure the actual legacy loader at the production cap",
    )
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
    selections = {}
    for name, cap in candidates:
        selection = rc.select_generation_aware(
            rc.generation_inventory({g["iteration"]: g["rows"] for g in gens}),
            current_iteration=args.newest_iter + 1,
            global_cap=cap,
        )
        selections[name] = selection
        age_rows = {}
        for s in selection.selected:
            age_rows[s.age_bucket] = age_rows.get(s.age_bucket, 0) + s.selected_rows
        rows.append(
            [
                name,
                cap,
                selection.total_rows,
                selection.generations_used,
                selection.oldest_age_iterations,
                rc.generations_for_capacity(fresh_median, cap),
                age_rows.get("current", 0),
                age_rows.get("1-2", 0),
                age_rows.get("3-5", 0),
                age_rows.get("6-10", 0),
                age_rows.get("11+", 0),
            ]
        )

    with open(os.path.join(out, "tables", "capacity_preflight.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "global_cap_rows", "selected_rows", "generations_used",
                    "oldest_age_iterations", "approximate_generations",
                    "age_current_rows", "age_1_2_rows", "age_3_5_rows", "age_6_10_rows", "age_11plus_rows"])
        w.writerows(rows)

    def _bench(cap):
        return _measure_generation_aware(
            arm_root, args.newest_iter, cap, generation_count=args.scan_generations, per_gen=0, seed=7
        )

    benchmark = None
    benchmarks_by_name = {}
    recommended_cap = dict(candidates).get("4_generations", fresh_median * 4)
    recommended_cap = min(recommended_cap, args.hard_max_rows)
    if args.benchmark_all:
        for name, cap in candidates:
            benchmarks_by_name[name] = _bench(cap)
    if args.benchmark or args.benchmark_all:
        benchmark = benchmarks_by_name.get("4_generations") or _bench(recommended_cap)

    # The actual configured candidate: cap + the declared recent-generation count.
    configured_candidate = _measure_generation_aware(
        arm_root,
        args.newest_iter,
        recommended_cap,
        generation_count=args.candidate_generation_count,
        per_gen=0,
        seed=7,
    )

    deterministic = None
    if args.repeat and args.repeat > 1:
        prints = [_bench(recommended_cap) for _ in range(args.repeat)]
        fingerprints = [p.get("fingerprint") for p in prints]
        deterministic = {
            "repeat": args.repeat,
            "fingerprints": fingerprints,
            "repeatable": len(set(fingerprints)) == 1,
        }

    legacy = None
    if args.legacy_compare:
        legacy = _legacy_measure(arm_root, args.newest_iter)
        legacy["iteration"] = args.newest_iter
        legacy["note"] = "actual legacy loader at the production cap (read-only)"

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
        "configured_candidate": configured_candidate,
        "generation_count_semantics": "TOTAL generation directories including the newest",
        "benchmark": benchmark,
        "benchmarks_by_candidate": benchmarks_by_name,
        "deterministic_repeatability": deterministic,
        "legacy_baseline": legacy,
        "note": (
            "Generation-aware capacity: retain explicit recent generations under the global cap; "
            "no arbitrary raw row count. The recommended cap stays within the declared hard ceiling. "
            "'configured_candidate' is the selection at the declared replay_recent_generation_count; "
            "'benchmarks_by_candidate' use an 8-generation scan so the cap can bind (capacity labels)."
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
        "",
        "## Configured candidate (declared generation count)",
        "",
        "- generation count semantics: TOTAL directories including the newest",
        f"- replay_recent_generation_count: {configured_candidate.get('generation_count')}",
        f"- selected rows: {configured_candidate.get('selected_rows')} over "
        f"{configured_candidate.get('generations_used')} generations",
        f"- deduped rows: {configured_candidate.get('deduped_rows')}; "
        f"est ColumnarData {configured_candidate.get('est_columnar_mb')} MB",
        f"- global cap binding at this count: "
        f"{configured_candidate.get('selected_rows') == recommended_cap}",
    ]
    if benchmarks_by_name:
        md += [
            "",
            "## Benchmark by candidate (actual generation-aware loader, real shards)",
            "",
            "| candidate | selected rows | generations | deduped | load s | dedup s | est MB |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, b in benchmarks_by_name.items():
            md.append(
                f"| {name} | {b.get('selected_rows')} | {b.get('generations_used')} | {b.get('deduped_rows')} | "
                f"{b.get('load_s')} | {b.get('dedup_s')} | {b.get('est_columnar_mb')} |"
            )
    if benchmark:
        md += [
            "",
            "## Benchmark (real shards, recommended capacity)",
            "",
            f"- selected {benchmark.get('selected_rows')} rows over {benchmark.get('generations_used')} generations; "
            f"deduped {benchmark.get('deduped_rows')}",
            f"- load {benchmark.get('load_s')}s, dedup {benchmark.get('dedup_s')}s, "
            f"total {benchmark.get('total_s')}s",
            f"- estimated ColumnarData RAM {benchmark.get('est_columnar_mb')} MB "
            f"(process RSS delta {benchmark.get('rss_delta_mb')} MB)",
        ]
    if deterministic:
        md += [
            "",
            "## Deterministic repeatability",
            "",
            f"- repeats: {deterministic['repeat']}; fingerprints: {deterministic['fingerprints']}; "
            f"repeatable: {deterministic['repeatable']}",
        ]
    if legacy:
        md += [
            "",
            "## Legacy baseline (read-only)",
            "",
            f"- legacy loader rows: {legacy['rows']}; elapsed {legacy['elapsed_s']}s; "
            f"fingerprint {legacy['fingerprint']}",
        ]
    md += ["", "Read-only: no replay store, dataset, checkpoint, or production file was modified.", ""]
    with open(os.path.join(out, "capacity_preflight.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(json.dumps({"recommended": recommended, "candidates": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
