#!/usr/bin/env python
"""Offline report for the Phase 1 self-play quality gate (tag-only telemetry).

Aggregates the per-worker JSONL records written by
``search.mcts.MCTS_self_play`` (``datasets/iter<N>/_gate_games_worker_*.jsonl``)
into the measurement report the gate was built for:

  * early-threefold rate at <=12 / <=16 / <=20 plies
  * termination-reason histogram
  * game-length percentiles
  * unique-position statistics
  * repeated-prefix concentration (fixed prefix length, default 8 plies)
  * top-K repeated opening prefixes with their early-threefold rates
  * breakdown by worker and start source

It never reads or mutates training data, shards, or any eval artifact.

Usage:
    python tools/quality_gate_report.py <iteration> [--prefix-plies 8] [--top-k 10]
    python tools/quality_gate_report.py --dir datasets/iter48 [--prefix-plies 8]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Any


def iter_records(directory: str):
    """Yield every quality record from ``_gate_games_worker_*.jsonl`` in ``directory``."""
    if not os.path.isdir(directory):
        return
    for name in sorted(os.listdir(directory)):
        if not (name.startswith("_gate_games_worker_") and name.endswith(".jsonl")):
            continue
        path = os.path.join(directory, name)
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def load_records(directory: str) -> list[dict[str, Any]]:
    return list(iter_records(directory))


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def early_threefold_rates(records):
    n = len(records)
    counts = {12: 0, 16: 0, 20: 0}
    for r in records:
        if r.get("termination_reason") == "threefold_repetition":
            pc = int(r["ply_count"])
            for bound in counts:
                if pc <= bound:
                    counts[bound] += 1
    return {f"rate_ply{b}": (c / n if n else 0.0) for b, c in counts.items()}


def termination_histogram(records):
    return dict(Counter(r.get("termination_reason", "unknown") for r in records))


def ply_percentiles(records):
    plies = sorted(int(r["ply_count"]) for r in records)
    if not plies:
        return {"min": None, "p50": None, "p90": None, "p99": None, "max": None, "mean": None, "n": 0}
    return {
        "min": plies[0],
        "p50": _percentile(plies, 0.5),
        "p90": _percentile(plies, 0.9),
        "p99": _percentile(plies, 0.99),
        "max": plies[-1],
        "mean": sum(plies) / len(plies),
        "n": len(plies),
    }


def unique_position_stats(records):
    counts = [int(r["unique_position_count"]) for r in records]
    repeated = sum(1 for r in records if r.get("repeated_position"))
    if not counts:
        return {"mean_unique_positions": None, "repeated_position_rate": None, "n": 0}
    return {
        "mean_unique_positions": sum(counts) / len(counts),
        "repeated_position_rate": repeated / len(counts),
        "n": len(counts),
    }


def repeated_prefix_report(records, prefix_plies=8, top_k=10):
    """Group games by their first ``prefix_plies`` UCI moves.

    Each row reports the prefix's share of attempted games, its early-threefold
    rate, mean length, termination histogram, and the most common repeated
    canonical position key among its early-threefold games (the loop class).
    """
    by_prefix: dict[str, list] = {}
    for r in records:
        moves = list(r.get("uci_moves") or [])
        prefix = tuple(moves[:prefix_plies])
        by_prefix.setdefault(prefix, []).append(r)

    rows = []
    n_total = len(records) or 1
    for prefix, group in by_prefix.items():
        n = len(group)
        early = [r for r in group if r.get("is_early_threefold")]
        loop_keys = Counter(r.get("position_key") for r in early)
        rows.append(
            {
                "prefix_plies": prefix_plies,
                "prefix_uci": list(prefix),
                "count": n,
                "fraction_of_attempted": n / n_total,
                "fraction_early_threefold": (len(early) / n) if n else 0.0,
                "mean_length": sum(int(r["ply_count"]) for r in group) / n if n else 0.0,
                "termination_histogram": dict(Counter(r.get("termination_reason", "unknown") for r in group)),
                "top_repeated_position_keys": [{"position_key": k, "count": c} for k, c in loop_keys.most_common(3)],
            }
        )
    rows.sort(key=lambda row: (row["fraction_early_threefold"], row["count"]), reverse=True)
    return rows[:top_k]


def breakdown(records, key):
    out = {}
    for r in records:
        v = str(r.get(key, "unknown"))
        e = out.setdefault(v, {"attempted_games": 0, "early_threefold_games": 0})
        e["attempted_games"] += 1
        if r.get("is_early_threefold"):
            e["early_threefold_games"] += 1
    for _v, e in out.items():
        e["early_threefold_rate"] = e["early_threefold_games"] / e["attempted_games"] if e["attempted_games"] else 0.0
    return out


def load_lifecycle(lifecycle_path):
    """Map iteration -> {trainer_input_hash, candidate_output_hash} lineage.

    Worker records carry ``parent_model_hash=None`` (the parent is not
    available to a spawned worker); the report attaches the pipeline's recorded
    checkpoint hashes per iteration here so every loop can be traced to its
    model lineage.
    """
    out = {}
    if not os.path.exists(lifecycle_path):
        return out
    with open(lifecycle_path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            it = row.get("iteration")
            if it is None:
                continue
            out[int(it)] = {
                "parent_checkpoint_hash": row.get("trainer_input_hash"),
                "candidate_checkpoint_hash": row.get("candidate_output_hash"),
            }
    return out


def build_report(records, prefix_plies=8, top_k=10, lifecycle=None):
    """Full Phase 1 measurement report from a set of quality records."""
    iterations = sorted({int(r.get("pipeline_iteration", -1)) for r in records})
    lineage = None
    if lifecycle and iterations:
        lineage = {it: lifecycle.get(it) for it in iterations}
    return {
        "attempted_games": len(records),
        "modes_seen": sorted({str(r.get("mode_effective")) for r in records}),
        "degraded_runs": [r.get("game_id") for r in records if r.get("degraded_reason")],
        "lineage_by_iteration": lineage,
        "early_threefold_rates": early_threefold_rates(records),
        "termination_reason_histogram": termination_histogram(records),
        "game_length_plies": ply_percentiles(records),
        "unique_positions": unique_position_stats(records),
        "by_worker": breakdown(records, "worker_id"),
        "by_start_source": breakdown(records, "start_source"),
        "repeated_prefix_concentration": {
            "prefix_plies": prefix_plies,
            "distinct_prefixes": len({tuple(r.get("uci_moves") or [])[:prefix_plies] for r in records}),
            "fraction_in_top_prefixes": sum(
                row["count"] for row in repeated_prefix_report(records, prefix_plies, top_k)
            ) / max(1, len(records)),
        },
        "top_repeated_prefixes": repeated_prefix_report(records, prefix_plies, top_k),
    }


def _resolve_directory(args):
    if args.dir:
        return args.dir
    if args.iteration is not None:
        return f"datasets/iter{args.iteration}"
    raise SystemExit("provide <iteration> or --dir")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("iteration", nargs="?", type=int, help="pipeline iteration (datasets/iterN)")
    ap.add_argument("--dir", help="explicit directory containing _gate_games_worker_*.jsonl")
    ap.add_argument("--prefix-plies", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--lifecycle", default="training_lifecycle.jsonl", help="lineage file (empty string disables)")
    ap.add_argument("--out", help="write the JSON report to this path instead of stdout")
    args = ap.parse_args(argv)

    records = load_records(_resolve_directory(args))
    if not records:
        raise SystemExit(f"no quality-gate records found in {_resolve_directory(args)}")
    lifecycle = load_lifecycle(args.lifecycle) if args.lifecycle else None
    report = build_report(records, prefix_plies=args.prefix_plies, top_k=args.top_k, lifecycle=lifecycle)
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"report written to {args.out} ({len(records)} records)")
    else:
        print(text)
    return report


if __name__ == "__main__":
    main()
