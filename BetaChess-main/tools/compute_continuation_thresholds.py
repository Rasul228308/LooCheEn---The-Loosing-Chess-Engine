#!/usr/bin/env python
"""Compute + freeze the strength-safety deterioration thresholds for the
sample40 monitored continuation, from HISTORICAL healthy-block variation.

Amendment 6 of the approved plan: the strong-deterioration threshold must be
computed and frozen BEFORE the run from prior dashboard variation, not
hand-picked after seeing c10/c20 results. If no historical variance is
available for a metric, that metric is marked advisory-only (no numeric
threshold is invented).

Inputs (immutable archived dashboards under diagnostics/archive/dashboards_jsonl):
  book_validation_dashboard.jsonl   -> per-iteration value_accuracy / win_move_top5
  search_quality_dashboard.jsonl    -> per-position rows; aggregated per candidate hash
  training_lifecycle.jsonl          -> maps candidate_output_hash -> iteration
  holdout_diagnostic.jsonl          -> per-candidate holdout policy/value metrics

Output: a frozen thresholds JSON (default diagnostics/continuation_thresholds.json)
with, per metric family + metric:
  - direction            ('higher' = larger better, 'lower' = smaller better)
  - hist_threshold       = 3 * std of non-overlapping 10-point block means over
                           the healthy historical window (floor: tiny epsilon)
  - abs_threshold        = practical absolute floor recorded in the manifest
  - effective_threshold  = max(hist_threshold, abs_threshold)
  - data_present         = bool (False -> advisory-only, no numeric threshold)
  - n_blocks / n_points  = coverage of the historical window used

The driver freezes this file into the experiment manifest at prepare time so the
deterioration rule is fixed before any training iteration runs.

Usage:
  python tools/compute_continuation_thresholds.py \
      --source-dir diagnostics/archive/dashboards_jsonl \
      --out diagnostics/continuation_thresholds.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import statistics
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BOOK_NAME = "book_validation_dashboard.jsonl"
SUITE_NAME = "search_quality_dashboard.jsonl"
LIFECYCLE_NAME = "training_lifecycle.jsonl"
HOLDOUT_NAME = "holdout_diagnostic.jsonl"

BLOCK_SIZE = 10  # the continuation's cadence block (10 iterations)

# metric -> (direction, abs_threshold)
# direction: 'higher' = larger is better; 'lower' = smaller is better.
BOOK_METRICS = {
    "value_accuracy": ("higher", 0.05),
    "win_move_top5": ("higher", 0.05),
}
SUITE_METRICS = {
    "policy_ce": ("lower", 0.50),
    "policy_kl": ("lower", 0.30),
    "value_error": ("lower", 0.05),
    "top1_overlap": ("higher", 0.10),
    "top5_overlap": ("higher", 0.10),
    "action_regret": ("lower", 0.10),
    "legal_policy_mass": ("higher", 0.05),
}
# holdout fields are schema-dependent; we map the ones historically present.
HOLDOUT_METRICS = {
    "policy_ce": ("lower", 0.50),
    "value_brier": ("lower", 0.05),
    "value_sign_accuracy": ("higher", 0.05),
}


def iter_jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue


def ckpt_iter(value):
    m = re.search(r"_iter(\d+)\.pth\.tar$", str(value or ""))
    return int(m.group(1)) if m else None


def _now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_book_series(path):
    """per-iteration book metric dicts (ckpt iter N -> row at iter N-1)."""
    out = {}
    for row in iter_jsonl(path):
        n = ckpt_iter(row.get("ckpt"))
        if n is not None and n - 1 >= 0:
            out[n - 1] = row
    return out


def load_suite_series(path, lifecycle):
    """aggregate per-position suite rows -> per-iteration metric means.

    Suite rows carry candidate_checkpoint_hash; lifecycle rows carry
    candidate_output_hash, so we can map each candidate hash to its training
    iteration. Rows whose hash is not in the lifecycle are aggregated by hash
    and mapped to a synthetic index (only used for variation, not decision).
    """
    by_hash = defaultdict(list)
    for row in iter_jsonl(path):
        h = row.get("candidate_checkpoint_hash")
        if h:
            by_hash[h].append(row)

    hash_to_iter = {}
    for i, row in lifecycle.items():
        h = row.get("candidate_output_hash")
        if h and h not in hash_to_iter:
            hash_to_iter[h] = i

    out = {}
    for h, rows in by_hash.items():
        means = {}
        for metric in SUITE_METRICS:
            vals = [r[metric] for r in rows if isinstance(r.get(metric), (int, float))]
            if vals:
                means[metric] = float(statistics.fmean(vals))
        if not means:
            continue
        it = hash_to_iter.get(h)
        if it is None:
            it = len(out) + 100000  # unmapped candidates -> synthetic tail index
        out[it] = means
    return out, hash_to_iter


def load_holdout_series(path):
    """per-candidate holdout metrics keyed by a synthetic sequential index."""
    out = {}
    idx = 0
    for row in iter_jsonl(path):
        m = {}
        if isinstance(row.get("policy"), dict) and isinstance(
            row["policy"].get("ce"), (int, float)
        ):
            m["policy_ce"] = float(row["policy"]["ce"])
        val = row.get("value") or {}
        if isinstance(val.get("brier"), (int, float)):
            m["value_brier"] = float(val["brier"])
        if isinstance(val.get("sign_accuracy"), (int, float)):
            m["value_sign_accuracy"] = float(val["sign_accuracy"])
        if m:
            out[idx] = m
            idx += 1
    return out


def block_means(series, metric, block_size=BLOCK_SIZE):
    """non-overlapping block means over the sorted iteration points."""
    its = sorted(series)
    vals = []
    for i in its:
        v = series[i].get(metric)
        if isinstance(v, (int, float)):
            vals.append(float(v))
    if not vals:
        return []
    blocks = []
    for start in range(0, len(vals), block_size):
        chunk = vals[start : start + block_size]
        blocks.append(float(statistics.fmean(chunk)))
    return blocks


def compute_metric(series, metric, direction, abs_threshold):
    """Compute frozen thresholds for one metric from historical block means."""
    bm = block_means(series, metric)
    n_points = sum(1 for i in series if isinstance(series[i].get(metric), (int, float)))
    if len(bm) < 2:
        return {
            "data_present": False,
            "reason": "insufficient historical block coverage",
            "n_blocks": len(bm),
            "n_points": n_points,
        }
    sd = statistics.pstdev(bm) if len(bm) > 1 else 0.0
    hist_threshold = 3.0 * sd
    hist_threshold = max(
        hist_threshold, 1e-6
    )  # floor so a zero-variance metric still has a bound
    return {
        "data_present": True,
        "direction": direction,
        "n_blocks": len(bm),
        "n_points": n_points,
        "block_means": [round(v, 6) for v in bm],
        "block_mean_min": round(min(bm), 6),
        "block_mean_max": round(max(bm), 6),
        "block_mean_std": round(sd, 6),
        "hist_threshold": round(hist_threshold, 6),
        "abs_threshold": float(abs_threshold),
        "effective_threshold": round(max(hist_threshold, abs_threshold), 6),
    }


def compute(source_dir, out_path):
    # lifecycle: iteration -> row (for suite hash -> iteration mapping)
    lifecycle_rows = {}
    for row in iter_jsonl(os.path.join(source_dir, LIFECYCLE_NAME)):
        i = row.get("iteration")
        if isinstance(i, int):
            lifecycle_rows[i] = row

    book = load_book_series(os.path.join(source_dir, BOOK_NAME))
    suite, _hash_map = load_suite_series(
        os.path.join(source_dir, SUITE_NAME), lifecycle_rows
    )
    holdout = load_holdout_series(os.path.join(source_dir, HOLDOUT_NAME))

    families = {
        "book": {m: compute_metric(book, m, *spec) for m, spec in BOOK_METRICS.items()},
        "search_quality": {
            m: compute_metric(suite, m, *spec) for m, spec in SUITE_METRICS.items()
        },
        "holdout": {
            m: compute_metric(holdout, m, *spec) for m, spec in HOLDOUT_METRICS.items()
        },
    }

    result = {
        "schema_version": 1,
        "computed_at_utc": _now_utc(),
        "source_dir": os.path.abspath(source_dir).replace("\\", "/"),
        "block_size": BLOCK_SIZE,
        "method": (
            "hist_threshold = 3 * std of non-overlapping 10-point block means over the "
            "healthy historical window; effective = max(hist, abs). data_present=False "
            "means the metric stays advisory-only (no numeric threshold invented)."
        ),
        "families": families,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"[thresholds] wrote {os.path.abspath(out_path)}")
    for fam, metrics in families.items():
        for metric, rec in metrics.items():
            if rec.get("data_present"):
                print(
                    f"  {fam:15s} {metric:20s} hist={rec['hist_threshold']:.4f} "
                    f"abs={rec['abs_threshold']:.4f} eff={rec['effective_threshold']:.4f} "
                    f"n_blocks={rec['n_blocks']}"
                )
            else:
                print(f"  {fam:15s} {metric:20s} ADVISORY-ONLY ({rec.get('reason')})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source-dir",
        default=os.path.join(ROOT, "diagnostics", "archive", "dashboards_jsonl"),
    )
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "diagnostics", "continuation_thresholds.json"),
    )
    args = ap.parse_args(argv)
    return compute(args.source_dir, args.out)


if __name__ == "__main__":
    sys.exit(main())
