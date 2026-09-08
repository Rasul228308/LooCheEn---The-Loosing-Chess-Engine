#!/usr/bin/env python
"""Unified diagnostics/reporting generator (Step-2 infra).

Consumes immutable logs and writes diagnostics/visuals (PNG) + diagnostics/reports
(JSON/MD). Views: per-iteration, rolling 10-iteration, configurable block, and all.
Families (whenever data is available; otherwise explicit 'not available' reasons):
training dynamics, external strength (book + frozen suite), data distribution,
game/search, resource, and activation/gradient/reliability markers.

No training/evaluation/production mutation. Plotting is optional: JSON/MD always
produced, matplotlib figures only when the library is importable.

Usage:
  python tools/diagnostics_report.py report --all
  python tools/diagnostics_report.py report --iter 235
  python tools/diagnostics_report.py report --rolling 235 --window 10
  python tools/diagnostics_report.py report --block 220 235
  # point --source-dir at diagnostics/archive/dashboards_jsonl for historical data
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_SOURCE = ROOT
DEFAULT_OUT = os.path.join(ROOT, "diagnostics")
LIFECYCLE_NAME = "training_lifecycle.jsonl"
BOOK_NAME = "book_validation_dashboard.jsonl"
SUITE_NAME = "search_quality_dashboard.jsonl"

TRAINING_METRICS = [
    "final_train_loss",
    "best_val_loss",
    "final_train_policy_loss",
    "final_train_value_loss",
    "final_train_moves_left_loss",
    "final_val_policy_loss",
    "final_val_value_loss",
    "selfplay_target_entropy_mean",
    "selfplay_mean_support",
    "unique_rows_after_dedup",
    "total_rows_before_dedup",
    "grad_norm_mean",
]
DATA_METRICS = [
    "external_data_count",
    "replay_rows_loaded",
    "total_rows_before_dedup",
    "unique_rows_after_dedup",
]
BOOK_METRICS = ["value_accuracy", "win_move_top5"]
SUITE_METRICS = ["policy_ce", "policy_kl", "value_error", "top1_overlap", "top5_overlap"]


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


def load_lifecycle(path):
    """latest row per training iteration."""
    out = {}
    for row in iter_jsonl(path):
        i = row.get("iteration")
        if isinstance(i, int):
            out[i] = row
    return out


def ckpt_iter(value) -> int | None:
    m = re.search(r"_iter(\d+)\.pth\.tar$", str(value or ""))
    return int(m.group(1)) if m else None


def load_book(path):
    """map training iteration (global) -> book metric dict (ckpt iter N -> iter N-1)."""
    out = {}
    for row in iter_jsonl(path):
        n = ckpt_iter(row.get("ckpt"))
        if n is not None and n - 1 >= 0:
            out[n - 1] = row
    return out


def load_suite(path, lifecycle):
    """join suite rows to training iterations via lifecycle candidate_output_hash."""
    by_hash = defaultdict(list)
    for row in iter_jsonl(path):
        h = row.get("candidate_checkpoint_hash")
        if h:
            by_hash[h].append(row)
    # hash iteration map from lifecycle (sha1 output hash)
    out = {}
    for i, row in lifecycle.items():
        h = row.get("candidate_output_hash")
        if not h or h not in by_hash:
            continue
        rows = by_hash[h]
        means = {}
        for metric in SUITE_METRICS:
            vals = [r[metric] for r in rows if isinstance(r.get(metric), (int, float))]
            if vals:
                means[metric] = float(statistics.fmean(vals))
        if means:
            out[i] = means
    return out


def load_perf_stages(source_dir):
    """resource/stage seconds from perf_iteration_{i}.jsonl single-row files."""
    out = {}
    for path in sorted(glob.glob(os.path.join(source_dir, "perf_iteration_*.jsonl"))):
        m = re.search(r"perf_iteration_(\d+)\.jsonl$", os.path.basename(path))
        if not m:
            continue
        i = int(m.group(1))
        for row in iter_jsonl(path):
            stage = {k: v for k, v in row.items() if isinstance(v, (int, float)) and k.endswith("_s")}
            if stage:
                out[i] = stage
            break  # single row per file
    return out


def select_iters(all_iters, mode, anchor=None, window=None, start=None, end=None):
    all_iters = sorted(all_iters)
    if mode == "single":
        return sorted({a for a in all_iters if a <= anchor})[-1:] or [anchor]
    if mode == "rolling":
        lo = max(all_iters[0], anchor - max(1, (window or 10) - 1))
        return [i for i in all_iters if lo <= i <= anchor]
    if mode == "block":
        return [i for i in all_iters if (start is None or i >= start) and (end is None or i <= end)]
    return all_iters


def build_series(lifecycle, book, suite, perf, iters):
    training = defaultdict(dict)
    for i in iters:
        row = lifecycle.get(i) or {}
        for metric in TRAINING_METRICS:
            v = row.get(metric)
            if isinstance(v, (int, float)):
                training[metric][i] = float(v)
    book_s = defaultdict(dict)
    for i in iters:
        row = book.get(i) or {}
        for metric in BOOK_METRICS:
            v = row.get(metric)
            if isinstance(v, (int, float)):
                book_s[metric][i] = float(v)
    suite_s = defaultdict(dict)
    for i in iters:
        row = suite.get(i) or {}
        for metric in SUITE_METRICS:
            v = row.get(metric)
            if isinstance(v, (int, float)):
                suite_s[metric][i] = float(v)
    data = defaultdict(dict)
    for i in iters:
        row = lifecycle.get(i) or {}
        for metric in DATA_METRICS:
            v = row.get(metric)
            if isinstance(v, (int, float)):
                data[metric][i] = float(v)
    resource = defaultdict(dict)
    for i in iters:
        row = perf.get(i) or {}
        for k, v in row.items():
            resource[k][i] = float(v)
    return {"training": training, "book": book_s, "suite": suite_s, "data": data, "resource": resource}


def family_points(series_family):
    return {m: dict(pts) for m, pts in series_family.items() if pts}


def make_png(fig_dir, name, fig):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, name + ".png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def render_family(name, points, out_dir, view_label):
    """Write family JSON/MD and, if matplotlib is available, a combined PNG."""
    md_lines = [f"# {name} ({view_label})", ""]
    json_path = os.path.join(out_dir, name + ".json")
    md_path = os.path.join(out_dir, name + ".md")
    os.makedirs(out_dir, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=1, sort_keys=True)
    png_path = None
    series = [m for m, pts in points.items() if len(pts) >= 1]
    if series:
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(max(1, (len(series) + 1) // 2), 2, figsize=(12, 3.4 * ((len(series) + 1) // 2)))
            axes = np.atleast_1d(axes).ravel()
            for ax, metric in zip(axes, series, strict=False):
                pts = points[metric]
                xs = sorted(pts)
                ax.plot(xs, [pts[x] for x in xs], marker="o", ms=3)
                ax.set_title(metric)
                ax.grid(alpha=0.3)
            for ax in axes[len(series):]:
                ax.axis("off")
            fig.suptitle(f"{name} — {view_label}")
            fig.tight_layout()
            png_path = make_png(os.path.dirname(json_path), name, fig)
        except Exception as exc:  # matplotlib optional
            png_path = None
            md_lines.append(f"> figure skipped: {type(exc).__name__}: {exc}")
    md_lines.append(f"- source json: `{os.path.relpath(json_path, ROOT)}`")
    if png_path:
        md_lines.append(f"- figure: `{os.path.relpath(png_path, ROOT)}`")
    md_lines.append("")
    for metric in series:
        pts = points[metric]
        xs = sorted(pts)
        vals = [pts[x] for x in xs]
        md_lines.append(f"## {metric} (n={len(xs)})")
        md_lines.append("")
        md_lines.append("| iter | value |")
        md_lines.append("|---|---|")
        for x, v in zip(xs, vals, strict=True):
            md_lines.append(f"| {x} | {v:.4f} |")
        md_lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    return {"json": json_path, "md": md_path, "png": png_path}


def report(cfg) -> int:
    source_dir = cfg.source_dir
    lifecycle = load_lifecycle(os.path.join(source_dir, LIFECYCLE_NAME))
    book = load_book(os.path.join(source_dir, BOOK_NAME))
    suite = load_suite(os.path.join(source_dir, SUITE_NAME), lifecycle)
    perf = load_perf_stages(source_dir)
    all_iters = sorted(set(lifecycle) | set(book) | set(suite) | set(perf))
    if not all_iters:
        print("[diag] no source rows found; nothing to report")
        return 2
    iters = select_iters(
        all_iters,
        mode=cfg.mode,
        anchor=cfg.anchor,
        window=cfg.window,
        start=cfg.start,
        end=cfg.end,
    )
    if not iters:
        print("[diag] selected iteration set is empty")
        return 2
    series = build_series(lifecycle, book, suite, perf, iters)
    view_label = {
        "all": f"iters {iters[0]}-{iters[-1]} (all)",
        "single": f"iter {cfg.anchor}",
        "rolling": f"rolling {cfg.anchor} (window {cfg.window or 10})",
        "block": f"block {iters[0]}-{iters[-1]}",
    }[cfg.mode]
    base = os.path.join(cfg.out_dir, "reports")
    figbase = os.path.join(cfg.out_dir, "visuals")
    produced = {}
    for family in ("training", "book", "suite", "data", "resource"):
        points = family_points(series[family])
        out = os.path.join(base, family)
        fig_out = os.path.join(figbase, family)
        # PNG family folder doubles as the figure dir; figures also mirrored under visuals.
        rendered = render_family(family, points, out, view_label)
        if rendered["png"]:
            os.makedirs(fig_out, exist_ok=True)
            fig_name = os.path.basename(rendered["png"])
            os.replace(rendered["png"], os.path.join(fig_out, fig_name))
            rendered["png"] = os.path.join(fig_out, fig_name)
        produced[family] = rendered
    availability = {}
    for family in ("training", "book", "suite", "data", "resource"):
        availability[family] = {
            "metrics_with_data": sorted(family_points(series[family])),
            "reason": None,
        }
    availability["activation_gradient"] = {
        "metrics_with_data": [],
        "reason": "not available: no runs/iter*/activations.jsonl source wired yet",
    }
    availability["reliability"] = {
        "metrics_with_data": [],
        "reason": "not available: run tools/reliability.py per candidate (external source)",
    }
    report_obj = {
        "view": view_label,
        "iters": iters,
        "families": produced,
        "availability": availability,
        "source_dir": source_dir,
    }
    report_path = os.path.join(cfg.out_dir, "reports", "overview.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_obj, f, indent=1, sort_keys=True)
    print(f"[diag] wrote overview -> {report_path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--iter", type=int)
    g.add_argument("--rolling", type=int)
    p.add_argument("--window", type=int, default=10)
    g.add_argument("--block", nargs=2, type=int, metavar=("START", "END"))
    p.add_argument("--source-dir", default=DEFAULT_SOURCE)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if args.cmd != "report":
        return 2
    if args.iter is not None:
        mode, anchor = "single", args.iter
    elif args.rolling is not None:
        mode, anchor = "rolling", args.rolling
    elif args.block is not None:
        mode, anchor, start, end = "block", None, args.block[0], args.block[1]
    else:
        mode, anchor, start, end = "all", None, None, None
    cfg = type("Cfg", (), {"mode": mode, "anchor": anchor, "window": args.window,
                           "start": start if mode == "block" else None,
                           "end": end if mode == "block" else None,
                           "source_dir": os.path.abspath(args.source_dir),
                           "out_dir": os.path.abspath(args.out_dir)})()
    return report(cfg)


if __name__ == "__main__":
    sys.exit(main())
