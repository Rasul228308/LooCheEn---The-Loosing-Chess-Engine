"""Performance decomposition for the matched-control extension (P4).

MEASUREMENT ONLY. This module ranks pipeline stages by median wall time and
decomposes self-play into the subcomponents that existing telemetry records. It
never changes training, search, data loading, batching, or settings, and its
output is descriptive evidence -- not an optimization or adoption decision.

Reads (read-only):
  <arm>/perf_iteration_*.jsonl               stage wall times + trainer aggregates
  <arm>/datasets/iter*/_perf_worker_*.json   per-worker MCTS profiler + inference panel

Worker semantics (important): workers run in PARALLEL, so an iteration's
self-play wall time is ``max(worker_wall_s)`` while a profiler phase total
summed across workers is an aggregate of parallel work, not wall time. This
module therefore reports per-worker MEDIAN phase seconds (comparable with the
iteration wall) and keeps the summed aggregate separately labelled.

Writes only beneath the requested diagnostics run root:
  reports/performance_decomposition.md, tables/*.csv|.json, plots/*.png
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RUNS_ROOT = os.path.join(ROOT, "diagnostics", "runs")

STAGES = (
    "selfplay_s",
    "train_s",
    "benchmark_s",
    "shadow_sprt_s",
    "metrics_s",
    "checkpoint_s",
    "idle_s",
)

# Rust-side profiler phases that are NOT the Python NN callback.
NATIVE_TREE_PHASES = (
    "select_leaf",
    "child_copy_push",
    "expand_legal_actions",
    "expand_priors",
    "backup",
    "terminal_check",
    "best_move",
    "batch_encode",
)
NN_CALLBACK_PHASE = "network_inference"


def _median(values):
    """Median of finite values (None/NaN ignored); None when empty."""
    v = sorted(x for x in values if x is not None and x == x)
    n = len(v)
    if not n:
        return None
    mid = n // 2
    return v[mid] if n % 2 else (v[mid - 1] + v[mid]) / 2.0


def _as_int(value, default=0):
    """Best-effort int coercion for untrusted telemetry fields (never raises)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default=0.0):
    """Best-effort float coercion for untrusted telemetry fields (never raises)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _maybe_float(value):
    """Float or None when the field is missing/non-numeric (skipped, not zeroed)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _now_utc() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _load_perf_rows(arm_root: str) -> list[dict]:
    """Per-iteration stage rows; malformed lines are skipped, never fatal."""
    rows = []
    for path in sorted(glob.glob(os.path.join(arm_root, "perf_iteration_*.jsonl"))):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if isinstance(obj, dict) and obj.get("iteration") is not None:
                        rows.append(obj)
        except OSError:
            continue
    return rows


def _load_worker_stats(arm_root: str, iteration) -> list[dict]:
    """Raw per-worker JSON for one iteration (empty when absent)."""
    folder = os.path.join(arm_root, "datasets", f"iter{iteration}")
    stats = []
    if not os.path.isdir(folder):
        return stats
    for name in sorted(os.listdir(folder)):
        if not (name.startswith("_perf_worker_") and name.endswith(".json")):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                stats.append(obj)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
    return stats


def _stage_medians(perf_rows: list[dict]) -> dict:
    buckets = {k: [] for k in STAGES}
    for r in perf_rows:
        st = r.get("stages") or {}
        for k in STAGES:
            buckets[k].append(st.get(k))
    return {k: _median(buckets[k]) for k in buckets}
def _worker_telemetry(arm_root: str, perf_rows: list[dict]) -> dict:
    """Per-worker self-play decomposition from raw worker JSONs.

    Returns per-phase MEDIAN seconds over (iteration x worker) samples, the
    median worker wall, throughput medians, and the summed-across-workers
    aggregate kept separately labelled (parallel work, not wall time).
    """
    phase_samples: dict[str, list[float]] = {}
    wall_samples: list[float] = []
    iteration_max_walls: list[float] = []
    iteration_phase_sums: list[dict] = []
    nn_evals_per_s_samples: list[float] = []
    mcts_reads_per_s_samples: list[float] = []
    positions_per_s_samples: list[float] = []
    nn_calls_total = 0
    moves_total = 0
    positions_total = 0
    batch_weighted = 0.0
    fwd_weighted = 0.0
    reads_total = 0
    n_worker_samples = 0
    iterations_with_workers = 0

    for r in perf_rows:
        stats = _load_worker_stats(arm_root, r.get("iteration"))
        if not stats:
            continue
        iterations_with_workers += 1
        it_max_wall = 0.0
        it_evals = 0.0
        it_reads = 0
        it_positions = 0
        it_phase_sums: dict[str, float] = {}
        for w in stats:
            for row in w.get("profiler") or []:
                try:
                    phase = row.get("phase")
                    if phase == "inference_count":
                        continue
                    sec = _maybe_float(row.get("seconds"))
                except AttributeError:
                    continue
                if phase is None or sec is None:
                    continue  # malformed phase row: skipped, never zero-filled
                name = str(phase)
                phase_samples.setdefault(name, []).append(sec)
                it_phase_sums[name] = it_phase_sums.get(name, 0.0) + sec
            wall = _maybe_float(w.get("worker_wall_s"))
            n_worker_samples += 1
            if wall is not None:
                wall_samples.append(wall)
                it_max_wall = max(it_max_wall, wall)
            moves = _as_int(w.get("moves"))
            pos = _as_int(w.get("positions"))
            it_positions += pos
            positions_total += pos
            moves_total += moves
            reads = _as_int(w.get("reads_per_game")) * moves
            it_reads += reads
            reads_total += reads
            inf = w.get("infer") or {}
            c = _as_int(inf.get("count"))
            if c:
                nn_calls_total += c
                b = _as_float(inf.get("batch_mean"))
                batch_weighted += c * b
                it_evals += c * b
                fwd_weighted += c * _as_float(inf.get("forward_ms_mean"))
        iteration_max_walls.append(it_max_wall)
        iteration_phase_sums.append(it_phase_sums)
        # Per-iteration rate: THIS iteration's work over THIS iteration's slowest
        # worker wall (never a multi-iteration total over a single iteration wall).
        if it_max_wall > 0:
            nn_evals_per_s_samples.append(it_evals / it_max_wall)
            mcts_reads_per_s_samples.append(it_reads / it_max_wall)
            positions_per_s_samples.append(it_positions / it_max_wall)

    nn_evals = int(round(batch_weighted))
    return {
        "n_worker_samples": n_worker_samples,
        "iterations_with_worker_telemetry": iterations_with_workers,
        "worker_wall_s_median": _median(wall_samples),
        "iteration_worker_wall_s_max_median": _median(iteration_max_walls),
        "phase_seconds_per_worker_median": {
            k: round(v, 3)
            for k, v in sorted(
                ((k, _median(vals)) for k, vals in phase_samples.items()),
                key=lambda kv: -(kv[1] or 0.0),
            )
            if v is not None
        },
        "phase_seconds_summed_across_workers_median": {
            k: round(v, 3)
            for k, v in sorted(
                (
                    (k, _median([s.get(k) for s in iteration_phase_sums]))
                    for k in {n for s in iteration_phase_sums for n in s}
                ),
                key=lambda kv: -(kv[1] or 0.0),
            )
            if v is not None
        },
        "summed_aggregate_definition": "per-iteration cross-worker phase total, median over "
        "iterations (parallel aggregate work, NOT wall time)",
        "nn_batch_calls_total": nn_calls_total,
        "nn_evals_total": nn_evals,
        "moves_total": moves_total,
        "positions_total": positions_total,
        "mcts_reads_total": reads_total,
        "effective_batch_mean": (
            round(batch_weighted / nn_calls_total, 3) if nn_calls_total else None
        ),
        "nn_forward_ms_mean_weighted": (
            round(fwd_weighted / nn_calls_total, 4) if nn_calls_total else None
        ),
        "nn_evals_per_s": (
            round(_median(nn_evals_per_s_samples), 1) if nn_evals_per_s_samples else None
        ),
        "mcts_reads_per_s": (
            round(_median(mcts_reads_per_s_samples), 1)
            if mcts_reads_per_s_samples
            else None
        ),
        "reads_per_nn_call": (
            round(reads_total / nn_calls_total, 2) if nn_calls_total else None
        ),
        "positions_per_s": (
            round(_median(positions_per_s_samples), 1) if positions_per_s_samples else None
        ),
        "rate_definition": "per-iteration rate = iteration work / that iteration's max "
        "worker wall; median across iterations",
        "totals_definition": "*_total fields sum across all analysed iterations",
        "timing_note": "host-side approximate (async CUDA kernels; no cuda.synchronize)",
    }
def _selfplay_split(telemetry: dict, selfplay_wall_median) -> dict:
    """Split per-worker self-play time into native tree traversal vs NN callback."""
    phases = telemetry.get("phase_seconds_per_worker_median") or {}
    native = sum(phases.get(p, 0.0) or 0.0 for p in NATIVE_TREE_PHASES)
    nn = phases.get(NN_CALLBACK_PHASE)
    total = native + (nn or 0.0)
    return {
        "native_tree_traversal_s_per_worker_median": round(native, 3),
        "nn_callback_s_per_worker_median": (round(nn, 3) if nn is not None else None),
        "phase_sum_s_per_worker_median": round(total, 3),
        "selfplay_wall_s_median": selfplay_wall_median,
        "phase_accounted_fraction": (
            round(total / selfplay_wall_median, 4)
            if selfplay_wall_median and total
            else None
        ),
        "note": "Phases come from the native profiler (host-side approximate). "
        "network_inference includes host<->device transfer inside the Python NN callback.",
    }


def _rank_stages(stage_medians: dict, total) -> list[dict]:
    """Rank stages by median wall seconds with % of total (None-safe)."""
    ranked = []
    for name, med in stage_medians.items():
        if med is None:
            continue
        ranked.append({
            "stage": name,
            "median_seconds": round(med, 3),
            "pct_of_total": (round(100.0 * med / total, 2) if total else None),
        })
    ranked.sort(key=lambda d: d["median_seconds"], reverse=True)
    return ranked


def _unavailability(telemetry: dict | None = None) -> dict:
    """Measurements not observable from existing telemetry, with exact reasons."""
    available = bool((telemetry or {}).get("n_worker_samples"))
    return {
        "leaf_dedup_rate": {
            "status": "UNAVAILABLE",
            "reason": "native_core evaluate_leaf_batch deduplicates leaf node indices "
            "internally (native_core/src/search.rs) but exports no counter to Python; "
            "exporting it requires a native_core rebuild (out of scope: measurement only).",
        },
        "tt_hit_miss_rate": {
            "status": "UNAVAILABLE",
            "reason": "TranspositionTable hit/probe counters (native_core/src/tt.rs) are not "
            "exported to Python; requires a native_core rebuild and a new search() return shape.",
        },
        "gpu_utilization": {
            "status": "UNAVAILABLE",
            "reason": "No GPU/CPU sampler was attached to the run; per-iteration nvidia-smi or "
            "psutil samples do not exist in the recorded telemetry.",
        },
        "gpu_memory_util": {
            "status": "UNAVAILABLE",
            "reason": "Only host-side peak_vram_mb is recorded; device memory utilization was "
            "not sampled.",
        },
        "cpu_utilization": {
            "status": "UNAVAILABLE",
            "reason": "No process/CPU sampler was attached to the run.",
        },
        "python_to_native_callback_wait": {
            "status": "PARTIAL" if available else "UNAVAILABLE",
            "reason": "Approximated by the network_inference profiler phase (time spent inside "
            "the Python NN callback including host<->device transfer). The discrete "
            "native->Python dispatch wait is not separately instrumented.",
        },
        "worker_idle_or_wait_indication": {
            "status": "PARTIAL" if available else "UNAVAILABLE",
            "reason": "Inferred only from phase-sum vs wall-time gap per worker; there is no "
            "direct idle/wait counter.",
        },
    }
def _train_context(perf_rows: list[dict]) -> dict:
    """Median trainer-side step timings (context for the self-play bottleneck)."""
    keys = (
        "step_fwd_ms_mean",
        "step_fwd_ms_p50",
        "step_fwd_ms_p99",
        "step_data_ms_mean",
        "step_bwd_opt_ms_mean",
        "step_gap_ms_mean",
        "samples_per_s",
        "optimizer_steps_per_s",
        "peak_vram_mb",
    )
    out = {}
    for k in keys:
        v = _median((r.get("train") or {}).get(k) for r in perf_rows)
        if v is not None:
            out[k] = round(v, 3)
    out["train_loop_s_median"] = _median(
        (r.get("train") or {}).get("train_loop_s") for r in perf_rows
    )
    out["optimizer_steps_median"] = _median(
        (r.get("train") or {}).get("optimizer_steps") for r in perf_rows
    )
    out["batches_consumed_median"] = _median(
        (r.get("train") or {}).get("batches_consumed") for r in perf_rows
    )
    return out


def collect_arm(arm_root: str) -> dict:
    """Full decomposition for one arm root (read-only). Never raises on bad data."""
    arm = os.path.basename(os.path.normpath(arm_root))
    perf_rows = _load_perf_rows(arm_root)
    if not perf_rows:
        return {
            "arm": arm,
            "arm_root": arm_root.replace("\\", "/"),
            "error": "no readable perf_iteration_*.jsonl records",
            "n_iterations": 0,
            "unavailability": _unavailability(None),
        }
    stage_med = _stage_medians(perf_rows)
    measured_total = sum(v for v in stage_med.values() if v is not None)
    telemetry = _worker_telemetry(arm_root, perf_rows)
    iterations = sorted(int(r["iteration"]) for r in perf_rows)
    split = _selfplay_split(telemetry, stage_med.get("selfplay_s"))
    return {
        "arm": arm,
        "arm_root": arm_root.replace("\\", "/"),
        "n_iterations": len(perf_rows),
        "iterations": iterations,
        "iteration_range": [iterations[0], iterations[-1]],
        "measured_total_wall_s_median": round(measured_total, 3),
        "stage_medians_seconds": {
            k: (round(v, 3) if v is not None else None) for k, v in stage_med.items()
        },
        "stage_ranking_pct_of_total": _rank_stages(stage_med, measured_total),
        "selfplay_wall_s_median": (
            round(stage_med["selfplay_s"], 3) if stage_med.get("selfplay_s") is not None else None
        ),
        "selfplay_wall_s_max": (
            round(
                max(
                    [r.get("stages", {}).get("selfplay_s") or 0.0 for r in perf_rows]
                    or [0.0]
                ),
                3,
            )
        ),
        "selfplay_split": split,
        "worker_telemetry": telemetry,
        "train": _train_context(perf_rows),
        "unavailability": _unavailability(telemetry),
    }

def collect_comparison(reports: list[dict]) -> dict:
    """Performance deltas between the two arms (never a strength/quality claim)."""
    by_arm = {r.get("arm"): r for r in reports}
    control = by_arm.get("control_all_positions")
    sample40 = by_arm.get("sample40_evenly_spaced")
    if not control or not sample40:
        return {
            "status": "UNAVAILABLE",
            "reason": "comparison needs both arm roots "
            "(control_all_positions and sample40_evenly_spaced)",
        }
    stage_deltas = {}
    for stage in STAGES:
        c = (control.get("stage_medians_seconds") or {}).get(stage)
        s = (sample40.get("stage_medians_seconds") or {}).get(stage)
        if c is None or s is None:
            continue
        stage_deltas[stage] = round(s - c, 3)
    rate_deltas = {}
    for key in ("nn_evals_per_s", "mcts_reads_per_s", "positions_per_s", "effective_batch_mean"):
        c = (control.get("worker_telemetry") or {}).get(key)
        s = (sample40.get("worker_telemetry") or {}).get(key)
        if c is None or s is None:
            continue
        rate_deltas[key] = round(s - c, 3)
    return {
        "status": "AVAILABLE",
        "stage_median_seconds_delta_sample40_minus_control": stage_deltas,
        "rate_delta_sample40_minus_control": rate_deltas,
        "note": "Performance telemetry only: not a strength, quality, or adoption signal, and "
        "never to be combined with arena/book classification into one verdict.",
    }
def _bar_plot(path, labels, values, title, ylabel, footer=""):
    """Best-effort bar chart; returns True when written."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar([str(x) for x in labels], values, color="#4c72b0")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        if footer:
            fig.text(0.01, 0.005, footer, fontsize=6.5, color="0.3", wrap=True)
            fig.tight_layout(rect=(0, 0.05, 1, 1))
        else:
            fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return True
    except Exception:
        return False


def _md_header() -> list[str]:
    return [
        "# Performance decomposition (measurement only - NOT an optimization decision)",
        "",
        f"generated (UTC): {_now_utc()}",
        "",
        "Method: stage wall times come from `perf_iteration_*.jsonl`; self-play subcomponents "
        "come from each worker's own `profiler` panel in `datasets/iter*/_perf_worker_*.json`. "
        "Workers run in parallel, so an iteration's self-play wall is `max(worker_wall_s)` while "
        "a phase summed across workers is parallel aggregate work - hence the per-worker medians "
        "below (comparable with the wall) plus the separately labelled summed totals. All timings "
        "are host-side approximate (async CUDA kernels, no cuda.synchronize).",
        "",
        "This is descriptive telemetry: it does not demonstrate strength, quality, causality, or "
        "that any component can be optimized without a separate isolated proposal.",
        "",
    ]


def _md_arm(rep) -> list[str]:
    lines = [f"## Arm: {rep.get('arm')}", ""]
    if rep.get("error"):
        return lines + [f"- **NOT AVAILABLE**: {rep['error']}", ""]
    tot = rep.get("measured_total_wall_s_median") or 0
    sw = rep.get("selfplay_wall_s_median")
    lines += [
        f"- arm root: `{rep.get('arm_root')}`",
        f"- iterations: {rep.get('n_iterations')} {rep.get('iteration_range')}",
        f"- measured total wall (median, sum of stages): "
        f"{rep.get('measured_total_wall_s_median')} s",
        f"- self-play (median) {sw} s = "
        f"{round(100.0 * (sw or 0) / tot, 1) if tot else 'n/a'}% of measured total",
        "",
        "### Stage ranking (median seconds / % of measured total)",
        "",
        "| stage | median s | % total |",
        "|---|---:|---:|",
    ]
    for row in rep.get("stage_ranking_pct_of_total", []):
        lines.append(
            f"| {row['stage']} | {row['median_seconds']} | {row.get('pct_of_total')} |"
        )
    split = rep.get("selfplay_split") or {}
    lines += [
        "",
        "### Self-play split (per-worker median, comparable to wall)",
        "",
        "| measure | seconds |",
        "|---|---:|",
        f"| native tree traversal (sum of non-NN phases) | "
        f"{split.get('native_tree_traversal_s_per_worker_median')} |",
        f"| NN callback (`network_inference`, incl. host transfer) | "
        f"{split.get('nn_callback_s_per_worker_median')} |",
        f"| phase sum per worker | {split.get('phase_sum_s_per_worker_median')} |",
        f"| phase-accounted fraction of self-play wall | "
        f"{split.get('phase_accounted_fraction')} |",
        "",
        "Per-phase per-worker medians:",
        "",
        "| phase | median s/worker |",
        "|---|---:|",
    ]
    wt = rep.get("worker_telemetry") or {}
    for k, v in (wt.get("phase_seconds_per_worker_median") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "### Throughput (medians / totals)",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for k in (
        "n_worker_samples",
        "worker_wall_s_median",
        "iteration_worker_wall_s_max_median",
        "nn_batch_calls_total",
        "nn_evals_total",
        "nn_evals_per_s",
        "mcts_reads_total",
        "mcts_reads_per_s",
        "reads_per_nn_call",
        "effective_batch_mean",
        "positions_per_s",
    ):
        lines.append(f"| {k} | {wt.get(k)} |")
    lines += ["", "### Training context (median)", "", "| metric | value |", "|---|---:|"]
    for k, v in (rep.get("train") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "### Unavailable / partial measurements (explicit reasons)",
        "",
        "| measurement | status | reason |",
        "|---|---|---|",
    ]
    for k, v in (rep.get("unavailability") or {}).items():
        lines.append(f"| {k} | {v['status']} | {v['reason']} |")
    lines.append("")
    return lines
def write_report(out_dir: str, reports: list) -> list:
    """Write md/csv/json/png beneath ``out_dir`` only; returns written paths."""
    out_dir = os.path.abspath(out_dir)
    tables = os.path.join(out_dir, "tables")
    reports_dir = os.path.join(out_dir, "reports")
    plots = os.path.join(out_dir, "plots")
    for d in (tables, reports_dir, plots):
        os.makedirs(d, exist_ok=True)
    written = []

    csv_path = os.path.join(tables, "performance_decomposition.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["arm", "stage", "median_seconds", "pct_of_total"]
        )
        w.writeheader()
        for rep in reports:
            for row in rep.get("stage_ranking_pct_of_total", []):
                w.writerow({
                    "arm": rep.get("arm"),
                    "stage": row["stage"],
                    "median_seconds": row["median_seconds"],
                    "pct_of_total": row.get("pct_of_total"),
                })
    written.append(csv_path)

    comparison = collect_comparison(reports)
    jpath = os.path.join(tables, "performance_decomposition.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(
            {"arms": reports, "comparison": comparison},
            f,
            indent=1,
            default=str,
            sort_keys=True,
        )
    written.append(jpath)

    md = _md_header()
    for rep in reports:
        md += _md_arm(rep)
    md += ["## Arm comparison (performance only)", ""]
    if comparison.get("status") != "AVAILABLE":
        md.append(f"UNAVAILABLE: {comparison.get('reason')}")
    else:
        md += [
            "Delta = sample40 minus all-positions control. Performance telemetry only; it is "
            "not a strength or adoption signal.",
            "",
            "| stage / rate | delta (sample40 - control) |",
            "|---|---:|",
        ]
        for k, v in (
            comparison.get("stage_median_seconds_delta_sample40_minus_control") or {}
        ).items():
            md.append(f"| {k} (s) | {v} |")
        for k, v in (comparison.get("rate_delta_sample40_minus_control") or {}).items():
            md.append(f"| {k} (rate) | {v} |")
    md.append("")
    ppath = os.path.join(reports_dir, "performance_decomposition.md")
    with open(ppath, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    written.append(ppath)

    rep0 = next(
        (r for r in reports if (r.get("worker_telemetry") or {}).get(
            "phase_seconds_per_worker_median"
        )),
        None,
    )
    if rep0:
        phases = rep0["worker_telemetry"]["phase_seconds_per_worker_median"]
        png = os.path.join(plots, "performance_decomposition.png")
        if _bar_plot(
            png,
            list(phases.keys()),
            list(phases.values()),
            f"Self-play phase median seconds per worker ({rep0.get('arm')})",
            "seconds per iteration (per worker)",
            footer="measurement only; host-side approximate timings",
        ):
            written.append(png)
    return written


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", required=True, action="append", dest="source_dirs")
    ap.add_argument("--run-id", default="perf_decomposition")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = args.out or os.path.join(RUNS_ROOT, args.run_id)
    reports = [collect_arm(d) for d in args.source_dirs]
    written = write_report(out, reports)
    print(f"[perf] decomposition written under {os.path.abspath(out)}:")
    for f in written:
        print("  ", f.replace("\\", "/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
