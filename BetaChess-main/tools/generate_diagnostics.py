#!/usr/bin/env python
"""P3V: exhaustive diagnostics, tabular evidence, and navigable PNG history.

One discoverable generator. Default invocation emits EVERY available report
family, table, PNG, manifest, availability record and navigation index for the
detected compatible history; family flags are explicit reductions only.

Design rules (approved P3V contract):
  - never silently omit a requested metric: emit AVAILABLE with provenance,
    BACKFILL_AVAILABLE with exact prerequisites, or UNAVAILABLE with reason and
    the earliest iteration at which collection became possible;
  - never fabricate an "unproven book accuracy": unproven positions get
    descriptive predicted-WDL/policy summaries only;
  - full-corpus (3,363) book results and 1,500-position telemetry are never
    merged in one unlabeled series;
  - incompatible regimes (recipe / curriculum / evaluator hash / architecture /
    sampling policy) are split or annotated, never silently concatenated;
  - per-layer activation/gradient/calibration data that was not recorded is
    reported UNAVAILABLE, never faked;
  - the generator never appends to experiment dashboards and never modifies
    checkpoints, settings, production pointers, or source artifacts;
  - charts never imply a composite score, promotion threshold, or decision.

Outputs root: diagnostics/runs/<run_id>/ (self-describing, regenerable).

Usage:
  python tools/generate_diagnostics.py --all
  python tools/generate_diagnostics.py --experiment experiments/sample40_continuation_monitor60 --all
  python tools/generate_diagnostics.py --latest 10 --all
  python tools/generate_diagnostics.py --start-iter 241 --end-iter 300 --stride 10 --all
  python tools/generate_diagnostics.py --source-dir diagnostics/archive/dashboards_jsonl --all
  python tools/generate_diagnostics.py --experiment ... --book --training   # explicit subset
  python tools/generate_diagnostics.py --experiment ... --all --backfill-book-predictions
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import glob
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

try:
    from tools.build_continuation_report import (
        build_table,
        load_holdout_rows,
    )  # noqa: E402
except Exception:  # pragma: no cover
    build_table = None
    load_holdout_rows = None

RUNS_ROOT = os.path.join(ROOT, "diagnostics", "runs")
ARCHIVE_SOURCE = os.path.join(ROOT, "diagnostics", "archive", "dashboards_jsonl")

FAMILIES = [
    "book",
    "wdl_distribution",
    "context_splits",
    "training",
    "sampling",
    "replay_age",
    "representation",
    "search_holdout",
    "resources",
]
FAMILY_FLAGS = {f: f"--{f}" for f in FAMILIES}

EXPERIMENT_DEFAULT = os.path.join(
    ROOT, "experiments", "sample40_continuation_monitor60"
)

BOOK_TELEMETRY_MAX_POS = 1500  # per-iteration rows at/below this are telemetry


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _sha256(path):
    h = hashlib.sha256()
    if os.path.exists(path):
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonl(path):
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


def _read_lifecycle_map(source_dir):
    """{iteration: row} from <source_dir>/training_lifecycle.jsonl (observed facts only)."""
    out = {}
    for row in _jsonl(os.path.join(source_dir, "training_lifecycle.jsonl")):
        it = row.get("iteration")
        if it is not None:
            out[int(it)] = row
    return out


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _num_raw(value):
    """Return numeric value, preserving inf/nan as float('inf')/nan markers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text if text.endswith("\n") else text + "\n")


def _json_dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# source row loaders
# ---------------------------------------------------------------------------


def ckpt_iter(value):
    m = re.search(r"_iter(\d+)\.pth\.tar$", str(value or ""))
    return int(m.group(1)) if m else None


def load_source_rows(source_dir):
    """Build per-iteration rows from a dashboard source dir (root/archive).

    Returns (rows, availability, book_full_rows) where rows is an ordered dict
    iteration -> metrics. Missing values stay None so gaps are visible.
    """
    lifecycle = {}
    for r in _jsonl(os.path.join(source_dir, "training_lifecycle.jsonl")):
        i = r.get("iteration")
        if isinstance(i, int):
            lifecycle[i] = r

    book_by_iter = {}
    book_full = {}
    for r in _jsonl(os.path.join(source_dir, "book_validation_dashboard.jsonl")):
        n = ckpt_iter(r.get("ckpt"))
        if n is None:
            continue
        iter_idx = n - 1
        np_ = r.get("n_positions") or 0
        if np_ > BOOK_TELEMETRY_MAX_POS:
            book_full[iter_idx] = r
        else:
            book_by_iter[iter_idx] = r

    suite_by_hash = {}
    for r in _jsonl(os.path.join(source_dir, "search_quality_dashboard.jsonl")):
        h = r.get("candidate_checkpoint_hash")
        if h:
            suite_by_hash.setdefault(h, []).append(r)

    suite_iters = {}
    for i, lr in lifecycle.items():
        h = lr.get("candidate_output_hash")
        rows = suite_by_hash.get(h) or []
        if not rows:
            continue
        means = {}
        for m in (
            "policy_ce",
            "policy_kl",
            "top1_overlap",
            "top5_overlap",
            "action_regret",
            "value_error",
            "legal_policy_mass",
        ):
            vals = [x[m] for x in rows if isinstance(x.get(m), (int, float))]
            if vals:
                means[m] = round(float(statistics.fmean(vals)), 6)
        if means:
            suite_iters[i] = means

    holdout = []
    for r in _jsonl(os.path.join(source_dir, "holdout_diagnostic.jsonl")):
        n = ckpt_iter(r.get("candidate_path"))
        holdout.append((n - 1 if n is not None else None, r))

    perf = {}
    for p in sorted(glob.glob(os.path.join(source_dir, "perf_iteration_*.jsonl"))):
        m = re.search(r"perf_iteration_(\d+)\.jsonl$", os.path.basename(p))
        if not m:
            continue
        for r in _jsonl(p):
            perf[int(m.group(1))] = r
            break

    iters = sorted(
        set(lifecycle)
        | set(book_by_iter)
        | set(suite_iters)
        | set(perf)
        | {i for i, _ in holdout if i is not None}
    )
    rows = {}
    for i in iters:
        lr = lifecycle.get(i) or {}
        book = book_by_iter.get(i) or {}
        sm = suite_iters.get(i) or {}
        pr = perf.get(i) or {}
        ws = pr.get("worker_stats") or []
        pos = sum(int(w.get("positions", 0) or 0) for w in ws)
        kept = sum(int(w.get("positions_kept_after_sampling", 0) or 0) for w in ws)
        st = pr.get("stages") or {}
        wsum = pr.get("workers_summary") or {}
        rows[i] = {
            "iteration": i,
            "book_value_accuracy": book.get("value_accuracy"),
            "book_win_move_top1": book.get("win_move_top1"),
            "book_win_move_top5": book.get("win_move_top5"),
            "book_n_positions": book.get("n_positions"),
            "suite_policy_ce": sm.get("policy_ce"),
            "suite_policy_kl": sm.get("policy_kl"),
            "suite_top1_overlap": sm.get("top1_overlap"),
            "suite_top5_overlap": sm.get("top5_overlap"),
            "suite_action_regret": sm.get("action_regret"),
            "suite_value_error": sm.get("value_error"),
            "suite_legal_policy_mass": sm.get("legal_policy_mass"),
            "final_train_policy_loss": lr.get("final_train_policy_loss"),
            "final_train_value_loss": lr.get("final_train_value_loss"),
            "final_train_moves_left_loss": lr.get("final_train_moves_left_loss"),
            "final_val_policy_loss": lr.get("final_val_policy_loss"),
            "final_val_value_loss": lr.get("final_val_value_loss"),
            "final_val_moves_left_loss": lr.get("final_val_moves_left_loss"),
            "best_val_loss": lr.get("best_val_loss"),
            "grad_norm_mean": _num_raw(lr.get("grad_norm_mean")),
            "grad_norm_max": _num_raw(lr.get("grad_norm_max")),
            "param_delta_norm": lr.get("param_delta_norm"),
            "optimizer_steps": lr.get("optimizer_steps"),
            "batches_consumed": lr.get("batches_consumed"),
            "epochs": lr.get("epochs"),
            "selfplay_target_entropy_mean": lr.get("selfplay_target_entropy_mean"),
            "selfplay_target_entropy_p90": lr.get("selfplay_target_entropy_p90"),
            "selfplay_mean_support": lr.get("selfplay_mean_support"),
            "total_rows_before_dedup": lr.get("total_rows_before_dedup"),
            "unique_rows_after_dedup": lr.get("unique_rows_after_dedup"),
            "external_data_count": lr.get("external_data_count"),
            "replay_rows_loaded": lr.get("replay_rows_loaded"),
            "curriculum_phase_id": lr.get("curriculum_phase_id"),
            "effective_selfplay_reads": lr.get("effective_selfplay_reads"),
            "effective_games_budget": lr.get("effective_games_budget"),
            "effective_epochs": lr.get("effective_epochs"),
            "effective_batch_size": lr.get("effective_batch_size"),
            "effective_learning_rate": lr.get("effective_learning_rate"),
            "effective_replay_window": lr.get("effective_replay_window"),
            "effective_train_positions": lr.get("effective_train_positions"),
            "iteration_wall_s": pr.get("iteration_wall_s"),
            "stage_selfplay_s": st.get("selfplay_s"),
            "stage_train_s": st.get("train_s"),
            "stage_benchmark_s": st.get("benchmark_s"),
            "nn_evals_per_s": wsum.get("nn_evals_per_s"),
            "positions_per_s": wsum.get("positions_per_s"),
            "selfplay_positions_generated": pos or None,
            "selfplay_positions_kept": kept or None,
            "retention": (round(kept / pos, 4) if pos else None),
        }

    availability = _build_availability(
        source_dir, lifecycle, book_by_iter, book_full, suite_iters, perf, holdout
    )
    return rows, availability, book_full


def _earliest_with(d, keys):
    return min(
        (i for i, r in d.items() if any(r.get(k) is not None for k in keys)),
        default=None,
    )


def _replay_age_iters(source_dir, lifecycle):
    """Iterations with an observed replay-provenance record (glob only, cheap)."""
    iters = []
    for path in glob.glob(
        os.path.join(source_dir, "datasets", "iter*", "_replay_provenance_sources.jsonl")
    ):
        m = re.search(r"iter(\d+)", os.path.dirname(path))
        if m:
            iters.append(int(m.group(1)))
    for it, row in (lifecycle or {}).items():
        if isinstance(row, dict) and row.get("replay_provenance"):
            iters.append(int(it))
    return sorted(set(iters))


def _replay_age_present(source_dir, lifecycle):
    return bool(_replay_age_iters(source_dir, lifecycle))


def _build_availability(
    source_dir, lifecycle, book_tele, book_full, suite_iters, perf, holdout
):
    a = {}
    a["book_telemetry"] = {
        "status": "AVAILABLE" if book_tele else "UNAVAILABLE",
        "n": len(book_tele),
        "sample_size": "<=1500 positions",
        "earliest_iteration": min(book_tele) if book_tele else None,
        "reason": None if book_tele else "no per-iteration book rows in source",
    }
    a["book_full_corpus"] = {
        "status": "AVAILABLE" if book_full else "UNAVAILABLE",
        "n": len(book_full),
        "sample_size": "3363 positions",
        "earliest_iteration": min(book_full) if book_full else None,
        "reason": None if book_full else "no full-corpus book rows in source",
    }
    a["search_suite"] = {
        "status": "AVAILABLE" if suite_iters else "UNAVAILABLE",
        "n": len(suite_iters),
        "earliest_iteration": min(suite_iters) if suite_iters else None,
        "reason": None if suite_iters else "no search-quality rows joined to lifecycle",
    }
    a["training_lifecycle"] = {
        "status": "AVAILABLE" if lifecycle else "UNAVAILABLE",
        "n": len(lifecycle),
        "earliest_iteration": min(lifecycle) if lifecycle else None,
        "reason": None if lifecycle else "no training_lifecycle.jsonl",
    }
    a["perf"] = {
        "status": "AVAILABLE" if perf else "UNAVAILABLE",
        "n": len(perf),
        "earliest_iteration": min(perf) if perf else None,
        "reason": None if perf else "no perf_iteration_*.jsonl",
    }
    ho = [i for i, _ in holdout if i is not None]
    a["holdout"] = {
        "status": "AVAILABLE" if ho else "UNAVAILABLE",
        "n": len(ho),
        "earliest_iteration": min(ho) if ho else None,
        "reason": None if ho else "no holdout_diagnostic.jsonl",
    }
    a["per_layer_activation"] = {
        "status": "UNAVAILABLE",
        "reason": "log_activations=false in settings; runs/iter*/activations.jsonl not produced",
        "earliest_iteration": "not collected in any historical run; a future run with "
        "settings.json diagnostics.log_activations=true is required",
    }
    a["per_layer_gradient"] = {
        "status": "BACKFILL_AVAILABLE",
        "reason": "step-level gradient audit introduced in P3B and gated off "
        "(BETACHESS_GRADIENT_AUDIT=1); no historical per-step data exists",
        "prerequisites": "P3B isolated reproduction with audit enabled",
        "earliest_iteration": None,
    }
    a["game_length_termination"] = {
        "status": (
            "AVAILABLE"
            if os.path.isdir(os.path.join(source_dir, "..")) and _gate_dirs(source_dir)
            else "UNAVAILABLE"
        ),
        "reason": (
            None
            if _gate_dirs(source_dir)
            else "per-game quality-gate logs (_gate_games_worker_*.jsonl) are not present in this "
            "source; game-length/termination metrics unavailable rather than estimated"
        ),
        "earliest_iteration": None,
    }
    a["ply_range_splits"] = {
        "status": "UNAVAILABLE",
        "reason": "evaluator rows did not retain per-position ply metadata; requires the next "
        "run with the observed sampling ledger + context-tagged evaluator rows",
        "earliest_iteration": None,
    }
    a["replay_age_distribution"] = {
        "status": (
            "AVAILABLE"
            if _replay_age_present(source_dir, lifecycle)
            else "BACKFILL_AVAILABLE"
        ),
        "reason": (
            None
            if _replay_age_present(source_dir, lifecycle)
            else "no groups observed in this source: datasets/iter*/_replay_provenance_sources.jsonl "
            "is absent and training_lifecycle.jsonl carries no replay_provenance summary",
        ),
        "prerequisites": (
            None
            if _replay_age_present(source_dir, lifecycle)
            else "a run performed after the P4-extension instrumentation landed (recorder is "
            "default-on); historical runs cannot be backfilled because the loader never recorded "
            "insertion iterations, and age is explicitly NOT estimated from directory names"
        ),
        "granularity": "shard-group (insertion iteration) — not per board row",
        "earliest_iteration": (
            min(_replay_age_iters(source_dir, lifecycle))
            if _replay_age_iters(source_dir, lifecycle)
            else None
        ),
    }
    a["source_mix_distribution"] = {
        "status": "PARTIAL",
        "reason": "lifecycle records external_data_count/replay_rows_loaded and a coarse "
        "source_histogram; full per-source row mix requires loader instrumentation",
        "earliest_iteration": None,
    }
    return a


def _gate_dirs(source_dir):
    base = (
        os.path.dirname(source_dir)
        if os.path.basename(source_dir) != "dashboards_jsonl"
        else source_dir
    )
    hits = glob.glob(os.path.join(base, "..", "iter*", "_gate_games_worker_*.jsonl"))
    hits += glob.glob(os.path.join(source_dir, "iter*", "_gate_games_worker_*.jsonl"))
    return hits


def detect_regimes(rows):
    """Return list of boundary iterations where the effective recipe changed."""
    cols = (
        "curriculum_phase_id",
        "effective_selfplay_reads",
        "effective_games_budget",
        "effective_epochs",
        "effective_batch_size",
        "effective_learning_rate",
        "effective_replay_window",
        "effective_train_positions",
    )
    boundaries = []
    prev = {}
    prev_i = None
    for i in sorted(rows):
        r = rows[i]
        changed = []
        for c in cols:
            v = r.get(c)
            if v is None:
                continue
            if c not in prev or prev[c] != v:
                if prev_i is not None:
                    changed.append(f"{c}:{prev.get(c)}->{v}")
                prev[c] = v
        if changed and prev_i is not None:
            boundaries.append(
                {"iteration": i, "previous_iteration": prev_i, "fields": changed}
            )
        prev_i = i
    return boundaries


# ---------------------------------------------------------------------------
# plotting helpers
# ---------------------------------------------------------------------------


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def line_chart(
    path,
    series,
    title,
    ylabel,
    meta,
    direction_note=None,
    log=False,
    markers_missing=True,
):
    """series: dict label -> list[(x, y)] finite points; gaps drawn via segments."""
    plt = _matplotlib()
    fig, ax = plt.subplots(figsize=(12, 5))
    for label, pts in series.items():
        pts = sorted([(x, y) for x, y in pts if y is not None])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        # draw contiguous segments so gaps are never bridged
        seg_start = 0
        for idx in range(1, len(pts) + 1):
            if idx == len(pts) or pts[idx][0] != pts[idx - 1][0] + 1:
                ax.plot(
                    xs[seg_start:idx],
                    ys[seg_start:idx],
                    marker="o",
                    ms=2.5,
                    label=label,
                )
                seg_start = idx
    ax.set_title(title)
    ax.set_xlabel("iteration")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend(fontsize=8)
    footer = meta.get("footer", "")
    if direction_note:
        footer = (footer + " | " + direction_note).strip()
    fig.text(0.01, 0.005, footer, fontsize=6.5, color="0.3", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def bar_chart(path, categories, values, title, ylabel, meta):
    plt = _matplotlib()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([str(c) for c in categories], values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, axis="y")
    fig.text(0.01, 0.005, meta.get("footer", ""), fontsize=6.5, color="0.3")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# diagnostics run writer
# ---------------------------------------------------------------------------


def _write_plots_readme(out):
    lines = [
        "# plots/ — chart guide",
        "",
        "Every chart: solid line = observed; points never smoothed; segment gaps mark missing "
        "iterations (never bridged); regime/recipe transitions are annotated in titles or "
        "warnings; a provenance footer is embedded in every PNG.",
        "",
        "Direction conventions: value error, regret, policy CE/KL = lower is better; "
        "book value accuracy, win-move rates, overlap, holdout correlation = higher is better. "
        "grad_norm/param_delta = context needed, never a quality score.",
        "",
        "Do not read any single chart as a promotion/strength signal; the sample40 "
        "continuation has no direct arena-strength claim. Full-corpus (3,363-position) and "
        "<=1,500-position telemetry are drawn in separate files/panels and must not be merged.",
        "holdout legal_policy_mass is NOT comparable to suite legal_policy_mass (P3D open) and "
        "is never shown as the same metric.",
    ]
    write(os.path.join(out, "plots", "README.md"), "\n".join(lines) + "\n")


def _write_tables_readme(out):
    lines = [
        "# tables/ — column and aggregation guide",
        "",
        "- per_iteration_table.csv/json: one row per global iteration. Missing values are empty "
        "and are never interpolated; data_source per column is defined in availability_matrix.",
        "- per_block_table.csv/json: arithmetic block means (configurable stride; partial final "
        "block included), computed only over finite values; n = rows in block.",
        "- metric_dictionary.csv: every metric's unit, direction, definition, source.",
        "- provenance_table.csv: source artifacts, generator, git sha, command.",
        "- book_full_corpus_block_rows.csv: full-corpus (3,363-position) block rows — never mix "
        "with the 1,500-position telemetry rows.",
    ]
    write(os.path.join(out, "tables", "README.md"), "\n".join(lines) + "\n")


def _metric_dictionary():
    return [
        {
            "metric": "book_value_accuracy",
            "unit": "0-1",
            "direction": "higher better",
            "definition": "fraction correct on won/lost labeled positions (value sign matches class)",
            "source": "book_validation_dashboard.jsonl / P3A canonical",
        },
        {
            "metric": "book_win_move_top1/top5",
            "unit": "0-1",
            "direction": "higher better",
            "definition": "fraction where model top-1/top-5 is a proven winning move",
            "source": "book_validation_dashboard.jsonl / P3A canonical",
        },
        {
            "metric": "suite_value_error",
            "unit": "squared root-q error",
            "direction": "lower better",
            "definition": "mean squared candidate-root-q vs reference-root-q on frozen suite",
            "source": "search_quality_dashboard.jsonl",
        },
        {
            "metric": "suite_policy_ce/kl",
            "unit": "nats",
            "direction": "lower better",
            "definition": "policy CE / KL to frozen reference search distribution",
            "source": "search_quality_dashboard.jsonl",
        },
        {
            "metric": "suite_action_regret",
            "unit": "value",
            "direction": "lower better",
            "definition": "V_ref(a*) - V_ref(a_chosen) averaged over suite",
            "source": "search_quality_dashboard.jsonl",
        },
        {
            "metric": "legal_policy_mass",
            "unit": "0-1",
            "direction": "higher better",
            "definition": "sum of legal-move mass; suite value is ~1.0 by construction, holdout "
            "value is mass on the training-target support and is NOT comparable (P3D)",
            "source": "search_quality_dashboard.jsonl / holdout_diagnostic.jsonl",
        },
        {
            "metric": "holdout_value_brier",
            "unit": "0-1",
            "direction": "lower better",
            "definition": "mean squared error of value head vs clipped outcome target",
            "source": "holdout_diagnostic.jsonl",
        },
        {
            "metric": "final_train/val_policy_loss",
            "unit": "nats",
            "direction": "lower better",
            "definition": "final-epoch policy head loss, train vs validation split",
            "source": "training_lifecycle.jsonl",
        },
        {
            "metric": "final_train/val_value_loss",
            "unit": "nats",
            "direction": "lower better",
            "definition": "final-epoch value head loss",
            "source": "training_lifecycle.jsonl",
        },
        {
            "metric": "grad_norm_mean/max",
            "unit": "gradient L2",
            "direction": "context needed",
            "definition": "pre-clip total gradient norm per optimizer step, recorded NaN/Inf on "
            "38/60 continuation iterations (P3B audit; NOT proven benign)",
            "source": "training_lifecycle.jsonl",
        },
        {
            "metric": "param_delta_norm",
            "unit": "weight-space L2",
            "direction": "context needed",
            "definition": "flattened parameter change across training",
            "source": "training_lifecycle.jsonl",
        },
        {
            "metric": "retention",
            "unit": "0-1",
            "direction": "context needed",
            "definition": "self-play rows kept after evenly-spaced sampling / rows generated",
            "source": "perf_iteration_*.jsonl",
        },
        {
            "metric": "selfplay_target_entropy_mean",
            "unit": "nats",
            "direction": "context needed",
            "definition": "mean entropy of per-game self-play target policies",
            "source": "training_lifecycle.jsonl",
        },
        {
            "metric": "replay_rows_retained_age_bucket",
            "unit": "rows",
            "direction": "context needed",
            "definition": "replay rows retained in the training window per replay-age bucket "
            "(current, 1-2, 3-5, 6-10, 11+ iterations); group-level observed deltas that sum to "
            "the retained replay window",
            "source": "datasets/iter*/_replay_provenance_sources.jsonl",
        },
        {
            "metric": "replay_age_availability",
            "unit": "enum",
            "direction": "context needed",
            "definition": "OBSERVED_AT_SHARD_GROUP_LEVEL | PARTIAL | LEGACY_AGE_UNAVAILABLE | "
            "UNAVAILABLE; legacy groups never have their age estimated",
            "source": "datasets/iter*/_replay_provenance_sources.jsonl",
        },
    ]


def run_diagnostics(opts):
    run_id = opts.get("run_id") or "run_" + datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    out = os.path.join(RUNS_ROOT, run_id)
    for sub in ("tables", "plots", "reports", "manifests", "availability"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    rows = opts.get("rows") or {}
    regimes = detect_regimes(rows)
    iters = sorted(rows)
    if opts.get("start_iter") is not None:
        iters = [i for i in iters if i >= opts["start_iter"]]
    if opts.get("end_iter") is not None:
        iters = [i for i in iters if i <= opts["end_iter"]]
    if opts.get("latest") is not None:
        iters = iters[-opts["latest"] :]
    stride = opts.get("stride") or 1
    rows = {i: rows[i] for i in iters}

    # canonical per-iteration table
    table_path = os.path.join(out, "tables", "per_iteration_table.csv")
    _write_per_iteration(rows, table_path)
    _json_dump(
        os.path.join(out, "tables", "per_iteration_table.json"), list(rows.values())
    )
    # per-block table
    block_rows = _block_table(rows, stride)
    _json_dump(os.path.join(out, "tables", "per_block_table.json"), block_rows)
    if block_rows:
        union = sorted({k for b in block_rows for k in b})
        with open(
            os.path.join(out, "tables", "per_block_table.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            w = csv.DictWriter(f, fieldnames=union, extrasaction="ignore")
            w.writeheader()
            w.writerows(block_rows)
    _write_plots_readme(out)
    _write_tables_readme(out)
    book_full_rows = opts.get("book_full_rows") or []
    if book_full_rows:
        _write_csv_rows(
            os.path.join(out, "tables", "book_full_corpus_block_rows.csv"),
            book_full_rows,
            None,
        )
    # metric dictionary + provenance + availability
    _write_csv_rows(
        os.path.join(out, "tables", "metric_dictionary.csv"),
        _metric_dictionary(),
        ["metric", "unit", "direction", "definition", "source"],
    )
    prov = opts.get("provenance") or {}
    _json_dump(os.path.join(out, "manifests", "diagnostics_manifest.json"), prov)
    _write_csv_rows(
        os.path.join(out, "tables", "provenance_table.csv"),
        [{k: v for k, v in prov.items() if not isinstance(v, dict)}],
        None,
    )

    avail = opts.get("availability") or {}
    _write_availability(out, avail)
    warnings = _warnings_md(rows, regimes, avail)
    extra = opts.get("regime_annotations") or []
    if extra:
        warnings = warnings + "\n".join(extra) + "\n"
    write(os.path.join(out, "reports", "warnings_and_constraints.md"), warnings)

    # family tables/plots that the caller enabled
    enabled = opts.get("enabled") or set(FAMILIES)
    family_artifacts = {}
    meta = {
        "footer": prov.get("footer", ""),
        "source_dir": opts.get("source_dir"),
        "lifecycle_rows": opts.get("lifecycle_rows") or {},
    }
    for fam in FAMILIES:
        if fam not in enabled:
            continue
        writer = FAMILY_WRITERS.get(fam)
        family_artifacts[fam] = writer(out, rows, regimes, meta) if writer else []
    ga_path = opts.get("gradient_audit")
    if ga_path and os.path.exists(ga_path):
        ga_files = _write_gradient_audit(out, ga_path, meta)
        family_artifacts.setdefault("representation", []).extend(ga_files)
    ap_path = opts.get("activation_probe")
    if ap_path and os.path.exists(ap_path):
        ap_files = _write_activation_probe(out, ap_path)
        family_artifacts.setdefault("representation", []).extend(ap_files)

    _write_navigation(out, iters, avail, family_artifacts, prov)
    _write_summary(out, rows, regimes, avail)
    _write_conclusion_pointer(out)
    return out


def _write_conclusion_pointer(out):
    """Point the diagnostics run at the tracked canonical conclusion."""
    lines = [
        "# Conclusion pointer",
        "",
        "This diagnostics package is descriptive evidence only; it does not make a",
        "promotion, adoption, composite-score, or direct arena-strength claim.",
        "",
    ]
    tracked = os.path.join(ROOT, "protocols", "sample40_continuation_conclusion.json")
    if os.path.exists(tracked):
        try:
            with open(tracked, encoding="utf-8") as f:
                c = json.load(f)
            lines += [
                "Tracked canonical conclusion (protocols/sample40_continuation_conclusion.md):",
                f"- status: {c.get('status')}",
                f"- engineering: {c.get('engineering_verdict')}",
                f"- learning: {c.get('learning_verdict')}",
                f"- iter301: {(c.get('decisions') or {}).get('iter301')}",
                f"- unresolved: {(c.get('unresolved') or {}).get('status')}",
                "- class tradeoff: won "
                f"{(c.get('class_tradeoff') or {}).get('won', {}).get('change')} / lost "
                f"{(c.get('class_tradeoff') or {}).get('lost', {}).get('change')} "
                "(aggregate must not be read alone).",
            ]
        except (json.JSONDecodeError, ValueError):
            lines.append("tracked conclusion present but unreadable")
    else:
        lines.append(
            "tracked conclusion not found at protocols/sample40_continuation_conclusion.json"
        )
    lines += [
        "",
        "P3A class-stratified bootstrap (local): "
        "experiments/sample40_continuation_monitor60/analysis_review/"
        "01_book_comparison/followup_class_bootstrap/class_bootstrap_results.json",
    ]
    write(os.path.join(out, "CONCLUSION.md"), "\n".join(lines))


def _write_per_iteration(rows, path):
    keys = set()
    for r in rows.values():
        keys.update(r.keys())
    keys = sorted(keys)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for i in sorted(rows):
            w.writerow(rows[i])


def _block_table(rows, stride=1):
    block = []
    cur = []
    for i in sorted(rows):
        cur.append(rows[i])
        if len(cur) >= max(1, stride):
            block.append(_aggregate(cur))
            cur = []
    if cur:
        block.append(_aggregate(cur))
    return block


def _aggregate(group):
    out = {
        "iterations": group[0].get("iteration"),
        "n": len(group),
    }
    keys = [
        "book_value_accuracy",
        "book_win_move_top1",
        "book_win_move_top5",
        "suite_policy_ce",
        "suite_policy_kl",
        "suite_top1_overlap",
        "suite_action_regret",
        "suite_value_error",
        "final_train_policy_loss",
        "final_val_policy_loss",
        "final_train_value_loss",
        "final_val_value_loss",
        "selfplay_target_entropy_mean",
        "total_rows_before_dedup",
        "unique_rows_after_dedup",
        "external_data_count",
        "retention",
    ]
    for k in keys:
        vals = [
            r.get(k)
            for r in group
            if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))
        ]
        if vals:
            out[k] = round(float(statistics.fmean(vals)), 6)
    return out


def _write_csv_rows(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            cols = cols or sorted(rows[0])
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


def _write_availability(out, avail):
    rows = []
    for fam, m in sorted(avail.items()):
        rows.append(
            {
                "family": fam,
                "status": m.get("status"),
                "n": m.get("n"),
                "reason": m.get("reason"),
                "prerequisites": m.get("prerequisites"),
                "earliest_iteration": m.get("earliest_iteration"),
                "sample_size": m.get("sample_size"),
            }
        )
    _write_csv_rows(
        os.path.join(out, "availability", "availability_matrix.csv"), rows, None
    )
    md = [
        "# Availability matrix",
        "",
        "| family | status | n | earliest | reason |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['family']} | {r['status']} | {r.get('n')} | {r.get('earliest_iteration')} | "
            f"{r.get('reason')} |"
        )
    write(os.path.join(out, "availability", "availability_matrix.md"), "\n".join(md))


def _warnings_md(rows, regimes, avail):
    lines = ["# Warnings and constraints", ""]
    if regimes:
        lines.append("## Regime transitions detected in the requested range")
        lines.append("")
        for b in regimes:
            lines.append(
                f"- iteration {b['iteration']} (after {b['previous_iteration']}): "
                f"{', '.join(b['fields'])}"
            )
        lines.append("")
        lines.append(
            "Series crossing these boundaries are drawn with segment gaps and are not "
            "treated as one continuous regime."
        )
    else:
        lines.append("No recipe/curriculum transition detected in the requested range.")
    lines += [
        "",
        "## Interpretation constraints",
        "- Unproven Watkins positions have no confirmed WDL ground truth: no accuracy, "
        "calibration-error, or true-label confusion is computed for them.",
        "- Full-corpus (3,363) book results and <=1,500-position telemetry are reported "
        "separately and never merged.",
        "- holdout legal_policy_mass and suite legal_policy_mass are NOT shown as the same "
        "metric (P3D open).",
        "- 38/60 continuation iterations recorded non-finite grad_norm_mean/max; treated as "
        "UNRESOLVED until the P3B isolated reproduction; never assumed benign.",
        "- No composite score, promotion threshold, or decision is derived from these plots.",
        "No direct arena-strength claim is made.",
    ]
    for fam, m in sorted(avail.items()):
        if m.get("status") == "UNAVAILABLE":
            lines.append(f"- {fam}: UNAVAILABLE ({m.get('reason')})")
        elif m.get("status") == "BACKFILL_AVAILABLE":
            lines.append(f"- {fam}: BACKFILL_AVAILABLE ({m.get('prerequisites')})")
    return "\n".join(lines) + "\n"


def _write_navigation(out, iters, avail, family_artifacts, prov):
    lines = [
        "# Diagnostics INDEX",
        "",
        f"- generated run: {os.path.basename(out)}",
        f"- generator git sha: {prov.get('generator_git_sha')}",
        f"- range: {iters[0] if iters else '-'} .. {iters[-1] if iters else '-'}",
        "",
        "## Conclusion / navigation",
        "- CONCLUSION.md (points to the tracked canonical conclusion)",
        "- ../INDEX.md (all diagnostics runs + status)",
        "",
        "## Manifests",
        "- manifests/diagnostics_manifest.json",
        "",
        "## Availability",
        "- availability/availability_matrix.csv",
        "- availability/availability_matrix.md",
        "",
        "## Tables",
        "- tables/per_iteration_table.csv / .json",
        "- tables/per_block_table.csv / .json",
        "- tables/metric_dictionary.csv",
        "- tables/provenance_table.csv",
        "",
        "## Reports",
        "- reports/warnings_and_constraints.md",
        "- SUMMARY.md",
        "",
    ]
    for fam in FAMILIES:
        files = family_artifacts.get(fam) or []
        lines.append(f"## Family: {fam}")
        lines.append("")
        if files:
            for f in files:
                lines.append(f"- `{os.path.relpath(f, out)}`")
        else:
            st = (avail.get(fam) or {}).get("status", "UNAVAILABLE")
            lines.append(
                f"- no charts/tables generated for this family "
                f"(availability status: {st})"
            )
        lines.append("")
    write(os.path.join(out, "INDEX.md"), "\n".join(lines) + "\n")


def _write_summary(out, rows, regimes, avail):
    iters = sorted(rows)
    lines = [
        "# SUMMARY",
        "",
        f"- run: {os.path.basename(out)}; iterations {iters[0] if iters else '-'}..{iters[-1] if iters else '-'} "
        f"({len(iters)} rows)",
        "",
        "## Family availability",
        "",
    ]
    for fam, m in sorted(avail.items()):
        lines.append(
            f"- {fam}: **{m.get('status')}**"
            + (f" — {m.get('reason')}" if m.get("reason") else "")
        )
    if regimes:
        lines.append("")
        lines.append(f"Regime transitions annotated in plots/tables: {len(regimes)}")
    lines += [
        "",
        "Interpretation constraints: see reports/warnings_and_constraints.md.",
        "No composite score, ceiling, promotion threshold, or direct arena claim is made.",
    ]
    write(os.path.join(out, "SUMMARY.md"), "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# family writers (each returns list of written files)
# ---------------------------------------------------------------------------


def _write_family_book(out, rows, regimes, meta):
    files = []

    def _series(key):
        return [(i, _num(r.get(key))) for i, r in rows.items()]

    # 1,500-position telemetry only (separate from full-corpus; never merged)
    series = {"book value_accuracy (<=1500 telemetry)": _series("book_value_accuracy")}
    line_chart(
        os.path.join(out, "plots", "book_value_accuracy_telemetry.png"),
        series,
        "Book value accuracy — telemetry rows (separate from full corpus)",
        "value accuracy",
        meta,
        direction_note="higher is better",
    )
    files.append(os.path.join(out, "plots", "book_value_accuracy_telemetry.png"))

    series2 = {
        "book win_move_top1 (telemetry)": _series("book_win_move_top1"),
        "book win_move_top5 (telemetry)": _series("book_win_move_top5"),
    }
    line_chart(
        os.path.join(out, "plots", "book_win_move_telemetry.png"),
        series2,
        "Book win-move top-1 / top-5 — telemetry rows",
        "rate",
        meta,
        direction_note="higher is better",
    )
    files.append(os.path.join(out, "plots", "book_win_move_telemetry.png"))

    # full-corpus (3,363-position) rows in their OWN labeled panel
    full_path = os.path.join(out, "tables", "book_full_corpus_block_rows.csv")
    if os.path.exists(full_path):
        rows_full = []
        with open(full_path, encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                rows_full.append(rec)
        va = [(int(r["out_iter"]), _num(r.get("value_accuracy"))) for r in rows_full]
        top5 = [(int(r["out_iter"]), _num(r.get("win_move_top5"))) for r in rows_full]
        line_chart(
            os.path.join(out, "plots", "book_full_corpus_value_accuracy.png"),
            {"full-corpus (3363) value_accuracy": va},
            "Book value accuracy — FULL CORPUS (3,363) at block checkpoints",
            "value accuracy",
            meta,
            direction_note="higher is better; do NOT compare to the <=1500 telemetry panel",
        )
        line_chart(
            os.path.join(out, "plots", "book_full_corpus_win_top5.png"),
            {"full-corpus (3363) win_move_top5": top5},
            "Book win-move top-5 — FULL CORPUS (3,363)",
            "rate",
            meta,
            direction_note="higher is better",
        )
        files += [
            os.path.join(out, "plots", "book_full_corpus_value_accuracy.png"),
            os.path.join(out, "plots", "book_full_corpus_win_top5.png"),
        ]

    # class-level accuracy: only the P3A-retained checkpoints were scored per-FEN
    note = (
        "# Book class-level accuracy — availability\n\n"
        "Won/lost/unproven class accuracy over c1..c60 is UNAVAILABLE from recorded rows: "
        "per-iteration book rows only store class COUNTS, not class value accuracy, and the "
        "c10..c50 checkpoints were pruned by the pipeline. Per-FEN scoring exists only for the "
        "retained checkpoints (sample40 seed iter241, archived control iter241, final iter301) "
        "under analysis_review/01_book_comparison (P3A). Unproven positions never receive an "
        "accuracy number. Backfill for retained checkpoints: "
        "generate_diagnostics.py --backfill-book-predictions."
    )
    p = os.path.join(out, "reports", "book_class_accuracy_availability.md")
    write(p, note)
    files.append(p)
    return files


def _write_family_training(out, rows, regimes, meta):
    files = []

    def _pair(train_key, val_key):
        out_pts = []
        for i, r in rows.items():
            tv = _num(r.get(train_key))
            vv = _num(r.get(val_key))
            if tv is None or vv is None:
                continue
            out_pts.append((i, tv, vv))
        return out_pts

    train_policy = [
        (i, tv)
        for i, tv, _vv in _pair("final_train_policy_loss", "final_val_policy_loss")
    ]
    val_policy = [
        (i, vv)
        for i, _tv, vv in _pair("final_train_policy_loss", "final_val_policy_loss")
    ]
    line_chart(
        os.path.join(out, "plots", "train_val_policy_loss.png"),
        {"train policy": train_policy, "val policy": val_policy},
        "Policy head loss (train vs validation)",
        "policy loss",
        meta,
    )
    files.append(os.path.join(out, "plots", "train_val_policy_loss.png"))

    train_value = [
        (i, tv)
        for i, tv, _vv in _pair("final_train_value_loss", "final_val_value_loss")
    ]
    val_value = [
        (i, vv)
        for i, _tv, vv in _pair("final_train_value_loss", "final_val_value_loss")
    ]
    line_chart(
        os.path.join(out, "plots", "train_val_value_loss.png"),
        {"train value": train_value, "val value": val_value},
        "Value head loss (train vs validation)",
        "value loss",
        meta,
    )
    files.append(os.path.join(out, "plots", "train_val_value_loss.png"))

    gap = [
        (i, round(vv - tv, 6))
        for i, tv, vv in _pair("final_train_policy_loss", "final_val_policy_loss")
    ]
    line_chart(
        os.path.join(out, "plots", "train_val_gap.png"),
        {"policy gap (val-train)": gap},
        "Train-validation gap, policy head",
        "gap",
        meta,
    )
    files.append(os.path.join(out, "plots", "train_val_gap.png"))
    return files


def _write_family_sampling(out, rows, regimes, meta):
    files = []
    s1 = {
        "rows before dedup": [
            (i, _num(r.get("total_rows_before_dedup"))) for i, r in rows.items()
        ],
        "unique after dedup": [
            (i, _num(r.get("unique_rows_after_dedup"))) for i, r in rows.items()
        ],
    }
    line_chart(
        os.path.join(out, "plots", "rows_dedup.png"),
        s1,
        "Rows before/after dedup",
        "rows",
        meta,
        log=True,
    )
    files.append(os.path.join(out, "plots", "rows_dedup.png"))
    s2 = {
        "retention": [
            (i, r.get("retention"))
            for i, r in rows.items()
            if isinstance(r.get("retention"), (int, float))
        ],
        "entropy mean": [
            (i, _num(r.get("selfplay_target_entropy_mean"))) for i, r in rows.items()
        ],
    }
    line_chart(
        os.path.join(out, "plots", "sampling_entropy.png"),
        s2,
        "Sampling retention + target entropy (any sample40 rows shown are "
        "rule-selected; observed ledger not recorded before P3C)",
        "value",
        meta,
    )
    files.append(os.path.join(out, "plots", "sampling_entropy.png"))

    # Observed per-game sampling ledger (P3C) when present in the source.
    ledger = _load_sampling_ledger(meta.get("source_dir"))
    if ledger:
        led_rows = []
        for it in sorted(ledger):
            a = ledger[it]
            sel = a["selected"] or 1
            led_rows.append(
                {
                    "iteration": it,
                    "games": a["games"],
                    "stored_positions": a["stored"],
                    "selected_positions": a["selected"],
                    "observed_retention": (
                        round(a["selected"] / a["stored"], 4) if a["stored"] else None
                    ),
                    "mean_game_length": (
                        round(a["game_length_sum"] / a["games"], 2)
                        if a["games"]
                        else None
                    ),
                    "early_frac": round(a["early"] / sel, 4),
                    "middle_frac": round(a["middle"] / sel, 4),
                    "late_frac": round(a["late"] / sel, 4),
                    "sampling_limit": a["max_limit"],
                }
            )
        tpath = os.path.join(out, "tables", "sampling_ledger_per_iteration.csv")
        _write_csv_rows(tpath, led_rows, None)
        line_chart(
            os.path.join(out, "plots", "sampling_ledger_observed.png"),
            {
                "observed retention (selected/stored)": [
                    (r["iteration"], r["observed_retention"]) for r in led_rows
                ],
                "late-game selected share": [
                    (r["iteration"], r["late_frac"]) for r in led_rows
                ],
            },
            "Observed per-game sampling ledger (P3C)",
            "fraction",
            meta,
            direction_note="observed, not rule-predicted",
        )
        files += [tpath, os.path.join(out, "plots", "sampling_ledger_observed.png")]
    return files


def _load_sampling_ledger(source_dir):
    """Aggregate observed per-game sampling ledgers under datasets/iter*/."""
    if not source_dir:
        return {}
    import glob as _glob

    out = {}
    for path in _glob.glob(
        os.path.join(source_dir, "datasets", "iter*", "_sampling_ledger_worker_*.jsonl")
    ):
        m = re.search(r"iter(\d+)", os.path.basename(os.path.dirname(path)))
        it = int(m.group(1)) if m else None
        if it is None:
            continue
        agg = out.setdefault(
            it,
            {
                "games": 0,
                "stored": 0,
                "selected": 0,
                "early": 0,
                "middle": 0,
                "late": 0,
                "game_length_sum": 0,
                "max_limit": 0,
            },
        )
        for r in _jsonl(path):
            agg["games"] += 1
            agg["stored"] += int(r.get("stored_positions") or 0)
            agg["selected"] += int(r.get("selected_positions") or 0)
            agg["early"] += int(r.get("early_selected") or 0)
            agg["middle"] += int(r.get("middle_selected") or 0)
            agg["late"] += int(r.get("late_selected") or 0)
            agg["game_length_sum"] += int(r.get("game_length") or 0)
            agg["max_limit"] = max(agg["max_limit"], int(r.get("sampling_limit") or 0))
    return out


# ---------------------------------------------------------------------------
# replay provenance / age (P4-extension instrumentation)
# ---------------------------------------------------------------------------


def _load_replay_provenance(source_dir, lifecycle=None):
    """Aggregate observed replay-provenance records per iteration.

    Two observed sources, in priority order:
      1. ``<source>/datasets/iter*/_replay_provenance_sources.jsonl`` — the primary
         group-level observation written by ``beta_chess/replay_provenance.py``.
      2. the ``replay_provenance`` summary embedded in ``training_lifecycle.jsonl``
         (used when the per-iteration observation file is absent).

    Returns ``{iteration: {"source", "summary", "rows", "externals"}}``. Legacy
    groups keep ``LEGACY_AGE_UNAVAILABLE`` — age is never estimated.
    """
    out = {}
    for path in sorted(
        glob.glob(os.path.join(source_dir, "datasets", "iter*", "_replay_provenance_sources.jsonl"))
    ):
        m = re.search(r"iter(\d+)", os.path.dirname(path))
        if not m:
            continue
        it = int(m.group(1))
        records = list(_jsonl(path))
        recs = [r for r in records if r.get("source_class") == "replay"]
        # rows_running_after_cap is a running total per step; the newest group is
        # first in the observed walk, so a descending walk yields additive deltas
        # whose sum equals the final retained replay window.
        prev = 0
        for r in sorted(recs, key=lambda x: -(x.get("insertion_iteration") or 0)):
            cur = int(r.get("rows_running_after_cap") or 0)
            r["_retained_delta"] = max(0, cur - prev)
            prev = cur
        buckets = {}
        for r in recs:
            label = r.get("age_bucket") or "unavailable"
            b = buckets.setdefault(
                label,
                {
                    "n_source_groups": 0,
                    "rows_loaded": 0,
                    "rows_retained": 0,
                    "rows_discarded_by_cap": 0,
                },
            )
            b["n_source_groups"] += 1
            b["rows_loaded"] += int(r.get("rows_loaded") or 0)
            b["rows_retained"] += int(r.get("_retained_delta") or 0)
            b["rows_discarded_by_cap"] += int(r.get("rows_discarded_by_cap") or 0)
        observed = sum(1 for r in recs if r.get("age_status") == "OBSERVED")
        ages = [r.get("age_iterations") for r in recs if r.get("age_iterations") is not None]
        out[it] = {
            "source": "replay_provenance_jsonl",
            "path": path.replace("\\", "/"),
            "rows": recs,
            "externals": [r for r in records if r.get("source_class") == "external"],
            "summary": {
                "n_source_groups": len(recs),
                "age_buckets": buckets,
                "age_min": min(ages) if ages else None,
                "age_max": max(ages) if ages else None,
                "replay_rows_loaded_raw": sum(int(r.get("rows_loaded") or 0) for r in recs),
                "replay_rows_retained": prev,
                "replay_window_cap": (recs[-1].get("replay_window_cap") if recs else None),
                "observed_groups": observed,
                "legacy_groups": len(recs) - observed,
                "availability": (
                    "OBSERVED_AT_SHARD_GROUP_LEVEL"
                    if recs and observed == len(recs)
                    else "PARTIAL"
                    if observed
                    else "LEGACY_AGE_UNAVAILABLE"
                    if recs
                    else "UNAVAILABLE"
                ),
            },
        }
    for it, row in sorted((lifecycle or {}).items()):
        if it in out or not isinstance(row, dict):
            continue
        summ = row.get("replay_provenance")
        if not summ:
            continue
        out[it] = {
            "source": "training_lifecycle_summary",
            "path": "training_lifecycle.jsonl",
            "rows": [],
            "externals": [],
            "summary": {
                "n_source_groups": summ.get("n_source_groups"),
                "age_buckets": {
                    k: {
                        "n_source_groups": v.get("n_source_groups"),
                        "rows_loaded": v.get("rows_loaded"),
                        "rows_retained": v.get("rows_retained"),
                        "rows_discarded_by_cap": v.get("rows_discarded_by_cap"),
                    }
                    for k, v in (summ.get("age_buckets_detail") or {}).items()
                },
                "age_min": None,
                "age_max": None,
                "replay_rows_loaded_raw": summ.get("replay_rows_loaded_raw"),
                "replay_rows_retained": summ.get("replay_rows_retained"),
                "replay_window_cap": summ.get("replay_window_cap"),
                "observed_groups": None,
                "legacy_groups": None,
                "availability": summ.get("per_row_age_availability"),
            },
        }
    return out


def _write_family_replay_age(out, rows, regimes, meta):
    """Replay age/source exposure family (group-level observed provenance)."""
    prov = _load_replay_provenance(meta.get("source_dir"), meta.get("lifecycle_rows"))
    files = []
    if not prov:
        p = os.path.join(out, "availability", "replay_age_availability.md")
        write(
            p,
            "# Replay age / provenance — UNAVAILABLE\n\n"
            "No `datasets/iter*/_replay_provenance_sources.jsonl` and no `replay_provenance` "
            "lifecycle summary were found for this source. Per-age replay exposure is reported "
            "UNAVAILABLE rather than estimated from directory names or file timestamps.\n\n"
            "The recorder is default-on (`BETACHESS_REPLAY_PROVENANCE=1`); it is written for "
            "runs performed after the P4-extension instrumentation landed.\n",
        )
        return [p]

    buckets_order = ["current", "1-2", "3-5", "6-10", "11+", "unavailable"]
    table_rows = []
    for it in sorted(prov):
        s = prov[it]["summary"]
        rec = {
            "iteration": it,
            "observation_source": prov[it]["source"],
            "availability": s["availability"],
            "n_source_groups": s["n_source_groups"],
            "age_min": s["age_min"],
            "age_max": s["age_max"],
            "replay_rows_loaded_raw": s["replay_rows_loaded_raw"],
            "replay_rows_retained": s["replay_rows_retained"],
            "replay_window_cap": s["replay_window_cap"],
            "legacy_groups": s["legacy_groups"],
        }
        for b in buckets_order:
            v = (s.get("age_buckets") or {}).get(b) or {}
            rec[f"rows_loaded_{b}"] = v.get("rows_loaded")
            rec[f"rows_retained_{b}"] = v.get("rows_retained")
        table_rows.append(rec)
    tpath = os.path.join(out, "tables", "replay_age_per_iteration.csv")
    _write_csv_rows(tpath, table_rows, None)
    files.append(tpath)
    jpath = os.path.join(out, "tables", "replay_age_per_iteration.json")
    _json_dump(jpath, table_rows)
    files.append(jpath)

    series = {
        f"retained rows age {b}": [
            (it, (prov[it]["summary"].get("age_buckets") or {}).get(b, {}).get("rows_retained"))
            for it in sorted(prov)
        ]
        for b in buckets_order
    }
    ppath = os.path.join(out, "plots", "replay_age.png")
    line_chart(
        ppath,
        series,
        "Observed replay exposure by age bucket (group-level, not per-row)",
        "rows retained in the replay window",
        meta,
        direction_note=(
            "age = selection_iteration - insertion_iteration; legacy groups are never estimated"
        ),
    )
    files.append(ppath)

    obs_sources = sorted({v["source"] for v in prov.values()})
    legacy_iters = [
        it for it in sorted(prov) if prov[it]["summary"]["availability"] == "LEGACY_AGE_UNAVAILABLE"
    ]
    latest = prov[max(prov)]
    md = [
        "# Replay age / provenance",
        "",
        f"- iterations with observed provenance records: **{len(prov)}**",
        f"- observation sources: {', '.join(obs_sources)}",
        f"- latest iteration {max(prov)}: availability {latest['summary']['availability']}, "
        f"{latest['summary']['n_source_groups']} source groups",
        f"- replay window cap (last recorded): {latest['summary']['replay_window_cap']}",
        f"- iterations with legacy (age-unavailable) groups: {legacy_iters or 'none'}",
        "",
        "Boundaries: age = `selection_iteration - insertion_iteration` iterations; buckets are",
        "`current` (0), `1-2`, `3-5`, `6-10`, `11+`. Rows inside one `datasets/iterK` group share",
        "the insertion iteration, so age is exact per group and no board tensor is duplicated.",
        "A group is labelled OBSERVED only when the arm's own `training_lifecycle.jsonl`",
        "corroborates the insertion directory; otherwise age is `LEGACY_AGE_UNAVAILABLE` and is",
        "never inferred. Per-bucket `rows_retained` are additive deltas and sum to the retained",
        "window. External rows carry `NOT_APPLICABLE_EXTERNAL` (not iteration-indexed).",
        "",
        "Descriptive data-exposure evidence only — not a strength, promotion, or adoption signal.",
    ]
    mpath = os.path.join(out, "reports", "replay_age.md")
    write(mpath, "\n".join(md) + "\n")
    files.append(mpath)
    apath = os.path.join(out, "availability", "replay_age_availability.md")
    write(
        apath,
        "\n".join(
            [
                "# Replay age availability",
                "",
                "| iteration | observation source | availability | groups | legacy groups |",
                "|---|---|---|---:|---:|",
            ]
            + [
                f"| {it} | {prov[it]['source']} | {prov[it]['summary']['availability']} | "
                f"{prov[it]['summary']['n_source_groups']} | {prov[it]['summary']['legacy_groups']} |"
                for it in sorted(prov)
            ]
        )
        + "\n",
    )
    files.append(apath)
    return files


def _write_family_representation(out, rows, regimes, meta):
    files = []
    finite = {
        "grad_norm_mean (finite)": [
            (i, v)
            for i, r in rows.items()
            for v in [r.get("grad_norm_mean")]
            if isinstance(v, (int, float)) and math.isfinite(v)
        ],
        "grad_norm_max (finite)": [
            (i, v)
            for i, r in rows.items()
            for v in [r.get("grad_norm_max")]
            if isinstance(v, (int, float)) and math.isfinite(v)
        ],
    }
    line_chart(
        os.path.join(out, "plots", "grad_norm_finite.png"),
        finite,
        "Global gradient norm (finite values only; NaN/Inf iterations marked separately)",
        "norm",
        meta,
        log=True,
    )
    files.append(os.path.join(out, "plots", "grad_norm_finite.png"))
    nf = [
        (i, "non-finite")
        for i, r in rows.items()
        if isinstance(r.get("grad_norm_mean"), float)
        and not math.isfinite(r["grad_norm_mean"])
    ]
    if nf:
        write(
            os.path.join(out, "tables", "nonfinite_grad_iterations.csv"),
            "iteration\n" + "\n".join(str(i) for i, _ in nf),
        )
        files.append(os.path.join(out, "tables", "nonfinite_grad_iterations.csv"))
    # per-layer activation data is never fabricated
    write(
        os.path.join(out, "reports", "representation_unavailable.md"),
        "# Representation layer diagnostics\n\nPer-layer activation/gradient/channel and "
        "calibration charts are UNAVAILABLE for all historical data: "
        "settings.json diagnostics.log_activations=false and no per-layer logger ran. "
        "Earliest possible collection: a future run with "
        "diagnostics.log_activations=true (per-layer gradient audit via "
        "BETACHESS_GRADIENT_AUDIT=1 from P3B). No historical data is fabricated.",
    )
    files.append(os.path.join(out, "reports", "representation_unavailable.md"))
    return files


def _write_family_search_holdout(out, rows, regimes, meta):
    files = []
    s = {
        "suite value_error": [
            (i, _num(r.get("suite_value_error"))) for i, r in rows.items()
        ]
    }
    line_chart(
        os.path.join(out, "plots", "suite_value_error.png"),
        s,
        "Frozen search-quality value error",
        "value error",
        meta,
        direction_note="lower is better",
    )
    files.append(os.path.join(out, "plots", "suite_value_error.png"))
    s2 = {
        "suite policy_ce": [
            (i, _num(r.get("suite_policy_ce"))) for i, r in rows.items()
        ],
        "suite action_regret": [
            (i, _num(r.get("suite_action_regret"))) for i, r in rows.items()
        ],
    }
    line_chart(
        os.path.join(out, "plots", "suite_ce_regret.png"),
        s2,
        "Frozen suite policy CE and action regret",
        "value",
        meta,
        direction_note="lower is better",
    )
    files.append(os.path.join(out, "plots", "suite_ce_regret.png"))
    ho = {
        "holdout value_corr": [
            (i, _num(r.get("holdout_value_corr"))) for i, r in rows.items()
        ],
        "holdout policy_top1": [
            (i, _num(r.get("holdout_policy_top1"))) for i, r in rows.items()
        ],
    }
    if any(v is not None for pts in ho.values() for _, v in pts):
        line_chart(
            os.path.join(out, "plots", "holdout_metrics.png"),
            ho,
            "Frozen holdout metrics (block-end c10..c60 only; lichess rows)",
            "value",
            meta,
            direction_note="corr/top1 higher better",
        )
        files.append(os.path.join(out, "plots", "holdout_metrics.png"))
    return files


def _write_family_resources(out, rows, regimes, meta):
    files = []
    s = {
        "iteration wall s": [
            (i, _num(r.get("iteration_wall_s"))) for i, r in rows.items()
        ],
        "selfplay s": [(i, _num(r.get("stage_selfplay_s"))) for i, r in rows.items()],
        "train s": [(i, _num(r.get("stage_train_s"))) for i, r in rows.items()],
    }
    line_chart(
        os.path.join(out, "plots", "resource_wall.png"),
        s,
        "Pipeline wall time by stage",
        "seconds",
        meta,
    )
    files.append(os.path.join(out, "plots", "resource_wall.png"))
    s2 = {
        "nn_evals_per_s": [(i, _num(r.get("nn_evals_per_s"))) for i, r in rows.items()],
        "positions_per_s": [
            (i, _num(r.get("positions_per_s"))) for i, r in rows.items()
        ],
    }
    line_chart(
        os.path.join(out, "plots", "resource_throughput.png"),
        s2,
        "NN evaluations / positions per second",
        "per second",
        meta,
    )
    files.append(os.path.join(out, "plots", "resource_throughput.png"))
    return files


def _write_family_wdl_distribution(out, rows, regimes, meta):
    """Historical predicted-WDL by true class is only possible where raw value-head
    triples were retained (they were not). Provides BACKFILL_AVAILABLE records."""
    path = os.path.join(out, "availability", "wdl_distribution.md")
    write(
        path,
        "# Predicted WDL by true class — BACKFILL_AVAILABLE\n\n"
        "Per-FEN value-head triples were not retained historically. Backfill requires: "
        "(1) the saved checkpoint, (2) the frozen book corpus (3,363), and (3) read-only "
        "inference under --backfill-book-predictions. Retained checkpoints: sample40 "
        "seed iter241 (abfull arm / anchor), all-positions control iter241 (abfull arm), "
        "sample40 final iter301 (monitor60 arm); intermediate c10..c50 checkpoints were "
        "pruned by the pipeline and cannot be backfilled.",
    )
    return [path]


def _audit_summary_rows(path):
    """Parse a gradient_audit_v1 JSONL into a list of normalized dicts."""
    out = []
    for r in _jsonl(path):
        if not isinstance(r, dict):
            continue
        out.append(
            {
                "iteration": r.get("iteration"),
                "epoch": r.get("epoch"),
                "batch_index": r.get("batch_index"),
                "optimizer_steps": r.get("optimizer_steps"),
                "amp_enabled": r.get("amp_enabled"),
                "scale_before": _num(r.get("scale_before")),
                "preclip_total_norm": _num_raw(r.get("preclip_total_norm")),
                "postclip_total_norm": _num_raw(r.get("postclip_total_norm")),
                "nonfinite_grad_tensors": r.get("nonfinite_grad_tensors"),
                "nonfinite_names": list(r.get("nonfinite_names") or []),
                "step_outcome": r.get("step_outcome"),
                "step_applied_inferred": r.get("step_applied_inferred"),
                "post_step_params_finite": r.get("post_step_params_finite"),
                "loss_finite": r.get("loss_finite"),
            }
        )
    return out


def _write_activation_probe(out, probe_path):
    """Render frozen activation-probe rows (compact per-layer summaries)."""
    rows = list(_jsonl(probe_path))
    if not rows:
        return []
    path = os.path.join(out, "tables", "activation_probe_rows.csv")
    _write_csv_rows(path, rows, None)
    # aggregate per layer across probes/batches
    agg = {}
    for r in rows:
        layer = r.get("layer")
        if not layer:
            continue
        a = agg.setdefault(
            layer,
            {
                "n": 0,
                "dead_channels_max": 0,
                "max_abs": 0.0,
                "mean_sum": 0.0,
                "std_sum": 0.0,
            },
        )
        a["n"] += 1
        a["dead_channels_max"] = max(
            a["dead_channels_max"], int(r.get("dead_channels") or 0)
        )
        a["max_abs"] = max(a["max_abs"], float(r.get("max_abs") or 0.0))
        a["mean_sum"] += float(r.get("mean") or 0.0)
        a["std_sum"] += float(r.get("std") or 0.0)
    summary = [
        {
            "layer": k,
            "n": v["n"],
            "dead_channels_max": v["dead_channels_max"],
            "max_abs": v["max_abs"],
            "mean_avg": round(v["mean_sum"] / v["n"], 8),
            "std_avg": round(v["std_sum"] / v["n"], 8),
        }
        for k, v in sorted(agg.items())
    ]
    spath = os.path.join(out, "tables", "activation_probe_layer_summary.csv")
    _write_csv_rows(spath, summary, None)
    dead = [s for s in summary if s["dead_channels_max"] > 0]
    md = [
        "# Frozen activation probe",
        "",
        f"- probe rows: {len(rows)}; layers: {len(summary)}",
        f"- layers with any dead channel: {len(dead)}",
        f"- probe manifest: {os.path.splitext(probe_path)[0]}_manifest.json",
        "",
        "Compact per-layer summaries only (mean/std/quantiles/near-zero/saturation/"
        "dead-channels/channel-variance/max-abs). Production settings.json "
        "diagnostics.log_activations remains false.",
    ]
    mpath = os.path.join(out, "reports", "activation_probe.md")
    write(mpath, "\n".join(md))
    return [path, spath, mpath]


def _write_gradient_audit(out, audit_path, meta=None):
    """Render a P3B gradient_audit_v1 JSONL into tables/plots (post-reproduction)."""
    import math as _m

    rows = _audit_summary_rows(audit_path)
    meta = meta or {"footer": "gradient audit (P3B)"}
    files = []
    total = len(rows)
    pre_finite = sum(
        1
        for r in rows
        if r["preclip_total_norm"] is not None and _m.isfinite(r["preclip_total_norm"])
    )
    post_finite = sum(
        1
        for r in rows
        if r["postclip_total_norm"] is not None
        and _m.isfinite(r["postclip_total_norm"])
    )
    nonfinite_steps = sum(1 for r in rows if (r["nonfinite_grad_tensors"] or 0) > 0)
    applied = sum(1 for r in rows if r["step_applied_inferred"])
    skipped = total - applied
    from collections import Counter

    name_counts = Counter(n for r in rows for n in r["nonfinite_names"])
    summary = {
        "audit_path": audit_path,
        "attempts_total": total,
        "preclip_norm_finite": pre_finite,
        "postclip_norm_finite": post_finite,
        "attempts_with_nonfinite_grad_tensors": nonfinite_steps,
        "optimizer_steps_applied": applied,
        "optimizer_steps_skipped_or_unchanged": skipped,
        "top_nonfinite_parameter_names": dict(name_counts.most_common(15)),
    }
    _json_dump(os.path.join(out, "tables", "gradient_audit_summary.json"), summary)
    md = [
        "# Gradient audit (P3B reproduction output)",
        "",
        f"- attempts total: {total}",
        f"- attempts with >=1 non-finite gradient tensor: {nonfinite_steps}",
        f"- optimizer steps applied (param changed): {applied}; skipped/unchanged: {skipped}",
        f"- pre-clip norm finite: {pre_finite}/{total}; post-clip norm finite: {post_finite}/{total}",
        "",
        "Interpretation: these numbers come from the P3B observational audit "
        "(schema gradient_audit_v1). A skip does not by itself prove a GradScaler "
        "skip; parameter-unchanged inference is the applied/skipped signal. Do not "
        "treat non-finite records as benign; they require the reproduction root-cause "
        "classification.",
        "",
    ]
    if name_counts:
        md += ["Top non-finite parameter names:", ""]
        for name, cnt in name_counts.most_common(15):
            md.append(f"- {name}: {cnt}")
    write(
        os.path.join(out, "reports", "gradient_audit_report.md"), "\n".join(md) + "\n"
    )
    files.append(os.path.join(out, "tables", "gradient_audit_summary.json"))
    files.append(os.path.join(out, "reports", "gradient_audit_report.md"))
    # attempts per iteration with applied/skipped counts
    per_iter = {}
    for r in rows:
        per_iter.setdefault(
            r.get("iteration"), {"attempts": 0, "applied": 0, "nonfinite": 0}
        )
        per_iter[r.get("iteration")]["attempts"] += 1
        if r.get("step_applied_inferred"):
            per_iter[r.get("iteration")]["applied"] += 1
        if (r.get("nonfinite_grad_tensors") or 0) > 0:
            per_iter[r.get("iteration")]["nonfinite"] += 1
    bar_cats = sorted(per_iter)
    applied_vals = [per_iter[i]["applied"] for i in bar_cats]
    nonfinite_vals = [per_iter[i]["nonfinite"] for i in bar_cats]
    bar_chart(
        os.path.join(out, "plots", "gradient_audit_applied_vs_nonfinite.png"),
        bar_cats,
        applied_vals,
        "Optimizer steps applied per iteration (P3B audit)",
        "applied",
        meta,
    )
    bar_chart(
        os.path.join(out, "plots", "gradient_audit_nonfinite_steps.png"),
        bar_cats,
        nonfinite_vals,
        "Attempts with non-finite gradient tensors per iteration (P3B audit)",
        "non-finite attempts",
        meta,
    )
    files.append(os.path.join(out, "plots", "gradient_audit_applied_vs_nonfinite.png"))
    files.append(os.path.join(out, "plots", "gradient_audit_nonfinite_steps.png"))
    return files


def wdl_class_diagnostics(records):
    """Class-level predicted-WDL + calibration diagnostics from per-position records.

    ``records``: list of dicts with ``true_class`` in {won,lost,unproven} and
    predicted probabilities ``p_win``/``p_draw``/``p_loss``. Unproven positions get
    descriptive distributions only (NO accuracy/calibration/confusion truth row).
    """
    classes = ("won", "lost", "unproven")
    per_class = {}
    confusion = {t: {"win": 0, "draw": 0, "loss": 0} for t in classes}
    for cls in classes:
        rs = [r for r in records if r.get("true_class") == cls]
        if not rs:
            continue

        def _qs(key, _rs=rs):
            vals = sorted(float(r[key]) for r in _rs)
            n = len(vals)
            return {
                "mean": round(statistics.fmean(vals), 6),
                "median": round(vals[n // 2], 6),
                "p05": round(vals[int(0.05 * (n - 1))], 6),
                "p95": round(vals[int(0.95 * (n - 1))], 6),
            }

        preds = []
        confs = []
        for r in rs:
            probs = {
                "win": float(r["p_win"]),
                "draw": float(r["p_draw"]),
                "loss": float(r["p_loss"]),
            }
            pred = max(probs, key=probs.get)
            preds.append(pred)
            confs.append(probs[pred])
            confusion[cls][pred] += 1
        entry = {
            "n": len(rs),
            "p_win": _qs("p_win"),
            "p_draw": _qs("p_draw"),
            "p_loss": _qs("p_loss"),
            "pred_argmax_distribution": {
                k: preds.count(k) for k in ("win", "draw", "loss")
            },
            "confidence_mean": round(statistics.fmean(confs), 6),
        }
        if cls in ("won", "lost"):
            # binary calibration on the true outcome (win=1 for won, 0 for lost)
            y = 1.0 if cls == "won" else 0.0
            brier = statistics.fmean((float(r["p_win"]) - y) ** 2 for r in rs)
            correct = sum(1 for r in rs if (r["p_win"] > r["p_loss"]) == (cls == "won"))
            entry["value_head_correct"] = round(correct / len(rs), 6)
            entry["brier_p_win"] = round(brier, 6)
            # 10-bin ECE on p_win confidence
            bins = [[] for _ in range(10)]
            for r in rs:
                p = min(0.999999, max(0.0, float(r["p_win"])))
                bins[int(p * 10)].append((p, y))
            ece = 0.0
            for b in bins:
                if not b:
                    continue
                conf = statistics.fmean(p for p, _ in b)
                acc = statistics.fmean(t for _, t in b)
                ece += (len(b) / len(rs)) * abs(conf - acc)
            entry["ece_p_win_10bin"] = round(ece, 6)
        per_class[cls] = entry
    return {
        "per_class": per_class,
        "confusion_true_class_vs_pred_argmax": confusion,
        "note": "Unproven positions are descriptive-only: no accuracy, calibration, or "
        "confusion truth row is computed for them.",
    }


def _write_family_context_splits(out, rows, regimes, meta):
    path = os.path.join(out, "availability", "context_splits.md")
    write(
        path,
        "# Policy/value by position context — UNAVAILABLE\n\n"
        "Historical evaluator rows did not retain per-position ply/game-length/source/"
        "termination metadata sufficient for context bins, and per-game sampling ledgers "
        "were not recorded before P3C. Context-split metrics are therefore UNAVAILABLE "
        "rather than estimated from aggregate logs. Earliest possible collection: P3C "
        "observed sampling ledger + context-tagged evaluator rows.",
    )
    return [path]


FAMILY_WRITERS = {
    "book": _write_family_book,
    "wdl_distribution": _write_family_wdl_distribution,
    "context_splits": _write_family_context_splits,
    "training": _write_family_training,
    "sampling": _write_family_sampling,
    "replay_age": _write_family_replay_age,
    "representation": _write_family_representation,
    "search_holdout": _write_family_search_holdout,
    "resources": _write_family_resources,
}


# ---------------------------------------------------------------------------
# experiment-specific enrichment (monitor60)
# ---------------------------------------------------------------------------


def build_monitor60_inputs(exp_path=None):
    """Rows from build_table (c1..cN), gate summaries, book_full, availability."""
    exp = exp_path or EXPERIMENT_DEFAULT
    arm = os.path.join(exp, "sample40_evenly_spaced")
    rows_all, _manifest, gate_iters, book_full = build_table(
        exp, arm, "current_net_b8c128"
    )
    rows = {}
    for r in rows_all:
        gi = int(r["trained_global_iter"])
        rows[gi] = r
    for gi in rows:
        r = rows[gi]
        gs = gate_iters.get(gi) or {}
        r["game_n_games"] = gs.get("n_games")
        r["game_ply_mean"] = gs.get("ply_mean")
        r["game_ply_p90"] = gs.get("ply_p90")
        r["early_threefold_rate"] = gs.get("early_threefold_rate")
    # attach block-end holdout rows to the trained iteration that produced them
    ho_path = os.path.join(arm, "holdout_diagnostic.jsonl")
    if os.path.exists(ho_path):
        for h in load_holdout_rows(arm):
            out_iter = ckpt_iter(h.get("candidate_path"))
            trained = (out_iter - 1) if out_iter else None
            if trained in rows:
                p = h.get("policy") or {}
                v = h.get("value") or {}
                rows[trained].update(
                    {
                        "holdout_policy_top1": p.get("policy_top1_holdout"),
                        "holdout_policy_top5": p.get("policy_top5_holdout"),
                        "holdout_policy_loss": p.get("policy_loss_holdout"),
                        "holdout_value_brier": v.get("value_brier_holdout"),
                        "holdout_value_corr": v.get("value_corr_holdout"),
                        "holdout_value_sign_acc": v.get("value_sign_acc_holdout"),
                    }
                )
    _n_rows = len(rows)
    _first = min(rows) if rows else None
    _holdout_rows = [
        i for i, r in rows.items() if r.get("holdout_value_brier") is not None
    ]
    _full_first = min(book_full) if book_full else None
    availability = {
        "book_telemetry": {
            "status": "AVAILABLE" if rows else "UNAVAILABLE",
            "n": _n_rows,
            "sample_size": "1500 positions",
            "earliest_iteration": _first,
            "reason": "per-iteration book rows",
        },
        "book_full_corpus": {
            "status": "AVAILABLE" if book_full else "UNAVAILABLE",
            "n": len(book_full),
            "sample_size": "3363",
            "earliest_iteration": _full_first,
            "reason": "block full-corpus rows",
        },
        "search_suite": {
            "status": "AVAILABLE",
            "n": _n_rows,
            "earliest_iteration": _first,
        },
        "training_lifecycle": {
            "status": "AVAILABLE",
            "n": _n_rows,
            "earliest_iteration": _first,
        },
        "perf": {"status": "AVAILABLE", "n": _n_rows, "earliest_iteration": _first},
        "holdout": {
            "status": "AVAILABLE" if _holdout_rows else "UNAVAILABLE",
            "n": len(_holdout_rows),
            "earliest_iteration": min(_holdout_rows) if _holdout_rows else None,
            "reason": "block-end rows",
        },
        "per_layer_activation": {
            "status": "UNAVAILABLE",
            "reason": "log_activations=false; not collected",
            "earliest_iteration": None,
        },
        "per_layer_gradient": {
            "status": "BACKFILL_AVAILABLE",
            "prerequisites": "P3B isolated reproduction with audit enabled",
        },
        "game_length_termination": {
            "status": "AVAILABLE",
            "n": _n_rows,
            "earliest_iteration": _first,
            "reason": "gate tag-only per-game logs",
        },
        "wdl_distribution": {
            "status": "BACKFILL_AVAILABLE",
            "prerequisites": "--backfill-book-predictions on retained "
            "checkpoints (iter241 seed/control, iter301 final)",
        },
        "context_splits": {
            "status": "UNAVAILABLE",
            "reason": "per-position ply/length metadata not retained; P3C ledger pending",
        },
        "ply_range_splits": {
            "status": "UNAVAILABLE",
            "reason": "evaluator rows did not retain per-position ply metadata",
        },
        "replay_age_distribution": {
            "status": "AVAILABLE" if _replay_age_iters(arm, None) else "BACKFILL_AVAILABLE",
            "granularity": "shard-group (insertion iteration) — not per board row",
            "reason": None
            if _replay_age_iters(arm, None)
            else "no datasets/iter*/_replay_provenance_sources.jsonl in this arm; recorder landed "
            "with the P4-extension instrumentation, so earlier iterations cannot be backfilled "
            "(age is never estimated from directory names)",
            "prerequisites": None
            if _replay_age_iters(arm, None)
            else "a run performed after the P4-extension instrumentation landed",
            "earliest_iteration": (
                min(_replay_age_iters(arm, None)) if _replay_age_iters(arm, None) else None
            ),
        },
        "source_mix_distribution": {
            "status": "PARTIAL",
            "reason": "coarse lifecycle source counts only; full per-source mix needs loader instrumentation",
        },
    }
    full_rows_for_table = [
        {
            "out_iter": ckpt_iter_of(row, "ckpt") or (241 + int(k[1:])),
            "value_accuracy": row.get("value_accuracy"),
            "win_move_top1": row.get("win_move_top1"),
            "win_move_top5": row.get("win_move_top5"),
            "n_positions": row.get("n_positions"),
        }
        for k, row in book_full.items()
    ]
    return {
        "rows": rows,
        "availability": availability,
        "book_full": full_rows_for_table,
        "book_full_map": book_full,
    }


def ckpt_iter_of(row, key):
    return ckpt_iter(row.get(key))


def write_experiment_book_full(out, full_rows_for_table):
    if not full_rows_for_table:
        return []
    path = os.path.join(out, "tables", "book_full_corpus_block_rows.csv")
    _write_csv_rows(path, full_rows_for_table, None)
    return [path]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--experiment", default=None, help="experiment dir (e.g. monitor60)"
    )
    ap.add_argument(
        "--source-dir", default=None, help="dashboard source dir for root history"
    )
    ap.add_argument(
        "--all", action="store_true", help="generate every available family (default)"
    )
    for fam in FAMILIES:
        ap.add_argument(
            FAMILY_FLAGS[fam],
            action="store_true",
            help=f"restrict output to family {fam} (explicit reduction only)",
        )
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--start-iter", type=int, default=None)
    ap.add_argument("--end-iter", type=int, default=None)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--latest", type=int, default=None)
    ap.add_argument(
        "--gradient-audit",
        default=None,
        help="path to a gradient_audit_v1 JSONL (P3B reproduction) to render",
    )
    ap.add_argument(
        "--activation-probe",
        default=None,
        help="path to an activation_probe_v1 JSONL (frozen probe) to render",
    )
    ap.add_argument(
        "--backfill-book-predictions",
        action="store_true",
        help="run read-only value-head inference on retained checkpoints for "
        "predicted-WDL distributions (additive; separate backfill manifest)",
    )
    args = ap.parse_args(argv)

    enabled = set(FAMILIES)
    chosen = {f for f in FAMILIES if getattr(args, f)}
    if chosen:
        enabled = chosen
    if not (args.all or chosen):
        pass  # --all is the default intent; still generate everything

    rows = {}
    availability = {}
    extra_full = []
    provenance_source = {}

    if args.experiment:
        inputs = build_monitor60_inputs(args.experiment)
        rows = inputs["rows"]
        availability = inputs["availability"]
        extra_full = inputs["book_full"]
        source_dir = os.path.join(args.experiment, "sample40_evenly_spaced")
        provenance_source = {
            "source_type": "experiment_sample40_continuation",
            "source_dir": source_dir.replace("\\", "/"),
            "dashboard_sha256s": {
                "book": _sha256(
                    os.path.join(source_dir, "book_validation_dashboard.jsonl")
                ),
                "suite": _sha256(
                    os.path.join(source_dir, "search_quality_dashboard.jsonl")
                ),
                "lifecycle": _sha256(
                    os.path.join(source_dir, "training_lifecycle.jsonl")
                ),
                "holdout": _sha256(
                    os.path.join(source_dir, "holdout_diagnostic.jsonl")
                ),
            },
            "suite_hash": _read_suite_hash(source_dir),
        }
    else:
        source_dir = args.source_dir
        if not source_dir:
            # prefer ROOT live dashboards, else the archive snapshot
            cand = (
                ROOT
                if os.path.exists(os.path.join(ROOT, "training_lifecycle.jsonl"))
                else ARCHIVE_SOURCE
            )
            source_dir = cand
        rows, availability, fullmap = load_source_rows(source_dir)
        extra_full = [
            {
                "out_iter": k,
                "value_accuracy": v.get("value_accuracy"),
                "win_move_top1": v.get("win_move_top1"),
                "win_move_top5": v.get("win_move_top5"),
                "n_positions": v.get("n_positions"),
            }
            for k, v in fullmap.items()
        ]
        provenance_source = {
            "source_type": "dashboard_source_dir",
            "source_dir": os.path.abspath(source_dir).replace("\\", "/"),
            "dashboard_sha256s": {
                "book": _sha256(
                    os.path.join(source_dir, "book_validation_dashboard.jsonl")
                ),
                "suite": _sha256(
                    os.path.join(source_dir, "search_quality_dashboard.jsonl")
                ),
                "lifecycle": _sha256(
                    os.path.join(source_dir, "training_lifecycle.jsonl")
                ),
                "holdout": _sha256(
                    os.path.join(source_dir, "holdout_diagnostic.jsonl")
                ),
            },
            "suite_hash": _read_suite_hash(source_dir),
        }

    run_id = args.run_id or "run_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(RUNS_ROOT, run_id)
    prov = {
        "generator": os.path.basename(__file__),
        "generator_git_sha": _git_sha(),
        "generated_at_utc": _now_utc(),
        "command": " ".join(sys.argv),
        "source": provenance_source,
        "iterations_requested": {
            "start": args.start_iter,
            "end": args.end_iter,
            "stride": args.stride,
            "latest": args.latest,
        },
        "no_direct_arena_strength_claim": True,
        "no_composite_or_promotion_claim": True,
        "footer": (
            f"generator git {_git_sha()[:12]} | source {os.path.basename(source_dir)} | "
            f"suite hash {provenance_source.get('suite_hash')} | generated {_now_utc()}"
        ),
    }

    opts = {
        "run_id": run_id,
        "rows": rows,
        "availability": availability,
        "provenance": prov,
        "enabled": enabled,
        "start_iter": args.start_iter,
        "end_iter": args.end_iter,
        "stride": (args.stride if args.stride else 10),
        "latest": args.latest,
        "regime_annotations": (
            [
                "",
                "## Regime boundary (experiment run)",
                "- iteration 241 starts the sample40_evenly_spaced continuation from seed iter241; "
                "the preceding all-positions production window ended at iteration 235. These two "
                "regimes are NOT concatenated into one continuous series in this run.",
            ]
            if args.experiment
            else []
        ),
        "book_full_rows": extra_full,
        "gradient_audit": args.gradient_audit,
        "activation_probe": args.activation_probe,
        "source_dir": source_dir,
        "lifecycle_rows": _read_lifecycle_map(source_dir),
    }
    out = run_diagnostics(opts)
    if args.backfill_book_predictions:
        _run_backfill_book(out, prov)
    print(f"[diagnostics] generated run: {out}")
    print(f"[diagnostics] families enabled: {sorted(enabled)}")
    return 0


def _read_suite_hash(source_dir):
    for p in (
        os.path.join(source_dir, "search_quality_suite.json"),
        os.path.join(source_dir, "..", "search_quality_suite.json"),
        os.path.join(ROOT, "search_quality_suite.json"),
    ):
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                try:
                    return json.load(f).get("suite_hash")
                except (json.JSONDecodeError, ValueError):
                    return None
    return None


def _write_wdl_class_artifacts(out, cid, diag):
    """Write per-checkpoint class-level predicted-WDL/calibration tables + chart."""
    d = os.path.join(out, "backfill_book_predictions", cid)
    os.makedirs(d, exist_ok=True)
    _json_dump(os.path.join(d, "wdl_class_diagnostics.json"), diag)
    rows = []
    for cls, e in diag["per_class"].items():
        rows.append(
            {
                "true_class": cls,
                "n": e["n"],
                "p_win_mean": e["p_win"]["mean"],
                "p_draw_mean": e["p_draw"]["mean"],
                "p_loss_mean": e["p_loss"]["mean"],
                "pred_argmax_win": e["pred_argmax_distribution"].get("win"),
                "pred_argmax_draw": e["pred_argmax_distribution"].get("draw"),
                "pred_argmax_loss": e["pred_argmax_distribution"].get("loss"),
                "value_head_correct": e.get("value_head_correct"),
                "brier_p_win": e.get("brier_p_win"),
                "ece_p_win_10bin": e.get("ece_p_win_10bin"),
            }
        )
    _write_csv_rows(os.path.join(d, "wdl_class_diagnostics.csv"), rows, None)
    md = [
        f"# Predicted-WDL / calibration by true class — {cid}",
        "",
        diag["note"],
        "",
        "| true class | n | mean p_win | mean p_draw | mean p_loss | pred win/draw/loss "
        "| value-correct | Brier(p_win) | ECE(p_win,10) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['true_class']} | {r['n']} | {r['p_win_mean']} | {r['p_draw_mean']} | "
            f"{r['p_loss_mean']} | {r['pred_argmax_win']}/{r['pred_argmax_draw']}/"
            f"{r['pred_argmax_loss']} | {r['value_head_correct']} | {r['brier_p_win']} | "
            f"{r['ece_p_win_10bin']} |"
        )
    md += [
        "",
        "## True-class vs predicted-argmax confusion",
        "",
        "| true \\ pred | win | draw | loss |",
        "|---|---|---|---|",
    ]
    for cls, cm in diag["confusion_true_class_vs_pred_argmax"].items():
        md.append(f"| {cls} | {cm['win']} | {cm['draw']} | {cm['loss']} |")
    write(os.path.join(d, "wdl_class_diagnostics.md"), "\n".join(md))
    try:
        plt = _matplotlib()
        classes = list(diag["per_class"])
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.25
        for k, key in enumerate(("p_win", "p_draw", "p_loss")):
            ax.bar(
                [c + (k - 1) * width for c in range(len(classes))],
                [diag["per_class"][c][key]["mean"] for c in classes],
                width,
                label=key,
            )
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_title(f"Mean predicted WDL by true class — {cid}")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "wdl_class_means.png"), dpi=130)
        plt.close(fig)
    except Exception:
        pass


def _run_backfill_book(out, prov):
    """Read-only value-head inference on retained checkpoints -> predicted WDL by class.

    Produces its own backfill manifest and never touches source dashboards.
    """
    import torch

    from tools.book_posthoc_compare import CANDIDATES, compute_metrics  # noqa: F401

    corpus = []
    cp = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")
    if not os.path.exists(cp):
        print("[backfill] book corpus missing; skipped")
        return
    with open(cp, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                corpus.append(json.loads(line))

    out_rows = []
    for cid, meta in CANDIDATES.items():
        ckpt = meta["path"]
        if not os.path.exists(ckpt):
            out_rows.append(
                {
                    "ckpt": cid,
                    "status": "UNAVAILABLE",
                    "reason": "checkpoint file absent",
                }
            )
            continue
        import chess.variant

        import encoding
        from evaluation.arena import load_net_from_checkpoint

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = load_net_from_checkpoint(ckpt)
        net.to(device).eval()
        stats = {}
        records = []
        with torch.no_grad():
            for cls in ("won", "lost", "unproven"):
                stats[cls] = {"p_win": [], "p_draw": [], "p_loss": []}
            for rec in corpus:
                cls = rec.get("classification")
                if cls not in stats:
                    continue
                board = chess.variant.AntichessBoard(rec["fen"])
                s = encoding.encode_board(board).transpose(2, 0, 1)
                _, value_out, _ = net(torch.from_numpy(s[None]).float().to(device))
                v = value_out[0].detach().cpu().numpy()
                stats[cls]["p_win"].append(float(v[0]))
                stats[cls]["p_loss"].append(float(v[2]))
                stats[cls]["p_draw"].append(float(v[1]))
                records.append(
                    {
                        "true_class": cls,
                        "p_win": float(v[0]),
                        "p_draw": float(v[1]),
                        "p_loss": float(v[2]),
                    }
                )
        summary = {}
        for cls, vec in stats.items():
            if not vec["p_win"]:
                continue
            summary[cls] = {
                "n": len(vec["p_win"]),
                "p_win_mean": round(statistics.fmean(vec["p_win"]), 4),
                "p_loss_mean": round(statistics.fmean(vec["p_loss"]), 4),
                "p_draw_mean": round(statistics.fmean(vec["p_draw"]), 4),
                "note": "descriptive predicted-WDL only; NO accuracy claim for unproven class",
            }
        diag = wdl_class_diagnostics(records)
        _write_wdl_class_artifacts(out, cid, diag)
        out_rows.append(
            {
                "ckpt": cid,
                "sha256": meta["sha256_prefix"],
                "status": "AVAILABLE",
                "summary": summary,
                "class_diagnostics": diag,
            }
        )
    bdir = os.path.join(out, "backfill_book_predictions")
    os.makedirs(bdir, exist_ok=True)
    payload = {
        "schema": "backfill_book_predictions_v1",
        "generated_at_utc": _now_utc(),
        "generator_git_sha": _git_sha(),
        "corpus_path": cp,
        "corpus_sha256": _sha256(cp),
        "checkpoints": out_rows,
        "note": "Read-only inference; outputs only here; source dashboards untouched.",
    }
    _json_dump(os.path.join(bdir, "backfill_manifest.json"), payload)
    print("[backfill] wrote backfill_book_predictions/backfill_manifest.json")


if __name__ == "__main__":
    sys.exit(main())
