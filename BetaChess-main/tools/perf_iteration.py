"""Per-iteration stage-level performance record (T1 observability, additive).

Writes one ``perf_iteration_<iter>.jsonl`` row per completed iteration with
stage wall-times, per-worker MCTS profiler + inference panel aggregates,
trainer step aggregates, and join keys (run_id, iteration, candidate hash,
parent/input hash, effective resolved settings, wall timestamps).

No training behavior, model, optimizer, replay, search budget, or promotion
behavior is touched; every override in this file defaults to a no-op.
"""

import json
import os
import time

TIMING_NOTE = "host-side approximate (async CUDA kernels; no cuda.synchronize for timing)"

_RUN_ID = None


def run_id():
    """Stable run identifier for this pipeline process (join key)."""
    global _RUN_ID
    if _RUN_ID is None:
        _RUN_ID = f"run_{int(time.time())}_{os.getpid()}"
    return _RUN_ID


def load_worker_stats(iteration):
    """Read datasets/iterN/_perf_worker_*.json (flushed once per worker)."""
    folder = f"datasets/iter{iteration}"
    stats = []
    if not os.path.isdir(folder):
        return stats
    for name in sorted(os.listdir(folder)):
        if not (name.startswith("_perf_worker_") and name.endswith(".json")):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                stats.append(json.load(f))
        except Exception:
            continue
    return stats


def summarize_workers(worker_stats):
    """Iteration-level aggregate of the per-worker MCTS stats.

    Workers run in parallel, so wall = max(worker wall); phases and NN-call
    counts sum across workers; inference batch stats are count-weighted.
    """
    if not worker_stats:
        return {"workers": 0}
    games = sum(w.get("games", 0) for w in worker_stats)
    moves = sum(w.get("moves", 0) for w in worker_stats)
    positions = sum(w.get("positions", 0) for w in worker_stats)
    phases = {}
    nn_calls = 0
    batch_w = 0.0
    fwd_w = 0.0
    h2d_w = 0.0
    d2h_w = 0.0
    for w in worker_stats:
        for row in w.get("profiler", []):
            if row["phase"] == "inference_count":  # a count, not a phase
                continue
            phases[row["phase"]] = phases.get(row["phase"], 0.0) + row["seconds"]
        inf = w.get("infer") or {}
        if inf.get("count"):
            c = int(inf["count"])
            nn_calls += c
            batch_w += c * float(inf.get("batch_mean", 0.0))
            fwd_w += c * float(inf.get("forward_ms_mean", 0.0))
            h2d_w += c * float(inf.get("h2d_ms_mean", 0.0))
            d2h_w += c * float(inf.get("d2h_ms_mean", 0.0))
    return {
        "workers": len(worker_stats),
        "games": games,
        "moves": moves,
        "positions": positions,
        "positions_per_s": round(positions / max(1e-9, max(w.get("worker_wall_s", 0.0) for w in worker_stats)), 2),
        "wall_s_max": round(max(w.get("worker_wall_s", 0.0) for w in worker_stats), 3),
        "phase_seconds": {k: round(v, 3) for k, v in sorted(phases.items(), key=lambda kv: -kv[1])},
        "nn_calls": nn_calls,
        "nn_evals_per_s": round(nn_calls / max(1e-9, max(w.get("worker_wall_s", 0.0) for w in worker_stats)), 1),
        "batch_mean_weighted": round(batch_w / max(1, nn_calls), 2) if nn_calls else None,
        "forward_ms_mean_weighted": round(fwd_w / max(1, nn_calls), 3) if nn_calls else None,
        "h2d_ms_mean_weighted": round(h2d_w / max(1, nn_calls), 3) if nn_calls else None,
        "d2h_ms_mean_weighted": round(d2h_w / max(1, nn_calls), 3) if nn_calls else None,
        "timing_note": TIMING_NOTE,
    }


def load_lifecycle_hashes(iteration, path="training_lifecycle.jsonl"):
    """Parent/input + candidate/output hashes from the lifecycle record."""
    if not os.path.exists(path):
        return {}
    last = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if int(row.get("iteration", -1)) == iteration:
                last = row
    if last is None:
        return {}
    return {
        "trainer_input_hash": last.get("trainer_input_hash"),
        "candidate_output_hash": last.get("candidate_output_hash"),
    }


def append_perf_row(iteration, row):
    """Write one JSONL row (append; per-iteration filename)."""
    path = f"perf_iteration_{iteration}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def build_perf_row(iteration, stages, train_metrics, worker_stats, effective,
                   t_iter_start, lifecycle_path="training_lifecycle.jsonl"):
    """Assemble the iteration row with join keys + aggregates.

    ``stages``: {selfplay_s, train_s, benchmark_s, shadow_sprt_s,
    metrics_s, checkpoint_s, idle_s} (None for skipped stages).
    """
    worker_summary = summarize_workers(worker_stats)
    hashes = load_lifecycle_hashes(iteration, path=lifecycle_path)
    train = {}
    for key in (
        "train_loop_s", "samples_per_s", "optimizer_steps_per_s",
        "step_fwd_ms_mean", "step_fwd_ms_p50", "step_fwd_ms_p99",
        "step_data_ms_mean", "step_bwd_opt_ms_mean", "step_gap_ms_mean",
        "peak_vram_mb", "grad_norm_mean", "grad_norm_max", "param_delta_norm",
        "optimizer_steps", "batches_consumed", "epochs", "final_train_loss",
        "best_val_loss", "final_train_policy_loss", "final_val_policy_loss",
        "selfplay_target_entropy_mean", "selfplay_mean_support",
        "total_rows_before_dedup", "unique_rows_after_dedup",
    ):
        if train_metrics is not None and train_metrics.get(key) is not None:
            train[key] = train_metrics.get(key)
    return {
        "run_id": run_id(),
        "iteration": iteration,
        "wall_timestamp_s": round(time.time(), 3),
        "iteration_wall_s": round(time.time() - t_iter_start, 3),
        "stages": {k: (round(float(v), 3) if v is not None else None) for k, v in stages.items()},
        "worker_stats": worker_stats,
        "workers_summary": worker_summary,
        "hashes": hashes,
        "train": train,
        "effective": effective,
        "timing_note": TIMING_NOTE,
    }
