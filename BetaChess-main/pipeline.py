#!/usr/bin/env python

import argparse
import gc as _gc_module
import json
import os
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime

import torch
import torch.multiprocessing as mp

import beta_chess
from beta_chess import (
    ChessNet,
    _cap_columnar,
    _concat_columnar,
    _iter_shard_files,
    _load_training_shard,
    compile_model,
    get_device,
    load_model_checkpoint,
    resolve_device,
    save_model_checkpoint,
    set_device,
    train,
    verify_model_device,
)
from data_generation.legacy import run_legacy_generation
from evaluation import benchmark
from evaluation.metrics import run_iteration_metrics, update_anchors_on_promotion
from evaluation.promotion import apply_promotion_gate
from search import MCTS_self_play
from tools.checkpoint_util import (
    checkpoint_output_path,
    checkpoint_path,
    ensure_checkpoint,
    load_checkpoint,
    resolve_input_checkpoint,
    save_checkpoint,
)
from tools.startup import get_legacy_model_info, print_startup_banner

_FALLBACK_LOG = "pipeline_fallbacks.log"
_LOG_LEVEL = 0
_resolution_context = None


def _log_fallback(severity, message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] [{severity}] {message}"
    if severity in ("error", "warn") and _LOG_LEVEL >= 0 or severity == "info" and _LOG_LEVEL >= 1:
        print(line, file=sys.stderr)
    try:
        with open(_FALLBACK_LOG, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")
    except OSError:
        pass


def _log_print(*args, level=0, **kwargs):
    if level <= _LOG_LEVEL:
        print(*args, **kwargs)


_compile_model = False
_compile_mode = "reduce-overhead"


_NO_TRAIN = False

_MCTS_GAMES_OVERRIDE = None

_RUN_BASE_ITER = 0

_POC_REJECTIONS = 0
_POC_BEST_ENDGAME = None


DEVICE = get_device()


def _resolved():
    """Resolve pipeline runtime values: settings + CLI runtime overrides.

    In resource_mode=auto the hardware plan (resources.get_plan) provides
    num_processes; explicit CLI/runtime overrides still win.
    """
    from config import load_config

    cfg = load_config()
    g = cfg.general
    e = cfg.evaluation
    rt = cfg.runtime
    num_iterations = rt.num_iterations if rt.num_iterations is not None else g.num_iterations
    skip_mcts_until = g.num_iterations + 1 if rt.skip_mcts else g.skip_mcts_until_iter
    eval_enabled = rt.eval_enabled if rt.eval_enabled is not None else e.enabled
    num_processes = g.num_processes
    if rt.force_num_processes is not None:
        num_processes = max(1, int(rt.force_num_processes))
    else:
        try:
            from resources import get_plan

            plan = get_plan(cfg)
            if plan is not None:
                num_processes = plan.num_processes
        except Exception:
            pass
    return {
        "cfg": cfg,
        "e": e,
        "num_processes": num_processes,
        "num_iterations": num_iterations,
        "skip_mcts_until": skip_mcts_until,
        "eval_enabled": eval_enabled,
    }


def _num_processes():
    return _resolved()["num_processes"]


def _num_iterations():
    return _resolved()["num_iterations"]


def _skip_mcts_until():
    return _resolved()["skip_mcts_until"]


def _eval_enabled():
    return _resolved()["eval_enabled"]


def _eval_cfg():
    return _resolved()["e"]


def _bench_cfg():
    return _resolved()["cfg"].benchmark


def _metrics_cfg():
    return _resolved()["cfg"].metrics


def _scheduled_reads(iteration):
    """Per-iteration self-play reads: ramps num_reads_start -> num_reads_max
    across iterations since the run started (_RUN_BASE_ITER). In auto mode the
    calibration-derived ceiling (plan.reads_max) bounds the ramp so the whole
    MCTS phase fits the time budget."""
    from config import load_config

    m = load_config().mcts
    ramp_iters = max(0, int(iteration) - _RUN_BASE_ITER)
    reads = min(int(m.num_reads_max), int(m.num_reads_start) + int(m.num_reads_ramp_per_iter) * ramp_iters)
    try:
        from resources import get_plan

        plan = get_plan()
        if plan is not None and plan.reads_max is not None:
            reads = min(reads, int(plan.reads_max))
    except Exception:
        pass
    return reads


def _auto_game_budget():
    """Self-play games/worker from the plan (auto mode, calibration-driven)."""
    try:
        from resources import get_plan

        plan = get_plan()
        if plan is not None and plan.num_games_budget is not None:
            return int(plan.num_games_budget)
    except Exception:
        pass
    return None


def _effective_games_total():
    """Total self-play games actually scheduled this iteration: CLI override
    wins, then the calibration plan budget, then settings x workers."""
    if _MCTS_GAMES_OVERRIDE is not None:
        return int(_MCTS_GAMES_OVERRIDE)
    budget = _auto_game_budget()
    if budget is not None:
        return int(budget)
    try:
        from config import load_config

        return int(load_config().mcts.num_games) * _num_processes()
    except Exception:
        return None


def _effective_replay_window():
    """Replay budget actually applied by the loader (truthful reporting).

    ``beta_chess.data_loader.load_some_previous_games`` caps replay at
    ``training.max_replay_positions``. The auto ResourcePlan's
    ``max_replay_positions`` is assigned to ``cfg.data.max_replay_positions``,
    which is not a DataSettings field and is never read by the loader, so the
    plan value is NOT the effective cap. Report the value the loader uses.
    """
    try:
        from config import load_config

        return int(load_config().training.max_replay_positions)
    except Exception:
        return None

def _run_preflight(iteration, expected_epochs=24):
    """Resolve the effective runtime values the upcoming run WILL use and
    assert the recipe spec, before consuming hours of compute.

    Runs AFTER startup calibration + plan construction (main() ordering),
    so the values here are exactly what the loop will execute. Exits 1 on
    any violation (e.g. the calibrator fell back to a different plan).
    """
    import resources as _resources
    from config import load_config

    cfg = load_config()
    plan = _resources.get_plan(cfg)
    tb = cfg.training
    resolved = {
        "effective_games_budget": _effective_games_total(),
        "effective_epochs": int(tb.num_epochs),
        "effective_train_positions": plan.max_train_positions if plan is not None else None,
        "effective_batch_size": (
            plan.train_batch_size
            if plan is not None and plan.train_batch_size is not None
            else int(tb.batch_size)
        ),
        "effective_grad_accum": (
            plan.gradient_accumulation_steps
            if plan is not None and plan.gradient_accumulation_steps is not None
            else int(tb.gradient_accumulation_steps)
        ),
        "effective_selfplay_reads": _scheduled_reads(iteration),
        "promotion_mode": str(cfg.evaluation.promotion_mode),
        "benchmark_enabled": bool(cfg.benchmark.enabled),
    }
    checks = _resources.preflight_checks(resolved, expected_epochs=expected_epochs)
    print("=== PREFLIGHT (recipe-restoration spec) ===")
    print(f"  iteration range: start={iteration} end={_num_iterations()} "
          f"spacing={getattr(cfg.evaluation, 'promotion_every_n_iters', 5)}")
    for c in checks:
        status = "PASS" if c["ok"] else "FAIL"
        print(f"  [{status}] {c['key']}: actual={c['actual']}  expected {c['expected']}")
    failed = [c for c in checks if not c["ok"]]
    if failed:
        print(f"[PREFLIGHT] {len(failed)} violation(s) — aborting BEFORE the run "
              f"(the intended experiment would not execute)")
        return 1
    print("[PREFLIGHT] all checks passed — the run executes under the intended recipe")
    return 0


def _mcts_threads():
    """torch threads per worker in the main process (informational only —
    spawned workers set their own threads in MCTS_self_play)."""
    try:
        from resources import get_plan

        plan = get_plan()
        if plan is not None:
            return max(1, int(plan.threads_per_worker))
    except Exception:
        pass
    return 2


_PINNED_BASELINE = None


def _sha1_file(path):
    """Content hash of a checkpoint (training-lifecycle provenance)."""
    import hashlib

    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _record_training_lifecycle(iteration, input_path, output_path, train_metrics, promo=None):
    """Append the per-iteration compact lifecycle record.

    The iter20-23 incident (2026-08-28): every trained candidate was
    reverted to the baseline by the old promotion gate's copy2, producing
    byte-identical checkpoints while training reported success. This row
    makes the lineage auditable per iteration: the four-hash split
    (trainer input / self-play generator / candidate output / baseline
    best) plus progress metrics and the gate outcome. The invariant
    ``input_hash(t+1) == output_hash(t)`` is checked post-hoc by
    tools/trace_lineage.py.
    """
    input_hash = _sha1_file(input_path)
    output_hash = _sha1_file(output_path)
    baseline_best_hash = _sha1_file(_PINNED_BASELINE) if _PINNED_BASELINE else None
    suite_hash = _frozen_suite_hash()
    loss = train_metrics.get("final_train_loss")
    row = {
        "iteration": iteration,
        "trainer_input_hash": input_hash,
        "selfplay_generator_hash": input_hash,  # no separate pinned best for generation
        "candidate_output_hash": output_hash,
        "baseline_best_hash": baseline_best_hash,
        "evaluation_candidate_hash": output_hash,  # shadow mode never reverts; logged for provenance
        "checkpoint_written": output_hash is not None,
        # Curriculum provenance: resolved phase + limits actually applied at
        # this iteration (the iter-61 coverage bug was invisible without this).
        "curriculum_lookup_iteration": iteration,
        "curriculum_phase_id": None,
        "curriculum_phase_start": None,
        "curriculum_phase_end": None,  # None = open-ended steady state
        "curriculum_fraction_limits": None,
        "param_delta_norm": train_metrics.get("param_delta_norm"),
        "optimizer_steps": train_metrics.get("optimizer_steps"),
        "batches_consumed": train_metrics.get("batches_consumed"),
        "epochs": train_metrics.get("epochs"),
        "final_train_loss": loss,
        "best_val_loss": train_metrics.get("best_val_loss"),
        "loss_finite": bool(loss is not None and loss == loss and abs(loss) != float("inf")),
        "promotion_mode": str(getattr(load_config().evaluation, "promotion_mode", "shadow")),
        "promotion_status": promo.get("promotion_status") if promo else None,
        "benchmark_suite_hash": suite_hash,
        # Resolved runtime values: what was ACTUALLY executed this iteration
        # (settings.json values are overridden by the calibration plan and
        # CLI flags; these fields are the audit trail of the effective config).
        "effective_games_budget": _effective_games_total(),
        "effective_selfplay_reads": _scheduled_reads(iteration),
        "effective_train_positions": train_metrics.get("max_train_positions"),
        "effective_batch_size": train_metrics.get("effective_batch_size"),
        "effective_grad_accum": train_metrics.get("effective_grad_accum"),
        "effective_epochs": train_metrics.get("effective_epochs"),
        "effective_learning_rate": train_metrics.get("effective_learning_rate"),
        "effective_replay_window": _effective_replay_window(),
        "external_data_count": train_metrics.get("external_rows_loaded"),
        "replay_rows_loaded": train_metrics.get("replay_rows_loaded"),
        # P4-extension: compact observed replay provenance/age summary (group-level;
        # legacy rows stay explicitly age-unavailable). Observability only.
        "replay_provenance": train_metrics.get("replay_provenance"),
        "device": str(DEVICE),
        # Per-checkpoint monitoring (2026-08-29: these were computed in
        # train_metrics but NOT persisted — fixed so the next block records
        # them per iteration).
        "final_train_policy_loss": train_metrics.get("final_train_policy_loss"),
        "final_train_value_loss": train_metrics.get("final_train_value_loss"),
        "final_train_moves_left_loss": train_metrics.get("final_train_moves_left_loss"),
        "final_val_policy_loss": train_metrics.get("final_val_policy_loss"),
        "final_val_value_loss": train_metrics.get("final_val_value_loss"),
        "final_val_moves_left_loss": train_metrics.get("final_val_moves_left_loss"),
        "grad_norm_mean": train_metrics.get("grad_norm_mean"),
        "grad_norm_max": train_metrics.get("grad_norm_max"),
        "total_rows_before_dedup": train_metrics.get("total_rows_before_dedup"),
        "unique_rows_after_dedup": train_metrics.get("unique_rows_after_dedup"),
        "source_histogram": train_metrics.get("source_histogram"),
        "selfplay_target_entropy_mean": train_metrics.get("selfplay_target_entropy_mean"),
        "selfplay_target_entropy_p10": train_metrics.get("selfplay_target_entropy_p10"),
        "selfplay_target_entropy_p90": train_metrics.get("selfplay_target_entropy_p90"),
        "selfplay_mean_support": train_metrics.get("selfplay_mean_support"),
    }
    # Populate curriculum provenance from the resolved phase (best-effort:
    # never let logging break the lifecycle record).
    try:
        from beta_chess.curriculum import get_phase_config as _gpc
        _pc = _gpc(iteration)
        row["curriculum_phase_id"] = _pc.get("phase_id")
        row["curriculum_phase_start"] = _pc.get("phase_start")
        row["curriculum_phase_end"] = _pc.get("phase_end")
        row["curriculum_fraction_limits"] = _pc.get("fraction_limits")
    except Exception as _e:  # pragma: no cover - logging must not break training
        row["curriculum_provenance_error"] = str(_e)
    with open("training_lifecycle.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        f"[LIFECYCLE] iter{iteration}: in={str(input_hash)[:8]} "
        f"out={str(output_hash)[:8]} delta={row['param_delta_norm']} "
        f"steps={row['optimizer_steps']} batches={row['batches_consumed']} "
        f"loss={loss} promo={row['promotion_status']}"
    )


def _frozen_suite_hash():
    try:
        from config import load_config

        path = load_config().evaluation.search_quality_suite
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("suite_hash")
    except Exception:
        return None


def _record_perf_iteration(iteration, t_iter_start, t_mcts_done, t_train_start,
                           t_train_done, t_bench_start, t_bench_done,
                           t_metrics_start, t_metrics_done,
                           t_checkpoint_start, t_checkpoint_done, promo, train_metrics):
    """Stage-level performance record (T1) — additive JSONL, never behavior.

    Writes perf_iteration_<iter>.jsonl: stage wall-times, per-worker MCTS
    profiler + inference panel aggregates, trainer step aggregates, and the
    join keys (run_id, iteration, hashes, effective settings, timestamps).
    """
    try:
        from tools.perf_iteration import append_perf_row, build_perf_row, load_worker_stats

        now = time.time()
        stages = {
            "selfplay_s": t_mcts_done - t_iter_start,
            "train_s": (t_train_done - t_train_start) if (t_train_start and t_train_done) else None,
            "benchmark_s": (t_bench_done - t_bench_start) if (t_bench_start and t_bench_done) else None,
            "shadow_sprt_s": promo.get("evaluation_wall_s") if promo else None,
            "metrics_s": t_metrics_done - t_metrics_start,
            "checkpoint_s": t_checkpoint_done - t_checkpoint_start,
        }
        accounted = sum(v for v in stages.values() if v is not None)
        stages["idle_s"] = max(0.0, (now - t_iter_start) - accounted)

        effective = {
            "effective_games_budget": _effective_games_total(),
            "effective_selfplay_reads": _scheduled_reads(iteration),
            "effective_train_positions": (train_metrics or {}).get("max_train_positions"),
            "effective_batch_size": (train_metrics or {}).get("effective_batch_size"),
            "effective_grad_accum": (train_metrics or {}).get("effective_grad_accum"),
            "effective_total_batch": (train_metrics or {}).get("effective_total_batch"),
            "effective_epochs": (train_metrics or {}).get("effective_epochs"),
            "effective_learning_rate": (train_metrics or {}).get("effective_learning_rate"),
            "effective_replay_window": _effective_replay_window(),
            "external_data_count": (train_metrics or {}).get("external_rows_loaded"),
            "replay_rows_loaded": (train_metrics or {}).get("replay_rows_loaded"),
            "promotion_mode": str(getattr(_resolved()["e"], "promotion_mode", "shadow")),
        }
        row = build_perf_row(
            iteration,
            stages,
            train_metrics,
            load_worker_stats(iteration),
            effective,
            t_iter_start,
        )
        path = append_perf_row(iteration, row)

        def _fmt_seconds(v):
            return f"{v:.0f}s" if v is not None else "-"

        print(
            f"[PERF] iter{iteration}: selfplay={_fmt_seconds(stages['selfplay_s'])} "
            f"train={_fmt_seconds(stages['train_s'])} bench={_fmt_seconds(stages['benchmark_s'])} "
            f"sprt={_fmt_seconds(stages['shadow_sprt_s'])} idle={_fmt_seconds(stages['idle_s'])} -> {path}"
        )
    except Exception as exc:
        print(f"[PERF] iter{iteration}: record failed ({type(exc).__name__}: {exc})")


def _run_search_quality_bench(candidate_path, iteration):
    """Score a new candidate against the frozen search-quality suite.

    Runs in a spawn subprocess so the tool's legacy-backend env does not
    leak into the pipeline process. Appends rows to
    search_quality_dashboard.jsonl and prints the per-sub-suite summary.
    """
    try:
        from config import load_config

        e = load_config().evaluation
        if not e.search_quality_bench:
            return
        suite = e.search_quality_suite
        if not os.path.exists(suite):
            print(f"[BENCH-Q] suite {suite} missing; skipping search-quality bench")
            return
        t0 = time.time()
        import subprocess

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.benchmark_search_quality",
                "--score-candidate",
                candidate_path,
                "--suite",
                suite,
            ],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        wall = time.time() - t0
        summary_lines = [
            ln for ln in (result.stdout or "").splitlines()
            if "policy_distribution" in ln or "decision_critical" in ln
        ]
        print(f"[BENCH-Q] iter{iteration}: candidate bench done in {wall:.0f}s")
        for ln in summary_lines:
            print(f"  {ln.strip()}")
        if result.returncode != 0:
            print(f"[BENCH-Q] iter{iteration}: benchmark failed ({result.returncode}): {result.stderr[-500:]}")
    except Exception as exc:
        print(f"[BENCH-Q] iter{iteration}: benchmark error: {type(exc).__name__}: {exc}")


def _run_book_validation(candidate_path, iteration):
    """Score the candidate against the unified Watkins opening-book corpus.

    Gated off by default (``book_validation.enabled``). Runs in a spawn
    subprocess (same pattern as the search-quality bench) so the tool's
    environment never leaks into the pipeline; appends one row to
    book_validation_dashboard.jsonl and prints a one-line summary.
    """
    try:
        from config import load_config

        bv = load_config().book_validation
        if not bv.enabled:
            return
        corpus = os.path.join(bv.book_dir, "book_positions.jsonl")
        if not os.path.exists(corpus):
            print(f"[BOOK] corpus {corpus} missing; run `python tools/validate_book.py build` first")
            return
        t0 = time.time()
        import subprocess

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.validate_book",
                "score",
                "--ckpt",
                candidate_path,
                "--positions",
                str(bv.positions),
                "--reads",
                str(bv.reads),
                "--seed",
                str(bv.seed),
            ],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        wall = time.time() - t0
        last = (result.stdout or "").strip().splitlines()
        summary = last[-1] if last else ""
        print(f"[BOOK] iter{iteration}: book validation done in {wall:.0f}s")
        print(f"  {summary}")
        if result.returncode != 0:
            print(f"[BOOK] iter{iteration}: book validation failed ({result.returncode}): {result.stderr[-500:]}")
    except Exception as exc:
        print(f"[BOOK] iter{iteration}: book validation error: {type(exc).__name__}: {exc}")


def _fail_fast_on_noop(iteration, input_path, output_path, train_metrics):
    """Fail fast when training reported success but the checkpoint did not change.

    Guards against any future carry-forward/rollback/zero-gradient regression
    (the iter20-23 incident). A no-op iteration must NOT be labeled completed.
    """
    if not train_metrics:
        return
    epochs = int(train_metrics.get("epochs", 0) or 0)
    if epochs <= 0:
        return  # explicit skip path (e.g., no training rows)
    in_hash = _sha1_file(input_path)
    out_hash = _sha1_file(output_path)
    delta = train_metrics.get("param_delta_norm")
    if out_hash is not None and out_hash == in_hash and (delta is None or float(delta) < 1e-9):
        print(
            f"\n[TRAINING-NOOP] iteration {iteration}: training ran {epochs} epochs "
            f"but output checkpoint == input checkpoint (hash {out_hash[:8]}); "
            f"param_delta_norm={delta}. Marking iteration invalid and stopping."
        )
        save_checkpoint(iteration, status="training_noop")
        raise RuntimeError(
            f"training_noop_checkpoint at iteration {iteration}: output hash == input hash "
            f"({out_hash[:8]}) with delta {delta} after {epochs} epochs — a carry-forward/"
            f"rollback regression; the checkpoint lineage must be fixed before continuing."
        )


def _resolve_pinned_baseline():
    """Resolve the pinned-baseline checkpoint for the SPRT gate.

    Chain: model_data/operational_baseline.json (written only by ACTIVE mode
    on ACCEPT_H1) -> anchors.json promotion history (last entry) -> newest
    intact current_net_* checkpoint (numeric iteration). Shadow mode never
    writes the baseline file, so the chain ends at the newest checkpoint
    until the first active-mode promotion.
    """
    import glob
    import re

    for source_path in ("model_data/operational_baseline.json", "model_data/anchors.json"):
        if not os.path.exists(source_path):
            continue
        try:
            with open(source_path, encoding="utf-8") as f:
                data = json.load(f)
            if "baseline_path" in data:
                candidate = data.get("baseline_path")
            else:
                history = data.get("history", [])
                candidate = history[-1].get("path") if history else None
            if candidate and os.path.exists(candidate):
                print(f"[RESOURCE] pinned baseline (from {os.path.basename(source_path)}): {candidate}")
                return candidate
        except Exception as exc:
            print(f"[RESOURCE] pinned-baseline source {source_path} unreadable ({exc}); trying next")

    from tools.checkpoint_util import checkpoint_prefix

    prefix = checkpoint_prefix()
    files = glob.glob(f"./model_data/{prefix}_iter*.pth.tar")
    if not files:
        print("[RESOURCE] no intact checkpoints found; pinned baseline = None")
        return None
    newest = max(files, key=lambda p: int(re.search(r"_iter(\d+)\.pth\.tar$", p).group(1)))
    print(f"[RESOURCE] pinned baseline (newest intact): {newest}")
    return newest


def run_MCTS(iteration, override_games=None):
    mp.set_start_method("spawn", force=True)
    torch.set_num_threads(_mcts_threads())
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    current_net_filename = ensure_checkpoint(iteration)
    net = ChessNet()

    if override_games is not None:
        mcts_per_worker = max(1, override_games // _num_processes())
        print(f"MCTS game override: {override_games} total -> {mcts_per_worker} per worker")
    else:
        budget = _auto_game_budget()
        if budget is not None:
            mcts_per_worker = max(1, budget // _num_processes())
            print(f"[RESOURCE] MCTS game budget: {budget} total -> {mcts_per_worker} per worker (auto plan)")
        else:
            mcts_per_worker = None

    print("#############################")
    print(f"# MCTS using {DEVICE} #")
    print("#############################")

    net.to(DEVICE)
    if not load_model_checkpoint(net, current_net_filename, strict=True):
        raise RuntimeError(f"Could not load {current_net_filename}")
    placed = verify_model_device(net, DEVICE)
    print(f"[MCTS] Device placement verified: model tensors on {placed}")
    net.share_memory()
    net.eval()
    if _compile_model:
        net = compile_model(net, _compile_mode)

    data_dir = f"./datasets/iter{iteration}/"
    os.makedirs(data_dir, exist_ok=True)

    sentinel_files = [os.path.join(data_dir, f"_mcts_worker_{cpu}_done") for cpu in range(_num_processes())]
    if all(os.path.exists(sf) for sf in sentinel_files):
        npz_files = _iter_shard_files(data_dir)
        if len(npz_files) >= _num_processes():
            _log_print(
                f"All {_num_processes()} MCTS workers already completed for iteration {iteration}; "
                f"reusing {len(npz_files)} existing dataset files",
                level=0,
            )
            return
        else:
            print(f"Sentinels found but only {len(npz_files)} npz files; regenerating")

    processes = []
    reads_this_iter = _scheduled_reads(iteration)
    print(f"[MCTS] iteration {iteration}: {reads_this_iter} reads/game (scheduled)")
    # Stable run identity shared by every spawned worker (spawned processes
    # inherit os.environ) so quality-gate / perf records join across workers.
    if "BETACHESS_RUN_ID" not in os.environ:
        from tools.perf_iteration import run_id as _perf_run_id

        os.environ["BETACHESS_RUN_ID"] = _perf_run_id()
    for worker_id in range(_num_processes()):
        ckpt_path = os.path.join(data_dir, f"_mcts_worker_{worker_id}_iter{iteration}_ckpt.json")
        resume_from = 0
        if os.path.exists(ckpt_path):
            try:
                with open(ckpt_path) as f:
                    ckpt = json.load(f)
                resume_from = int(ckpt.get("game_idx", 0))
                print(f"MCTS worker {worker_id} resuming from game {resume_from}")
            except Exception as ex:
                print(f"MCTS worker {worker_id} corrupt checkpoint, restarting: {ex}")
        if mcts_per_worker is not None:
            process = mp.Process(
                target=MCTS_self_play,
                args=(net, worker_id, iteration),
                kwargs={"num_games": mcts_per_worker, "resume_from": resume_from, "num_reads": reads_this_iter},
            )
        else:
            process = mp.Process(
                target=MCTS_self_play,
                args=(net, worker_id, iteration),
                kwargs={"resume_from": resume_from, "num_reads": reads_this_iter},
            )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"MCTS worker exited with code {process.exitcode}")

    _gc_module.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"MCTS iteration {iteration} completed")


def _apply_iteration_phase_config(iteration):
    config = beta_chess.get_phase_config(iteration)
    from config import load_config

    cfg = load_config()
    sw = config.get("source_weights")
    if sw:
        for src, vals in sw.items():
            cfg.data._phase_source_weights[src] = (float(vals[0]), float(vals[1]), float(vals[2]))
        phase_range = f"{config.get('phase_start', '?')}-{config.get('phase_end', '?')}"
        print(
            f"[Phase {phase_range}] Source weights: "
            f"{ {k: v for k, v in cfg.data._phase_source_weights.items() if k in ('selfplay', 'lichess')} }"
        )
    bq = config.get("batch_quotas")
    if bq:
        cfg.data._phase_batch_quotas = bq
        print(f"[Phase {phase_range}] Batch quotas: {bq}")
    ls = config.get("lichess_shards")
    if ls is not None:
        cfg.data._phase_lichess_shards = int(ls)
        print(f"[Phase {phase_range}] Lichess shards/iter: {ls}")


def run_net_training(iteration, cfg=None):
    if cfg is None:
        from config import load_config

        cfg = load_config()

    t = cfg.training

    _gc_module.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    net_to_train = resolve_input_checkpoint(iteration)
    save_as = checkpoint_output_path(iteration + 1)

    data_path = f"./datasets/iter{iteration}/"
    if not os.path.exists(data_path):
        print(f"MCTS skipped for iteration {iteration} -- no self-play data, relying on external data")

    datasets = []
    t_load = time.time()
    shard_files = _iter_shard_files(data_path)
    for path in shard_files:
        try:
            shard_cd = _load_training_shard(path, "selfplay")
            if shard_cd is None or len(shard_cd) == 0:
                continue
            datasets.append(shard_cd)
            total = sum(len(cd) for cd in datasets)
            if t.max_current_iteration_positions > 0 and total > t.max_current_iteration_positions:
                # Cap by row selection on the concatenated arrays (the legacy
                # random.sample over the row list is equivalent).
                datasets = [_cap_columnar(_concat_columnar(datasets), t.max_current_iteration_positions)]
        except Exception as e:
            print(f"Error loading {path}: {e}")

    datasets = _concat_columnar(datasets)
    load_sec = time.time() - t_load
    total_rows = len(datasets) if datasets is not None else 0
    print(f"Loaded {total_rows} positions in {load_sec:.2f}s ({total_rows / max(1e-6, load_sec):.0f} pos/s)")

    if total_rows == 0:
        _log_print(f"No self-play data found for iteration {iteration} -- relying on external data only", level=0)
        _log_fallback("warn", f"No self-play data found for iteration {iteration} — relying on external data only")

    mp.set_start_method("spawn", force=True)
    net = ChessNet()

    print("#############################")
    print(f"# Training using {DEVICE} #")
    print("#############################")

    net.to(DEVICE)
    if not load_model_checkpoint(net, net_to_train, strict=True):
        raise RuntimeError(f"Could not load {net_to_train}")
    net.share_memory()
    net.train()
    if _compile_model:
        net = compile_model(net, _compile_mode)

    best_checkpoint, train_metrics = train(net, datasets, iteration, cfg=cfg)
    if best_checkpoint is None or os.path.abspath(best_checkpoint) != os.path.abspath(save_as):
        save_model_checkpoint(net, save_as)

    # Fail fast on a no-op checkpoint BEFORE the gate can interact with it.
    _fail_fast_on_noop(iteration, net_to_train, save_as, train_metrics)

    # Old-checkpoint cleanup, NOW baseline-aware: the pinned SPRT baseline
    # and this iteration's input/output must never be deleted (2026-08-29
    # incident: keep_last=3 wiped the pinned baseline iter28 -> gate crash
    # at iter35, and destroyed the iter23 anchor + iter28 reference files).
    from beta_chess.checkpoint import _cleanup_old_checkpoints

    _cleanup_old_checkpoints(
        keep_last=10,
        protected=[p for p in [_PINNED_BASELINE, net_to_train, save_as, checkpoint_path(0)] if p],
    )

    promo = apply_promotion_gate(
        iteration,
        net_to_train,
        save_as,
        pinned_baseline=_PINNED_BASELINE,
    )

    # Compact lifecycle record, written AFTER the gate so the evaluation
    # hash and promotion status are included (the next iteration's
    # trainer_input_hash must equal this candidate_output_hash).
    _record_training_lifecycle(iteration, net_to_train, save_as, train_metrics, promo)
    return promo, train_metrics

    print(f"Training iteration {iteration} completed, saved to {save_as}")

    _gc_module.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    promo = apply_promotion_gate(
        iteration,
        net_to_train,
        save_as,
        pinned_baseline=_PINNED_BASELINE,
    )
    return promo, train_metrics


def _poc_stop_reason(iteration, promo, train_metrics):
    if train_metrics.get("nan"):
        return "stopped_nan"
    if train_metrics.get("overfit"):
        return "stopped_overfit_train"
    plateau_iters = _eval_cfg().stop_on_plateau_iters
    if plateau_iters > 0:
        bv = train_metrics.get("best_val_loss")
        if bv is not None:
            global _POC_BEST_VAL, _POC_NO_IMPROVE
            if _POC_BEST_VAL is None or bv < _POC_BEST_VAL - 0.005:
                _POC_BEST_VAL = bv if _POC_BEST_VAL is None else min(_POC_BEST_VAL, bv)
                _POC_NO_IMPROVE = 0
            else:
                _POC_NO_IMPROVE += 1
            if plateau_iters <= _POC_NO_IMPROVE:
                return "stopped_plateau"
    if promo is None:
        return None

    global _POC_REJECTIONS, _POC_BEST_ENDGAME
    if promo.get("would_promote"):
        _POC_REJECTIONS = 0
    else:
        _POC_REJECTIONS += 1
    if (
        _eval_cfg().stop_after_consecutive_rejections > 0
        and _eval_cfg().stop_after_consecutive_rejections <= _POC_REJECTIONS
    ):
        return "stopped_gate_fail"

    acc = promo.get("endgame_candidate_accuracy")
    if acc is None:
        return None
    if (
        _eval_cfg().endgame_floor > 0.0
        and iteration >= _eval_cfg().endgame_floor_from_iter
        and acc < _eval_cfg().endgame_floor
    ):
        return "stopped_no_learn"
    if _POC_BEST_ENDGAME is not None and acc < _POC_BEST_ENDGAME - _eval_cfg().endgame_stop_regression_pct:
        return "stopped_overfit_endgame"
    _POC_BEST_ENDGAME = acc if _POC_BEST_ENDGAME is None else max(_POC_BEST_ENDGAME, acc)
    return None


def _append_poc_metrics(iteration, promo, train_metrics, stop_reason, bench=None, metrics_row=None):
    row = {"iteration": iteration}
    for key in ("final_train_loss", "best_val_loss", "epochs", "overfit", "nan"):
        row[key] = train_metrics.get(key)
    if promo:
        row["would_promote"] = promo.get("would_promote")
        row["checkpoint_retained"] = promo.get("checkpoint_retained")
        row["baseline_updated"] = promo.get("baseline_updated")
        row["promotion_status"] = promo.get("promotion_status")
        row["promotion_mode"] = promo.get("mode")
        row["promotion_outcome"] = promo.get("promotion_outcome", promo.get("outcome"))
        row["candidate_score_rate"] = promo.get("candidate_score_rate")
        row["games"] = promo.get("games", 0)
        row["endgame_candidate_accuracy"] = promo.get("endgame_candidate_accuracy")
        row["endgame_baseline_accuracy"] = promo.get("endgame_baseline_accuracy")
    if bench:
        row["bench_score"] = bench.get("score_rate")
        row["bench_games"] = bench.get("games")
        row["bench_opponent"] = bench.get("b")
        row["bench_carried"] = bench.get("carried_forward", False)
    if metrics_row:
        for key in (
            "sprt_result",
            "sprt_games",
            "sprt_result_best5",
            "sprt_games_best5",
            "sprt_result_best20",
            "sprt_games_best20",
            "score_vs_prev",
            "score_vs_best5",
            "score_vs_best20",
            "policy_top1_holdout",
            "policy_loss_holdout",
            "value_brier_holdout",
            "value_corr_holdout",
            "value_sign_acc_holdout",
            "value_zeroed_delta",
        ):
            if metrics_row.get(key) is not None:
                row[key] = metrics_row[key]
    row["consecutive_rejections"] = _POC_REJECTIONS
    row["stop_reason"] = stop_reason
    with open("poc_metrics.jsonl", "a", encoding="utf-8") as out:
        out.write(json.dumps(row, sort_keys=True) + "\n")


def _handle_interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="BetaChess Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py                        Normal run
  python pipeline.py --num-workers 0        Force single-process DataLoader
  python pipeline.py --max-positions 50000  Limit training dataset size
  python pipeline.py --profile              Enable memory/GPU profiling
  python pipeline.py --no-symmetry          Disable symmetry augmentation
  python pipeline.py --no-mcts --no-eval    Train only, skip MCTS and evaluation
  python pipeline.py --resume               Resume from last checkpoint
  python pipeline.py --device auto          Use CUDA when available, else CPU
  python pipeline.py --device cpu           Force CPU
  python pipeline.py --device cuda          Require CUDA; fail if unavailable
        """,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers (default: auto-detect)",
    )
    parser.add_argument("--max-positions", type=int, default=None, help="Override MAX_TRAIN_POSITIONS cap")
    parser.add_argument(
        "--max-runtime-minutes",
        type=float,
        default=0.0,
        help="Stop after this many minutes of runtime; a running iteration finishes before the next starts (0 = unlimited)",
    )
    parser.add_argument("--profile", action="store_true", help="Enable detailed memory/GPU profiling")
    parser.add_argument("--skip-memory-check", action="store_true", help="Skip memory budget pre-check")
    parser.add_argument("--no-symmetry", action="store_true", help="Disable symmetry augmentation")
    parser.add_argument("--start-iter", type=int, default=None, help="Start from specific iteration")
    parser.add_argument("--end-iter", type=int, default=None, help="End at specific iteration (inclusive)")
    parser.add_argument("--no-mcts", action="store_true", help="Skip MCTS self-play entirely")
    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help="Override the MCTS self-play game count (validation blocks; the auto plan budget otherwise applies)",
    )
    parser.add_argument("--no-train", action="store_true", help="Skip training entirely")
    parser.add_argument("--no-eval", action="store_true", help="Skip evaluation/promotion gate")
    parser.add_argument("--resume", action="store_true", help="Resume from last training checkpoint")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device policy: auto (CUDA when available, else CPU), cpu, or cuda[:N] (required; fails if unavailable)",
    )
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Apply torch.compile to the model for training and inference",
    )
    parser.add_argument(
        "--compile-mode",
        default="reduce-overhead",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile mode (default: reduce-overhead)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete any existing checkpoint and start training from iteration 0",
    )
    parser.add_argument(
        "--no-legacy",
        action="store_true",
        help="Skip legacy self-play generation even on fresh start",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Resolve + assert the effective runtime recipe (preflight spec) and exit "
        "without running any iteration; exit code 1 on any violation",
    )
    parser.add_argument(
        "--preflight-epochs",
        type=int,
        default=24,
        help="Expected epoch budget asserted by --preflight-only (24 = recipe-"
        "restoration spec; 6 = update-ratio experiment from the 2026-08-29 diagnosis)",
    )
    parser.add_argument(
        "--pinned-baseline",
        default=None,
        help="Explicit pinned baseline for the SPRT gate (position-sampling A/B: "
        "both arms MUST share the same content-addressed anchor path; automatic "
        "baseline resolution is prohibited for the A/B)",
    )
    parser.add_argument(
        "--expected-baseline-sha256",
        default=None,
        help="Fail closed before the first iteration if the pinned baseline's "
        "sha256 != this value (checkpoint identity is by hash, never filename)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Minimal output: iteration number + score + time only",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Maximal output: all model loads, dataset loads, per-epoch loss, GPU memory",
    )
    args = parser.parse_args()
    if args.quiet and args.debug:
        print("[PIPELINE] --quiet and --debug are mutually exclusive. Using --debug.")
    if args.debug:
        _LOG_LEVEL = 1
    elif args.quiet:
        _LOG_LEVEL = -1
    _compile_model = args.compile_model
    _compile_mode = args.compile_mode
    _no_legacy = args.no_legacy
    if args.games is not None:
        _MCTS_GAMES_OVERRIDE = args.games
        print(f"[CLI] Override: MCTS games={args.games}")

    signal.signal(signal.SIGINT, _handle_interrupt)
    signal.signal(signal.SIGTERM, _handle_interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_interrupt)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs("./datasets/", exist_ok=True)
    os.makedirs("./model_data/", exist_ok=True)

    from config import load_config

    cfg = load_config()
    rt = cfg.runtime

    if args.num_workers is not None:
        rt.force_num_workers = args.num_workers
        print(f"[CLI] Override: num_workers={args.num_workers}")

    if args.max_runtime_minutes > 0:
        rt.max_runtime_minutes = args.max_runtime_minutes
        print(f"[CLI] Override: max_runtime_minutes={args.max_runtime_minutes}")

    if args.max_positions is not None:
        rt.max_train_positions = args.max_positions
        rt.max_train_positions_auto = False
        print(f"[CLI] Override: max_train_positions={args.max_positions}")

    if args.profile:
        rt.profile_resources = True
        print("[CLI] Profiling enabled")

    if args.no_symmetry:
        rt.augment_symmetry = False
        print("[CLI] Symmetry augmentation disabled")

    if args.end_iter is not None:
        rt.num_iterations = args.end_iter
        print(f"[CLI] Override: _num_iterations()={args.end_iter}")

    if args.no_mcts:
        rt.skip_mcts = True
        print("[CLI] MCTS self-play disabled for all iterations")

    if args.no_train:
        _NO_TRAIN = True
        print("[CLI] Training disabled -- only MCTS will run")

    if args.no_eval:
        rt.eval_enabled = False
        print("[CLI] Evaluation/promotion gate disabled")

    if args.device:
        try:
            resolved = resolve_device(args.device)
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        os.environ["FORCE_DEVICE"] = str(resolved)
        rt.device = str(resolved)
        set_device(resolved)
        print(f"[CLI] Device requested={args.device!r} resolved={resolved}")

    # Refresh cached device reference — may have changed via settings or CLI
    DEVICE = get_device()
    if not args.device:
        print(f"[CLI] Device requested=config:{cfg.general.device!r} resolved={DEVICE}")

    ensure_checkpoint(0)

    # Adaptive resource mode: calibrate per-step overhead with the small
    # model, then build the hardware plan before the iteration loop.
    try:
        import resources

        if resources.auto_enabled(cfg) and cfg.general.calibrate_resources:
            from tools.calibrate import calibrate

            calib = calibrate(cfg=cfg, device=DEVICE)
            resources.set_calibration(calib)
        hw = resources.detect_hardware(DEVICE)
        plan = resources.plan_resources(hw, cfg=cfg, calib=resources.get_calibration())
        resources.set_plan(plan)
        resources.print_plan_banner(cfg)
    except Exception as exc:
        print(f"[RESOURCE] adaptive planning skipped ({type(exc).__name__}: {exc}); using settings.json values")

    # Pinned baseline for the SPRT gate. The position-sampling A/B driver always
    # passes an explicit --pinned-baseline + --expected-baseline-sha256 so both
    # arms evaluate against the SAME content-addressed anchor (automatic
    # resolution would let each arm pick a different baseline and answer two
    # different questions).
    if args.pinned_baseline is not None:
        _PINNED_BASELINE = args.pinned_baseline
        print(f"[CLI] Override: pinned baseline = {args.pinned_baseline}")
    else:
        _PINNED_BASELINE = _resolve_pinned_baseline()
    if args.expected_baseline_sha256 is not None:
        from beta_chess.checkpoint import verify_checkpoint_sha256

        if _PINNED_BASELINE is None:
            print(
                "[FAIL] --expected-baseline-sha256 given but no pinned baseline "
                "resolved — refusing to start"
            )
            sys.exit(1)
        if not verify_checkpoint_sha256(
            _PINNED_BASELINE, args.expected_baseline_sha256, tag="pinned_baseline"
        ):
            sys.exit(1)
        print(f"[PIPELINE] pinned baseline sha256 verified: {args.expected_baseline_sha256[:16]}…")

    checkpoint = load_checkpoint()
    start_iteration = 0

    if args.fresh:
        if os.path.exists("training_checkpoint.json"):
            os.remove("training_checkpoint.json")
            print("--fresh: deleted training_checkpoint.json")
        checkpoint = None

    if checkpoint is not None:
        start_iteration = int(checkpoint["last_completed_iteration"]) + 1

    if args.start_iter is not None:
        start_iteration = args.start_iter
        print(f"[CLI] Override: start_iteration={start_iteration}")

    legacy_info = get_legacy_model_info() if not _no_legacy else None

    print_startup_banner(start_iteration, legacy_info, _no_legacy, _skip_mcts_until())

    # On fresh start: ensure iter0 has legacy self-play data
    if start_iteration == 0 and _skip_mcts_until() > 0 and not _no_legacy:
        iter0_dir = "./datasets/iter0/"
        legacy_dir = "./datasets/legacy_selfplay/"

        existing_data = _iter_shard_files(iter0_dir) if os.path.isdir(iter0_dir) else []
        if existing_data:
            print(f"Found {len(existing_data)} existing dataset files in {iter0_dir}; reusing")
        else:
            if os.path.isdir(iter0_dir):
                shutil.rmtree(iter0_dir)
                print("Cleared stale datasets/iter0/")

            if os.path.isdir(legacy_dir) and _iter_shard_files(legacy_dir):
                print("Copying legacy self-play games to iter0...")
                shutil.copytree(legacy_dir, iter0_dir)
                print(f"Copied {legacy_dir} -> {iter0_dir}\n")
            else:
                print("Auto-generating legacy self-play for iter0...")
                mp.set_start_method("spawn", force=True)
                if not run_legacy_generation():
                    print("ERROR: Legacy game generation failed. Aborting.")
                    sys.exit(1)
                if os.path.isdir(legacy_dir) and _iter_shard_files(legacy_dir):
                    shutil.copytree(legacy_dir, iter0_dir)
                    print(f"Copied {legacy_dir} -> {iter0_dir}\n")
                else:
                    print("ERROR: Legacy generation completed but no files found. Aborting.")
                    sys.exit(1)

    try:
        _RUN_BASE_ITER = start_iteration
        if args.preflight_only:
            sys.exit(_run_preflight(start_iteration, expected_epochs=args.preflight_epochs))
        _t_start = time.time()
        for iteration in range(start_iteration, _num_iterations()):
            max_runtime_minutes = _resolved()["cfg"].runtime.max_runtime_minutes
            if max_runtime_minutes and (time.time() - _t_start) >= max_runtime_minutes * 60.0:
                print(
                    f"\n[SESSION] runtime budget ({max_runtime_minutes:.1f} min) reached; "
                    f"stopping after iteration {iteration - 1}"
                )
                break
            if os.path.exists(_FALLBACK_LOG):
                os.remove(_FALLBACK_LOG)
            _log_print(f"\n{'=' * 70}", level=0)
            _log_print(f"ITERATION {iteration + 1}/{_num_iterations()} (index {iteration})", level=0)
            _log_print(f"{'=' * 70}\n", level=0)

            try:
                _apply_iteration_phase_config(iteration)
                _t_iter = time.time()
                _t_mcts = time.time()

                if iteration < _skip_mcts_until():
                    print(f"Skipping self-play MCTS (iteration {iteration} < _skip_mcts_until()={_skip_mcts_until()})")
                else:
                    run_MCTS(iteration, override_games=_MCTS_GAMES_OVERRIDE)
                _t_mcts_done = time.time()
                if not _NO_TRAIN:
                    _t_train = time.time()
                    promo, train_metrics = run_net_training(iteration)
                    _t_train_done = time.time()
                    print(f"[TIME] iter{iteration}: mcts={_t_train - _t_mcts:.0f}s train={time.time() - _t_train:.0f}s")
                    # Search-quality bench against the frozen suite (every new
                    # candidate checkpoint) — the current best continuous
                    # progress signal (terminal W/D/L is saturated).
                    _t_bench = time.time()
                    _run_search_quality_bench(checkpoint_path(iteration + 1), iteration)
                    _run_book_validation(checkpoint_path(iteration + 1), iteration)
                    _t_bench_done = time.time()
                    # Eval-cost soft guard: the gate should not eat more than
                    # ~20% of the generation wall; warn (never abort) so a
                    # too-expensive SPRT is caught before it dominates a run.
                    mcts_wall = _t_train - _t_mcts
                    eval_wall = promo.get("evaluation_wall_s") if promo else None
                    if eval_wall and mcts_wall > 0 and eval_wall > 0.2 * mcts_wall:
                        print(
                            f"[EVAL-COST] warning: gate took {eval_wall:.0f}s = "
                            f"{100.0 * eval_wall / mcts_wall:.0f}% of the generation wall "
                            f"({mcts_wall:.0f}s) — exceeds the 20% soft guard"
                        )
                    bench = None
                    if _bench_cfg().enabled:
                        print(
                            f"[BENCH] candidate iter{iteration + 1} vs baseline iter{iteration} ({_bench_cfg().games} games, {_bench_cfg().reads} reads)"
                        )
                        try:
                            bench = benchmark.run_matchup_subprocess(
                                {
                                    "a": checkpoint_path(iteration + 1),
                                    "b": checkpoint_path(iteration),
                                    "games": _bench_cfg().games,
                                    "reads": _bench_cfg().reads,
                                    "max_fullmoves": _bench_cfg().max_fullmoves,
                                }
                            )
                            print(
                                f"[BENCH] iter{iteration + 1} vs iter{iteration}: "
                                f"score={bench['score_rate']:.3f} ({bench['a_wins']}/{bench['draws']}/{bench['b_wins']})"
                            )
                            if bench["score_rate"] < _bench_cfg().carry_forward_floor:
                                print(
                                    f"[BENCH] iter{iteration + 1} rejected "
                                    f"(score {bench['score_rate']:.3f} < {_bench_cfg().carry_forward_floor}); "
                                    f"carrying forward iter{iteration} baseline"
                                )
                                shutil.copy2(checkpoint_path(iteration), checkpoint_output_path(iteration + 1))
                                bench["carried_forward"] = True
                        except Exception as exc:
                            print(f"[BENCH] failed: {exc}")
                            bench = None
                else:
                    promo, train_metrics = None, {}
                    bench = None
                metrics_row = {}
                _t_metrics_start = time.time()
                if _metrics_cfg().enabled and not _NO_TRAIN:
                    try:
                        if promo and promo.get("baseline_updated"):
                            update_anchors_on_promotion(iteration, checkpoint_path(iteration + 1))
                        metrics_row = run_iteration_metrics(iteration, checkpoint_path(iteration + 1), cfg)
                        print(f"[METRICS] {metrics_row}")
                    except Exception as exc:
                        print(f"[METRICS] failed: {exc}")
                _t_metrics_done = time.time()
                stop_reason = _poc_stop_reason(iteration, promo, train_metrics)
                _append_poc_metrics(iteration, promo, train_metrics, stop_reason, bench, metrics_row)
                if stop_reason is not None:
                    print(f"\n[POC] Stop condition hit: {stop_reason}")
                    save_checkpoint(iteration, status=stop_reason)
                    break
                _t_checkpoint = time.time()
                save_checkpoint(iteration, status="completed")
                _t_checkpoint_done = time.time()
                _record_perf_iteration(
                    iteration,
                    t_iter_start=_t_iter,
                    t_mcts_done=_t_mcts_done,
                    t_train_start=_t_train if not _NO_TRAIN else None,
                    t_train_done=_t_train_done if not _NO_TRAIN else None,
                    t_bench_start=_t_bench if not _NO_TRAIN else None,
                    t_bench_done=_t_bench_done if not _NO_TRAIN else None,
                    t_metrics_start=_t_metrics_start,
                    t_metrics_done=_t_metrics_done,
                    t_checkpoint_start=_t_checkpoint,
                    t_checkpoint_done=_t_checkpoint_done,
                    promo=promo,
                    train_metrics=train_metrics,
                )

            except KeyboardInterrupt:
                print(f"\nInterrupted during iteration {iteration}")
                save_checkpoint(iteration - 1, status="interrupted")
                print("Progress saved. Resume later with: python pipeline.py")
                sys.exit(0)
            except Exception as e:
                print(f"\n{'=' * 60}")
                print(f"  PIPELINE CRASH at iteration {iteration if 'iteration' in dir() else '?'}")
                print(f"  Error: {type(e).__name__}: {e}")
                print(f"{'=' * 60}")
                traceback.print_exc()
                _gc_module.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"Error during iteration {iteration}: {e}")
                save_checkpoint(iteration - 1, status="error")
                raise

        print(f"\n{'=' * 70}")
        print("Training completed")
        print(f"{'=' * 70}\n")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        save_checkpoint(start_iteration - 1, status="interrupted")
        print("Progress saved. Resume later with: python pipeline.py")
        sys.exit(0)
