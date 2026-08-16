#!/usr/bin/env python

import argparse
import gc as _gc_module
import json
import os
import random
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import torch
import torch.multiprocessing as mp

import benchmark
import beta_chess
import beta_chess._legacy as _bc
from beta_chess import (
    ChessNet,
    _iter_shard_files,
    _load_training_shard,
    compile_model,
    create_beta_net,
    get_device,
    load_model_checkpoint,
    save_model_checkpoint,
    train,
)
from evaluation import (
    append_promotion_log,
    evaluate_candidate_checkpoints,
    evaluate_candidate_sprt_checkpoints,
)
from MCTS import MCTS_self_play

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


NUM_PROCESSES_MCTS = 4
NUM_ITERATIONS = 20
MAX_CURRENT_ITERATION_POSITIONS = 100000
SKIP_MCTS_UNTIL = 0
EVALUATION_ENABLED = False
EVALUATION_NUM_GAMES = 20
EVALUATION_NUM_READS = 128
EVALUATION_MAX_FULLMOVES = 120
PROMOTION_SCORE = 0.55
PROMOTION_LOG = "promotion_history.jsonl"
SPRT_ENABLED = False
SPRT_MIN_GAMES = 50
SPRT_ALPHA = 0.05
SPRT_BETA = 0.05
SPRT_ELO1 = 15

_compile_model = False
_compile_mode = "reduce-overhead"

_settings_loaded = False

_FORCE_NUM_WORKERS = None
_NO_TRAIN = False

ENDGAME_VALIDATION_ENABLED = False
SOLVED_VAL_DIR = "datasets/solved_val"
ENDGAME_REGRESSION_THRESHOLD = 0.05
ENDGAME_VAL_SAMPLE_SIZE = 10000
STOP_AFTER_CONSECUTIVE_REJECTIONS = 0
ENDGAME_STOP_REGRESSION_PCT = 0.05
ENDGAME_FLOOR = 0.0
ENDGAME_FLOOR_FROM_ITER = 2
BENCHMARK_ENABLED = False
BENCHMARK_GAMES = 60
BENCHMARK_READS = 50
BENCHMARK_MAX_FULLMOVES = 120
BENCH_CARRY_FLOOR = 0.45
_POC_REJECTIONS = 0
_POC_BEST_ENDGAME = None


def load_settings():
    global NUM_PROCESSES_MCTS, NUM_ITERATIONS, MAX_CURRENT_ITERATION_POSITIONS
    global SKIP_MCTS_UNTIL
    global EVALUATION_ENABLED, EVALUATION_NUM_GAMES, EVALUATION_NUM_READS
    global EVALUATION_MAX_FULLMOVES, PROMOTION_SCORE, PROMOTION_LOG
    global SPRT_ENABLED, SPRT_MIN_GAMES, SPRT_ALPHA, SPRT_BETA, SPRT_ELO1
    global ENDGAME_VALIDATION_ENABLED, SOLVED_VAL_DIR, ENDGAME_REGRESSION_THRESHOLD, ENDGAME_VAL_SAMPLE_SIZE
    global STOP_AFTER_CONSECUTIVE_REJECTIONS, ENDGAME_STOP_REGRESSION_PCT, ENDGAME_FLOOR, ENDGAME_FLOOR_FROM_ITER
    global BENCHMARK_ENABLED, BENCHMARK_GAMES, BENCHMARK_READS, BENCHMARK_MAX_FULLMOVES
    global BENCH_CARRY_FLOOR
    global _settings_loaded

    if _settings_loaded:
        return
    _settings_loaded = True

    from config import load_config

    cfg = load_config()
    g = cfg.general
    e = cfg.evaluation
    b = cfg.benchmark

    NUM_PROCESSES_MCTS = int(g.num_processes)
    NUM_ITERATIONS = int(g.num_iterations)
    SKIP_MCTS_UNTIL = int(g.skip_mcts_until_iter)
    MAX_CURRENT_ITERATION_POSITIONS = int(cfg.training.max_current_iteration_positions)
    BENCHMARK_ENABLED = bool(b.enabled)
    BENCHMARK_GAMES = int(b.games)
    BENCHMARK_READS = int(b.reads)
    BENCHMARK_MAX_FULLMOVES = int(b.max_fullmoves)
    BENCH_CARRY_FLOOR = float(b.carry_forward_floor)
    EVALUATION_ENABLED = bool(e.enabled)
    EVALUATION_NUM_GAMES = int(e.num_games)
    EVALUATION_NUM_READS = int(e.num_reads)
    EVALUATION_MAX_FULLMOVES = int(e.max_fullmoves)
    PROMOTION_SCORE = float(e.promotion_score)
    PROMOTION_LOG = str(e.promotion_log)
    SPRT_ENABLED = bool(e.use_sprt)
    SPRT_MIN_GAMES = int(e.sprt_min_games)
    SPRT_ALPHA = float(e.sprt_alpha)
    SPRT_BETA = float(e.sprt_beta)
    SPRT_ELO1 = int(e.sprt_elo1)
    ENDGAME_VALIDATION_ENABLED = bool(e.endgame_validation_enabled)
    SOLVED_VAL_DIR = str(e.solved_val_dir)
    ENDGAME_REGRESSION_THRESHOLD = float(e.endgame_regression_threshold)
    ENDGAME_VAL_SAMPLE_SIZE = int(e.endgame_val_sample_size)
    STOP_AFTER_CONSECUTIVE_REJECTIONS = int(e.stop_after_consecutive_rejections)
    ENDGAME_STOP_REGRESSION_PCT = float(e.endgame_stop_regression_pct)
    ENDGAME_FLOOR = float(e.endgame_floor)
    ENDGAME_FLOOR_FROM_ITER = int(e.endgame_floor_from_iter)

    print("Loaded pipeline settings")
    print(f"NUM_PROCESSES_MCTS: {NUM_PROCESSES_MCTS}")
    print(f"NUM_ITERATIONS: {NUM_ITERATIONS}")
    print(f"SKIP_MCTS_UNTIL: {SKIP_MCTS_UNTIL}")
    print(f"MAX_CURRENT_ITERATION_POSITIONS: {MAX_CURRENT_ITERATION_POSITIONS}")
    print(f"EVALUATION_ENABLED: {EVALUATION_ENABLED}")
    print(f"EVALUATION_NUM_GAMES: {EVALUATION_NUM_GAMES}")
    print(f"EVALUATION_NUM_READS: {EVALUATION_NUM_READS}")
    print(f"EVALUATION_MAX_FULLMOVES: {EVALUATION_MAX_FULLMOVES}")
    print(f"PROMOTION_SCORE: {PROMOTION_SCORE}")
    print(f"SPRT_ENABLED: {SPRT_ENABLED}")
    if SPRT_ENABLED:
        print(f"SPRT: min_games={SPRT_MIN_GAMES} alpha={SPRT_ALPHA} beta={SPRT_BETA} elo1={SPRT_ELO1}")
    if ENDGAME_VALIDATION_ENABLED:
        print(
            f"Endgame validation: enabled, dir={SOLVED_VAL_DIR}, sample={ENDGAME_VAL_SAMPLE_SIZE}, regression_threshold={ENDGAME_REGRESSION_THRESHOLD}"
        )


DEVICE = get_device()


def checkpoint_path(iteration):
    return os.path.join("./model_data/", f"{beta_chess.CHECKPOINT_PREFIX}_iter{iteration}.pth.tar")


def save_checkpoint(iteration, status="paused"):
    checkpoint = {
        "last_completed_iteration": iteration,
        "status": status,
        "timestamp": time.time(),
        "device": str(DEVICE),
    }
    with open("training_checkpoint.json", "w") as f:
        json.dump(checkpoint, f, indent=4)
    print(f"\nCheckpoint saved: completed up to iteration {iteration}")


def load_checkpoint():
    if os.path.exists("training_checkpoint.json"):
        with open("training_checkpoint.json") as f:
            checkpoint = json.load(f)
        if int(checkpoint.get("last_completed_iteration", -1)) < 0:
            return None
        return checkpoint
    return None


def ensure_checkpoint(iteration):
    path = checkpoint_path(iteration)
    net = ChessNet()

    if os.path.exists(path) and load_model_checkpoint(net, path, strict=True):
        return path

    if iteration == 0:
        print("Creating a fresh initial checkpoint for the current architecture")
        create_beta_net(iteration=0)
        return path

    raise RuntimeError(
        f"Checkpoint {path} is missing or incompatible. Restart from iteration 0 "
        "or provide a compatible model checkpoint."
    )


def run_MCTS(iteration, override_games=None):
    mp.set_start_method("spawn", force=True)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    current_net_filename = ensure_checkpoint(iteration)
    net = ChessNet()

    if override_games is not None:
        mcts_per_worker = max(1, override_games // NUM_PROCESSES_MCTS)
        print(f"MCTS game override: {override_games} total -> {mcts_per_worker} per worker")
    else:
        mcts_per_worker = None

    print("#############################")
    print(f"# MCTS using {DEVICE} #")
    print("#############################")

    net.to(DEVICE)
    if not load_model_checkpoint(net, current_net_filename, strict=True):
        raise RuntimeError(f"Could not load {current_net_filename}")
    net.share_memory()
    net.eval()
    if _compile_model:
        net = compile_model(net, _compile_mode)

    data_dir = f"./datasets/iter{iteration}/"
    os.makedirs(data_dir, exist_ok=True)

    sentinel_files = [os.path.join(data_dir, f"_mcts_worker_{cpu}_done") for cpu in range(NUM_PROCESSES_MCTS)]
    if all(os.path.exists(sf) for sf in sentinel_files):
        npz_files = _iter_shard_files(data_dir)
        if len(npz_files) >= NUM_PROCESSES_MCTS:
            _log_print(
                f"All {NUM_PROCESSES_MCTS} MCTS workers already completed for iteration {iteration}; "
                f"reusing {len(npz_files)} existing dataset files",
                level=0,
            )
            return
        else:
            print(f"Sentinels found but only {len(npz_files)} npz files; regenerating")

    processes = []
    for worker_id in range(NUM_PROCESSES_MCTS):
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
                kwargs={"num_games": mcts_per_worker, "resume_from": resume_from},
            )
        else:
            process = mp.Process(
                target=MCTS_self_play,
                args=(net, worker_id, iteration),
                kwargs={"resume_from": resume_from},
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
            beta_chess.SOURCE_WEIGHTS[src] = vals
            cfg.data._phase_source_weights[src] = (float(vals[0]), float(vals[1]), float(vals[2]))
        phase_range = f"{config.get('phase_start', '?')}-{config.get('phase_end', '?')}"
        print(
            f"[Phase {phase_range}] Source weights: { {k: v for k, v in beta_chess.SOURCE_WEIGHTS.items() if k in ('selfplay', 'lichess')} }"
        )
    bq = config.get("batch_quotas")
    if bq:
        _bc.SOURCE_BATCH_QUOTAS = bq
        cfg.data._phase_batch_quotas = bq
        print(f"[Phase {phase_range}] Batch quotas: {bq}")
    ls = config.get("lichess_shards")
    if ls is not None:
        _bc.MAX_LICHESS_SHARDS_PER_ITER = int(ls)
        cfg.data._phase_lichess_shards = int(ls)
        print(f"[Phase {phase_range}] Lichess shards/iter: {ls}")


def ensure_solved_val_data():
    if not ENDGAME_VALIDATION_ENABLED:
        return
    shards = _iter_shard_files(SOLVED_VAL_DIR)
    if shards:
        print(f"Found {len(shards)} existing solved validation shards in {SOLVED_VAL_DIR}")
        return
    print(f"No solved validation data found in {SOLVED_VAL_DIR}; auto-generating...")
    _log_fallback(
        "warn",
        "No solved validation data found — generate manually with: python -c \"import sys; sys.path.insert(0,'_project_support/extensions/data'); from game_generation import generate_all_val_data; generate_all_val_data('"
        + SOLVED_VAL_DIR
        + "')\"",
    )
    print("Endgame validation will be skipped. Generate manually with the command above.")


def _sample_rows_from_solved_npz(shard_path, num_samples):
    """Memory-efficient: sample rows from a solved npz shard without loading all rows into memory."""
    import random as _random

    with np.load(shard_path, allow_pickle=True, encoding="latin1") as shard:
        if "rows" in shard:
            raw_rows = beta_chess._apply_fallback_source(shard["rows"].tolist(), "solved")
            rows = beta_chess._coerce_dataset_rows(raw_rows)
            n = min(num_samples, len(rows))
            return _random.sample(rows, n)

        if "states" not in shard:
            return []

        states = shard["states"]
        num_total = states.shape[0] if states.ndim >= 2 else states.shape[0] // (8 * 8 * 16)

        if "policies" in shard:
            policies_arr = shard["policies"]
        elif "moves" in shard:
            policies_arr = shard["moves"]
        elif "move_indices" in shard:
            policies_arr = shard["move_indices"]
        else:
            return []

        values = shard["values"] if "values" in shard else np.zeros(num_total)
        q_values = shard.get("q_values", None)

        n_sample = min(num_samples, num_total)
        indices = _random.sample(range(num_total), n_sample)
        spw, svw, _ = beta_chess._source_weights("solved")

        rows = []
        for idx in indices:
            if states.ndim == 1:
                start = idx * 8 * 8 * 16
                state = states[start : start + 8 * 8 * 16].reshape(8, 8, 16).astype(np.float32)
            else:
                state = np.asarray(states[idx], dtype=np.float32)

            policy = beta_chess._coerce_policy(policies_arr[idx])
            val = float(values[idx])
            q_v = float(q_values[idx]) if q_values is not None else val
            rows.append(
                [
                    state,
                    policy.astype(np.float32),
                    val,
                    q_v,
                    float(spw),
                    float(svw),
                    "solved",
                    float("nan"),
                ]
            )
        return rows


def evaluate_endgame_accuracy(model_path, solved_val_dir, sample_size):
    import random as _random

    shards = _iter_shard_files(solved_val_dir)
    if not shards:
        print(f"No solved validation shards found in {solved_val_dir}; skipping endgame check")
        return None, 0

    net = ChessNet()
    net.to(DEVICE)
    if not load_model_checkpoint(net, model_path, strict=True):
        raise RuntimeError(f"Could not load {model_path}")
    net.eval()

    # Only load a few shards to avoid OOM (each shard contains ~20K positions)
    # We need at most `sample_size` positions (default 10K); 2-3 shards is plenty
    num_shards_to_load = min(len(shards), max(2, sample_size // 20000 + 2))
    selected_shards = _random.sample(shards, num_shards_to_load)

    sampled_rows = []
    for shard in selected_shards:
        if len(sampled_rows) >= sample_size:
            break
        try:
            remaining = sample_size - len(sampled_rows)
            shard_rows = _sample_rows_from_solved_npz(shard, remaining)
            sampled_rows.extend(shard_rows)
        except Exception as e:
            print(f"Error loading solved shard {shard}: {e}")

    if len(sampled_rows) == 0:
        return None, 0

    _random.shuffle(sampled_rows)

    correct = 0
    with torch.no_grad():
        for i in range(0, len(sampled_rows), 256):
            batch = sampled_rows[i : i + 256]
            states_np = np.stack([np.asarray(row[0], dtype=np.float32) for row in batch])
            states = torch.from_numpy(states_np).permute(0, 3, 1, 2).to(DEVICE)
            values_true = np.array([float(row[2]) for row in batch])

            _, value_out, _ = net(states)
            pred_classes = torch.argmax(value_out, dim=1).cpu().numpy()
            true_classes = _wdl_true_classes(values_true)
            correct += (pred_classes == true_classes).sum()

    accuracy = correct / len(sampled_rows)
    return accuracy, len(sampled_rows)


def _wdl_true_classes(values):
    # Class encoding matches the value head: 0=win, 1=draw, 2=loss.
    return np.where(values > 0.5, 0, np.where(values < -0.5, 2, 1))


def run_net_training(iteration, cfg=None):
    if cfg is None:
        from config import load_config

        cfg = load_config()

    t = cfg.training

    _gc_module.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    net_to_train = checkpoint_path(iteration)
    save_as = checkpoint_path(iteration + 1)

    data_path = f"./datasets/iter{iteration}/"
    if not os.path.exists(data_path):
        print(f"MCTS skipped for iteration {iteration} -- no self-play data, relying on external data")

    datasets = []
    t_load = time.time()
    shard_files = _iter_shard_files(data_path)
    for path in shard_files:
        try:
            shard_rows = _load_training_shard(path, "selfplay")
            datasets.extend(shard_rows)
            if t.max_current_iteration_positions > 0 and len(datasets) > t.max_current_iteration_positions:
                datasets = random.sample(datasets, t.max_current_iteration_positions)
        except Exception as e:
            print(f"Error loading {path}: {e}")

    load_sec = time.time() - t_load
    print(f"Loaded {len(datasets)} positions in {load_sec:.2f}s ({len(datasets) / max(1e-6, load_sec):.0f} pos/s)")

    if len(datasets) == 0:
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

    print(f"Training iteration {iteration} completed, saved to {save_as}")

    _gc_module.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    promo = apply_promotion_gate(iteration, net_to_train, save_as)
    return promo, train_metrics


def apply_promotion_gate(iteration, baseline_path, candidate_path):
    if not EVALUATION_ENABLED:
        print("Promotion gate disabled; accepting trained candidate")
        return None

    effective_promotion = PROMOTION_SCORE

    if ENDGAME_VALIDATION_ENABLED:
        print("#############################")
        print("# Endgame validation gate   #")
        print("#############################")
        ensure_solved_val_data()
        cand_acc, n = evaluate_endgame_accuracy(candidate_path, SOLVED_VAL_DIR, ENDGAME_VAL_SAMPLE_SIZE)
        base_acc, _ = evaluate_endgame_accuracy(baseline_path, SOLVED_VAL_DIR, ENDGAME_VAL_SAMPLE_SIZE)

        if cand_acc is not None and base_acc is not None and n > 0:
            delta = cand_acc - base_acc
            print(
                f"Endgame WDL accuracy: candidate={cand_acc:.3f}, baseline={base_acc:.3f}, delta={delta:+.3f} ({n} positions)"
            )

            if delta < -ENDGAME_REGRESSION_THRESHOLD:
                print(
                    f"Endgame regression {delta:+.3f} exceeds threshold {-ENDGAME_REGRESSION_THRESHOLD}; REJECTING candidate"
                )
                shutil.copy2(baseline_path, candidate_path)
                results = {
                    "iteration": iteration,
                    "promoted": False,
                    "rejection_reason": "endgame_regression",
                    "candidate_accuracy": float(cand_acc),
                    "baseline_accuracy": float(base_acc),
                    "endgame_delta": float(delta),
                }
                append_promotion_log(PROMOTION_LOG, results)
                return results
            elif delta < 0:
                effective_promotion = PROMOTION_SCORE + 0.03
                print(
                    f"Minor endgame regression {delta:+.3f}; raising promotion bar {PROMOTION_SCORE:.2f} -> {effective_promotion:.2f}"
                )
            else:
                print(
                    f"Endgame accuracy stable or improved (delta={delta:+.3f}); normal promotion bar ({effective_promotion:.2f})"
                )
        else:
            print("No solved validation data; skipping endgame check")

    print("#############################")
    print("# Candidate evaluation gate #")
    print("#############################")
    print(f"Baseline: {baseline_path}")
    print(f"Candidate: {candidate_path}")
    if effective_promotion != PROMOTION_SCORE:
        print(f"Promotion score raised: {PROMOTION_SCORE:.2f} -> {effective_promotion:.2f} (endgame regression)")

    pgn_dir = "eval_pgns" if EVALUATION_ENABLED else None

    if SPRT_ENABLED:
        if SPRT_MIN_GAMES <= 0:
            print("SPRT enabled but min_games <= 0; accepting trained candidate")
            return {"promoted": True, "games": 0, "candidate_score_rate": 1.0}
        results = evaluate_candidate_sprt_checkpoints(
            candidate_path,
            baseline_path,
            min_games=SPRT_MIN_GAMES,
            max_games=EVALUATION_NUM_GAMES,
            num_reads=EVALUATION_NUM_READS,
            max_fullmoves=EVALUATION_MAX_FULLMOVES,
            alpha=SPRT_ALPHA,
            beta=SPRT_BETA,
            elo1=SPRT_ELO1,
            promotion_score=effective_promotion,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )
    else:
        if EVALUATION_NUM_GAMES <= 0:
            print("Promotion gate enabled but num_games <= 0; accepting trained candidate")
            return {"promoted": True, "games": 0, "candidate_score_rate": 1.0}
        results = evaluate_candidate_checkpoints(
            candidate_path,
            baseline_path,
            num_games=EVALUATION_NUM_GAMES,
            num_reads=EVALUATION_NUM_READS,
            max_fullmoves=EVALUATION_MAX_FULLMOVES,
            promotion_score=effective_promotion,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )

    results["iteration"] = iteration
    if ENDGAME_VALIDATION_ENABLED and cand_acc is not None:
        results["endgame_candidate_accuracy"] = round(float(cand_acc), 4)
        results["endgame_baseline_accuracy"] = round(float(base_acc), 4)
        results["endgame_delta"] = round(float(delta), 4)
    append_promotion_log(PROMOTION_LOG, results)

    print(
        f"Candidate score: {results['candidate_score_rate']:.3f} ({results['candidate_score']:.1f}/{results['games']})"
    )
    print(
        f"W/D/L from candidate perspective: {results['candidate_wins']}/{results['draws']}/{results['baseline_wins']}"
    )
    if SPRT_ENABLED:
        print(f"SPRT stop reason: {results.get('sprt_stop_reason', 'N/A')}")

    if results["promoted"]:
        print("Candidate promoted")
        return results

    print("Candidate rejected; carrying forward baseline checkpoint")
    shutil.copy2(baseline_path, candidate_path)
    return results


def _poc_stop_reason(iteration, promo, train_metrics):
    if train_metrics.get("nan"):
        return "stopped_nan"
    if train_metrics.get("overfit"):
        return "stopped_overfit_train"
    if promo is None:
        return None

    global _POC_REJECTIONS, _POC_BEST_ENDGAME
    if promo.get("promoted"):
        _POC_REJECTIONS = 0
    else:
        _POC_REJECTIONS += 1
    if STOP_AFTER_CONSECUTIVE_REJECTIONS > 0 and _POC_REJECTIONS >= STOP_AFTER_CONSECUTIVE_REJECTIONS:
        return "stopped_gate_fail"

    acc = promo.get("endgame_candidate_accuracy")
    if acc is None:
        return None
    if ENDGAME_FLOOR > 0.0 and iteration >= ENDGAME_FLOOR_FROM_ITER and acc < ENDGAME_FLOOR:
        return "stopped_no_learn"
    if _POC_BEST_ENDGAME is not None and acc < _POC_BEST_ENDGAME - ENDGAME_STOP_REGRESSION_PCT:
        return "stopped_overfit_endgame"
    _POC_BEST_ENDGAME = acc if _POC_BEST_ENDGAME is None else max(_POC_BEST_ENDGAME, acc)
    return None


def _append_poc_metrics(iteration, promo, train_metrics, stop_reason, bench=None):
    row = {"iteration": iteration}
    for key in ("final_train_loss", "best_val_loss", "epochs", "overfit", "nan"):
        row[key] = train_metrics.get(key)
    if promo:
        row["promoted"] = promo.get("promoted")
        row["candidate_score_rate"] = promo.get("candidate_score_rate")
        row["games"] = promo.get("games", 0)
        row["endgame_candidate_accuracy"] = promo.get("endgame_candidate_accuracy")
        row["endgame_baseline_accuracy"] = promo.get("endgame_baseline_accuracy")
    if bench:
        row["bench_score"] = bench.get("score_rate")
        row["bench_games"] = bench.get("games")
        row["bench_opponent"] = bench.get("b")
        row["bench_carried"] = bench.get("carried_forward", False)
    row["consecutive_rejections"] = _POC_REJECTIONS
    row["stop_reason"] = stop_reason
    with open("poc_metrics.jsonl", "a", encoding="utf-8") as out:
        out.write(json.dumps(row, sort_keys=True) + "\n")


def _handle_interrupt(signum, frame):
    raise KeyboardInterrupt


def _gpu_info():
    if not torch.cuda.is_available():
        return "cpu"
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return f"cuda ({vram:.1f}GB VRAM)"


def print_startup_banner(start_iteration, legacy_info, skip_legacy):
    from beta_chess import ChessNet as _CN

    _tmp = _CN()
    _params_m = sum(p.numel() for p in _tmp.parameters()) / 1e6
    del _tmp

    print()
    print("=" * 70)
    if start_iteration == 0:
        print("BetaChess Pipeline -- Fresh Start")
    else:
        print(f"BetaChess Pipeline -- Resuming from iteration {start_iteration}")
    print("=" * 70)

    print(
        f"  Current model:   {beta_chess.NUM_RESIDUAL_BLOCKS} blocks x {beta_chess.CONV_CHANNELS} channels"
        f"  |  ~{_params_m:.1f}M params"
        f"  |  batch {beta_chess.BATCH_SIZE}"
    )
    print(f"  Checkpoint dir:  model_data/{beta_chess.CHECKPOINT_PREFIX}_*")
    print(f"  Device:          {_gpu_info()}")

    if legacy_info and legacy_info.get("exists") and not skip_legacy:
        li = legacy_info
        print("\n  Legacy self-play model (iter0 only):")
        print(f"    Checkpoint:    {li['checkpoint_path']}")
        print(f"    Architecture:  {li['blocks']} blocks x {li['channels']} channels  |  ~{li['params']}")
        print(f"    Status:        {li['status']}")
    elif skip_legacy:
        print("\n  Legacy self-play:  SKIPPED (--no-legacy flag)")
    else:
        print(f"\n  Legacy self-play:  not configured (SKIP_MCTS_UNTIL={SKIP_MCTS_UNTIL}, no legacy needed)")

    if start_iteration == 0 and SKIP_MCTS_UNTIL > 0 and not skip_legacy:
        print("\n  Iteration 0 data plan:")
        print("    o 70% legacy self-play (generated by iter3 small model above)")
        print("    o 30% lichess human games (curriculum controlled)")
        print(f"    o MCTS self-play starts at iteration {SKIP_MCTS_UNTIL}")
    elif start_iteration == 0:
        print("\n  Iteration 0:  MCTS self-play + lichess (curriculum decay)")
    else:
        print(f"\n  Iteration {start_iteration} data plan:")
        print("    o MCTS self-play + lichess (curriculum controlled)")

    print("=" * 70)
    print()


def get_legacy_model_info(checkpoint_path=None):
    if checkpoint_path is None:
        from config import load_config

        cfg = load_config().legacy_generation
        checkpoint_path = cfg.checkpoint_path
    info = {
        "checkpoint_path": checkpoint_path,
        "exists": False,
        "blocks": "?",
        "channels": "?",
        "params": "?",
        "iterations": "?",
        "status": "not found",
    }
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return info
    info["exists"] = True
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        config = ckpt.get("model_config", {})
        sd = ckpt.get("model_state_dict", {})
        info["blocks"] = config.get("num_residual_blocks", "?")
        info["channels"] = config.get("conv_channels", "?")
        info["params"] = f"{sum(v.numel() for v in sd.values()) / 1e6:.1f}M"
        info["status"] = "loaded OK"
    except Exception as e:
        info["status"] = f"load error: {e}"
    return info


def run_legacy_generation(checkpoint_path=None, output_dir=None, num_iterations=1, num_workers=4):
    if checkpoint_path is None:
        from config import load_config

        cfg = load_config().legacy_generation
        checkpoint_path = cfg.checkpoint_path
        output_dir = cfg.output_dir
        num_iterations = int(cfg.num_iterations)
        num_workers = int(cfg.num_workers)
    if output_dir is None:
        output_dir = "./datasets/legacy_selfplay/"
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print(f"Legacy checkpoint not found: {checkpoint_path}")
        return False

    from MCTS import load_settings as mcts_ls

    mcts_ls()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    arch_config = ckpt.get("model_config", {})

    net = ChessNet(
        num_residual_blocks=int(arch_config.get("num_residual_blocks", 8)),
        conv_channels=int(arch_config.get("conv_channels", 128)),
        se_channels=int(arch_config.get("se_channels", 16)),
        policy_channels=int(arch_config.get("policy_channels", 32)),
        value_fc_size=int(arch_config.get("value_fc_size", 64)),
        moves_left_fc_size=int(arch_config.get("moves_left_fc_size", 64)),
    )
    net.to(get_device())
    ok = load_model_checkpoint(net, checkpoint_path, strict=True)
    if not ok:
        print(f"Failed to load legacy checkpoint: {checkpoint_path}")
        return False
    net.share_memory()
    net.eval()

    for iteration in range(num_iterations):
        print(f"Generating legacy self-play games for iteration {iteration} -> {output_dir} ...")
        processes = []
        for worker_id in range(num_workers):
            p = mp.Process(target=MCTS_self_play, args=(net, worker_id, iteration, output_dir))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
            if p.exitcode != 0:
                print(f"Legacy worker exited with code {p.exitcode}")
                return False
        print(f"Legacy iteration {iteration} complete")
    print(f"Legacy self-play complete. Games saved to {output_dir}")
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="BetaChess Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py                        Normal run
  python pipeline.py --dry-run              Audit only, no training
  python pipeline.py --num-workers 0        Force single-process DataLoader
  python pipeline.py --max-positions 50000  Limit training dataset size
  python pipeline.py --profile              Enable memory/GPU profiling
  python pipeline.py --no-symmetry          Disable symmetry augmentation
  python pipeline.py --no-mcts --no-eval    Train only, skip MCTS and evaluation
  python pipeline.py --resume               Resume from last checkpoint
  python pipeline.py --device cpu           Force CPU training
        """,
    )
    parser.add_argument(
        "--dry-run",
        "--audit",
        dest="dry_run",
        action="store_true",
        help="Run pre-flight audit and exit (no training)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers (default: auto-detect)",
    )
    parser.add_argument("--max-positions", type=int, default=None, help="Override MAX_TRAIN_POSITIONS cap")
    parser.add_argument("--profile", action="store_true", help="Enable detailed memory/GPU profiling")
    parser.add_argument("--skip-memory-check", action="store_true", help="Skip memory budget pre-check")
    parser.add_argument("--no-symmetry", action="store_true", help="Disable symmetry augmentation")
    parser.add_argument("--start-iter", type=int, default=None, help="Start from specific iteration")
    parser.add_argument("--end-iter", type=int, default=None, help="End at specific iteration (inclusive)")
    parser.add_argument("--no-mcts", action="store_true", help="Skip MCTS self-play entirely")
    parser.add_argument("--no-train", action="store_true", help="Skip training entirely")
    parser.add_argument("--no-eval", action="store_true", help="Skip evaluation/promotion gate")
    parser.add_argument("--resume", action="store_true", help="Resume from last training checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Force device (cpu, cuda, cuda:0)")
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

    if args.dry_run:
        print("[PIPELINE] --dry-run: audit module moved to _project_support/extensions/eval/")
        print("[PIPELINE] Run manually: python _project_support/extensions/eval/analysis_tools.py")
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_interrupt)
    signal.signal(signal.SIGTERM, _handle_interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_interrupt)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs("./datasets/", exist_ok=True)
    os.makedirs("./model_data/", exist_ok=True)

    load_settings()

    if args.num_workers is not None:
        _FORCE_NUM_WORKERS = args.num_workers
        _bc._FORCE_NUM_WORKERS = args.num_workers
        print(f"[CLI] Override: num_workers={args.num_workers}")

    if args.max_positions is not None:
        _bc.MAX_TRAIN_POSITIONS = args.max_positions
        _bc.MAX_TRAIN_POSITIONS_AUTO = False
        print(f"[CLI] Override: max_train_positions={args.max_positions}")

    if args.profile:
        _bc.PROFILE_RESOURCES = True
        print("[CLI] Profiling enabled")

    if args.no_symmetry:
        _bc.AUGMENT_SYMMETRY = False
        print("[CLI] Symmetry augmentation disabled")

    if args.start_iter is not None:
        start_iteration = args.start_iter
        print(f"[CLI] Override: start_iteration={start_iteration}")

    if args.end_iter is not None:
        NUM_ITERATIONS = args.end_iter
        print(f"[CLI] Override: NUM_ITERATIONS={NUM_ITERATIONS}")

    if args.no_mcts:
        SKIP_MCTS_UNTIL = NUM_ITERATIONS + 1
        print("[CLI] MCTS self-play disabled for all iterations")

    if args.no_train:
        _NO_TRAIN = True
        print("[CLI] Training disabled -- only MCTS will run")

    if args.no_eval:
        EVALUATION_ENABLED = False
        print("[CLI] Evaluation/promotion gate disabled")

    if args.device:
        import torch as _torch

        os.environ["FORCE_DEVICE"] = args.device
        if args.device == "cpu":
            _bc._DEVICE = _torch.device("cpu")
        else:
            _bc._DEVICE = _torch.device(args.device)
        print(f"[CLI] Override: device={args.device}")

    # Refresh cached device reference — may have changed via settings or CLI
    DEVICE = get_device()

    ensure_checkpoint(0)

    checkpoint = load_checkpoint()
    start_iteration = 0

    if args.fresh:
        if os.path.exists("training_checkpoint.json"):
            os.remove("training_checkpoint.json")
            print("--fresh: deleted training_checkpoint.json")
        checkpoint = None

    if checkpoint is not None:
        start_iteration = int(checkpoint["last_completed_iteration"]) + 1

    legacy_info = get_legacy_model_info() if not _no_legacy else None

    print_startup_banner(start_iteration, legacy_info, _no_legacy)

    # On fresh start: ensure iter0 has legacy self-play data
    if start_iteration == 0 and SKIP_MCTS_UNTIL > 0 and not _no_legacy:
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
        for iteration in range(start_iteration, NUM_ITERATIONS):
            if os.path.exists(_FALLBACK_LOG):
                os.remove(_FALLBACK_LOG)
            _log_print(f"\n{'=' * 70}", level=0)
            _log_print(f"ITERATION {iteration + 1}/{NUM_ITERATIONS} (index {iteration})", level=0)
            _log_print(f"{'=' * 70}\n", level=0)

            try:
                _apply_iteration_phase_config(iteration)

                if iteration < SKIP_MCTS_UNTIL:
                    print(f"Skipping self-play MCTS (iteration {iteration} < SKIP_MCTS_UNTIL={SKIP_MCTS_UNTIL})")
                else:
                    run_MCTS(iteration)
                if not _NO_TRAIN:
                    promo, train_metrics = run_net_training(iteration)
                    bench = None
                    if BENCHMARK_ENABLED:
                        print(
                            f"[BENCH] candidate iter{iteration + 1} vs baseline iter{iteration} ({BENCHMARK_GAMES} games, {BENCHMARK_READS} reads)"
                        )
                        try:
                            bench = benchmark.quick_benchmark(
                                checkpoint_path(iteration + 1),
                                checkpoint_path(iteration),
                                BENCHMARK_GAMES,
                                BENCHMARK_READS,
                                BENCHMARK_MAX_FULLMOVES,
                            )
                            print(
                                f"[BENCH] iter{iteration + 1} vs iter{iteration}: "
                                f"score={bench['score_rate']:.3f} ({bench['a_wins']}/{bench['draws']}/{bench['b_wins']})"
                            )
                            if bench["score_rate"] < BENCH_CARRY_FLOOR:
                                print(
                                    f"[BENCH] iter{iteration + 1} rejected "
                                    f"(score {bench['score_rate']:.3f} < {BENCH_CARRY_FLOOR}); "
                                    f"carrying forward iter{iteration} baseline"
                                )
                                shutil.copy2(checkpoint_path(iteration), checkpoint_path(iteration + 1))
                                bench["carried_forward"] = True
                        except Exception as exc:
                            print(f"[BENCH] failed: {exc}")
                            bench = None
                else:
                    promo, train_metrics = None, {}
                    bench = None
                stop_reason = _poc_stop_reason(iteration, promo, train_metrics)
                _append_poc_metrics(iteration, promo, train_metrics, stop_reason, bench)
                if stop_reason is not None:
                    print(f"\n[POC] Stop condition hit: {stop_reason}")
                    save_checkpoint(iteration, status=stop_reason)
                    break
                save_checkpoint(iteration, status="completed")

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
