#!/usr/bin/env python

import argparse
import json
import os
import random
import shutil
import signal
import sys
import time
import traceback
import gc as _gc_module

import numpy as np
import torch
import torch.multiprocessing as mp

from beta_chess import (
    CHECKPOINT_PREFIX,
    ChessNet,
    compile_model,
    create_beta_net,
    get_device,
    load_model_checkpoint,
    save_model_checkpoint,
    train,
    _iter_shard_files,
    _load_training_shard,
)
import beta_chess
from evaluation import (
    append_promotion_log,
    evaluate_candidate_checkpoints,
    evaluate_candidate_sprt_checkpoints,
)
from MCTS import MCTS_self_play
from generate_legacy_games import run_legacy_generation, get_legacy_model_info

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


def load_settings():
    global NUM_PROCESSES_MCTS, NUM_ITERATIONS, MAX_CURRENT_ITERATION_POSITIONS
    global SKIP_MCTS_UNTIL
    global EVALUATION_ENABLED, EVALUATION_NUM_GAMES, EVALUATION_NUM_READS
    global EVALUATION_MAX_FULLMOVES, PROMOTION_SCORE, PROMOTION_LOG
    global SPRT_ENABLED, SPRT_MIN_GAMES, SPRT_ALPHA, SPRT_BETA, SPRT_ELO1
    global _settings_loaded

    if _settings_loaded:
        return
    _settings_loaded = True
    with open("settings.json") as f:
        settings = json.load(f)
    NUM_PROCESSES_MCTS = int(settings["general"]["num_processes"])
    NUM_ITERATIONS = int(settings["general"]["num_iterations"])
    SKIP_MCTS_UNTIL = int(settings["general"].get("skip_mcts_until_iter", 0))
    MAX_CURRENT_ITERATION_POSITIONS = int(
        settings.get("training", {}).get(
            "max_current_iteration_positions", MAX_CURRENT_ITERATION_POSITIONS
        )
    )
    eval_settings = settings.get("evaluation", {})
    EVALUATION_ENABLED = bool(eval_settings.get("enabled", EVALUATION_ENABLED))
    EVALUATION_NUM_GAMES = int(eval_settings.get("num_games", EVALUATION_NUM_GAMES))
    EVALUATION_NUM_READS = int(eval_settings.get("num_reads", EVALUATION_NUM_READS))
    EVALUATION_MAX_FULLMOVES = int(
        eval_settings.get("max_fullmoves", EVALUATION_MAX_FULLMOVES)
    )
    PROMOTION_SCORE = float(eval_settings.get("promotion_score", PROMOTION_SCORE))
    PROMOTION_LOG = str(eval_settings.get("promotion_log", PROMOTION_LOG))
    SPRT_ENABLED = bool(eval_settings.get("use_sprt", SPRT_ENABLED))
    SPRT_MIN_GAMES = int(eval_settings.get("sprt_min_games", SPRT_MIN_GAMES))
    SPRT_ALPHA = float(eval_settings.get("sprt_alpha", SPRT_ALPHA))
    SPRT_BETA = float(eval_settings.get("sprt_beta", SPRT_BETA))
    SPRT_ELO1 = int(eval_settings.get("sprt_elo1", SPRT_ELO1))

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
        with open("training_checkpoint.json", "r") as f:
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


def run_MCTS(iteration):
    mp.set_start_method("spawn", force=True)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    current_net_filename = ensure_checkpoint(iteration)
    net = ChessNet()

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

    sentinel_files = [
        os.path.join(data_dir, f"_mcts_worker_{cpu}_done")
        for cpu in range(NUM_PROCESSES_MCTS)
    ]
    if all(os.path.exists(sf) for sf in sentinel_files):
        npz_files = _iter_shard_files(data_dir)
        if len(npz_files) >= NUM_PROCESSES_MCTS:
            print(f"All {NUM_PROCESSES_MCTS} MCTS workers already completed for iteration {iteration}; "
                  f"reusing {len(npz_files)} existing dataset files")
            return
        else:
            print(f"Sentinels found but only {len(npz_files)} npz files; regenerating")

    processes = []
    for worker_id in range(NUM_PROCESSES_MCTS):
        process = mp.Process(target=MCTS_self_play, args=(net, worker_id, iteration))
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


def run_net_training(iteration):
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
            if (
                MAX_CURRENT_ITERATION_POSITIONS > 0
                and len(datasets) > MAX_CURRENT_ITERATION_POSITIONS
            ):
                datasets = random.sample(datasets, MAX_CURRENT_ITERATION_POSITIONS)
        except Exception as e:
            print(f"Error loading {path}: {e}")

    load_sec = time.time() - t_load
    print(f"Loaded {len(datasets)} positions in {load_sec:.2f}s ({len(datasets)/max(1e-6,load_sec):.0f} pos/s)")

    if len(datasets) == 0:
        print(f"No self-play data found for iteration {iteration} -- relying on external data only")
    # Keep datasets as a list; train() handles conversion internally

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

    best_checkpoint = train(net, datasets, iteration)
    if best_checkpoint is None:
        save_model_checkpoint(net, save_as)
    elif os.path.abspath(best_checkpoint) != os.path.abspath(save_as):
        save_model_checkpoint(net, save_as)

    print(f"Training iteration {iteration} completed, saved to {save_as}")

    _gc_module.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    apply_promotion_gate(iteration, net_to_train, save_as)


def apply_promotion_gate(iteration, baseline_path, candidate_path):
    if not EVALUATION_ENABLED:
        print("Promotion gate disabled; accepting trained candidate")
        return True

    print("#############################")
    print("# Candidate evaluation gate #")
    print("#############################")
    print(f"Baseline: {baseline_path}")
    print(f"Candidate: {candidate_path}")

    pgn_dir = "eval_pgns" if EVALUATION_ENABLED else None

    if SPRT_ENABLED:
        if SPRT_MIN_GAMES <= 0:
            print("SPRT enabled but min_games <= 0; accepting trained candidate")
            return True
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
            promotion_score=PROMOTION_SCORE,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )
    else:
        if EVALUATION_NUM_GAMES <= 0:
            print("Promotion gate enabled but num_games <= 0; accepting trained candidate")
            return True
        results = evaluate_candidate_checkpoints(
            candidate_path,
            baseline_path,
            num_games=EVALUATION_NUM_GAMES,
            num_reads=EVALUATION_NUM_READS,
            max_fullmoves=EVALUATION_MAX_FULLMOVES,
            promotion_score=PROMOTION_SCORE,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )

    results["iteration"] = iteration
    append_promotion_log(PROMOTION_LOG, results)

    print(
        f"Candidate score: {results['candidate_score_rate']:.3f} "
        f"({results['candidate_score']:.1f}/{results['games']})"
    )
    print(
        f"W/D/L from candidate perspective: "
        f"{results['candidate_wins']}/{results['draws']}/{results['baseline_wins']}"
    )
    if SPRT_ENABLED:
        print(f"SPRT stop reason: {results.get('sprt_stop_reason', 'N/A')}")

    if results["promoted"]:
        print("Candidate promoted")
        return True

    print("Candidate rejected; carrying forward baseline checkpoint")
    shutil.copy2(baseline_path, candidate_path)
    return False


def _handle_interrupt(signum, frame):
    raise KeyboardInterrupt


def _gpu_info():
    if not torch.cuda.is_available():
        return "cpu"
    vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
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

    print(f"  Current model:   {beta_chess.NUM_RESIDUAL_BLOCKS} blocks x {beta_chess.CONV_CHANNELS} channels"
          f"  |  ~{_params_m:.1f}M params"
          f"  |  batch {beta_chess.BATCH_SIZE}")
    print(f"  Checkpoint dir:  model_data/{beta_chess.CHECKPOINT_PREFIX}_*")
    print(f"  Device:          {_gpu_info()}")

    if legacy_info and legacy_info.get("exists") and not skip_legacy:
        li = legacy_info
        print(f"\n  Legacy self-play model (iter0 only):")
        print(f"    Checkpoint:    {li['checkpoint_path']}")
        print(f"    Architecture:  {li['blocks']} blocks x {li['channels']} channels  |  ~{li['params']}")
        print(f"    Status:        {li['status']}")
    elif skip_legacy:
        print(f"\n  Legacy self-play:  SKIPPED (--no-legacy flag)")
    else:
        print(f"\n  Legacy self-play:  not configured (SKIP_MCTS_UNTIL={SKIP_MCTS_UNTIL}, no legacy needed)")

    if start_iteration == 0 and SKIP_MCTS_UNTIL > 0 and not skip_legacy:
        print(f"\n  Iteration 0 data plan:")
        print(f"    o 70% legacy self-play (generated by iter3 small model above)")
        print(f"    o 30% lichess human games (decaying -3%/iter, reaching 0% at iter10)")
        print(f"    o MCTS self-play starts at iteration {SKIP_MCTS_UNTIL}")
    elif start_iteration == 0:
        print(f"\n  Iteration 0:  MCTS self-play + lichess (curriculum decay)")

    print("=" * 70)
    print()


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
        """
    )
    parser.add_argument("--dry-run", "--audit", dest="dry_run", action="store_true",
                        help="Run pre-flight audit and exit (no training)")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Override DataLoader num_workers (default: auto-detect)")
    parser.add_argument("--max-positions", type=int, default=None,
                        help="Override MAX_TRAIN_POSITIONS cap")
    parser.add_argument("--profile", action="store_true",
                        help="Enable detailed memory/GPU profiling")
    parser.add_argument("--skip-memory-check", action="store_true",
                        help="Skip memory budget pre-check")
    parser.add_argument("--no-symmetry", action="store_true",
                        help="Disable symmetry augmentation")
    parser.add_argument("--start-iter", type=int, default=None,
                        help="Start from specific iteration")
    parser.add_argument("--end-iter", type=int, default=None,
                        help="End at specific iteration (inclusive)")
    parser.add_argument("--no-mcts", action="store_true",
                        help="Skip MCTS self-play entirely")
    parser.add_argument("--no-train", action="store_true",
                        help="Skip training entirely")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip evaluation/promotion gate")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last training checkpoint")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device (cpu, cuda, cuda:0)")
    parser.add_argument("--compile-model", action="store_true",
                        help="Apply torch.compile to the model for training and inference")
    parser.add_argument("--compile-mode", default="reduce-overhead",
                        choices=["default", "reduce-overhead", "max-autotune"],
                        help="torch.compile mode (default: reduce-overhead)")
    parser.add_argument("--fresh", action="store_true",
                        help="Delete any existing checkpoint and start training from iteration 0")
    parser.add_argument("--no-legacy", action="store_true",
                        help="Skip legacy self-play generation even on fresh start")
    args = parser.parse_args()
    _compile_model = args.compile_model
    _compile_mode = args.compile_mode
    _no_legacy = args.no_legacy

    if args.dry_run:
        print("[PIPELINE] --dry-run: running pre-flight audit only")
        try:
            from audit import run_audit
            exit_code = run_audit(full=False)
        except ImportError as e:
            print(f"[ERROR] Cannot import audit module: {e}")
            print("[ERROR] Ensure audit.py exists in the same directory")
            sys.exit(1)
        except Exception as e:
            print(f"[ERROR] Audit crashed: {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)
        sys.exit(exit_code)

    signal.signal(signal.SIGINT, _handle_interrupt)
    signal.signal(signal.SIGTERM, _handle_interrupt)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, _handle_interrupt)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs("./datasets/", exist_ok=True)
    os.makedirs("./model_data/", exist_ok=True)

    load_settings()

    if args.num_workers is not None:
        _FORCE_NUM_WORKERS = args.num_workers
        beta_chess._FORCE_NUM_WORKERS = args.num_workers
        print(f"[CLI] Override: num_workers={args.num_workers}")
    
    if args.max_positions is not None:
        beta_chess.MAX_TRAIN_POSITIONS = args.max_positions
        beta_chess.MAX_TRAIN_POSITIONS_AUTO = False
        print(f"[CLI] Override: max_train_positions={args.max_positions}")
    
    if args.profile:
        beta_chess.PROFILE_RESOURCES = True
        print("[CLI] Profiling enabled")
    
    if args.no_symmetry:
        beta_chess.AUGMENT_SYMMETRY = False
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
            beta_chess._DEVICE = _torch.device("cpu")
        else:
            beta_chess._DEVICE = _torch.device(args.device)
        print(f"[CLI] Override: device={args.device}")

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
            print(f"\n{'=' * 70}")
            print(f"ITERATION {iteration + 1}/{NUM_ITERATIONS} (index {iteration})")
            print(f"{'=' * 70}\n")

            try:
                if iteration < SKIP_MCTS_UNTIL:
                    print(f"Skipping self-play MCTS (iteration {iteration} < SKIP_MCTS_UNTIL={SKIP_MCTS_UNTIL})")
                else:
                    run_MCTS(iteration)
                if not _NO_TRAIN:
                    run_net_training(iteration)
                else:
                    print(f"Iteration {iteration}: Training skipped (--no-train)")
                save_checkpoint(iteration, status="completed")

            except KeyboardInterrupt:
                print(f"\nInterrupted during iteration {iteration}")
                save_checkpoint(iteration - 1, status="interrupted")
                print("Progress saved. Resume later with: python pipeline.py")
                sys.exit(0)
            except Exception as e:
                print(f"\n{'='*60}")
                print(f"  PIPELINE CRASH at iteration {iteration if 'iteration' in dir() else '?'}")
                print(f"  Error: {type(e).__name__}: {e}")
                print(f"{'='*60}")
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
