#!/usr/bin/env python

import argparse
import random
import time

import chess.variant
import numpy as np
import torch

import encoding
import MCTS
from beta_chess import CHECKPOINT_PREFIX, DEVICE, ChessNet, load_model_checkpoint


def maybe_set_torch_threads(num_threads):
    if num_threads is None or num_threads <= 0:
        return
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(max(1, min(num_threads, 4)))
    except RuntimeError:
        pass


def maybe_compile_model(net, enabled, mode):
    if not enabled:
        return net, False
    if not hasattr(torch, "compile"):
        print("torch.compile is unavailable in this PyTorch build")
        return net, False
    try:
        compiled = torch.compile(net, mode=mode)
    except Exception as exc:
        print(f"torch.compile failed during setup: {exc}")
        return net, False
    return compiled, True


def make_inference_batch(positions):
    encoded = [encoding.encode_board(board).transpose(2, 0, 1) for board in positions]
    return torch.from_numpy(np.asarray(encoded)).float().to(DEVICE)


def validate_compiled_model(compiled_net, batch):
    try:
        with torch.inference_mode():
            compiled_net(batch)
    except Exception as exc:
        print(f"compiled model failed during warmup; falling back to eager: {exc}")
        return False
    return True


def make_positions(count, max_random_plies, seed):
    rng = random.Random(seed)
    positions = []

    for _ in range(count):
        board = chess.variant.AntichessBoard()
        for _ in range(rng.randint(0, max_random_plies)):
            legal_moves = list(board.legal_moves)
            if not legal_moves or board.outcome(claim_draw=True) is not None:
                break
            board.push(rng.choice(legal_moves))
        positions.append(board)

    return positions


def benchmark_inference(net, batch, repeats, warmup_repeats):
    with torch.inference_mode():
        for _ in range(max(1, warmup_repeats)):
            net(batch)

    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(repeats):
            net(batch)
    elapsed = max(time.perf_counter() - start, 1e-9)

    total_positions = int(batch.shape[0]) * repeats
    return total_positions / elapsed, elapsed


def benchmark_onnx_inference(onnx_path, positions, repeats, warmup_repeats):
    import onnxruntime as ort

    try:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)

    encoded = [encoding.encode_board(board).transpose(2, 0, 1) for board in positions]
    batch_np = np.stack(encoded).astype(np.float32)

    for _ in range(max(1, warmup_repeats)):
        session.run(None, {"input": batch_np})

    start = time.perf_counter()
    for _ in range(repeats):
        session.run(None, {"input": batch_np})
    elapsed = max(time.perf_counter() - start, 1e-9)

    total_positions = len(positions) * repeats
    return total_positions / elapsed, elapsed


def benchmark_search(net, positions, reads, searches, profile_mcts=False):
    profiler = MCTS.MCTSProfiler() if profile_mcts else None
    start = time.perf_counter()
    for idx in range(searches):
        board = positions[idx % len(positions)]
        MCTS.UCT_search(
            board,
            reads,
            net,
            root=None,
            search_mode="eval",
            profiler=profiler,
        )
    elapsed = max(time.perf_counter() - start, 1e-9)

    total_reads = reads * searches
    return total_reads / elapsed, elapsed, profiler


def benchmark_selfplay(net, num_games, num_reads, max_moves):
    total_moves = 0
    start = time.perf_counter()

    for _game_idx in range(num_games):
        board = chess.variant.AntichessBoard()
        root = None
        while board.outcome(claim_draw=True) is None and board.fullmove_number <= max_moves:
            best_move, root = MCTS.UCT_search(
                board,
                num_reads,
                net,
                root=root,
                search_mode="eval",
            )
            decoded = encoding.decode_action(best_move, board)
            board.push(decoded)
            root = MCTS.update_root_node(root, best_move, board)
            total_moves += 1

    elapsed = max(time.perf_counter() - start, 1e-9)
    moves_per_sec = total_moves / elapsed
    games_per_hour = (num_games / elapsed) * 3600.0
    avg_moves = total_moves / max(1, num_games)
    return moves_per_sec, games_per_hour, avg_moves, total_moves, elapsed


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark BetaChess throughput.")
    parser.add_argument(
        "--checkpoint",
        default=f"model_data/{CHECKPOINT_PREFIX}_iter0.pth.tar",
        help="Model checkpoint to benchmark.",
    )
    parser.add_argument(
        "--positions",
        type=int,
        default=32,
        help="Number of random positions to encode for inference benchmarking.",
    )
    parser.add_argument(
        "--max-random-plies",
        type=int,
        default=24,
        help="Maximum random plies used when generating benchmark positions.",
    )
    parser.add_argument(
        "--inference-repeats",
        type=int,
        default=8,
        help="Number of repeated batched inference calls.",
    )
    parser.add_argument(
        "--warmup-repeats",
        type=int,
        default=2,
        help="Warmup inference repeats before timing.",
    )
    parser.add_argument(
        "--reads",
        type=int,
        default=16,
        help="MCTS reads per benchmark search.",
    )
    parser.add_argument(
        "--searches",
        type=int,
        default=4,
        help="Number of MCTS searches to benchmark.",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Set torch CPU thread count. 0 keeps the PyTorch default.",
    )
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Try torch.compile for benchmark/search inference.",
    )
    parser.add_argument(
        "--compile-mode",
        default="reduce-overhead",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile mode when --compile-model is used.",
    )
    parser.add_argument(
        "--profile-mcts",
        action="store_true",
        help="Print a per-phase MCTS timing breakdown.",
    )
    parser.add_argument(
        "--onnx",
        default=None,
        help="Path to ONNX model for inference (e.g. model_data/chessnet.onnx).",
    )
    parser.add_argument(
        "--benchmark-selfplay",
        action="store_true",
        help="Benchmark full self-play game throughput (moves/sec, games/hour).",
    )
    parser.add_argument(
        "--selfplay-games",
        type=int,
        default=4,
        help="Number of full self-play games to simulate.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    maybe_set_torch_threads(args.threads)
    MCTS.load_settings()

    net = ChessNet().to(DEVICE)
    if not load_model_checkpoint(net, args.checkpoint, strict=True):
        raise RuntimeError(f"Could not load checkpoint {args.checkpoint}")
    net.eval()

    positions = make_positions(args.positions, args.max_random_plies, args.seed)
    inference_batch = make_inference_batch(positions)

    compiled = False
    if args.compile_model:
        compiled_net, compile_ready = maybe_compile_model(net, args.compile_model, args.compile_mode)
        if compile_ready and validate_compiled_model(compiled_net, inference_batch):
            net = compiled_net
            compiled = True

    inference_rate, inference_seconds = benchmark_inference(
        net, inference_batch, args.inference_repeats, args.warmup_repeats
    )
    if args.onnx:
        onnx_rate, onnx_seconds = benchmark_onnx_inference(
            args.onnx, positions, args.inference_repeats, args.warmup_repeats
        )
    search_rate, search_seconds, profiler = benchmark_search(
        net, positions, args.reads, args.searches, profile_mcts=args.profile_mcts
    )
    if args.benchmark_selfplay:
        (
            selfplay_moves_sec,
            selfplay_games_hour,
            selfplay_avg_moves,
            selfplay_total_moves,
            selfplay_seconds,
        ) = benchmark_selfplay(net, args.selfplay_games, args.reads, MCTS.GAME_MOVE_LIMIT)

    print("Benchmark results")
    print(f"device: {DEVICE}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"torch_threads: {torch.get_num_threads()}")
    try:
        import psutil

        p = psutil.Process()
        print(f"rss_mb: {p.memory_info().rss / (1024 * 1024):.1f}")
        print(f"cpu_count_logical: {psutil.cpu_count(logical=True)}")
        print(f"cpu_count_physical: {psutil.cpu_count(logical=False)}")
        if torch.cuda.is_available():
            print(f"gpu_allocated_mb: {torch.cuda.memory_allocated() / (1024 * 1024):.1f}")
            print(f"gpu_reserved_mb: {torch.cuda.memory_reserved() / (1024 * 1024):.1f}")
    except ImportError:
        pass
    print(f"compiled_model: {compiled}")
    print(f"inference_positions: {len(positions)}")
    print(f"inference_repeats: {args.inference_repeats}")
    print(f"warmup_repeats: {args.warmup_repeats}")
    print(f"inference_seconds: {inference_seconds:.4f}")
    print(f"inference_positions_per_second: {inference_rate:.2f}")
    print(f"searches: {args.searches}")
    print(f"reads_per_search: {args.reads}")
    print(f"search_seconds: {search_seconds:.4f}")
    print(f"mcts_reads_per_second: {search_rate:.2f}")
    if profiler is not None:
        requested = profiler.counts.get("requested_leaf_evaluations", 0)
        actual = profiler.counts.get("network_leaf_evaluations", 0)
        calls = profiler.counts.get("network_inference", 0)
        deduped = profiler.counts.get("deduplicated_pending_leaf", 0)
        print(f"requested_leaf_evaluations: {requested}")
        print(f"network_leaf_evaluations: {actual}")
        print(f"deduplicated_pending_leaf: {deduped}")
        print(f"avg_network_leaf_batch_size: {(actual / max(1, calls)):.2f}")
        min_bs, avg_bs, max_bs = profiler.inference_batch_stats()
        if avg_bs is not None:
            print(f"inference_batch_size_min: {min_bs}")
            print(f"inference_batch_size_avg: {avg_bs:.2f}")
            print(f"inference_batch_size_max: {max_bs}")
        print()
        print(profiler.format())
    if args.onnx:
        print(f"onnx_inference_seconds: {onnx_seconds:.4f}")
        print(f"onnx_inference_positions_per_second: {onnx_rate:.2f}")
    if args.benchmark_selfplay:
        print(f"selfplay_games: {args.selfplay_games}")
        print(f"selfplay_reads_per_move: {args.reads}")
        print(f"selfplay_total_moves: {selfplay_total_moves}")
        print(f"selfplay_avg_moves_per_game: {selfplay_avg_moves:.1f}")
        print(f"selfplay_seconds: {selfplay_seconds:.4f}")
        print(f"selfplay_moves_per_second: {selfplay_moves_sec:.2f}")
        print(f"selfplay_games_per_hour: {selfplay_games_hour:.2f}")


if __name__ == "__main__":
    main()
