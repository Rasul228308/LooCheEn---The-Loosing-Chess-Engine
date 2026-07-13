#!/usr/bin/env python3
"""
generate_stockfish_data.py — Generate Antichess training data using Fairy-Stockfish.

Fairy-Stockfish (https://github.com/ianfab/Fairy-Stockfish) supports Antichess
under the variant name "giveaway". This script:

1. Launches N parallel Fairy-Stockfish UCI engines
2. Generates self-play Antichess games at configurable search depth
3. Saves positions as NPZ shards matching the training data schema

Usage:
    python generate_stockfish_data.py \
        --engine-path engines/fairy-stockfish.exe \
        --depth 8 \
        --num-games 2000 \
        --num-workers 4 \
        --output-dir datasets/stockfish \
        --positions-per-shard 1000

Multiple depth tiers (for curriculum learning):
    python generate_stockfish_data.py --depth 5  --num-games 2000  # Tier C: solid
    python generate_stockfish_data.py --depth 8  --num-games 3000  # Tier B: strong
    python generate_stockfish_data.py --depth 12 --num-games 3000  # Tier A: expert
"""

import argparse
import contextlib
import multiprocessing as mp
import os
import sys
import time
from collections import Counter

import chess
import chess.engine
import chess.variant
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import encoding


def worker_generate(args):
    """
    Per-worker function. Launches one Fairy-Stockfish instance,
    plays num_games self-play games, returns collected position data.
    Writes a sentinel file on completion for crash-resume support.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    worker_id = args["worker_id"]
    engine_path = args["engine_path"]
    depth = args["depth"]
    num_games = args["num_games"]
    game_limit = args["game_limit"]
    output_dir = args["output_dir"]
    positions_per_shard = args["positions_per_shard"]
    start_shard_idx = args["start_shard_idx"]
    iteration = args.get("iteration", None)
    resume_from = args.get("resume_from", 0)
    threads = args.get("engine_threads", 1)
    engine_hash_mb = args.get("engine_hash_mb", 16)

    os.makedirs(output_dir, exist_ok=True)

    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    if threads:
        engine.configure({"Threads": threads})
    if engine_hash_mb:
        engine.configure({"Hash": engine_hash_mb})

    try:
        print(
            f"[Worker {worker_id}] Engine ready, depth={depth}, threads={threads}, hash={engine_hash_mb}MB, games={num_games}"
        )

        all_rows = []
        total_positions = 0
        game_results = Counter()
        shard_idx = start_shard_idx

        encoded_state = np.zeros((8, 8, 16), dtype=np.float32)

        for game_num in range(num_games):
            if game_num < resume_from:
                continue
            board = chess.variant.AntichessBoard()
            result_str = None
            positions_in_game = []

            while True:
                if board.is_game_over(claim_draw=True):
                    break
                if board.fullmove_number > game_limit:
                    result_str = "1/2-1/2"
                    break

                side = board.turn

                result = engine.play(board, chess.engine.Limit(depth=depth))
                if result.move is None:
                    result_str = "1/2-1/2"
                    break

                move = result.move
                if move not in board.legal_moves:
                    continue

                move_index = encoding.encode_action(move, board)
                board_state = encoding.encode_board(board, out=encoded_state)

                positions_in_game.append(
                    (
                        board_state,
                        move_index,
                        side,
                    )
                )
                board.push(move)

            if result_str is None:
                result_str = board.result()

            outcome = game_results.get(result_str, 0)
            game_results[result_str] = outcome + 1

            for i in range(len(positions_in_game)):
                state, move_idx, side = positions_in_game[i]
                if result_str == "1/2-1/2":
                    val = 0.0
                elif (side == chess.WHITE and result_str == "1-0") or (side == chess.BLACK and result_str == "0-1"):
                    val = 1.0
                else:
                    val = -1.0
                positions_in_game[i] = (state, move_idx, float(val), result_str, 1.0, 1.0)

            all_rows.extend(positions_in_game)
            total_positions += len(positions_in_game)

            while len(all_rows) >= positions_per_shard:
                shard_rows = all_rows[:positions_per_shard]
                all_rows = all_rows[positions_per_shard:]
                _write_shard(shard_rows, output_dir, shard_idx, source_tag=f"depth{depth}")
                print(f"[Worker {worker_id}] Wrote shard {shard_idx} ({len(shard_rows)} positions)")
                shard_idx += 1

            if (game_num + 1) % 10 == 0:
                print(
                    f"[Worker {worker_id}] {game_num + 1}/{num_games} games, "
                    f"{total_positions} positions, results: "
                    f"W={game_results.get('1-0', 0)} "
                    f"B={game_results.get('0-1', 0)} "
                    f"D={game_results.get('1/2-1/2', 0)}"
                )

        if all_rows:
            _write_shard(all_rows, output_dir, shard_idx, source_tag=f"depth{depth}")
            print(f"[Worker {worker_id}] Wrote final shard {shard_idx} ({len(all_rows)} positions)")
            shard_idx += 1

        print(
            f"[Worker {worker_id}] Done: {total_positions} positions, "
            f"{num_games} games, "
            f"W={game_results.get('1-0', 0)} "
            f"B={game_results.get('0-1', 0)} "
            f"D={game_results.get('1/2-1/2', 0)}"
        )

        if iteration is not None:
            sentinel_path = os.path.join(output_dir, f"_sf_worker_{worker_id}_iter{iteration}_done")
            with open(sentinel_path, "w") as sf:
                sf.write(f"{num_games} games, {total_positions} positions\n")
            print(f"[Worker {worker_id}] Wrote sentinel: {sentinel_path}")

            ckpt_path = os.path.join(output_dir, f"_sf_worker_{worker_id}_iter{iteration}_ckpt.json")
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

        return {
            "total_positions": total_positions,
            "num_games": num_games,
            "game_results": dict(game_results),
            "worker_id": worker_id,
        }

    finally:
        with contextlib.suppress(Exception):
            engine.quit()


def _write_shard(rows, output_dir, shard_idx, source_tag="stockfish"):
    path = os.path.join(output_dir, f"sf_{source_tag}_shard_{shard_idx:06d}.npz")

    n = len(rows)
    states = np.empty((n, 16, 8, 8), dtype=np.float32)
    moves = np.empty(n, dtype=np.int32)
    values = np.empty(n, dtype=np.float32)
    policy_weights = np.empty(n, dtype=np.float32)
    value_weights = np.empty(n, dtype=np.float32)

    for i, r in enumerate(rows):
        states[i] = np.asarray(r[0]).T
        moves[i] = r[1]
        values[i] = r[2]
        policy_weights[i] = r[4]
        value_weights[i] = r[5]

    sources = np.full(n, rows[0][3])

    np.savez(
        path,
        states=states,
        moves=moves,
        values=values,
        sources=sources,
        policy_weights=policy_weights,
        value_weights=value_weights,
    )
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate Antichess training data using Fairy-Stockfish")
    parser.add_argument("--engine-path", required=True, help="Path to Fairy-Stockfish binary")
    parser.add_argument("--depth", type=int, default=8, help="Search depth per move (default: 8)")
    parser.add_argument("--num-games", type=int, default=2000, help="Total games to generate (default: 2000)")
    parser.add_argument("--num-workers", type=int, default=4, help="Parallel engine instances (default: 4)")
    parser.add_argument("--output-dir", default="datasets/stockfish", help="Output directory for NPZ shards")
    parser.add_argument(
        "--positions-per-shard",
        type=int,
        default=1000,
        help="Positions per NPZ shard (default: 1000)",
    )
    parser.add_argument("--game-limit", type=int, default=160, help="Max plies per game (default: 160)")
    args = parser.parse_args()

    if not os.path.exists(args.engine_path):
        print(f"ERROR: Engine not found: {args.engine_path}")
        print("Download Fairy-Stockfish from: https://github.com/ianfab/Fairy-Stockfish/releases")
        sys.exit(1)

    games_per_worker = args.num_games // args.num_workers
    remainder = args.num_games % args.num_workers

    shards_per_worker = (games_per_worker * args.game_limit // args.positions_per_shard) + 2

    worker_args_list = []
    shard_offset = 0
    for w in range(args.num_workers):
        g = games_per_worker + (1 if w < remainder else 0)
        if g == 0:
            continue
        worker_args_list.append(
            {
                "worker_id": w,
                "engine_path": args.engine_path,
                "depth": args.depth,
                "num_games": g,
                "game_limit": args.game_limit,
                "output_dir": args.output_dir,
                "positions_per_shard": args.positions_per_shard,
                "start_shard_idx": shard_offset,
            }
        )
        shard_offset += shards_per_worker

    print(f"Starting {len(worker_args_list)} workers, depth={args.depth}, total_games={args.num_games}")
    print(f"Output: {args.output_dir}/")

    t0 = time.time()
    with mp.Pool(processes=len(worker_args_list)) as pool:
        results = pool.map(worker_generate, worker_args_list)

    total_positions = sum(r["total_positions"] for r in results)
    total_games = sum(r["num_games"] for r in results)
    total_results = Counter()
    for r in results:
        total_results.update(r["game_results"])

    elapsed = time.time() - t0
    print("\n=== Generation Complete ===")
    print(f"Total: {total_positions} positions, {total_games} games")
    print(
        f"Results: W={total_results.get('1-0', 0)} B={total_results.get('0-1', 0)} D={total_results.get('1/2-1/2', 0)}"
    )
    print(f"Time: {elapsed:.0f}s ({total_positions / elapsed:.0f} pos/s)")
    print(f"Shards saved to: {args.output_dir}/")


if __name__ == "__main__":
    mp.freeze_support()
    main()
