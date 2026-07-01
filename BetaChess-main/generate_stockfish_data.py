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
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import Counter

import chess
import chess.variant
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import encoding


def white_result_value(result_str):
    if result_str == "1-0":
        return 1.0
    if result_str == "0-1":
        return -1.0
    return 0.0


def send_command(proc, cmd):
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()


def read_until(proc, keyword, timeout=30):
    start = time.time()
    lines = []
    while time.time() - start < timeout:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.001)
            continue
        lines.append(line)
        if keyword in line:
            return lines
    raise TimeoutError(f"Timed out waiting for '{keyword}' after {timeout}s")


def _game_outcome(board, result_str):
    if result_str == "1-0":
        white_won = True
    elif result_str == "0-1":
        white_won = False
    else:
        return "draw"
    if white_won:
        return "white_won"
    else:
        return "black_won"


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

    proc = subprocess.Popen(
        [engine_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    try:
        send_command(proc, "uci")
        read_until(proc, "uciok", timeout=15)

        send_command(proc, "setoption name UCI_Variant value giveaway")
        send_command(proc, "isready")
        read_until(proc, "readyok", timeout=15)

        engine_threads = args.get("engine_threads", 1)
        engine_hash_mb = args.get("engine_hash_mb", 16)
        send_command(proc, f"setoption name Threads value {engine_threads}")
        send_command(proc, f"setoption name Hash value {engine_hash_mb}")
        send_command(proc, "isready")
        read_until(proc, "readyok", timeout=15)

        print(f"[Worker {worker_id}] Engine ready, depth={depth}, threads={engine_threads}, hash={engine_hash_mb}MB, games={num_games}")

        all_rows = []
        total_positions = 0
        game_results = Counter()
        shard_idx = start_shard_idx

        for game_num in range(num_games):
            if game_num < resume_from:
                continue
            board = chess.variant.AntichessBoard()
            game_moves = []
            positions_in_game = []

            while True:
                if board.is_game_over():
                    result_str = board.result()
                    break
                if board.fullmove_number > game_limit:
                    result_str = "1/2-1/2"
                    break

                side = board.turn
                fen = board.fen()
                send_command(proc, f"position fen {fen}")
                send_command(proc, f"go depth {depth}")

                bestmove = None
                output_lines = read_until(proc, "bestmove", timeout=60)
                for line in output_lines:
                    if line.startswith("bestmove"):
                        parts = line.strip().split()
                        if len(parts) >= 2 and parts[1] != "(none)":
                            bestmove = parts[1]
                        break

                if bestmove is None:
                    result_str = "1/2-1/2"
                    break

                try:
                    move = chess.Move.from_uci(bestmove)
                except ValueError:
                    result_str = "1/2-1/2"
                    break

                if move not in board.legal_moves:
                    result_str = "1/2-1/2"
                    break

                try:
                    move_index = encoding.encode_action(move, board)
                except (ValueError, KeyError):
                    result_str = "1/2-1/2"
                    break

                board_state = encoding.encode_board(board)
                side_value = None

                positions_in_game.append({
                    "state": board_state,
                    "move_index": move_index,
                    "side": side,
                })

                board.push(move)
                game_moves.append(bestmove)

            if result_str is None:
                result_str = board.result() if board.is_game_over() else "1/2-1/2"

            game_results[result_str] += 1
            result_val = white_result_value(result_str)

            for pos in positions_in_game:
                pos["value"] = result_val if pos["side"] == chess.WHITE else -result_val
                pos["source"] = "stockfish"
                pos["policy_weight"] = 1.0
                pos["value_weight"] = 1.0

            all_rows.extend(positions_in_game)
            total_positions += len(positions_in_game)

            while len(all_rows) >= positions_per_shard:
                shard_rows = all_rows[:positions_per_shard]
                all_rows = all_rows[positions_per_shard:]
                _write_shard(shard_rows, output_dir, shard_idx,
                             source_tag=f"depth{depth}")
                print(f"[Worker {worker_id}] Wrote shard {shard_idx} "
                      f"({len(shard_rows)} positions)")
                shard_idx += 1

            if (game_num + 1) % 10 == 0:
                print(f"[Worker {worker_id}] {game_num + 1}/{num_games} games, "
                      f"{total_positions} positions, results: "
                      f"W={game_results.get('1-0', 0)} "
                      f"B={game_results.get('0-1', 0)} "
                      f"D={game_results.get('1/2-1/2', 0)}")

            if (game_num + 1) % 100 == 0 and (game_num + 1) > resume_from:
                if all_rows:
                    _write_shard(all_rows, output_dir, shard_idx,
                                 source_tag=f"depth{depth}")
                    print(f"[Worker {worker_id}] Wrote checkpoint shard {shard_idx} "
                          f"({len(all_rows)} positions)")
                    all_rows = []
                    shard_idx += 1
                if iteration is not None:
                    ckpt_path = os.path.join(output_dir,
                        f"_sf_worker_{worker_id}_iter{iteration}_ckpt.json")
                    ckpt_data = {
                        "game_num": game_num + 1,
                        "shard_idx": shard_idx,
                        "total_positions": total_positions,
                        "game_results": dict(game_results),
                    }
                    with open(ckpt_path, "w") as cf:
                        json.dump(ckpt_data, cf)

        if all_rows:
            _write_shard(all_rows, output_dir, shard_idx,
                         source_tag=f"depth{depth}")
            print(f"[Worker {worker_id}] Wrote final shard {shard_idx} "
                  f"({len(all_rows)} positions)")
            shard_idx += 1

        print(f"[Worker {worker_id}] Done: {total_positions} positions, "
              f"{num_games} games, "
              f"W={game_results.get('1-0', 0)} "
              f"B={game_results.get('0-1', 0)} "
              f"D={game_results.get('1/2-1/2', 0)}")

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
        send_command(proc, "quit")
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def _write_shard(rows, output_dir, shard_idx, source_tag="stockfish"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir,
                        f"sf_{source_tag}_shard_{shard_idx:06d}.npz")

    states = np.asarray([r["state"] for r in rows], dtype=np.float32)
    moves = np.asarray([r["move_index"] for r in rows], dtype=np.int32)
    values = np.asarray([r["value"] for r in rows], dtype=np.float32)
    sources = np.full(len(rows), rows[0]["source"])
    policy_weights = np.asarray([r["policy_weight"] for r in rows],
                                dtype=np.float32)
    value_weights = np.asarray([r["value_weight"] for r in rows],
                               dtype=np.float32)

    np.savez_compressed(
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
    parser = argparse.ArgumentParser(
        description="Generate Antichess training data using Fairy-Stockfish"
    )
    parser.add_argument("--engine-path", required=True,
                        help="Path to Fairy-Stockfish binary")
    parser.add_argument("--depth", type=int, default=8,
                        help="Search depth per move (default: 8)")
    parser.add_argument("--num-games", type=int, default=2000,
                        help="Total games to generate (default: 2000)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Parallel engine instances (default: 4)")
    parser.add_argument("--output-dir", default="datasets/stockfish",
                        help="Output directory for NPZ shards")
    parser.add_argument("--positions-per-shard", type=int, default=1000,
                        help="Positions per NPZ shard (default: 1000)")
    parser.add_argument("--game-limit", type=int, default=160,
                        help="Max plies per game (default: 160)")
    args = parser.parse_args()

    if not os.path.exists(args.engine_path):
        print(f"ERROR: Engine not found: {args.engine_path}")
        print("Download Fairy-Stockfish from: "
              "https://github.com/ianfab/Fairy-Stockfish/releases")
        sys.exit(1)

    games_per_worker = args.num_games // args.num_workers
    remainder = args.num_games % args.num_workers

    shards_per_worker = (games_per_worker * args.game_limit
                         // args.positions_per_shard) + 2

    worker_args_list = []
    shard_offset = 0
    for w in range(args.num_workers):
        g = games_per_worker + (1 if w < remainder else 0)
        if g == 0:
            continue
        worker_args_list.append({
            "worker_id": w,
            "engine_path": args.engine_path,
            "depth": args.depth,
            "num_games": g,
            "game_limit": args.game_limit,
            "output_dir": args.output_dir,
            "positions_per_shard": args.positions_per_shard,
            "start_shard_idx": shard_offset,
        })
        shard_offset += shards_per_worker

    print(f"Starting {len(worker_args_list)} workers, "
          f"depth={args.depth}, total_games={args.num_games}")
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
    print(f"\n=== Generation Complete ===")
    print(f"Total: {total_positions} positions, {total_games} games")
    print(f"Results: W={total_results.get('1-0', 0)} "
          f"B={total_results.get('0-1', 0)} "
          f"D={total_results.get('1/2-1/2', 0)}")
    print(f"Time: {elapsed:.0f}s ({total_positions/elapsed:.0f} pos/s)")
    print(f"Shards saved to: {args.output_dir}/")


if __name__ == "__main__":
    mp.freeze_support()
    main()
