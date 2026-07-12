#!/usr/bin/env python
"""
create_opening_book.py — One-time parallel generation of 2-ply Antichess opening book.
Launches N Fairy-Stockfish engines (one per CPU core), each evaluating a subset of
all 400 positions at depth 18. Aggressively uses all system resources since this
data is generated once and never touched during training.

Positions are labeled with theoretical evaluation (not game outcome):
  value = +1.0  (winning for side-to-move,  cp > +50)
  value = -1.0  (losing for side-to-move,    cp < -50)
  value =  0.0  (equal,                      cp in [-50, +50])

Weights: policy=0.0 (model explores freely), value=0.8 (value head trusts label).
"""

import os
import re
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool, cpu_count

import chess
import chess.variant
import numpy as np

import encoding

ENGINE_PATH = "engines/fairy-stockfish.exe"
DEPTH = 18
OUTPUT_DIR = "datasets/opening_book"
SHARD_SIZE = 10000

CP_WIN_THRESHOLD = 50
CP_LOSS_THRESHOLD = -50


# ── UCI engine helpers ──


def send_command(proc, cmd):
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()


def read_until(proc, keyword, timeout=180):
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
    raise TimeoutError(f"Timeout waiting for {keyword!r} after {timeout}s")


def launch_engine(hash_mb=64, threads=1):
    proc = subprocess.Popen(
        [ENGINE_PATH],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    send_command(proc, "uci")
    read_until(proc, "uciok")
    send_command(proc, "setoption name UCI_Variant value giveaway")
    send_command(proc, f"setoption name Hash value {hash_mb}")
    send_command(proc, f"setoption name Threads value {threads}")
    send_command(proc, "isready")
    read_until(proc, "readyok")
    return proc


def evaluate_position(proc, fen):
    send_command(proc, f"position fen {fen}")
    send_command(proc, f"go depth {DEPTH}")

    bestmove = None
    cp_score = 0
    output_lines = read_until(proc, "bestmove")

    for line in output_lines:
        if line.startswith("bestmove"):
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] != "(none)":
                bestmove = parts[1]
        if "score cp" in line:
            m = re.search(r"score cp (-?\d+)", line)
            if m:
                cp_score = int(m.group(1))

    return bestmove, cp_score


def cp_to_value(cp):
    if cp > CP_WIN_THRESHOLD:
        return 1.0
    if cp < CP_LOSS_THRESHOLD:
        return -1.0
    return 0.0


# ── position enumeration ──


def enumerate_positions():
    """Return list of (fen, white_uci, black_uci, board) for all 2-ply positions."""
    positions = []
    start_board = chess.variant.AntichessBoard()

    for white_move in start_board.legal_moves:
        board_after_white = chess.variant.AntichessBoard()
        board_after_white.push(white_move)

        for black_move in board_after_white.legal_moves:
            board = chess.variant.AntichessBoard()
            board.push(white_move)
            board.push(black_move)
            positions.append(
                {
                    "fen": board.fen(),
                    "white_uci": white_move.uci(),
                    "black_uci": black_move.uci(),
                }
            )

    return positions


# ── per-worker function (runs in subprocess with own engine) ──


def worker_process(args):
    """Launch one engine, evaluate assigned positions, return results."""
    worker_id = args["worker_id"]
    args["total_workers"]
    batch = args["batch"]
    hash_mb = args["hash_mb"]

    proc = launch_engine(hash_mb=hash_mb, threads=1)
    results = []
    t0 = time.time()
    local_skipped = 0

    for i, pos in enumerate(batch):
        try:
            bestmove_uci, cp = evaluate_position(proc, pos["fen"])
        except TimeoutError:
            local_skipped += 1
            results.append({**pos, "bestmove_uci": None, "cp": 0, "skipped": True})
            continue

        elapsed = time.time() - t0
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (len(batch) - i - 1) / rate if rate > 0 else 0
        label = (
            {True: "WIN", False: "LOSS"}.get(cp > CP_WIN_THRESHOLD, "EQUAL")
            if cp > CP_WIN_THRESHOLD or cp < CP_LOSS_THRESHOLD
            else "EQUAL"
        )

        print(
            f"[W{worker_id}] {i + 1}/{len(batch)}  {pos['white_uci']} {pos['black_uci']}  "
            f"cp={cp:+d} ({label})  bestmove={bestmove_uci}  "
            f"speed={rate:.1f}/s  ETA={eta:.0f}s"
        )

        results.append(
            {
                **pos,
                "bestmove_uci": bestmove_uci,
                "cp": cp,
                "skipped": False,
            }
        )

    send_command(proc, "quit")
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()

    print(f"[W{worker_id}] DONE: {len(results)} evaluated, {local_skipped} skipped")
    return results


# ── NPZ shard writer ──


def write_shard(rows, output_dir, shard_idx):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"opening_shard_{shard_idx:06d}.npz")

    states = np.asarray([r["state"] for r in rows], dtype=np.float32)
    moves = np.asarray([r["move_index"] for r in rows], dtype=np.int32)
    values = np.asarray([r["value"] for r in rows], dtype=np.float32)
    sources = np.full(len(rows), "opening_book")
    policy_weights = np.full(len(rows), 0.0, dtype=np.float32)
    value_weights = np.full(len(rows), 0.8, dtype=np.float32)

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


# ── main ──


def main():
    if not os.path.exists(ENGINE_PATH):
        print(f"ERROR: Engine not found: {ENGINE_PATH}")
        sys.exit(1)

    # Enumerate all 2-ply positions
    all_positions = enumerate_positions()
    total = len(all_positions)
    print(f"Enumerated {total} 2-ply Antichess positions")

    # Distribute across workers (one per CPU core)
    num_workers = max(1, cpu_count())
    # Cap at 8 to avoid thrashing; each engine already uses some memory
    num_workers = min(num_workers, 8)
    batch_size = (total + num_workers - 1) // num_workers
    hash_mb = max(16, 512 // num_workers)  # divide 512MB hash across workers

    batches = []
    for w in range(num_workers):
        start = w * batch_size
        end = min(start + batch_size, total)
        if start < total:
            batches.append(all_positions[start:end])

    num_workers = len(batches)  # may be less if total < cpu_count
    print(f"Workers: {num_workers}  |  Hash/worker: {hash_mb}MB  |  Depth: {DEPTH}")
    print(f"Positions/worker: {[len(b) for b in batches]}")
    print()

    t0 = time.time()

    worker_args = [
        {
            "worker_id": w,
            "total_workers": num_workers,
            "batch": batch,
            "hash_mb": hash_mb,
        }
        for w, batch in enumerate(batches)
    ]

    with Pool(num_workers) as pool:
        all_results = pool.map(worker_process, worker_args)

    # Flatten results
    flat_results = []
    for wr in all_results:
        flat_results.extend(wr)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Evaluation complete in {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    print(f"  Positions evaluated: {len(flat_results)}")

    # Process results into training rows
    rows = []
    skipped_no_bestmove = 0
    skipped_illegal = 0
    value_dist = Counter()

    for res in flat_results:
        if res.get("skipped") or res["bestmove_uci"] is None:
            skipped_no_bestmove += 1
            continue

        # Reconstruct board to encode
        board = chess.variant.AntichessBoard()
        board.push(chess.Move.from_uci(res["white_uci"]))
        board.push(chess.Move.from_uci(res["black_uci"]))

        try:
            best_move = chess.Move.from_uci(res["bestmove_uci"])
        except ValueError:
            skipped_illegal += 1
            continue

        if best_move not in board.legal_moves:
            skipped_illegal += 1
            continue

        board_state = encoding.encode_board(board)
        move_idx = encoding.encode_action(best_move, board)
        value = cp_to_value(res["cp"])

        rows.append(
            {
                "state": board_state,
                "move_index": move_idx,
                "value": value,
            }
        )

        label = {1.0: "WIN", -1.0: "LOSS"}.get(value, "EQUAL")
        value_dist[label] += 1

    print(f"  Saved: {len(rows)} positions")
    print(f"  Skipped (no bestmove): {skipped_no_bestmove}")
    print(f"  Skipped (illegal move): {skipped_illegal}")
    print(
        f"  Value distribution: W={value_dist.get('WIN', 0)}  "
        f"L={value_dist.get('LOSS', 0)}  E={value_dist.get('EQUAL', 0)}"
    )

    if not rows:
        print("ERROR: No positions generated.")
        return

    # Write shards
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for old in [f for f in os.listdir(OUTPUT_DIR) if f.startswith("opening_shard_")]:
        os.remove(os.path.join(OUTPUT_DIR, old))

    shard_rows = list(rows)
    shard_idx = 0
    written = []
    while len(shard_rows) >= SHARD_SIZE:
        chunk = shard_rows[:SHARD_SIZE]
        p = write_shard(chunk, OUTPUT_DIR, shard_idx)
        written.append(p)
        shard_idx += 1
        shard_rows = shard_rows[SHARD_SIZE:]

    if shard_rows:
        p = write_shard(shard_rows, OUTPUT_DIR, shard_idx)
        written.append(p)

    print(f"\n  Shards: {len(written)} -> {OUTPUT_DIR}/")
    for p in written:
        sz_mb = os.path.getsize(p) / 1048576.0
        print(f"    {p}  ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
