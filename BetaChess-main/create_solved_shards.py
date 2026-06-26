#!/usr/bin/env python

import argparse
import os
import numpy as np
import chess
import chess.variant
import encoding

WIN, LOSS, DRAW, UNKNOWN = 1, -1, 0, None


def _sq_to_rc(sq):
    return chess.square_rank(sq), chess.square_file(sq)


def enumerate_kpk(white_has_pawn=True):
    """Enumerate all legal K+P vs K positions. Returns list of (wk, wp, bk, turn)."""
    positions = []
    for wk in range(64):
        for wp in range(64):
            r, _ = _sq_to_rc(wp)
            if r in (0, 7):
                continue
            if wp == wk:
                continue
            for bk in range(64):
                if bk in (wk, wp):
                    continue
                for turn in (chess.WHITE, chess.BLACK):
                    positions.append((wk, wp, bk, turn))
    return positions


def key_to_board(wk, wp, bk, turn):
    board = chess.variant.AntichessBoard.empty()
    board.turn = turn
    board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(wp, chess.Piece(chess.PAWN, chess.WHITE))
    board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    return board


def board_to_key(board):
    """Extract (wk, wp, bk, turn) from board. Assumes K+PvK position."""
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    wp = None
    for sq in chess.scan_reversed(board.pawns & board.occupied_co[chess.WHITE]):
        wp = sq
        break
    if wp is None:
        for sq in chess.scan_reversed(board.pawns & board.occupied_co[chess.BLACK]):
            wp = sq
            break
    return (wk, wp, bk, board.turn)


def solve_kpk(white_has_pawn=True):
    """Retrograde analysis for K+P vs K. Returns dict: (wk, wp, bk, turn) -> WIN/LOSS/DRAW."""
    positions = enumerate_kpk(white_has_pawn)
    table = {}

    # Phase 0: mark terminal wins (stalemate = side to move wins in Antichess)
    for key in positions:
        wk, wp, bk, turn = key
        board = key_to_board(wk, wp, bk, turn)
        if board.legal_moves.count() == 0:
            table[key] = WIN

    # Precompute successors
    successors = {}
    for key in positions:
        if key in table:
            continue
        wk, wp, bk, turn = key
        board = key_to_board(wk, wp, bk, turn)
        succ = []
        for move in board.legal_moves:
            board.push(move)
            succ.append(board_to_key(board))
            board.pop()
        successors[key] = succ

    # Phase 1: iterate to fixpoint
    changed = True
    iteration = 0
    while changed:
        changed = False
        iteration += 1
        for key in positions:
            if key in table:
                continue
            succ = successors.get(key, [])
            if not succ:
                table[key] = WIN
                changed = True
                continue
            all_opponent_wins = True
            for sk in succ:
                so = table.get(sk)
                if so == LOSS:
                    table[key] = WIN
                    changed = True
                    break
                if so != WIN:
                    all_opponent_wins = False
            if key not in table and all_opponent_wins:
                table[key] = LOSS
                changed = True
        print(f"  Iteration {iteration}: {len(table)} positions classified")

    # Phase 2: remaining = DRAW
    for key in positions:
        if key not in table:
            table[key] = DRAW

    return table


def pick_winning_move(board, table):
    """For a WIN position, return a move index that leads to opponent LOSS."""
    for move in board.legal_moves:
        board.push(move)
        succ_key = board_to_key(board)
        if table.get(succ_key) == LOSS:
            board.pop()
            return encoding.encode_action(move, board)
        board.pop()
    return encoding.encode_action(next(iter(board.legal_moves)), board)


def write_solved_shards(table, output_dir, endgame_class, shard_size=20000):
    os.makedirs(output_dir, exist_ok=True)
    states, moves, values = [], [], []
    shard_idx = 0
    total = 0

    for key, outcome in table.items():
        wk, wp, bk, turn = key
        board = key_to_board(wk, wp, bk, turn)
        legal = list(board.legal_moves)
        if not legal:
            continue

        if outcome == WIN:
            move_idx = pick_winning_move(board, table)
            val = 1.0
        elif outcome == LOSS:
            move_idx = encoding.encode_action(legal[0], board)
            val = -1.0
        else:
            move_idx = encoding.encode_action(legal[0], board)
            val = 0.0

        states.append(encoding.encode_board(board))
        moves.append(move_idx)
        values.append(val)
        total += 1

        if len(states) >= shard_size:
            path = os.path.join(output_dir, f"solved_{endgame_class}_shard_{shard_idx:06d}.npz")
            np.savez_compressed(
                path,
                states=np.asarray(states, dtype=np.float32),
                moves=np.asarray(moves, dtype=np.int32),
                values=np.asarray(values, dtype=np.float32),
                sources=np.full(len(states), "solved"),
                policy_weights=np.full(len(states), 1.0, dtype=np.float32),
                value_weights=np.full(len(states), 1.0, dtype=np.float32),
            )
            print(f"Wrote {path}")
            states, moves, values = [], [], []
            shard_idx += 1

    if states:
        path = os.path.join(output_dir, f"solved_{endgame_class}_shard_{shard_idx:06d}.npz")
        np.savez_compressed(
            path,
            states=np.asarray(states, dtype=np.float32),
            moves=np.asarray(moves, dtype=np.int32),
            values=np.asarray(values, dtype=np.float32),
            sources=np.full(len(states), "solved"),
            policy_weights=np.full(len(states), 1.0, dtype=np.float32),
            value_weights=np.full(len(states), 1.0, dtype=np.float32),
        )
        print(f"Wrote {path}")
        shard_idx += 1

    return total, shard_idx


def main():
    parser = argparse.ArgumentParser(description="Generate solved Antichess endgame NPZ shards.")
    parser.add_argument("--output-dir", default="datasets/solved")
    parser.add_argument("--shard-size", type=int, default=20000)
    parser.add_argument("--white-pawn", action="store_true", default=True, help="White has K+P, Black has K")
    parser.add_argument("--black-pawn", action="store_true", default=True, help="White has K, Black has K+P")
    args = parser.parse_args()

    if args.white_pawn:
        print("Solving K+P vs K (White has pawn)...")
        table = solve_kpk(white_has_pawn=True)
        total, shards = write_solved_shards(table, args.output_dir, "kpk_white", args.shard_size)
        print(f"K+PvK (White): {total} positions, {shards} shards")

    if args.black_pawn:
        print("Solving K vs K+P (Black has pawn)...")
        table = solve_kpk(white_has_pawn=False)
        total, shards = write_solved_shards(table, args.output_dir, "kpk_black", args.shard_size)
        print(f"KvsK+P (Black): {total} positions, {shards} shards")

    print("Done.")


if __name__ == "__main__":
    main()
