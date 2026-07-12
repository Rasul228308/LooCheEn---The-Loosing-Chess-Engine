#!/usr/bin/env python

import argparse
import os

import chess
import chess.variant
import numpy as np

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


def enumerate_kxk(white_has_piece=True):
    """Enumerate all K+X vs K positions for any non-pawn piece. Returns list of (wk, piece_sq, bk, turn)."""
    positions = []
    for wk in range(64):
        for psq in range(64):
            if psq == wk:
                continue
            for bk in range(64):
                if bk in (wk, psq):
                    continue
                for turn in (chess.WHITE, chess.BLACK):
                    positions.append((wk, psq, bk, turn))
    return positions


def key_to_board(wk, wp, bk, turn):
    board = chess.variant.AntichessBoard.empty()
    board.turn = turn
    board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(wp, chess.Piece(chess.PAWN, chess.WHITE))
    board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    return board


def key_to_board_generic(wk, piece_sq, piece_type, bk, turn, white_has_piece=True):
    board = chess.variant.AntichessBoard.empty()
    board.turn = turn
    board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(piece_sq, chess.Piece(piece_type, chess.WHITE if white_has_piece else chess.BLACK))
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


def board_to_key_generic(board):
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    piece_sq = None
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type != chess.KING:
            piece_sq = sq
            break
    return (wk, piece_sq, bk, board.turn)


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


def solve_endgame(piece_type, white_has_piece=True):
    """Retrograde analysis for K+X vs K. Returns dict: (wk, piece_sq, bk, turn) -> WIN/LOSS/DRAW."""
    positions = enumerate_kxk(white_has_piece)
    table = {}

    # Phase 0: mark terminal wins (stalemate = side to move wins in Antichess)
    for key in positions:
        wk, psq, bk, turn = key
        board = key_to_board_generic(wk, psq, piece_type, bk, turn, white_has_piece)
        if board.legal_moves.count() == 0:
            table[key] = WIN

    # Precompute successors
    successors = {}
    for key in positions:
        if key in table:
            continue
        wk, psq, bk, turn = key
        board = key_to_board_generic(wk, psq, piece_type, bk, turn, white_has_piece)
        succ = []
        for move in board.legal_moves:
            board.push(move)
            succ.append(board_to_key_generic(board))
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


def pick_winning_move_generic(board, table):
    """For a WIN position, return a move index that leads to opponent LOSS."""
    for move in board.legal_moves:
        board.push(move)
        succ_key = board_to_key_generic(board)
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


def write_solved_shards_generic(table, output_dir, endgame_class, piece_type, white_has_piece=True, shard_size=20000):
    os.makedirs(output_dir, exist_ok=True)
    states, moves, values = [], [], []
    shard_idx = 0
    total = 0

    for key, outcome in table.items():
        wk, psq, bk, turn = key
        board = key_to_board_generic(wk, psq, piece_type, bk, turn, white_has_piece)
        legal = list(board.legal_moves)
        if not legal:
            continue

        if outcome == WIN:
            move_idx = pick_winning_move_generic(board, table)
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


def generate_all_val_data(output_dir="datasets/solved_val", shard_size=20000):
    """Generate solved endgame data for all 3-piece Antichess endgames. Called by pipeline."""
    import time

    os.makedirs(output_dir, exist_ok=True)
    total_positions = 0
    t0 = time.time()

    piece_configs = [
        (chess.QUEEN, "kqk", "K+Q vs K"),
        (chess.ROOK, "krk", "K+R vs K"),
        (chess.KNIGHT, "knk", "K+N vs K"),
        (chess.BISHOP, "kbk", "K+B vs K"),
    ]

    for piece_type, name, desc in piece_configs:
        for white_first in (True, False):
            orientation = "white" if white_first else "black"
            class_name = f"{name}_{orientation}"
            print(f"Solving {desc} ({orientation})...")
            table = solve_endgame(piece_type, white_has_piece=white_first)
            n_pos, n_shards = write_solved_shards_generic(
                table,
                output_dir,
                class_name,
                piece_type,
                white_has_piece=white_first,
                shard_size=shard_size,
            )
            total_positions += n_pos
            print(f"  {desc} ({orientation}): {n_pos} positions, {n_shards} shards")

    # K+P vs K (pawns — using existing specialized solver)
    for name, white_first in [("kpk_white", True), ("kpk_black", False)]:
        print(f"Solving K+P vs K ({'white' if white_first else 'black'} has pawn)...")
        table = solve_kpk(white_has_pawn=white_first)
        n_pos, n_shards = write_solved_shards(table, output_dir, name, shard_size=shard_size)
        total_positions += n_pos
        print(f"  K+PvK ({'white' if white_first else 'black'}): {n_pos} positions, {n_shards} shards")

    elapsed = time.time() - t0
    print(f"Generated {total_positions} solved endgame positions across all classes in {elapsed:.0f}s")
    return total_positions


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
