#!/usr/bin/env python
"""play.py — interact with a trained BetaChess model or watch it self-play.

Modes:
  python play.py --ckpt model_data/current_net_trained8_iter1.pth.tar
  python play.py --ckpt ... --vs random --games 3
  python play.py --ckpt ... --vs self --games 2

Engine moves come from UCT_search; any decoded action that is not legal
falls back to a random legal move (never pushes an illegal move).
"""

import argparse
import os
import random

import chess
import chess.variant

import encoding
from evaluation.arena import game_to_pgn, load_net_from_checkpoint, play_eval_game
from search.mcts import UCT_search


def _search_params(forced_chain, mcts_solver, max_forced_chain):
    from search.common import _mcts_params

    params = dict(_mcts_params(None))
    params["forced_chain"] = bool(forced_chain)
    params["mcts_solver"] = bool(mcts_solver)
    params["max_forced_chain"] = int(max_forced_chain)
    return params


def engine_move(board, net, num_reads, params=None):
    action, _ = UCT_search(board, num_reads, net, root=None, search_mode="eval", params=params)
    move = encoding.decode_action(action, board)
    if move not in board.legal_moves:
        move = random.choice(list(board.legal_moves))
    return move


def random_move(board):
    return random.choice(list(board.legal_moves))


def game_over(board, max_fullmoves):
    try:
        outcome = board.outcome(claim_draw=True)
    except TypeError:
        outcome = board.outcome()
    if outcome is not None:
        return outcome.result()
    if board.fullmove_number > max_fullmoves:
        return "1/2-1/2"
    return None


def play_human(board, net, num_reads, human_color, max_fullmoves, params=None):
    moves = []
    result = None
    while result is None:
        print(board)
        print()
        if board.turn == human_color:
            while True:
                raw = input("you (uci, or 'quit'): ").strip().lower()
                if raw in ("quit", "exit"):
                    return None, moves
                try:
                    move = board.parse_uci(raw)
                    if move in board.legal_moves:
                        break
                    print("illegal move, try again")
                except ValueError:
                    print("bad uci, try again")
        else:
            move = engine_move(board, net, num_reads, params=params)
            print(f"engine: {move.uci()}")
        moves.append(move.uci())
        board.push(move)
        result = game_over(board, max_fullmoves)
    print(board)
    print()
    return result, moves


def play_random(net, num_reads, max_fullmoves, params=None):
    board = chess.variant.AntichessBoard()
    moves = []
    result = None
    while result is None:
        move = engine_move(board, net, num_reads, params=params) if board.turn == chess.WHITE else random_move(board)
        moves.append(move.uci())
        board.push(move)
        result = game_over(board, max_fullmoves)
    return result, moves


def main():
    parser = argparse.ArgumentParser(description="Play against or self-play a BetaChess model.")
    parser.add_argument("--ckpt", required=True, help="model checkpoint path")
    parser.add_argument("--vs", choices=["human", "random", "self"], default="human")
    parser.add_argument("--reads", type=int, default=75, help="MCTS reads per move")
    parser.add_argument("--forced-chain", action="store_true", help="enable forced-chain walk (default OFF)")
    parser.add_argument("--mcts-solver", action="store_true", help="enable exact proven solver (default OFF)")
    parser.add_argument("--max-forced-chain", type=int, default=64)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--max-fullmoves", type=int, default=120)
    parser.add_argument("--as", dest="human_color", choices=["white", "black"], default="black")
    parser.add_argument("--out", default="eval_pgns")
    args = parser.parse_args()

    net = load_net_from_checkpoint(args.ckpt)
    params = _search_params(args.forced_chain, args.mcts_solver, args.max_forced_chain)
    print(
        f"search params: forced_chain={params['forced_chain']} "
        f"mcts_solver={params['mcts_solver']} max_forced_chain={params['max_forced_chain']}"
    )
    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.ckpt))[0]

    if args.vs == "human":
        human_color = chess.WHITE if args.human_color == "white" else chess.BLACK
        result, moves = play_human(
            chess.variant.AntichessBoard(),
            net,
            args.reads,
            human_color,
            args.max_fullmoves,
            params=params,
        )
        if result is None:
            print("quit")
            return
        pgn = game_to_pgn(
            moves,
            result,
            "human" if human_color == chess.WHITE else name,
            name if human_color == chess.WHITE else "human",
        )
        path = os.path.join(args.out, "play_human.pgn")
        with open(path, "w") as f:
            f.write(pgn)
        print(f"result: {result} -> {path}")

    elif args.vs == "random":
        results = []
        for g in range(args.games):
            result, moves = play_random(net, args.reads, args.max_fullmoves, params=params)
            results.append(result)
            path = os.path.join(args.out, f"{name}_vs_random_{g}.pgn")
            with open(path, "w") as f:
                f.write(game_to_pgn(moves, result, name, "random"))
            print(f"game {g + 1}: {result} -> {path}")
        print(
            f"model vs random: wins={results.count('1-0')} draws={results.count('1/2-1/2')} "
            f"losses={results.count('0-1')} of {len(results)}"
        )

    else:
        for g in range(args.games):
            result, moves, _term = play_eval_game(
                net,
                net,
                num_reads=args.reads,
                max_fullmoves=args.max_fullmoves,
                white_params=params,
                black_params=params,
            )
            path = os.path.join(args.out, f"{name}_self_{g}.pgn")
            with open(path, "w") as f:
                f.write(game_to_pgn(moves, result, name, name))
            print(f"self game {g + 1}: {result} -> {path}")


if __name__ == "__main__":
    main()
