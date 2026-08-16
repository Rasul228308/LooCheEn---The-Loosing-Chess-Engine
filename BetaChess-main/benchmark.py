#!/usr/bin/env python
"""benchmark.py — arena benchmarks between checkpoints and search baselines.

Measures real playing strength (score rate) instead of relying on val loss.
Supports model-vs-model round-robins plus two per-model baselines:
  random   — random legal moves (absolute floor)
  zeroed   — the same model with the value head forced uniform (q=0), isolating
             the value head's marginal contribution to search strength.

Usage:
  python benchmark.py --ckpts model_data/current_net_trained8_iter0.pth.tar \
      model_data/current_net_trained8_iter5.pth.tar \
      model_data/current_net_trained8_iter10.pth.tar
  python benchmark.py --ckpts model_data/current_net_trained8_iter10.pth.tar --only-vs-baseline
"""

import argparse
import json
import multiprocessing as mp
import os
import random

import chess
import chess.variant
import torch
import torch.nn as nn

import encoding
from evaluation import load_net_from_checkpoint
from MCTS import UCT_search

DEFAULT_READS = 50
DEFAULT_GAMES = 200
DEFAULT_MAX_FULLMOVES = 120
RANDOM = "random"


class _ZeroValueNet(nn.Module):
    """Wraps a ChessNet with a uniform (q=0) value head to isolate policy-only search."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        policy, value, moves_left = self.net(x)
        uniform = torch.ones_like(value) / 3.0
        return policy, uniform, moves_left


def load_side(desc):
    """Resolve a side descriptor to a net, 'random', or a value-zeroed net."""
    if desc == RANDOM:
        return RANDOM
    if desc.startswith("zeroed:"):
        return _ZeroValueNet(load_net_from_checkpoint(desc[len("zeroed:") :]))
    return load_net_from_checkpoint(desc)


def pick_move(board, side, reads):
    if side == RANDOM:
        return random.choice(list(board.legal_moves))
    action, _ = UCT_search(board, reads, side, root=None, search_mode="eval")
    move = encoding.decode_action(action, board)
    if move not in board.legal_moves:
        move = random.choice(list(board.legal_moves))
    return move


def _outcome_result(board, max_fullmoves):
    try:
        outcome = board.outcome(claim_draw=True)
    except TypeError:
        outcome = board.outcome()
    if outcome is not None:
        return outcome.result()
    if board.fullmove_number > max_fullmoves:
        return "1/2-1/2"
    return None


def play_one_game(white, black, reads, max_fullmoves):
    board = chess.variant.AntichessBoard()
    result = None
    while result is None:
        side = white if board.turn == chess.WHITE else black
        board.push(pick_move(board, side, reads))
        result = _outcome_result(board, max_fullmoves)
    return result


def play_matchup(spec):
    """Play one matchup; spec = {a, b, games, reads, max_fullmoves}. Reports A's score rate."""
    side_a = load_side(spec["a"])
    side_b = load_side(spec["b"])
    games = int(spec["games"])
    reads = int(spec["reads"])
    max_fullmoves = int(spec["max_fullmoves"])
    a_score = 0.0
    a_wins = draws = b_wins = 0
    for i in range(games):
        a_is_white = i % 2 == 0
        white, black = (side_a, side_b) if a_is_white else (side_b, side_a)
        result = play_one_game(white, black, reads, max_fullmoves)
        a_won = (result == "1-0" and a_is_white) or (result == "0-1" and not a_is_white)
        b_won = (result == "0-1" and a_is_white) or (result == "1-0" and not a_is_white)
        a_score += 1.0 if a_won else (0.5 if result == "1/2-1/2" else 0.0)
        if a_won:
            a_wins += 1
        elif b_won:
            b_wins += 1
        else:
            draws += 1
    return {
        "a": spec["a"],
        "b": spec["b"],
        "games": games,
        "score_rate": round(a_score / games, 3),
        "a_wins": a_wins,
        "draws": draws,
        "b_wins": b_wins,
    }


def build_matchups(ckpts, only_baseline, reads, max_fullmoves):
    base = {"reads": reads, "max_fullmoves": max_fullmoves}
    specs = []
    if not only_baseline:
        for i in range(len(ckpts)):
            for j in range(i + 1, len(ckpts)):
                specs.append({**base, "a": ckpts[i], "b": ckpts[j]})
    for ckpt in ckpts:
        specs.append({**base, "a": ckpt, "b": RANDOM})
        specs.append({**base, "a": ckpt, "b": f"zeroed:{ckpt}"})
    return specs


def quick_benchmark(candidate_path, baseline_path, games, reads, max_fullmoves):
    """Single candidate-vs-baseline matchup (used by the pipeline per iteration)."""
    return play_matchup(
        {"a": candidate_path, "b": baseline_path, "games": games, "reads": reads, "max_fullmoves": max_fullmoves}
    )


def _short(path):
    return os.path.splitext(os.path.basename(path))[0]


def main():
    parser = argparse.ArgumentParser(description="Arena benchmarks between checkpoints and baselines.")
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES)
    parser.add_argument("--reads", type=int, default=DEFAULT_READS)
    parser.add_argument("--max-fullmoves", type=int, default=DEFAULT_MAX_FULLMOVES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only-vs-baseline", action="store_true")
    parser.add_argument("--out", default="benchmark_results.jsonl")
    args = parser.parse_args()

    for ckpt in args.ckpts:
        if not os.path.exists(ckpt):
            raise SystemExit(f"checkpoint not found: {ckpt}")

    specs = build_matchups(args.ckpts, args.only_vs_baseline, args.reads, args.max_fullmoves)
    games_per = max(2, args.games // len(specs))
    for spec in specs:
        spec["games"] = games_per
    print(f"{len(specs)} matchups x {games_per} games = {len(specs) * games_per} total, reads={args.reads}")
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        results = pool.map(play_matchup, specs)

    for r in sorted(results, key=lambda x: x["a"]):
        print(
            f"{_short(r['a']):42s} vs {_short(r['b']):22s} "
            f"score={r['score_rate']:.3f} ({r['a_wins']}/{r['draws']}/{r['b_wins']})"
        )
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")

    print(f"results appended to {args.out}")


if __name__ == "__main__":
    main()
