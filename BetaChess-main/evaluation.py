#!/usr/bin/env python

import json
import os

import chess
import chess.variant
import torch

import encoding
from beta_chess import ChessNet, load_model_checkpoint
from MCTS import UCT_search

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_net_from_checkpoint(path):
    net = ChessNet()
    net.to(DEVICE)
    net.eval()
    if not load_model_checkpoint(net, path, strict=True):
        raise RuntimeError(f"Could not load checkpoint {path}")
    return net


def play_eval_game(model_white, model_black, num_reads=128, max_fullmoves=120, verbose=False):
    board = chess.variant.AntichessBoard()

    while board.outcome(claim_draw=True) is None and board.fullmove_number <= max_fullmoves:
        model = model_white if board.turn == chess.WHITE else model_black
        best_move, _ = UCT_search(
            board,
            num_reads,
            model,
            root=None,
            search_mode="eval",
        )
        decoded_move = encoding.decode_action(best_move, board)
        board.push(decoded_move)

        if verbose:
            print(board)
            print()

    outcome = board.outcome(claim_draw=True)
    return outcome.result() if outcome is not None else "1/2-1/2"


def score_for_candidate(result, candidate_color):
    if result == "1/2-1/2":
        return 0.5
    candidate_won = (
        result == "1-0" and candidate_color == chess.WHITE
    ) or (
        result == "0-1" and candidate_color == chess.BLACK
    )
    return 1.0 if candidate_won else 0.0


def evaluate_candidate(
    candidate_net,
    baseline_net,
    num_games=20,
    num_reads=128,
    max_fullmoves=120,
    verbose=False,
):
    results = {
        "games": 0,
        "candidate_score": 0.0,
        "candidate_wins": 0,
        "baseline_wins": 0,
        "draws": 0,
        "game_results": [],
    }

    for game_idx in range(num_games):
        candidate_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
        if candidate_color == chess.WHITE:
            result = play_eval_game(
                candidate_net,
                baseline_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                verbose=verbose,
            )
        else:
            result = play_eval_game(
                baseline_net,
                candidate_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                verbose=verbose,
            )

        score = score_for_candidate(result, candidate_color)
        results["games"] += 1
        results["candidate_score"] += score
        results["game_results"].append(
            {
                "result": result,
                "candidate_color": "white" if candidate_color == chess.WHITE else "black",
                "candidate_score": score,
            }
        )

        if score == 1.0:
            results["candidate_wins"] += 1
        elif score == 0.0:
            results["baseline_wins"] += 1
        else:
            results["draws"] += 1

    if results["games"] > 0:
        results["candidate_score_rate"] = results["candidate_score"] / results["games"]
    else:
        results["candidate_score_rate"] = 0.0

    return results


def promotion_passed(results, promotion_score):
    if int(results.get("games", 0)) <= 0:
        return False
    return float(results.get("candidate_score_rate", 0.0)) >= float(promotion_score)


def evaluate_candidate_checkpoints(
    candidate_path,
    baseline_path,
    num_games=20,
    num_reads=128,
    max_fullmoves=120,
    promotion_score=0.55,
    verbose=False,
):
    candidate_net = load_net_from_checkpoint(candidate_path)
    baseline_net = load_net_from_checkpoint(baseline_path)
    results = evaluate_candidate(
        candidate_net,
        baseline_net,
        num_games=num_games,
        num_reads=num_reads,
        max_fullmoves=max_fullmoves,
        verbose=verbose,
    )
    results["candidate_path"] = candidate_path
    results["baseline_path"] = baseline_path
    results["promotion_score"] = promotion_score
    results["promoted"] = promotion_passed(results, promotion_score)
    return results


def append_promotion_log(path, record):
    if not path:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as out:
        out.write(json.dumps(record, sort_keys=True) + "\n")
