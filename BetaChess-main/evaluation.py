#!/usr/bin/env python

import json
import math
import os

import chess
import chess.variant
import torch

import encoding
from beta_chess import ChessNet, get_device, load_model_checkpoint
from MCTS import UCT_search
import book_starts

DEVICE = get_device()


def load_net_from_checkpoint(path):
    net = ChessNet()
    net.to(DEVICE)
    net.eval()
    if not load_model_checkpoint(net, path, strict=True):
        raise RuntimeError(f"Could not load checkpoint {path}")
    return net


def _safe_outcome(board):
    try:
        result = board.outcome(claim_draw=True)
    except TypeError:
        result = board.outcome()
    return result


def play_eval_game(model_white, model_black, num_reads=128, max_fullmoves=120, 
                   start_board=None, verbose=False):
    board = start_board if start_board is not None else chess.variant.AntichessBoard()
    moves = []

    while _safe_outcome(board) is None and board.fullmove_number <= max_fullmoves:
        model = model_white if board.turn == chess.WHITE else model_black
        best_move, _ = UCT_search(
            board,
            num_reads,
            model,
            root=None,
            search_mode="eval",
        )
        decoded_move = encoding.decode_action(best_move, board)
        moves.append(decoded_move.uci())
        board.push(decoded_move)

        if verbose:
            print(board)
            print()

    outcome = _safe_outcome(board)
    result = outcome.result() if outcome is not None else "1/2-1/2"
    return result, moves


def game_to_pgn(moves, result, white_name, black_name):
    pgn_moves = []
    for i, uci in enumerate(moves):
        move_num = i // 2 + 1
        if i % 2 == 0:
            pgn_moves.append(f"{move_num}. {uci}")
        else:
            pgn_moves.append(uci)
    pgn_moves.append(result)
    
    pgn = (
        f'[Event "BetaChess Evaluation"]\n'
        f'[White "{white_name}"]\n'
        f'[Black "{black_name}"]\n'
        f'[Result "{result}"]\n'
        f'[Variant "Antichess"]\n'
        f'\n'
        f'{" ".join(pgn_moves)}\n'
    )
    return pgn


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
    pgn_dir=None,
    iteration=0,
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
        start_board, _ = book_starts.sample_book_board(iteration)
        candidate_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
        if candidate_color == chess.WHITE:
            result, moves = play_eval_game(
                candidate_net,
                baseline_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                start_board=start_board,
                verbose=verbose,
            )
        else:
            result, moves = play_eval_game(
                baseline_net,
                candidate_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                start_board=start_board,
                verbose=verbose,
            )

        if pgn_dir:
            os.makedirs(pgn_dir, exist_ok=True)
            white_name = "candidate" if candidate_color == chess.WHITE else "baseline"
            black_name = "baseline" if candidate_color == chess.WHITE else "candidate"
            pgn = game_to_pgn(moves, result, white_name, black_name)
            pgn_path = os.path.join(pgn_dir, f"iter{iteration}_game{game_idx}.pgn")
            with open(pgn_path, "w") as f:
                f.write(pgn)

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


def evaluate_candidate_sprt(
    candidate_net,
    baseline_net,
    min_games=50,
    max_games=200,
    num_reads=400,
    max_fullmoves=120,
    alpha=0.05,
    beta=0.05,
    elo1=15,
    promotion_score=0.55,
    verbose=False,
    pgn_dir=None,
    iteration=0,
):
    p0 = 0.50
    p1 = float(promotion_score)

    A = math.log((1.0 - beta) / alpha)
    B = math.log(beta / (1.0 - alpha))

    results = {
        "games": 0,
        "candidate_score": 0.0,
        "candidate_wins": 0,
        "baseline_wins": 0,
        "draws": 0,
        "game_results": [],
        "sprt_llr_history": [],
        "sprt_stop_reason": "",
    }

    print(
        f"[SPRT] H0:p={p0:.2f}  H1:p={p1:.2f}  "
        f"α={alpha}  β={beta}  elo1={elo1}  "
        f"min={min_games}  max={max_games}"
    )

    llr = 0.0
    total_score = 0.0
    games = 0

    while games < max_games:
        start_board, _ = book_starts.sample_book_board(iteration + games)
        candidate_color = chess.WHITE if games % 2 == 0 else chess.BLACK

        if candidate_color == chess.WHITE:
            result, moves = play_eval_game(
                candidate_net,
                baseline_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                start_board=start_board,
                verbose=verbose,
            )
        else:
            result, moves = play_eval_game(
                baseline_net,
                candidate_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                start_board=start_board,
                verbose=verbose,
            )

        if pgn_dir:
            os.makedirs(pgn_dir, exist_ok=True)
            white_name = "candidate" if candidate_color == chess.WHITE else "baseline"
            black_name = "baseline" if candidate_color == chess.WHITE else "candidate"
            pgn = game_to_pgn(moves, result, white_name, black_name)
            pgn_path = os.path.join(
                pgn_dir, f"iter{iteration}_game{games}.pgn"
            )
            with open(pgn_path, "w") as f:
                f.write(pgn)

        score = score_for_candidate(result, candidate_color)
        games += 1
        total_score += score

        results["games"] = games
        results["candidate_score"] = total_score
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

        score_rate = total_score / games
        llr = (
            total_score * math.log(p1 / p0)
            + (games - total_score) * math.log((1.0 - p1) / (1.0 - p0))
        )
        results["sprt_llr_history"].append(
            {"game": games, "llr": round(llr, 4), "score_rate": round(score_rate, 4)}
        )

        arrived = games >= min_games
        decided = arrived and (llr >= A or llr <= B)
        if games % 10 == 0 or decided:
            status = ""
            if arrived:
                if llr >= A:
                    status = " -> ACCEPT H1 (promote)"
                elif llr <= B:
                    status = " -> ACCEPT H0 (reject)"
                else:
                    status = " | continue..."
            else:
                status = " | (min games not reached)"
            print(
                f"  Game {games}: score={score_rate:.3f}  "
                f"LLR={llr:+.3f}{status}"
            )

        if decided:
            results["sprt_stop_reason"] = "ACCEPT_H1" if llr >= A else "ACCEPT_H0"
            break

    if results["games"] > 0:
        results["candidate_score_rate"] = total_score / games
    else:
        results["candidate_score_rate"] = 0.0

    if not results["sprt_stop_reason"]:
        results["sprt_stop_reason"] = "MAX_GAMES"

    results["promoted"] = results["candidate_score_rate"] >= float(promotion_score)

    return results


def evaluate_candidate_sprt_checkpoints(
    candidate_path,
    baseline_path,
    min_games=50,
    max_games=200,
    num_reads=400,
    max_fullmoves=120,
    alpha=0.05,
    beta=0.05,
    elo1=15,
    promotion_score=0.55,
    verbose=False,
    pgn_dir=None,
    iteration=0,
):
    candidate_net = load_net_from_checkpoint(candidate_path)
    baseline_net = load_net_from_checkpoint(baseline_path)
    results = evaluate_candidate_sprt(
        candidate_net,
        baseline_net,
        min_games=min_games,
        max_games=max_games,
        num_reads=num_reads,
        max_fullmoves=max_fullmoves,
        alpha=alpha,
        beta=beta,
        elo1=elo1,
        promotion_score=promotion_score,
        verbose=verbose,
        pgn_dir=pgn_dir,
        iteration=iteration,
    )
    results["candidate_path"] = candidate_path
    results["baseline_path"] = baseline_path
    results["promotion_score"] = promotion_score
    return results


def evaluate_candidate_checkpoints(
    candidate_path,
    baseline_path,
    num_games=20,
    num_reads=128,
    max_fullmoves=120,
    promotion_score=0.55,
    verbose=False,
    pgn_dir=None,
    iteration=0,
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
        pgn_dir=pgn_dir,
        iteration=iteration,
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
