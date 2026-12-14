#!/usr/bin/env python

import json
import math
import os
import time

import chess
import chess.variant
import numpy as np

import encoding
from beta_chess import ChessNet, get_device, load_model_checkpoint
from data_generation import book_starts
from search.mcts import UCT_search, get_policy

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


def _classify_termination(board, outcome, moves):
    """Termination reason for a finished eval game — never a generic 'draw'.

    Audit E: every game must carry one explicit termination reason so draw
    adjudication (threefold/fifty/75-move/insufficient-material) is never
    conflated with a decisive-but-long game or the max_fullmoves cap.
    ``outcome is None`` means the max_fullmoves cap fired (game still
    playable). ``VARIANT_WIN`` is attributed to the winner (the side that
    eliminated ALL of its own pieces — capturing the opponent's last piece
    hands the win to the opponent).
    """
    if outcome is None:
        return "max_fullmove_cap"
    if outcome.termination == chess.Termination.VARIANT_WIN:
        return "variant_win_white" if outcome.winner is chess.WHITE else "variant_win_black"
    return outcome.termination.name.lower()


def play_eval_game(
    model_white,
    model_black,
    num_reads=128,
    max_fullmoves=120,
    start_board=None,
    verbose=False,
    eval_temperature=0.5,
    temp_first_n_plies=8,
    white_params=None,
    black_params=None,
    white_reads=None,
    black_reads=None,
    stats_out=None,
    forced_root_fast_path=False,
):
    """Play a single evaluation game.

    Opening-temperature bridge (2026-08-28 arena repair): applies temperature
    ``eval_temperature`` only while ``len(moves) < temp_first_n_plies`` (first
    N plies / 4 full moves). After that, argmax (tau=0). Dirichlet root noise
    is already OFF in eval mode (gated in both native and legacy search backends).
    This breaks the deterministic-mirror White-wins-everything artifact while
    keeping late-game resolution deterministic.
    """
    board = start_board.copy() if start_board is not None else chess.variant.AntichessBoard()
    moves = []
    tau = float(eval_temperature)
    if stats_out is not None:
        stats_out.clear()
        for side in ("white", "black"):
            stats_out[side] = {
                "moves": 0,
                "seconds": 0.0,
                "inferences": 0,
                "tt_hits": 0,
                "tt_policy_hits": 0,
                "forced_chain_steps": 0,
                "forced_root_shortcuts": 0,
                "reads_on_reused_root": 0,
                "proven_wins": 0,
                "proven_losses": 0,
                "reads_saved": 0,
            }

    while _safe_outcome(board) is None and board.fullmove_number <= max_fullmoves:
        model = model_white if board.turn == chess.WHITE else model_black
        params = white_params if board.turn == chess.WHITE else black_params
        reads = (white_reads if board.turn == chess.WHITE else black_reads) or num_reads
        if forced_root_fast_path:
            _legal = list(board.legal_moves)
            if len(_legal) == 1:
                # Arena-only fast path (F6b): a single legal move needs no
                # search and costs zero reads.
                forced = _legal[0]
                if stats_out is not None:
                    side = "white" if board.turn == chess.WHITE else "black"
                    dst = stats_out[side]
                    dst["moves"] += 1
                    dst["forced_root_shortcuts"] += 1
                    dst["reads_saved"] += int(reads)
                moves.append(forced.uci())
                board.push(forced)
                if verbose:
                    print(board)
                    print()
                continue
        _t0 = time.perf_counter()
        best_move, root = UCT_search(
            board,
            reads,
            model,
            root=None,
            search_mode="eval",
            params=params,
        )
        _elapsed = time.perf_counter() - _t0
        if stats_out is not None:
            side = "white" if board.turn == chess.WHITE else "black"
            dst = stats_out[side]
            dst["moves"] += 1
            dst["seconds"] += _elapsed
            timings = root.last_timings
            dst["inferences"] += int(timings.get("inference_count", 0))
            dst["tt_hits"] += int(timings.get("tt_hits", 0))
            dst["tt_policy_hits"] += int(timings.get("tt_policy_hits", 0))
            dst["forced_chain_steps"] += root.forced_chain_steps
            dst["forced_root_shortcuts"] += root.forced_root_shortcuts
            dst["reads_on_reused_root"] += root.reads_on_reused_root
            dst["proven_wins"] += root.proven_wins
            dst["proven_losses"] += root.proven_losses
        policy = get_policy(root)
        plies_played = len(moves)

        if tau > 1e-6 and plies_played < temp_first_n_plies:
            legal_moves = encoding.legal_action_indices(board)
            legal_probs = np.asarray(policy[legal_moves], dtype=np.float64)
            if float(legal_probs.sum()) <= 0.0:
                legal_probs = np.full(len(legal_moves), 1.0 / len(legal_moves))
            else:
                legal_probs = legal_probs / legal_probs.sum()
            scaled = np.power(legal_probs, 1.0 / tau)
            scaled_sum = float(scaled.sum())
            scaled = np.full(len(legal_moves), 1.0 / len(legal_moves)) if scaled_sum <= 0.0 else scaled / scaled_sum
            selected = int(np.random.choice(legal_moves, p=scaled))
        else:
            selected = best_move

        decoded_move = encoding.decode_action(selected, board)
        moves.append(decoded_move.uci())
        board.push(decoded_move)

        if verbose:
            print(board)
            print()

    outcome = _safe_outcome(board)
    # The max_fullmoves cap fired if outcome is None (position still playable).
    result = outcome.result() if outcome is not None else "1/2-1/2"
    termination = _classify_termination(board, outcome, moves)
    return result, moves, termination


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
        f"\n"
        f"{' '.join(pgn_moves)}\n"
    )
    return pgn


def score_for_candidate(result, candidate_color):
    if result == "1/2-1/2":
        return 0.5
    candidate_won = (result == "1-0" and candidate_color == chess.WHITE) or (
        result == "0-1" and candidate_color == chess.BLACK
    )
    return 1.0 if candidate_won else 0.0


def _load_paired_fen_suite(fen_path):
    """Load a FEN suite file (one FEN per line, ignoring # comments/blanks).

    Used for Phase B paired-opening protocol: each pair of games reads the
    same FEN with colors swapped, eliminating opening-position bias.
    Returns a list of FEN strings, or None if the file is absent/empty.
    """
    if not fen_path or not os.path.isfile(fen_path):
        return None
    fens = []
    with open(fen_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Strip inline '#' comments, keep only the leading token(s) = the FEN.
            token = line.split("#", 1)[0].strip()
            if token:
                fens.append(token)
    if not fens:
        return None
    print(f"Loaded {len(fens)} paired-opening FENs from {fen_path}")
    return fens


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
    pgn_games = []

    # Arena repair (2026-08-28): read eval temperature & opening-suite config.
    from config import load_config
    e_cfg = load_config().evaluation
    eval_tau = getattr(e_cfg, "eval_temperature", 0.5)
    temp_plies = getattr(e_cfg, "eval_temperature_first_n_plies", 8)
    paired_fen_path = getattr(e_cfg, "paired_openings_fen", None)
    paired_fen_tau = getattr(e_cfg, "paired_opening_tau", 0.0)
    fen_suite = _load_paired_fen_suite(paired_fen_path) if paired_fen_path else None

    rng = np.random.RandomState(iteration)
    for game_idx in range(num_games):
        # Phase B: paired FEN suite — each pair of games uses the same FEN
        # with colors swapped, eliminating opening bias.
        if fen_suite:
            if game_idx % 2 == 0:
                _pair_fen = rng.choice(fen_suite)
            start_board = chess.variant.AntichessBoard(fen=_pair_fen)
            fen = _pair_fen
            # Use tau=0 for the FEN suite (deterministic); suite replaces the
            # temperature bridge once working.
            game_tau = paired_fen_tau
        else:
            # Phase A: opening-temperature bridge — sample from book_starts
            # (currently disabled, falls back to initial position), apply τ.
            start_board, _ = book_starts.sample_book_board(iteration)
            fen = start_board.fen() if start_board is not None else None
            game_tau = eval_tau

        candidate_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
        if candidate_color == chess.WHITE:
            result, moves, termination = play_eval_game(
                candidate_net,
                baseline_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                start_board=start_board,
                verbose=verbose,
                eval_temperature=game_tau,
                temp_first_n_plies=temp_plies if not fen_suite else 0,
            )
        else:
            result, moves, termination = play_eval_game(
                baseline_net,
                candidate_net,
                num_reads=num_reads,
                max_fullmoves=max_fullmoves,
                start_board=start_board,
                verbose=verbose,
                eval_temperature=game_tau,
                temp_first_n_plies=temp_plies if not fen_suite else 0,
            )

        if pgn_dir:
            white_name = "candidate" if candidate_color == chess.WHITE else "baseline"
            black_name = "baseline" if candidate_color == chess.WHITE else "candidate"
            pgn_games.append(game_to_pgn(moves, result, white_name, black_name))

        score = score_for_candidate(result, candidate_color)
        results["games"] += 1
        results["candidate_score"] += score
        results["game_results"].append(
            {
                "result": result,
                "termination_reason": termination,
                "plies": len(moves),
                "candidate_color": "white" if candidate_color == chess.WHITE else "black",
                "candidate_score": score,
                "start_fen": fen if fen else (start_board.fen() if start_board is not None else None),
                "seed": iteration,
                "temperature_tau": game_tau,
                "plies_with_temperature": temp_plies if not fen_suite else 0,
                "moves": moves,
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

    if pgn_dir and pgn_games:
        os.makedirs(pgn_dir, exist_ok=True)
        with open(os.path.join(pgn_dir, f"iter{iteration}_eval.pgn"), "w", encoding="utf-8") as f:
            f.write("\n".join(pgn_games))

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
    elo0=0.0,
    elo1=8.0,
    verbose=False,
    pgn_dir=None,
    iteration=0,
    evaluator_version="sprt_v2_pair_complete",
):
    """Elo-corrected, pair-complete SPRT between two nets.

    Fixes over the pre-v2 implementation (2026-08-28 audit):
      - Hypotheses come from Elo, not a score rate: p0 = 1/(1+10^(-elo0/400)),
        p1 = 1/(1+10^((elo0-elo1)/400)) — the old code hardcoded p0=0.50 and
        p1=promotion_score, so ``elo1`` was only printed, never used.
      - ``promoted`` is ACCEPT_H1 only (the old code decided by raw
        score_rate >= promotion_score regardless of the SPRT outcome, so
        ACCEPT_H0 / MAX_GAMES could still return promoted=True).
      - Pair-complete stopping: max_games is the budget of RAW games =
        max_pairs = max_games // 2 color-swapped pairs (same FEN, both
        colors). The accept/reject boundary is only checked after a pair
        completes; the test never stops mid-pair. MAX_GAMES = inconclusive
        (a real third outcome, not a promote).
      - Per-pair outcomes are logged for a later pentanomial refinement
        (pair independence caveat documented in DEVELOPMENT_PLAN).
    """
    p0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    p1 = 1.0 / (1.0 + 10.0 ** ((elo0 - elo1) / 400.0))

    A = math.log((1.0 - beta) / alpha)
    B = math.log(beta / (1.0 - alpha))
    max_pairs = max(1, int(max_games) // 2)

    results = {
        "games": 0,
        "candidate_score": 0.0,
        "candidate_wins": 0,
        "baseline_wins": 0,
        "draws": 0,
        "game_results": [],
        "sprt_llr_history": [],
        "sprt_stop_reason": "",
        "outcome": "inconclusive",
        "p0": round(p0, 6),
        "p1": round(p1, 6),
        "elo0": float(elo0),
        "elo1": float(elo1),
        "max_pairs": max_pairs,
        "pair_outcomes": [],
        "reads": num_reads,
        "seed": iteration,
        "evaluator_version": evaluator_version,
    }

    print(
        f"[SPRT] H0:p={p0:.4f}  H1:p={p1:.4f}  alpha={alpha}  beta={beta}  "
        f"elo0={elo0}  elo1={elo1}  min={min_games}  max_pairs={max_pairs}"
    )

    # Arena repair (2026-08-28): eval temperature + paired FEN suite
    from config import load_config

    e_cfg = load_config().evaluation
    eval_tau = getattr(e_cfg, "eval_temperature", 0.5)
    temp_plies = getattr(e_cfg, "eval_temperature_first_n_plies", 8)
    paired_fen_path = getattr(e_cfg, "paired_openings_fen", None)
    paired_fen_tau = getattr(e_cfg, "paired_opening_tau", 0.0)
    fen_suite = _load_paired_fen_suite(paired_fen_path) if paired_fen_path else None
    results["fen_suite"] = paired_fen_path
    results["suite_hash"] = (
        _sha1_of_file(paired_fen_path) if paired_fen_path and os.path.isfile(paired_fen_path) else None
    )
    results["temperature_tau"] = paired_fen_tau if fen_suite else eval_tau
    sprng = np.random.RandomState(iteration * 1009)

    llr = 0.0
    total_score = 0.0
    games = 0
    pgn_games = []

    for pair_idx in range(max_pairs):
        if fen_suite:
            fen = sprng.choice(fen_suite)
            start_board = chess.variant.AntichessBoard(fen=fen)
            game_tau = paired_fen_tau
        else:
            # One book board per PAIR so both colors share the opening.
            start_board, _ = book_starts.sample_book_board(iteration + pair_idx)
            fen = start_board.fen() if start_board is not None else None
            game_tau = eval_tau
        # Opening-temperature bridge: when the FEN suite is deterministic
        # (paired_opening_tau=0.0) and no temperature is applied, both nets
        # play identical mirrored games -> every pair is 1-1 and the arena
        # is blind (the White-30/30 artifact). Apply the first-N-ply
        # temperature inside the suite too whenever tau > 0.
        tp = temp_plies if (not fen_suite or paired_fen_tau > 0) else 0
        pair_scores = []

        for color_idx in (0, 1):
            candidate_color = chess.WHITE if color_idx == 0 else chess.BLACK

            if candidate_color == chess.WHITE:
                result, moves, termination = play_eval_game(
                    candidate_net,
                    baseline_net,
                    num_reads=num_reads,
                    max_fullmoves=max_fullmoves,
                    start_board=start_board,
                    verbose=verbose,
                    eval_temperature=game_tau,
                    temp_first_n_plies=tp,
                )
            else:
                result, moves, termination = play_eval_game(
                    baseline_net,
                    candidate_net,
                    num_reads=num_reads,
                    max_fullmoves=max_fullmoves,
                    start_board=start_board,
                    verbose=verbose,
                    eval_temperature=game_tau,
                    temp_first_n_plies=tp,
                )

            if pgn_dir:
                white_name = "candidate" if candidate_color == chess.WHITE else "baseline"
                black_name = "baseline" if candidate_color == chess.WHITE else "candidate"
                pgn_games.append(game_to_pgn(moves, result, white_name, black_name))

            score = score_for_candidate(result, candidate_color)
            games += 1
            total_score += score
            pair_scores.append(score)

            results["games"] = games
            results["candidate_score"] = total_score
            results["game_results"].append(
                {
                    "result": result,
                    "termination_reason": termination,
                    "plies": len(moves),
                    "candidate_color": "white" if candidate_color == chess.WHITE else "black",
                    "candidate_score": score,
                    "start_fen": fen if fen else (start_board.fen() if start_board is not None else None),
                    "seed": iteration,
                    "temperature_tau": game_tau,
                    "plies_with_temperature": tp,
                    "pair": pair_idx + 1,
                    "moves": moves,
                }
            )

            if score == 1.0:
                results["candidate_wins"] += 1
            elif score == 0.0:
                results["baseline_wins"] += 1
            else:
                results["draws"] += 1

            score_rate = total_score / games
            llr = total_score * math.log(p1 / p0) + (games - total_score) * math.log((1.0 - p1) / (1.0 - p0))
            results["sprt_llr_history"].append(
                {"game": games, "llr": round(llr, 4), "score_rate": round(score_rate, 4)}
            )

        # Pair complete: record it, then (and only then) check the boundary.
        results["pair_outcomes"].append(
            {
                "pair": pair_idx + 1,
                "outcome": f"{pair_scores[0]}-{pair_scores[1]}",
                "score": sum(pair_scores),
            }
        )
        arrived = games >= min_games
        if arrived and (llr >= A or llr <= B):
            results["sprt_stop_reason"] = "ACCEPT_H1" if llr >= A else "ACCEPT_H0"
            status = " -> ACCEPT H1 (promote)" if llr >= A else " -> ACCEPT H0 (reject)"
            print(f"  Pair {pair_idx + 1}: score={score_rate:.3f}  LLR={llr:+.3f}{status}")
            break

        if (pair_idx + 1) % 5 == 0 or pair_idx + 1 == max_pairs:
            status = " | continue..." if arrived else " | (min games not reached)"
            print(f"  Pair {pair_idx + 1}: score={score_rate:.3f}  LLR={llr:+.3f}{status}")

    if results["games"] > 0:
        results["candidate_score_rate"] = total_score / games
    else:
        results["candidate_score_rate"] = 0.0

    if not results["sprt_stop_reason"]:
        results["sprt_stop_reason"] = "MAX_GAMES"
    results["outcome"] = {
        "ACCEPT_H1": "accept_h1",
        "ACCEPT_H0": "accept_h0",
    }.get(results["sprt_stop_reason"], "inconclusive")

    # Decoupled decision: promoted ONLY on ACCEPT_H1. ACCEPT_H0 = rejected,
    # MAX_GAMES = inconclusive — the raw score rate is logged, not decisive.
    results["promoted"] = results["sprt_stop_reason"] == "ACCEPT_H1"

    if pgn_dir and pgn_games:
        os.makedirs(pgn_dir, exist_ok=True)
        with open(os.path.join(pgn_dir, f"iter{iteration}_sprt.pgn"), "w", encoding="utf-8") as f:
            f.write("\n".join(pgn_games))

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
    elo0=0.0,
    elo1=8.0,
    promotion_score=0.55,
    verbose=False,
    pgn_dir=None,
    iteration=0,
    evaluator_version="sprt_v2_pair_complete",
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
        elo0=elo0,
        elo1=elo1,
        verbose=verbose,
        pgn_dir=pgn_dir,
        iteration=iteration,
        evaluator_version=evaluator_version,
    )
    results["candidate_path"] = candidate_path
    results["baseline_path"] = baseline_path
    # Logged for provenance only — the SPRT decision ignores promotion_score.
    results["promotion_score"] = promotion_score
    results["candidate_hash"] = _sha1_of_file(candidate_path)
    results["baseline_hash"] = _sha1_of_file(baseline_path)
    return results


def _sha1_of_file(path):
    """Content hash of a checkpoint for the evaluation metadata (provenance)."""
    import hashlib

    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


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
