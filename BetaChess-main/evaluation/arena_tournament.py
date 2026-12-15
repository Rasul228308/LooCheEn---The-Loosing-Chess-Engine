#!/usr/bin/env python3
"""Concurrent multi-model arena with paired openings and a Bradley-Terry fit.

Defaults (agent-chosen, status "proposed" in docs/NUMERICAL_DECISIONS.md):
150 distinct 8-ply openings sampled with seed 235 from VALIDATION games,
400 reads, 4 worker processes, 1000 within-pairing bootstrap resamples.
Every opening is played with both colours, so 150 openings = 300 games per
pairing.  Openings are deduplicated by FEN and reject any line that reaches a
position with one legal move (including the start position); no line is forced.

SPRT is unchanged: H0 = 0 Elo, H1 = 8 Elo, alpha = beta = 0.05, LLR bounds
A = log((1-beta)/alpha), B = log(beta/(1-alpha)).  The fit is anchored at
iter235 = 0 and the reported CI is a percentile interval over opening pairs.

Usage:
    python -m evaluation.arena_tournament \
        --model full1=model_data/full1_iter1.pth.tar \
        --model iter235=model_data/current_net_b8c128_iter235.pth.tar \
        --pairing full1:iter235 --out diagnostics/logs/arena_tournament.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import chess
import chess.variant
import numpy as np

from beta_chess import ChessNet, get_device, load_model_checkpoint
from evaluation.arena import play_eval_game

DEFAULT_OPENINGS = 150
DEFAULT_READS = 400
DEFAULT_WORKERS = 4
DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 235
DEFAULT_MAX_FULLMOVES = 120
OPENING_PLIES = 8
TAU = 0.5
TEMP_PLIES = 8
ALPHA = BETA = 0.05
ELO0, ELO1 = 0.0, 8.0
VALIDATION_DEFAULT = (
    "datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB/validation.jsonl.gz"
)
ANCHOR = "iter235"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _line_flags(moves):
    """Return (legal, forced, end_fen) after replaying ``moves``.

    ``forced`` is true when any position before a move, or the final position,
    has exactly one legal move.  Such lines are excluded from the opening set.
    """
    board = chess.variant.AntichessBoard()
    for uci in moves:
        if board.legal_moves.count() <= 1:
            return False, True, board.fen()
        try:
            board.push(chess.Move.from_uci(uci))
        except ValueError:
            return False, True, board.fen()
    forced = board.legal_moves.count() <= 1
    return True, forced, board.fen()


def sample_validation_openings(path, count=DEFAULT_OPENINGS, seed=DEFAULT_SEED):
    """Sample distinct, non-forced 8-ply openings from VALIDATION positions.

    Only rows with ``split == "validation"`` and ``ply == 9`` are considered;
    their ``opening_prefix_8`` is the played 8-ply sequence and ``fen`` is the
    position after it.  Candidates are deduplicated by the replayed FEN and
    sorted before the seeded draw, so the result does not depend on file order.
    """
    candidates = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") != "validation" or row.get("ply") != 9:
                continue
            moves = str(row.get("opening_prefix_8", "")).split()
            if len(moves) != OPENING_PLIES:
                continue
            legal, forced, fen = _line_flags(moves)
            if not legal or forced:
                continue
            if fen not in candidates:
                candidates[fen] = {
                    "fen": fen,
                    "moves": moves,
                    "game_id": row.get("game_id"),
                }
    ordered = [candidates[k] for k in sorted(candidates)]
    if len(ordered) < count:
        raise ValueError(
            f"only {len(ordered)} distinct non-forced validation openings in {path}; need {count}"
        )
    rng = np.random.RandomState(seed)
    picked = np.sort(rng.choice(len(ordered), size=count, replace=False))
    return [ordered[int(i)] for i in picked]


def wilson_interval(rate, n, z=1.96):
    """Wilson score interval for a rate in [0, 1]."""
    if n <= 0:
        return [0.0, 1.0]
    denom = 1.0 + z * z / n
    centre = (rate + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(rate * (1.0 - rate) / n + z * z / (4.0 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def elo_from_score(rate):
    """Elo difference implied by a score rate; ``None`` for a clean 0 or 1."""
    if rate is None or rate <= 0.0 or rate >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / rate - 1.0)


def elo_interval_from_wilson(rate, n):
    lo, hi = wilson_interval(rate, n)
    return [elo_from_score(lo), elo_from_score(hi)]


def _sprt_bounds():
    p0 = 1.0 / (1.0 + 10.0 ** (-ELO0 / 400.0))
    p1 = 1.0 / (1.0 + 10.0 ** ((ELO0 - ELO1) / 400.0))
    return p0, p1, math.log((1.0 - BETA) / ALPHA), math.log(BETA / (1.0 - ALPHA))


def _sprt_summary(total_score, games):
    p0, p1, a_bound, b_bound = _sprt_bounds()
    llr = total_score * math.log(p1 / p0) + (games - total_score) * math.log((1.0 - p1) / (1.0 - p0))
    if llr >= a_bound:
        outcome = "accept_h1"
    elif llr <= b_bound:
        outcome = "accept_h0"
    else:
        outcome = "inconclusive"
    return {
        "elo0": ELO0,
        "elo1": ELO1,
        "alpha": ALPHA,
        "beta": BETA,
        "p0": round(p0, 6),
        "p1": round(p1, 6),
        "A": round(a_bound, 6),
        "B": round(b_bound, 6),
        "llr": round(llr, 6),
        "outcome": outcome,
    }


def _replay_king_flags(moves, fen):
    """Return (king promotion played, king promotion available)."""
    board = chess.variant.AntichessBoard(fen=fen)
    played = False
    available = False
    for uci in moves:
        if any(m.promotion == chess.KING for m in board.generate_legal_moves()):
            available = True
        if uci.endswith("k"):
            played = True
        board.push(chess.Move.from_uci(uci))
    return played, available


def _bucket(records, flag):
    rows = [r for r in records if r[flag]]
    wins = sum(1 for r in rows if r["candidate_score"] == 1.0)
    draws = sum(1 for r in rows if r["candidate_score"] == 0.5)
    losses = len(rows) - wins - draws
    return {
        "games": len(rows),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "candidate_score_rate": (wins + 0.5 * draws) / len(rows) if rows else None,
    }


def _empty_side_stats():
    return {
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


def _add_side_stats(dst, src):
    if not src:
        return
    for key in dst:
        dst[key] += src.get(key, 0)


def summarize_pairing(records, candidate, baseline):
    """Aggregate one pairing: W/D/L, Wilson/Elo CI, SPRT and king buckets."""
    games = len(records)
    if games == 0:
        raise ValueError("cannot summarize an empty pairing")
    total = sum(r["candidate_score"] for r in records)
    rate = total / games
    by_opening = {}
    for r in records:
        by_opening.setdefault(r["opening"], []).append(r["candidate_score"])
    pair_scores = [sum(v) / len(v) for v in by_opening.values()]
    pair_rate = float(np.mean(pair_scores))
    wins = sum(1 for r in records if r["candidate_score"] == 1.0)
    draws = sum(1 for r in records if r["candidate_score"] == 0.5)
    losses = games - wins - draws
    terminations = {}
    side_stats = {"candidate": _empty_side_stats(), "baseline": _empty_side_stats()}
    for r in records:
        terminations[r["termination"]] = terminations.get(r["termination"], 0) + 1
        stats = r.get("game_stats") or {}
        cand_color = r.get("candidate_color", "white")
        base_color = "black" if cand_color == "white" else "white"
        _add_side_stats(side_stats["candidate"], stats.get(cand_color))
        _add_side_stats(side_stats["baseline"], stats.get(base_color))
    for name in ("candidate", "baseline"):
        agg = side_stats[name]
        moves = agg.pop("moves")
        agg["moves"] = moves
        agg["seconds_per_move"] = agg["seconds"] / moves if moves else None
        agg["nn_evals_per_move"] = agg["inferences"] / moves if moves else None
        agg["forced_chain_steps_per_game"] = agg["forced_chain_steps"] / games if games else None
        agg["proven_wins_per_game"] = agg["proven_wins"] / games if games else None
        agg["proven_losses_per_game"] = agg["proven_losses"] / games if games else None
    return {
        "candidate": candidate,
        "baseline": baseline,
        "games": games,
        "pairs": len(pair_scores),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "candidate_score": total,
        "candidate_score_rate": rate,
        "wilson_95_games": wilson_interval(rate, games),
        "pair_score_rate": pair_rate,
        "wilson_95_pairs": wilson_interval(pair_rate, len(pair_scores)),
        "elo_estimate": elo_from_score(rate),
        "elo_ci_95_pairs": elo_interval_from_wilson(pair_rate, len(pair_scores)),
        "sprt": _sprt_summary(total, games),
        "king_games_played": _bucket(records, "king_promotion_played"),
        "king_games_available": _bucket(records, "king_promotion_available"),
        "termination_counts": dict(sorted(terminations.items())),
        "candidate_search_stats": side_stats["candidate"],
        "baseline_search_stats": side_stats["baseline"],
        "game_results": records,
    }


def fit_bradley_terry(records, anchor=ANCHOR, max_iter=200, tol=1e-10):
    """Maximum-likelihood Bradley-Terry Elo fit, with ``anchor`` fixed at 0.

    A draw counts as half a win, so the binomial likelihood accepts scores
    0, 0.5 or 1.  Returns ``{model: elo}``.
    """
    models = sorted({r["white"] for r in records} | {r["black"] for r in records})
    if anchor not in models:
        raise ValueError(f"anchor {anchor!r} not present in games: {models}")
    index = {m: i for i, m in enumerate(models)}
    free = [i for i, m in enumerate(models) if m != anchor]
    rating = np.zeros(len(models), dtype=np.float64)
    k = math.log(10.0) / 400.0

    def log_likelihood(r):
        total = 0.0
        for rec in records:
            rw = r[index[rec["white"]]]
            rb = r[index[rec["black"]]]
            p = 1.0 / (1.0 + 10.0 ** ((rb - rw) / 400.0))
            total += rec["score"] * math.log(max(p, 1e-15)) + (1.0 - rec["score"]) * math.log(max(1.0 - p, 1e-15))
        return total

    if not free:
        return {models[0]: 0.0}

    current_ll = log_likelihood(rating)
    for _ in range(max_iter):
        grad = np.zeros(len(models), dtype=np.float64)
        info = np.zeros((len(models), len(models)), dtype=np.float64)
        for rec in records:
            iw = index[rec["white"]]
            ib = index[rec["black"]]
            p = 1.0 / (1.0 + 10.0 ** ((rating[ib] - rating[iw]) / 400.0))
            resid = rec["score"] - p
            grad[iw] += k * resid
            grad[ib] -= k * resid
            w = k * k * p * (1.0 - p)
            info[iw, iw] += w
            info[ib, ib] += w
            info[iw, ib] -= w
            info[ib, iw] -= w
        sub = info[np.ix_(free, free)] + np.eye(len(free)) * 1e-9
        delta = np.linalg.solve(sub, grad[free])
        step = 1.0
        improved = False
        for _ in range(30):
            trial = rating.copy()
            for pos, i in enumerate(free):
                trial[i] += step * delta[pos]
            trial_ll = log_likelihood(trial)
            if trial_ll >= current_ll:
                rating = trial
                current_ll = trial_ll
                improved = True
                break
            step *= 0.5
        if not improved or float(np.max(np.abs(step * delta))) < tol:
            break
    return {m: float(rating[index[m]]) for m in models}


def bootstrap_elo(records, anchor=ANCHOR, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED):
    """Percentile bootstrap over opening pairs, stratified by pairing."""
    units = {}
    for rec in records:
        units.setdefault((rec["pairing"], rec["opening"]), []).append(rec)
    by_pairing = {}
    for (pairing, _opening), rows in units.items():
        by_pairing.setdefault(pairing, []).append(rows)
    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(n_boot):
        sample = []
        for pairing in sorted(by_pairing):
            pool = by_pairing[pairing]
            picks = rng.randint(0, len(pool), size=len(pool))
            for j in picks:
                sample.extend(pool[int(j)])
        samples.append(fit_bradley_terry(sample, anchor=anchor))
    models = sorted(samples[0]) if samples else []
    out = {}
    for model in models:
        values = np.asarray([s[model] for s in samples if model in s], dtype=np.float64)
        if values.size == 0:
            out[model] = {"elo": None, "ci95": [None, None]}
            continue
        out[model] = {
            "elo": float(np.mean(values)),
            "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        }
    return out


def _model_result(records, model):
    wins = draws = losses = 0
    for r in records:
        if r["white"] == model:
            score = r["score"]
        elif r["black"] == model:
            score = 1.0 - r["score"]
        else:
            continue
        if score == 1.0:
            wins += 1
        elif score == 0.5:
            draws += 1
        else:
            losses += 1
    games = wins + draws + losses
    return {
        "model": model,
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": (wins + 0.5 * draws) / games if games else None,
    }


# Worker globals.  A spawn context is used so CUDA is never forked.
_WORKER_NETS = {}


def _worker_init(threads):
    import torch

    torch.set_num_threads(max(1, int(threads)))


def _get_net(path, device):
    net = _WORKER_NETS.get(path)
    if net is None:
        net = ChessNet()
        net.to(device)
        net.eval()
        if not load_model_checkpoint(net, path, strict=True):
            raise RuntimeError(f"Could not load checkpoint {path}")
        _WORKER_NETS[path] = net
    return net


def _play_task(task):
    import torch

    seed = int(task["seed"])
    seed32 = seed % (2**32)
    np.random.seed(seed32)
    torch.manual_seed(seed32)
    device = get_device()
    white = _get_net(task["white_path"], device)
    black = _get_net(task["black_path"], device)
    game_stats = {}
    result, moves, termination = play_eval_game(
        white,
        black,
        num_reads=task["reads"],
        max_fullmoves=task["max_fullmoves"],
        start_board=chess.variant.AntichessBoard(fen=task["fen"]),
        eval_temperature=TAU,
        temp_first_n_plies=TEMP_PLIES,
        white_params=task.get("white_params"),
        black_params=task.get("black_params"),
        white_reads=task.get("white_reads"),
        black_reads=task.get("black_reads"),
        stats_out=game_stats,
        forced_root_fast_path=bool(task.get("forced_root_fast_path")),
    )
    if result == "1/2-1/2":
        white_score = 0.5
    elif result == "1-0":
        white_score = 1.0
    else:
        white_score = 0.0
    candidate_is_white = task["candidate"] == task["white_name"]
    candidate_score = white_score if candidate_is_white else 1.0 - white_score
    king_played, king_available = _replay_king_flags(moves, task["fen"])
    return {
        "pairing": task["pairing"],
        "candidate": task["candidate"],
        "baseline": task["baseline"],
        "opening": task["opening"],
        "white": task["white_name"],
        "black": task["black_name"],
        "candidate_color": "white" if candidate_is_white else "black",
        "score": white_score,
        "candidate_score": candidate_score,
        "result": result,
        "termination": termination,
        "plies": len(moves),
        "moves": moves,
        "start_fen": task["fen"],
        "king_promotion_played": king_played,
        "king_promotion_available": king_available,
        "game_stats": game_stats,
        "seed": seed,
    }


def _parse_model(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("--model must be NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("--model must be NAME=PATH")
    return name, path


def _parse_pairing(value):
    if ":" not in value:
        raise argparse.ArgumentTypeError("--pairing must be CANDIDATE:BASELINE")
    candidate, baseline = value.split(":", 1)
    if not candidate or not baseline or candidate == baseline:
        raise argparse.ArgumentTypeError("--pairing must be CANDIDATE:BASELINE with distinct models")
    return candidate, baseline


def run_tournament(
    models,
    pairings,
    openings,
    reads=DEFAULT_READS,
    workers=DEFAULT_WORKERS,
    max_fullmoves=DEFAULT_MAX_FULLMOVES,
    bootstrap=DEFAULT_BOOTSTRAP,
    seed=DEFAULT_SEED,
    forced_chain_models=(),
    mcts_solver_models=(),
    max_forced_chain=64,
    candidate_reads=None,
    baseline_reads=None,
    candidate_value_bias=(0.0, 0.0),
    candidate_value_q_zero=False,
    seeds_per_pair=1,
    forced_root_fast_path=False,
):
    """Play every pairing over the same openings with colour-swapped pairs."""
    from search.common import _mcts_params

    base_params = _mcts_params(None)
    engine_params = {}
    for name in models:
        p = dict(base_params)
        p["forced_chain"] = name in forced_chain_models
        p["mcts_solver"] = name in mcts_solver_models
        p["max_forced_chain"] = int(max_forced_chain)
        engine_params[name] = p
    for candidate, baseline in pairings:
        engine_params[candidate] = dict(engine_params[candidate])
        engine_params[candidate]["value_calibration_bias"] = list(candidate_value_bias)
        engine_params[candidate]["value_q_zero"] = bool(candidate_value_q_zero)
        engine_params[baseline] = dict(base_params)
        engine_params[baseline]["forced_chain"] = baseline in forced_chain_models
        engine_params[baseline]["mcts_solver"] = baseline in mcts_solver_models
        engine_params[baseline]["max_forced_chain"] = int(max_forced_chain)
    cand_reads = int(candidate_reads or reads)
    base_reads = int(baseline_reads or reads)
    tasks = []
    for candidate, baseline in pairings:
        for opening_idx, opening in enumerate(openings):
            for color_idx in (0, 1):
                for seed_idx in range(max(1, int(seeds_per_pair))):
                    if color_idx == 0:
                        white_name, black_name = candidate, baseline
                    else:
                        white_name, black_name = baseline, candidate
                    seed_material = (f"{candidate}:{baseline}:{opening_idx}:"
                                     f"{color_idx}:{seed_idx}:{seed}")
                    game_seed = int(hashlib.sha256(seed_material.encode()).hexdigest()[:12], 16)
                    tasks.append(
                        {
                            "pairing": f"{candidate}:{baseline}",
                            "candidate": candidate,
                            "baseline": baseline,
                            "opening": opening_idx,
                            "white_name": white_name,
                            "black_name": black_name,
                            "white_path": models[white_name],
                            "black_path": models[black_name],
                            "fen": opening["fen"],
                            "reads": reads,
                            "white_reads": cand_reads if white_name == candidate else base_reads,
                            "black_reads": cand_reads if black_name == candidate else base_reads,
                            "white_params": engine_params[white_name],
                            "black_params": engine_params[black_name],
                            "max_fullmoves": max_fullmoves,
                            "seed": game_seed,
                            "seed_idx": seed_idx,
                            "forced_root_fast_path": bool(forced_root_fast_path),
                        }
                    )

    started = time.time()
    records = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, workers), initializer=_worker_init, initargs=(1,)) as pool:
        for done, record in enumerate(pool.imap_unordered(_play_task, tasks, chunksize=1), start=1):
            records.append(record)
            if done % 20 == 0 or done == len(tasks):
                elapsed = time.time() - started
                print(
                    f"[arena] {done}/{len(tasks)} games  {elapsed:.1f}s  "
                    f"{done / elapsed * 3600.0:.0f} games/h",
                    flush=True,
                )
    wall = time.time() - started
    return records, wall


def _write_result(result, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return _sha256_file(out_path)


def combine_outputs(paths, bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, anchor=ANCHOR):
    """Merge per-pairing tournament files and refit the cross-model Elo table.

    ``anchor`` names the model fixed at Elo 0; full2/full3 chains do not
    contain iter235, so the caller can anchor at the chain's base model.
    """
    payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    records = []
    pairing_rows = []
    models = {}
    openings = None
    wall = 0.0
    for payload in payloads:
        for name, spec in payload["models"].items():
            previous = models.get(name)
            if previous is not None and previous["sha256"] != spec["sha256"]:
                raise ValueError(f"model {name!r} has different checkpoints across inputs")
            models[name] = spec
        if openings is None:
            openings = payload["openings"]
        elif payload["openings"] != openings:
            raise ValueError("inputs used different opening sets")
        for pairing in payload["pairings"]:
            pairing_rows.append({k: v for k, v in pairing.items() if k != "game_results"})
            records.extend(pairing["game_results"])
        wall += float(payload["meta"]["wall_seconds"])
    bt = fit_bradley_terry(records, anchor=anchor)
    boot = bootstrap_elo(records, anchor=anchor, n_boot=bootstrap, seed=seed)
    model_rows = []
    for model in sorted(bt):
        row = _model_result(records, model)
        row["elo"] = bt[model]
        row["elo_ci95"] = boot.get(model, {}).get("ci95", [None, None])
        model_rows.append(row)
    first_meta = payloads[0]["meta"]
    return {
        "meta": {
            "tool": "evaluation/arena_tournament.py --combine",
            "openings": len(openings),
            "games_per_pairing": len(openings) * 2,
            "reads": first_meta["reads"],
            "workers": first_meta["workers"],
            "max_fullmoves": first_meta["max_fullmoves"],
            "temperature_tau": TAU,
            "temperature_first_n_plies": TEMP_PLIES,
            "sprt": {"elo0": ELO0, "elo1": ELO1, "alpha": ALPHA, "beta": BETA},
            "bootstrap_resamples": bootstrap,
            "seed": seed,
            "anchor": anchor,
            "validation": first_meta["validation"],
            "wall_seconds": wall,
            "games": len(records),
            "games_per_hour": len(records) / wall * 3600.0 if wall > 0 else None,
            "inputs": [str(p) for p in paths],
        },
        "models": dict(sorted(models.items())),
        "openings": openings,
        "pairings": pairing_rows,
        "elo_table": model_rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=_parse_model, metavar="NAME=PATH")
    parser.add_argument("--pairing", action="append", type=_parse_pairing, metavar="CAND:BASE")
    parser.add_argument("--openings", type=int, default=DEFAULT_OPENINGS)
    parser.add_argument("--reads", type=int, default=DEFAULT_READS)
    parser.add_argument("--candidate-reads", type=int, default=None,
                        help="reads for the Candidate engine (default: --reads)")
    parser.add_argument("--baseline-reads", type=int, default=None,
                        help="reads for the Baseline engine (default: --reads)")
    parser.add_argument("--forced-chain", action="append", default=[], metavar="NAME",
                        help="enable forced_chain for this --model NAME (repeatable)")
    parser.add_argument("--mcts-solver", action="append", default=[], metavar="NAME",
                        help="enable mcts_solver for this --model NAME (repeatable)")
    parser.add_argument("--max-forced-chain", type=int, default=64)
    parser.add_argument("--candidate-value-bias", default="0,0",
                        help="bias-only calibration b0,b1 added to value logits for Candidate")
    parser.add_argument("--candidate-value-q-zero", action="store_true",
                        help="force q=0 for Candidate (value ablation)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--max-fullmoves", type=int, default=DEFAULT_MAX_FULLMOVES)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds-per-pair", type=int, default=1,
                        help="games per opening per colour (2 => 600 games)")
    parser.add_argument("--forced-root-fast-path", action="store_true",
                        help="arena-only: play a 1-legal-move root with 0 reads")
    parser.add_argument("--validation", default=VALIDATION_DEFAULT)
    parser.add_argument("--combine", action="store_true", help="merge per-pairing outputs, no games")
    parser.add_argument("--input", action="append", default=[], metavar="JSON")
    parser.add_argument("--anchor", default=ANCHOR, help="model fixed at Elo 0 when combining")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.combine:
        if not args.input:
            parser.error("--combine needs at least one --input JSON")
        result = combine_outputs(
            args.input, bootstrap=args.bootstrap, seed=args.seed, anchor=args.anchor
        )
        digest = _write_result(result, args.out)
        print(f"[arena] combined {len(args.input)} inputs into {args.out} sha256={digest}", flush=True)
        return result

    if not args.model or not args.pairing:
        parser.error("--model and --pairing are required unless --combine is used")
    models = dict(args.model)
    for name, path in models.items():
        if not os.path.isfile(path):
            parser.error(f"model {name}: no such file {path}")
    for candidate, baseline in args.pairing:
        for name in (candidate, baseline):
            if name not in models:
                parser.error(f"pairing {candidate}:{baseline} uses unknown model {name}")
    for name in list(args.forced_chain) + list(args.mcts_solver):
        if name not in models:
            parser.error(f"flag target {name} is not a --model NAME")

    openings = sample_validation_openings(args.validation, args.openings, args.seed)
    games_per_pairing = args.openings * 2 * max(1, int(args.seeds_per_pair))
    print(f"[arena] {len(openings)} distinct non-forced openings, "
          f"{games_per_pairing} games per pairing", flush=True)
    records, wall = run_tournament(
        models,
        args.pairing,
        openings,
        reads=args.reads,
        workers=args.workers,
        max_fullmoves=args.max_fullmoves,
        bootstrap=args.bootstrap,
        seed=args.seed,
        forced_chain_models=set(args.forced_chain),
        mcts_solver_models=set(args.mcts_solver),
        max_forced_chain=args.max_forced_chain,
        candidate_reads=args.candidate_reads,
        baseline_reads=args.baseline_reads,
        candidate_value_bias=tuple(float(x) for x in args.candidate_value_bias.split(",")),
        candidate_value_q_zero=args.candidate_value_q_zero,
        seeds_per_pair=args.seeds_per_pair,
        forced_root_fast_path=args.forced_root_fast_path,
    )

    pairing_rows = []
    for candidate, baseline in args.pairing:
        subset = [r for r in records if r["candidate"] == candidate and r["baseline"] == baseline]
        pairing_rows.append(summarize_pairing(subset, candidate, baseline))
        row = pairing_rows[-1]
        elo = row["elo_estimate"]
        print(
            f"[arena] {candidate} vs {baseline}: {row['wins']}/{row['draws']}/{row['losses']} "
            f"score={row['candidate_score_rate']:.4f} elo={elo if elo is None else round(elo, 1)} "
            f"LLR={row['sprt']['llr']:+.3f} {row['sprt']['outcome']}",
            flush=True,
        )

    bt = {}
    boot = {}
    if ANCHOR in models:
        bt = fit_bradley_terry(records)
        boot = bootstrap_elo(records, n_boot=args.bootstrap, seed=args.seed)
    else:
        print(f"[arena] no {ANCHOR} in this pairing; cross-model Elo table deferred to --combine", flush=True)
    model_rows = []
    for model in sorted(bt):
        row = _model_result(records, model)
        row["elo"] = bt[model]
        row["elo_ci95"] = boot.get(model, {}).get("ci95", [None, None])
        model_rows.append(row)

    result = {
        "meta": {
            "tool": "evaluation/arena_tournament.py",
            "openings": len(openings),
            "games_per_pairing": len(openings) * 2,
            "reads": args.reads,
            "workers": args.workers,
            "max_fullmoves": args.max_fullmoves,
            "temperature_tau": TAU,
            "temperature_first_n_plies": TEMP_PLIES,
            "sprt": {"elo0": ELO0, "elo1": ELO1, "alpha": ALPHA, "beta": BETA},
            "bootstrap_resamples": args.bootstrap,
            "seed": args.seed,
            "anchor": ANCHOR,
            "validation": args.validation,
            "wall_seconds": wall,
            "games": len(records),
            "games_per_hour": len(records) / wall * 3600.0 if wall > 0 else None,
        },
        "models": {
            name: {"path": path, "sha256": _sha256_file(path)} for name, path in sorted(models.items())
        },
        "openings": openings,
        "pairings": pairing_rows,
        "elo_table": model_rows,
    }
    out_path = Path(args.out)
    digest = _write_result(result, out_path)
    print(f"[arena] wrote {out_path} sha256={digest}", flush=True)
    print(f"[arena] {len(records)} games in {wall:.1f}s = {len(records) / wall * 3600.0:.0f} games/h", flush=True)
    return result


if __name__ == "__main__":
    main()
