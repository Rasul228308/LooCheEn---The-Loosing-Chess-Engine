#!/usr/bin/env python
"""Screen candidate FENs for a strength-discriminating paired-opening eval suite.

Evidence-driven redesign of ``evaluation/openings/mini_suite.fen``. Three steps:

  collect:  build the candidate pool (self-play positions + the frozen
            search-quality suite + generated endgame races) -> JSONL.
  screen:   score every candidate by playing strong-vs-weak pairs at fixed
            reads (tau=0, deterministic) and keep only positions where the
            pair-score distribution is non-degenerate and strength-correlated
            (mean_pair >= threshold, spread across 1.0/2.0, median ply >= min).
  compose:  from the screened FENs, select a small balanced deterministic
            subset and write ``mini_suite.fen`` (v2).

Usage:
  python tools/screen_eval_suite.py collect   --out diagnostics/eval_pool.jsonl \\
      --selfplay-iters 104,108,112 --races 120 --max-pool 180
  python tools/screen_eval_suite.py screen   --pool diagnostics/eval_pool.jsonl \\
      --strong model_data/current_net_b8c128_iter114.pth.tar \\
      --weak   model_data/current_net_b8c128_iter64.pth.tar \\
      --reads 200 --pairs 20 --workers 4 --out diagnostics/eval_suite_screen.jsonl
  python tools/screen_eval_suite.py compose  --screen diagnostics/eval_suite_screen.jsonl \\
      --size 60 --out evaluation/openings/mini_suite.fen
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import chess
import chess.variant
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import encoding  # noqa: E402

SUITE_JSON = os.path.join(ROOT, "search_quality_suite.json")
SELFDATA_DIR = os.path.join(ROOT, "datasets")


# ---------------------------------------------------------------------------
# Pool collection
# ---------------------------------------------------------------------------


def _is_terminal(board):
    try:
        return board.outcome(claim_draw=True) is not None
    except TypeError:
        return board.outcome() is not None


def collect_selfplay_fens(iterations, per_iter=2, per_shard=600, min_pieces=4, max_pieces=24, max_legal=2):
    """Decode non-terminal, multi-move positions from self-play shards."""
    fens = set()
    for it in iterations:
        shards = sorted(glob.glob(os.path.join(SELFDATA_DIR, f"iter{it}", "dataset_cpu*.npz")))
        shards = [s for s in shards if "_partial_" not in s]
        for shard in shards[:per_iter]:
            with np.load(shard, allow_pickle=True) as d:
                states = d["states"]
            stride = max(1, len(states) // per_shard)
            for i in range(0, len(states), stride):
                try:
                    board = encoding.decode_board(states[i])
                except Exception:
                    continue
                if _is_terminal(board):
                    continue
                legal = list(board.legal_moves)
                if len(legal) < max_legal:
                    continue
                pc = sum(1 for sq in chess.SQUARES if board.piece_at(sq) is not None)
                if not (min_pieces <= pc <= max_pieces):
                    continue
                fens.add(board.fen())
    return fens


def collect_suite_fens():
    """The frozen reference-search suite (120 positions)."""
    with open(SUITE_JSON, encoding="utf-8") as f:
        data = json.load(f)
    return {p["fen"] for p in data.get("positions", [])}


def collect_race_fens(n, seed=7, min_pieces=3, max_pieces=10):
    """Random endgame 'race' positions in the v1 style (kings + few pieces)."""
    rng = np.random.RandomState(seed)
    fens = set()
    while len(fens) < n:
        pieces = {}
        occupied = set()
        for color in (True, False):  # chess.WHITE / chess.BLACK
            k = int(rng.choice(chess.SQUARES))
            if k in occupied:
                break
            pieces[k] = chess.Piece(chess.KING, color)
            occupied.add(k)
        else:
            # king guard: kings must not be adjacent (else illegal).
            wk = [sq for sq, p in pieces.items() if p.color][0]
            bk = [sq for sq, p in pieces.items() if not p.color][0]
            if chess.square_distance(wk, bk) < 2:
                continue
            extra = int(rng.randint(1, 4))
            for _ in range(extra):
                sq = int(rng.choice(chess.SQUARES))
                if sq in occupied:
                    continue
                color = bool(rng.choice([True, False]))
                ptype = chess.Piece(
                    int(
                        rng.choice(
                            [chess.PAWN, chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.QUEEN]
                        )
                    ),
                    color,
                )
                pieces[sq] = ptype
                occupied.add(sq)
            board = chess.variant.AntichessBoard()
            board.set_piece_map(pieces)
            board.turn = bool(rng.choice([True, False]))
            if _is_terminal(board):
                continue
            if len(list(board.legal_moves)) < 2:
                continue
            pc = sum(1 for sq in chess.SQUARES if board.piece_at(sq) is not None)
            if min_pieces <= pc <= max_pieces:
                fens.add(board.fen())
    return fens


def collect_pool(selfplay_iters, races, max_pool, selfplay_cap=200):
    selfplay = collect_selfplay_fens(selfplay_iters)
    suite = collect_suite_fens()
    race = collect_race_fens(races)
    pool = selfplay | suite | race
    # Deterministic ordering + source-tagged rows.
    rows = []
    for fen in sorted(pool):
        source = "selfplay" if fen in selfplay else ("suite" if fen in suite else "race")
        rows.append({"fen": fen, "source": source})
    # Cap deterministically: keep suite entirely, then a turn-balanced sample
    # of the rest (self-play first — that is where real tactics live).
    suite_rows = [r for r in rows if r["source"] == "suite"]
    selfplay_rows = [r for r in rows if r["source"] == "selfplay"]
    race_rows = [r for r in rows if r["source"] == "race"]
    selfplay_rows = _turn_balanced(selfplay_rows)[:selfplay_cap]
    n_others = max(0, max_pool - len(suite_rows) - len(selfplay_rows))
    race_rows = _turn_balanced(race_rows)[:n_others]
    return sorted(suite_rows + selfplay_rows + race_rows, key=lambda r: r["fen"])


def _turn_balanced(rows):
    whites = [r for r in rows if chess.variant.AntichessBoard(r["fen"]).turn == chess.WHITE]
    blacks = [r for r in rows if chess.variant.AntichessBoard(r["fen"]).turn == chess.BLACK]
    out = []
    i = j = 0
    while i < len(whites) or j < len(blacks):
        if i < len(whites):
            out.append(whites[i])
            i += 1
        if j < len(blacks):
            out.append(blacks[j])
            j += 1
    return out


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

_NETS = {}


def _load_nets(strong_path, weak_path):
    key = (strong_path, weak_path)
    if key not in _NETS:
        from evaluation.arena import load_net_from_checkpoint

        _NETS[key] = (load_net_from_checkpoint(strong_path), load_net_from_checkpoint(weak_path))
    return _NETS[key]


def _screen_one(task):
    fen, strong_path, weak_path, reads, n_pairs, source = task
    import chess.variant

    from evaluation.arena import play_eval_game, score_for_candidate

    strong, weak = _load_nets(strong_path, weak_path)
    board0 = chess.variant.AntichessBoard(fen)
    pair_scores = []
    all_plies = []
    term = Counter()
    # Eval is deterministic (tau=0, no noise, fixed seed): n_pairs is a cheap
    # stability check, not a sampling distribution. The discriminator is the
    # FIXED pair score (0/0.5/1/1.5/2) — strong's score across both colors.
    for _ in range(n_pairs):
        r1, m1, t1 = play_eval_game(
            strong, weak, num_reads=reads, max_fullmoves=120,
            start_board=board0, eval_temperature=0.0, temp_first_n_plies=0,
        )
        r2, m2, t2 = play_eval_game(
            weak, strong, num_reads=reads, max_fullmoves=120,
            start_board=board0, eval_temperature=0.0, temp_first_n_plies=0,
        )
        pair_scores.append(score_for_candidate(r1, chess.WHITE) + score_for_candidate(r2, chess.BLACK))
        all_plies += [len(m1), len(m2)]
        term[t1] += 1
        term[t2] += 1
    mean = float(np.mean(pair_scores)) if pair_scores else 0.0
    stable = bool(pair_scores) and all(abs(s - pair_scores[0]) < 1e-9 for s in pair_scores)
    return {
        "fen": fen,
        "source": source,
        "n_pairs": n_pairs,
        "pair_score": round(float(np.median(pair_scores)), 2) if pair_scores else 0.0,
        "mean_pair_score": round(mean, 4),
        "stable": stable,
        "median_plies": float(np.median(all_plies)) if all_plies else None,
        "min_plies": int(min(all_plies)) if all_plies else None,
        "max_plies": int(max(all_plies)) if all_plies else None,
        "termination": dict(term),
    }


def screen_pool(pool, strong_path, weak_path, reads, n_pairs, workers):
    import multiprocessing as mp

    tasks = [(r["fen"], strong_path, weak_path, reads, n_pairs, r["source"]) for r in pool]
    if workers and workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool_exec:
            results = pool_exec.map(_screen_one, tasks)
    else:
        results = [_screen_one(t) for t in tasks]
    return results


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _material_sig(fen):
    board = chess.variant.AntichessBoard(fen)
    sig = []
    for color in (chess.WHITE, chess.BLACK):
        for ptype in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            sig.append((color, ptype, len(board.pieces(ptype, color))))
    return tuple(sig)


def _rr_diverse(fens):
    """Round-robin across material-signature groups (deterministic)."""
    groups = defaultdict(list)
    for r in fens:
        groups[_material_sig(r["fen"])].append(r)
    order = sorted(groups, key=lambda s: (-len(groups[s]), s))
    out = []
    i = 0
    while order:
        g = order[i % len(order)]
        if groups[g]:
            out.append(groups[g].pop(0))
            i += 1
        if not groups[g]:
            order.remove(g)
            if not order:
                break
            i = i % len(order)
    return out


def compose_suite(screened, size, min_median_plies=8):
    """Select a balanced suite spanning fixed pair-score tiers.

    Eval is deterministic, so each FEN has ONE fixed strong-vs-weak pair score
    (0/0.5/1/1.5/2). Discrimination = the suite's cross-position spread: mix
    2.0s (strong beats weak both colors — the signal), 1.5s, a few hard 0.5s
    (future headroom), and 1.0s (neutral/first-mover — also headroom). 0.0s
    (strong reliably LOSES to weak) are anti-signal and excluded.
    """
    cands = [r for r in screened if r.get("stable") and (r.get("median_plies") or 0) >= min_median_plies]
    tiers = {0.5: [], 1.0: [], 1.5: [], 2.0: []}
    for r in cands:
        if r.get("pair_score", -1) in tiers:
            tiers[r["pair_score"]].append(r)

    sel = []
    sel += _rr_diverse(tiers[2.0])[: max(0, int(size * 0.50))]
    sel += _rr_diverse(tiers[1.5])[: max(0, int(size * 0.10))]
    sel += _rr_diverse(tiers[0.5])[:3]
    need = max(0, size - len(sel))
    sel += _rr_diverse(tiers[1.0])[:need]
    sel = sel[:size]
    sel.sort(key=lambda r: r["fen"])
    sel = _turn_balanced(sel)
    mean = float(np.mean([r["pair_score"] for r in sel])) if sel else 0.0
    return cands, sel, mean


def write_suite(selected, out_path, mean_strong):
    fen_lines = [r["fen"] for r in selected]
    body = "\n".join(fen_lines) + "\n"
    suite_hash = hashlib.sha256(body.encode()).hexdigest()[:16]
    header = (
        "# BetaChess AntiChess paired-opening eval suite v2 (evidence-screened).\n"
        "# One FEN per line; same FEN is played with colors swapped per pair (the\n"
        "# pair protocol already cancels first-mover/color bias).\n"
        "#\n"
        f"# suite_hash: {suite_hash}\n"
        f"# positions: {len(selected)}\n"
        "# Screening: iter114 (strong) vs iter64 (weak), reads=200, tau=0 (deterministic).\n"
        "# Each FEN has a fixed strong-vs-weak pair score; the suite spans 0.5-2.0 tiers\n"
        "# so it does not saturate as nets improve.\n"
        f"# Measured strong-vs-weak mean pair score on this suite: {mean_strong:.3f} (blind=1.0)\n"
        "# Sources: self-play (datasets/iter100-113), search_quality_suite.json, generated races.\n"
        "# Refresh every ~100-200 iterations or when discrimination saturates.\n"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header + body)
    return suite_hash


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--out", default="diagnostics/eval_pool.jsonl")
    pc.add_argument("--selfplay-iters", default="104,108,112")
    pc.add_argument("--races", type=int, default=120)
    pc.add_argument("--max-pool", type=int, default=180)

    ps = sub.add_parser("screen")
    ps.add_argument("--pool", required=True)
    ps.add_argument("--strong", required=True)
    ps.add_argument("--weak", required=True)
    ps.add_argument("--reads", type=int, default=200)
    ps.add_argument("--pairs", type=int, default=3, help="deterministic stability check (default 3)")
    ps.add_argument("--workers", type=int, default=4)
    ps.add_argument("--out", default="diagnostics/eval_suite_screen.jsonl")

    pco = sub.add_parser("compose")
    pco.add_argument("--screen", required=True)
    pco.add_argument("--size", type=int, default=60)
    pco.add_argument("--min-median-plies", type=int, default=8)
    pco.add_argument("--out", default="evaluation/openings/mini_suite.fen")

    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    if args.cmd == "collect":
        iters = [int(x) for x in args.selfplay_iters.split(",") if x]
        pool = collect_pool(iters, args.races, args.max_pool)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in pool:
                f.write(json.dumps(r) + "\n")
        print(f"pool: {len(pool)} FENs -> {args.out}")
        print("  by source:", dict(Counter(r['source'] for r in pool)))

    elif args.cmd == "screen":
        pool = _load_jsonl(args.pool)
        results = screen_pool(pool, args.strong, args.weak, args.reads, args.pairs, args.workers)
        results.sort(key=lambda r: r["fen"])
        with open(args.out, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        tiers = Counter(r["pair_score"] for r in results)
        print(f"screen: {len(results)} FENs -> {args.out}")
        print(f"  pair-score tier counts: {dict(sorted(tiers.items()))}")

    elif args.cmd == "compose":
        screened = _load_jsonl(args.screen)
        kept, selected, mean = compose_suite(screened, args.size, min_median_plies=args.min_median_plies)
        suite_hash = write_suite(selected, args.out, mean)
        tiers = Counter(r["pair_score"] for r in selected)
        print(f"compose: {len(kept)} stable candidates / {len(selected)} selected -> {args.out}")
        print(f"  suite_hash={suite_hash}  strong-vs-weak mean_pair={mean:.3f}")
        print(f"  selected tier mix: {dict(sorted(tiers.items()))}")


if __name__ == "__main__":
    main()
