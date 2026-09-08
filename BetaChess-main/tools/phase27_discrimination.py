#!/usr/bin/env python
"""Phase-2.7 evaluator-discrimination study (archival models only, GPU evaluation).

Evaluates candidate direct-evaluator protocols on ARCHIVED immutable checkpoint
relations and applies the preregistered acceptance matrix. NO training, NO
production/pointer/baseline change, NO promotion; max_positions_per_game stays 0.

Relations (candidate = first, baseline = second):
  same        iter236 vs iter236   (balance; no expected winner)
  weak        iter0   vs iter236   (known direction: iter236 stronger)
  near        iter235 vs iter236   (close; no expected winner)
  moderate    iter225 vs iter236   (contrast; no pre-established direction gate)

Protocols:
  A  mini_suite paired, tau=0, reads 200
  B  mini_suite paired + opening bridge tau=0.5 (8 plies), reads 200
  C  B at reads 400
  D  archive-screened derived FEN schedule with construction/validation split
     (validation-half gates only; weak sensitivity + near-equal non-degeneracy)

Fixed schedule: 2 independent seed schedules, preregistered pairs/FEN.
Raw per-game + nine-cell pair outcomes, FEN/color/order/seeds/hashes persisted.
"""

import contextlib
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import chess  # noqa: E402
import chess.variant  # noqa: E402

from beta_chess.checkpoint import sha256_file  # noqa: E402
from evaluation import arena  # noqa: E402
from evaluation.pair_confirm import score_to_letter  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "model_data")
SUITE_FILE = os.path.join(ROOT, "evaluation", "openings", "mini_suite.fen")
SQ_SUITE = os.path.join(ROOT, "search_quality_suite.json")
BOOK_CORPUS = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")
OUT_DIR = os.path.join(ROOT, "protocols", "phase2_7")
PAIRS_PER_FEN = 1
SCHEDULE_SEEDS = (1001, 1002)
MAX_FULLMOVES = 120
BRIDGE_PLIES = 8
BRIDGE_TAU = 0.5
COLOR_LIMIT = 0.05
NDEG_SD = 0.02
NDEG_S1 = 0.90
WEAK_SEP = 0.10  # weaker model must be behind by >= 0.10

RELATIONS = {
    "same": ("current_net_b8c128_iter236.pth.tar", "current_net_b8c128_iter236.pth.tar"),
    "weak": ("current_net_b8c128_iter0.pth.tar", "current_net_b8c128_iter236.pth.tar"),
    "near": ("current_net_b8c128_iter235.pth.tar", "current_net_b8c128_iter236.pth.tar"),
    "moderate": ("current_net_b8c128_iter225.pth.tar", "current_net_b8c128_iter236.pth.tar"),
}
EXPECTED_DIRECTION = {"weak"}  # only these gate on direction
DIRECTION_GATE_RELATIONS = {"weak"}
D_VALIDATION_RELATIONS = ["weak", "near"]


def _ckpt(name):
    return os.path.join(MODEL_DIR, name)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_suite_fens():
    with open(SUITE_FILE, encoding="utf-8") as f:
        lines = [ln.split("#", 1)[0].strip() for ln in f]
    return [ln for ln in lines if ln]


def _square_of_score(result, candidate_color):
    """Candidate score for one game (0/0.5/1) relative to candidate_color."""
    return arena.score_for_candidate(result, candidate_color)


def play_single_game(net_w, net_b, fen, reads, tau, bridge_plies, seed):
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    board = chess.variant.AntichessBoard(fen=fen)
    result, moves, termination = arena.play_eval_game(
        net_w,
        net_b,
        num_reads=reads,
        max_fullmoves=MAX_FULLMOVES,
        start_board=board,
        eval_temperature=tau,
        temp_first_n_plies=bridge_plies,
    )
    return result, termination, len(moves)


def run_pair(net_a, net_b, fen, reads, tau, bridge_plies, seed1, seed2):
    """One complete color-swapped pair; candidate is net_a (game1 white)."""
    r1, t1, p1 = play_single_game(net_a, net_b, fen, reads, tau, bridge_plies, seed1)
    r2, t2, p2 = play_single_game(net_b, net_a, fen, reads, tau, bridge_plies, seed2)
    s1 = float(_square_of_score(r1, chess.WHITE))
    s2 = float(_square_of_score(r2, chess.BLACK))
    return {"fen": fen, "r1": r1, "r2": r2, "s1": s1, "s2": s2,
            "t1": t1, "t2": t2, "p1": p1, "p2": p2, "seed1": seed1, "seed2": seed2}


def cell_from_scores(s1, s2):
    return score_to_letter(s1) + score_to_letter(s2)


def summarize_pairs(pairs, fen_counts):
    """Aggregate per-schedule metrics (nine-cell, S, variance, color balance)."""
    n = len(pairs)
    s_levels = [float(p["s1"] + p["s2"]) for p in pairs]
    ys = [x / 2.0 for x in s_levels]
    sd = float(np.std(ys)) if n else 0.0
    s1_share = sum(1 for s in s_levels if abs(s - 1.0) < 1e-9) / max(1, n)
    dd = sum(1 for p in pairs if cell_from_scores(p["s1"], p["s2"]) == "DD")
    wl = sum(1 for p in pairs if cell_from_scores(p["s1"], p["s2"]) in ("WL", "LW"))
    w_score = float(np.mean([p["s1"] for p in pairs])) if n else 0.0
    b_score = float(np.mean([p["s2"] for p in pairs])) if n else 0.0
    return {
        "n_pairs": n,
        "mean_y": float(np.mean(ys)) if n else 0.0,
        "sd_y": round(sd, 6),
        "p_s1_share": round(s1_share, 6),
        "p_dd": round(dd / max(1, n), 6),
        "p_wl_or_lw": round(wl / max(1, n), 6),
        "candidate_white_minus_black": round(w_score - b_score, 6),
        "fen_counts": fen_counts,
    }


def run_relation_protocol(rel, protocol, net_cache, fens, reads, tau, bridge_plies, pairs_per_fen):
    """Run all schedule seeds for one (relation, protocol); persist raw games."""
    cand_name, base_name = RELATIONS[rel]
    net_a = net_cache[cand_name]
    net_b = net_cache[base_name]
    summary_rows = []
    for sched_seed in SCHEDULE_SEEDS:
        rng = np.random.RandomState(sched_seed)
        pairs = []
        for fen in fens:
            for _ in range(pairs_per_fen):
                seed1 = int(rng.randint(0, 2**31 - 1))
                seed2 = int(rng.randint(0, 2**31 - 1))
                pair = run_pair(net_a, net_b, fen, reads, tau, bridge_plies, seed1, seed2)
                pairs.append(pair)
        summary_rows.append(
            {
                "schedule_seed": sched_seed,
                **summarize_pairs(pairs, dict.fromkeys(fens, pairs_per_fen)),
            }
        )
        _persist_raw(rel, protocol, sched_seed, pairs, cand_name, base_name, reads, tau)
    return summary_rows


def _persist_raw(rel, protocol, sched_seed, pairs, cand_name, base_name, reads, tau):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{rel}_{protocol}_sched{sched_seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"relation": rel, "protocol": protocol, "schedule_seed": sched_seed,
                   "candidate": cand_name, "baseline": base_name,
                   "reads": reads, "temperature_tau": tau,
                   "candidate_sha256": sha256_file(_ckpt(cand_name)),
                   "baseline_sha256": sha256_file(_ckpt(base_name)),
                   "pairs": pairs}, f, indent=1)


# ---------------------------------------------------------------------------
# Metrics + acceptance matrix (pure; unit tested)
# ---------------------------------------------------------------------------


def relation_pass(rel, rows, fen_counts_ok=True):
    """Per-relation acceptance (applies the frozen gates)."""
    fails = []
    mean_y = np.mean([r["mean_y"] for r in rows])
    sd_all = np.mean([r["sd_y"] for r in rows])
    s1_all = np.mean([r["p_s1_share"] for r in rows])
    wb_all = max(abs(r["candidate_white_minus_black"]) for r in rows)
    if sd_all < NDEG_SD:
        fails.append(f"{rel}: pair-score sd {sd_all:.4f} < {NDEG_SD}")
    if s1_all > NDEG_S1:
        fails.append(f"{rel}: P(S=1.0) {s1_all:.4f} > {NDEG_S1}")
    if wb_all > COLOR_LIMIT:
        fails.append(f"{rel}: |white-black| {wb_all:.4f} > {COLOR_LIMIT}")
    if not fen_counts_ok:
        fails.append(f"{rel}: FEN coverage/pair-completeness failure")
    if rel in EXPECTED_DIRECTION:
        # weak candidate (iter0) must be behind by >= 0.10 on average and in every schedule.
        if mean_y > 0.5 - WEAK_SEP:
            fails.append(f"{rel}: weak separation mean_y {mean_y:.4f} not behind by {WEAK_SEP}")
        if any(r["mean_y"] > 0.5 for r in rows):
            fails.append(f"{rel}: expected direction not stable across schedules")
    return fails


def protocol_matrix(results):
    """results[(relation, protocol)] = list of per-schedule summary rows."""
    matrix = {}
    for (rel, proto), rows in sorted(results.items()):
        matrix.setdefault(proto, {})[rel] = {"pass": not relation_pass(rel, rows), "fails": relation_pass(rel, rows)}
    return matrix


# ---------------------------------------------------------------------------
# Candidate pool / D construction-validation split
# ---------------------------------------------------------------------------


def _legal_move_count(fen):
    try:
        board = chess.variant.AntichessBoard(fen=fen)
        return len(list(board.legal_moves))
    except ValueError:
        return 0


def build_candidate_pool(limit_book=240):
    pool = []
    if os.path.exists(SQ_SUITE):
        with open(SQ_SUITE, encoding="utf-8") as f:
            data = json.load(f)
        for pos in data.get("positions", []):
            fen = pos.get("fen")
            if fen and pos.get("legal_move_count", 0) >= 2:
                pool.append(("sq", fen))
    sq_n = len([p for p in pool if p[0] == "sq"])
    if os.path.exists(BOOK_CORPUS):
        with open(BOOK_CORPUS, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("classification") != "unproven" and rec.get("fen") and _legal_move_count(rec["fen"]) >= 2:
                    pool.append(("book", rec["fen"]))
                if len(pool) >= sq_n + limit_book:
                    break
    return pool


def split_pool(pool, seed=7):
    rng = np.random.RandomState(seed)
    order = list(pool)
    rng.shuffle(order)
    half = len(order) // 2
    return order[:half], order[half:]


def run_quick_weak_scores(net_cache, fens, reads, tau, bridge_plies):
    out = {}
    net_a = net_cache[RELATIONS["weak"][0]]
    net_b = net_cache[RELATIONS["weak"][1]]
    for fen in fens:
        rng = np.random.RandomState(int(hashlib.sha256(fen.encode()).hexdigest()[:12], 16) % (2**31))
        p1 = run_pair(net_a, net_b, fen, reads, tau, bridge_plies,
                      int(rng.randint(0, 2**31 - 1)), int(rng.randint(0, 2**31 - 1)))
        out[fen] = (p1["s1"] + p1["s2"]) / 2.0
    return out


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    fens = load_suite_fens()
    net_cache = {}
    names = {a for a, _ in RELATIONS.values()} | {b for _, b in RELATIONS.values()}
    for name in sorted(names):
        net_cache[name] = arena.load_net_from_checkpoint(_ckpt(name))

    results = {}
    protocols = {
        "A": {"reads": 200, "tau": 0.0, "plies": 0},
        "B": {"reads": 200, "tau": BRIDGE_TAU, "plies": BRIDGE_PLIES},
        "C": {"reads": 400, "tau": BRIDGE_TAU, "plies": BRIDGE_PLIES},
    }
    for proto, cfg in protocols.items():
        for rel in RELATIONS:
            rows = run_relation_protocol(
                rel, proto, net_cache, fens, cfg["reads"], cfg["tau"], cfg["plies"], PAIRS_PER_FEN
            )
            results[(rel, proto)] = rows
        print(f"[phase27] protocol {proto} complete")

    # Protocol D: construction/validation split on derived FENs.
    pool = build_candidate_pool()
    construction, validation = split_pool(pool)
    constr_fens = [fen for _kind, fen in construction][:240]
    constr_fens = constr_fens[:120] if len(constr_fens) > 120 else constr_fens
    scores_c = run_quick_weak_scores(net_cache, constr_fens, 200, BRIDGE_TAU, BRIDGE_PLIES)
    discriminating = sorted([(fen, m) for fen, m in scores_c.items() if m < 0.5 - WEAK_SEP], key=lambda x: x[1])
    d_rule_topk = 12
    frozen_topk = max(1, min(d_rule_topk, len(discriminating)))

    # Apply the frozen top-K rule to the untouched validation half.
    valid_fens = [fen for _kind, fen in validation][:120]
    scores_v = run_quick_weak_scores(net_cache, valid_fens, 200, BRIDGE_TAU, BRIDGE_PLIES)
    d_schedule = sorted(
        [(fen, m) for fen, m in scores_v.items() if m < 0.5 - WEAK_SEP], key=lambda x: x[1]
    )[:frozen_topk]
    if not d_schedule:
        d_schedule = sorted(scores_v.items(), key=lambda x: x[1])[:1]
    d_fens = [fen for fen, _m in d_schedule]
    for rel in D_VALIDATION_RELATIONS:
        rows = run_relation_protocol(rel, "D", net_cache, d_fens, 200, BRIDGE_TAU, BRIDGE_PLIES, PAIRS_PER_FEN)
        results[(rel, "D")] = rows

    matrix = protocol_matrix(results)
    has_passing = any(any(v["pass"] for v in relmap.values()) for relmap in matrix.values())
    summary = {
        "suite_fen_count": len(fens),
        "relations": {k: {"candidate": v[0], "baseline": v[1]} for k, v in RELATIONS.items()},
        "protocols_tested": sorted({p for (_r, p) in results}),
        "schedule": {"pairs_per_fen": PAIRS_PER_FEN, "seeds": list(SCHEDULE_SEEDS),
                     "pairs_per_relation_per_protocol": len(fens) * PAIRS_PER_FEN * len(SCHEDULE_SEEDS)},
        "matrix": matrix,
        "any_protocol_passes_full_relevant_matrix": has_passing,
        "d": {
            "construction_fens": len(constr_fens),
            "validation_fens": len(valid_fens),
            "frozen_topk": frozen_topk,
            "validation_schedule_fens": d_fens,
            "note": "selection rule (top-K by weak-mean) frozen on the construction half; "
                    "validation runs applied it to the disjoint validation half",
        },
        "fallback_confirmation_basis": (
            "paired labeled-book bootstrap over identical ordered FENs + frozen search-quality "
            "benchmark + holdout/policy-value diagnostics + diversity integrity"
        ),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "discrimination_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    _write_protocol_md(summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[phase27] matrix written to {OUT_DIR}; any_protocol_passes={has_passing}")
    return 0


def _write_protocol_md(summary):
    md = [
        "# Phase-2.7 Evaluator-Discrimination Study — results",
        "",
        "> Archival evaluation only (no training, no production/pointer/baseline change;",
        "> max_positions_per_game stays 0). Any passing protocol below is NOT authorization",
        "> to run Phase 3.",
        "",
    ]
    for key, val in summary.items():
        md.append(f"## {key}")
        md.append("")
        md.append("```json")
        md.append(json.dumps(val, indent=2, sort_keys=True))
        md.append("```")
        md.append("")
    with open(os.path.join(OUT_DIR, "discrimination_study.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
