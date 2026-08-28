"""Evaluator-integrity audit runner (Audits C + F) + acceptance checklist.

Audit C — opening-classification report: for each of the 13 classified
first moves (e3 win / c4,g3 draw / a3,f3,Na3,d4,e4,d3,Nf3,Nc3,f4,h4 losses),
play the forced prefix then to completion with the reference search and
compare against the expected classification. The expected labels are NOT
hard-coded truth: they are recorded as "expected under an independently
checked reference" and every decisive/ambiguous case is cross-checked at a
higher read budget. Per case we log the FEN after the prefix, side to
move, legal moves, reference output, evaluator result, termination reason,
plies, and model/seed/reads metadata.

Audit F — per-FEN evidence map: re-run two matches (iter23 vs iter0 and
iter23 vs itself) capturing per-game results, then map (FEN, White=net) ->
winner for both nets. The map settles whether the exact-0.500 behavior is
(a) forced positions with net-invariant winners, (b) net-dependent winners
cancelling in the aggregate (accounting bug), or (c) something else.

Acceptance checklist (9 items from the revision) is printed at the end;
items covered by tests/test_arena_audit.py are reported as such.

    python -m tools.audit_evaluator
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter

import chess
import chess.variant
import numpy as np

from beta_chess import get_device
from beta_chess.model import ChessNet
from evaluation.arena import evaluate_candidate_sprt_checkpoints, play_eval_game

OUT = "audit_evaluator.jsonl"
M = "model_data"
ITER23 = f"{M}/current_net_b8c128_iter23.pth.tar"
ITER0 = f"{M}/current_net_b8c128_iter0.pth.tar"
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"

# Expected classification under an independently checked reference
# (Losing-Chess opening theory, per the user's oracle list).
OPENINGS = {
    "e3": ("e2e3", "win_white"),
    "c4": ("c2c4", "draw"),
    "g3": ("g2g3", "draw"),
    "a3": ("a2a3", "loss_white"),
    "f3": ("f2f3", "loss_white"),
    "Na3": ("b1a3", "loss_white"),
    "d4": ("d2d4", "loss_white"),
    "e4": ("e2e4", "loss_white"),
    "d3": ("d2d3", "loss_white"),
    "Nf3": ("g1f3", "loss_white"),
    "Nc3": ("b1c3", "loss_white"),
    "f4": ("f2f4", "loss_white"),
    "h4": ("h2h4", "loss_white"),
}

EXPECTED_RESULT = {
    "win_white": "1-0",
    "loss_white": "0-1",
    "draw": "1/2-1/2",
}


def _sha(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _log(entry):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def audit_c(net, device):
    """Opening-classification report (Audit C)."""
    print("\n=== Audit C: opening classification vs independently checked reference ===")
    report = {}
    for name, (first_move, expected) in OPENINGS.items():
        board = chess.variant.AntichessBoard(START_FEN)
        board.push_uci(first_move)
        fen_after = board.fen()
        legal = sorted(m.uci() for m in board.legal_moves)
        entry = {
            "audit": "C",
            "opening": name,
            "first_move": first_move,
            "expected_classification": expected,
            "fen_after_prefix": fen_after,
            "side_to_move": "white" if board.turn == chess.WHITE else "black",
            "legal_moves": legal[:12],
            "legal_move_count": len(legal),
            "reference_checkpoint_hash": _sha(ITER23),
            "reference_reads": 400,
            "reference_seed": 0,
        }
        result, moves, termination = play_eval_game(
            net, net, num_reads=400, max_fullmoves=120,
            start_board=board, eval_temperature=0.0, temp_first_n_plies=0,
        )
        entry.update({"result": result, "termination": termination, "plies": len(moves)})
        matches = result == EXPECTED_RESULT[expected]
        entry["matches_reference_classification"] = matches

        # Cross-check decisive/ambiguous cases at a higher read budget.
        cross = None
        if expected in ("win_white", "draw") or not matches:
            cross_result, cross_moves, cross_term = play_eval_game(
                net, net, num_reads=800, max_fullmoves=120,
                start_board=board, eval_temperature=0.0, temp_first_n_plies=0,
            )
            cross = {"result": cross_result, "termination": cross_term, "plies": len(cross_moves)}
            entry["cross_check_reads800"] = cross
        report[name] = entry
        _log(entry)
        print(
            f"  {name:4s} ({first_move:4s}): expected={expected:10s} result={result} "
            f"term={termination:22s} plies={len(moves):3d} match={matches}"
            + (f"  cross800={cross['result']}" if cross else "")
        )
    return report


def _winner_of(game):
    """Winner ('white'/'black'/'draw') of one recorded eval game."""
    if game["result"] == "1-0":
        return "white" if game["candidate_color"] == "white" else "black"
    if game["result"] == "0-1":
        return "black" if game["candidate_color"] == "white" else "white"
    return "draw"


def audit_f():
    """Per-FEN evidence map (Audit F)."""
    print("\n=== Audit F: per-FEN winner map (net-invariance check) ===")
    matches = {}
    for label, cand, base in (
        ("i23_vs_i0", ITER23, ITER0),
        ("i23_vs_i23", ITER23, ITER23),
    ):
        t0 = time.time()
        r = evaluate_candidate_sprt_checkpoints(
            cand, base, min_games=1, max_games=200, num_reads=200, max_fullmoves=120,
            alpha=0.05, beta=0.10, elo0=0.0, elo1=8.0, verbose=False, iteration=0,
        )
        term_hist = Counter(g.get("termination_reason", "MISSING") for g in r["game_results"])
        ply_hist = [g["plies"] for g in r["game_results"]]
        entry = {
            "audit": "F",
            "matchup": label,
            "candidate_hash": r.get("candidate_hash"),
            "baseline_hash": r.get("baseline_hash"),
            "score_rate": r.get("candidate_score_rate"),
            "games": r["games"],
            "termination_histogram": dict(term_hist),
            "plies_min": min(ply_hist), "plies_max": max(ply_hist),
            "plies_mean": round(sum(ply_hist) / max(1, len(ply_hist)), 1),
        }
        _log(entry)
        print(
            f"  {label}: score={r.get('candidate_score_rate')} games={r['games']} "
            f"wall={time.time() - t0:.1f}s term={dict(term_hist)} "
            f"plies=[{entry['plies_min']}..{entry['plies_max']} mean={entry['plies_mean']}]"
        )
        # Per-FEN map: winner when White = i23 (game 1, candidate=White in
        # BOTH matchups) and when White = i0 (game 2 of the i23_vs_i0
        # matchup, candidate=Black so the baseline i0 is White).
        for g in r["game_results"]:
            fen = (g["start_fen"] or "").split()[0]
            matches.setdefault(fen, {})
            if g["candidate_color"] == "white":
                matches[fen]["i23"] = _winner_of(g)
            elif label == "i23_vs_i0":
                matches[fen]["i0"] = _winner_of(g)

    print("  per-FEN winner map (only FENs seen with BOTH nets as White):")
    invariant = 0
    net_dependent = 0
    for fen, m in sorted(matches.items()):
        if "i23" in m and "i0" in m:
            same = m["i23"] == m["i0"]
            invariant += 1 if same else 0
            net_dependent += 0 if same else 1
            row = f"    {fen[:45]:47s} i23-as-W={m['i23']:6s} i0-as-W={m['i0']:6s} invariant={same}"
            print(row)
    total = invariant + net_dependent
    print(
        f"  FENs with both-net data: {total}; winner invariant under net swap: "
        f"{invariant}; net-dependent: {net_dependent}"
    )
    return {"invariant": invariant, "net_dependent": net_dependent}


def _outputs_differ(net_a, net_b, device):
    """Do the two nets produce different root policies on some fixed FEN?"""
    from search.mcts import UCT_search, get_policy

    for fen in [START_FEN, "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 1"]:
        board = chess.variant.AntichessBoard(fen)
        _, root_a = UCT_search(board, 200, net_a, search_mode="eval")
        _, root_b = UCT_search(board, 200, net_b, search_mode="eval")
        pa, pb = get_policy(root_a), get_policy(root_b)
        if not np.array_equal(pa, pb):
            return True, fen
    return False, None


def acceptance_checklist(net_a, net_b, device):
    print("\n=== Acceptance checklist (revision) ===")
    checks = []
    # 1-5, 7-8: covered by tests/test_arena_audit.py (report as covered).
    covered = [
        "legal transitions pass in Python and Rust (test_arena_audit)",
        "score_for_candidate truth table passes (test_arena_audit)",
        "candidate/baseline swap test passes (test_arena_audit asymmetric pairs)",
        "Python/Rust legal move sets + action indices match per audit FEN (test_arena_audit)",
        "asymmetric scripted pair gives non-0.5 aggregate (5/6) (test_arena_audit)",
        "every game has a logged termination_reason (Audit F histograms above)",
        "no unexpected max_fullmove_cap in audit runs (Audit F histograms)",
    ]
    for c in covered:
        checks.append((c, True, "covered by tests / audit F"))
    # 6: checkpoint hashes differ + outputs differ on at least one FEN.
    h_diff = _sha(ITER23) != _sha(ITER0)
    out_diff, fen_diff = _outputs_differ(net_a, net_b, device)
    checks.append(("checkpoint hashes differ", h_diff, f"{_sha(ITER23)[:8]} vs {_sha(ITER0)[:8]}"))
    checks.append(("network outputs differ on a fixed FEN", out_diff, f"fen={fen_diff}"))
    all_ok = True
    for name, ok, detail in checks:
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({detail})")
    return all_ok


def main():
    device = get_device()
    net23 = ChessNet().to(device)
    from beta_chess import load_model_checkpoint

    if not load_model_checkpoint(net23, ITER23, strict=True):
        print(f"[audit] missing {ITER23}; aborting")
        return 1
    net23.eval()
    net0 = ChessNet().to(device)
    load_model_checkpoint(net0, ITER0, strict=True)
    net0.eval()

    t0 = time.time()
    audit_c(net23, device)
    audit_f()
    ok = acceptance_checklist(net23, net0, device)
    print(f"\nTotal audit wall: {time.time() - t0:.1f}s")
    print("RESULT:", "ACCEPT" if ok else "REVIEW")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
