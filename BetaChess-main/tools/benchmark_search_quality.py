"""Frozen reference-search benchmark + continuous-metrics dashboard (Stage 2).

The W/D/L arena is terminal-score-saturated for the current weak nets
(verified by the evaluator-integrity audit — every pairing 0.500, games
resolved by forced captures). This tool replaces terminal-only scoring with
a frozen, reference-search-based benchmark:

  * The reference search is a TEACHER ORACLE, not truth — conditioned on its
    checkpoint, read budget, PUCT/search config, TT and backend. Every row
    carries the full reference metadata.
  * Two search-quality sub-suites:
      - policy-distribution: H(pi_ref) > h_min AND top-2 margin < delta_max
          -> CE/KL, top-k overlap
      - decision-critical: |Q_ref(a*) - Q_ref(a2)| > eps
          -> top-1, action regret, value error
  * Action regret convention (zero-sum, side-to-move perspective):
        R(s,a) = V_ref(s, a*) - V_ref(s, a_chosen)
    with V_ref the SAME frozen reference search's root-child Q values (a* =
    reference best child). R >= 0 by construction. side_to_move is stored
    with every row.
  * Suite positions come from fresh reference self-play (boards with full
    move history): reachable by construction, nonterminal, >=2 legal moves,
    no immediate-repetition trap (position not repeated in its own game).

Never train on the benchmark positions (they are generated with the
reference and are not added to the training pool). The suite file is frozen
by a version hash.

    python -m tools.benchmark_search_quality --build-suite --ref-ckpt model_data/current_net_b8c128_iter23.pth.tar
    python -m tools.benchmark_search_quality --score-candidate \
        model_data/current_net_b8c128_iter20.pth.tar --suite search_quality_suite.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import chess
import chess.variant
import numpy as np

os.environ.setdefault("BETACHESS_MCTS_BACKEND", "legacy")

import encoding
from beta_chess import get_device, load_model_checkpoint
from beta_chess.model import ChessNet
from search.mcts import UCT_search, get_policy
from search.mcts_legacy import _mcts_params, select_action_by_temperature

SUITE_DEFAULT = "search_quality_suite.json"
DASHBOARD_DEFAULT = "search_quality_dashboard.jsonl"
ENGINE_VERSION = "legacy_mcts_v1"


def _search_config_hash(cfg=None):
    params = _mcts_params(cfg)
    params = {k: v for k, v in params.items() if k not in ("num_games", "num_reads", "profile_resources")}
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()


def _sha(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _root_child_q(root, action):
    """Side-to-move-perspective Q of a root child action from a legacy root."""
    child = root.children.get(action)
    if child is None or child.number_visits <= 0:
        return 0.0
    return float(child.total_value) / float(child.number_visits)


def _ref_analysis(board, net, reads):
    """Run the reference/candidate search and extract the diagnostics.

    Returns (policy_visits, child_q, root_q, n_leaves) where policy_visits
    maps action -> visit count and child_q maps action -> Q (side-to-move
    perspective), both only over legal actions.
    """
    _, root = UCT_search(board, reads, net, root=None, search_mode="eval")
    policy = get_policy(root)
    legal = list(board.legal_moves)
    policy_visits = {m: float(policy[encoding.encode_action(m, board)]) for m in legal}
    child_q = {m: _root_child_q(root, encoding.encode_action(m, board)) for m in legal}
    root_q = float(root.total_value) / max(1.0, float(root.number_visits))
    return policy_visits, child_q, root_q


def _entropy(probs):
    p = np.asarray(list(probs.values()), dtype=np.float64)
    p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def _policy_ce_kl(cand_visits, ref_visits):
    """CE and KL over the legal-action support (ref as the reference)."""
    actions = [a for a in ref_visits if a in cand_visits]
    if not actions:
        return float("nan"), float("nan")
    pr = np.array([ref_visits[a] for a in actions], dtype=np.float64)
    pc = np.array([cand_visits[a] for a in actions], dtype=np.float64)
    pr = pr / pr.sum()
    pc = pc / pc.sum()
    ce = float(-np.sum(pr * np.log(pc + 1e-12)))
    kl = float(np.sum(pr * np.log((pr + 1e-12) / (pc + 1e-12))))
    return ce, kl


def _topk_overlap(cand_visits, ref_visits, k):
    ref_top = set(sorted(ref_visits, key=lambda a: -ref_visits[a])[:k])
    cand_top = set(sorted(cand_visits, key=lambda a: -cand_visits[a])[:k])
    return len(ref_top & cand_top) / max(1, k)


# ---------------------------------------------------------------------------
# Suite builder
# ---------------------------------------------------------------------------


def _collect_positions(net, device, games=20, max_plies=60, reads=200, tau=1.0, seed=7):
    """Fresh self-play positions with full move history (reachable by
    construction, repetition-trap checkable)."""
    np.random.RandomState(seed)
    positions = []
    for gi in range(games):
        board = chess.variant.AntichessBoard()
        history = []
        for _ply in range(max_plies * 2):
            try:
                outcome = board.outcome(claim_draw=True)
            except TypeError:
                outcome = board.outcome()
            if outcome is not None:
                break
            action, root = UCT_search(board, reads, net, root=None, search_mode="selfplay")
            policy = get_policy(root)
            selected = select_action_by_temperature(
                board, policy, search_mode="selfplay", params={**_mcts_params(None), "self_play_temperature": tau}
            )
            board.push(encoding.decode_action(selected, board))
            history.append(board.fen())
            if len(history) >= 3:
                positions.append((board.copy(), list(history)))
        print(f"  game {gi + 1}/{games}: {len(history)} plies")
    return positions


def build_suite(
    ref_ckpt,
    out=SUITE_DEFAULT,
    reference_reads=800,
    sample_reads=200,
    games=20,
    max_positions=150,
    h_min=0.9,
    delta_max=0.25,
    eps=0.10,
    seed=7,
):
    device = get_device()
    net = ChessNet().to(device)
    if not load_model_checkpoint(net, ref_ckpt, strict=True):
        raise SystemExit(f"missing reference checkpoint {ref_ckpt}")
    net.eval()

    print(f"Generating {games} reference self-play games (reads {sample_reads})...")
    candidates = _collect_positions(net, device, games=games, reads=sample_reads, seed=seed)

    rows = []
    for board, history in candidates:
        if len(rows) >= max_positions:
            break
        fen = board.fen()
        legal = list(board.legal_moves)
        if len(legal) < 2:
            continue
        # Repetition trap: the position already occurred in its own game.
        if fen in history[:-1]:
            continue
        try:
            outcome = board.outcome(claim_draw=True)
        except TypeError:
            outcome = board.outcome()
        if outcome is not None:
            continue
        ref_visits, ref_q, ref_root_q = _ref_analysis(board, net, reference_reads)
        if len(ref_visits) < 2:
            continue
        entropy = _entropy(ref_visits)
        ranked = sorted(ref_visits, key=lambda a: -ref_visits[a])
        top2_margin = ref_visits[ranked[0]] - ref_visits[ranked[1]]
        a_star, a2 = ranked[0], ranked[1]
        value_gap = abs(ref_q[a_star] - ref_q[a2])
        if entropy <= h_min and value_gap <= eps:
            continue  # no signal: neither policy- nor decision-distinctive
        if entropy > h_min and top2_margin < delta_max:
            sub = "policy_distribution"
        elif value_gap > eps:
            sub = "decision_critical"
        else:
            continue
        rows.append(
            {
                "fen": fen,
                "side_to_move": "white" if board.turn == chess.WHITE else "black",
                "legal_move_count": len(legal),
                "sub_suite": sub,
                "entropy": round(entropy, 4),
                "top2_margin": round(float(top2_margin), 4),
                "value_gap": round(float(value_gap), 4),
                "ref_top1": encoding.decode_action(encoding.encode_action(a_star, board), board).uci(),
                "ref_top2": encoding.decode_action(encoding.encode_action(a2, board), board).uci(),
                "ref_root_q": round(float(ref_root_q), 4),
                "ref_q_top1": round(float(ref_q[a_star]), 4),
                "ref_q_top2": round(float(ref_q[a2]), 4),
                "ref_visits_top1": round(float(ref_visits[a_star]), 4),
                "ref_policy_entropy": round(entropy, 4),
            }
        )
        print(f"  kept {fen[:45]:47s} sub={sub:20s} H={entropy:.2f} gap={value_gap:.3f}")

    suite = {
        "version": 1,
        "reference_checkpoint_hash": _sha(ref_ckpt),
        "reference_checkpoint": ref_ckpt,
        "reference_reads": reference_reads,
        "reference_sample_reads": sample_reads,
        "reference_search_config_hash": _search_config_hash(),
        "reference_seed": seed,
        "reference_engine_version": ENGINE_VERSION,
        "reference_TT_config": "eval-cache on; TT capacity from resources plan",
        "filters": {"h_min": h_min, "delta_max": delta_max, "eps": eps,
                    "nonterminal": True, "min_legal_moves": 2,
                    "no_self_repetition": True, "reachable": True},
        "positions": rows,
    }
    suite["suite_hash"] = hashlib.sha1(
        json.dumps({k: v for k, v in suite.items() if k != "suite_hash"}, sort_keys=True).encode()
    ).hexdigest()[:16]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(suite, f, indent=2)
    counts = {}
    for r in rows:
        counts[r["sub_suite"]] = counts.get(r["sub_suite"], 0) + 1
    print(f"Suite written to {out}: {len(rows)} positions {counts} hash={suite['suite_hash']}")


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


def _resolve_reference(suite):
    """Resolve the frozen reference checkpoint by its recorded content hash.

    The suite is frozen by hash (e.g. 09b12c149326ce7c with reference hash
    D1BD3E4E) — but the live checkpoint at the recorded path may have been
    overwritten by later training. The dashboard must always search with the
    EXACT reference bytes the suite was built from; look for a matching file
    (the forensic copies in model_data/forensic/ are hash-suffixed).
    """
    import glob

    path = suite.get("reference_checkpoint")
    want = suite.get("reference_checkpoint_hash")
    if path and os.path.exists(path) and sha1_of(path) == want:
        return path
    if want:
        for candidate in glob.glob("model_data/forensic/*.pth.tar"):
            if sha1_of(candidate) == want:
                return candidate
    raise SystemExit(
        f"reference checkpoint for suite hash {suite.get('suite_hash')} "
        f"(hash {want}) not found; preserve it under model_data/forensic/"
    )


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def score_candidate(candidate_ckpt, suite_file=SUITE_DEFAULT, reads=400, out=DASHBOARD_DEFAULT):
    with open(suite_file, encoding="utf-8") as f:
        suite = json.load(f)
    ref_path = _resolve_reference(suite)
    device = get_device()
    net = ChessNet().to(device)
    if not load_model_checkpoint(net, candidate_ckpt, strict=True):
        raise SystemExit(f"missing candidate checkpoint {candidate_ckpt}")
    net.eval()

    ref_top1_cache = {}
    rows = []
    for pos in suite["positions"]:
        board = chess.variant.AntichessBoard(pos["fen"])
        cand_visits, cand_q, cand_root_q = _ref_analysis(board, net, reads)
        # The full reference distribution is re-searched once per position and
        # cached (the suite file stores only top-1/top-2 summaries).
        if pos["fen"] not in ref_top1_cache:
            ref_net = ChessNet().to(device)
            load_model_checkpoint(ref_net, ref_path, strict=True)
            ref_net.eval()
            rv, rq, rq0 = _ref_analysis(board, ref_net, suite["reference_reads"])
            ref_top1_cache[pos["fen"]] = (rv, rq, rq0)
            del ref_net
        rv, rq, rq0 = ref_top1_cache[pos["fen"]]
        ce, kl = _policy_ce_kl(cand_visits, rv)
        a_ref = max(rv, key=lambda a: rv[a])
        a_cand = max(cand_visits, key=lambda a: cand_visits[a])
        regret = float(rq[a_ref] - rq[a_cand])  # V_ref(a*) - V_ref(a_chosen)
        value_error = float((cand_root_q - rq0) ** 2)
        legal_mass = float(sum(v for v in cand_visits.values()))
        row = {
            "candidate_checkpoint_hash": _sha(candidate_ckpt),
            "candidate_reads": reads,
            "suite_hash": suite.get("suite_hash"),
            "fen": pos["fen"],
            "side_to_move": pos["side_to_move"],
            "sub_suite": pos["sub_suite"],
            "policy_ce": round(ce, 5),
            "policy_kl": round(kl, 5),
            "top1_overlap": _topk_overlap(cand_visits, rv, 1),
            "top5_overlap": _topk_overlap(cand_visits, rv, 5),
            "action_regret": round(max(0.0, regret), 5),
            "value_error": round(value_error, 5),
            "legal_policy_mass": round(legal_mass, 4),
            "cand_top1": encoding.decode_action(encoding.encode_action(a_cand, board), board).uci(),
            "ref_top1": pos["ref_top1"],
            "cand_root_q": round(float(cand_root_q), 4),
            "ref_root_q": round(float(rq0), 4),
        }
        rows.append(row)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    print("\nDashboard summary (per sub-suite means):")
    agg = {}
    for r in rows:
        agg.setdefault(r["sub_suite"], []).append(r)
    for sub, rs in agg.items():
        means = {
            k: round(sum(x[k] for x in rs) / len(rs), 4)
            for k in ("policy_ce", "policy_kl", "top1_overlap", "top5_overlap",
                      "action_regret", "value_error", "legal_policy_mass")
            if all(x[k] == x[k] for x in rs)  # skip NaN columns
        }
        print(f"  {sub:22s} n={len(rs):3d} {means}")
    print(f"Dashboard rows appended to {out}")


def main():
    parser = argparse.ArgumentParser(description="Frozen reference-search benchmark + dashboard")
    parser.add_argument("--build-suite", action="store_true")
    parser.add_argument("--score-candidate", default=None, help="candidate checkpoint to score")
    parser.add_argument("--ref-ckpt", default="model_data/current_net_b8c128_iter23.pth.tar")
    parser.add_argument("--suite", default=SUITE_DEFAULT)
    parser.add_argument("--reference-reads", type=int, default=800)
    parser.add_argument("--reads", type=int, default=400, help="candidate search reads")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--max-positions", type=int, default=150)
    parser.add_argument("--out", default=DASHBOARD_DEFAULT)
    args = parser.parse_args()
    if args.build_suite:
        build_suite(
            args.ref_ckpt, out=args.suite,
            reference_reads=args.reference_reads, games=args.games,
            max_positions=args.max_positions,
        )
    if args.score_candidate:
        score_candidate(args.score_candidate, suite_file=args.suite, reads=args.reads, out=args.out)


if __name__ == "__main__":
    main()
