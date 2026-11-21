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
from pathlib import Path

import chess
import chess.variant
import numpy as np

os.environ.setdefault("BETACHESS_MCTS_BACKEND", "native")

import encoding
from beta_chess import get_device, load_model_checkpoint
from beta_chess.model import ChessNet
from search.common import _mcts_params, select_action_by_temperature
from search.mcts import UCT_search, get_policy
from storage_paths import get_storage_roots, resolve_asset_path, storage_config_active

SUITE_DEFAULT = "search_quality_suite.json"


def _asset(path):
    """Resolve an asset path, honoring an explicit ASSET_ROOT when configured."""
    return resolve_asset_path(path)


DASHBOARD_DEFAULT = "search_quality_dashboard.jsonl"
COMPARISON_DEFAULT = "search_quality_comparison.jsonl"
ENGINE_VERSION = "legacy_mcts_v1"

# Metric directions at REPORTING time: 'higher' = larger value is better.
COMPARISON_METRICS = {
    "policy_kl": "lower",
    "policy_ce": "lower",
    "action_regret": "lower",
    "value_error": "lower",
    "top1_overlap": "higher",
    "top5_overlap": "higher",
    "legal_policy_mass": "higher",
}
# Categorical metrics tie exactly; continuous metrics use a tolerance.
EXACT_METRICS = {"top1_overlap", "top5_overlap", "legal_policy_mass"}
METRIC_IMPL_VERSION = "paired_v1"


def paired_delta(metric, val_a, val_b):
    """Per-position improvement delta: positive = better for this metric.

    Sign convention is inverted at REPORTING time: higher-better metrics
    report (b - a); lower-better metrics report (a - b)."""
    if COMPARISON_METRICS[metric] == "higher":
        return float(val_b) - float(val_a)
    return float(val_a) - float(val_b)


def tie_tolerance(metric, baseline_value):
    """Metric-aware tie tolerance.

    Categorical metrics (top-1/top-5/legal mass) tie exactly; continuous
    metrics (KL/CE/regret/value error) tie when
    |delta| < max(1e-6, 1e-3 * |m_baseline|)."""
    if metric in EXACT_METRICS:
        return 0.0
    return max(1e-6, 1e-3 * abs(float(baseline_value)))


def classify_deltas(deltas, metric, baseline_value):
    """improve / tie / worsen counts over the per-position deltas."""
    tol = tie_tolerance(metric, baseline_value)
    improve = tie = worsen = 0
    for d in deltas.values():
        if d > tol:
            improve += 1
        elif d < -tol:
            worsen += 1
        else:
            tie += 1
    return improve, tie, worsen


def summarize_deltas(deltas):
    """Raw per-position delta distribution: mean/median/IQR/p10/p90."""
    vals = np.asarray(list(deltas.values()), dtype=np.float64)
    if len(vals) == 0:
        return {}
    return {
        "mean": round(float(vals.mean()), 5),
        "median": round(float(np.median(vals)), 5),
        "q25": round(float(np.percentile(vals, 25)), 5),
        "q75": round(float(np.percentile(vals, 75)), 5),
        "p10": round(float(np.percentile(vals, 10)), 5),
        "p90": round(float(np.percentile(vals, 90)), 5),
    }


def bootstrap_ci(deltas, n_resamples=10000, seed=7):
    """Percentile bootstrap CI of the MEAN paired change.

    The uncertainty is CONDITIONAL ON THE FROZEN BENCHMARK SUITE: the 120
    positions are stratified and may be correlated (common self-play games /
    opening families), and the teacher/reference helped define the suite.
    This is not an absolute strength guarantee — it tests whether the
    measured benchmark change is robust on the suite itself.
    """
    rng = np.random.RandomState(seed)
    vals = np.asarray(list(deltas.values()), dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"lo": None, "hi": None, "mean": None, "seed": seed, "resamples": n_resamples}
    means = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        means[i] = rng.choice(vals, n, replace=True).mean()
    return {
        "lo": round(float(np.percentile(means, 2.5)), 5),
        "hi": round(float(np.percentile(means, 97.5)), 5),
        "mean": round(float(means.mean()), 5),
        "seed": seed,
        "resamples": n_resamples,
    }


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
    """Side-to-move-perspective Q of a root child action."""
    if hasattr(root, "child_q"):
        return root.child_q(action)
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
        "filters": {
            "h_min": h_min,
            "delta_max": delta_max,
            "eps": eps,
            "nonterminal": True,
            "min_legal_moves": 2,
            "no_self_repetition": True,
            "reachable": True,
        },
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
    if path:
        resolved = _asset(path) if storage_config_active() else path
        if os.path.exists(resolved) and sha1_of(resolved) == want:
            return resolved
    if want:
        if storage_config_active():
            pattern = str(Path(get_storage_roots().asset_root) / "model_data" / "forensic" / "*.pth.tar")
        else:
            pattern = "model_data/forensic/*.pth.tar"
        for candidate in glob.glob(pattern):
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
    with open(_asset(suite_file), encoding="utf-8") as f:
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
            for k in (
                "policy_ce",
                "policy_kl",
                "top1_overlap",
                "top5_overlap",
                "action_regret",
                "value_error",
                "legal_policy_mass",
            )
            if all(x[k] == x[k] for x in rs)  # skip NaN columns
        }
        print(f"  {sub:22s} n={len(rs):3d} {means}")
    print(f"Dashboard rows appended to {out}")


def _load_dashboard_rows(path=DASHBOARD_DEFAULT):
    """Dashboard rows keyed by full candidate checkpoint hash."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.setdefault(r["candidate_checkpoint_hash"], []).append(r)
    return out


def compare_candidates(
    candidate_a, candidate_b, suite_file=SUITE_DEFAULT, out=COMPARISON_DEFAULT, n_resamples=10000, seed=7
):
    """Paired per-position comparison between two candidates on the frozen suite.

    Scores any candidate missing from the dashboard (same protocol: reads
    400, frozen reference resolved by hash). Reports, per metric:
      - improve/tie/worsen counts (metric-aware tolerance)
      - raw delta distribution (median/IQR/p10/p90)
      - bootstrap CI of the mean (conditional on the suite)
    plus the 71-policy-distribution / 49-decision-critical stratum split.
    """
    with open(_asset(suite_file), encoding="utf-8") as f:
        suite = json.load(f)
    rows_by_hash = _load_dashboard_rows()
    for path in (candidate_a, candidate_b):
        h = sha1_of(path)
        if h not in rows_by_hash:
            print(f"[compare] scoring missing candidate {path} ({h[:8]})...")
            score_candidate(path, suite_file=suite_file)
            rows_by_hash = _load_dashboard_rows()
        rows_by_hash.setdefault(h, [])
    hash_a, hash_b = sha1_of(candidate_a), sha1_of(candidate_b)
    by_fen_a = {r["fen"]: r for r in rows_by_hash[hash_a]}
    by_fen_b = {r["fen"]: r for r in rows_by_hash[hash_b]}
    return _compare_rows(
        hash_a, hash_b, by_fen_a, by_fen_b, suite, n_resamples, seed, out, label_a=candidate_a, label_b=candidate_b
    )


def compare_by_hash(hash_a, hash_b, suite_file=SUITE_DEFAULT, out=COMPARISON_DEFAULT, n_resamples=10000, seed=7):
    """Paired comparison from stored dashboard rows ONLY — no files needed.

    For anchors whose checkpoint files were deleted by the old keep_last=3
    cleanup (2026-08-29 incident: iter23 anchor + iter28 reference gone
    while their per-position metrics survive in the dashboard). Fails fast
    when either hash has no dashboard rows (never re-scores).
    """
    with open(_asset(suite_file), encoding="utf-8") as f:
        suite = json.load(f)
    rows_by_hash = _load_dashboard_rows()
    for h in (hash_a, hash_b):
        if h not in rows_by_hash or not rows_by_hash[h]:
            raise SystemExit(
                f"[compare-by-hash] no dashboard rows for {h[:8]} (full hash {h}); cannot compare without files"
            )
    by_fen_a = {r["fen"]: r for r in rows_by_hash[hash_a]}
    by_fen_b = {r["fen"]: r for r in rows_by_hash[hash_b]}
    return _compare_rows(hash_a, hash_b, by_fen_a, by_fen_b, suite, n_resamples, seed, out)


def _compare_rows(hash_a, hash_b, by_fen_a, by_fen_b, suite, n_resamples, seed, out, label_a=None, label_b=None):

    def position_metrics(fen):
        return {m: (by_fen_a[fen][m], by_fen_b[fen][m]) for m in COMPARISON_METRICS}

    stratum_of = {p["fen"]: p["sub_suite"] for p in suite["positions"]}
    deltas = {m: {fen: paired_delta(m, *position_metrics(fen)[m]) for fen in by_fen_a} for m in COMPARISON_METRICS}

    result = {
        "metric_impl_version": METRIC_IMPL_VERSION,
        "suite_hash": suite.get("suite_hash"),
        "reference_checkpoint_hash": suite.get("reference_checkpoint_hash"),
        "reference_reads": suite.get("reference_reads"),
        "candidate_a": {"label": label_a or hash_a, "hash": hash_a},
        "candidate_b": {"label": label_b or hash_b, "hash": hash_b},
        "n_positions": len(by_fen_a),
        "bootstrap_seed": seed,
        "bootstrap_resamples": n_resamples,
        "strata": {},
        "metrics": {},
    }
    print(
        f"\n=== Paired comparison {hash_a[:8]} (a) -> {hash_b[:8]} (b), n={len(by_fen_a)} "
        f"positions, suite {suite.get('suite_hash')}"
    )
    print("    conditional on the frozen benchmark suite; positive delta = better")
    header = (
        f"    {'metric':16s} {'impr':>4s} {'tie':>4s} {'wors':>4s} {'mean':>7s} "
        f"{'med':>7s} {'IQR':>9s} {'p10':>7s} {'p90':>7s} {'bootCI(2.5-97.5)':>17s}"
    )
    print(header)
    for metric in COMPARISON_METRICS:
        base = float(np.median([by_fen_a[fen][metric] for fen in by_fen_a]))
        improve, tie, worsen = classify_deltas(deltas[metric], metric, base)
        dist = summarize_deltas(deltas[metric])
        ci = bootstrap_ci(deltas[metric], n_resamples=n_resamples, seed=seed)
        result["metrics"][metric] = {
            "direction": COMPARISON_METRICS[metric],
            "improve": improve,
            "tie": tie,
            "worsen": worsen,
            "distribution": dist,
            "bootstrap_ci": ci,
            "baseline_median": round(float(base), 5),
        }
        print(
            f"    {metric:16s} {improve:4d} {tie:4d} {worsen:4d} "
            f"{dist['mean']:7.4f} {dist['median']:7.4f} "
            f"[{dist['q25']:.4f},{dist['q75']:.4f}] {dist['p10']:7.4f} {dist['p90']:7.4f} "
            f"[{ci['lo']:.4f},{ci['hi']:.4f}]"
        )
    for stratum in sorted(set(stratum_of.values())):
        fens = [f for f in by_fen_a if stratum_of.get(f) == stratum]
        result["strata"][stratum] = {}
        print(f"  stratum {stratum}: n={len(fens)}")
        for metric in COMPARISON_METRICS:
            sub = {f: deltas[metric][f] for f in fens}
            improve, tie, worsen = classify_deltas(sub, metric, float(np.median([by_fen_a[f][metric] for f in fens])))
            ci = bootstrap_ci(sub, n_resamples=n_resamples, seed=seed)
            result["strata"][stratum][metric] = {
                "improve": improve,
                "tie": tie,
                "worsen": worsen,
                "bootstrap_ci": ci,
            }
            print(
                f"    {metric:16s} impr={improve:3d} tie={tie:3d} wors={worsen:3d} "
                f"bootCI=[{ci['lo']:.4f},{ci['hi']:.4f}]"
            )
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")
    print(f"Comparison appended to {out}")
    return result


def holdout_diagnostic(candidate_path, holdout_dir="datasets/holdout"):
    """Frozen-holdout policy/value metrics for one candidate (sparse-aware).

    Second axis vs the search suite: policy CE/top-1 + value Brier/corr/
    sign-accuracy on the frozen out-of-pool holdout."""
    from evaluation.metrics import (
        holdout_policy_metrics,
        holdout_value_metrics,
        load_holdout_rows,
    )

    cd = load_holdout_rows(holdout_dir)
    if cd is None or len(cd) == 0:
        print(f"[holdout] no rows in {holdout_dir}")
        return {}
    lichess_cd = _slice_lichess(cd)
    device = get_device()
    net = ChessNet().to(device)
    if not load_model_checkpoint(net, candidate_path, strict=True):
        raise SystemExit(f"missing candidate checkpoint {candidate_path}")
    net.eval()
    out = {
        "candidate_path": candidate_path,
        "candidate_hash": sha1_of(candidate_path),
        "holdout_dir": holdout_dir,
        "n_rows": len(cd),
        "policy": holdout_policy_metrics(net, cd, device),
    }
    if lichess_cd is not None:
        out["value"] = holdout_value_metrics(net, lichess_cd, device)
    print(
        f"[holdout] {candidate_path} ({sha1_of(candidate_path)[:8]}): "
        f"policy={out.get('policy')} value={out.get('value')}"
    )
    for axis, block in (("policy", out.get("policy")), ("value", out.get("value"))):
        by_source = (block or {}).get("by_source") or {}
        if not by_source:
            continue
        print(f"  holdout by_source ({axis}):")
        for src, m in sorted(by_source.items()):
            print(f"    {src:10s} {m}")
    with open("holdout_diagnostic.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(out, sort_keys=True) + "\n")
    return out


def _slice_lichess(cd):
    import numpy as np

    from beta_chess import SOURCE_CODES as _SC
    from beta_chess.data_loader import _slice_columnar

    mask = cd.sources == _SC["lichess"]
    if not mask.any():
        return None
    return _slice_columnar(cd, np.flatnonzero(mask))


def leakage_check(suite_file=SUITE_DEFAULT, iter_dirs=None):
    """Exact-state overlap between the benchmark positions and the training
    replay shards (the leakage guard: the suite is never trained on, and any
    exact overlap is detected + logged)."""
    import glob as _glob

    import encoding as _enc

    with open(_asset(suite_file), encoding="utf-8") as f:
        suite = json.load(f)
    if iter_dirs is None:
        if storage_config_active():
            pattern = str(Path(get_storage_roots().asset_root) / "datasets" / "iter*")
        else:
            pattern = "datasets/iter*"
        iter_dirs = sorted(d for d in _glob.glob(pattern) if os.path.isdir(d))
    suite_states = {
        _enc.encode_board(chess.variant.AntichessBoard(p["fen"])).tobytes(): p["fen"] for p in suite["positions"]
    }
    overlaps = []
    checked = 0
    for d in iter_dirs:
        from beta_chess import _iter_shard_files, _load_training_shard

        for shard in _iter_shard_files(d):
            cd = _load_training_shard(shard, "selfplay")
            if cd is None:
                continue
            for state in cd.states:
                checked += 1
                if state.tobytes() in suite_states:
                    overlaps.append({"dir": d, "shard": os.path.basename(shard), "fen": suite_states[state.tobytes()]})
    result = {
        "suite_hash": suite.get("suite_hash"),
        "suite_positions": len(suite_states),
        "training_states_checked": checked,
        "exact_overlaps": overlaps,
        "overlap_count": len(overlaps),
    }
    print(
        f"[leakage] suite={result['suite_hash']} positions={result['suite_positions']} "
        f"training_states_checked={checked} exact_overlaps={len(overlaps)}"
    )
    for o in overlaps:
        print(f"  OVERLAP: {o}")
    with open("leakage_check.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")
    return result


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
    parser.add_argument(
        "--compare", nargs=2, metavar=("CAND_A", "CAND_B"), help="paired per-position comparison of two candidates"
    )
    parser.add_argument(
        "--compare-hashes",
        nargs=2,
        metavar=("HASH_A", "HASH_B"),
        help="paired comparison from stored dashboard rows only (for anchors whose files were deleted)",
    )
    parser.add_argument("--compare-resamples", type=int, default=10000)
    parser.add_argument("--compare-seed", type=int, default=7)
    parser.add_argument("--holdout", default=None, help="frozen-holdout diagnostics for a candidate")
    parser.add_argument(
        "--leakage-check", action="store_true", help="exact-state overlap between the suite and the training shards"
    )
    args = parser.parse_args()
    if args.build_suite:
        build_suite(
            args.ref_ckpt,
            out=args.suite,
            reference_reads=args.reference_reads,
            games=args.games,
            max_positions=args.max_positions,
        )
    if args.score_candidate:
        score_candidate(args.score_candidate, suite_file=args.suite, reads=args.reads, out=args.out)
    if args.compare:
        compare_candidates(
            args.compare[0],
            args.compare[1],
            suite_file=args.suite,
            n_resamples=args.compare_resamples,
            seed=args.compare_seed,
        )
    if args.compare_hashes:
        compare_by_hash(
            args.compare_hashes[0],
            args.compare_hashes[1],
            suite_file=args.suite,
            n_resamples=args.compare_resamples,
            seed=args.compare_seed,
        )
    if args.holdout:
        holdout_diagnostic(args.holdout)
    if args.leakage_check:
        leakage_check(suite_file=args.suite)


if __name__ == "__main__":
    main()
