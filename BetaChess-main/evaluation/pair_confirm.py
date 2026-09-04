#!/usr/bin/env python
"""Phase-3 confirmation statistics: agreement-mixture pair model + OC engine.

Model (all numpy/math, no scipy):
  - Single-game expected score         mu(adv) = 1/(1 + 10^(-adv/400)).
  - Single-game outcome probs          W = mu - d/2, D = d, L = 1 - mu - d/2.
  - Ordered nine-cell pair likelihood  P(X=a,Y=b|adv) = (1-rho) p_a p_b + rho p_a I[a=b],
    rho in [0,1] an AGREEMENT-MIXTURE WEIGHT (X = first-color game, Y = color-swapped).
  - Primary LLR aggregates the nine cells to five pair-score categories
    S in {0, .5, 1, 1.5, 2}; S = 1 contains BOTH true color splits (WL, LW) and
    double draws (DD) — never collapsed. high_split_rate = P(WL or LW).
  - Point hypotheses H0: adv = -margin, H1: adv = 0; boundaries only after a
    complete color-swapped pair.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

# Ordered nine-cell index and the pair-score each cell contributes.
LETTERS = ("W", "D", "L")
CELL_ORDER = [(a, b) for a in LETTERS for b in LETTERS]  # candidate (X), color-swapped (Y)
CELL_SCORE = {"W": 1.0, "D": 0.5, "L": 0.0}
S_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0)
_S_IDX = {s: i for i, s in enumerate(S_LEVELS)}


def _cell_index(a: str, b: str) -> int:
    return LETTERS.index(a) * 3 + LETTERS.index(b)


def cell_score_pair(a: str, b: str) -> float:
    return CELL_SCORE[a] + CELL_SCORE[b]


def score_to_letter(score: float) -> str:
    """Map one game's candidate score to its W/D/L letter."""
    if abs(score - 1.0) < 1e-9:
        return "W"
    if abs(score - 0.5) < 1e-9:
        return "D"
    if abs(score) < 1e-9:
        return "L"
    raise ValueError(f"invalid candidate game score {score!r}")


def pair_identity_valid(
    game_a: dict, game_b: dict, seed_policy_token: str | None = None
) -> str | None:
    """Validate one color-swapped pair's identity controls.

    A valid pair must use the SAME supplied FEN and the SAME predeclared
    bridge-seed policy in both games. Returns an exclusion reason string, or
    None when the pair is valid (may contribute to the LLR). Any mismatch marks
    the pair invalid and it is excluded from the LLR.
    """
    fen_a, fen_b = game_a.get("start_fen"), game_b.get("start_fen")
    if fen_a is None or fen_b is None or fen_a != fen_b:
        return "same-FEN requirement violated across the color-swapped games"
    if seed_policy_token is not None:
        tok_a = game_a.get("seed_policy_token")
        tok_b = game_b.get("seed_policy_token")
        if tok_a is None or tok_b is None or tok_a != tok_b:
            return "bridge-seed policy token mismatch across the color-swapped games"
    if int(game_a.get("pair", -1)) != int(game_b.get("pair", -1)):
        return "pair id mismatch between the two games"
    return None


def single_game_probs(advantage_elo: float, draw_prob: float):
    """(W, D, L) per-game outcome probabilities; feasibility-asserted."""
    mu = 1.0 / (1.0 + 10.0 ** (-float(advantage_elo) / 400.0))
    d = float(draw_prob)
    w = mu - d / 2.0
    loss = 1.0 - mu - d / 2.0
    probs = np.array([w, d, loss], dtype=float)
    if np.any(probs < 0.0) or abs(float(probs.sum()) - 1.0) > 1e-9 or not np.all(np.isfinite(probs)):
        raise ValueError(
            f"single-game probs infeasible at adv={advantage_elo}, d={d}: {probs.tolist()}"
        )
    return w, d, loss


def nine_cell_probs(advantage_elo: float, draw_prob: float, agreement_rho: float) -> np.ndarray:
    """Ordered nine-cell probability vector (index by CELL_ORDER)."""
    rho = float(agreement_rho)
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"agreement_rho must be in [0,1], got {rho}")
    w, d, loss = single_game_probs(advantage_elo, draw_prob)
    p = np.array([w, d, loss], dtype=float)
    out = np.zeros(9, dtype=float)
    for i, (a, b) in enumerate(CELL_ORDER):
        pa = p[LETTERS.index(a)]
        pb = p[LETTERS.index(b)]
        out[i] = (1.0 - rho) * pa * pb + (rho * pa if a == b else 0.0)
    if abs(float(out.sum()) - 1.0) > 1e-9:
        raise ValueError("nine-cell probabilities do not sum to 1")
    return out


def five_category_probs(advantage_elo: float, draw_prob: float, agreement_rho: float) -> np.ndarray:
    """Five pair-score category probabilities (S = 0, .5, 1, 1.5, 2)."""
    cells = nine_cell_probs(advantage_elo, draw_prob, agreement_rho)
    out = np.zeros(5, dtype=float)
    for i, (a, b) in enumerate(CELL_ORDER):
        out[_S_IDX[cell_score_pair(a, b)]] += cells[i]
    return out


def five_idx_from_sum(pair_sum: float) -> int:
    return _S_IDX[float(pair_sum)]


def split_rate(advantage_elo: float, draw_prob: float, agreement_rho: float) -> float:
    """high_split_rate = P(WL or LW) (true color splits; DD excluded)."""
    cells = nine_cell_probs(advantage_elo, draw_prob, agreement_rho)
    return float(cells[_cell_index("W", "L")] + cells[_cell_index("L", "W")])


def _point_prob(advantage_elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-float(advantage_elo) / 400.0))


def _prob_grid_cells(ds: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Nine-cell probabilities for every (d, rho) on a mesh (mu=0.5 grid helper)."""
    g_d, g_r = len(ds), len(rs)
    out = np.zeros((g_d, g_r, 9), dtype=float)
    for di in range(g_d):
        d = float(ds[di])
        w = (1.0 - d) / 2.0
        p = np.array([w, d, w], dtype=float)
        for rj in range(g_r):
            rho = float(rs[rj])
            for i, (a, b) in enumerate(CELL_ORDER):
                pa = p[LETTERS.index(a)]
                pb = p[LETTERS.index(b)]
                out[di, rj, i] = (1.0 - rho) * pa * pb + (rho * pa if a == b else 0.0)
    return out


def fit_mle_nine(counts: np.ndarray, res: int = 240, refine_steps: int = 2) -> dict:
    """MLE for (d, rho) from nine-cell counts under the mu=0.5 near-equal model.

    Grid search with local refinement; numpy only. Returns dhat/rhohat/max_ll.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (9,) or counts.sum() <= 0:
        raise ValueError("nine-cell counts must be length 9 with positive total")
    lo_d, hi_d, lo_r, hi_r = 0.0, 1.0, 0.0, 1.0
    best = None
    for _step in range(refine_steps + 1):
        grid_d = np.linspace(lo_d, hi_d, res)
        grid_r = np.linspace(lo_r, hi_r, res)
        probs = _prob_grid_cells(grid_d, grid_r).reshape(res * res, 9)
        logp = np.log(np.clip(probs, 1e-300, None))
        ll = logp @ counts
        flat = int(np.argmax(ll))
        di, rj = divmod(flat, res)
        if best is None or ll[flat] > best["max_ll"]:
            best = {
                "d": float(grid_d[di]),
                "rho": float(grid_r[rj]),
                "max_ll": float(ll[flat]),
            }
        span_d = (hi_d - lo_d) / res
        span_r = (hi_r - lo_r) / res
        lo_d, hi_d = max(0.0, float(grid_d[di]) - span_d), min(1.0, float(grid_d[di]) + span_d)
        lo_r, hi_r = max(0.0, float(grid_r[rj]) - span_r), min(1.0, float(grid_r[rj]) + span_r)
    return best


def _deviance(counts: np.ndarray, probs: np.ndarray) -> float:
    exp = counts.sum() * np.clip(probs, 1e-300, None)
    nz = counts > 0
    return float(2.0 * np.sum(counts[nz] * np.log(counts[nz] / exp[nz])))


def gof_parametric_bootstrap(
    counts: np.ndarray, dhat: float, rhohat: float, replicates: int, seed: int
) -> dict:
    """Parametric-bootstrap deviance goodness of fit (>= replicates, fixed seed).

    Pass iff p-value >= 0.01 (caller enforces). Bootstrap fits use a coarse grid
    for speed (engineering compromise documented in the protocol).
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum()
    phat = nine_cell_probs(0.0, dhat, rhohat)
    dev_obs = _deviance(counts, phat)
    rng = np.random.RandomState(seed)
    sim_dev = []
    for _ in range(int(replicates)):
        sim = rng.multinomial(int(n), phat).astype(float)
        fit = fit_mle_nine(sim, res=120, refine_steps=0)
        p_sim = nine_cell_probs(0.0, fit["d"], fit["rho"])
        sim_dev.append(_deviance(sim, p_sim))
    sim_dev = np.asarray(sim_dev)
    p_value = (1.0 + float(np.sum(sim_dev >= dev_obs))) / (int(replicates) + 1.0)
    return {"deviance_observed": round(dev_obs, 4), "p_value": round(p_value, 6), "replicates": int(replicates)}


def representable_split_max(
    d_range: Iterable[float], rho_range: Iterable[float]
) -> dict:
    """Largest P(WL or LW) representable over the declared d/rho envelope at adv=0."""
    best = None
    for d in d_range:
        for rho in rho_range:
            s = split_rate(0.0, d, rho)
            if best is None or s > best["split"]:
                best = {"split": s, "d": d, "rho": rho}
    return best


def lower_one_sided_95(p_hat: float, n: int) -> float:
    z = 1.6448536269514722
    se = math.sqrt(max(0.0, p_hat * (1.0 - p_hat)) / max(1, n))
    return max(0.0, p_hat - z * se)


def upper_one_sided_95(p_hat: float, n: int) -> float:
    z = 1.6448536269514722
    se = math.sqrt(max(0.0, p_hat * (1.0 - p_hat)) / max(1, n))
    return min(1.0, p_hat + z * se)


# ---------------------------------------------------------------------------
# Pair-complete sequential LLR (point hypotheses H0: -margin, H1: 0)
# ---------------------------------------------------------------------------


def llr_weight_per_category(margin_elo: float, draw_prob: float, agreement_rho: float) -> np.ndarray:
    p_h0 = five_category_probs(-float(margin_elo), draw_prob, agreement_rho)
    p_h1 = five_category_probs(0.0, draw_prob, agreement_rho)
    return np.log(np.clip(p_h1 / p_h0, 1e-300, None))


def run_confirm_sprt(
    pair_sums: Iterable[float],
    margin_elo: float,
    alpha: float,
    beta: float,
    max_pairs: int,
    draw_prob: float,
    agreement_rho: float,
) -> dict:
    """Sequential LLR over complete color-swapped pairs (never mid-pair).

    ``pair_sums`` values are each a complete pair's candidate score sum
    S in {0, .5, 1, 1.5, 2}. Returns the SPRT record with stop reason
    accept_noninferiority / reject_noninferiority / max_pairs_inconclusive.
    """
    a = math.log((1.0 - beta) / alpha)
    b = math.log(beta / (1.0 - alpha))
    w = llr_weight_per_category(margin_elo, draw_prob, agreement_rho)
    llr = 0.0
    history = []
    stop = ""
    for idx, s in enumerate(pair_sums, start=1):
        if idx > max_pairs:
            break
        llr += float(w[five_idx_from_sum(float(s))])
        history.append({"complete_pairs": idx, "llr": round(llr, 4)})
        if llr >= a:
            stop = "accept_noninferiority"
            break
        if llr <= b:
            stop = "reject_noninferiority"
            break
    if not stop:
        stop = "max_pairs_inconclusive"
    return {
        "method": "complete_pair_five_category_llr",
        "margin_elo": float(margin_elo),
        "alpha": float(alpha),
        "beta": float(beta),
        "boundaries": {"accept_llr": round(a, 4), "reject_llr": round(b, 4)},
        "max_pairs": int(max_pairs),
        "complete_pairs": len(history),
        "llr": round(llr, 4),
        "llr_history": history,
        "stop_reason": stop,
        "outcome": "accept_noninferiority" if stop == "accept_noninferiority" else (
            "reject_noninferiority" if stop == "reject_noninferiority" else "inconclusive"
        ),
    }


def group_games_into_pairs(game_scores: list[float]) -> tuple[list[float], int]:
    """Pair consecutive color-swapped game scores; return (pair sums, incomplete games)."""
    pairs = [float(game_scores[i]) + float(game_scores[i + 1]) for i in range(0, len(game_scores) - 1, 2)]
    return pairs, len(game_scores) % 2


def simulate_oc_replicates(
    true_advantage_elo: float,
    draw_prob: float,
    agreement_rho: float,
    margin_elo: float,
    max_pairs: int,
    n_replicates: int,
    seed: int,
) -> dict:
    """Vectorized operating-characteristic simulation of the exact SPRT.

    Each replicate plays up to ``max_pairs`` complete pairs from the true
    five-category distribution; boundaries only checked after a pair.
    """
    # alpha/beta are frozen contract constants (0.05 / 0.10) so the simulation
    # and the runtime engine use the same boundaries.
    alpha, beta = 0.05, 0.10
    a = math.log((1.0 - beta) / alpha)
    b = math.log(beta / (1.0 - alpha))
    p5 = five_category_probs(true_advantage_elo, draw_prob, agreement_rho)
    cum = np.cumsum(p5)
    w = llr_weight_per_category(margin_elo, draw_prob, agreement_rho)
    rng = np.random.RandomState(seed)
    n = int(n_replicates)
    llr = np.zeros(n)
    status = np.zeros(n, dtype=np.int8)  # 0 running, 1 accept, 2 reject
    for _ in range(1, int(max_pairs) + 1):
        active = status == 0
        if not np.any(active):
            break
        u = rng.random(n)
        idx = np.searchsorted(cum, u)
        llr[active] += w[idx[active]]
        acc = active & (llr >= a)
        rej = active & (llr <= b)
        status[acc] = 1
        status[rej] = 2
    accept = int(np.sum(status == 1))
    reject = int(np.sum(status == 2))
    return {
        "accept": accept,
        "reject": reject,
        "inconclusive": n - accept - reject,
        "n_replicates": n,
        "seed": seed,
        "alpha": alpha,
        "beta": beta,
        "accept_llr": round(a, 4),
        "reject_llr": round(b, 4),
    }
