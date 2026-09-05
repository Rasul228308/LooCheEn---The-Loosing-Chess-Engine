#!/usr/bin/env python
"""Phase-2.6 OC simulation data-generating model (SIMULATION ONLY).

Frozen exponential-tilt family used ONLY to assess operating characteristics of
the fixed-budget paired-score bootstrap. It is NOT a Phase-3 likelihood, is
never fit to Phase-3 data, and never alters the bootstrap decision threshold.

  - q0(S): empirical five-category complete-pair-score distribution from the
    retained near-equal opening-bridge calibration cohort (weak-vs-strong and
    protocol-mismatched records excluded, identical inclusion rules to
    tools/confirm_preflight.py).
  - tilt:  q_theta(S) ~ q0(S)*exp(theta*S), with theta solved so that
    E[S/2] = mu(Delta) for EVERY scenario INCLUDING Delta = 0 (mu(0) = 0.5).
  - Ordered outcomes are then drawn from the frozen empirical conditional
    composition P(X,Y | S), preserving the observed mirror/anticorrelated
    structure at the within-S level.
  - Attainability: if q0 support cannot attain a required target mean, raise
    simulation_support_insufficient (no parametric fallback, no scenario
    removal).
"""

from __future__ import annotations

import numpy as np

from evaluation.pair_confirm import (
    CELL_ORDER,
    S_LEVELS,
    cell_score_pair,
)

STRESS_NINE_CELL = {  # full support, E[candidate game score]=0.5, P(WL or LW)=0.60
    ("W", "W"): 0.10,
    ("W", "D"): 0.045,
    ("W", "L"): 0.30,
    ("D", "W"): 0.045,
    ("D", "D"): 0.02,
    ("D", "L"): 0.045,
    ("L", "W"): 0.30,
    ("L", "D"): 0.045,
    ("L", "L"): 0.10,
}


def mu_delta(advantage_elo: float) -> float:
    """Expected single-game candidate score at an Elo advantage."""
    return 1.0 / (1.0 + 10.0 ** (-float(advantage_elo) / 400.0))


def _cell_to_s_idx(a: str, b: str) -> int:
    s = cell_score_pair(a, b)
    return S_LEVELS.index(s)


def calibration_structures():
    """Empirical q0(S) and P(X,Y|S) from the retained near-equal cohort.

    Lazy-loads the frozen inclusion rules from tools/confirm_preflight.py so the
    cohort definition is identical to the (blocked) positive-agreement preflight.
    """
    from tools.confirm_preflight import _cohort_pairs, load_inclusion_table

    _, table = load_inclusion_table()
    tokens = _cohort_pairs(table)
    s_counts = np.zeros(len(S_LEVELS), dtype=float)
    cond = np.zeros((len(S_LEVELS), len(CELL_ORDER)), dtype=float)
    for (a, b), _rid in tokens:
        si = _cell_to_s_idx(a, b)
        ci = CELL_ORDER.index((a, b))
        s_counts[si] += 1
        cond[si, ci] += 1
    total = float(s_counts.sum())
    if total <= 0:
        raise RuntimeError("empty calibration cohort")
    q0 = s_counts / total
    with np.errstate(divide="ignore", invalid="ignore"):
        cond_p = cond / np.clip(s_counts[:, None], 1e-300, None)
    cond_p = np.nan_to_num(cond_p, nan=0.0)
    return q0, cond_p, int(total)


def attainable_mean_range(q0: np.ndarray) -> tuple[float, float]:
    support = [S_LEVELS[i] / 2.0 for i in range(len(S_LEVELS)) if q0[i] > 0.0]
    return min(support), max(support)


def solve_tilt_theta(q0: np.ndarray, target_mu: float) -> tuple[float, np.ndarray]:
    """Solve theta so E[S/2] under q_theta = target_mu. Raises on insufficiency."""
    q0 = np.asarray(q0, dtype=float)
    lo_mean, hi_mean = attainable_mean_range(q0)
    eps = 1e-9
    if not (lo_mean + eps <= target_mu <= hi_mean - eps):
        raise RuntimeError(
            f"simulation_support_insufficient: target mu={target_mu:.5f} outside "
            f"attainable range [{lo_mean:.5f}, {hi_mean:.5f}] of the empirical q0 support"
        )
    s = np.asarray(S_LEVELS, dtype=float)

    def _mean(theta: float) -> float:
        logw = theta * s + np.log(np.clip(q0, 1e-300, None))
        m = np.max(logw)
        w = np.exp(logw - m)
        w /= w.sum()
        return float(np.sum(w * s) / 2.0)

    # Robust monotone scan + bisection (mean(theta) is strictly increasing).
    grid = np.linspace(-60.0, 60.0, 1201)
    means = np.asarray([_mean(t) for t in grid])
    idx = np.flatnonzero(means >= target_mu)
    if idx.size == 0 or idx[0] == 0:
        raise RuntimeError(
            f"simulation_support_insufficient: no tilt root for target mu={target_mu:.5f}"
        )
    i = int(idx[0])
    lo, hi = float(grid[i - 1]), float(grid[i])
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _mean(mid) < target_mu:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    return theta, _mean(theta)


def sample_pairs_from_tilt(
    q0: np.ndarray,
    cond_p: np.ndarray,
    theta: float,
    n_pairs: int,
    seed: int,
) -> list[tuple[str, str, float]]:
    """Draw n complete pairs: S from q_theta then cell from P(X,Y|S)."""
    s = np.asarray(S_LEVELS, dtype=float)
    logw = theta * s + np.log(np.clip(q0, 1e-300, None))
    m = np.max(logw)
    w = np.exp(logw - m)
    w /= w.sum()
    rng = np.random.RandomState(seed)
    s_idx = rng.choice(len(S_LEVELS), size=n_pairs, p=w)
    cells = []
    for si in s_idx:
        cell_p = cond_p[int(si)]
        support = np.flatnonzero(cell_p > 0.0)
        if len(support) == 0:
            raise RuntimeError(f"no conditional composition for S={S_LEVELS[int(si)]}")
        probs = cell_p[support]
        probs = probs / probs.sum()
        ci = int(rng.choice(support, p=probs))
        a, b = CELL_ORDER[ci]
        cells.append((a, b, cell_score_pair(a, b) / 2.0))
    return cells


def conditional_composition_error(
    sample_cells: list[tuple[str, str, float]], cond_p: np.ndarray
) -> float:
    """Max absolute deviation of sampled P(X,Y|S) from the frozen conditional."""
    counts = np.zeros((len(S_LEVELS), len(CELL_ORDER)), dtype=float)
    s_counts = np.zeros(len(S_LEVELS), dtype=float)
    for (a, b, _y) in sample_cells:
        si = _cell_to_s_idx(a, b)
        counts[si, CELL_ORDER.index((a, b))] += 1
        s_counts[si] += 1
    max_err = 0.0
    for si in range(len(S_LEVELS)):
        if s_counts[si] == 0:
            continue
        observed = counts[si] / s_counts[si]
        support = cond_p[si] > 0.0
        if not np.any(support):
            continue
        err = float(np.max(np.abs(observed - cond_p[si])))
        max_err = max(max_err, err)
    return max_err


def stress_mean_and_split() -> dict:
    probs = np.array([STRESS_NINE_CELL[cell] for cell in CELL_ORDER], dtype=float)
    if abs(float(probs.sum()) - 1.0) > 1e-12:
        raise RuntimeError("stress nine-cell table must sum to 1")
    cells_mean = 0.0
    for (a, b), p in STRESS_NINE_CELL.items():
        cells_mean += p * (cell_score_pair(a, b) / 2.0)
    split = STRESS_NINE_CELL[("W", "L")] + STRESS_NINE_CELL[("L", "W")]
    return {"candidate_mean_score": float(cells_mean), "p_wl_or_lw": float(split), "probs": probs}


def sample_pairs_from_nine_cell(probs: np.ndarray, n_pairs: int, seed: int) -> list[tuple[str, str, float]]:
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(CELL_ORDER), size=n_pairs, p=probs)
    return [(CELL_ORDER[int(i)][0], CELL_ORDER[int(i)][1], cell_score_pair(*CELL_ORDER[int(i)]) / 2.0) for i in idx]
