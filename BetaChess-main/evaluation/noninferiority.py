#!/usr/bin/env python
"""One-sided non-inferiority SPRT over decisive color-swapped pairs.

Used ONLY for the pre-registered Phase-3 confirmation decision (see
``evaluation/confirm_contract.py``). It is a decisive-pair engine:

- A trial is ONE complete color-swapped pair.
- A pair is *decisive* when both games have the same winner:
    2-0 -> candidate superior (success), 0-2 -> control superior (failure).
- A split 1-1 pair is non-informative for this model and is EXCLUDED (recorded
  as ``split_pairs``). This is a documented approximation: with near-equal nets
  most pairs split, so the decisive-pair sample is much smaller than the raw
  game count and power is limited. The raw equal-odds trajectory from the arena
  is reported alongside for transparency.

Hypotheses (one-sided, Elo margin delta):
    p(a)  = 1 / (1 + 10**(-a/400))                      # per-game point prob
    P_h0  = P(pair decisive AND candidate wins | advantage = -delta)
    P_h1  = P(pair decisive AND candidate wins | advantage = 0)
    with P(adv) = p^2 / (p^2 + (1-p)^2)   (conditional on decisiveness)

    H0: p_pair_h0  (candidate loses the practical margin or more)
    H1: p_pair_h1  (candidate is no worse than control)
    A = ln((1-beta)/alpha)   B = ln(beta/(1-alpha))

LLR updates only after a complete pair; stopping never happens mid-pair.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def _point_prob(elo_advantage: float) -> float:
    """P(candidate scores a point in one game) given the Elo advantage."""
    return 1.0 / (1.0 + 10.0 ** (-elo_advantage / 400.0))


def _conditional_decisive_win_prob(elo_advantage: float) -> float:
    p = _point_prob(elo_advantage)
    num = p * p
    denom = num + (1.0 - p) * (1.0 - p)
    return num / max(denom, 1e-12)


def decisive_pair_success(pair_score_sum: float) -> bool | None:
    """Classify one color-swapped pair: True=2-0, False=0-2, None=split."""
    if pair_score_sum == 2.0:
        return True
    if pair_score_sum == 0.0:
        return False
    return None


def noninferiority_sprt(
    pair_scores: Iterable[float],
    margin_elo: float,
    alpha: float,
    beta: float,
    max_pairs: int,
) -> dict:
    """One-sided non-inferiority SPRT over decisive pairs (pair-complete).

    ``pair_scores`` yields each complete color-swapped pair's candidate score
    sum (0.0, 1.0, or 2.0). Stops only after a complete pair. Returns a result
    dict with stop reason accept_noninferiority / reject_noninferiority /
    max_pairs_inconclusive and full accounting (never decides mid-pair).
    """
    p_h0 = _conditional_decisive_win_prob(-float(margin_elo))  # candidate at the loss margin
    p_h1 = _conditional_decisive_win_prob(0.0)  # equal strength
    a = math.log((1.0 - float(beta)) / float(alpha))
    b = math.log(float(beta) / (1.0 - float(alpha)))

    success = 0
    decisive = 0
    total = 0
    split = 0
    llr = 0.0
    llr_history: list[dict] = []
    stop_reason = ""

    for raw in pair_scores:
        total += 1
        outcome = decisive_pair_success(float(raw))
        if outcome is None:
            split += 1
        else:
            decisive += 1
            success += 1 if outcome else 0
            failure = decisive - success
            llr = success * math.log(p_h1 / p_h0) + failure * math.log((1.0 - p_h1) / (1.0 - p_h0))
            llr_history.append(
                {
                    "complete_pairs": total,
                    "decisive_pairs": decisive,
                    "split_pairs": split,
                    "successes": success,
                    "llr": round(llr, 4),
                }
            )
        if total >= max_pairs:
            break
        if llr >= a:
            stop_reason = "accept_noninferiority"
            break
        if llr <= b:
            stop_reason = "reject_noninferiority"
            break

    if not stop_reason:
        stop_reason = "max_pairs_inconclusive"
    rate = success / max(1, decisive)
    return {
        "method": "decisive_pair_binomial_sprt",
        "hypotheses": {
            "h0": f"p_dec_pair <= {p_h0:.6f} (candidate at -{margin_elo} Elo)",
            "h1": f"p_dec_pair >= {p_h1:.6f} (equal strength)",
        },
        "margin_elo": float(margin_elo),
        "alpha": float(alpha),
        "beta": float(beta),
        "boundaries": {"accept_llr": round(a, 4), "reject_llr": round(b, 4)},
        "max_pairs": int(max_pairs),
        "p_h0": round(p_h0, 6),
        "p_h1": round(p_h1, 6),
        "complete_pairs": total,
        "decisive_pairs": decisive,
        "split_pairs": split,
        "successes": success,
        "success_rate_decisive": round(rate, 4),
        "llr": round(llr, 4),
        "llr_history": llr_history,
        "stop_reason": stop_reason,
        "outcome": "accept_noninferiority" if stop_reason == "accept_noninferiority" else (
            "reject_noninferiority" if stop_reason == "reject_noninferiority" else "inconclusive"
        ),
        "approximation_note": (
            "decisive-pair model: split (1-1) pairs carry no evidence and are excluded; "
            "near-equal models therefore yield a small decisive sample and limited power — "
            "report the raw equal-odds arena result alongside this decision"
        ),
    }
