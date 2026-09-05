#!/usr/bin/env python
"""Phase-2.6 fixed-budget paired-score non-inferiority (nonparametric).

Inference (FROZEN):
  - Analysis unit: one complete color-swapped pair.
  - Pair score: Y_i = (candidate_game_score_1 + candidate_game_score_2)/2.
  - Threshold:  mu(-10) = 1/(1+10^(10/400)) ~ 0.48556  (expected score at a
    10-Elo disadvantage).
  - Decision:   direct non-inferiority clears iff the one-sided 95% LOWER bound
    of mean(Y) exceeds mu(-10). Percentile bootstrap => the 5th percentile of
    the bootstrap distribution of mean(Y).
  - Bootstrap:  stratified complete-pairs-within-fixed-FEN percentile bootstrap.
    Pairs are resampled WITHIN each FEN stratum (the FEN set is a fixed
    experimental design; never split the two games of a pair). Stratum weights
    are the frozen per-FEN pair counts.
  - Budget:     2000 complete pairs / 4000 games, NO statistical early stopping.
  - Scope:      the conclusion is CONDITIONAL on the fixed FEN suite, bridge
    schedule, and pair/seed allocation (not population-wide generalization).
"""

from __future__ import annotations

import hashlib

import numpy as np

MU_MINUS_10 = 1.0 / (1.0 + 10.0 ** (10.0 / 400.0))  # ~0.4855615


def pair_score(s1: float, s2: float) -> float:
    """Y_i for one complete pair = average candidate score over both games."""
    return (float(s1) + float(s2)) / 2.0


def schedule_hashes(fen_list: list[str], fen_file_bytes: bytes | None = None) -> dict:
    """Identity hashes for the frozen opening schedule."""
    return {
        "fen_file_sha256": hashlib.sha256(fen_file_bytes).hexdigest() if fen_file_bytes else None,
        "ordered_fen_schedule_sha256": hashlib.sha256(
            "\n".join(str(f) for f in fen_list).encode("utf-8")
        ).hexdigest(),
        "num_fens": len(fen_list),
    }


def balanced_fen_counts(fen_list: list[str], total_pairs: int) -> dict[str, int]:
    """Balanced integer pair allocation across FENs (biggest-remainder)."""
    f = len(fen_list)
    base, rem = divmod(total_pairs, f)
    counts = dict.fromkeys(fen_list, base)
    for fen in fen_list[:rem]:
        counts[fen] += 1
    if sum(counts.values()) != total_pairs:
        raise ValueError("fen pair allocation does not sum to the total budget")
    return counts


def schedule_allocation(fen_list: list[str], total_pairs: int, seed: int) -> dict:
    """Persist the exact per-pair -> FEN allocation and per-pair seeds."""
    counts = balanced_fen_counts(fen_list, total_pairs)
    rng = np.random.RandomState(seed)
    rows = []
    pair_id = 0
    for fen, n in counts.items():
        for _ in range(n):
            rows.append(
                {
                    "pair_id": pair_id,
                    "fen": fen,
                    "seed_game1": int(rng.randint(0, 2**31 - 1)),
                    "seed_game2": int(rng.randint(0, 2**31 - 1)),
                }
            )
            pair_id += 1
    return {
        "seed": seed,
        "total_pairs": total_pairs,
        "fen_counts": counts,
        "pairs": rows,
    }


def stratified_bootstrap_lcb(
    y_by_fen: dict[str, np.ndarray], fen_counts: dict[str, int], b_replicates: int, seed: int
) -> float:
    """One-sided 95% (5th percentile) stratified bootstrap LCB of mean(Y).

    Resamples complete pairs independently WITHIN each FEN using the frozen
    per-FEN counts (weights); never splits a pair; FEN set is a fixed design.
    """
    fen_names = sorted(y_by_fen.keys())
    if set(fen_names) != set(fen_counts.keys()):
        raise ValueError("y_by_fen strata do not match the frozen fen_counts")
    bs_means = np.empty(int(b_replicates))
    rng = np.random.RandomState(seed)
    for r in range(int(b_replicates)):
        vals = []
        for fen in fen_names:
            n = int(fen_counts[fen])
            pool = y_by_fen[fen]
            idx = rng.randint(0, len(pool), size=n)
            vals.append(pool[idx])
        bs_means[r] = float(np.concatenate(vals).mean())
    return float(np.percentile(bs_means, 5.0))


def evaluate_pair_records(
    pair_records: list[dict],
    fen_counts: dict[str, int],
    b_replicates: int = 2000,
    seed: int = 0,
    threshold: float = MU_MINUS_10,
) -> dict:
    """Decision record over an observed fixed-budget pair sample.

    ``pair_records``: per complete pair {fen, pair_id, s1, s2} (scores relative
    to the candidate). Asserts no early stopping (all budget pairs consumed).
    """
    expected = sum(fen_counts.values())
    if len(pair_records) != expected:
        raise ValueError(
            f"pair sample size {len(pair_records)} != frozen budget {expected} "
            f"(no statistical early stopping; fixed budget only)"
        )
    y_by_fen: dict[str, np.ndarray] = {}
    for rec in pair_records:
        fen = str(rec["fen"])
        if fen not in fen_counts:
            raise ValueError(f"pair fen {fen!r} not in the frozen schedule")
        y = pair_score(rec["s1"], rec["s2"])
        y_by_fen.setdefault(fen, []).append(y)
    y_by_fen = {k: np.asarray(v, dtype=float) for k, v in y_by_fen.items()}
    mean_y = float(np.mean(np.concatenate(list(y_by_fen.values()))))
    lcb = stratified_bootstrap_lcb(y_by_fen, fen_counts, b_replicates, seed)
    return {
        "n_pairs": expected,
        "mean_y": round(mean_y, 6),
        "lcb95": round(lcb, 6),
        "threshold_mu_minus_10": round(threshold, 6),
        "clear_noninferiority": bool(lcb > threshold),
        "bootstrap_quantile": 0.05,
        "statistical_early_stopping": False,
    }


def identity_record(
    fen_schedule_hashes: dict,
    fen_counts: dict[str, int],
    candidate_hash: str,
    control_hash: str,
    evaluator_git_sha: str | None,
    protocol: dict,
) -> dict:
    """Persist the full frozen identity controls for one direct comparison."""
    return {
        "fen_schedule": fen_schedule_hashes,
        "fen_counts": fen_counts,
        "candidate_checkpoint_sha256": candidate_hash,
        "control_checkpoint_sha256": control_hash,
        "evaluator_git_sha": evaluator_git_sha,
        "protocol": protocol,
    }
