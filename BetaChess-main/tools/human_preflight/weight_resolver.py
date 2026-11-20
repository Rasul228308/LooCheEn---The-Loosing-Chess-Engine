#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Resolve human row weights once from raw factors and versioned config.

No trainer integration; this is the contract used by actual_loss.py and the
sampling manifests. A row carrying baked policy_weight/value_weight is rejected
to prevent source/default double multiplication.
"""
from __future__ import annotations

import gzip
import json
import statistics
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out" / "weight_resolution.json"
DATA = Path("/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/prepared/human-antichess-prefight-v1-20261101.train.clean.jsonl.gz")


def resolve(row: dict, lambda_h: float = 0.035) -> dict:
    if "policy_weight" in row or "value_weight" in row or "lambda_h" in row:
        raise ValueError("baked weight/lambda field present; refuse double weighting")
    for key in ("rating_factor", "length_factor", "speed_factor", "outcome_reliability"):
        if key not in row:
            raise ValueError(f"missing raw factor {key}")
    wp = float(row["rating_factor"]) * float(row["length_factor"]) * float(row["speed_factor"])
    wv = float(row["outcome_reliability"])
    if not (0.0 <= wp <= 1.1 + 1e-9 and 0.0 <= wv <= 1.0):
        raise ValueError("raw factor out of range")
    if not lambda_h > 0:
        raise ValueError("lambda_h must be positive")
    return {
        "source": "human",
        "policy_weight": wp,
        "human_value_weight": wv,
        "lambda_h": float(lambda_h),
        "effective_human_value_coefficient": float(lambda_h) * wv,
    }


def main() -> int:
    # Analytic fixtures.
    base = {"rating_factor": 0.75, "length_factor": 1.1, "speed_factor": 0.7, "outcome_reliability": 0.5}
    r = resolve(base)
    assert abs(r["policy_weight"] - 0.75 * 1.1 * 0.7) < 1e-12
    assert abs(r["effective_human_value_coefficient"] - 0.035 * 0.5) < 1e-12
    for bad in (
        dict(base, policy_weight=0.9),
        dict(base, value_weight=0.9),
        dict(base, lambda_h=0.5),
    ):
        try:
            resolve(bad)
            raise AssertionError("baked weight accepted")
        except ValueError:
            pass

    rows = 0
    wp = []
    wv = Counter()
    rf = Counter(); lf = Counter(); sf = Counter()
    baked = 0
    with gzip.open(DATA, "rt") as f:
        for line in f:
            row = json.loads(line)
            rows += 1
            if "policy_weight" in row or "value_weight" in row:
                baked += 1
            res = resolve(row)
            wp.append(res["policy_weight"])
            wv[res["human_value_weight"]] += 1
            rf[row["rating_factor"]] += 1; lf[row["length_factor"]] += 1; sf[row["speed_factor"]] += 1
    report = {
        "status": "PASS",
        "rows": rows,
        "baked_weight_rows": baked,
        "policy_weight_mean_min_max": [statistics.mean(wp), min(wp), max(wp)],
        "value_reliability_counts": {str(k): v for k, v in wv.items()},
        "rating_factor_counts": {str(k): v for k, v in rf.items()},
        "length_factor_counts": {str(k): v for k, v in lf.items()},
        "speed_factor_counts": {str(k): v for k, v in sf.items()},
        "lambda_h": 0.035,
        "note": "Resolve once from raw factors; no source default and no per-row baked weight. Actual loss uses this policy_weight and human_value_weight.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
