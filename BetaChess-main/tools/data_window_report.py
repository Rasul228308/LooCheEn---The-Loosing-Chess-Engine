"""Per-iteration data-window report (offline — no training, no self-play).

Walks datasets/iter{start..end} and logs, per window and per source: row
count, unique states (exact dedup), duplicate rate, source histogram,
target entropy p10/med/p90, support p10/med/p90, root-value mean/std,
action-index validity, mean policy/value weights, and exact-state overlap
with the previous window (key-level, uint64 (sum,xor) pair).

Context (2026-08-29): the recipe-restoration block regressed on the frozen
benchmark AND the frozen holdout with train+val loss rising in lockstep.
This report answers whether a full-recipe 800-game window is actually
diverse or whether it cycles through a narrow slice of similar states.

    python -m tools.data_window_report --start 22 --end 37
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from beta_chess.data_loader import (
    SOURCE_CODE_TO_LABEL,
    _concat_columnar,
    _iter_shard_files,
    _load_training_shard,
    dedup_columnar,
)
from encoding import MOVE_REPRESENTATION_SIZE

OUT_DEFAULT = "data_window_report.jsonl"


def _window_cd(iteration):
    d = f"datasets/iter{iteration}"
    if not os.path.isdir(d):
        return None
    parts = []
    for path in _iter_shard_files(d):
        try:
            cd = _load_training_shard(path, "selfplay")
            if cd is None or len(cd) == 0:
                continue
            parts.append(cd)
        except Exception as exc:
            print(f"[window] skip {path}: {exc}")
    return _concat_columnar(parts) if parts else None


def _state_keys(view):
    """uint64 (sum << 32 | xor) keys per state row (collision-free enough
    for a diagnostic; exact leakage checks use byte equality)."""
    v = np.ascontiguousarray(view).view(np.uint8).reshape(len(view), -1)
    s = v.sum(axis=1, dtype=np.uint64) & 0xFFFFFFFF
    x = np.bitwise_xor.reduce(v, axis=1).astype(np.uint64)
    return (s << 32) | x


def _overlap_ratio(prev_keys, cur_keys):
    if prev_keys is None or len(prev_keys) == 0 or len(cur_keys) == 0:
        return None
    common = np.intersect1d(np.unique(prev_keys), np.unique(cur_keys))
    return float(len(common) / len(np.unique(cur_keys)))


def window_report(iteration, prev_keys=None):
    cd = _window_cd(iteration)
    if cd is None:
        return None, prev_keys
    unique_cd = dedup_columnar(cd)
    support = np.diff(cd.policy_row_ptr)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(cd.policy_probs > 0.0, cd.policy_probs * np.log(cd.policy_probs), 0.0)
    row_entropy = -np.add.reduceat(logs, cd.policy_row_ptr[:-1])
    cur_keys = _state_keys(cd.states)
    valid_actions = (cd.policy_indices >= 0) & (cd.policy_indices < MOVE_REPRESENTATION_SIZE)
    codes, counts = np.unique(cd.sources, return_counts=True)
    per_source = {}
    for code in codes:
        m = cd.sources == code
        label = SOURCE_CODE_TO_LABEL.get(int(code), str(int(code)))
        per_source[label] = {
            "rows": int(m.sum()),
            "entropy_mean": round(float(np.mean(row_entropy[m])), 6),
            "support_mean": round(float(np.mean(support[m])), 6),
            "value_mean": round(float(np.mean(cd.values[m])), 6),
        }
    row = {
        "iteration": iteration,
        "shards": len([1 for _ in _iter_shard_files(f"datasets/iter{iteration}")]),
        "rows": len(cd),
        "unique_states": len(unique_cd),
        "duplicate_rate": round(1.0 - len(unique_cd) / max(1, len(cd)), 6),
        "source_histogram": {
            SOURCE_CODE_TO_LABEL.get(int(c), str(int(c))): int(n)
            for c, n in zip(codes, counts, strict=False)
        },
        "target_entropy_p10_med_p90": [round(float(p), 6) for p in np.percentile(row_entropy, [10, 50, 90])],
        "target_support_p10_med_p90": [round(float(p), 6) for p in np.percentile(support, [10, 50, 90])],
        "root_value_mean_std": [round(float(cd.values.mean()), 6), round(float(cd.values.std()), 6)],
        "action_index_valid_rate": round(float(valid_actions.mean()), 6),
        "mean_policy_weight": round(float(np.mean(cd.policy_weights)), 6),
        "mean_value_weight": round(float(np.mean(cd.value_weights)), 6),
        "overlap_with_prev_window": _overlap_ratio(prev_keys, cur_keys),
        "per_source": per_source,
    }
    return row, cur_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=22)
    parser.add_argument("--end", type=int, default=37)
    parser.add_argument("--out", default=OUT_DEFAULT)
    args = parser.parse_args()

    prev_keys = None
    with open(args.out, "a", encoding="utf-8") as f:
        for it in range(args.start, args.end + 1):
            row, prev_keys = window_report(it, prev_keys)
            if row is None:
                print(f"[window] iter{it}: no data")
                continue
            f.write(json.dumps(row, sort_keys=True) + "\n")
            overlap = row["overlap_with_prev_window"]
            print(
                f"[window] iter{it:2d}: rows={row['rows']:7d} unique={row['unique_states']:7d} "
                f"dup={row['duplicate_rate']:.3f} entropy_med={row['target_entropy_p10_med_p90'][1]:.3f} "
                f"support_med={row['target_support_p10_med_p90'][1]:.1f} "
                f"value={row['root_value_mean_std'][0]:+.3f} "
                f"overlap_prev={overlap:.3f}" if overlap is not None else
                f"[window] iter{it:2d}: rows={row['rows']:7d} unique={row['unique_states']:7d} "
                f"dup={row['duplicate_rate']:.3f} entropy_med={row['target_entropy_p10_med_p90'][1]:.3f} "
                f"support_med={row['target_support_p10_med_p90'][1]:.1f} "
                f"value={row['root_value_mean_std'][0]:+.3f}"
            )
    print(f"[window] report appended to {args.out}")


if __name__ == "__main__":
    main()
