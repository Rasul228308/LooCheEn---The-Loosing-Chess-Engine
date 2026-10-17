"""Level B: matched before/after native-search benchmark for the clock-aware
TT + subtree-reuse fix.

Same mock evaluator, positions, seed, read budget, and params for both builds;
only the native extension differs (selected via PYTHONPATH overlay).

Usage (from BetaChess-main/):
    python <this> <label>
Prints one JSON object with all measurements to stdout.
"""

import json
import sys
import time

sys.path.insert(0, ".")

import betachess_native as native  # noqa: E402
import numpy as np  # noqa: E402

from tests.test_tt_clock_reuse import (  # noqa: E402
    FEN_C0,
    FEN_C60,
    FEN_C98,
    NUM_READS,
    START_FEN,
    _params,
    _search,
    clock_infer,
)

POSITIONS = {
    "startpos_c0": (FEN_C0, []),
    "startpos_c60": (FEN_C60, []),
    "startpos_c98": (FEN_C98, []),
    "quiet_kp_c0": ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", []),
    "continuation": (START_FEN, ["e2e4", "e7e5"]),
}


def timed_search(handle, fen, moves):
    t0 = time.perf_counter()
    r = _search(handle, fen, moves)
    r["wall_ms"] = (time.perf_counter() - t0) * 1000.0
    return r


def run_all(label):
    out = {"label": label, "extension": native.__file__, "num_reads": NUM_READS, "seed": 0}

    # S1: control — fresh handle per position (no reuse possible).
    out["S1_fresh_control"] = {}
    for name, (fen, moves) in POSITIONS.items():
        h = native.UctSearch(_params(), clock_infer, seed=0)
        out["S1_fresh_control"][name] = timed_search(h, fen, moves)

    # S2: persistent handle cross-clock sequence startpos_c0 -> startpos_c60.
    # The second step's agreement with the fresh reference shows whether the
    # cross-clock root/TT was wrongly reused.
    h = native.UctSearch(_params(), clock_infer, seed=0)
    s2_first = timed_search(h, *POSITIONS["startpos_c0"])
    s2_second = timed_search(h, *POSITIONS["startpos_c60"])
    s2_ref = out["S1_fresh_control"]["startpos_c60"]
    out["S2_cross_clock"] = {
        "step1": s2_first,
        "step2": s2_second,
        "step2_matches_fresh": bool(
            s2_second["best"] == s2_ref["best"]
            and abs(s2_second["q"] - s2_ref["q"]) <= 1e-6
            and np.allclose(s2_second["policy"], s2_ref["policy"], atol=1e-6)
        ),
    }

    # S3: same-position repeat on one handle (useful caching preserved).
    h = native.UctSearch(_params(), clock_infer, seed=0)
    out["S3_same_clock_repeat"] = {
        "first": timed_search(h, *POSITIONS["startpos_c0"]),
        "second": timed_search(h, *POSITIONS["startpos_c0"]),
    }

    # S4: exact-continuation repeat (legitimate subtree reuse preserved).
    h = native.UctSearch(_params(), clock_infer, seed=0)
    out["S4_continuation_repeat"] = {
        "first": timed_search(h, *POSITIONS["continuation"]),
        "second": timed_search(h, *POSITIONS["continuation"]),
        "fresh_ref": out["S1_fresh_control"]["continuation"],
    }

    return out


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "unlabeled"

    def _json_default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        return float(o)

    def _summarize(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "policy" and isinstance(v, np.ndarray):
                    top = np.argsort(v)[-5:][::-1]
                    out["policy_argmax"] = int(np.argmax(v))
                    out["policy_top5"] = [[int(i), float(v[i])] for i in top]
                    out["policy_sum"] = float(v.sum())
                else:
                    out[k] = _summarize(v)
            return out
        if isinstance(obj, list):
            return [_summarize(x) for x in obj]
        return obj

    print(json.dumps(_summarize(run_all(label)), indent=1, default=_json_default))
