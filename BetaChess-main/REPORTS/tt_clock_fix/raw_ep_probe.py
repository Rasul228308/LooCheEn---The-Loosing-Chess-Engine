import json
import sys
import time

sys.path.insert(0, ".")
import betachess_native as native
import numpy as np

from tests.test_tt_clock_reuse import FEN_EP_NONE, FEN_EP_RAW, _params, _search, ep_infer


def timed(handle, fen):
    t0 = time.perf_counter()
    r = _search(handle, fen)
    r["wall_ms"] = (time.perf_counter() - t0) * 1000.0
    return r


def pack(r):
    return {
        "inference_count": r["inference_count"],
        "tt_hits": r["tt_hits"],
        "q": r["q"],
        "root_visits": r["root_visits"],
        "policy_argmax": int(np.argmax(r["policy"])),
        "policy_sum": float(np.asarray(r["policy"]).sum()),
        "wall_ms": r["wall_ms"],
        "_policy": np.asarray(r["policy"]).tolist(),
    }


warm = native.UctSearch(_params(), ep_infer, seed=0)
raw = pack(timed(warm, FEN_EP_RAW))
none_warm = pack(timed(warm, FEN_EP_NONE))
none_fresh = pack(timed(native.UctSearch(_params(), ep_infer, seed=0), FEN_EP_NONE))
same_policy = bool(np.allclose(none_warm["_policy"], none_fresh["_policy"], atol=1e-6))
for d in (raw, none_warm, none_fresh):
    d.pop("_policy")
print(
    json.dumps(
        {
            "extension": native.__file__,
            "raw": raw,
            "none_warm": none_warm,
            "none_fresh": none_fresh,
            "same_policy_as_fresh": same_policy,
            "same_q_and_visits_as_fresh": abs(none_warm["q"] - none_fresh["q"]) <= 1e-6
            and none_warm["root_visits"] == none_fresh["root_visits"],
        },
        indent=1,
    )
)
