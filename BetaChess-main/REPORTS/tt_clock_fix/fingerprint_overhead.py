"""Contract A fingerprint/guard overhead measurement (reproducible).

Separates, for one deterministic mock evaluator (halfmove-clock plane, so every
search does real work):

1. handle construction  - one-time fingerprint + signature + native UctSearch build,
2. unchanged-model checks - steady-state fast-signature guard per search,
3. identical-reload rehashing - content re-hash after an accepted identical
   ``load_state_dict`` (suspicious fast mismatch -> equal bytes -> accept),
4. versionless fallback - inference tensors -> full content hash every search.

Prints one JSON object with all measurements to stdout.

Usage (from BetaChess-main/):
    python REPORTS/tt_clock_fix/fingerprint_overhead.py
"""

import json
import platform
import sys
import time

sys.path.insert(0, ".")

import chess  # noqa: E402
import chess.variant  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from search.native_search import NativeSearchHandle  # noqa: E402
from tests.test_evaluator_generation import ClockQNet, _params  # noqa: E402


def _ms(fn):
    t0 = time.perf_counter()
    out = fn()
    return float((time.perf_counter() - t0) * 1000.0), out


def run_all():
    out = {"sections": {}}

    out["environment"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": platform.machine(),
        "cuda_available": bool(torch.cuda.is_available()),
        # Device synchronization / transfers: NOT performed by the guard or the
        # timings below (host-side wall clock only; the versionless fallback net
        # runs forward under torch.inference_mode on CPU tensors).
    }

    # 1. Construction: one-time fingerprint + signature + native UctSearch build.
    net = ClockQNet()
    t0 = time.perf_counter()
    handle = NativeSearchHandle(net, _params())
    out["sections"]["construction_ms"] = float((time.perf_counter() - t0) * 1000.0)

    # 2. Unchanged-model checks: steady-state fast-signature guard per search.
    board = chess.variant.AntichessBoard()
    per_search = []
    for _ in range(3):
        elapsed, _ = _ms(lambda: handle.search(board, 8, False, "eval"))
        per_search.append(elapsed)
    out["sections"]["unchanged_model_checks_per_search_ms"] = per_search

    # 3. Identical-reload rehashing: identical load_state_dict -> suspicious
    #    fast mismatch -> content re-hash -> equal -> accepted.
    state = {name: value.detach().clone() for name, value in net.state_dict().items()}
    net.load_state_dict(state)
    elapsed, _ = _ms(lambda: handle.search(board, 8, False, "eval"))
    out["sections"]["identical_reload_rehash_ms"] = elapsed

    # 4. Versionless fallback: inference tensors -> content hash on every search.
    with torch.inference_mode():
        net_iv = ClockQNet()
    t0 = time.perf_counter()
    handle_iv = NativeSearchHandle(net_iv, _params())
    out["sections"]["versionless_construction_ms"] = float((time.perf_counter() - t0) * 1000.0)
    fallback = []
    for _ in range(2):
        elapsed, _ = _ms(lambda: handle_iv.search(board, 8, False, "eval"))
        fallback.append(elapsed)
    out["sections"]["versionless_fallback_per_search_ms"] = fallback

    return out


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2, default=str))
