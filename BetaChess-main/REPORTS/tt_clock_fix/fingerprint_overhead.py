"""Contract A fingerprint/guard overhead measurement (reproducible).

Separates, for one deterministic mock evaluator (halfmove-clock plane, so every
search does real work):

1. handle construction  - first (includes one-time native init) and steady handles,
   plus the fingerprint and signature sub-steps at the same boundaries,
2. unchanged-model checks - steady-state fast-signature guard per search,
3. identical-reload rehashing - content re-hash after an accepted identical
   ``load_state_dict`` (suspicious fast mismatch -> equal bytes -> accept),
4. versionless fallback - inference tensors -> full content hash every search.

Prints one JSON object with all measurements to stdout.

Usage (from BetaChess-main/):
    python REPORTS/tt_clock_fix/fingerprint_overhead.py
"""

import contextlib
import io
import json
import platform
import sys
import time

sys.path.insert(0, ".")

# Import-time hardware detection prints to stdout; keep the artifact pure JSON.
_import_stdout = io.StringIO()
with contextlib.redirect_stdout(_import_stdout):
    import chess  # noqa: E402
    import chess.variant  # noqa: E402
    import numpy as np  # noqa: E402
    import torch  # noqa: E402

    from search.native_search import (  # noqa: E402
        NativeSearchHandle,
        _fast_signature,
        _registered_tensors,
        _state_fingerprint,
    )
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

    # Resolve params outside the construction boundary. The first _params()
    # call loads config and the resource plan; that one-time cost was
    # previously charged to handle construction.
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(_import_stdout):
        params = _params()
    out["sections"]["params_resolution_first_ms"] = float((time.perf_counter() - t0) * 1000.0)

    # 1. Construction: first and steady handles, plus the fingerprint and
    # signature sub-steps, so no one-time setup is attributed to the guard.
    net = ClockQNet()
    t0 = time.perf_counter()
    handle = NativeSearchHandle(net, params)
    out["sections"]["construction_first_ms"] = float((time.perf_counter() - t0) * 1000.0)

    tensors = _registered_tensors(net)
    fingerprint = []
    signature = []
    steady = []
    for _ in range(3):
        elapsed, _ = _ms(lambda: _state_fingerprint(net))
        fingerprint.append(elapsed)
        elapsed, _ = _ms(lambda: _fast_signature(net, tensors))
        signature.append(elapsed)
        elapsed, _ = _ms(lambda: NativeSearchHandle(net, params))
        steady.append(elapsed)
    out["sections"]["construction_steady_ms"] = steady
    out["sections"]["fingerprint_ms"] = fingerprint
    out["sections"]["signature_ms"] = signature
    out["sections"]["construction_first_minus_steady_ms"] = out["sections"]["construction_first_ms"] - sum(
        steady
    ) / len(steady)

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

    # 5. Real 166-tensor ChessNet: the mock above isolates the guard, but the
    # production model's fingerprint cost is what cold handles pay.
    from beta_chess.model import ChessNet  # noqa: E402

    real = {}
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            real[device] = {"available": False}
            continue
        torch.manual_seed(0)
        real_net = ChessNet().eval().to(device)
        real_tensors = _registered_tensors(real_net)
        fp = []
        handles = []
        for _ in range(3):
            elapsed, _ = _ms(lambda net=real_net: _state_fingerprint(net))
            fp.append(elapsed)
            elapsed, _ = _ms(lambda net=real_net: NativeSearchHandle(net, params))
            handles.append(elapsed)
        real[device] = {
            "available": True,
            "n_tensors": len(real_tensors),
            "n_params": int(sum(t.numel() for t in real_tensors.values())),
            "fingerprint_ms": fp,
            "handle_ms": handles,
        }
    out["sections"]["real_net"] = real

    return out


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2, default=str))
