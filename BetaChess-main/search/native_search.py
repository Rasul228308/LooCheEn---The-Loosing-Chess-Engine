#!/usr/bin/env python
"""Native MCTS backend — Rust search core (``betachess_native``) with a torch
NN batch callback.

The Rust side owns the tree, movegen, TT and terminal detection; Python only
runs the batched network inference. The legacy pure-Python MCTS backend has
been RETIRED — this is the only search backend.

Backend selection:
  1. env ``BETACHESS_MCTS_BACKEND`` = "native" (default) | "legacy"
  2. ``settings.json`` ``mcts.backend``
  3. default "native"

Requesting "legacy", or importing the native extension when it is not built,
raises an actionable error — there is no silent Python fallback.
"""

import json
import os
import time

import numpy as np
import torch

import encoding
from search.common import _mcts_params, network_value_to_q

MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE
INPUT_CHANNELS = encoding.INPUT_CHANNELS

_BACKEND = None

_NATIVE_BUILD_HINT = (
    "The native Rust search backend (betachess_native) is required but not "
    "built. Build it from the repo root: `pip install maturin && maturin "
    "develop --release -m native_core/Cargo.toml` (or install the prebuilt "
    "wheel from native_core/target/wheels/). The legacy pure-Python MCTS "
    "backend has been retired and is no longer a fallback."
)


def native_available():
    """True when the compiled ``betachess_native`` wheel is importable."""
    global _BACKEND
    if _BACKEND is None:
        try:
            import betachess_native  # noqa: F401

            _BACKEND = True
        except ImportError:
            _BACKEND = False
    return bool(_BACKEND)


def require_native_backend():
    """Fail loudly when the native extension is unavailable (no fallback)."""
    if not native_available():
        raise RuntimeError(_NATIVE_BUILD_HINT)


def resolve_backend(requested=None):
    """Resolve the effective backend. "legacy" is rejected (retired); a
    missing native extension raises an actionable RuntimeError."""
    if requested is None:
        requested = os.environ.get("BETACHESS_MCTS_BACKEND", None)
    if requested is None:
        requested = _settings_backend()
    if requested == "legacy":
        raise ValueError(
            "The legacy pure-Python MCTS backend has been retired; "
            "BETACHESS_MCTS_BACKEND=legacy / settings mcts.backend=legacy is no "
            "longer supported. Use the native backend (default)."
        )
    if not native_available():
        raise RuntimeError(_NATIVE_BUILD_HINT)
    return "native"


def _settings_backend():
    """Read settings.json ``mcts.backend``; returns None when absent."""
    try:
        from config import SETTINGS_PATH

        with open(SETTINGS_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        return raw.get("mcts", {}).get("backend")
    except Exception:
        return None


def _make_infer(net, infer_stats=None):
    """Return an NN batch callback capturing only the net (not the handle).

    Signature matches the Rust call: (flat (B*16*8*8), n) ->
    (priors (B,4672) f32, q (B,) f32). Capturing the net instead of the
    handle's bound method breaks the cycle
    handle -> UctSearch -> Search.infer -> bound method -> handle,
    which leaked one Rust search tree + TT per move until cyclic GC ran.

    When ``infer_stats`` is given, per-call batch size and host-side
    timings are recorded (h2d = tensor build + transfer, forward = net,
    d2h = detach/cpu). Timings are host-side and APPROXIMATE (CUDA kernels
    are async; we never cuda.synchronize() just for timing).
    """

    def infer(flat, n):
        batch = np.asarray(flat, dtype=np.float32).reshape(n, INPUT_CHANNELS, 8, 8)
        params = list(net.parameters())
        device = params[0].device if params else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if infer_stats is not None:
            _t0 = time.perf_counter()
        tensor = torch.from_numpy(batch).float().to(device)
        if infer_stats is not None:
            _t_h2d = time.perf_counter()
        with torch.inference_mode():
            priors, value, _ = net(tensor)
        if infer_stats is not None:
            _t_fwd = time.perf_counter()
        priors = priors.detach().cpu().numpy().astype(np.float32)
        q = network_value_to_q(value).detach().cpu().numpy().reshape(-1).astype(np.float32)
        if infer_stats is not None:
            infer_stats.record(
                batch_size=n,
                h2d_ms=(_t_h2d - _t0) * 1000.0,
                forward_ms=(_t_fwd - _t_h2d) * 1000.0,
                d2h_ms=(time.perf_counter() - _t_fwd) * 1000.0,
            )
        return priors, q

    return infer


class InferStats:
    """In-memory per-worker inference panel (no per-call disk I/O).

    Records batch sizes and host-side timings per NN callback; flushed to
    disk once at worker completion by the caller. Timings are APPROXIMATE
    (async CUDA kernels, no cuda.synchronize for timing).
    """

    def __init__(self, max_batch_size=None):
        self._sizes = []
        self._h2d = []
        self._fwd = []
        self._d2h = []
        self.max_batch_size = max_batch_size

    def record(self, batch_size, h2d_ms, forward_ms, d2h_ms):
        self._sizes.append(int(batch_size))
        self._h2d.append(float(h2d_ms))
        self._fwd.append(float(forward_ms))
        self._d2h.append(float(d2h_ms))

    def summary(self):
        """Aggregated panel: batch min/mean/p50/p90/p99/max + fill + ms."""
        import numpy as _np

        n = len(self._sizes)
        if n == 0:
            return {"count": 0, "timing_note": _TIMING_NOTE}
        sizes = _np.asarray(self._sizes, dtype=_np.float64)
        fwd = _np.asarray(self._fwd, dtype=_np.float64)
        batch_fill = float(sizes.mean()) / max(1.0, float(self.max_batch_size or 0))
        return {
            "count": n,
            "batch_min": float(sizes.min()),
            "batch_mean": float(sizes.mean()),
            "batch_p50": float(_np.percentile(sizes, 50)),
            "batch_p90": float(_np.percentile(sizes, 90)),
            "batch_p99": float(_np.percentile(sizes, 99)),
            "batch_max": float(sizes.max()),
            "batch_fill_vs_configured_max": batch_fill if self.max_batch_size else None,
            "forward_ms_mean": float(fwd.mean()),
            "forward_ms_p50": float(_np.percentile(fwd, 50)),
            "forward_ms_p99": float(_np.percentile(fwd, 99)),
            "h2d_ms_mean": float(_np.mean(self._h2d)),
            "d2h_ms_mean": float(_np.mean(self._d2h)),
            "timing_note": _TIMING_NOTE,
        }


_TIMING_NOTE = "host-side approximate (async CUDA kernels; no cuda.synchronize for timing)"


class NativeSearchHandle:
    """Handle to a persistent Rust ``UctSearch``.

    Created on the first ``UCT_search`` call for a position and kept across
    moves so the native tree can be reused (subtree reuse). Exposes the small
    surface the shared self-play loop needs: ``policy``, ``total_value``,
    ``number_visits``.
    """

    def __init__(self, net, params, infer_stats=None):
        import betachess_native as native

        self._params = dict(params)
        self._backend = native.UctSearch(self._params, _make_infer(net, infer_stats), seed=0)
        self._game_start_fen = None
        self.policy = np.zeros(MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        self._root_q = 0.0
        self._root_visits = 0.0
        self._root_actions = np.zeros(0, dtype=np.int32)
        self._root_priors = np.zeros(0, dtype=np.float32)
        self._root_visits_array = np.zeros(0, dtype=np.float32)
        self._last_status = "searched"
        self._last_simulations = -1

    # UCTNode-compatible surface (used by the shared self-play loop and the
    # legacy introspection tests).
    @property
    def is_expanded(self):
        return self._root_actions.size > 0

    @property
    def action_idxes(self):
        return self._root_actions

    @property
    def child_priors(self):
        return self._root_priors

    @property
    def child_number_visits(self):
        return self._root_visits_array

    @property
    def total_value(self):
        return self._root_q * max(1.0, self._root_visits)

    @property
    def number_visits(self):
        return self._root_visits

    def search(self, board, num_reads, add_root_noise, search_mode, profiler=None):
        if self._game_start_fen is None:
            self._game_start_fen = _initial_fen(board)
        moves = [m.uci() for m in board.move_stack]
        best, policy, q, root_visits, timings = self._backend.search(
            self._game_start_fen,
            moves,
            int(num_reads),
            bool(add_root_noise),
        )
        # Non-numeric provenance keys ("status", "simulations") are extracted
        # before the profiler loop — MCTSProfiler.add expects seconds floats.
        self._last_status = str(timings.pop("status", "searched"))
        self._last_simulations = int(timings.pop("simulations", -1))
        self._last_timings = dict(timings)
        self.policy = np.asarray(policy, dtype=np.float32)
        self._root_q = float(q)
        self._root_visits = float(root_visits)
        actions, priors, visits = self._backend.root_stats()
        self._root_actions = np.asarray(actions, dtype=np.int32)
        self._root_priors = np.asarray(priors, dtype=np.float32)
        self._root_visits_array = np.asarray(visits, dtype=np.float32)
        if profiler is not None:
            for name, secs in timings.items():
                profiler.add(name, secs)
        return int(best)

    @property
    def last_status(self):
        """Result provenance of the most recent search: "searched" (normal
        run), "search_skipped_forced_root" (forced-root fast path: the sole
        legal move was selected without the normal simulation budget — 1
        simulation / 1 NN eval of the forced child; q is a 1-simulation
        estimate, not a solved value), or "terminal_root" (terminal root:
        best=-1, no legal moves)."""
        return self._last_status

    @property
    def last_simulations(self):
        """Select-leaf simulations actually performed in the most recent
        search (never fabricated; -1 before the first search)."""
        return self._last_simulations

    @property
    def last_timings(self):
        """Raw per-search timing/count dict of the most recent search
        (seconds-accumulators plus ``inference_count``/``tt_hits``/
        ``tt_policy_hits`` counts; -1 before the first search)."""
        return self._last_timings

    def advance(self, action, reuse_prob):
        self._backend.advance(int(action), float(reuse_prob))


def _initial_fen(board):
    """Recover the game-start FEN of a python-chess board (its move stack)."""
    stack = list(board.move_stack)
    while board.move_stack:
        board.pop()
    fen = board.fen()
    for mv in stack:
        board.push(mv)
    return fen


def uct_search(
    game_state,
    num_reads,
    net,
    root=None,
    add_root_noise=None,
    search_mode=None,
    profiler=None,
    params=None,
    infer_stats=None,
):
    """Native UCT search. Returns (best_action, handle)."""
    if params is None:
        params = _mcts_params(None)
    handle = (
        NativeSearchHandle(net, params, infer_stats=infer_stats)
        if root is None or not isinstance(root, NativeSearchHandle)
        else root
    )

    mode = str(search_mode or params["search_mode"])
    if add_root_noise is None:
        add_root_noise = False if mode in ("eval", "analysis") else params["add_root_noise"]
    best = handle.search(game_state, num_reads, add_root_noise, mode, profiler)
    return best, handle


def get_policy(root):
    return root.policy


def update_root_node(root, selected_move, next_game_state, params=None):
    if params is None:
        params = root._params
    reuse_prob = float(params.get("subtree_reuse", 0.25))
    root.advance(int(selected_move), reuse_prob)
    return root
