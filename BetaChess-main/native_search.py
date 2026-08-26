#!/usr/bin/env python
"""Native MCTS backend — Rust search core (``betachess_native``) with a torch
NN batch callback.

The Rust side owns the tree, movegen, TT and terminal detection; Python only
runs the batched network inference. This is the primary backend once enabled;
``MCTS_legacy.py`` remains the fallback.

Backend selection (priority):
  1. env ``BETACHESS_MCTS_BACKEND`` = "native" | "legacy"
  2. ``settings.json`` ``mcts.backend`` (when present; config wiring is deferred
     while the parallel POC run owns ``config.py``/``settings.json``)
  3. default "legacy"
"""

import os

import numpy as np
import torch

import encoding
from MCTS_legacy import network_value_to_q

MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE
INPUT_CHANNELS = encoding.INPUT_CHANNELS

_BACKEND = None
_BACKEND_UNAVAILABLE_LOG = False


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


def resolve_backend(requested=None):
    """Resolve the effective backend, falling back to legacy when native is
    requested but not built (graceful degradation per AGENTS.md)."""
    if requested is None:
        requested = os.environ.get("BETACHESS_MCTS_BACKEND", None)
    if requested is None:
        requested = _settings_backend()
    if requested == "native":
        if native_available():
            return "native"
        global _BACKEND_UNAVAILABLE_LOG
        if not _BACKEND_UNAVAILABLE_LOG:
            print(
                "[warn] MCTS backend requested 'native' but betachess_native is "
                "not installed — falling back to legacy MCTS"
            )
            _BACKEND_UNAVAILABLE_LOG = True
        return "legacy"
    return "legacy"


def _settings_backend():
    """Peek settings.json for ``mcts.backend`` without importing config (which
    the parallel worker owns). Returns None when absent."""
    try:
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parent / "settings.json"
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return raw.get("mcts", {}).get("backend")
    except Exception:
        return None


def _make_infer(net):
    """Return an NN batch callback capturing only the net (not the handle).

    Signature matches the Rust call: (flat (B*16*8*8), n) ->
    (priors (B,4672) f32, q (B,) f32). Capturing the net instead of the
    handle's bound method breaks the cycle
    handle -> UctSearch -> Search.infer -> bound method -> handle,
    which leaked one Rust search tree + TT per move until cyclic GC ran.
    """

    def infer(flat, n):
        batch = np.asarray(flat, dtype=np.float32).reshape(n, INPUT_CHANNELS, 8, 8)
        params = list(net.parameters())
        device = params[0].device if params else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tensor = torch.from_numpy(batch).float().to(device)
        with torch.inference_mode():
            priors, value, _ = net(tensor)
        priors = priors.detach().cpu().numpy().astype(np.float32)
        q = network_value_to_q(value).detach().cpu().numpy().reshape(-1).astype(np.float32)
        return priors, q

    return infer


class NativeSearchHandle:
    """Handle to a persistent Rust ``UctSearch``.

    Created on the first ``UCT_search`` call for a position and kept across
    moves so the native tree can be reused (subtree reuse). Exposes the small
    surface the shared self-play loop needs: ``policy``, ``total_value``,
    ``number_visits``.
    """

    def __init__(self, net, params):
        import betachess_native as native

        self._net = net
        self._params = dict(params)
        self._backend = native.UctSearch(self._params, _make_infer(net), seed=0)
        self._game_start_fen = None
        self.policy = np.zeros(MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        self._root_q = 0.0
        self._root_visits = 0.0
        self._root_actions = np.zeros(0, dtype=np.int32)
        self._root_priors = np.zeros(0, dtype=np.float32)
        self._root_visits_array = np.zeros(0, dtype=np.float32)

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

    def set_start_fen(self, fen):
        self._game_start_fen = fen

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
):
    """Native UCT search. Returns (best_action, handle)."""
    if params is None:
        from MCTS_legacy import _mcts_params

        params = _mcts_params(None)
    handle = NativeSearchHandle(net, params) if root is None or not isinstance(root, NativeSearchHandle) else root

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
