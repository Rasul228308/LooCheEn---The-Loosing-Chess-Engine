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

import hashlib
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


def _make_infer(net, infer_stats=None, search_params=None):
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
        bias = (search_params or {}).get("value_calibration_bias") or (0.0, 0.0)
        if float(bias[0]) != 0.0 or float(bias[1]) != 0.0:
            value = value.clone()
            value[..., 0] = value[..., 0] + float(bias[0])
            value[..., 1] = value[..., 1] + float(bias[1])
        if infer_stats is not None:
            _t_fwd = time.perf_counter()
        priors = priors.detach().cpu().numpy().astype(np.float32)
        if (search_params or {}).get("value_q_zero"):
            q = np.zeros((n,), dtype=np.float32)
        else:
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


# --- Evaluator-lifetime contract (Contract A) -------------------------------
# A NativeSearchHandle is permanently bound to (a) its original model object,
# (b) the evaluator configuration captured at creation (mode-sensitive module
# state, dtype/device/shape of every registered tensor) and (c) one weight
# generation. Cached TT/tree state is never re-labelled onto changed weights: a
# genuine generation change raises and requires a fresh handle (``root=None``).
#
# Detection layers:
#   fast  - identity + metadata + version counters of the *registered*
#           Parameter/buffer objects (microseconds). Covers supported routes:
#           in-place tensor ops, ``load_state_dict`` (incl. ``assign=True``
#           replacement), parameter/buffer object replacement, device/dtype
#           migration and mode flips (mode is checked separately, per module).
#   heavy - sha256 over the evaluated parameter/buffer bytes (once per handle,
#           plus once per suspicious fast-signature mismatch). Benchmarks the
#           by-value check, not identity. Dtype-safe: hashes detached,
#           contiguous CPU byte views that preserve the original dtype (BF16 is
#           never cast to float32) plus name/shape/dtype metadata.
#
# Supported mutation route: ``load_state_dict`` / in-place ops on registered
# tensors between handles (never while a handle is alive). UNSUPPORTED and
# undetected: autograd-bypassing writes through ``tensor.data`` (verified to
# leave ``_version`` unchanged), direct storage manipulation, and unregistered
# attributes. Version counters are absent on inference tensors; that case
# triggers the documented content-hash fallback on every search (never a silent
# accept). Version-tracking availability is recomputed from the currently
# registered tensors on every verification (including after an accepted
# identical replacement swapped in versionless tensors).
# Inference runs synchronously (Rust ``infer`` is a blocking call), so there
# are no queued async results; concurrent weight mutation from another thread
# is prohibited and not protected beyond this guard.

_EVALUATOR_CONTRACT_HINT = (
    "NativeSearchHandle is permanently bound to its original evaluator object "
    "and weight generation; cached tree/TT state is never relabelled onto "
    "changed weights. Create a new handle (pass root=None) for the new "
    "evaluator generation."
)

_MODE_SENSITIVE_TYPES = (
    torch.nn.modules.batchnorm._BatchNorm,
    torch.nn.modules.dropout._DropoutNd,
)


def _registered_tensors(net):
    """name -> registered Parameter/buffer object (strong references).

    ``state_dict()`` values are temporary wrappers; identity checks must use
    the registered objects themselves. Non-persistent buffers are included
    (they still affect predictions).
    """
    tensors = {}
    for name, tensor in net.named_parameters():
        tensors[name] = tensor
    for name, tensor in net.named_buffers():
        tensors.setdefault(name, tensor)
    return tensors


def _tensor_version(tensor):
    """Version counter of a registered tensor, or None if untracked
    (e.g. inference tensors: ``Inference tensors do not track version
    counter`` -> ``RuntimeError``; defensive for tensors without the slot)."""
    try:
        return int(tensor._version)
    except (RuntimeError, AttributeError):
        # Inference tensors disable version-counter tracking; availability is
        # recomputed from the live registered tensors during verification.
        return None


def _version_tracking_available(tensors):
    """True when every relevant registered tensor exposes a version counter.

    Recomputed from the *current* registered tensor objects rather than from a
    construction-time assumption: an accepted identical replacement may swap
    in versionless tensors, after which the content-hash fallback must engage.
    """
    return all(_tensor_version(tensor) is not None for tensor in tensors.values())


def _has_mode_sensitive_layers(net):
    return any(isinstance(module, _MODE_SENSITIVE_TYPES) for module in net.modules())


def _mode_sensitive_state(net):
    """Stable (module name, training flag) snapshot of mode-sensitive modules.

    Covers every mode-sensitive submodule in the evaluator tree, not only the
    top-level ``net.training`` flag, so a child-only BatchNorm/Dropout mode flip
    is visible to the guard.
    """
    return tuple(
        (name, bool(module.training))
        for name, module in net.named_modules()
        if isinstance(module, _MODE_SENSITIVE_TYPES)
    )


def _fast_signature(net, tensors):
    """Cheap identity/metadata/version signature (microseconds).

    ``tensors`` must be the dictionary returned by ``_registered_tensors``;
    the handle keeps those exact objects referenced so their ``id()`` values
    can never be recycled while the handle lives.

    The mode component is the full mode-sensitive module state (module name +
    training flag), not just ``net.training``, so a child-only BatchNorm/Dropout
    flip is detected by the guard.
    """
    parts = []
    for name, tensor in tensors.items():
        parts.append(
            (
                name,
                id(tensor),
                _tensor_version(tensor),
                tuple(tensor.shape),
                str(tensor.dtype),
                str(tensor.device),
            )
        )
    return (_mode_sensitive_state(net), tuple(parts))


def _tensor_hash_bytes(tensor):
    """Detached, contiguous CPU byte view of a tensor, dtype-preserved.

    Byte-level hashing (never value-level casting): keeps the original dtype
    (including BF16/float16, which numpy cannot represent directly) without
    casting to float32, and handles scalars, non-contiguous tensors and empty
    tensors via ``contiguous()`` + numpy ``.tobytes()``.
    """
    flat = tensor.detach().cpu().contiguous()
    if flat.dtype in (torch.bfloat16, torch.float16):
        flat = flat.view(torch.int16)
    return flat.numpy().tobytes()


def _state_fingerprint(net):
    """sha256 over registered tensor names/shapes/dtypes/bytes.

    By-value: equal bytes on two different model objects produce the same
    digest, but object identity is still enforced separately (Contract A).

    Dtype-safe: hashes the original dtype's byte representation (no float32
    cast, so BF16 keeps its own bytes) alongside the existing name/shape/dtype
    metadata.
    """
    digest = hashlib.sha256()
    for name, tensor in _registered_tensors(net).items():
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(_tensor_hash_bytes(tensor))
    return digest.hexdigest()


class NativeSearchHandle:
    """Handle to a persistent Rust ``UctSearch``.

    Created on the first ``UCT_search`` call for a position and kept across
    moves so the native tree can be reused (subtree reuse). Exposes the small
    surface the shared self-play loop needs: ``policy``, ``total_value``,
    ``number_visits``.

    Evaluator-lifetime contract (Contract A): the handle is bound to the
    ``net`` object, its mode-sensitive module state and its weight generation
    at creation. Weight updates through supported routes (``load_state_dict``,
    in-place ops, parameter replacement) are detected and rejected with a
    fresh-handle requirement; an identical-state reload is accepted only after a
    content re-hash. Models with mode-sensitive layers (BatchNorm/Dropout) must
    be in ``eval()`` mode; for stateless models the creation-time mode is frozen.
    Contract limits: same-object forward/architecture changes are not universally
    detected; concurrent mid-search weight mutation is prohibited, not prevented;
    retained-property reads are snapshots, not revalidated searches.
    """

    def __init__(self, net, params, infer_stats=None):
        import betachess_native as native

        if bool(net.training) and _has_mode_sensitive_layers(net):
            raise ValueError(
                "Evaluator with mode-sensitive layers (BatchNorm/Dropout) must be "
                "in eval mode before searching: call net.eval()."
            )
        self._params = dict(params)
        self._net = net
        self._eval_mode = bool(net.training)
        self._tensors = _registered_tensors(net)
        self._fingerprint = _state_fingerprint(net)
        self._generation = self._fingerprint[:16]
        self._signature = _fast_signature(net, self._tensors)
        self._mode_state = _mode_sensitive_state(net)
        self._version_tracking = _version_tracking_available(self._tensors)
        self._backend = native.UctSearch(self._params, _make_infer(net, infer_stats, self._params), seed=0)
        self._game_start_fen = None
        self.policy = np.zeros(MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        self._root_q = 0.0
        self._root_visits = 0.0
        self._root_actions = np.zeros(0, dtype=np.int32)
        self._root_priors = np.zeros(0, dtype=np.float32)
        self._root_visits_array = np.zeros(0, dtype=np.float32)
        self._root_child_qs = np.zeros(0, dtype=np.float32)
        self._last_status = "searched"
        self._last_simulations = -1

    def _verify_evaluator(self):
        """Reject a changed evaluator BEFORE any TT/tree/result reuse.

        Runs at the top of ``search`` and ``advance``. A genuine change raises;
        the handle never refreshes retained state onto new weights. Identical
        bytes re-loaded through a supported route keep the same generation and
        only refresh the fast signature after a content re-hash.

        Version-tracking availability is recomputed from the currently
        registered tensors on every verification (including after an accepted
        identical replacement), and mode-sensitive modules are compared
        module-by-module (not only via the top-level training flag).
        """
        net = self._net
        if bool(net.training) != self._eval_mode:
            raise RuntimeError(
                f"Evaluator training/eval mode changed during a handle's lifetime "
                f"(handle generation {self._generation}, eval_mode={self._eval_mode}). "
                f"{_EVALUATOR_CONTRACT_HINT}"
            )
        mode_state = _mode_sensitive_state(net)
        if mode_state != self._mode_state:
            raise RuntimeError(
                f"Evaluator mode-sensitive modules changed during a handle's lifetime "
                f"(handle generation {self._generation}): {mode_state} != {self._mode_state}. "
                f"{_EVALUATOR_CONTRACT_HINT}"
            )
        tensors = _registered_tensors(net)
        version_tracking = _version_tracking_available(tensors)
        if not version_tracking:
            # Documented fallback: version counters unavailable -> full content
            # hash on every search; never silently accept. Availability is
            # recomputed here from the currently registered tensors (also after
            # an accepted identical replacement that swapped in versionless
            # tensors).
            if _state_fingerprint(net) != self._fingerprint:
                raise RuntimeError(
                    f"Evaluator weight generation changed during a handle's lifetime "
                    f"(version counters unavailable; content hash mismatch with "
                    f"{self._generation}). {_EVALUATOR_CONTRACT_HINT}"
                )
            return
        signature = _fast_signature(net, tensors)
        if signature == self._signature:
            return
        if _state_fingerprint(net) != self._fingerprint:
            raise RuntimeError(
                f"Evaluator weight generation changed during a handle's lifetime "
                f"(handle generation {self._generation}). {_EVALUATOR_CONTRACT_HINT}"
            )
        # Identical bytes reached through a supported route (e.g. re-loading the
        # same state dict, or a same-weights device migration): same generation.
        self._tensors = tensors
        self._signature = signature
        self._version_tracking = version_tracking

    @property
    def evaluator_fingerprint(self):
        """Content fingerprint of the evaluator generation bound to this handle."""
        return self._fingerprint

    @property
    def evaluator_version_tracking(self):
        """False when the bound tensors expose no version counters (the guard
        then falls back to a full content hash on every search). Availability is
        recomputed from the currently registered tensors during verification."""
        return self._version_tracking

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
    def child_qs(self):
        """Per-slot child Q values (side-to-move perspective), aligned with
        ``action_idxes``. Unvisited slots are 0.0."""
        return self._root_child_qs

    def child_q(self, action):
        """Side-to-move-perspective Q of a root child action, 0.0 if unvisited."""
        qs = self._root_child_qs
        if qs.size == 0:
            return 0.0
        slots = np.flatnonzero(self._root_actions == int(action))
        if slots.size == 0:
            return 0.0
        return float(qs[slots[0]])

    @property
    def total_value(self):
        return self._root_q * max(1.0, self._root_visits)

    @property
    def number_visits(self):
        return self._root_visits

    def search(self, board, num_reads, add_root_noise, search_mode, profiler=None):
        self._verify_evaluator()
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
        rcq = getattr(self._backend, "root_child_qs", None)
        self._root_child_qs = (
            np.asarray(rcq(), dtype=np.float32) if rcq else np.zeros(0, dtype=np.float32)
        )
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

    @property
    def forced_chain_steps(self):
        return int(self._backend.forced_chain_steps())

    @property
    def forced_root_shortcuts(self):
        return int(self._backend.forced_root_shortcuts())

    @property
    def reads_on_reused_root(self):
        return int(self._backend.reads_on_reused_root())

    @property
    def proven_wins(self):
        return int(self._backend.proven_wins())

    @property
    def proven_losses(self):
        return int(self._backend.proven_losses())

    @property
    def root_proven(self):
        return self._backend.root_proven()

    @property
    def root_value(self):
        return float(self._backend.root_value())

    def advance(self, action, reuse_prob):
        self._verify_evaluator()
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
    if root is not None and isinstance(root, NativeSearchHandle):
        if net is not root._net:
            raise ValueError(
                "Evaluator object mismatch: this handle is bound to a different "
                f"model object (handle generation {root._generation}); matching "
                f"weight bytes do not make a different object the same evaluator. "
                f"{_EVALUATOR_CONTRACT_HINT}"
            )
        handle = root
    else:
        handle = NativeSearchHandle(net, params, infer_stats=infer_stats)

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
