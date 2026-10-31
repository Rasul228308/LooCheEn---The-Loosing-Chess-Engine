"""Level A functional proof: clock-aware TT + subtree-reuse through the real
native search path.

A deterministic mock evaluator reads its q output directly from the encoder's
halfmove-clock plane (plane 14, value = min(clock/100, 1)), so any cross-clock
cache or root reuse is directly observable in the search result. All probe
positions are nonterminal with multiple legal moves and clocks strictly below
the claim/terminal thresholds (99/100/150); the terminal boundary itself is
covered separately at the end of the file.

Run under two builds for the before/after comparison:

- fixed build (site-packages, eval_key + strict root_matches): all pass
- pre-fix build (b4ef8a6, key()-only TT and root reuse): the persistent-handle
  cross-clock tests must FAIL there (that failure IS the defect being fixed)
"""

import unittest

import numpy as np

try:
    import betachess_native as native
except ImportError:  # pragma: no cover - native wheel not built
    native = None

import encoding
from search import _mcts_params

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
FEN_C0 = START_FEN
FEN_C60 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 60 1"
FEN_C98 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 98 1"
FEN_C100 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 100 1"

NUM_READS = 64

# Same placement / turn / halfmove; the only difference is the raw ep target.
# In the first FEN black just played a double push (raw e3) but no legal ep
# capture exists, so ``key()`` (repetition identity) matches the second FEN
# while the encoder's plane 15 differs.
FEN_EP_RAW = "4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1"
FEN_EP_NONE = "4k3/8/8/8/4P3/8/8/4K3 b - - 0 1"


def clock_infer(flat, n):
    """Deterministic mock evaluator: q = clock plane 14; unique per-action priors.

    The strictly decreasing per-action prior schedule removes any tie-break
    ambiguity so identical positions always produce identical searches.
    """
    arr = np.asarray(flat, dtype=np.float32).reshape(n, encoding.INPUT_CHANNELS, 8, 8)
    clock_plane = arr[:, 14]
    q = clock_plane.mean(axis=(1, 2)).astype(np.float32)
    idx = np.arange(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
    row = (1.0e-3 / (idx + 1.0)).astype(np.float32)
    priors = np.tile(row, (n, 1))
    return priors, q


def ep_infer(flat, n):
    """Deterministic mock evaluator: q reads the raw-en-passant plane (15).

    Plane 15 is set from the *raw* ep target even when no legal en-passant
    capture exists, so q isolates the encoded input that plain ``key()``
    (repetition identity) deliberately ignores.
    """
    arr = np.asarray(flat, dtype=np.float32).reshape(n, encoding.INPUT_CHANNELS, 8, 8)
    q = (arr[:, 15].mean(axis=(1, 2)) * 64.0).astype(np.float32)
    idx = np.arange(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
    row = (1.0e-3 / (idx + 1.0)).astype(np.float32)
    priors = np.tile(row, (n, 1))
    return priors, q


def _params():
    params = dict(_mcts_params(None))
    params["subtree_reuse"] = 1.0
    params["add_root_noise"] = False
    return params


def _search(handle, fen, moves=()):
    best, policy, q, root_visits, timings = handle.search(fen, list(moves), NUM_READS, False)
    return {
        "best": int(best),
        "policy": np.asarray(policy, dtype=np.float32),
        "q": float(q),
        "root_visits": float(root_visits),
        "status": str(timings["status"]),
        "inference_count": int(timings["inference_count"]),
        "tt_hits": int(timings["tt_hits"]),
        "tt_policy_hits": int(timings["tt_policy_hits"]),
    }


def _same_results(a, b):
    if a["best"] != b["best"] or a["status"] != b["status"]:
        return False
    if not np.allclose(a["policy"], b["policy"], atol=1e-6):
        return False
    return abs(a["q"] - b["q"]) <= 1e-6 and a["root_visits"] == b["root_visits"]


@unittest.skipIf(native is None, "betachess_native not built")
class ClockAwareTTTests(unittest.TestCase):
    def test_second_clock_order_a_then_b(self):
        warm = native.UctSearch(_params(), clock_infer, seed=0)
        _search(warm, FEN_C0)
        warm_b = _search(warm, FEN_C60)
        fresh = native.UctSearch(_params(), clock_infer, seed=0)
        fresh_b = _search(fresh, FEN_C60)
        self.assertGreater(
            warm_b["inference_count"],
            0,
            "clock-60 query on a clock-warm handle must force fresh evaluations",
        )
        self.assertTrue(
            _same_results(warm_b, fresh_b),
            f"persistent-handle clock-60 result differs from fresh handle: "
            f"q={warm_b['q']:.4f} vs {fresh_b['q']:.4f}, "
            f"best={warm_b['best']} vs {fresh_b['best']}",
        )

    def test_second_clock_order_b_then_a(self):
        warm = native.UctSearch(_params(), clock_infer, seed=0)
        _search(warm, FEN_C60)
        warm_a = _search(warm, FEN_C0)
        fresh = native.UctSearch(_params(), clock_infer, seed=0)
        fresh_a = _search(fresh, FEN_C0)
        self.assertGreater(
            warm_a["inference_count"],
            0,
            "clock-0 query on a clock-warm handle must force fresh evaluations",
        )
        self.assertTrue(
            _same_results(warm_a, fresh_a),
            f"reverse-order result differs from fresh handle: q={warm_a['q']:.4f} vs {fresh_a['q']:.4f}",
        )

    def test_same_clock_reuse_still_works(self):
        # Dichotomy: a rebuilt root reproduces a fresh handle exactly (same
        # seed, deterministic mock), while an accepted reuse continues the
        # retained tree into a deeper frontier with a different evaluation
        # profile. Reuse is proven by divergence from the fresh reference.
        handle = native.UctSearch(_params(), clock_infer, seed=0)
        first = _search(handle, FEN_C0)
        second = _search(handle, FEN_C0)
        fresh = _search(native.UctSearch(_params(), clock_infer, seed=0), FEN_C0)
        self.assertEqual(first["status"], "searched")
        self.assertEqual(second["status"], "searched")
        self.assertGreater(first["inference_count"], 0)
        self.assertFalse(
            _same_results(second, fresh),
            f"same-clock reuse lost (second query rebuilt instead of reusing): "
            f"second inf={second['inference_count']} tt={second['tt_hits']}, "
            f"fresh inf={fresh['inference_count']}",
        )

    def test_raw_ep_encoded_plane_differs_from_repetition_key(self):
        # The two FENs are individually legal, share placement/turn/halfmove
        # (so repetition identity matches) and differ only in the raw ep target
        # that feeds the encoder's plane 15.
        import chess
        import chess.variant

        raw = chess.variant.AntichessBoard(FEN_EP_RAW)
        plain = chess.variant.AntichessBoard(FEN_EP_NONE)
        self.assertIsNotNone(raw.ep_square)
        self.assertFalse(raw.has_legal_en_passant())
        self.assertEqual(raw.halfmove_clock, plain.halfmove_clock)
        enc_raw = encoding.encode_board(raw)
        enc_plain = encoding.encode_board(plain)
        self.assertTrue(np.array_equal(enc_raw[:, :, :15], enc_plain[:, :, :15]))
        self.assertNotEqual(float(enc_raw[:, :, 15].sum()), float(enc_plain[:, :, 15].sum()))

    def test_raw_ep_cross_state_is_not_reused(self):
        warm = native.UctSearch(_params(), ep_infer, seed=0)
        first = _search(warm, FEN_EP_RAW)
        second = _search(warm, FEN_EP_NONE)
        fresh = _search(native.UctSearch(_params(), ep_infer, seed=0), FEN_EP_NONE)
        self.assertGreater(
            second["inference_count"],
            0,
            "raw-ep cross-state query must force fresh evaluations",
        )
        self.assertTrue(
            _same_results(second, fresh),
            f"raw-ep cross-state reuse leaked: warm q={second['q']:.6f} vs fresh q={fresh['q']:.6f}",
        )
        self.assertFalse(
            _same_results(first, fresh),
            "mock evaluator failed to distinguish the two raw-ep states",
        )

    def test_raw_ep_cross_state_reverse_order_is_not_reused(self):
        warm = native.UctSearch(_params(), ep_infer, seed=0)
        _search(warm, FEN_EP_NONE)
        second = _search(warm, FEN_EP_RAW)
        fresh = _search(native.UctSearch(_params(), ep_infer, seed=0), FEN_EP_RAW)
        self.assertGreater(
            second["inference_count"],
            0,
            "reverse-order raw-ep query must force fresh evaluations",
        )
        self.assertTrue(
            _same_results(second, fresh),
            f"reverse raw-ep cross-state reuse leaked: warm q={second['q']:.6f} vs fresh q={fresh['q']:.6f}",
        )

    def test_raw_ep_same_state_still_reuses(self):
        handle = native.UctSearch(_params(), ep_infer, seed=0)
        _search(handle, FEN_EP_RAW)
        second = _search(handle, FEN_EP_RAW)
        fresh = _search(native.UctSearch(_params(), ep_infer, seed=0), FEN_EP_RAW)
        self.assertFalse(
            _same_results(second, fresh),
            "same raw-ep state must keep subtree reuse (second query rebuilt)",
        )

    def test_exact_continuation_is_accepted_for_reuse(self):
        # Legitimate continuation (same start FEN + full move list) must still
        # be accepted by the strict root match: the second query continues the
        # retained tree (deeper frontier, different evaluation profile) instead
        # of rebuilding into a fresh-handle-identical result.
        moves = ["e2e4", "e7e5"]
        warm = native.UctSearch(_params(), clock_infer, seed=0)
        first = _search(warm, START_FEN, moves)
        again = _search(warm, START_FEN, moves)
        self.assertEqual(again["status"], "searched")
        self.assertFalse(
            _same_results(again, _search(native.UctSearch(_params(), clock_infer, seed=0), START_FEN, moves)),
            f"continuation reuse lost under strict root match (rebuilt): "
            f"again inf={again['inference_count']} tt={again['tt_hits']}, "
            f"first inf={first['inference_count']}",
        )
        # Fresh-vs-fresh determinism anchor: two independent handles agree.
        a = _search(native.UctSearch(_params(), clock_infer, seed=0), START_FEN, moves)
        b = _search(native.UctSearch(_params(), clock_infer, seed=0), START_FEN, moves)
        self.assertTrue(_same_results(a, b))

    def test_terminal_boundary_is_separate_from_cache_behavior(self):
        handle = native.UctSearch(_params(), clock_infer, seed=0)
        at_98 = _search(handle, FEN_C98)
        at_100 = _search(handle, FEN_C100)
        self.assertEqual(at_98["status"], "searched")
        self.assertGreater(at_98["inference_count"], 0)
        self.assertEqual(at_100["status"], "terminal_root")
        self.assertEqual(at_100["inference_count"], 0)


if __name__ == "__main__":
    unittest.main()
