"""Contract A: evaluator-lifetime binding for the native search handle.

A handle is permanently bound to its original model object, evaluator
configuration (mode) and weight generation. Weight updates through supported
routes (``load_state_dict``, in-place ops on registered tensors, parameter /
buffer replacement) must be rejected BEFORE any TT / tree / result reuse; an
identical-state reload is accepted only after a content re-hash; a different
model object is rejected even when its weight bytes match.

Inference in this backend is synchronous (Rust calls ``infer`` blocking), so
queued async-result hazards are N/A. Autograd-bypassing ``tensor.data`` writes
are documented as unsupported and are NOT detected (they leave ``_version``
unchanged); version-less tensors (inference tensors) fall back to a full
content hash on every search instead of silently skipping the guard.

The mock evaluator's q depends on the halfmove-clock plane so a retained-tree
continuation has a visibly different evaluation profile than a rebuild — the
same dichotomy used in ``tests/test_tt_clock_reuse.py``.
"""

import unittest

import chess
import numpy as np
import torch

try:
    import betachess_native  # noqa: F401

    NATIVE_AVAILABLE = True
except ImportError:  # pragma: no cover - native wheel not built
    NATIVE_AVAILABLE = False

import encoding
from search import UCT_search, _mcts_params
from search.native_search import (
    NativeSearchHandle,
    _registered_tensors,
    _state_fingerprint,
    _tensor_hash_bytes,
    _version_tracking_available,
)

NUM_READS = 32


class ClockQNet(torch.nn.Module):
    """Deterministic evaluator: q = gain * mean(clock plane) + offset.

    ``gain`` is a Parameter and ``offset`` a persistent buffer, so both
    in-place mutation and object replacement are exercised. Per-action priors
    are strictly decreasing to remove tie-break ambiguity.
    """

    def __init__(self, gain=1.0, offset=0.0):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor([float(gain)], dtype=torch.float32))
        self.register_buffer("offset", torch.tensor([float(offset)], dtype=torch.float32))
        idx = np.arange(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        self.register_buffer(
            "prior_row",
            torch.as_tensor(1.0e-3 / (idx + 1.0), dtype=torch.float32),
        )
        self.eval()

    def forward(self, x):
        n = x.shape[0]
        q = (x[:, 14].mean(dim=(1, 2)) * self.gain + self.offset).view(n, 1)
        priors = self.prior_row.unsqueeze(0).expand(n, -1).contiguous()
        return priors, q, None


class _BF16ClockQNet(torch.nn.Module):
    """Clock-plane evaluator with BF16 parameters/buffers (dtype-safe hashing)."""

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
        self.register_buffer("offset", torch.tensor([0.0], dtype=torch.bfloat16))
        idx = np.arange(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        self.register_buffer(
            "prior_row",
            torch.as_tensor(1.0e-3 / (idx + 1.0), dtype=torch.float32),
        )
        self.eval()

    def forward(self, x):
        n = x.shape[0]
        q = (x[:, 14].mean(dim=(1, 2)) * self.gain + self.offset).view(n, 1)
        priors = self.prior_row.unsqueeze(0).expand(n, -1).contiguous()
        return priors, q, None


def _params():
    params = dict(_mcts_params(None))
    params["subtree_reuse"] = 1.0
    params["add_root_noise"] = False
    return params


def _search(net, root=None):
    board = chess.variant.AntichessBoard()
    best, handle = UCT_search(
        board,
        NUM_READS,
        net,
        root=root,
        search_mode="eval",
        params=_params(),
    )
    return best, handle


def _result(handle):
    return {
        "policy": np.array(handle.policy, dtype=np.float32, copy=True),
        "q": float(handle.total_value) / max(1.0, float(handle.number_visits)),
        "visits": float(handle.number_visits),
        "status": handle.last_status,
        "inference_count": int(handle.last_timings.get("inference_count", -1)),
    }


def _same_results(a, b):
    if a["status"] != b["status"]:
        return False
    if not np.allclose(a["policy"], b["policy"], atol=1e-6):
        return False
    return abs(a["q"] - b["q"]) <= 1e-6 and a["visits"] == b["visits"]


@unittest.skipIf(not NATIVE_AVAILABLE, "betachess_native not built")
class EvaluatorGenerationTests(unittest.TestCase):
    def test_unchanged_model_keeps_reuse_enabled(self):
        net = ClockQNet()
        _, handle = _search(net)
        first = _result(handle)
        _, handle = _search(net, root=handle)
        second = _result(handle)
        _, fresh_handle = _search(net)
        fresh = _result(fresh_handle)
        self.assertEqual(first["status"], "searched")
        self.assertGreater(first["inference_count"], 0)
        self.assertEqual(second["status"], "searched")
        self.assertFalse(
            _same_results(second, fresh),
            f"reuse lost on unchanged model: second inf={second['inference_count']}, "
            f"fresh inf={fresh['inference_count']}",
        )

    def test_in_place_parameter_update_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        before = _result(handle)
        with torch.no_grad():
            net.gain.copy_(torch.tensor([2.0], dtype=torch.float32))
        with self.assertRaises(RuntimeError) as ctx:
            _search(net, root=handle)
        self.assertIn("generation", str(ctx.exception).lower())
        self.assertIn("new handle", str(ctx.exception).lower())
        # Validation precedes any cached-state mutation: the previous result is
        # intact and was not relabelled onto the new weights.
        after = _result(handle)
        self.assertEqual(after["status"], before["status"])
        np.testing.assert_allclose(after["policy"], before["policy"])
        self.assertEqual(after["visits"], before["visits"])

    def test_persistent_buffer_update_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        net.offset.fill_(0.5)
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_parameter_replacement_with_matching_version_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        version = net.gain._version
        net.gain = torch.nn.Parameter(torch.tensor([0.25], dtype=torch.float32))
        # Same version number, different object and different values: identity
        # plus content re-hash must catch it.
        self.assertEqual(net.gain._version, version)
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_identical_state_reload_allowed_after_verification(self):
        net = ClockQNet()
        _, handle = _search(net)
        state = {name: value.detach().clone() for name, value in net.state_dict().items()}
        net.load_state_dict(state)
        _, again = _search(net, root=handle)
        self.assertIs(again, handle)
        self.assertEqual(handle.last_status, "searched")

    def test_different_model_object_rejected_even_with_equal_weights(self):
        net_a = ClockQNet()
        _, handle = _search(net_a)
        net_b = ClockQNet()
        net_b.load_state_dict(net_a.state_dict())
        self.assertEqual(float(net_b.gain.item()), float(net_a.gain.item()))
        with self.assertRaises(ValueError) as ctx:
            _search(net_b, root=handle)
        self.assertIn("object", str(ctx.exception).lower())

    def test_mode_flip_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        net.train()
        with self.assertRaises(RuntimeError) as ctx:
            _search(net, root=handle)
        self.assertIn("mode", str(ctx.exception).lower())
        net.eval()
        _, again = _search(net, root=handle)
        self.assertIs(again, handle)

    def test_mode_sensitive_model_requires_eval_mode(self):
        net = torch.nn.Sequential(torch.nn.Conv2d(16, 4, 1), torch.nn.BatchNorm2d(4))
        with self.assertRaises(ValueError) as ctx:
            NativeSearchHandle(net, _params())
        self.assertIn("eval", str(ctx.exception).lower())
        net.eval()
        handle = NativeSearchHandle(net, _params())
        self.assertTrue(handle.evaluator_version_tracking)

    def test_unavailable_version_counter_uses_content_hash_fallback(self):
        with torch.inference_mode():
            net = ClockQNet()
        _, handle = _search(net)
        self.assertFalse(handle.evaluator_version_tracking)
        with torch.inference_mode():
            net.offset.fill_(1.0)
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_new_handle_for_evaluator_b_agrees_with_fresh_reference(self):
        net_b = ClockQNet(gain=0.5)
        _, handle_b = _search(net_b)
        _, reference = _search(ClockQNet(gain=0.5))
        self.assertEqual(handle_b.evaluator_fingerprint, reference.evaluator_fingerprint)
        self.assertTrue(_same_results(_result(handle_b), _result(reference)))

    def test_new_handle_does_not_inherit_old_generation_state(self):
        net_a = ClockQNet(gain=1.0)
        _, handle_a = _search(net_a)
        net_b = ClockQNet(gain=0.5)
        _, handle_b = _search(net_b, root=None)
        self.assertIsNot(handle_a, handle_b)
        self.assertNotEqual(handle_a.evaluator_fingerprint, handle_b.evaluator_fingerprint)
        _, fresh_b = _search(ClockQNet(gain=0.5))
        self.assertTrue(_same_results(_result(handle_b), _result(fresh_b)))

    def test_buffer_replacement_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        net.register_buffer("offset", torch.tensor([0.25], dtype=torch.float32))
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_assign_true_changed_values_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        state = {name: value.detach().clone() for name, value in net.state_dict().items()}
        state["gain"] = torch.tensor([9.0], dtype=torch.float32)
        net.load_state_dict(state, assign=True)
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_tracked_to_versionless_transition_then_mutation_rejected(self):
        net = ClockQNet()
        _, handle = _search(net)
        state = {name: value.detach().clone() for name, value in net.state_dict().items()}
        net.load_state_dict(state)
        _, again = _search(net, root=handle)
        self.assertIs(again, handle)
        # Tracked -> versionless transition: the replacement tensor is created
        # under inference mode, so version counters are unavailable from here on.
        with torch.inference_mode():
            net.gain = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
        self.assertFalse(_version_tracking_available(_registered_tensors(net)))
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_child_mode_flip_rejected(self):
        net = torch.nn.Sequential(torch.nn.Conv2d(16, 4, 1), torch.nn.BatchNorm2d(4))
        net.eval()
        handle = NativeSearchHandle(net, _params())
        net[1].train()
        with self.assertRaises(RuntimeError) as ctx:
            _search(net, root=handle)
        self.assertIn("mode", str(ctx.exception).lower())

    def test_bf16_fingerprint_dtype_safe_and_mutation_detected(self):
        net = _BF16ClockQNet()
        handle = NativeSearchHandle(net, _params())
        self.assertIsInstance(handle.evaluator_fingerprint, str)
        self.assertEqual(len(handle.evaluator_fingerprint), 64)
        self.assertTrue(handle.evaluator_version_tracking)
        with torch.no_grad():
            net.gain.copy_(torch.tensor([2.0], dtype=torch.bfloat16))
        with self.assertRaises(RuntimeError):
            _search(net, root=handle)

    def test_state_fingerprint_handles_scalar_noncontiguous_empty_and_bf16(self):
        net = ClockQNet()
        self.assertEqual(len(_state_fingerprint(net)), 64)
        net.register_buffer("scalar_buf", torch.tensor(0.5))
        net.register_buffer("empty_buf", torch.zeros(0))
        net.register_buffer("strided_buf", torch.zeros(4, 4)[::2, ::2])
        self.assertEqual(len(_state_fingerprint(net)), 64)
        # dtype-safe byte hashing: no float32 cast, original bytes preserved
        self.assertEqual(_tensor_hash_bytes(torch.tensor([1.0], dtype=torch.bfloat16)), b"\x80\x3f")
        self.assertEqual(_tensor_hash_bytes(torch.tensor(2.0)), b"\x00\x00\x00\x40")
        self.assertEqual(_tensor_hash_bytes(torch.zeros(0)), b"")


if __name__ == "__main__":
    unittest.main()
