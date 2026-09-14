"""Frozen activation-probe unit tests (pure summary functions; no GPU)."""

import torch

from tools import activation_probe as ap


class TestSummarizeActivationTests:
    def test_summary_fields_and_dead_channels(self):
        x = torch.zeros(2, 4, 3, 3)
        x[:, 0] = torch.arange(18, dtype=torch.float32).reshape(
            2, 3, 3
        )  # channel 0 varies
        s = ap.summarize_activation(x)
        assert s["n"] == 2 * 4 * 3 * 3
        assert s["dead_channels"] == 3
        assert s["near_zero_frac"] > 0.7
        assert s["max_abs"] == 17.0
        assert {
            "mean",
            "std",
            "median",
            "p01",
            "p05",
            "p95",
            "p99",
            "saturated_frac",
            "channel_variance_mean",
            "shape",
        }.issubset(s)

    def test_saturation_fraction(self):
        x = torch.full((1, 2, 2, 2), 7.0)
        s = ap.summarize_activation(x)
        assert s["saturated_frac"] == 1.0

    def test_empty_tensor(self):
        assert ap.summarize_activation(torch.zeros(0)) == {"n": 0}


class TestProbeHashTests:
    def test_hash_is_order_sensitive_and_stable(self):
        a = ap.probe_list_hash(["x", "y"])
        b = ap.probe_list_hash(["x", "y"])
        c = ap.probe_list_hash(["y", "x"])
        assert a == b
        assert a != c
