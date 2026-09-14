"""Architecture report unit tests (no GPU; no real checkpoint load)."""

import torch

from tools import architecture_report as ar


class TestShapeHelpersTests:
    def test_param_count_from_shapes(self):
        sd = {
            "a": torch.zeros(2, 3),
            "b": torch.zeros(5),
            "meta": "not-a-tensor",
        }
        assert ar.param_count_from_shapes(sd) == 11

    def test_state_dict_summary_blocks(self):
        sd = {
            "conv.conv.weight": torch.zeros(128, 16, 3, 3),
            "res_blocks.0.conv1.weight": torch.zeros(128, 128, 3, 3),
            "res_blocks.7.conv2.weight": torch.zeros(128, 128, 3, 3),
        }
        s = ar.state_dict_summary(sd)
        assert s["n_tensors"] == 3
        assert s["residual_blocks_seen"] == 2
        assert s["first_tensor_shapes"]["conv.conv.weight"] == [128, 16, 3, 3]


class TestCompareTests:
    def test_compare_detects_mismatch(self):
        active = {"num_residual_blocks": 8, "conv_channels": 128}
        ckpt = {"num_residual_blocks": 12, "conv_channels": 256}
        out = ar.compare(active, ckpt)
        assert out["compatible"] is False
        assert set(out["differences"]) == {"num_residual_blocks", "conv_channels"}

    def test_compare_match(self):
        active = {"num_residual_blocks": 8, "conv_channels": 128}
        assert ar.compare(active, dict(active))["compatible"] is True


class TestConfigDefaultsTests:
    def test_active_config_matches_expected_shape(self):
        active = ar.active_config_values()
        # settings.json currently selects the small b8c128 profile
        assert active["num_residual_blocks"] == 8
        assert active["conv_channels"] == 128

    def test_dataclass_defaults_exist(self):
        d = ar.dataclass_defaults()
        assert d["num_residual_blocks"] == 12  # fallback default, not active
        assert d["conv_channels"] == 256
