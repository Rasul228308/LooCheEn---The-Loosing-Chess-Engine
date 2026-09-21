"""Tests for immutable per-arm replay configuration overlays (CPU-only)."""

import json
import os

import pytest

from tools import replay_arm_config as rac


def _base():
    return {
        "general": {"resource_mode": "auto"},
        "training": {
            "input_channels": 16,
            "max_replay_positions": 15000,
            "replay_generation_aware": False,
            "num_epochs": 6,
        },
        "mcts": {"max_positions_per_game": 0},
    }


CONTROL_OVERLAY = {"training": {"max_replay_positions": 15000, "replay_generation_aware": False}}
CANDIDATE_OVERLAY = {
    "training": {
        "max_replay_positions": 244496,
        "replay_generation_aware": True,
        "replay_recent_generation_count": 4,
        "replay_per_generation_positions": 0,
        "replay_hard_max_positions": 250000,
        "replay_selection_seed": 7,
        "replay_allow_above_hard_max": False,
        "replay_generation_fallback_legacy": False,
    }
}


def test_validate_overlay_rejects_non_replay_fields():
    with pytest.raises(ValueError):
        rac.validate_overlay({"training": {"learning_rate": 0.1}}, rac.CONTROL_ROLE)
    with pytest.raises(ValueError):
        rac.validate_overlay({"mcts": {}}, rac.CONTROL_ROLE)


def test_validate_overlay_role_rules():
    with pytest.raises(ValueError):
        rac.validate_overlay({"training": {"replay_generation_aware": True}}, rac.CONTROL_ROLE)
    with pytest.raises(ValueError):
        rac.validate_overlay({"training": {"replay_generation_aware": False}}, rac.CANDIDATE_ROLE)
    assert rac.validate_overlay(CONTROL_OVERLAY, rac.CONTROL_ROLE)["max_replay_positions"] == 15000
    assert rac.validate_overlay(CANDIDATE_OVERLAY, rac.CANDIDATE_ROLE)["replay_recent_generation_count"] == 4


def test_resolve_and_diff_only_replay_fields():
    base = _base()
    control = rac.resolve_settings(base, CONTROL_OVERLAY)
    candidate = rac.resolve_settings(base, CANDIDATE_OVERLAY)
    # base untouched
    assert base["training"]["max_replay_positions"] == 15000
    assert candidate["training"]["num_epochs"] == 6  # unchanged non-replay field
    diff = rac.config_diff(control, candidate)
    assert diff["only_allowed"] is True
    assert {d["field"] for d in diff["diffs"]} >= {"training.replay_generation_aware", "training.max_replay_positions"}


def test_diagnostics_overlay_is_allowed_and_only_behavior_neutral_keys():
    overlay = {
        "training": {"max_replay_positions": 15000, "replay_generation_aware": False},
        "diagnostics": {"replay_contribution_enabled": True},
    }
    tr = rac.validate_overlay(overlay, rac.CONTROL_ROLE)
    assert tr["max_replay_positions"] == 15000
    resolved = rac.resolve_settings(_base(), overlay)
    assert resolved["diagnostics"]["replay_contribution_enabled"] is True
    # a non-approved diagnostics key is rejected
    with pytest.raises(ValueError):
        rac.validate_overlay({"diagnostics": {"log_activations": True}}, rac.CONTROL_ROLE)
    with pytest.raises(ValueError):
        rac.validate_overlay({"unexpected": {}}, rac.CONTROL_ROLE)


def test_diagnostics_enabled_differs_from_base_but_is_allowed():
    base = _base()
    overlay = {
        "training": {"max_replay_positions": 244496, "replay_generation_aware": True},
        "diagnostics": {"replay_contribution_enabled": True},
    }
    resolved = rac.resolve_settings(base, overlay)
    diff = rac.config_diff(base, resolved)
    assert diff["only_allowed"] is True
    assert any(d["field"] == "diagnostics.replay_contribution_enabled" for d in diff["diffs"])


def test_config_diff_flags_non_replay_divergence():
    control = _base()
    candidate = _base()
    candidate["training"]["learning_rate"] = 0.5
    diff = rac.config_diff(control, candidate)
    assert diff["only_allowed"] is False


def test_materialize_does_not_mutate_base_file(tmp_path):
    base_path = tmp_path / "settings.json"
    base_path.write_text(json.dumps(_base()), encoding="utf-8")
    base_sha_before = rac.hash_file(str(base_path))

    arm = tmp_path / "control"
    os.makedirs(arm)
    # Simulate the mirror hardlink: arm settings.json is the same inode as base.
    os.link(base_path, arm / "settings.json")

    ver = rac.materialize_arm_config(
        str(arm), _base(), CONTROL_OVERLAY, rac.CONTROL_ROLE,
        expected_training={"replay_generation_aware": False, "max_replay_positions": 15000},
        code_revision="deadbeef",
    )
    assert os.path.exists(arm / "replay_overlay.json")
    assert os.path.exists(arm / "resolved_settings.json")
    assert os.path.exists(arm / "config_diff_allowlist.json")
    assert os.path.exists(arm / "verification" / "control_config_verification.json")
    # Production/base file is byte-identical (the hardlink was replaced, not written through).
    assert rac.hash_file(str(base_path)) == base_sha_before
    assert ver["live_settings_sha256"] == ver["resolved_settings_sha256"]


def test_verify_arm_config_detects_tampering(tmp_path):
    arm = tmp_path / "candidate"
    ver = rac.materialize_arm_config(
        str(arm), _base(), CANDIDATE_OVERLAY, rac.CANDIDATE_ROLE,
        expected_training={
            "replay_generation_aware": True,
            "max_replay_positions": 244496,
            "replay_hard_max_positions": 250000,
            "replay_recent_generation_count": 4,
            "replay_selection_seed": 7,
            "replay_per_generation_positions": 0,
            "replay_allow_above_hard_max": False,
            "replay_generation_fallback_legacy": False,
        },
        code_revision="deadbeef",
    )
    assert (
        rac.verify_arm_config(str(arm), rac.CANDIDATE_ROLE, ver["overlay_sha256"], ver["resolved_settings_sha256"])
        == []
    )
    # Tamper the resolved file -> hash mismatch detected.
    resolved = rac.load_json(str(arm / "resolved_settings.json"))
    resolved["training"]["max_replay_positions"] = 999
    rac.write_json_atomic(str(arm / "resolved_settings.json"), resolved)
    diffs = rac.verify_arm_config(str(arm), rac.CANDIDATE_ROLE, ver["overlay_sha256"], ver["resolved_settings_sha256"])
    assert any("resolved settings hash mismatch" in d for d in diffs)


def test_materialize_rejects_role_mismatch(tmp_path):
    with pytest.raises(ValueError):
        rac.materialize_arm_config(
            str(tmp_path / "candidate"), _base(), CANDIDATE_OVERLAY, rac.CANDIDATE_ROLE,
            expected_training={"max_replay_positions": 1},  # wrong on purpose
            code_revision="x",
        )
