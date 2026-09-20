"""Contract tests for the replay-horizon AB runner (no training, no fs mirroring)."""

from tools import replay_arm_config as rac
from tools import run_replay_horizon_ab as rhr


def test_runner_overlays_validate_and_roles():
    assert rac.validate_overlay(rhr.CONTROL_OVERLAY, rhr.CONTROL)["replay_generation_aware"] is False
    cand = rac.validate_overlay(rhr.CANDIDATE_OVERLAY, rhr.CANDIDATE)
    assert cand["replay_generation_aware"] is True
    assert cand["replay_recent_generation_count"] == 4
    assert cand["max_replay_positions"] == 244496
    assert cand["replay_hard_max_positions"] == 250000
    assert cand["replay_selection_seed"] == 7


def test_runner_expected_training_matches_overlays():
    for arm in rhr.ARMS:
        assert rhr.EXPECTED_TRAINING[arm] == rhr.OVERLAYS[arm]["training"]


def test_runner_config_diff_is_replay_only():
    base = {
        "training": {
            "input_channels": 16,
            "num_epochs": 6,
            "max_replay_positions": 15000,
            "replay_generation_aware": False,
        },
        "mcts": {"max_positions_per_game": 0},
    }
    control = rac.resolve_settings(base, rhr.CONTROL_OVERLAY)
    candidate = rac.resolve_settings(base, rhr.CANDIDATE_OVERLAY)
    diff = rac.config_diff(control, candidate)
    assert diff["only_allowed"] is True
    assert all(d["allowed"] for d in diff["diffs"])


def test_runner_both_arms_use_all_position_sampling():
    assert rhr.KNOB == {rhr.CONTROL: 0, rhr.CANDIDATE: 0}
