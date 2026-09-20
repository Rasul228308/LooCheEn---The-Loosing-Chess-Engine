"""Tests for the read-only c20 sampling causal-diagnosis generator (CPU-only)."""

import math

from tools import p4_c20_causal_diagnosis as d


def test_bin_label_assigns_fixed_bins():
    assert d._bin_label(1, d.GAME_LENGTH_BINS, d.GAME_LENGTH_LABELS) == "1-40"
    assert d._bin_label(40, d.GAME_LENGTH_BINS, d.GAME_LENGTH_LABELS) == "1-40"
    assert d._bin_label(41, d.GAME_LENGTH_BINS, d.GAME_LENGTH_LABELS) == "41-60"
    assert d._bin_label(80, d.GAME_LENGTH_BINS, d.GAME_LENGTH_LABELS) == "61-80"
    assert d._bin_label(121, d.GAME_LENGTH_BINS, d.GAME_LENGTH_LABELS) == "121+"


def test_stats_reports_expected_shape():
    s = d._stats([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4
    assert s["mean"] == 2.5
    assert s["min"] == 1.0 and s["max"] == 4.0
    assert d._stats([]) == {"n": 0}


def test_correct_uses_wdl_ordering_not_just_argmax():
    won = {"classification": "won", "p_win": 0.6, "p_draw": 0.1, "p_loss": 0.3}
    lost = {"classification": "lost", "p_win": 0.2, "p_draw": 0.1, "p_loss": 0.7}
    wrong_won = {"classification": "won", "p_win": 0.2, "p_draw": 0.1, "p_loss": 0.7}
    assert d._correct(won) is True
    assert d._correct(lost) is True
    assert d._correct(wrong_won) is False
    assert d._correct({"classification": "unproven", "p_win": 0.5, "p_draw": 0.0, "p_loss": 0.5}) is None


def test_entropy_and_ece_bounds():
    assert abs(d._entropy([0.5, 0.5, 0.0]) - math.log(2)) < 1e-9
    assert d._entropy([1.0, 0.0, 0.0]) == 0.0
    # Perfectly calibrated confident-correct pairs -> ECE 0.
    assert d._ece([(1.0, True)] * 10) == 0.0
    # Maximally miscalibrated -> ECE 1.
    assert d._ece([(1.0, False)] * 10) == 1.0


def test_mechanism_classification_is_single_label():
    coverage = {
        "phase_share": {d.ARM_CONTROL: {"late": 0.34}, d.ARM_SAMPLE40: {"late": 0.34}},
        "selected_ratio_vs_control_by_game_length": {"1-40": 0.68},
    }
    value = {
        "arms": {
            d.ARM_CONTROL: {"won": {"accuracy": 0.8343}, "overall": {"accuracy": 0.8374}},
            d.ARM_SAMPLE40: {"won": {"accuracy": 0.7984}, "overall": {"accuracy": 0.81}},
        },
        "calibration_summary": {},
    }
    replay = {
        "arms": {
            d.ARM_CONTROL: {"by_source": {"replay": 1}, "by_age": {"1-2": 1}},
            d.ARM_SAMPLE40: {"by_source": {"replay": 1}, "by_age": {"1-2": 1}},
        }
    }
    opt = {
        "arms": {
            d.ARM_CONTROL: {"nonfinite_grad_tensors": 2, "post_step_nonfinite": 0},
            d.ARM_SAMPLE40: {"nonfinite_grad_tensors": 322, "post_step_nonfinite": 0},
        }
    }
    r = d._rank_mechanisms(coverage, value, replay, opt)
    assert r["value"]["won_class_accuracy_sample40_minus_control"] < 0
    assert r["coverage"]["sample40_minus_control_late_share"] == 0.0
    assert r["replay"]["source_classes_identical"] is True
    nxt = d._next_experiment("VALUE_CALIBRATION_MECHANISM_SUPPORTED")
    assert "value" in nxt["single_changed_variable"]
    assert nxt["arm_definitions"]
