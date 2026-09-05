"""Phase-2.6 unit tests: paired-score inference, stratified bootstrap, tilt DGP."""

import numpy as np
import pytest

from evaluation.oc_tilt_model import (
    STRESS_NINE_CELL,
    attainable_mean_range,
    calibration_structures,
    conditional_composition_error,
    mu_delta,
    sample_pairs_from_nine_cell,
    sample_pairs_from_tilt,
    solve_tilt_theta,
    stress_mean_and_split,
)
from evaluation.paired_noninferiority import (
    MU_MINUS_10,
    balanced_fen_counts,
    evaluate_pair_records,
    pair_score,
    schedule_hashes,
    stratified_bootstrap_lcb,
)


class TestPairScoreTests:
    def test_pair_score_average(self):
        assert pair_score(1.0, 0.0) == 0.5
        assert pair_score(0.5, 0.5) == 0.5
        assert pair_score(1.0, 1.0) == 1.0

    def test_margin_threshold(self):
        assert abs(MU_MINUS_10 - (1.0 / (1.0 + 10.0 ** (10.0 / 400.0)))) < 1e-12

    def test_schedule_hashes_deterministic(self):
        h1 = schedule_hashes(["a", "b"], b"abc")
        h2 = schedule_hashes(["a", "b"], b"abc")
        assert h1["ordered_fen_schedule_sha256"] == h2["ordered_fen_schedule_sha256"]

    def test_balanced_counts_sum(self):
        counts = balanced_fen_counts(["f1", "f2", "f3"], 2000)
        assert sum(counts.values()) == 2000
        assert max(counts.values()) - min(counts.values()) <= 1


class TestStratifiedTests:
    def test_lcb_below_mean_and_direction(self):
        y_by_fen = {"f1": np.full(500, 0.5), "f2": np.full(500, 0.52)}
        counts = {"f1": 500, "f2": 500}
        lcb = stratified_bootstrap_lcb(y_by_fen, counts, b_replicates=200, seed=1)
        assert lcb < 0.52 + 1e-9

    def test_evaluate_rejects_short_sample(self):
        counts = balanced_fen_counts(["f1", "f2"], 4)
        recs = [
            {"fen": "f1", "pair_id": i, "s1": 1.0, "s2": 0.0}
            for i in range(3)
        ]
        with pytest.raises(ValueError):
            evaluate_pair_records(recs, counts, b_replicates=20, seed=0)

    def test_evaluate_decision_above_threshold(self):
        counts = balanced_fen_counts(["f1", "f2"], 200)
        recs = []
        for i in range(200):
            fen = "f1" if i < 100 else "f2"
            recs.append({"fen": fen, "pair_id": i, "s1": 0.6, "s2": 0.6})
        out = evaluate_pair_records(recs, counts, b_replicates=200, seed=3)
        assert out["clear_noninferiority"] is True
        assert out["n_pairs"] == 200
        assert out["statistical_early_stopping"] is False


class TestTiltTests:
    def test_theta_monotone_across_scenarios(self):
        # Synthetic NON-degenerate q0 (support across all five S categories).
        q0 = np.array([0.05, 0.15, 0.6, 0.15, 0.05])
        thetas = []
        for adv in (-20.0, -10.0, 0.0, 10.0):
            theta, attained = solve_tilt_theta(q0, mu_delta(adv))
            assert abs(attained - mu_delta(adv)) < 1e-6
            thetas.append(theta)
        assert thetas[0] < thetas[1] < thetas[2] < thetas[3]

    def test_observed_cohort_support_is_degenerate(self):
        # The retained near-equal opening-bridge cohort has pair sum S=1.0 for
        # every pair (mirror/balanced); mean(Y) is fixed at 0.5 and CANNOT be
        # tilted. This is the recorded structural reason the OC tilt family is
        # unattainable for nonzero scenarios on this cohort.
        q0, cond, n = calibration_structures()
        lo, hi = attainable_mean_range(q0)
        assert lo == 0.5 and hi == 0.5
        with pytest.raises(RuntimeError, match="simulation_support_insufficient"):
            solve_tilt_theta(q0, mu_delta(-10.0))

    def test_support_insufficient_raises(self):
        q0 = np.zeros(5)
        q0[2] = 1.0  # only S=1.0 supported -> mean fixed at 0.5
        lo, hi = attainable_mean_range(q0)
        assert lo == 0.5 and hi == 0.5
        with pytest.raises(RuntimeError, match="simulation_support_insufficient"):
            solve_tilt_theta(q0, 0.48556)

    def test_conditional_composition_preserved(self):
        q0, cond, n = calibration_structures()
        cells = sample_pairs_from_tilt(q0, cond, 0.0, 20000, seed=9)
        err = conditional_composition_error(cells, cond)
        assert err < 0.02


class TestStressTests:
    def test_stress_table_properties(self):
        probs = np.array([STRESS_NINE_CELL[cell] for cell in STRESS_NINE_CELL])
        assert abs(probs.sum() - 1.0) < 1e-12
        assert all(p > 0.0 for p in STRESS_NINE_CELL.values())
        meta = stress_mean_and_split()
        assert abs(meta["candidate_mean_score"] - 0.5) < 1e-9
        assert abs(meta["p_wl_or_lw"] - 0.60) < 1e-9

    def test_stress_sampler_mean(self):
        meta = stress_mean_and_split()
        cells = sample_pairs_from_nine_cell(meta["probs"], 20000, seed=5)
        mean_y = np.mean([y for (_a, _b, y) in cells])
        assert abs(mean_y - 0.5) < 0.01
