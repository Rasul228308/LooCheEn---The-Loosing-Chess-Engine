"""Phase-3 confirmation statistics + preflight unit tests (fast, CPU only).

Tests the agreement-mixture model, nine/five-cell accounting (S=1 = WL/LW vs DD),
the complete-pair LLR engine, MLE/GOF plumbing, representability, identity
controls, inclusion-table rules, and the odd-interruption guarantee. The full
envelope-wide OC gate (>=10 000 replicates) runs in tools/confirm_preflight.py.
"""

import numpy as np
import pytest

from evaluation.pair_confirm import (
    CELL_ORDER,
    fit_mle_nine,
    five_category_probs,
    five_idx_from_sum,
    gof_parametric_bootstrap,
    group_games_into_pairs,
    llr_weight_per_category,
    lower_one_sided_95,
    nine_cell_probs,
    pair_identity_valid,
    representable_split_max,
    run_confirm_sprt,
    single_game_probs,
    split_rate,
    upper_one_sided_95,
)


class TestModelTests:
    def test_five_and_nine_sum_to_one(self):
        for adv in (-20.0, -10.0, 0.0, 10.0):
            assert abs(float(nine_cell_probs(adv, 0.45, 0.5).sum()) - 1.0) < 1e-12
            assert abs(float(five_category_probs(adv, 0.45, 0.5).sum()) - 1.0) < 1e-12
            assert np.all(five_category_probs(adv, 0.45, 0.5) >= 0.0)

    def test_s1_contains_splits_and_double_draws(self):
        cells = nine_cell_probs(0.0, 0.45, 0.5)
        dd = cells[CELL_ORDER.index(("D", "D"))]
        wl = cells[CELL_ORDER.index(("W", "L"))]
        lw = cells[CELL_ORDER.index(("L", "W"))]
        assert dd > 0.0 and wl > 0.0 and lw > 0.0
        five = five_category_probs(0.0, 0.45, 0.5)
        assert abs(five[five_idx_from_sum(1.0)] - (dd + wl + lw)) < 1e-12
        assert abs(split_rate(0.0, 0.45, 0.5) - (wl + lw)) < 1e-12

    def test_infeasible_margins_fail_closed(self):
        with pytest.raises(ValueError):
            single_game_probs(-1000.0, 0.9)
        with pytest.raises(ValueError):
            nine_cell_probs(0.0, 0.45, 1.5)

    def test_llr_weights_monotone_and_direction(self):
        w = llr_weight_per_category(10.0, 0.45, 0.5)
        assert np.all(np.diff(w) > 0.0)
        assert w[0] < 0.0 < w[4]


class TestEngineTests:
    def test_sweep_accepts_and_getting_rejected(self):
        r = run_confirm_sprt([2.0] * 300, 10.0, 0.05, 0.10, 2000, 0.45, 0.5)
        assert r["stop_reason"] == "accept_noninferiority"
        r2 = run_confirm_sprt([0.0] * 300, 10.0, 0.05, 0.10, 2000, 0.45, 0.5)
        assert r2["stop_reason"] == "reject_noninferiority"

    def test_mixed_pairs_inconclusive_at_budget(self):
        r = run_confirm_sprt([2.0, 0.0] * 200, 10.0, 0.05, 0.10, 400, 0.45, 0.5)
        assert r["stop_reason"] == "max_pairs_inconclusive"
        assert r["complete_pairs"] == 400

    def test_split_pairs_are_retained_and_s1_inclusive(self):
        # A pure S=1 stream (all true splits/double draws) carries some evidence
        # via the five-category likelihood and must never be discarded.
        r = run_confirm_sprt([1.0] * 500, 10.0, 0.05, 0.10, 2000, 0.45, 0.5)
        assert r["complete_pairs"] == 500

    def test_odd_interruption_no_decision(self):
        pairs, rem = group_games_into_pairs([1.0, 0.0, 0.5, 0.5, 1.0])
        assert pairs == [1.0, 1.0]
        assert rem == 1  # incomplete game never forms a pair or decides

    def test_budget_link_assertion(self):
        from config import ConfirmationContractSettings, ExperimentsSettings
        from evaluation.confirm_contract import load_confirm_contract

        class _Cfg:
            experiments = ExperimentsSettings(
                position_sampling_confirmation=ConfirmationContractSettings(
                    draw_probability=0.45, agreement_rho=0.5
                )
            )

        contract = load_confirm_contract(_Cfg())
        assert contract.max_games == 4000 and contract.max_pairs == 2000
        contract.assert_budget_linked()


class TestIdentityTests:
    def test_valid_pair_passes(self):
        a = {"start_fen": "fen1", "seed_policy_token": "tok", "pair": 1}
        b = {"start_fen": "fen1", "seed_policy_token": "tok", "pair": 1}
        assert pair_identity_valid(a, b, seed_policy_token="tok") is None

    def test_fen_or_seed_mismatch_marks_invalid(self):
        a = {"start_fen": "fen1", "seed_policy_token": "tok", "pair": 1}
        b = {"start_fen": "fen2", "seed_policy_token": "tok", "pair": 1}
        assert "same-FEN" in pair_identity_valid(a, b, "tok")
        b2 = {"start_fen": "fen1", "seed_policy_token": "tok2", "pair": 1}
        assert "seed" in pair_identity_valid(a, b2, "tok")


class TestFitTests:
    def test_mle_recovers_known_parameters(self):
        p = nine_cell_probs(0.0, 0.45, 0.5)
        rng = np.random.RandomState(7)
        counts = rng.multinomial(120000, p).astype(float)
        fit = fit_mle_nine(counts, res=200, refine_steps=2)
        assert abs(fit["d"] - 0.45) < 0.04
        assert abs(fit["rho"] - 0.5) < 0.04

    def test_gof_returns_valid_pvalue(self):
        p = nine_cell_probs(0.0, 0.45, 0.5)
        rng = np.random.RandomState(3)
        counts = rng.multinomial(20000, p).astype(float)
        fit = fit_mle_nine(counts, res=120, refine_steps=0)
        gof = gof_parametric_bootstrap(counts, fit["d"], fit["rho"], replicates=30, seed=11)
        assert 0.0 < gof["p_value"] <= 1.0
        assert gof["replicates"] == 30

    def test_representable_split_max(self):
        rep_lo = representable_split_max([0.05], [0.0, 1.0])
        rep_hi = representable_split_max([0.95], [1.0])
        assert rep_lo["split"] >= rep_hi["split"]


class TestBoundsTests:
    def test_one_sided_bounds_order(self):
        lo = lower_one_sided_95(0.5, 1000)
        hi = upper_one_sided_95(0.5, 1000)
        assert lo < 0.5 < hi
        assert lo < hi


class TestInclusionTests:
    def test_inclusion_rules(self):
        from tools.confirm_preflight import evaluate_inclusion

        base = {
            "name": "iter23_vs_itself",
            "candidate_hash": "a" * 40,
            "baseline_hash": "a" * 40,
            "games": 100,
            "candidate_score_rate": 0.5,
            "reads": 200,
            "temperature_tau": 0.5,
            "evaluator_version": "sprt_v2_pair_complete",
            "outcome": "inconclusive",
            "pair_outcomes": [{"outcome": "1.0-0.0", "score": 1.0}] * 50,
        }
        inc = evaluate_inclusion(0, base, "f" * 64)
        assert inc["inclusion"] is True

        weak = dict(base, name="iter23_vs_iter0_known_weak", baseline_hash="b" * 40)
        assert evaluate_inclusion(1, weak, "f" * 64)["inclusion"] is False
        assert "weak" in evaluate_inclusion(1, weak, "f" * 64)["exclusion_reason"]

        tau0 = dict(base, temperature_tau=0.0)
        rec = evaluate_inclusion(2, tau0, "f" * 64)
        assert rec["inclusion"] is False
        assert "protocol mismatch" in rec["exclusion_reason"]


def test_uncalibrated_contract_fails_closed():
    """settings still carry null d/rho until the adequacy gates pass."""
    from evaluation.confirm_contract import load_confirm_contract

    with pytest.raises(ValueError):
        load_confirm_contract()
