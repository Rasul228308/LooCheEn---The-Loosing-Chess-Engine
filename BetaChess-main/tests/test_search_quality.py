"""Search-quality benchmark pure-function tests (Stage 2).

Pins the metric conventions before they rank candidates:
- action regret R(s,a) = V_ref(a*) - V_ref(a_chosen), both from the SAME
  reference root-child Q, side-to-move perspective; R >= 0 by construction.
- policy CE/KL over the legal-action support (reference as the reference).
- top-k overlap; entropy; suite filters (sub-suite assignment).
- paired per-position comparison statistics: positive=better deltas,
  metric-aware tie tolerance, improve/tie/worsen, distribution summaries,
  seed-fixed bootstrap CI (conditional on the frozen suite).
"""

import unittest

from tools.benchmark_search_quality import (
    _entropy,
    _policy_ce_kl,
    _topk_overlap,
    bootstrap_ci,
    classify_deltas,
    paired_delta,
    summarize_deltas,
    tie_tolerance,
)


class MetricConventionTests(unittest.TestCase):
    def test_entropy_range(self):
        # Uniform over 4 actions -> max entropy (ln 4).
        self.assertAlmostEqual(_entropy({1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}), 1.38629, places=4)
        # Deterministic -> ~0.
        self.assertAlmostEqual(_entropy({1: 1.0, 2: 0.0}), 0.0, places=4)

    def test_policy_ce_kl(self):
        ref = {"a": 0.5, "b": 0.5}
        cand = {"a": 0.5, "b": 0.5}
        ce, kl = _policy_ce_kl(cand, ref)
        self.assertAlmostEqual(ce, 0.69315, places=4)  # -0.5*ln0.5 - 0.5*ln0.5
        self.assertAlmostEqual(kl, 0.0, places=6)
        cand2 = {"a": 1.0, "b": 0.0}
        ce2, kl2 = _policy_ce_kl(cand2, ref)
        # The candidate assigns ~0 mass to a reference-supported action (b):
        # CE -> -(0.5 * log(1e-12)) = 13.8 (the log floor), KL large.
        self.assertAlmostEqual(ce2, 13.81551, places=4)
        self.assertGreater(kl2, 10.0)

    def test_topk_overlap(self):
        ref = {"a": 3.0, "b": 2.0, "c": 1.0}
        cand = {"a": 3.0, "b": 2.0, "c": 1.0}
        self.assertEqual(_topk_overlap(cand, ref, 1), 1.0)
        self.assertEqual(_topk_overlap(cand, ref, 3), 1.0)
        cand2 = {"c": 3.0, "b": 2.0, "a": 1.0}
        self.assertEqual(_topk_overlap(cand2, ref, 1), 0.0)
        self.assertEqual(_topk_overlap(cand2, ref, 3), 1.0)

    def test_regret_convention_ge_zero(self):
        # R = V_ref(a*) - V_ref(a_chosen) with a* = argmax Q_ref -> R >= 0.
        # Exercised through the dashboard on real positions; here we pin the
        # formula with a synthetic reference child-Q table.
        ref_q = {"a": 0.6, "b": 0.4, "c": -0.2}
        a_star = max(ref_q, key=ref_q.get)
        for chosen in ref_q:
            regret = ref_q[a_star] - ref_q[chosen]
            self.assertGreaterEqual(regret, 0.0)
        self.assertEqual(ref_q[a_star] - ref_q[a_star], 0.0)


class PairedComparisonTests(unittest.TestCase):
    def test_paired_delta_sign_convention(self):
        # Positive = better for every metric at reporting time.
        self.assertAlmostEqual(paired_delta("top1_overlap", 0.3, 0.5), 0.2)
        self.assertAlmostEqual(paired_delta("top1_overlap", 0.5, 0.3), -0.2)
        self.assertAlmostEqual(paired_delta("policy_kl", 0.5, 0.3), 0.2)  # lower-better
        self.assertAlmostEqual(paired_delta("policy_kl", 0.3, 0.5), -0.2)
        self.assertAlmostEqual(paired_delta("action_regret", 0.2, 0.1), 0.1)

    def test_tie_tolerance_metric_aware(self):
        self.assertEqual(tie_tolerance("top1_overlap", 0.4), 0.0)      # exact
        self.assertEqual(tie_tolerance("legal_policy_mass", 1.0), 0.0)
        # continuous: |d| < max(1e-6, 1e-3 * |m|)
        self.assertAlmostEqual(tie_tolerance("policy_kl", 0.0), 1e-6)
        self.assertAlmostEqual(tie_tolerance("policy_kl", 0.5), 5e-4)
        self.assertAlmostEqual(tie_tolerance("value_error", 2.0), 2e-3)

    def test_classify_deltas(self):
        # Continuous metric with tolerance 5e-4 (baseline 0.5).
        deltas = {"p1": 0.01, "p2": 0.0001, "p3": -0.01, "p4": 0.0002}
        improve, tie, worsen = classify_deltas(deltas, "policy_kl", 0.5)
        self.assertEqual((improve, tie, worsen), (1, 2, 1))
        # Exact metric: no tolerance.
        improve, tie, worsen = classify_deltas({"p1": 1e-9, "p2": 0.0}, "top1_overlap", 0.5)
        self.assertEqual((improve, tie, worsen), (1, 1, 0))

    def test_summarize_deltas(self):
        deltas = {"p1": 1.0, "p2": 2.0, "p3": 3.0, "p4": 4.0}
        s = summarize_deltas(deltas)
        self.assertAlmostEqual(s["mean"], 2.5)
        self.assertAlmostEqual(s["median"], 2.5)
        self.assertAlmostEqual(s["q25"], 1.75)
        self.assertAlmostEqual(s["q75"], 3.25)
        self.assertAlmostEqual(s["p10"], 1.3)
        self.assertAlmostEqual(s["p90"], 3.7)

    def test_bootstrap_ci_seed_fixed_and_contains_mean(self):
        import numpy as np

        rng = np.random.RandomState(42)
        deltas = {f"p{i}": float(v) for i, v in enumerate(rng.normal(0.1, 0.3, 120))}
        vals = np.array(list(deltas.values()))
        ci1 = bootstrap_ci(deltas, n_resamples=2000, seed=7)
        ci2 = bootstrap_ci(deltas, n_resamples=2000, seed=7)
        self.assertEqual(ci1["lo"], ci2["lo"])
        self.assertEqual(ci1["hi"], ci2["hi"])
        self.assertLessEqual(ci1["lo"], float(vals.mean()))
        self.assertGreaterEqual(ci1["hi"], float(vals.mean()))
        self.assertEqual(ci1["seed"], 7)
        self.assertEqual(ci1["resamples"], 2000)


if __name__ == "__main__":
    unittest.main()
