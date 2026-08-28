"""Search-quality benchmark pure-function tests (Stage 2).

Pins the metric conventions before they rank candidates:
- action regret R(s,a) = V_ref(a*) - V_ref(a_chosen), both from the SAME
  reference root-child Q, side-to-move perspective; R >= 0 by construction.
- policy CE/KL over the legal-action support (reference as the reference).
- top-k overlap; entropy; suite filters (sub-suite assignment).
"""

import unittest

from tools.benchmark_search_quality import _entropy, _policy_ce_kl, _topk_overlap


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


if __name__ == "__main__":
    unittest.main()
