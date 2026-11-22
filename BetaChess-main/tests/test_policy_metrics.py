"""Decision-only policy metric tests (stored legal masks)."""

import math
import unittest

import numpy as np
import torch

from beta_chess.metrics import (
    aggregate_policy_rows,
    decision_mask,
    legal_count,
    policy_row_metrics,
    random_baseline_topk,
    topk_eligible_mask,
)


class LegalCountTests(unittest.TestCase):
    def test_count_from_csr(self):
        ptr = np.array([0, 2, 5, 6, 6], dtype=np.int64)
        self.assertEqual(legal_count(ptr).tolist(), [2, 3, 1, 0])
        self.assertEqual(legal_count(torch.from_numpy(ptr)).tolist(), [2, 3, 1, 0])

    def test_forced_and_topk_masks(self):
        ptr = np.array([0, 1, 3, 6, 7], dtype=np.int64)
        self.assertEqual(decision_mask(ptr).tolist(), [False, True, True, False])
        self.assertEqual(topk_eligible_mask(ptr, 2).tolist(), [False, False, True, False])
        self.assertEqual(random_baseline_topk(legal_count(ptr), 2), 2 / 3)


class ToyPolicyMetricsTests(unittest.TestCase):
    """Known-answer example: 5 rows, 6 actions, explicit legal sets."""

    def setUp(self):
        # Row 0: 2 legal, best played.
        # Row 1: 6 legal, played rank 4.
        # Row 2: 1 legal (forced), played only move.
        # Row 3: 6 legal, best played.
        # Row 4: 5 legal, best played (top-5 must not count it).
        self.logp = torch.tensor(
            [
                [-0.5, -1.5, -9.0, -9.0, -9.0, -9.0],
                [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
                [-9.0, -9.0, -0.1, -9.0, -9.0, -9.0],
                [0.0, -0.1, -0.2, -0.3, -0.4, -0.5],
                [-0.2, -0.3, -0.4, -0.5, -0.6, -9.0],
            ],
            dtype=torch.float32,
        )
        self.played = np.array([0, 3, 2, 0, 0], dtype=np.int64)
        self.indices = np.array([0, 1, 0, 1, 2, 3, 4, 5, 2, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4])
        self.ptr = np.array([0, 2, 8, 9, 15, 20], dtype=np.int64)

    def test_row_values(self):
        rm = policy_row_metrics(self.logp, self.played, self.indices, self.ptr)
        np.testing.assert_array_equal(rm["legal_count"], [2, 6, 1, 6, 5])
        np.testing.assert_array_equal(rm["rank"], [1, 4, 1, 1, 1])
        np.testing.assert_array_equal(rm["top1_hit"], [True, False, False, True, True])
        np.testing.assert_array_equal(rm["top5_hit"], [False, True, False, True, False])

        logz0 = math.log(math.exp(-0.5) + math.exp(-1.5))
        logz1 = math.log(sum(math.exp(x) for x in (-0.1, -0.2, -0.3, -0.4, -0.5, -0.6)))
        logz3 = math.log(sum(math.exp(x) for x in (0.0, -0.1, -0.2, -0.3, -0.4, -0.5)))
        logz4 = math.log(sum(math.exp(x) for x in (-0.2, -0.3, -0.4, -0.5, -0.6)))
        expected = [logz0 + 0.5, logz1 + 0.4, 0.0, logz3, logz4 + 0.2]
        np.testing.assert_allclose(rm["ce_masked"], expected, atol=1e-6)
        np.testing.assert_allclose(
            rm["legal_mass"], [math.exp(logz0), math.exp(logz1), math.exp(-0.1), math.exp(logz3), math.exp(logz4)],
            atol=1e-6,
        )

    def test_aggregate_forced_excluded(self):
        rm = policy_row_metrics(self.logp, self.played, self.indices, self.ptr)
        all_rows = aggregate_policy_rows(rm, np.ones(5, dtype=bool))
        self.assertEqual(all_rows["n_rows"], 5)
        self.assertEqual(all_rows["n_decision"], 4)
        self.assertEqual(all_rows["n_top5_eligible"], 2)
        self.assertAlmostEqual(all_rows["top1_decision"], 0.75)
        self.assertAlmostEqual(all_rows["top5_decision"], 1.0)
        self.assertAlmostEqual(all_rows["random_top1_decision"], (0.5 + 1 / 6 + 1 / 6 + 0.2) / 4)
        self.assertAlmostEqual(all_rows["random_top5_decision"], 5 / 6)

        forced = aggregate_policy_rows(rm, np.array([False, False, True, False, False]))
        self.assertEqual(forced["n_rows"], 1)
        self.assertEqual(forced["n_decision"], 0)
        self.assertIsNone(forced["top1_decision"])
        self.assertIsNone(forced["top5_decision"])
        self.assertIsNone(forced["policy_ce_decision"])


if __name__ == "__main__":
    unittest.main()
