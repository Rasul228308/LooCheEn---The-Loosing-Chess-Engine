"""Source-stratified holdout metrics tests (2026-08-29 diagnostic matrix).

The per-source slicing must (a) partition all rows, (b) produce identical
totals via the "all" mask, (c) carry the target entropy/support/weight
fields, and (d) not regress the top-level keys used by holdout_diagnostic.
"""

import unittest

import numpy as np

import encoding
from beta_chess import get_device
from beta_chess.data_loader import rows_to_columnar
from beta_chess.model import ChessNet
from evaluation.metrics import (
    _row_entropy_support,
    _source_masks,
    holdout_policy_metrics,
    holdout_value_metrics,
)


def _make_rows(n, source):
    import chess
    import chess.variant

    board = encoding.encode_board(chess.variant.AntichessBoard())
    rows = []
    for i in range(n):
        state = board.copy()
        state[0, 0, 0] = float(i)
        policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
        policy[i % encoding.MOVE_REPRESENTATION_SIZE] = 1.0
        rows.append(
            [
                state,
                policy,
                float(0.5 if i % 2 else -0.5),
                float(0.5 if i % 2 else -0.5),
                1.0,
                1.0,
                source,
                0,
            ]
        )
    return rows


class SourceMaskTests(unittest.TestCase):
    def test_masks_partition_all_rows(self):
        cd = rows_to_columnar(_make_rows(10, "selfplay") + _make_rows(6, "lichess"))
        masks = _source_masks(cd)
        self.assertEqual(set(masks), {"selfplay", "lichess"})
        union = masks["selfplay"] | masks["lichess"]
        self.assertTrue(np.all(union))
        self.assertEqual(int(masks["selfplay"].sum()), 10)
        self.assertEqual(int(masks["lichess"].sum()), 6)

    def test_row_entropy_support_uniform(self):
        cd = rows_to_columnar(_make_rows(4, "selfplay"))
        entropy, support = _row_entropy_support(cd)
        self.assertEqual(support.tolist(), [1, 1, 1, 1])
        np.testing.assert_allclose(entropy, 0.0, atol=1e-6)


class HoldoutBySourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = get_device()
        cls.net = ChessNet()
        cls.net.to(cls.device)
        cls.net.eval()
        cls.cd = rows_to_columnar(_make_rows(12, "selfplay") + _make_rows(8, "lichess"))

    def test_policy_metrics_by_source_keys_and_totals(self):
        out = holdout_policy_metrics(self.net, self.cd, self.device)
        self.assertEqual(out["n_rows"], 20)
        self.assertIn("by_source", out)
        self.assertEqual(set(out["by_source"]), {"selfplay", "lichess"})
        self.assertEqual(out["by_source"]["selfplay"]["n_rows"], 12)
        self.assertEqual(out["by_source"]["lichess"]["n_rows"], 8)
        # Totals agree with the "all" aggregation (per-source means are
        # rounded to 6dp, so the recombined total matches within 1e-5).
        self.assertAlmostEqual(
            out["policy_loss_holdout"],
            out["by_source"]["selfplay"]["policy_loss"] * 0.6 + out["by_source"]["lichess"]["policy_loss"] * 0.4,
            places=5,
        )
        # Diagnostic fields present per source.
        for m in out["by_source"].values():
            for key in ("n_rows", "policy_loss", "policy_top1", "policy_top5",
                        "policy_kl", "legal_policy_mass", "target_entropy_mean",
                        "target_support_mean", "mean_policy_weight"):
                self.assertIn(key, m)

    def test_value_metrics_by_source(self):
        out = holdout_value_metrics(self.net, self.cd, self.device)
        self.assertIn("by_source", out)
        for key in ("value_brier", "value_corr", "value_sign_acc", "n_rows"):
            self.assertIn(key, out["by_source"]["lichess"])


if __name__ == "__main__":
    unittest.main()
