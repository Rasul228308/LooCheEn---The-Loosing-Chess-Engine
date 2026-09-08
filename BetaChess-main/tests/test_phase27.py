"""Phase-2.7 unit tests: metric/threshold logic (GPU-free)."""

import pytest

from tools.phase27_discrimination import relation_pass, summarize_pairs


def _rows(mean_y, sd, s1, wb):
    return [{"mean_y": mean_y, "sd_y": sd, "p_s1_share": s1,
             "candidate_white_minus_black": wb, "n_pairs": 100, "p_dd": 0.0,
             "p_wl_or_lw": 0.0, "fen_counts": {}}]


class TestMetricsTests:
    def test_non_degenerate_passes_for_same(self):
        rows = _rows(0.5, 0.10, 0.5, 0.01)
        assert relation_pass("same", rows) == []

    def test_reject_degenerate_s1(self):
        rows = _rows(0.5, 0.0, 1.0, 0.0)
        fails = relation_pass("near", rows)
        assert any("sd_y" in f or "P(S=1.0)" in f for f in fails)

    def test_weak_direction_gate(self):
        # weak candidate (iter0) is expected to be behind iter236 by >= 0.10.
        assert relation_pass("weak", _rows(0.5, 0.10, 0.5, 0.0))
        assert relation_pass("weak", _rows(0.30, 0.10, 0.5, 0.0)) == []

    def test_expected_direction_unstable_across_schedules(self):
        rows = [_rows(0.30, 0.1, 0.5, 0.0)[0], _rows(0.55, 0.1, 0.5, 0.0)[0]]
        fails = relation_pass("weak", rows)
        assert any("not stable" in f for f in fails)

    def test_color_imbalance_rejected(self):
        rows = _rows(0.5, 0.10, 0.5, 0.12)
        fails = relation_pass("same", rows)
        assert any("white-black" in f for f in fails)

    def test_summarize_pairs(self):
        pairs = [
            {"fen": "f", "s1": 1.0, "s2": 0.0},
            {"fen": "f", "s1": 0.5, "s2": 0.5},
            {"fen": "f", "s1": 0.0, "s2": 1.0},
        ]
        s = summarize_pairs(pairs, {"f": 3})
        assert s["n_pairs"] == 3
        assert abs(s["mean_y"] - 0.5) < 1e-9
        assert s["p_dd"] == pytest.approx(1 / 3)
        assert s["p_wl_or_lw"] == pytest.approx(2 / 3)
