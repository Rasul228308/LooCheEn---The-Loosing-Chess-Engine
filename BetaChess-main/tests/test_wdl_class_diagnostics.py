"""Class-level predicted-WDL / calibration diagnostics tests (pure)."""

from tools.generate_diagnostics import wdl_class_diagnostics


def _rec(cls, pw, pd, pl):
    return {"true_class": cls, "p_win": pw, "p_draw": pd, "p_loss": pl}


class TestWdlClassDiagnosticsTests:
    def test_per_class_and_unproven_descriptive_only(self):
        recs = [
            _rec("won", 0.9, 0.05, 0.05),
            _rec("won", 0.8, 0.1, 0.1),
            _rec("lost", 0.1, 0.1, 0.8),
            _rec("lost", 0.2, 0.2, 0.6),
            _rec("unproven", 0.4, 0.2, 0.4),
        ]
        d = wdl_class_diagnostics(recs)
        assert d["per_class"]["won"]["n"] == 2
        assert d["per_class"]["lost"]["n"] == 2
        # unproven gets distributions but no accuracy/calibration/confusion truth
        assert "value_head_correct" not in d["per_class"]["unproven"]
        assert "ece_p_win_10bin" not in d["per_class"]["unproven"]
        assert (
            "no accuracy" in d["note"].lower()
            or "descriptive-only" in d["note"].lower()
        )

    def test_value_head_correctness_and_confusion(self):
        recs = [_rec("won", 0.9, 0.05, 0.05), _rec("lost", 0.7, 0.1, 0.2)]
        d = wdl_class_diagnostics(recs)
        # won predicted win -> correct; lost predicted win -> incorrect
        assert d["per_class"]["won"]["value_head_correct"] == 1.0
        assert d["per_class"]["lost"]["value_head_correct"] == 0.0
        assert d["confusion_true_class_vs_pred_argmax"]["won"]["win"] == 1
        assert d["confusion_true_class_vs_pred_argmax"]["lost"]["win"] == 1

    def test_brier_and_ece_present_for_labeled(self):
        recs = [_rec("won", 1.0, 0.0, 0.0), _rec("won", 0.0, 0.0, 1.0)]
        d = wdl_class_diagnostics(recs)
        assert d["per_class"]["won"]["brier_p_win"] == 0.5
        assert d["per_class"]["won"]["ece_p_win_10bin"] is not None
