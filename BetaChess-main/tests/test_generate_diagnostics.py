"""P3V diagnostics generator unit tests (pure, no GPU, no matplotlib required)."""

import json

from tools import generate_diagnostics as gd


def _write_jsonl(path, rows):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def _make_source(tmp_path):
    src = tmp_path / "dash"
    lc = []
    book = []
    suite = []
    for i in range(10, 16):
        lc.append(
            {
                "iteration": i,
                "candidate_output_hash": f"h{i}",
                "final_train_policy_loss": 1.0,
                "final_val_policy_loss": 1.2,
                "effective_epochs": 6,
            }
        )
        book.append(
            {
                "ckpt": f"current_net_b8c128_iter{i + 1}.pth.tar",
                "n_positions": 1500,
                "value_accuracy": 0.8,
            }
        )
        suite.append(
            {"candidate_checkpoint_hash": f"h{i}", "policy_ce": 2.0, "value_error": 0.1}
        )
    book.append(
        {
            "ckpt": "current_net_b8c128_iter21.pth.tar",
            "n_positions": 3363,
            "value_accuracy": 0.83,
        }
    )
    _write_jsonl(str(src / "training_lifecycle.jsonl"), lc)
    _write_jsonl(str(src / "book_validation_dashboard.jsonl"), book)
    _write_jsonl(str(src / "search_quality_dashboard.jsonl"), suite)
    _write_jsonl(
        str(src / "holdout_diagnostic.jsonl"),
        [{"candidate_path": "x_iter16.pth.tar", "value": {"value_brier_holdout": 0.9}}],
    )
    _write_jsonl(
        str(src / "perf_iteration_12.jsonl"),
        [{"worker_stats": [{"positions": 100, "positions_kept_after_sampling": 40}]}],
    )
    return str(src)


class TestSourceLoaderTests:
    def test_load_source_rows_and_full_split(self, tmp_path):
        src = _make_source(tmp_path)
        rows, avail, book_full = gd.load_source_rows(src)
        assert 10 in rows and 15 in rows
        assert rows[12]["retention"] == 0.4
        # full-corpus rows separated from telemetry
        assert avail["book_telemetry"]["status"] == "AVAILABLE"
        assert avail["book_full_corpus"]["status"] == "AVAILABLE"
        assert 20 in book_full  # iter21 ckpt -> trained 20
        assert rows[11]["suite_policy_ce"] == 2.0
        assert rows[12]["grad_norm_mean"] is None

    def test_availability_never_fabricates_activation(self, tmp_path):
        src = _make_source(tmp_path)
        _rows, avail, _full = gd.load_source_rows(src)
        assert avail["per_layer_activation"]["status"] == "UNAVAILABLE"
        assert avail["per_layer_gradient"]["status"] == "BACKFILL_AVAILABLE"


class TestRegimeTests:
    def test_detect_effective_recipe_change(self):
        rows = {
            10: {
                "effective_epochs": 6,
                "effective_selfplay_reads": 200,
                "curriculum_phase_id": 0,
            },
            11: {
                "effective_epochs": 6,
                "effective_selfplay_reads": 300,
                "curriculum_phase_id": 0,
            },
            12: {
                "effective_epochs": 6,
                "effective_selfplay_reads": 300,
                "curriculum_phase_id": 1,
            },
        }
        b = gd.detect_regimes(rows)
        assert len(b) == 2
        assert b[0]["iteration"] == 11
        assert "effective_selfplay_reads" in b[0]["fields"][0]
        assert b[1]["iteration"] == 12

    def test_no_boundaries_on_static_recipe(self):
        rows = {
            i: {"effective_epochs": 6, "curriculum_phase_id": 1} for i in range(10, 20)
        }
        assert gd.detect_regimes(rows) == []


class TestAggregateTests:
    def test_block_aggregate_finite_only(self):
        group = [
            {"iteration": 1, "book_value_accuracy": 0.8, "retention": 0.5},
            {"iteration": 2, "book_value_accuracy": 0.9, "retention": None},
            {"iteration": 3, "book_value_accuracy": float("inf"), "retention": 0.6},
        ]
        agg = gd._aggregate(group)
        assert agg["n"] == 3
        assert agg["book_value_accuracy"] == 0.85
        assert agg["retention"] == 0.55


class TestNumTests:
    def test_num_preserves_none_and_nan(self):
        assert gd._num(float("nan")) is None
        assert gd._num(float("inf")) is None
        assert gd._num(0.5) == 0.5
        assert gd._num("x") is None
        assert gd._num_raw(float("inf")) == float("inf")


class TestGradientAuditParseTests:
    def test_audit_summary_rows_counts(self, tmp_path):
        import math

        rows = [
            {
                "iteration": 1,
                "step_applied_inferred": True,
                "nonfinite_grad_tensors": 0,
                "nonfinite_names": [],
                "preclip_total_norm": 1.0,
                "postclip_total_norm": 1.0,
            },
            {
                "iteration": 1,
                "step_applied_inferred": False,
                "nonfinite_grad_tensors": 2,
                "nonfinite_names": ["a.weight", "b.weight"],
                "preclip_total_norm": float("nan"),
                "postclip_total_norm": None,
            },
        ]
        p = tmp_path / "audit.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        parsed = gd._audit_summary_rows(str(p))
        assert len(parsed) == 2
        assert parsed[1]["nonfinite_grad_tensors"] == 2
        assert math.isnan(parsed[1]["preclip_total_norm"])
        assert parsed[0]["step_applied_inferred"] is True
