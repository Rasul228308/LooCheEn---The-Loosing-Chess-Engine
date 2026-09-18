"""Performance-decomposition tests (P4 Phase C; measurement-only tool).

Covers: missing worker telemetry, empty/malformed inputs, one-arm vs two-arm
comparison, explicit UNAVAILABLE subcomponents, per-worker median semantics
(parallel workers must not be summed into wall time), per-iteration rate math,
and that output is written only beneath the requested run root.
"""

import json
import os

from tools.performance_decomposition import (
    NATIVE_TREE_PHASES,
    _median,
    _selfplay_split,
    _worker_telemetry,
    collect_arm,
    collect_comparison,
    write_report,
)


def _write_perf(root, iteration, stages=None, train=None):
    row = {
        "iteration": iteration,
        "stages": stages
        if stages is not None
        else {"selfplay_s": 100.0, "train_s": 50.0, "benchmark_s": 10.0},
        "train": train if train is not None else {"train_loop_s": 45.0, "optimizer_steps": 100},
    }
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, f"perf_iteration_{iteration}.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _write_workers(root, iteration, workers):
    d = os.path.join(root, "datasets", f"iter{iteration}")
    os.makedirs(d, exist_ok=True)
    for i, w in enumerate(workers):
        with open(os.path.join(d, f"_perf_worker_{i}.json"), "w", encoding="utf-8") as f:
            json.dump(w, f)


def _worker(wall=100.0, nn_calls=10, batch_mean=5.0, moves=0, reads=0, nn_seconds=90.0):
    return {
        "cpu": 0,
        "iteration": 236,
        "worker_wall_s": wall,
        "moves": moves,
        "positions": moves,
        "reads_per_game": reads,
        "profiler": [
            {"phase": "network_inference", "seconds": nn_seconds},
            {"phase": "select_leaf", "seconds": 5.0},
            {"phase": "inference_count", "seconds": float(nn_calls)},
        ],
        "infer": {"count": nn_calls, "batch_mean": batch_mean, "forward_ms_mean": 7.0},
    }


class MedianTests:
    def test_median_ignores_none_and_nan(self):
        assert _median([None, float("nan"), 1.0, 3.0]) == 2.0
        assert _median([]) is None
        assert _median([None]) is None
        assert _median([5.0]) == 5.0


class WorkerTelemetryTests:
    def test_per_worker_median_is_not_a_cross_worker_sum(self, tmp_path):
        """4 parallel workers must not be summed into one wall-time figure."""
        root = str(tmp_path / "arm")
        for it in (236, 237):
            _write_perf(root, it)
            _write_workers(root, it, [_worker() for _ in range(4)])
        tel = _worker_telemetry(root, [{"iteration": 236}, {"iteration": 237}])
        per_worker = tel["phase_seconds_per_worker_median"]
        summed = tel["phase_seconds_summed_across_workers_median"]
        assert per_worker["network_inference"] == 90.0
        assert summed["network_inference"] == 360.0
        assert per_worker["network_inference"] != summed["network_inference"]
        assert tel["n_worker_samples"] == 8

    def test_rate_uses_single_iteration_wall_not_multi_iteration_totals(self, tmp_path):
        """Regression: totals over N iterations must not be divided by one wall."""
        root = str(tmp_path / "arm")
        for it in (236, 237):
            _write_perf(root, it)
            _write_workers(root, it, [_worker(nn_calls=10, batch_mean=5.0) for _ in range(4)])
        tel = _worker_telemetry(root, [{"iteration": 236}, {"iteration": 237}])
        # 4 workers x 10 calls x batch_mean 5 = 200 evals over a 100 s wall = 2 evals/s.
        assert tel["nn_evals_per_s"] == 2.0
        # the multi-iteration total is still reported separately
        assert tel["nn_evals_total"] == 400
        assert "per-iteration rate" in tel["rate_definition"]
    def test_reads_and_positions_rates(self, tmp_path):
        root = str(tmp_path / "arm")
        _write_perf(root, 236)
        _write_workers(root, 236, [_worker(moves=80, reads=300) for _ in range(4)])
        tel = _worker_telemetry(root, [{"iteration": 236}])
        # 4 x (300 x 80) = 96,000 reads over a 100 s iteration wall.
        assert tel["mcts_reads_total"] == 96000
        assert tel["mcts_reads_per_s"] == 960.0
        assert tel["positions_per_s"] == 3.2

    def test_malformed_worker_fields_are_skipped(self, tmp_path):
        root = str(tmp_path / "arm")
        _write_perf(root, 236)
        bad = {
            "worker_wall_s": "not-a-number",
            "moves": None,
            "reads_per_game": "x",
            "profiler": [{"phase": "select_leaf"}, {"seconds": 1.0}, "junk"],
            "infer": {"count": "many"},
        }
        _write_workers(root, 236, [bad, _worker()])
        tel = _worker_telemetry(root, [{"iteration": 236}])
        assert tel["n_worker_samples"] == 2
        # the malformed phase row is skipped (never zero-filled into the median)
        assert tel["phase_seconds_per_worker_median"]["select_leaf"] == 5.0
        # only the one well-formed worker contributes inference work
        assert tel["nn_evals_per_s"] == 0.5

    def test_no_worker_files_yields_zero_samples(self, tmp_path):
        root = str(tmp_path / "arm")
        _write_perf(root, 236)
        tel = _worker_telemetry(root, [{"iteration": 236}])
        assert tel["n_worker_samples"] == 0
        assert tel["phase_seconds_per_worker_median"] == {}
        assert tel["nn_evals_per_s"] is None
        assert tel["mcts_reads_per_s"] is None


class SelfplaySplitTests:
    def test_split_separates_native_tree_from_nn_callback(self, tmp_path):
        root = str(tmp_path / "arm")
        _write_perf(root, 236)
        _write_workers(root, 236, [_worker()])
        tel = _worker_telemetry(root, [{"iteration": 236}])
        split = _selfplay_split(tel, 100.0)
        assert split["native_tree_traversal_s_per_worker_median"] == 5.0
        assert split["nn_callback_s_per_worker_median"] == 90.0
        assert split["phase_sum_s_per_worker_median"] == 95.0
        assert split["phase_accounted_fraction"] == 0.95
        assert split["selfplay_wall_s_median"] == 100.0

    def test_native_phases_are_all_non_nn(self):
        assert "network_inference" not in NATIVE_TREE_PHASES
        assert "select_leaf" in NATIVE_TREE_PHASES


class CollectArmTests:
    def test_one_arm_without_workers(self, tmp_path):
        root = str(tmp_path / "control_all_positions")
        _write_perf(root, 236)
        rep = collect_arm(root)
        assert rep["arm"] == "control_all_positions"
        assert rep["n_iterations"] == 1
        assert rep["iteration_range"] == [236, 236]
        assert rep["stage_ranking_pct_of_total"][0]["stage"] == "selfplay_s"
        assert rep["selfplay_wall_s_median"] == 100.0
        assert (rep["worker_telemetry"] or {}).get("n_worker_samples") == 0
        # an unmeasured dimension must stay explicitly unavailable
        assert rep["unavailability"]["gpu_utilization"]["status"] == "UNAVAILABLE"
        assert rep["unavailability"]["tt_hit_miss_rate"]["reason"]
        assert (
            rep["unavailability"]["python_to_native_callback_wait"]["status"]
            == "UNAVAILABLE"
        )

    def test_empty_and_malformed_perf_rows(self, tmp_path):
        root = str(tmp_path / "arm")
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "perf_iteration_9.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n")
            f.write("not json\n")
            f.write("[1,2,3]\n")
            f.write(json.dumps({"stages": {"selfplay_s": 5.0}}) + "\n")  # no iteration
            f.write(json.dumps({"iteration": 9, "stages": {"selfplay_s": 5.0}}) + "\n")
        rep = collect_arm(root)
        assert rep["n_iterations"] == 1
        assert rep["selfplay_wall_s_median"] == 5.0

    def test_arm_with_no_readable_rows_reports_error(self, tmp_path):
        root = str(tmp_path / "arm")
        os.makedirs(root, exist_ok=True)
        rep = collect_arm(root)
        assert rep["error"]
        assert rep["n_iterations"] == 0
        assert rep["unavailability"]["gpu_utilization"]["status"] == "UNAVAILABLE"
class ComparisonTests:
    def test_comparison_unavailable_for_one_arm(self, tmp_path):
        root = str(tmp_path / "control_all_positions")
        _write_perf(root, 236)
        cmp = collect_comparison([collect_arm(root)])
        assert cmp["status"] == "UNAVAILABLE"
        assert "both arm roots" in cmp["reason"]

    def test_comparison_deltas_for_two_arms(self, tmp_path):
        control = str(tmp_path / "control_all_positions")
        sample40 = str(tmp_path / "sample40_evenly_spaced")
        _write_perf(control, 236, stages={"selfplay_s": 200.0, "train_s": 100.0})
        _write_perf(sample40, 236, stages={"selfplay_s": 260.0, "train_s": 90.0})
        cmp = collect_comparison([collect_arm(control), collect_arm(sample40)])
        assert cmp["status"] == "AVAILABLE"
        d = cmp["stage_median_seconds_delta_sample40_minus_control"]
        assert d["selfplay_s"] == 60.0
        assert d["train_s"] == -10.0
        assert "not a strength" in cmp["note"]


class WriteReportTests:
    def _reports(self, tmp_path):
        control = str(tmp_path / "control_all_positions")
        sample40 = str(tmp_path / "sample40_evenly_spaced")
        for root in (control, sample40):
            _write_perf(root, 236)
            _write_workers(root, 236, [_worker(moves=80, reads=300)])
        return [collect_arm(control), collect_arm(sample40)]

    def test_writes_only_beneath_run_root(self, tmp_path):
        run_root = tmp_path / "run"
        reports = self._reports(tmp_path)  # arm fixtures are inputs, not tool output
        before = set(tmp_path.rglob("*"))
        files = write_report(str(run_root), reports)
        root = os.path.abspath(str(run_root))
        assert files
        for f in files:
            assert os.path.abspath(f).startswith(root + os.sep)
            assert os.path.exists(f)
        after = set(tmp_path.rglob("*")) - before
        assert after
        for p in after:
            p_abs = os.path.abspath(str(p))
            assert p_abs == root or p_abs.startswith(root + os.sep)

    def test_report_sections_and_metadata(self, tmp_path):
        run_root = tmp_path / "run"
        write_report(str(run_root), self._reports(tmp_path))
        md = (run_root / "reports" / "performance_decomposition.md").read_text(encoding="utf-8")
        assert "measurement only" in md
        assert "Stage ranking" in md
        assert "Self-play split" in md
        assert "Unavailable / partial measurements" in md
        assert "Arm comparison (performance only)" in md
        assert "sample40 minus all-positions control" in md
        payload = json.loads(
            (run_root / "tables" / "performance_decomposition.json").read_text(encoding="utf-8")
        )
        assert set(payload) == {"arms", "comparison"}
        csv_text = (run_root / "tables" / "performance_decomposition.csv").read_text(
            encoding="utf-8"
        )
        assert csv_text.splitlines()[0] == "arm,stage,median_seconds,pct_of_total"

    def test_write_report_handles_error_arm(self, tmp_path):
        empty = str(tmp_path / "control_all_positions")
        os.makedirs(empty, exist_ok=True)
        run_root = tmp_path / "run"
        files = write_report(str(run_root), [collect_arm(empty)])
        assert files
        md = (run_root / "reports" / "performance_decomposition.md").read_text(encoding="utf-8")
        assert "NOT AVAILABLE" in md
