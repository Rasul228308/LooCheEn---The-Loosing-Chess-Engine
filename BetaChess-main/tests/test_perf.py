"""T1-T6 observability tests: perf row schema/join keys, InferStats
aggregation, worker summary, lineage hashes, pause-trigger classification.

All additive-only: nothing here touches training behavior.
"""

import json
import os
import tempfile
import unittest

from search.native_search import InferStats
from tools.pause_monitor import check_lineage, check_quality_triggers
from tools.perf_iteration import (
    build_perf_row,
    load_lifecycle_hashes,
    run_id,
    summarize_workers,
)


class InferStatsTests(unittest.TestCase):
    def test_summary_aggregates(self):
        s = InferStats(max_batch_size=512)
        for n in (64, 128, 256, 512):
            s.record(batch_size=n, h2d_ms=0.1, forward_ms=2.0, d2h_ms=0.5)
        out = s.summary()
        self.assertEqual(out["count"], 4)
        self.assertEqual(out["batch_mean"], 240.0)
        self.assertEqual(out["batch_min"], 64.0)
        self.assertEqual(out["batch_max"], 512.0)
        self.assertEqual(out["batch_p50"], 192.0)
        self.assertAlmostEqual(out["batch_fill_vs_configured_max"], 240.0 / 512.0)
        self.assertEqual(out["forward_ms_mean"], 2.0)
        self.assertIn("approximate", out["timing_note"])

    def test_summary_empty(self):
        out = InferStats().summary()
        self.assertEqual(out["count"], 0)
        self.assertIsNone(out.get("batch_mean"))


class WorkerSummaryTests(unittest.TestCase):
    def test_parallel_aggregation(self):
        workers = [
            {"games": 200, "moves": 14000, "positions": 14000, "worker_wall_s": 1000.0,
             "profiler": [{"phase": "network_inference", "seconds": 300.0, "count": 200},
                          {"phase": "inference_count", "seconds": 200.0, "count": 200}],
             "infer": {"count": 200, "batch_mean": 32.0, "forward_ms_mean": 1.5,
                       "h2d_ms_mean": 0.1, "d2h_ms_mean": 0.2}},
            {"games": 200, "moves": 14000, "positions": 14000, "worker_wall_s": 1100.0,
             "profiler": [{"phase": "network_inference", "seconds": 350.0, "count": 200},
                          {"phase": "inference_count", "seconds": 200.0, "count": 200}],
             "infer": {"count": 200, "batch_mean": 48.0, "forward_ms_mean": 2.5,
                       "h2d_ms_mean": 0.1, "d2h_ms_mean": 0.2}},
        ]
        s = summarize_workers(workers)
        self.assertEqual(s["workers"], 2)
        self.assertEqual(s["games"], 400)
        self.assertEqual(s["positions"], 28000)
        self.assertEqual(s["wall_s_max"], 1100.0)  # parallel -> max
        self.assertEqual(s["nn_calls"], 400)
        self.assertAlmostEqual(s["batch_mean_weighted"], 40.0)
        self.assertAlmostEqual(s["forward_ms_mean_weighted"], 2.0)
        self.assertAlmostEqual(s["phase_seconds"]["network_inference"], 650.0)
        self.assertNotIn("inference_count", s["phase_seconds"])

    def test_empty(self):
        s = summarize_workers([])
        self.assertEqual(s["workers"], 0)


class PerfRowTests(unittest.TestCase):
    def test_join_keys_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            lc_path = os.path.join(tmp, "lifecycle.jsonl")
            with open(lc_path, "w") as f:
                f.write(json.dumps({"iteration": 49, "trainer_input_hash": "c" * 40,
                                    "candidate_output_hash": "d" * 40}) + "\n")
            t0 = 1000.0
            row = build_perf_row(
                49,
                {"selfplay_s": 1500.0, "train_s": 600.0, "benchmark_s": 200.0,
                 "shadow_sprt_s": 100.0, "metrics_s": 10.0, "checkpoint_s": 2.0,
                 "idle_s": 5.0},
                {"samples_per_s": 1200.0, "optimizer_steps": 200},
                [{"games": 200, "worker_wall_s": 1500.0, "positions": 14000}],
                {"effective_epochs": 6, "effective_games_budget": 883},
                t0,
                lifecycle_path=lc_path,
            )
            self.assertEqual(row["iteration"], 49)
            self.assertEqual(row["run_id"], run_id())
            self.assertIn("wall_timestamp_s", row)
            self.assertEqual(row["stages"]["selfplay_s"], 1500.0)
            self.assertEqual(row["train"]["samples_per_s"], 1200.0)
            self.assertEqual(row["hashes"]["trainer_input_hash"], "c" * 40)
            self.assertEqual(row["effective"]["effective_epochs"], 6)
            self.assertEqual(row["workers_summary"]["positions"], 14000)

    def test_run_id_stable(self):
        self.assertEqual(run_id(), run_id())
        self.assertTrue(run_id().startswith("run_"))

    def test_lifecycle_hashes_matching_iteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lifecycle.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"iteration": 48, "trainer_input_hash": "a" * 40,
                                    "candidate_output_hash": "b" * 40}) + "\n")
                f.write(json.dumps({"iteration": 49, "trainer_input_hash": "c" * 40,
                                    "candidate_output_hash": "d" * 40}) + "\n")
            hashes = load_lifecycle_hashes(49, path=path)
            self.assertEqual(hashes["trainer_input_hash"], "c" * 40)
            self.assertEqual(hashes["candidate_output_hash"], "d" * 40)
            self.assertEqual(load_lifecycle_hashes(99, path=path), {})


class PauseMonitorTests(unittest.TestCase):
    def _lifecycle(self, iteration=49, loss=1.5, val=2.0, finite=True,
                   input_hash="a" * 40, prev_output="a" * 40):
        rows = [
            {"iteration": iteration - 1, "candidate_output_hash": prev_output,
             "loss_finite": True},
            {"iteration": iteration, "trainer_input_hash": input_hash,
             "final_train_loss": loss, "best_val_loss": val,
             "loss_finite": finite, "selfplay_target_entropy_mean": 1.9},
        ]
        return rows

    def test_lineage_ok(self):
        rows = self._lifecycle()
        self.assertEqual(check_lineage(rows), [])

    def test_lineage_broken_is_hard(self):
        rows = self._lifecycle(input_hash="b" * 40)
        findings = check_lineage(rows)
        self.assertEqual(findings[0]["level"], "hard_failure")
        self.assertEqual(findings[0]["trigger"], "lineage_invariant")

    def test_nonfinite_is_hard(self):
        findings = check_lineage(self._lifecycle(finite=False))
        self.assertEqual(findings[0]["level"], "hard_failure")
        self.assertEqual(findings[0]["trigger"], "loss_finite")

    def test_quality_warnings(self):
        dashboard = [
            {"candidate_checkpoint_hash": "h" * 40, "sub_suite": "policy_distribution",
             "top1_overlap": 0.30, "policy_kl": 1.3, "policy_ce": 3.8, "value_error": 0.2},
        ]
        findings = check_quality_triggers(
            self._lifecycle(), dashboard, [], [],
            sp_floor=0.435, kl_ceiling=1.0, ce_ceiling=3.5, brier_ceiling=1.1,
            gap_ceiling=0.6, entropy_floor=0.5, overlap_ceiling=0.95,
        )
        triggers = {f["trigger"]: f for f in findings}
        self.assertEqual(triggers["sp_top1_reversal"]["level"], "warning")
        self.assertIn("kl_toward_collapse", triggers)
        self.assertIn("ce_toward_collapse", triggers)
        self.assertNotIn("train_val_gap", triggers)  # gap 0.5 < 0.6

    def test_gap_warning(self):
        findings = check_quality_triggers(
            self._lifecycle(loss=1.0, val=2.0), [], [], [],
            sp_floor=0.435, kl_ceiling=1.0, ce_ceiling=3.5, brier_ceiling=1.1,
            gap_ceiling=0.6, entropy_floor=0.5, overlap_ceiling=0.95,
        )
        triggers = {f["trigger"] for f in findings}
        self.assertIn("train_val_gap", triggers)


if __name__ == "__main__":
    unittest.main()
