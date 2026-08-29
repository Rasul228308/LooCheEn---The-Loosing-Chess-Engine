"""Tests for the adaptive resource planner (resources.py).

plan_resources is a pure function of (hardware, config, calibration), so the
formulas are tested with synthetic HardwareProfiles — no hardware needed.
"""

import unittest

from config import Config
from resources import CalibrationResult, HardwareProfile, plan_resources

# i5-7500-class desktop: 4C/4T, 32GB RAM, RTX 2070 8GB, CUDA
CUDA_4C = HardwareProfile(
    cpu_cores=4,
    cpu_threads=4,
    ram_total_mb=32768,
    ram_available_mb=20000,
    gpu_name="RTX 2070",
    gpu_vram_mb=8192,
    gpu_free_mb=7000,
    device="cuda",
)

# Big server: 16C/32T, 128GB RAM, 24GB GPU
CUDA_BIG = HardwareProfile(
    cpu_cores=16,
    cpu_threads=32,
    ram_total_mb=131072,
    ram_available_mb=100000,
    gpu_name="RTX 3090",
    gpu_vram_mb=24576,
    gpu_free_mb=23000,
    device="cuda",
)

CPU_ONLY = HardwareProfile(
    cpu_cores=8,
    cpu_threads=8,
    ram_total_mb=16384,
    ram_available_mb=8000,
    gpu_name="",
    gpu_vram_mb=0,
    gpu_free_mb=0,
    device="cpu",
)

CALIB = CalibrationResult(
    reads_per_sec=3000.0,
    games_per_sec=0.5,
    moves_per_game=30.0,
    reads_per_nn_call=2.0,
    batch_sizes_ms={64: 5.0, 128: 9.0, 256: 16.0, 512: 30.0},
    bytes_per_sample=2 * 1024 * 1024,  # 2MB/sample
    model_params=2_500_000,
    reads_used=50,
    games_used=24,
)


def _cfg(resource_mode="auto"):
    cfg = Config()
    cfg.general.resource_mode = resource_mode
    return cfg


class TestPlanFormulas(unittest.TestCase):
    def test_cuda_workers_one_thread_each(self):
        # 4C/4T + CUDA: 4 workers x 1 thread (no oversubscription)
        p = plan_resources(CUDA_4C, _cfg())
        self.assertEqual(p.num_processes, 4)
        self.assertEqual(p.threads_per_worker, 1)
        self.assertEqual(p.training_threads, 4)

    def test_big_machine_caps_workers_at_8(self):
        p = plan_resources(CUDA_BIG, _cfg())
        self.assertEqual(p.num_processes, 8)
        self.assertEqual(p.threads_per_worker, 1)

    def test_cpu_only_two_threads_per_worker(self):
        p = plan_resources(CPU_ONLY, _cfg())
        self.assertEqual(p.threads_per_worker, 2)
        self.assertEqual(p.num_processes, 4)  # 8T / 2 = 4 workers
        self.assertEqual(p.training_threads, 8)

    def test_batch_size_vram_calibrated(self):
        # 0.60 * 7GB / 2MB = ~2150 -> clamp 512
        p = plan_resources(CUDA_4C, _cfg(), calib=CALIB)
        self.assertEqual(p.inference_batch_size, 512)
        # bigger GPU, same model -> still capped at 512
        p_big = plan_resources(CUDA_BIG, _cfg(), calib=CALIB)
        self.assertEqual(p_big.inference_batch_size, 512)

    def test_batch_size_static_heuristic(self):
        # no calibration: 128 per 2GB VRAM
        p = plan_resources(CUDA_4C, _cfg(), calib=None)
        self.assertEqual(p.inference_batch_size, 512)  # 8GB // 2GB = 4 -> 4*128
        p_small = plan_resources(
            HardwareProfile(4, 4, 32768, 20000, "GTX 1050", 2048, 1500, "cuda"), _cfg(), calib=None
        )
        self.assertEqual(p_small.inference_batch_size, 128)

    def test_tt_capacity_ram_driven(self):
        # 0.15 * 32GB / 64B / 4 workers ~= 20M entries -> clamped to 2M cap
        p = plan_resources(CUDA_4C, _cfg(), calib=None)
        self.assertEqual(p.tt_capacity, 2_000_000)

    def test_tt_capacity_explicit_wins(self):
        cfg = _cfg()
        cfg.mcts.tt_capacity = 555_000
        p = plan_resources(CUDA_4C, cfg, calib=None)
        self.assertEqual(p.tt_capacity, 555_000)

    def test_dataset_caps_ram_driven(self):
        p = plan_resources(CUDA_4C, _cfg(), calib=None)
        # 0.45 * 32GB / 80KB = ~184k positions
        self.assertGreaterEqual(p.max_train_positions, 100_000)
        self.assertLessEqual(p.max_train_positions, 500_000)
        self.assertEqual(p.max_external_positions, int(p.max_train_positions * 1.25))
        self.assertEqual(p.max_replay_positions, int(p.max_train_positions * 0.25))

    def test_dataloader_workers_default_zero(self):
        # in-memory tensor dataset: measured 9.2ms/batch at nw=0 vs object-array
        # 42.7; workers add per-worker dataset pickling with no gain.
        p = plan_resources(CUDA_4C, _cfg(), calib=None)
        self.assertEqual(p.dataloader_max_workers, 0)

    def test_game_budget_from_calibration(self):
        cfg = _cfg()
        cfg.mcts.num_games = 300
        cfg.mcts.num_reads_start = 200
        cfg.mcts.num_reads_max = 350
        cfg.mcts.time_budget_minutes = 20.0
        p = plan_resources(CUDA_4C, cfg, calib=CALIB)
        # budget >= settings floor, capped at 4x
        self.assertGreaterEqual(p.num_games_budget, 300)
        self.assertLessEqual(p.num_games_budget, 1200)
        self.assertIsNotNone(p.reads_max)
        self.assertGreaterEqual(p.reads_max, 200)
        self.assertLessEqual(p.reads_max, 350)

    def test_manual_mode_keeps_settings(self):
        cfg = _cfg(resource_mode="manual")
        cfg.mcts.inference_batch_size = 64
        p = plan_resources(CUDA_4C, cfg, calib=CALIB)
        # plan still computes values but callers only use them in auto mode;
        # overrides list is empty in manual mode
        self.assertEqual(p.overrides, [])

    def test_train_batch_scaling(self):
        # VRAM allows ~4140 samples, capped at 4x configured batch (1024):
        # physical 512, accum 2
        cfg = _cfg()
        cfg.training.batch_size = 256
        cfg.training.gradient_accumulation_steps = 1
        p = plan_resources(CUDA_4C, cfg, calib=CALIB)
        self.assertEqual(p.train_batch_size, 512)
        self.assertEqual(p.gradient_accumulation_steps, 2)
        self.assertEqual(p.train_batch_size * p.gradient_accumulation_steps, 1024)

    def test_train_batch_effective_capped_at_4x(self):
        # tiny configured batch: effective never exceeds 4x it (128 here)
        cfg = _cfg()
        cfg.training.batch_size = 32
        cfg.training.gradient_accumulation_steps = 1
        p = plan_resources(CUDA_4C, cfg, calib=CALIB)
        self.assertEqual(p.train_batch_size, 128)
        self.assertEqual(p.gradient_accumulation_steps, 1)
        self.assertEqual(p.train_batch_size * p.gradient_accumulation_steps, 128)

    def test_no_calibration_no_budget_knobs(self):
        p = plan_resources(CUDA_4C, _cfg(), calib=None)
        self.assertIsNone(p.num_games_budget)
        self.assertIsNone(p.reads_max)
        self.assertIsNone(p.train_batch_size)


class PreflightChecksTests(unittest.TestCase):
    def test_recipe_spec_all_pass(self):
        from resources import preflight_checks

        resolved = {
            "effective_games_budget": 650,
            "effective_epochs": 24,
            "effective_train_positions": 188380,
            "effective_batch_size": 512,
            "effective_grad_accum": 2,
            "effective_selfplay_reads": 300,
            "promotion_mode": "shadow",
            "benchmark_enabled": False,
        }
        checks = preflight_checks(resolved)
        self.assertEqual(len(checks), 8)
        self.assertTrue(all(c["ok"] for c in checks), checks)

    def test_update_ratio_spec_epochs_parameterized(self):
        from resources import preflight_checks

        # The 6-epoch update-ratio experiment asserts epochs == 6.
        resolved = {
            "effective_games_budget": 700,
            "effective_epochs": 6,
            "effective_train_positions": 188380,
            "effective_batch_size": 512,
            "effective_grad_accum": 2,
            "effective_selfplay_reads": 300,
            "promotion_mode": "shadow",
            "benchmark_enabled": False,
        }
        ok = preflight_checks(resolved, expected_epochs=6)
        self.assertTrue(all(c["ok"] for c in ok), ok)
        bad = preflight_checks(resolved, expected_epochs=24)
        failed = {c["key"] for c in bad if not c["ok"]}
        self.assertIn("effective_epochs", failed)

    def test_recipe_spec_fails_on_fallback_plan(self):
        from resources import preflight_checks

        # The calibrator falling back (no budget, settings batch/accum):
        # the preflight must catch it BEFORE the run.
        resolved = {
            "effective_games_budget": None,
            "effective_epochs": 24,
            "effective_train_positions": 188380,
            "effective_batch_size": 256,
            "effective_grad_accum": 1,
            "effective_selfplay_reads": 350,
            "promotion_mode": "shadow",
            "benchmark_enabled": False,
        }
        checks = preflight_checks(resolved)
        failed = {c["key"] for c in checks if not c["ok"]}
        self.assertIn("effective_games_budget", failed)
        self.assertIn("effective_batch_size", failed)
        self.assertIn("effective_grad_accum", failed)
        self.assertTrue(any(not c["ok"] for c in checks))

    def test_micro_regime_budget_fails(self):
        from resources import preflight_checks

        # The 40-game micro-regime (or any budget below the floor) must FAIL.
        resolved = {
            "effective_games_budget": 40,
            "effective_epochs": 24,
            "effective_train_positions": 188380,
            "effective_batch_size": 512,
            "effective_grad_accum": 2,
            "effective_selfplay_reads": 300,
            "promotion_mode": "shadow",
            "benchmark_enabled": False,
        }
        checks = preflight_checks(resolved)
        failed = {c["key"] for c in checks if not c["ok"]}
        self.assertIn("effective_games_budget", failed)

    def test_train_positions_tolerance(self):
        from resources import preflight_checks

        base = {
            "effective_games_budget": 787,
            "effective_epochs": 24,
            "effective_batch_size": 512,
            "effective_grad_accum": 2,
            "effective_selfplay_reads": 300,
            "promotion_mode": "shadow",
            "benchmark_enabled": False,
        }
        ok = preflight_checks({**base, "effective_train_positions": 197799})
        self.assertTrue(all(c["ok"] for c in ok))
        bad = preflight_checks({**base, "effective_train_positions": 150000})
        failed = {c["key"] for c in bad if not c["ok"]}
        self.assertIn("effective_train_positions", failed)


if __name__ == "__main__":
    unittest.main()
