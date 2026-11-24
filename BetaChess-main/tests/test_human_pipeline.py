"""Tests for the human-pool memmap path, D6 sampler, guard, probe and config.

No training. Synthetic shard directories are built under tmp_path.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.data_loader import BlockShuffleSampler, UniformPassSampler  # noqa: E402
from beta_chess.human_run_config import HumanRunConfig, get_human_run  # noqa: E402
from beta_chess.human_shards import (  # noqa: E402
    open_pool,
    open_pool_dataset,
)
from beta_chess.memory_guard import (  # noqa: E402
    MemoryGuardError,
    estimate_pool_peak_gb,
    pool_byte_sums,
    preflight_pool_check,
)
from beta_chess.trainer import (  # noqa: E402
    ProbeTracker,
    build_probe_indices,
    summarize_grad_norms,
)


def _write_shard(path: Path, rows: int, *, value_offset: float = 0.0) -> Path:
    path.mkdir(parents=True)
    states = np.zeros((rows, 16, 8, 8), dtype=np.uint8)
    legal_ptr = np.arange(rows + 1, dtype=np.int64) * 2
    np.save(path / "states.npy", states)
    np.save(path / "legal_indices.npy", np.zeros(rows * 2, dtype=np.int64))
    np.save(path / "legal_row_ptr.npy", legal_ptr)
    np.save(path / "moves.npy", np.zeros(rows, dtype=np.int64))
    np.save(path / "values.npy", np.arange(rows, dtype=np.float32) + value_offset)
    np.save(path / "policy_weights.npy", np.ones(rows, dtype=np.float32))
    np.save(path / "value_weights.npy", np.ones(rows, dtype=np.float32))
    np.save(path / "sources.npy", np.ones(rows, dtype=np.int8))
    (path / "manifest.json").write_text(json.dumps({"rows": rows, "capacity": rows, "seen": rows, "illegal": 0}))
    (path / "_COMPLETE.json").write_text(json.dumps({"rows": rows, "all_zero_rows": 0}))
    return path


def test_human_run_config_defaults_match_approved_plan():
    hr = HumanRunConfig()
    assert hr.train_fraction == 1.0
    assert hr.no_validation is True
    assert hr.save_last is True
    assert hr.passes == 2
    assert hr.pool_shard_dirs == ()
    assert hr.preflight_state_mode == "memmap"
    assert hr.preflight_loader_copies == 1
    assert hr.preflight_mem_fraction == 0.80
    assert hr.probe_rows == 20_000
    assert hr.probe_every_steps == 5_000
    assert hr.probe_abort_after_step == 5_000
    assert hr.probe_abort_consecutive == 2


def test_get_human_run_picks_overrides_and_keeps_defaults():
    class _Hr:
        train_fraction = 0.75
        pool_shard_dirs = ["a", "b"]
        probe_rows = 123

    class _Cfg:
        human_run = _Hr()

    hr = get_human_run(_Cfg())
    assert hr.train_fraction == 0.75
    assert hr.pool_shard_dirs == ("a", "b")
    assert hr.probe_rows == 123
    assert hr.passes == 2
    assert hr.no_validation is True


def test_get_human_run_picks_continuation_fields():
    class _Hr:
        init_optimizer_sidecar = "/models/base.pth.tar.resume.pt"
        min_steps_per_s = 8.0
        min_steps_per_s_start = 6_000
        min_steps_per_s_end = 10_000
        warmup_steps = 0

    class _Cfg:
        human_run = _Hr()

    hr = get_human_run(_Cfg())
    assert hr.init_optimizer_sidecar == "/models/base.pth.tar.resume.pt"
    assert hr.min_steps_per_s == 8.0
    assert hr.min_steps_per_s_start == 6_000
    assert hr.min_steps_per_s_end == 10_000
    assert hr.warmup_steps == 0


def test_uniform_pass_sampler_covers_all_rows_without_replacement():
    sampler = UniformPassSampler(17, base_seed=235)
    first = list(sampler)
    second = list(sampler)
    assert sorted(first) == list(range(17))
    assert sorted(second) == list(range(17))
    assert first == np.random.default_rng(235).permutation(17).tolist()
    assert second == np.random.default_rng(236).permutation(17).tolist()
    assert first != second
    assert len(first) == len(set(first)) == 17


def test_block_shuffle_sampler_covers_each_row_once_and_is_deterministic():
    spans = [(0, 1300), (1300, 2000), (2000, 2900), (2900, 2910)]
    sampler = BlockShuffleSampler(spans, base_seed=235, buffer_chunks=2)
    first = list(sampler)
    second = list(sampler)
    assert sorted(first) == list(range(2910))
    assert sorted(second) == list(range(2910))
    assert len(first) == len(set(first)) == 2910
    assert first != second
    replay = list(BlockShuffleSampler(spans, base_seed=235, buffer_chunks=2))
    assert replay == first


def test_chunk_spans_stop_at_each_shard_boundary(tmp_path):
    _write_shard(tmp_path / "a", 700)
    _write_shard(tmp_path / "b", 300)
    pool = open_pool_dataset([tmp_path / "a", tmp_path / "b"])
    assert pool.chunk_spans(512) == [(0, 512), (512, 700), (700, 1000)]
    assert sum(b - a for a, b in pool.chunk_spans(512)) == len(pool)


def test_boarddata_chunk_cache_matches_direct_rows(tmp_path):
    from beta_chess.data_loader import BoardData

    _write_shard(tmp_path / "s", 700)
    cached = BoardData.from_columns(open_pool(tmp_path / "s", memmap_arrays=True))
    direct = BoardData.from_columns(open_pool(tmp_path / "s", memmap_arrays=False))
    for idx in (0, 511, 512, 699):
        got, want = cached[idx], direct[idx]
        assert got[0].equal(want[0])
        assert got[4].item() == want[4].item()
        assert got[12].equal(want[12])
        assert got[13].tolist() == want[13].tolist()
    assert len(cached._chunk_cache) == 2


def test_summarize_grad_norms_uses_finite_only_and_counts_nonfinite():
    out = summarize_grad_norms([1.0, float("inf"), 3.0, float("nan")])
    assert out["mean"] == 2.0
    assert out["max"] == 3.0
    assert out["nonfinite"] == 2


def test_probe_tracker_aborts_only_two_rises_after_step_5000():
    tracker = ProbeTracker(1.0, abort_after_step=5_000, consecutive=2)
    assert tracker.observe(5_000, 2.0) is False
    assert tracker.observe(10_000, 2.0) is False
    assert tracker.observe(15_000, 2.0) is True
    tracker = ProbeTracker(1.0)
    assert tracker.observe(10_000, 2.0) is False
    assert tracker.observe(15_000, 0.5) is False
    assert tracker.observe(20_000, 2.0) is False


def test_build_probe_indices_selects_seeded_decision_rows(tmp_path):
    shard = _write_shard(tmp_path / "v1", 5)
    np.save(shard / "legal_row_ptr.npy", np.array([0, 1, 2, 4, 6, 8], dtype=np.int64))
    first = build_probe_indices(shard, rows=2, seed=235)
    second = build_probe_indices(shard, rows=2, seed=235)
    assert first == second
    assert len(first) == 2
    assert set(first).issubset({2, 3, 4})


def test_open_pool_memmaps_legal_csr_and_metadata(tmp_path):
    shard = _write_shard(tmp_path / "s1", 6)
    cd = open_pool(shard, memmap_arrays=True)
    assert isinstance(cd.states, np.memmap)
    assert isinstance(cd.legal_indices, np.memmap)
    assert isinstance(cd.legal_row_ptr, np.memmap)
    assert isinstance(cd.values, np.memmap)


def test_multi_dir_dataset_holds_paths_only_and_indexes_both(tmp_path):
    first = _write_shard(tmp_path / "s1", 3, value_offset=10.0)
    second = _write_shard(tmp_path / "s2", 2, value_offset=100.0)
    ds = open_pool_dataset([first, second])
    assert len(ds) == 5
    assert ds.shard_rows == (3, 2)
    assert ds._cache is None
    assert len(pickle.dumps(ds)) < 10_000, "dataset pickles the corpus instead of paths"
    item = ds[4]
    assert float(item[4]) == pytest.approx(101.0)
    assert item[0].shape == (16, 8, 8)
    assert ds.source_histogram() == {1: 5}


def test_dataset_can_limit_rows_across_dirs(tmp_path):
    first = _write_shard(tmp_path / "s1", 3)
    second = _write_shard(tmp_path / "s2", 4)
    ds = open_pool_dataset([first, second], max_rows=5)
    assert len(ds) == 5
    assert ds.shard_rows == (3, 2)


def test_top_mover_mask_multiplier_applied_at_load(tmp_path):
    shard = _write_shard(tmp_path / "s1", 4)
    (shard / "top_mover_mask.u8").write_bytes(bytes([0, 1, 0, 1]))
    ds = open_pool_dataset([shard], top_mover_multiplier=2.0)
    weights = ds._ensure_cache().policy_weights
    assert weights.tolist() == [1.0, 2.0, 1.0, 2.0]
    plain = open_pool_dataset([shard], top_mover_multiplier=1.0)
    assert plain._ensure_cache().policy_weights.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_eval_only_shard_dir_rejected_by_training_pool(tmp_path):
    shard = _write_shard(tmp_path / "s1", 2)
    (shard / "EVAL_ONLY.json").write_text(json.dumps({"eval_only": True}))
    with pytest.raises(RuntimeError, match="eval-only"):
        open_pool_dataset([shard])
    assert len(open_pool_dataset([shard], allow_eval_only=True)) == 2


def test_pool_guard_uses_manifest_bytes_and_loader_copies(tmp_path):
    shard = _write_shard(tmp_path / "s1", 6)
    sums = pool_byte_sums([shard])
    assert sums["rows"] == 6
    assert sums["states_bytes"] == (shard / "states.npy").stat().st_size
    assert sums["legal_bytes"] == (
        (shard / "legal_indices.npy").stat().st_size
        + (shard / "legal_row_ptr.npy").stat().st_size
    )

    one = estimate_pool_peak_gb([shard], loader_copies=1, state_mode="shm")
    two = estimate_pool_peak_gb([shard], loader_copies=2, state_mode="shm")
    memmap = estimate_pool_peak_gb([shard], loader_copies=1, state_mode="memmap")
    assert two["peak_gb"] - one["peak_gb"] == pytest.approx(one["states_bytes"] / 1e9)
    assert one["peak_gb"] - memmap["peak_gb"] == pytest.approx(one["states_bytes"] / 1e9)
    assert one["hard_floor_gb"] > one["resident_gb"]


def test_pool_guard_hard_floor_refuses_low_memavailable(tmp_path, monkeypatch):
    shard = _write_shard(tmp_path / "s1", 6)
    monkeypatch.setattr("beta_chess.memory_guard.meminfo_available_gb", lambda: 0.5)
    with pytest.raises(MemoryGuardError, match="hard floor"):
        preflight_pool_check([shard], fraction=0.80, hard_floor_gb=2.0)
