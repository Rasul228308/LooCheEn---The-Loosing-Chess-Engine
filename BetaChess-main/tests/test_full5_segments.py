"""Tests for the full5-lite segmented pool, supervision and resume parity.

No GPU: the training-parity test runs on CPU with a tiny network.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.data_loader import BlockShuffleSampler  # noqa: E402
from beta_chess.human_run_config import HumanRunConfig  # noqa: E402
from beta_chess.mixed_pool import (  # noqa: E402
    build_replay_index,
    open_replay_mixture,
    plan_segment_spans,
)
from beta_chess.segmented_run import supervise_segments  # noqa: E402


def _write_shard(path: Path, rows: int) -> Path:
    path.mkdir(parents=True)
    states = np.zeros((rows, 16, 8, 8), dtype=np.uint8)
    np.save(path / "states.npy", states)
    np.save(path / "legal_indices.npy", np.tile(np.array([0, 1], dtype=np.int64), rows))
    np.save(path / "legal_row_ptr.npy", np.arange(rows + 1, dtype=np.int64) * 2)
    np.save(path / "moves.npy", np.zeros(rows, dtype=np.int64))
    np.save(path / "values.npy", np.zeros(rows, dtype=np.float32))
    np.save(path / "policy_weights.npy", np.ones(rows, dtype=np.float32))
    np.save(path / "value_weights.npy", np.ones(rows, dtype=np.float32))
    np.save(path / "sources.npy", np.ones(rows, dtype=np.int8))
    (path / "manifest.json").write_text(
        json.dumps({"rows": rows, "capacity": rows, "seen": rows, "illegal": 0})
    )
    (path / "_COMPLETE.json").write_text(
        json.dumps({"rows": rows, "all_zero_rows": 0})
    )
    return path


def test_segment_plan_uses_each_chunk_once():
    n_rows = 25_330 * 512 + 383
    plan = plan_segment_spans(
        n_rows, chunk_rows=512, segments=10, chunks_per_segment=2_500, seed=235
    )
    chunks = [span for segment in plan for span in segment]
    assert len(plan) == 10
    assert all(len(segment) == 2_500 for segment in plan)
    assert len(set(chunks)) == 25_000
    assert len(chunks) == 25_000
    starts = sorted(span[0] for span in chunks)
    assert starts == sorted({span[0] for span in chunks})
    covered = sum(hi - lo for lo, hi in chunks)
    assert covered == 25_000 * 512
    assert max(hi for _, hi in chunks) <= 25_330 * 512


def test_stratified_segment_plan_keeps_oracle_share_even():
    plan = plan_segment_spans(
        7_680_000, chunk_rows=512, segments=6, chunks_per_segment=2_500,
        seed=235, top_rows=768_000,
    )
    assert len(plan) == 6
    chunks = [span for segment in plan for span in segment]
    assert len(chunks) == len(set(chunks)) == 15_000
    for segment in plan:
        assert len(segment) == 2_500
        top = sum(1 for lo, hi in segment if hi <= 768_000)
        rest = sum(1 for lo, hi in segment if lo >= 768_000)
        assert (top, rest) == (250, 2_250)


def test_mixed_source_batch_sampler_oracle_every_batch():
    from beta_chess.data_loader import MixedSourceBatchSampler

    n_chunks = 100
    spans = [(c * 512, (c + 1) * 512) for c in range(n_chunks)]
    n_top = 10 * 512  # 10%
    sampler = MixedSourceBatchSampler(
        spans, n_top=n_top, batch_size=256, base_seed=235)
    batches = list(sampler)
    assert len(batches) == 200
    counts = [sum(1 for i in b if i < n_top) for b in batches]
    assert set(counts) == {25, 26}, sorted(set(counts))
    assert abs(sum(counts) / len(counts) - 25.6) < 1e-9
    flat = [i for b in batches for i in b]
    assert len(flat) == len(set(flat)) == n_chunks * 512
    assert sorted(flat) == list(range(n_chunks * 512))
    # Deterministic for a fresh sampler with the same seed/pass.
    again = list(MixedSourceBatchSampler(
        spans, n_top=n_top, batch_size=256, base_seed=235))
    assert again == batches


def test_replay_mixture_maps_seeded_subset(tmp_path):
    top = _write_shard(tmp_path / "top", 1_024)
    replay_a = _write_shard(tmp_path / "ra", 700)
    replay_b = _write_shard(tmp_path / "rb", 300)
    idx = build_replay_index([str(replay_a), str(replay_b)], rows=200, seed=235)
    again = build_replay_index([str(replay_a), str(replay_b)], rows=200, seed=235)
    assert np.array_equal(idx, again)
    assert idx.size == 200 and np.all(np.diff(idx) > 0)

    ds = open_replay_mixture(
        [str(top)], [str(replay_a), str(replay_b)], replay_index=idx
    )
    assert len(ds) == 1_224
    assert ds.n_top == 1_024
    assert ds.replay_rows == 200
    assert len(ds.chunk_spans(512)) == 2
    for i in (0, 1_023, 1_024, 1_223):
        item = ds[i]
        assert item[0].shape == (16, 8, 8)
    assert ds.source_histogram() == {1: 1_224}


def test_segments_cover_their_rows_exactly_once(tmp_path):
    _write_shard(tmp_path / "top", 1_024)
    _write_shard(tmp_path / "replay", 1_024)
    ds = open_replay_mixture(
        [str(tmp_path / "top")],
        [str(tmp_path / "replay")],
        replay_index=np.arange(512, dtype=np.int64),
    )
    spans = ds.chunk_spans(512)
    plan = plan_segment_spans(
        len(ds), chunk_rows=512, segments=2, chunks_per_segment=1, seed=235
    )
    assert plan[0][0] in spans and plan[1][0] in spans
    seen = []
    for segment_index, segment in enumerate(plan):
        sampler = BlockShuffleSampler(segment, base_seed=235 + segment_index)
        rows = list(sampler)
        assert len(rows) == len(segment) * 512
        assert len(set(rows)) == len(rows)
        seen.extend(rows)
    assert len(seen) == len(set(seen))
    assert sorted(seen) == sorted(
        i for segment in plan for lo, hi in segment for i in range(lo, hi)
    )


def test_supervisor_resumes_from_last_boundary_after_kill(tmp_path):
    boundary = {}
    calls = {"n": 0}

    def run_segment(k: int) -> int:
        calls["n"] += 1
        if k == 1 and calls["n"] == 2:
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                stdout=subprocess.DEVNULL,
            )
            time.sleep(0.2)
            proc.kill()
            rc = proc.wait()
            assert rc < 0
            return rc
        boundary[k] = f"seg{k}"
        return 0

    status, resumes = supervise_segments(
        [0, 1, 2],
        run_segment=run_segment,
        is_complete=lambda k: k in boundary,
        pause_path=tmp_path / "PAUSE",
        max_resumes=2,
    )
    assert status == "COMPLETE"
    assert resumes == 1
    assert boundary == {0: "seg0", 1: "seg1", 2: "seg2"}
    assert calls["n"] == 4


def test_supervisor_honours_pause_and_fatal_codes(tmp_path):
    pause = tmp_path / "PAUSE"
    pause.write_text("pause\n")
    status, resumes = supervise_segments(
        [0],
        run_segment=lambda k: 0,
        is_complete=lambda k: False,
        pause_path=pause,
    )
    assert (status, resumes) == ("PAUSED", 0)

    status, resumes = supervise_segments(
        [0],
        run_segment=lambda k: 10,
        is_complete=lambda k: False,
        pause_path=None,
    )
    assert (status, resumes) == ("FAILED", 0)


def _tiny_config(tmp_path, *, spans, offset, prefix):
    from config import load_config

    cfg = copy.deepcopy(load_config())  # never mutate the cached global config
    cfg.training.num_residual_blocks = 1
    cfg.training.conv_channels = 16
    cfg.training.se_channels = 4
    cfg.training.policy_channels = 8
    cfg.training.value_fc_size = 16
    cfg.training.moves_left_fc_size = 16
    cfg.training.num_epochs = 1
    cfg.training.batch_size = 512
    cfg.training.learning_rate = 3e-4
    cfg.training.max_train_positions_auto = False
    cfg.training.max_train_positions = 4_000
    cfg.runtime.max_train_positions = 4_000
    cfg.runtime.force_num_workers = 0
    cfg.human_run = HumanRunConfig(
        num_workers=0,
        passes=1,
        max_steps=2,
        no_validation=True,
        save_last=True,
        train_fraction=1.0,
        checkpoint_every_n_steps=0,
        probe_every_steps=0,
        warmup_steps=0,
        checkpoint_prefix=prefix,
        shuffle_seed=235,
        segment_chunk_spans=tuple(tuple(s) for s in spans),
        global_step_offset=offset,
        rng_seed=235 + offset,
        lr_decay_start_step=1,
        lr_decay_end_step=3,
        lr_decay_min_factor=0.1,
        telemetry_every_n_steps=0,
    )
    return cfg


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("torch"), reason="torch missing"
)
def test_cpu_segmented_equals_uninterrupted(tmp_path, monkeypatch):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    monkeypatch.chdir(tmp_path)
    from beta_chess.checkpoint import (
        load_model_checkpoint,
        resume_sidecar_path,
    )
    from beta_chess.model import ChessNet
    from beta_chess.trainer import train

    shard = _write_shard(tmp_path / "pool", 2_048)
    from beta_chess.human_shards import open_pool_dataset

    ds = open_pool_dataset([str(shard)])
    plan = plan_segment_spans(
        len(ds), chunk_rows=512, segments=2, chunks_per_segment=1, seed=235
    )
    seg_spans = plan
    arch = {
        "num_residual_blocks": 1,
        "conv_channels": 16,
        "se_channels": 4,
        "policy_channels": 8,
        "value_fc_size": 16,
        "moves_left_fc_size": 16,
    }
    import torch

    torch.manual_seed(7)
    net_ref = ChessNet(input_channels=16, **arch)

    # Reference: both segments run back-to-back in one process (no reload
    # between them is impossible for the driver, so the reference uses the
    # same sidecar hand-off; the compared variable is the restart).
    ref1 = _tiny_config(tmp_path, spans=seg_spans[0], offset=0, prefix="tref1")
    ref1.human_run.max_steps = 1
    train(net_ref, ds, 0, ref1)
    ref_ckpt1 = tmp_path / "model_data/tref1_iter1.pth.tar"
    ref_side1 = resume_sidecar_path(str(ref_ckpt1))
    ref2 = _tiny_config(tmp_path, spans=seg_spans[1], offset=1, prefix="tref2")
    ref2.human_run.max_steps = 1
    ref2.human_run.init_optimizer_sidecar = ref_side1
    train(net_ref, ds, 0, ref2)
    ref_state = {k: v.detach().clone() for k, v in net_ref.state_dict().items()}

    # Interrupted run: segment 0 alone, fresh process-style reload, then
    # segment 1 resumes from the verified boundary.
    torch.manual_seed(7)
    net_seg = ChessNet(input_channels=16, **arch)
    cfg1 = _tiny_config(tmp_path, spans=seg_spans[0], offset=0, prefix="tseg1")
    cfg1.human_run.max_steps = 1
    train(net_seg, ds, 0, cfg1)
    ckpt1 = tmp_path / "model_data/tseg1_iter1.pth.tar"
    side1 = resume_sidecar_path(str(ckpt1))
    assert ckpt1.exists() and Path(side1).exists()

    net2 = ChessNet(input_channels=16, **arch)
    assert load_model_checkpoint(net2, str(ckpt1), strict=True)
    cfg2 = _tiny_config(tmp_path, spans=seg_spans[1], offset=1, prefix="tseg2")
    cfg2.human_run.max_steps = 1
    cfg2.human_run.init_optimizer_sidecar = side1
    train(net2, ds, 0, cfg2)

    for key, value in net2.state_dict().items():
        delta = (value.detach() - ref_state[key]).abs().max().item()
        assert delta <= 1e-6, f"{key}: {delta}"
