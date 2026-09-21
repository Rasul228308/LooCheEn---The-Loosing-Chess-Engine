"""Behavior-neutral replay-contribution instrumentation tests (CPU-only)."""

import json
import random

import numpy as np
import pytest
import torch

import beta_chess.origin_provenance as origin
from beta_chess import replay_contribution as contrib
from beta_chess.data_loader import (
    BoardData,
    ColumnarData,
    SourceQuotaBatchSampler,
    _concat_columnar,
    _slice_columnar,
    dedup_columnar,
    tag_external,
    tag_selfplay,
)
from beta_chess.loss import ChessLoss


@pytest.fixture(autouse=True)
def _reset_origin():
    origin.set_enabled(False)
    origin.reset_dedup_stats()
    yield
    origin.set_enabled(False)
    origin.reset_dedup_stats()


def _cd(n, source_code, state_val):
    states = np.zeros((n, 8, 8, 16), dtype=np.float32)
    states[:, 0, 0, 0] = state_val
    return ColumnarData(
        states=states,
        policy_indices=np.zeros(n, dtype=np.int64),
        policy_probs=np.ones(n, dtype=np.float32),
        policy_row_ptr=np.arange(n + 1, dtype=np.int64),
        values=np.zeros(n, dtype=np.float32),
        q_values=np.zeros(n, dtype=np.float32),
        policy_weights=np.ones(n, dtype=np.float32),
        value_weights=np.ones(n, dtype=np.float32),
        sources=np.full(n, source_code, dtype=np.int8),
        moves_left=np.zeros(n, dtype=np.float32),
    )


def test_replay_age_and_bucket_semantics():
    assert origin.replay_age(265, origin.ORIGIN_SELFPLAY, 262) == 3
    assert origin.age_bucket(0, origin.ORIGIN_SELFPLAY) == "newest"
    assert origin.age_bucket(3, origin.ORIGIN_SELFPLAY) == "age_3"
    assert origin.age_bucket(4, origin.ORIGIN_SELFPLAY) == "age_4_plus"
    # external rows are never aged
    assert origin.replay_age(265, origin.ORIGIN_EXTERNAL, origin.EXTERNAL_SENTINEL) is None
    assert origin.age_bucket(None, origin.ORIGIN_EXTERNAL) == "external"
    assert origin.age_bucket(None, origin.ORIGIN_BOOK) == "unknown"
    # self-play with a sentinel iteration is unknown, not a fabricated age
    assert origin.replay_age(265, origin.ORIGIN_SELFPLAY, origin.UNKNOWN_SENTINEL) is None


def test_origin_propagation_slice_concat_fraction_limits():
    origin.set_enabled(True)
    sp = tag_selfplay(_cd(2, 0, 1.0), 262)
    ext = tag_external(_cd(2, 1, 2.0))
    combined = _concat_columnar([sp, ext])
    assert len(combined.origin_kind) == 4
    assert (combined.origin_kind[:2] == origin.ORIGIN_SELFPLAY).all()
    assert (combined.origin_iteration[:2] == 262).all()
    assert (combined.origin_kind[2:] == origin.ORIGIN_EXTERNAL).all()
    assert (combined.origin_iteration[2:] == origin.EXTERNAL_SENTINEL).all()
    sl = _slice_columnar(combined, np.array([0, 2, 3]))
    assert list(sl.origin_iteration) == [262, origin.EXTERNAL_SENTINEL, origin.EXTERNAL_SENTINEL]
    assert list(sl.origin_kind) == [origin.ORIGIN_SELFPLAY, origin.ORIGIN_EXTERNAL, origin.ORIGIN_EXTERNAL]


def test_dedup_survivor_rules_and_collision_stats():
    origin.set_enabled(True)
    old = tag_selfplay(_cd(1, 0, 5.0), 262)
    fresh = tag_selfplay(_cd(1, 0, 5.0), 265)
    combined = _concat_columnar([old, fresh])

    origin.reset_dedup_stats()
    legacy = dedup_columnar(combined)  # default rule: unchanged behavior
    assert len(legacy) == 1
    stats = origin.dedup_stats()
    assert stats["collisions_multi_origin_iteration"] >= 1

    origin.reset_dedup_stats()
    freshest = dedup_columnar(combined, survivor_rule=origin.DEDUP_RULE_FRESHEST_SELFPLAY)
    assert len(freshest) == 1
    assert int(freshest.origin_iteration[0]) == 265
    assert int(freshest.provenance_resolution[0]) == origin.RESOLUTION_FRESHEST_SELFPLAY


def test_recording_sampler_preserves_sequence_and_consumes_no_rng(tmp_path):
    cd = _concat_columnar([_cd(60, 0, 0.0), _cd(40, 1, 0.0)])
    ds = BoardData.from_columns(cd)
    quotas = {"selfplay": 0.7, "lichess": 0.3}

    random.seed(7)
    base = [list(b) for b in SourceQuotaBatchSampler(ds, 16, quotas)]
    state_after_base = random.getstate()

    random.seed(7)
    rec = contrib.ContributionRecorder(str(tmp_path), {"iteration": 256, "sampler_id": "test"}, len(ds))
    wrapped = [
        list(b)
        for b in contrib.RecordingBatchSampler(SourceQuotaBatchSampler(ds, 16, quotas), rec, ds)
    ]
    state_after_wrapped = random.getstate()

    assert base == wrapped  # identical emitted index batches
    assert state_after_base == state_after_wrapped  # zero extra RNG draws
    assert rec.total_draws == sum(len(b) for b in base)
    assert set(rec.by_source) <= {0, 1}


def test_loss_attribution_parity_and_grouping(tmp_path):
    torch.manual_seed(0)
    batch = 4
    policy_pred = torch.rand(batch, 4672) + 1e-3
    value_pred = torch.softmax(torch.randn(batch, 3), dim=1)
    target_value = torch.tensor([1.0, -1.0, 0.0, 1.0])
    indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    probs = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
    row_ptr = torch.tensor([0, 2, 3, 4, 4], dtype=torch.int64)
    ml_pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
    ml_target = torch.tensor([1.0, 2.0, 3.0, 4.0])

    loss, p, v, ml, per = ChessLoss()(
        target_value,
        value_pred,
        (indices, probs, row_ptr),
        policy_pred,
        None,
        None,
        target_moves_left=ml_target,
        moves_left_pred=ml_pred,
        return_parts=True,
        return_per_example=True,
    )
    assert torch.allclose(per["policy"].mean(), p, atol=1e-6)
    assert torch.allclose(per["value"].mean(), v, atol=1e-6)
    assert torch.allclose(per["moves_left"].mean(), ml, atol=1e-6)
    assert torch.allclose(per["total"].mean(), loss, atol=1e-6)

    rec = contrib.ContributionRecorder(str(tmp_path), {"iteration": 260}, batch)
    components = {k: per[k].numpy().astype(np.float64) for k in per}
    src = np.array([0, 0, 1, 1])
    ok = np.array([origin.ORIGIN_SELFPLAY] * 4)
    oi = np.array([259, 262, 261, 255])  # ages 1, newest(-2), newest(-1), age_4_plus(5)
    rec.record_loss(src, ok, oi, components)
    total_sums = sum(sums["total"] for sums in rec._loss_sum.values())
    assert abs(total_sums - float(components["total"].sum())) < 1e-3
    assert len(rec._loss_sum) >= 3  # partitioned by source/age group

    snap = rec.write()
    assert snap["draw_by_age_bucket"] is not None
    for name in (
        "draw_contribution_by_source.jsonl",
        "draw_contribution_by_generation.jsonl",
        "draw_contribution_by_age_bucket.jsonl",
        "row_reuse_summary.jsonl",
        "loss_attribution_by_source.jsonl",
        "loss_attribution_by_replay_age.jsonl",
        "provenance_collision_summary.json",
        "replay_contribution_schema.json",
        "replay_contribution_availability.json",
    ):
        assert (tmp_path / name).exists(), name


def test_per_example_path_does_not_change_loss_or_grad():
    def run(return_per_example):
        torch.manual_seed(123)
        policy_pred = (torch.rand(4, 4672) + 1e-3).requires_grad_(True)
        value_pred = torch.softmax(torch.randn(4, 3), dim=1)
        target_value = torch.tensor([1.0, -1.0, 0.0, 1.0])
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        probs = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
        row_ptr = torch.tensor([0, 2, 3, 4, 4], dtype=torch.int64)
        ml_pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
        ml_target = torch.tensor([1.0, 2.0, 3.0, 4.0])
        out = ChessLoss()(
            target_value,
            value_pred,
            (indices, probs, row_ptr),
            policy_pred,
            None,
            None,
            target_moves_left=ml_target,
            moves_left_pred=ml_pred,
            return_parts=True,
            return_per_example=return_per_example,
        )
        loss = out[0]
        loss.backward()
        return float(loss.detach()), policy_pred.grad.detach().clone()

    l_plain, g_plain = run(False)
    l_per, g_per = run(True)
    assert l_plain == l_per
    assert torch.equal(g_plain, g_per)


def test_disabled_instrumentation_has_no_origin_and_sentinels():
    origin.set_enabled(False)
    ds = BoardData.from_columns(_cd(2, 0, 0.0))
    assert ds.origin_kind is None
    assert ds.origin_iteration is None
    sample = ds[0]
    assert sample[10] == origin.ORIGIN_UNKNOWN_LEGACY
    assert sample[11] == origin.UNKNOWN_SENTINEL
    sl = _slice_columnar(_cd(2, 0, 0.0), np.array([0]))
    assert sl.origin_kind is None


def test_config_rejects_unknown_dedup_survivor_rule(tmp_path):
    import config as config_module

    p = tmp_path / "settings.json"
    p.write_text(
        json.dumps(
            {
                "general": {},
                "mcts": {"max_positions_per_game": 0},
                "training": {"input_channels": 16},
                "diagnostics": {"replay_dedup_survivor_rule": "bogus"},
            }
        ),
        encoding="utf-8",
    )
    saved = config_module._config
    config_module._config = None
    try:
        with pytest.raises(ValueError):
            config_module.load_config(p)
    finally:
        config_module._config = saved
