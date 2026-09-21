"""Behavior-neutral replay-contribution instrumentation tests (CPU-only)."""

import json
import os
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
from tools import replay_output_isolation as iso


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


# ---------------------------------------------------------------------------
# Arm-isolated output roots (fail-closed) + identity stamping
# ---------------------------------------------------------------------------


def _meta(arm, exp_id="exp", run_id="run", iteration=256):    return {
        "schema_version": contrib.SCHEMA_VERSION,
        "experiment_id": exp_id,
        "run_id": run_id,
        "arm_id": arm,
        "arm_role": arm,
        "arm_root": f"arms/{arm}",
        "physical_output_root": f"arms/{arm}/replay_contribution",
        "iteration": iteration,
        "code_revision": "rev",
        "resolved_settings_hash": "r" * 8,
        "replay_overlay_hash": "o" * 8,
        "checkpoint_input_hash": "i" * 8,
        "checkpoint_output_hash": "u" * 8,
    }


def _read_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _read_text(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def test_isolation_distinct_roots_ok(tmp_path):
    arms = {
        "control": {
            "arm_root": str(tmp_path / "control"),
            "out_root": str(tmp_path / "control" / "replay_contribution"),
        },
        "candidate": {
            "arm_root": str(tmp_path / "candidate"),
            "out_root": str(tmp_path / "candidate" / "replay_contribution"),
        },
    }
    assert iso.validate_isolation(arms, str(tmp_path / "repo")) == []


def test_isolation_same_dir_rejected(tmp_path):
    shared = str(tmp_path / "shared" / "replay_contribution")
    arms = {
        "control": {"arm_root": str(tmp_path / "control"), "out_root": shared},
        "candidate": {"arm_root": str(tmp_path / "candidate"), "out_root": shared},
    }
    diffs = iso.validate_isolation(arms, str(tmp_path / "repo"))
    assert any("not distinct" in d for d in diffs)


def test_isolation_under_shared_diagnostics_rejected(tmp_path):
    repo = tmp_path / "repo"
    arm_root = tmp_path / "control"
    arms = {"control": {"arm_root": str(arm_root), "out_root": str(repo / "diagnostics" / "replay_contribution")}}
    diffs = iso.validate_isolation(arms, str(repo))
    assert any("shared repository diagnostics" in d for d in diffs)


def test_isolation_escape_rejected(tmp_path):
    arms = {
        "control": {
            "arm_root": str(tmp_path / "control"),
            "out_root": str(tmp_path / "elsewhere" / "replay_contribution"),
        }
    }
    diffs = iso.validate_isolation(arms, str(tmp_path / "repo"))
    assert any("escapes physical arm root" in d for d in diffs)


@pytest.mark.skipif(os.name != "nt", reason="junction semantics are Windows-specific")
def test_isolation_junctioned_diagnostics_rejected(tmp_path):
    from tools import run_positions_ab as ab

    repo = tmp_path / "repo"
    (repo / "diagnostics").mkdir(parents=True)
    arm_root = tmp_path / "control"
    arm_root.mkdir()
    assert ab._junction_dir(str(arm_root / "diagnostics"), str(repo / "diagnostics"))
    arms = {"control": {"arm_root": str(arm_root), "out_root": str(arm_root / "diagnostics" / "replay_contribution")}}
    diffs = iso.validate_isolation(arms, str(repo))
    assert diffs  # resolves under shared diagnostics and is a link


def test_env_for_arm_has_distinct_output_and_identity(tmp_path):
    idn = {
        "experiment_id": "e",
        "run_id": "r",
        "code_revision": "c",
        "resolved_settings_hash": "rs",
        "replay_overlay_hash": "ov",
    }
    e1 = iso.env_for_arm("control", "control", str(tmp_path / "control"), idn)
    e2 = iso.env_for_arm("candidate", "candidate", str(tmp_path / "candidate"), idn)
    assert e1[iso.ENV_OUT] != e2[iso.ENV_OUT]
    assert e1[iso.ENV_ARM_ID] == "control" and e2[iso.ENV_ARM_ROLE] == "candidate"


def test_every_record_has_required_identity(tmp_path):
    rec = contrib.ContributionRecorder(str(tmp_path / "iter256"), _meta("control"), 4)
    rec.record_batch(np.array([0, 1], dtype=np.int64), np.array([0, 0], dtype=np.int8), None, None)
    rec.record_loss(np.array([0, 1]), np.array([0, 0], dtype=np.int8), np.array([259, 260], dtype=np.int32),
                    {"total": np.array([1.0, 2.0]), "policy": np.array([0.5, 1.0]),
                     "value": np.array([0.4, 0.8]), "moves_left": np.array([0.1, 0.2])})
    rec.write()
    for name in ("draw_contribution_by_source.jsonl", "draw_contribution_by_generation.jsonl",
                 "draw_contribution_by_age_bucket.jsonl", "row_reuse_summary.jsonl",
                 "loss_attribution_by_source.jsonl", "loss_attribution_by_replay_age.jsonl"):
        for line in _read_text(tmp_path / "iter256" / name).splitlines():
            row = json.loads(line)
            for key in contrib.REQUIRED_META_KEYS:
                assert key in row, (name, key)
            assert row["arm_id"] == "control"
    summ = _read_json(tmp_path / "iter256" / "summary.json")
    for key in contrib.REQUIRED_META_KEYS:
        assert key in summ


def test_two_arm_writers_are_isolated(tmp_path):
    for arm in ("control", "candidate"):
        r = contrib.ContributionRecorder(str(tmp_path / arm / "iter256"), _meta(arm), 3)
        r.record_batch(np.array([0, 1, 2], dtype=np.int64), np.array([0, 0, 0], dtype=np.int8), None, None)
        r.write()
    c = _read_json(tmp_path / "control" / "iter256" / "summary.json")
    k = _read_json(tmp_path / "candidate" / "iter256" / "summary.json")
    assert c["arm_id"] == "control" and k["arm_id"] == "candidate"
    src = _read_text(tmp_path / "control" / "iter256" / "draw_contribution_by_source.jsonl")
    assert "candidate" not in src


def test_per_iteration_summaries_do_not_overwrite(tmp_path):
    a = contrib.ContributionRecorder(str(tmp_path / "iter256"), _meta("control", iteration=256), 2)
    b = contrib.ContributionRecorder(str(tmp_path / "iter257"), _meta("control", iteration=257), 2)
    a.record_batch(np.array([0], dtype=np.int64), np.array([0], dtype=np.int8), None, None)
    b.record_batch(np.array([0], dtype=np.int64), np.array([0, 0], dtype=np.int8), None, None)
    a.write()
    b.write()
    s1 = _read_json(tmp_path / "iter256" / "summary.json")
    s2 = _read_json(tmp_path / "iter257" / "summary.json")
    assert s1["iteration"] == 256 and s2["iteration"] == 257


def test_output_isolation_failure_short_circuits_before_launch(monkeypatch, tmp_path):
    from tools import replay_arm_config as rac
    from tools import run_replay_horizon_ab as rhr

    exp = tmp_path / "exp"
    exp.mkdir()
    base = {"training": {"max_replay_positions": 15000, "replay_generation_aware": False}, "diagnostics": {}}
    ov_control = {"training": {"max_replay_positions": 15000, "replay_generation_aware": False},
                  "diagnostics": {"replay_contribution_enabled": True}}
    ov_candidate = {"training": {"max_replay_positions": 244496, "replay_generation_aware": True,
                                 "replay_recent_generation_count": 4, "replay_per_generation_positions": 0,
                                 "replay_hard_max_positions": 250000, "replay_selection_seed": 7,
                                 "replay_allow_above_hard_max": False, "replay_generation_fallback_legacy": False},
                    "diagnostics": {"replay_contribution_enabled": True}}
    arms = {}
    for arm, ov in (("control", ov_control), ("candidate", ov_candidate)):
        root = exp / arm
        root.mkdir()
        v = rac.materialize_arm_config(str(root), base, ov, arm, ov["training"])
        arms[arm] = {"overlay_sha256": v["overlay_sha256"], "resolved_settings_sha256": v["resolved_settings_sha256"]}
    manifest = {
        "experiment_id": "e", "run_id": "r", "git_sha": "rev",
        "diagnostics_replay_contribution": True,
        "recipe": {"depths": 21, "inherited_depths": 20, "start_global": 236, "games": 1000, "max_positions": 250000},
        "anchor": {"path": "x", "sha256": "y"},
        "arms": arms,
    }
    (exp / "experiment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    launched = []
    monkeypatch.setattr(rhr.iso, "validate_isolation", lambda *a, **k: ["forced isolation failure"])
    monkeypatch.setattr(rhr.ab, "_run_one_depth", lambda *a, **k: launched.append(1) or {"exit_code": 0})
    import argparse

    rc = rhr._run(argparse.Namespace(exp=str(exp)))
    assert rc == 1
    assert launched == []
    assert (exp / "extension_c20" / "ARTIFACT_OUTPUT_ISOLATION_FAILURE.json").exists()


# ---------------------------------------------------------------------------
# Device-side grouped loss accumulation (no per-batch GPU->CPU synchronization)
# ---------------------------------------------------------------------------


def _patch_sync_counters(monkeypatch):
    """Count tensor cpu()/numpy()/item() calls for the whole test."""
    calls = {"cpu": 0, "numpy": 0, "item": 0}
    orig_cpu, orig_numpy, orig_item = torch.Tensor.cpu, torch.Tensor.numpy, torch.Tensor.item

    def cpu(self, *a, **k):
        calls["cpu"] += 1
        return orig_cpu(self, *a, **k)

    def numpy(self, *a, **k):
        calls["numpy"] += 1
        return orig_numpy(self, *a, **k)

    def item(self, *a, **k):
        calls["item"] += 1
        return orig_item(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    monkeypatch.setattr(torch.Tensor, "numpy", numpy)
    monkeypatch.setattr(torch.Tensor, "item", item)
    return calls


def test_no_device_to_host_transfer_in_loss_hot_path(monkeypatch):
    calls = _patch_sync_counters(monkeypatch)
    rec = contrib.ContributionRecorder("unused", {"iteration": 5}, 8)
    rec.init_loss_accumulators(torch.device("cpu"), 9, ["total"])
    for _ in range(3):
        gid = torch.as_tensor([0, 1, 2, 8], dtype=torch.long)
        comp = {"total": torch.rand(4)}
        rec.accumulate_loss_device(gid, comp)
    # Zero synchronization while accumulating across multiple batches.
    assert calls["cpu"] == 0
    assert calls["numpy"] == 0
    assert calls["item"] == 0
    assert rec._perf["diagnostic_sync_count"] == 0
    assert rec._perf["loss_batches"] == 3
    # Exactly one bounded aggregate transfer at iteration end.
    rec.finalize_loss_device()
    assert calls["cpu"] >= 1
    assert rec._perf["diagnostic_d2h_transfers"] == 1
    assert rec._perf["diagnostic_d2h_bytes"] > 0


def _grouped_reference(source_codes, origin_kind, origin_iteration, current_iteration, components):
    age_ref = contrib._age_bucket_codes(origin_kind, origin_iteration, current_iteration)
    sums = {}
    count = {}
    for i in range(len(source_codes)):
        key = f"{int(source_codes[i])}/{origin.AGE_BUCKETS[int(age_ref[i])]}"
        count[key] = count.get(key, 0) + 1
        per = sums.setdefault(key, {})
        for name, vec in components.items():
            per[name] = per.get(name, 0.0) + float(vec[i])
    return count, sums, age_ref


def test_device_grouped_totals_match_cpu_reference():
    rng = np.random.default_rng(0)
    n = 14
    src = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 8, 2])
    ok = np.array(
        [origin.ORIGIN_SELFPLAY] * 10
        + [origin.ORIGIN_EXTERNAL] * 2
        + [origin.ORIGIN_SELFPLAY, origin.ORIGIN_BOOK],
        dtype=np.int8,
    )
    oi = np.array(
        [260, 259, 258, 255, 300, 254, 260, 258, 259, 260,
         origin.EXTERNAL_SENTINEL, origin.EXTERNAL_SENTINEL, 255, origin.UNKNOWN_SENTINEL],
        dtype=np.int32,
    )
    cur = 260
    comp = {"total": rng.random(n), "policy": rng.random(n)}

    rec = contrib.ContributionRecorder("unused", {"iteration": cur}, 4)
    rec.init_loss_accumulators(torch.device("cpu"), 9, list(comp.keys()))
    src_t = torch.as_tensor(src, dtype=torch.long)
    ok_t = torch.as_tensor(ok.astype(np.int64))
    oi_t = torch.as_tensor(oi.astype(np.int64))
    age_t = contrib.age_bucket_codes_tensor(ok_t, oi_t, cur)
    gid = contrib.group_ids_tensor(src_t, age_t, len(origin.AGE_BUCKETS))
    rec.accumulate_loss_device(gid, {k: torch.as_tensor(v) for k, v in comp.items()})
    rec.finalize_loss_device()

    count_ref, sums_ref, age_ref = _grouped_reference(src, ok, oi, cur, comp)
    # Device age codes exactly equal the numpy reference.
    assert np.array_equal(age_t.numpy(), age_ref)
    assert rec._loss_count == count_ref
    assert set(rec._loss_sum) == set(sums_ref)
    for key, per in sums_ref.items():
        for name, val in per.items():
            assert abs(rec._loss_sum[key][name] - val) < 1e-9
    assert sum(rec._loss_count.values()) == n
    total = sum(s["total"] for s in rec._loss_sum.values())
    assert abs(total - float(comp["total"].sum())) < 1e-9


def test_grouped_loss_reconstruction_matches_production_loss(tmp_path):
    torch.manual_seed(2)
    batch = 4
    policy_pred = torch.rand(batch, 4672) + 1e-3
    value_pred = torch.softmax(torch.randn(batch, 3), dim=1)
    target_value = torch.tensor([1.0, -1.0, 0.0, 1.0])
    indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    probs = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
    row_ptr = torch.tensor([0, 2, 3, 4, 4], dtype=torch.int64)
    ml_pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
    ml_target = torch.tensor([1.0, 2.0, 3.0, 4.0])

    loss, _p, _v, _ml, per = ChessLoss()(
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
    rec = contrib.ContributionRecorder(str(tmp_path / "iter260"), _meta("control", iteration=260), batch)
    rec.init_loss_accumulators(torch.device("cpu"), 9, list(per.keys()))
    src_t = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    ok_t = torch.tensor([origin.ORIGIN_SELFPLAY] * 4, dtype=torch.long)
    oi_t = torch.tensor([259, 262, 261, 255], dtype=torch.long)
    age_t = contrib.age_bucket_codes_tensor(ok_t, oi_t, 260)
    gid = contrib.group_ids_tensor(src_t, age_t, len(origin.AGE_BUCKETS))
    rec.accumulate_loss_device(gid, dict(per))
    rec.finalize_loss_device()

    for name in per:
        total = sum(s[name] for s in rec._loss_sum.values())
        assert abs(total - float(per[name].sum())) < 1e-3, name
    assert len(rec._loss_sum) >= 3


def test_source_generation_age_codebook_correctness():
    rec = contrib.ContributionRecorder("unused", {"iteration": 1}, 1)
    rec.init_loss_accumulators(torch.device("cpu"), 9, ["total"])
    n_age = len(origin.AGE_BUCKETS)
    assert rec._num_groups == 9 * n_age
    for sid in (0, 1, 2, 7, 8):
        for a in range(n_age):
            assert rec._group_codebook[sid * n_age + a] == (sid, origin.AGE_BUCKETS[a])


def test_external_book_solved_unknown_sentinels_never_aged():
    ok = torch.tensor(
        [origin.ORIGIN_SELFPLAY, origin.ORIGIN_EXTERNAL, origin.ORIGIN_BOOK,
         origin.ORIGIN_SOLVED, origin.ORIGIN_UNKNOWN_LEGACY],
        dtype=torch.long,
    )
    oi = torch.tensor(
        [10, origin.EXTERNAL_SENTINEL, origin.UNKNOWN_SENTINEL,
         origin.UNKNOWN_SENTINEL, origin.UNKNOWN_SENTINEL],
        dtype=torch.long,
    )
    names = [origin.AGE_BUCKETS[c] for c in contrib.age_bucket_codes_tensor(ok, oi, 10).tolist()]
    assert names == ["newest", "external", "unknown", "unknown", "unknown"]
    # self-play with a sentinel iteration is unknown, not a fabricated age
    names2 = [
        origin.AGE_BUCKETS[c]
        for c in contrib.age_bucket_codes_tensor(
            torch.tensor([origin.ORIGIN_SELFPLAY, origin.ORIGIN_SELFPLAY], dtype=torch.long),
            torch.tensor([origin.UNKNOWN_SENTINEL, 10], dtype=torch.long),
            10,
        ).tolist()
    ]
    assert names2 == ["unknown", "newest"]


def test_diagnostics_disabled_does_no_hot_path_work(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("diagnostic work ran while disabled")

    monkeypatch.setattr(contrib, "age_bucket_codes_tensor", _boom)
    monkeypatch.setattr(contrib, "group_ids_tensor", _boom)
    monkeypatch.setattr(contrib.ContributionRecorder, "accumulate_loss_device", _boom)
    monkeypatch.setattr(contrib.ContributionRecorder, "init_loss_accumulators", _boom)

    recorder = None
    per_example = None
    assert contrib.diagnostics_active(recorder, per_example) is False
    if contrib.diagnostics_active(recorder, per_example):
        contrib.age_bucket_codes_tensor(None, None, 0)
    # active only when both are present
    assert contrib.diagnostics_active(object(), {"total": torch.zeros(1)}) is True
    assert contrib.diagnostics_active(object(), None) is False


def test_optimizer_step_parity_with_per_example_diagnostics():
    def run(with_diagnostics):
        torch.manual_seed(7)
        net = torch.nn.Linear(4, 3)
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        rec = None
        if with_diagnostics:
            rec = contrib.ContributionRecorder("unused", {"iteration": 5}, 4)
            rec.init_loss_accumulators(torch.device("cpu"), 9, ["total"])
        for _ in range(2):
            opt.zero_grad()
            x = torch.rand(4, 4)
            target = torch.randn(4, 3)
            pred = net(x)
            loss = ((pred - target) ** 2).mean()
            loss.backward()
            if rec is not None:
                # Fixed components: diagnostic must not consume RNG.
                rec.accumulate_loss_device(
                    torch.zeros(4, dtype=torch.long), {"total": torch.ones(4)}
                )
            opt.step()
        return [p.detach().clone() for p in net.parameters()]

    plain = run(False)
    diag = run(True)
    for a, b in zip(plain, diag, strict=True):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Post-pipeline final iteration manifest (output-checkpoint linkage)
# ---------------------------------------------------------------------------


def _final_fields(arm, out_root):
    return {
        "experiment_id": "exp",
        "run_id": "run",
        "arm_id": arm,
        "arm_role": arm,
        "arm_root": iso.resolve(out_root.rsplit(os.sep + iso.CONTRIBUTION_SUBDIR, 1)[0]),
        "physical_output_root": iso.resolve(out_root),
        "code_revision": "rev",
        "resolved_settings_hash": "r" * 8,
        "replay_overlay_hash": "o" * 8,
        "source_input_manifest_hash": "s" * 8,
        "checkpoint_input_hash": "i" * 8,
        "checkpoint_output_hash": "u" * 8,
        "checkpoint_write_status": "WRITTEN",
        "diagnostics_schema_version": contrib.SCHEMA_VERSION,
        "iteration_completion_status": "COMPLETED_VERIFIED",
    }


def test_final_iteration_manifest_checkpoint_linkage_completion(tmp_path):
    out_root = iso.arm_output_root(str(tmp_path / "control"))
    fields = _final_fields("control", out_root)
    path = iso.write_final_iteration_manifest(out_root, 256, fields)
    assert os.path.exists(path)
    m = _read_json(path)
    assert m["iteration"] == 256
    assert m["checkpoint_output_hash"] == "u" * 8
    assert m["checkpoint_input_hash"] == "i" * 8
    assert m["checkpoint_write_status"] == "WRITTEN"
    assert m["source_input_manifest_hash"] == "s" * 8
    # identical re-write is a no-op; different content is refused
    assert iso.write_final_iteration_manifest(out_root, 256, fields) == path
    bad = dict(fields)
    bad["checkpoint_output_hash"] = "DIFFERENT"
    with pytest.raises(RuntimeError):
        iso.write_final_iteration_manifest(out_root, 256, bad)
    # missing required fields fail loudly
    with pytest.raises(ValueError):
        iso.write_final_iteration_manifest(out_root, 257, {"experiment_id": "exp"})


def test_two_arm_final_manifests_distinct_roots_and_linkage(tmp_path):
    idn = {"experiment_id": "exp", "run_id": "run", "code_revision": "rev",
           "resolved_settings_hash": "r" * 8, "replay_overlay_hash": "o" * 8}
    manifests = {}
    for arm in ("control", "candidate"):
        root = str(tmp_path / arm)
        rec = iso.prepare_arm_output(arm, arm, root, idn)
        path = iso.write_final_iteration_manifest(
            rec["out_root"], 256, _final_fields(arm, rec["out_root"])
        )
        manifests[arm] = _read_json(path)
        assert manifests[arm]["arm_id"] == arm
        assert iso.resolve(manifests[arm]["physical_output_root"]).startswith(iso.resolve(root))
    assert manifests["control"]["physical_output_root"] != manifests["candidate"]["physical_output_root"]
    assert manifests["control"]["arm_root"] != manifests["candidate"]["arm_root"]
    assert manifests["control"]["checkpoint_output_hash"] == manifests["candidate"]["checkpoint_output_hash"]


def test_summary_write_refuses_to_overwrite(tmp_path):
    rec = contrib.ContributionRecorder(str(tmp_path / "iter256"), _meta("control"), 2)
    rec.record_batch(np.array([0, 1], dtype=np.int64), np.array([0, 0], dtype=np.int8), None, None)
    rec.write()
    with pytest.raises(FileExistsError):
        rec.write()


def test_written_summary_carries_diagnostic_perf_and_pending_output_hash(tmp_path):
    rec = contrib.ContributionRecorder(str(tmp_path / "iter256"), _meta("control"), 2)
    rec.init_loss_accumulators(torch.device("cpu"), 9, ["total"])
    rec.accumulate_loss_device(torch.tensor([0, 1], dtype=torch.long), {"total": torch.rand(2)})
    rec.finalize_loss_device()
    snap = rec.write()
    assert snap["diagnostic_perf"]["diagnostic_d2h_transfers"] == 1
    assert snap["artifact_bytes_before_summary"] > 0

