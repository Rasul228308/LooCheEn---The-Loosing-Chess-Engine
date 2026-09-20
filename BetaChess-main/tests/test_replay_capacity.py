"""Generation-aware replay capacity policy + loader dispatch tests (CPU-only)."""

from beta_chess import replay_capacity as rc


def _gens(mapping):
    return [rc.ReplayGeneration(insertion_iteration=k, available_rows=v) for k, v in mapping.items()]


def test_age_bucket_boundaries():
    assert rc.age_bucket(0) == "current"
    assert rc.age_bucket(1) == "1-2"
    assert rc.age_bucket(2) == "1-2"
    assert rc.age_bucket(3) == "3-5"
    assert rc.age_bucket(5) == "3-5"
    assert rc.age_bucket(6) == "6-10"
    assert rc.age_bucket(10) == "6-10"
    assert rc.age_bucket(11) == "11+"
    assert rc.age_bucket(99) == "11+"


def test_current_keep_ratio_matches_legacy_policy():
    assert rc.current_keep_ratio(0) == 1.0
    assert rc.current_keep_ratio(1) == 0.75
    assert rc.current_keep_ratio(3) == 0.25
    assert rc.current_keep_ratio(4) == 0.0
    assert rc.current_keep_ratio(10) == 0.0


def test_select_newest_first_global_cap():
    # newest first: 10 (age 0), 9 (age 1), 8 (age 2), ...
    gens = _gens({8: 100, 9: 100, 10: 100})
    r = rc.select_generation_aware(gens, current_iteration=10, global_cap=250)
    assert r.total_rows == 250
    assert [s.insertion_iteration for s in r.selected] == [10, 9, 8]
    assert [s.selected_rows for s in r.selected] == [100, 100, 50]
    assert r.cap_reached is True
    assert r.selected[0].age_bucket == "current"
    assert r.selected[1].age_bucket == "1-2"
    assert r.selected[2].age_bucket == "1-2"


def test_select_per_generation_quota_caps_each_generation():
    gens = _gens({10: 1000, 9: 1000, 8: 1000})
    r = rc.select_generation_aware(gens, current_iteration=10, global_cap=0, per_generation_cap=400)
    assert [s.selected_rows for s in r.selected] == [400, 400, 400]
    assert r.total_rows == 1200
    assert r.cap_reached is False


def test_select_max_generations_limits_horizon():
    gens = _gens({10: 100, 9: 100, 8: 100, 7: 100})
    r = rc.select_generation_aware(gens, current_iteration=10, global_cap=0, max_generations=2)
    assert r.generations_used == 2
    assert [s.insertion_iteration for s in r.selected] == [10, 9]
    assert r.total_rows == 200


def test_select_skips_empty_and_is_deterministic():
    gens = _gens({10: 0, 9: 50, 8: 50})
    r1 = rc.select_generation_aware(gens, current_iteration=10, global_cap=0)
    r2 = rc.select_generation_aware(list(reversed(gens)), current_iteration=10, global_cap=0)
    assert r1.as_dict() == r2.as_dict()
    assert [s.insertion_iteration for s in r1.selected] == [9, 8]


def test_capacity_helpers():
    assert rc.generations_for_capacity(50000, 150000) == 3.0
    assert rc.generations_for_capacity(50000, 150000, per_generation_cap=25000) == 6.0
    assert rc.generations_for_capacity(0, 150000) == 0.0
    # generation target is clamped by the measured RAM-safe ceiling
    assert rc.capacity_for_generations(50000, 4, hard_max=180000) == 180000
    assert rc.capacity_for_generations(50000, 2, hard_max=180000) == 100000
    assert rc.capacity_for_generations(0, 4, hard_max=180000) == 0


def test_generation_inventory_from_mapping():
    inv = rc.generation_inventory({"246": 10, "245": 20})
    assert inv[0].insertion_iteration == 246
    assert inv[0].available_rows == 10
    assert inv[1].insertion_iteration == 245


def test_resolve_capacity_clamps_and_fails_closed():
    import pytest

    assert rc.resolve_capacity(244496, 250000) == 244496
    # above the ceiling without the explicit override -> fail closed
    with pytest.raises(ValueError):
        rc.resolve_capacity(300000, 250000, allow_above_hard_max=False)
    # explicit override keeps the requested cap
    assert rc.resolve_capacity(300000, 250000, allow_above_hard_max=True) == 300000
    # no ceiling -> unchanged
    assert rc.resolve_capacity(15000, 0) == 15000


def _write_shard(path, n, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    np.savez(
        path,
        states=rng.random((n, 8, 8, 16), dtype=np.float32),
        policy_indices=np.zeros(n, dtype=np.int64),
        policy_probs=np.ones(n, dtype=np.float32),
        policy_row_ptr=np.arange(n + 1, dtype=np.int64),
        values=np.zeros(n, dtype=np.float32),
    )


def _build_tree(root, spec):
    """spec: {iteration: rows} with a single shard per iteration."""
    import os

    for it, rows in spec.items():
        d = os.path.join(root, "datasets", f"iter{it}")
        os.makedirs(d, exist_ok=True)
        _write_shard(os.path.join(d, "shard_0.npz"), rows, seed=it)


def _fake_cfg(**training):
    from config import DataSettings

    class _T:
        max_replay_positions = 15000
        replay_generation_aware = False
        replay_recent_generation_count = 0
        replay_per_generation_positions = 0
        replay_hard_max_positions = 250000
        replay_selection_seed = 0
        replay_allow_above_hard_max = False
        replay_generation_fallback_legacy = False

    for k, v in training.items():
        setattr(_T, k, v)

    class _Cfg:
        training = _T()
        data = DataSettings()

    return _Cfg()


def _use_cfg(monkeypatch, cfg):
    import config as config_module

    monkeypatch.setattr(config_module, "load_config", lambda *a, **k: cfg)


def test_load_some_previous_games_dispatches_generation_aware(monkeypatch):
    from beta_chess import data_loader as dl

    cfg = _fake_cfg(max_replay_positions=12345, replay_generation_aware=True)
    _use_cfg(monkeypatch, cfg)
    calls = {}

    def _fake(iteration, cfg_, max_replay, prov):
        calls["args"] = (iteration, max_replay)
        return ("GENERATION_AWARE", 2)

    monkeypatch.setattr(dl, "_load_replay_generation_aware", _fake)
    assert dl.load_some_previous_games(7) == "GENERATION_AWARE"
    assert calls["args"] == (7, 12345)


def test_load_some_previous_games_legacy_default(monkeypatch, tmp_path):
    from beta_chess import data_loader as dl

    cfg = _fake_cfg(max_replay_positions=15000, replay_generation_aware=False)
    _use_cfg(monkeypatch, cfg)
    called = {"gen": False}

    def _fake(*a, **k):
        called["gen"] = True
        return ("GEN", 1)

    monkeypatch.setattr(dl, "_load_replay_generation_aware", _fake)
    monkeypatch.chdir(tmp_path)  # no datasets/ dirs -> legacy loop returns None
    assert dl.load_some_previous_games(3) is None
    assert called["gen"] is False


def test_generation_aware_loader_respects_horizon(monkeypatch, tmp_path):
    from beta_chess import data_loader as dl

    _build_tree(str(tmp_path), {13: 3, 12: 2, 11: 5})
    cfg = _fake_cfg(
        replay_generation_aware=True,
        replay_recent_generation_count=2,
        max_replay_positions=1000,
    )
    _use_cfg(monkeypatch, cfg)
    monkeypatch.chdir(tmp_path)
    cd = dl.load_some_previous_games(13)
    assert len(cd) == 5  # generations 13 (3) + 12 (2) only


def test_generation_aware_loader_respects_global_cap(monkeypatch, tmp_path):
    from beta_chess import data_loader as dl

    _build_tree(str(tmp_path), {13: 3, 12: 2, 11: 5})
    cfg = _fake_cfg(
        replay_generation_aware=True,
        replay_recent_generation_count=3,
        max_replay_positions=4,  # hard cap below the 10 available rows
    )
    _use_cfg(monkeypatch, cfg)
    monkeypatch.chdir(tmp_path)
    cd = dl.load_some_previous_games(13)
    assert len(cd) == 4


def test_generation_aware_loader_seeded_determinism(monkeypatch, tmp_path):
    from beta_chess import data_loader as dl

    _build_tree(str(tmp_path), {13: 5})
    cfg = _fake_cfg(
        replay_generation_aware=True,
        replay_recent_generation_count=1,
        replay_per_generation_positions=3,  # forces within-generation subsampling
        max_replay_positions=1000,
        replay_selection_seed=1234,
    )
    _use_cfg(monkeypatch, cfg)
    monkeypatch.chdir(tmp_path)
    a = dl.load_some_previous_games(13)
    b = dl.load_some_previous_games(13)
    assert len(a) == 3 == len(b)
    assert (a.states == b.states).all()


def test_generation_aware_no_generations_fails_closed(monkeypatch, tmp_path):
    from beta_chess import data_loader as dl

    cfg = _fake_cfg(replay_generation_aware=True, replay_recent_generation_count=4, max_replay_positions=1000)
    _use_cfg(monkeypatch, cfg)
    monkeypatch.chdir(tmp_path)
    import pytest

    with pytest.raises(RuntimeError):
        dl.load_some_previous_games(13)


def test_generation_aware_fallback_legacy_allows_empty(monkeypatch, tmp_path):
    from beta_chess import data_loader as dl

    cfg = _fake_cfg(
        replay_generation_aware=True,
        replay_recent_generation_count=4,
        max_replay_positions=1000,
        replay_generation_fallback_legacy=True,
    )
    _use_cfg(monkeypatch, cfg)
    monkeypatch.chdir(tmp_path)
    assert dl.load_some_previous_games(13) is None


def test_config_validation_rejects_bad_replay_settings(tmp_path):
    import json

    import config as config_module

    def _write(training_extra):
        p = tmp_path / "settings.json"
        payload = {
            "general": {},
            "mcts": {"max_positions_per_game": 0},
            "training": {"input_channels": 16, **training_extra},
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    saved = config_module._config

    def _load(training_extra):
        config_module._config = None
        try:
            return config_module.load_config(_write(training_extra))
        finally:
            config_module._config = saved

    import pytest

    # generation-aware requires a positive horizon
    with pytest.raises(ValueError):
        _load({"replay_generation_aware": True, "replay_recent_generation_count": 0, "max_replay_positions": 1000})
    # cap above the ceiling without the explicit override fails closed
    with pytest.raises(ValueError):
        _load({"max_replay_positions": 300000, "replay_hard_max_positions": 250000})
    # explicit override is accepted
    cfg = _load(
        {"max_replay_positions": 300000, "replay_hard_max_positions": 250000, "replay_allow_above_hard_max": True}
    )
    assert cfg.training.max_replay_positions == 300000
    # a valid 4-generation configuration loads
    cfg2 = _load(
        {
            "replay_generation_aware": True,
            "replay_recent_generation_count": 4,
            "max_replay_positions": 244496,
            "replay_hard_max_positions": 250000,
            "replay_selection_seed": 7,
        }
    )
    assert cfg2.training.replay_recent_generation_count == 4
    assert cfg2.training.max_replay_positions == 244496
