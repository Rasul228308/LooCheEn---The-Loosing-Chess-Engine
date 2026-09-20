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


def test_load_some_previous_games_dispatches_generation_aware(monkeypatch):
    import config as config_module
    from beta_chess import data_loader as dl

    class _T:
        max_replay_positions = 12345
        replay_generation_aware = True
        replay_per_generation_positions = 4000
        replay_target_generations = 4

    class _Cfg:
        training = _T()

    calls = {}

    def _fake(iteration, cfg, max_replay, prov):
        calls["args"] = (iteration, max_replay)
        return "GENERATION_AWARE"

    monkeypatch.setattr(dl, "_load_replay_generation_aware", _fake)
    monkeypatch.setattr(config_module, "load_config", lambda: _Cfg())
    assert dl.load_some_previous_games(7) == "GENERATION_AWARE"
    assert calls["args"] == (7, 12345)


def test_load_some_previous_games_legacy_default(monkeypatch, tmp_path):
    import config as config_module
    from beta_chess import data_loader as dl

    class _T:
        max_replay_positions = 15000
        replay_generation_aware = False

    class _Cfg:
        training = _T()

    called = {"gen": False}

    def _fake(*a, **k):
        called["gen"] = True
        return "GEN"

    monkeypatch.setattr(dl, "_load_replay_generation_aware", _fake)
    monkeypatch.setattr(config_module, "load_config", lambda: _Cfg())
    monkeypatch.chdir(tmp_path)  # no datasets/ dirs -> legacy loop returns None
    assert dl.load_some_previous_games(3) is None
    assert called["gen"] is False
