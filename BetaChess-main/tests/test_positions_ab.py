"""Position-sampling A/B component tests (no GPU required)."""

import json
import os

import pytest

from search.mcts import _evenly_spaced_keep, _keep_within_game

# ---------------------------------------------------------------------------
# evenly_spaced_v1 selector
# ---------------------------------------------------------------------------


class TestEvenlySpacedKeepTests:
    def test_keeps_all_when_cap_at_or_below_row_count(self):
        assert _evenly_spaced_keep(5, 0) == [0, 1, 2, 3, 4]
        assert _evenly_spaced_keep(5, 5) == [0, 1, 2, 3, 4]
        assert _evenly_spaced_keep(5, 40) == [0, 1, 2, 3, 4]

    def test_caps_to_requested_count(self):
        assert len(_evenly_spaced_keep(70, 40)) == 40
        assert len(_evenly_spaced_keep(66, 40)) == 40

    def test_endpoints_inclusive_and_ordered(self):
        idx = _evenly_spaced_keep(70, 40)
        assert idx[0] == 0
        assert idx[-1] == 69
        assert idx == sorted(idx)
        assert len(set(idx)) == len(idx)

    def test_deterministic(self):
        assert _evenly_spaced_keep(73, 40) == _evenly_spaced_keep(73, 40)

    def test_spans_whole_game(self):
        assert max(_evenly_spaced_keep(73, 40)) == 72
        assert min(_evenly_spaced_keep(73, 40)) == 0

    def test_degenerate_cases(self):
        assert _evenly_spaced_keep(1, 40) == [0]
        assert _evenly_spaced_keep(70, 1) == [0]
        assert _evenly_spaced_keep(2, 1) == [0]

    def test_keep_within_game_preserves_order_and_rows(self):
        game = list(range(70))
        kept = _keep_within_game(game, 40)
        assert kept == [game[i] for i in _evenly_spaced_keep(70, 40)]
        assert _keep_within_game(game, 0) is game  # production path untouched
        assert _keep_within_game(game, None) is game

    def test_value_semantics_unchanged_by_sampling(self):
        # Rows carry (ply) only here; dropping rows must never duplicate/reorder.
        game = [f"ply{i}" for i in range(73)]
        kept = _keep_within_game(game, 40)
        assert len(kept) == 40
        assert kept[0] == "ply0" and kept[-1] == "ply72"

    @pytest.mark.parametrize(
        "n", [0, 1, 2, 39, 40, 41, 42, 69, 70, 71, 100, 101, 1000]
    )
    def test_full_invariant_matrix(self, n):
        """Reviewer matrix: lengths below/equal/above the 40 cap."""
        k = 40
        idx = _evenly_spaced_keep(n, k)
        if n <= k:
            assert idx == list(range(n))
            return
        assert len(idx) == k
        assert idx[0] == 0 and idx[-1] == n - 1
        assert all(a < b for a, b in zip(idx, idx[1:], strict=False))  # STRICTLY increasing
        assert len(set(idx)) == len(idx)  # unique
        assert _evenly_spaced_keep(n, k) == idx  # stable across calls

    def test_sampled_shard_csr_invariants(self, tmp_path):
        """Row selection must never misalign the sparse CSR policy triple."""
        import numpy as np

        from search.mcts_legacy import save_as_npz

        n = 73
        rows = []
        for i in range(n):
            support = 1 + (i % 9)  # 1..9 nonzero actions per row
            idx = np.arange(support, dtype=np.int64)
            probs = np.full(support, 1.0 / support, dtype=np.float32)
            policy = np.zeros(4672, dtype=np.float32)
            policy[idx] = probs
            rows.append(
                {
                    "state": np.full((16, 8, 8), float(i % 3), dtype=np.float32),
                    "policy": policy,
                    "value": 1.0 if i % 2 == 0 else -1.0,
                    "q_value": float(i) / 100.0,
                    "moves_left": (n - i) / float(n),
                }
            )
        full_path = save_as_npz([rows], cpu=0, iteration=1, output_dir=str(tmp_path), suffix="_full")
        kept = _evenly_spaced_keep(n, 40)
        selected = [rows[i] for i in kept]
        sel_path = save_as_npz([selected], cpu=0, iteration=1, output_dir=str(tmp_path), suffix="_sel")

        full = np.load(full_path)
        sel = np.load(sel_path)
        assert sel["states"].shape[0] == 40
        assert sel["sources"].shape[0] == 40
        assert sel["values"].shape[0] == 40
        row_ptr = sel["policy_row_ptr"]
        assert row_ptr.shape[0] == 41  # selected_rows + 1
        assert row_ptr[0] == 0
        assert row_ptr[-1] == len(sel["policy_indices"]) == len(sel["policy_probs"])
        assert np.all(np.isfinite(sel["policy_probs"]))

        # Per-row alignment with the FULL save: state, value, and CSR slice match.
        frow_ptr = full["policy_row_ptr"]
        for j, src_i in enumerate(kept):
            assert np.array_equal(sel["states"][j], full["states"][src_i])
            assert float(sel["values"][j]) == float(full["values"][src_i])
            s0, s1 = int(row_ptr[j]), int(row_ptr[j + 1])
            f0, f1 = int(frow_ptr[src_i]), int(frow_ptr[src_i + 1])
            assert np.array_equal(sel["policy_indices"][s0:s1], full["policy_indices"][f0:f1])
            assert np.allclose(sel["policy_probs"][s0:s1], full["policy_probs"][f0:f1])
        # Sampled policy mass sums to 1 per row (targets, not softmax outputs).
        for j in range(40):
            assert abs(float(np.sum(sel["policy_probs"][row_ptr[j]:row_ptr[j + 1]])) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Content-addressed anchor copy + fail-closed verification
# ---------------------------------------------------------------------------


@pytest.fixture()
def anchor_tmp(monkeypatch, tmp_path):
    from beta_chess import checkpoint as ck

    anchors_dir = os.path.join(tmp_path, "anchors")
    monkeypatch.setattr(ck, "ANCHORS_DIR", anchors_dir)
    monkeypatch.setattr(ck, "ANCHORS_MANIFEST", os.path.join(anchors_dir, "anchors.json"))
    os.makedirs(anchors_dir, exist_ok=True)
    return ck, anchors_dir, tmp_path


def test_anchor_copy_verify_idempotent(anchor_tmp):
    ck, anchors_dir, tmp_path = anchor_tmp
    source = os.path.join(tmp_path, "net.pth.tar")
    with open(source, "wb") as f:
        f.write(b"weights-v1" * 1000)
    entry = ck.anchor_existing_checkpoint(source, "ab_base", role="position_sampling_ab_common_anchor")
    assert entry["role"] == "position_sampling_ab_common_anchor"
    assert entry["sha256"] == ck.sha256_file(source)
    assert os.path.exists(entry["path"])
    assert os.path.dirname(entry["path"].replace("/", os.sep)) == anchors_dir
    assert ck.verify_checkpoint_sha256(entry["path"], entry["sha256"], tag="anchor")
    anchor_path = entry["path"]

    # Idempotent re-anchor with identical content: same file, no duplicate.
    entry2 = ck.anchor_existing_checkpoint(source, "ab_base")
    assert entry2["path"] == anchor_path
    assert len([f for f in os.listdir(anchors_dir) if f.endswith(".pth.tar")]) == 1

    # get_anchor resolves the manifest entry.
    assert ck.get_anchor("ab_base")["sha256"] == entry["sha256"]


def test_anchor_different_content_never_overwrites(anchor_tmp):
    ck, anchors_dir, tmp_path = anchor_tmp
    v1 = os.path.join(tmp_path, "v1.pth.tar")
    v2 = os.path.join(tmp_path, "v2.pth.tar")
    with open(v1, "wb") as f:
        f.write(b"one")
    with open(v2, "wb") as f:
        f.write(b"two")
    e1 = ck.anchor_existing_checkpoint(v1, "same_name")
    e2 = ck.anchor_existing_checkpoint(v2, "same_name")
    assert e1["path"] != e2["path"]
    assert os.path.exists(e1["path"]) and os.path.exists(e2["path"])
    assert ck.sha256_file(e1["path"]) == ck.sha256_file(v1)
    assert ck.sha256_file(e2["path"]) == ck.sha256_file(v2)
    assert ck.get_anchor("same_name")["sha256"] == ck.sha256_file(v2)


def test_verify_checkpoint_sha256_fails_closed(anchor_tmp):
    ck, anchors_dir, tmp_path = anchor_tmp
    good = os.path.join(tmp_path, "good.pth.tar")
    with open(good, "wb") as f:
        f.write(b"content")
    digest = ck.sha256_file(good)
    assert ck.verify_checkpoint_sha256(good, digest, tag="x") is True
    assert ck.verify_checkpoint_sha256(good, "0" * 64, tag="x") is False
    assert ck.verify_checkpoint_sha256(os.path.join(tmp_path, "missing.pth.tar"), digest, tag="x") is False


# ---------------------------------------------------------------------------
# A/B driver: interleaved pending order recomputed from evidence
# ---------------------------------------------------------------------------


def _fake_arm_manifest(exp, arm_id, verified_depths):
    path = os.path.join(exp, arm_id, "arm_manifest.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    depths = [
        {"depth": d, "global_iteration": 235 + d, "verified": True}
        for d in verified_depths
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"arm_id": arm_id, "depths": depths}, f)


def test_pending_order_is_interleaved_by_depth(tmp_path):
    from tools.run_positions_ab import ARM_ORDER, _plan_pending

    exp = str(tmp_path)
    _fake_arm_manifest(exp, ARM_ORDER[0], [])
    _fake_arm_manifest(exp, ARM_ORDER[1], [])
    pending = _plan_pending(exp, depths=3)
    assert pending == [
        (ARM_ORDER[0], 1),
        (ARM_ORDER[1], 1),
        (ARM_ORDER[0], 2),
        (ARM_ORDER[1], 2),
        (ARM_ORDER[0], 3),
        (ARM_ORDER[1], 3),
    ]


def test_pending_resumes_from_partial_evidence(tmp_path):
    from tools.run_positions_ab import ARM_ORDER, _plan_pending

    exp = str(tmp_path)
    _fake_arm_manifest(exp, ARM_ORDER[0], [1])  # control depth 1 done
    _fake_arm_manifest(exp, ARM_ORDER[1], [])   # candidate untouched
    pending = _plan_pending(exp, depths=5)
    assert pending[0] == (ARM_ORDER[1], 1)  # interleave picks the missing arm first
    assert (ARM_ORDER[0], 2) in pending


def test_recipe_fields_config_and_env_override():
    import os

    from config import MCTSSettings, load_config
    from search.mcts_legacy import _mcts_params

    cfg = load_config()
    assert cfg.mcts.max_positions_per_game == 0
    assert _mcts_params(cfg)["max_positions_per_game"] == 0
    # Missing key == explicit 0: the dataclass default is the disabled value.
    assert MCTSSettings().max_positions_per_game == 0
    assert MCTSSettings(max_positions_per_game=0).max_positions_per_game == 0
    old = os.environ.get("BETACHESS_MAX_POSITIONS_PER_GAME")
    try:
        os.environ["BETACHESS_MAX_POSITIONS_PER_GAME"] = "40"
        assert _mcts_params(cfg)["max_positions_per_game"] == 40
        os.environ["BETACHESS_MAX_POSITIONS_PER_GAME"] = "-1"
        with pytest.raises(ValueError):
            _mcts_params(cfg)
    finally:
        if old is None:
            os.environ.pop("BETACHESS_MAX_POSITIONS_PER_GAME", None)
        else:
            os.environ["BETACHESS_MAX_POSITIONS_PER_GAME"] = old


def test_negative_cap_rejected_by_config_loader(tmp_path):
    """Values below zero must fail configuration validation, not silently run."""
    import config as config_module

    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        json.dumps(
            {
                "general": {},
                "mcts": {"max_positions_per_game": -5},
                "training": {"input_channels": 16},
            }
        ),
        encoding="utf-8",
    )
    saved = config_module._config
    config_module._config = None
    try:
        with pytest.raises(ValueError):
            config_module.load_config(cfg_path)
    finally:
        config_module._config = saved


def test_zero_cap_preserves_every_row_in_source_order():
    from search.mcts import _keep_within_game

    game = [f"row{i}" for i in range(73)]
    kept = _keep_within_game(game, 0)
    assert kept == game  # disabled path: identical rows, identical order
    # The source list is never mutated by the enabled (40) sampling path.
    original = list(game)
    sampled = _keep_within_game(game, 40)
    assert game == original
    assert sampled != game  # a NEW row-filtered list, not an in-place change


def test_sampling_identity_constants_and_audit():
    from search.mcts import (
        POSITION_SAMPLING_MODE,
        POSITION_SAMPLING_VERSION,
        _evenly_spaced_keep,
    )
    from tools.run_positions_ab import _sampling_audit

    assert POSITION_SAMPLING_MODE == "evenly_spaced_v1"
    assert POSITION_SAMPLING_VERSION == 1
    # The audit that names the selector is a fixed implementation constant so a
    # future refactor cannot silently change what a recorded result means.
    a40 = _sampling_audit(40)
    assert a40["enabled"] is True
    assert a40["positions_per_game_limit"] == 40
    assert a40["position_sampling_mode"] == "evenly_spaced_v1"
    assert a40["position_sampling_algorithm_version"] == POSITION_SAMPLING_VERSION
    a0 = _sampling_audit(0)
    assert a0["enabled"] is False
    assert a0["position_sampling_mode"] == "all_plies"
    assert a0["retains_all_rows_when_zero"] is True
    # And the selector itself matches that named identity for a canonical case.
    assert _evenly_spaced_keep(70, 40)[0] == 0
    assert _evenly_spaced_keep(70, 40)[-1] == 69


# ---------------------------------------------------------------------------
# Arm-root scaffolding integration (junctions + hardlinks) in a sandbox
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "nt", reason="junction semantics are Windows-specific")
def test_build_arm_root_mirrors_and_seeds(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    # Fake production tree: a code file, an external dataset dir, a lichess
    # pool with shards + frozen shard state, and a recent replay dir.
    prod = tmp_path / "prod"
    (prod / "datasets" / "human_antichess_strict").mkdir(parents=True)
    (prod / "datasets" / "watkins").mkdir(parents=True)
    (prod / "datasets" / "iter235").mkdir(parents=True)
    (prod / "config.py").write_text("FAKE_CONFIG = True\n", encoding="utf-8")
    (prod / "settings.json").write_text("{}", encoding="utf-8")
    for i in range(3):
        shard = prod / "datasets" / "human_antichess_strict" / f"human_shard_{i:06d}.npz"
        shard.write_bytes(b"shard" + str(i).encode())
    (prod / "datasets" / "human_antichess_strict" / "_shard_state.json").write_text(
        json.dumps({"consumed_shards": 0, "shard_order": [0, 1, 2], "total_shards": 3}), encoding="utf-8"
    )
    (prod / "datasets" / "iter235" / "shard.npz").write_bytes(b"replay")
    (prod / "datasets" / "watkins" / "book_positions.jsonl").write_bytes(b"{}")

    exp = tmp_path / "exp"
    monkeypatch.setattr(ab, "ROOT", str(prod))  # arm mirrors this code root
    monkeypatch.setattr(ab, "EXP_BASE", str(exp))
    anchor_path = str(prod / "anchor.pth.tar")
    with open(anchor_path, "wb") as f:
        f.write(b"anchor-weights")
    anchor_sha = ab._file_sha256(anchor_path)
    anchor = {"path": anchor_path, "sha256": anchor_sha}

    fm = ab._freeze_input_manifest(str(prod / "datasets"))
    manifest = {
        "recipe": {"start_global": 236, "depths": 1, "games": 10, "max_positions": 1000},
        "input_manifest": fm,
        "anchor": anchor,
    }
    for arm_id in ab.ARM_ORDER:
        ab._build_arm_root(str(exp), arm_id, manifest, anchor, str(prod / "datasets"))

    for arm_id in ab.ARM_ORDER:
        arm = str(exp / arm_id)
        assert os.path.isdir(os.path.join(arm, "datasets"))
        assert os.path.isdir(os.path.join(arm, "datasets", "watkins"))
        assert os.path.isdir(os.path.join(arm, "datasets", "iter235"))
        human = os.path.join(arm, "datasets", "human_antichess_strict")
        assert all(
            os.path.exists(os.path.join(human, f"human_shard_{i:06d}.npz")) for i in range(3)
        )
        # mirrored bytes match the frozen lichess pool source
        src_shard = os.path.join(str(prod), "datasets", "human_antichess_strict", "human_shard_000000.npz")
        dst_shard = os.path.join(human, "human_shard_000000.npz")
        with open(dst_shard, "rb") as f_dst, open(src_shard, "rb") as f_src:
            assert f_dst.read() == f_src.read()
        seed = os.path.join(arm, "model_data", "current_net_b8c128_iter236.pth.tar")
        assert os.path.exists(seed)
        assert ab._file_sha256(seed) == anchor_sha
        with open(os.path.join(arm, "arm_manifest.json"), encoding="utf-8") as f:
            am = json.load(f)
        assert am["anchor_sha256"] == anchor_sha
        sampling = am["sampling"]
        knob = ab.ARM_KNOB[arm_id]
        assert sampling["positions_per_game_limit"] == knob
        assert sampling["enabled"] is (knob > 0)
        assert sampling["position_sampling_mode"] == ("evenly_spaced_v1" if knob > 0 else "all_plies")
        assert sampling["position_sampling_algorithm_version"] == 1


# ---------------------------------------------------------------------------
# Hardening: evaluator identity, write-root junction escape, production guard
# ---------------------------------------------------------------------------


def test_eval_require_sha256_fails_closed(tmp_path):
    from tools.run_positions_ab_eval import _require_sha256, _sha256_file

    p = tmp_path / "ckpt.pth.tar"
    p.write_bytes(b"weights")
    digest = _sha256_file(str(p))
    _require_sha256(str(p), digest, "candidate")  # ok path
    with pytest.raises(SystemExit):
        _require_sha256(str(p), "0" * 64, "candidate")  # wrong hash -> refuse


@pytest.mark.skipif(os.name != "nt", reason="junction semantics are Windows-specific")
def test_write_root_refuses_junction_escape(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    exp = tmp_path / "exp"
    arm = exp / "control_all_positions"
    (arm / "model_data").mkdir(parents=True)
    (arm / "datasets").mkdir(parents=True)
    prod_iter = tmp_path / "prod_datasets" / "iter236"
    prod_iter.mkdir(parents=True)
    (prod_iter / "existing.npz").write_bytes(b"x")
    monkeypatch.setattr(ab, "ROOT", str(tmp_path / "prod_datasets"))
    # Simulate a junctioned (redirected) writable iteration dir into production.
    junction = arm / "datasets" / "iter236"
    subprocess_ok = ab._junction_dir(str(junction), str(prod_iter))
    assert subprocess_ok
    with pytest.raises(SystemExit):
        ab._check_arm_write_roots(str(exp), str(arm), 236)
    # And a clean (non-junctioned, arm-local) iteration dir passes.
    real = arm / "datasets" / "iter237"
    real.mkdir()
    ab._check_arm_write_roots(str(exp), str(arm), 237)


def test_production_snapshot_detects_tamper(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    prod = tmp_path / "prodroot"
    prod.mkdir()
    (prod / "settings.json").write_text('{"a": 1}', encoding="utf-8")
    (prod / "training_checkpoint.json").write_text("{}", encoding="utf-8")
    (prod / "book_validation_dashboard.jsonl").write_text("line\n", encoding="utf-8")
    monkeypatch.setattr(ab, "ROOT", str(prod))
    snapshot = ab._production_snapshot()
    assert ab._verify_production_untouched({"production_snapshot": snapshot}) == []
    # tamper a production jsonl -> diff detected
    (prod / "book_validation_dashboard.jsonl").write_text("line2\n", encoding="utf-8")
    diffs = ab._verify_production_untouched({"production_snapshot": snapshot})
    assert any("top_files:book_validation_dashboard.jsonl" in d for d in diffs)
    # missing snapshot -> explicit refusal
    assert any("no production_snapshot" in d for d in ab._verify_production_untouched({}))


def test_quick_production_check_matches_unchanged(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    prod = tmp_path / "prodroot"
    prod.mkdir()
    (prod / "settings.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ab, "ROOT", str(prod))
    manifest = {"production_snapshot": ab._production_snapshot()}
    assert ab._quick_production_check(manifest) == []


# ---------------------------------------------------------------------------
# Driver-owned gradient audit: env construction, distinct sinks, preflight
# ---------------------------------------------------------------------------


def test_arm_child_env_required_overrides_base(tmp_path):
    from tools import run_positions_ab as ab

    path = str(tmp_path / "sample40_evenly_spaced" / "gradient_audit.jsonl")
    for base in (
        {},  # absent
        {"BETACHESS_GRADIENT_AUDIT": "0"},  # explicitly disabled
        {"BETACHESS_GRADIENT_AUDIT": "maybe"},  # malformed
        {"BETACHESS_GRADIENT_AUDIT": "0", "BETACHESS_GRADIENT_AUDIT_OUT": "junk.jsonl"},
    ):
        env = ab._arm_child_env(ab.CANDIDATE, base, "required", path)
        assert env["BETACHESS_GRADIENT_AUDIT"] == "1"  # driver overrides base
        assert env["BETACHESS_GRADIENT_AUDIT_OUT"] == path
        assert env["BETACHESS_MAX_POSITIONS_PER_GAME"] == "40"


def test_arm_child_env_off_disables_audit():
    from tools import run_positions_ab as ab

    base = {"BETACHESS_GRADIENT_AUDIT": "1", "BETACHESS_GRADIENT_AUDIT_OUT": "old.jsonl"}
    env = ab._arm_child_env(ab.CONTROL, base, "off")
    assert env["BETACHESS_GRADIENT_AUDIT"] == "0"
    assert "BETACHESS_GRADIENT_AUDIT_OUT" not in env
    assert env["BETACHESS_MAX_POSITIONS_PER_GAME"] == "0"


def test_gradient_audit_paths_are_distinct(tmp_path):
    from tools import run_positions_ab as ab

    paths = ab._gradient_audit_paths(str(tmp_path))
    assert set(paths) == set(ab.ARM_ORDER)
    assert len(set(paths.values())) == len(ab.ARM_ORDER)
    assert paths[ab.CANDIDATE] == os.path.join(str(tmp_path), ab.CANDIDATE, "gradient_audit.jsonl")


def test_resolve_audit_mode_legacy_defaults_off_and_audited_required():
    from tools import run_positions_ab as ab

    legacy = {}
    assert ab._resolve_audit_mode(legacy, "inherit") == "off"
    assert ab._resolve_audit_mode(legacy, "required") == "required"
    assert ab._resolve_audit_mode(legacy, "off") == "off"

    audited = {"observability": {"gradient_audit": {"required": True}}}
    assert ab._resolve_audit_mode(audited, "inherit") == "required"
    assert ab._resolve_audit_mode(audited, "required") == "required"
    with pytest.raises(SystemExit):
        ab._resolve_audit_mode(audited, "off")  # fail closed


def test_preflight_gradient_audit_real_success(tmp_path):
    from tools import run_positions_ab as ab

    paths = ab._gradient_audit_paths(str(tmp_path))
    env_by_arm = {a: ab._arm_child_env(a, dict(os.environ), "required", paths[a]) for a in ab.ARM_ORDER}
    assert ab._preflight_gradient_audit(env_by_arm, paths) == []


def test_preflight_gradient_audit_fails_when_child_reports_disabled(tmp_path):
    from tools import run_positions_ab as ab

    paths = ab._gradient_audit_paths(str(tmp_path))
    # Off-mode env: child will report enabled() == False.
    env_by_arm = {a: ab._arm_child_env(a, dict(os.environ), "off") for a in ab.ARM_ORDER}
    diffs = ab._preflight_gradient_audit(env_by_arm, paths)
    assert diffs
    assert any("enabled() is false" in d or "trainer._GRADIENT_AUDIT_ENABLED is false" in d for d in diffs)


def test_preflight_gradient_audit_fails_when_sink_unwritable(tmp_path):
    from tools import run_positions_ab as ab

    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir", encoding="utf-8")
    paths = {a: str(blocker / a / "gradient_audit.jsonl") for a in ab.ARM_ORDER}
    env_by_arm = {a: ab._arm_child_env(a, dict(os.environ), "required", paths[a]) for a in ab.ARM_ORDER}
    diffs = ab._preflight_gradient_audit(env_by_arm, paths)
    assert diffs
    assert any("not writable" in d for d in diffs)


def test_preflight_gradient_audit_rejects_duplicate_paths(tmp_path):
    from tools import run_positions_ab as ab

    shared = str(tmp_path / "gradient_audit.jsonl")
    paths = dict.fromkeys(ab.ARM_ORDER, shared)
    env_by_arm = {a: ab._arm_child_env(a, {}, "required", shared) for a in ab.ARM_ORDER}
    diffs = ab._preflight_gradient_audit(env_by_arm, paths, runner=lambda exe, env: {"ok": True})
    assert any("not distinct" in d for d in diffs)


def test_preflight_gradient_audit_import_failure_is_reported(tmp_path):
    from tools import run_positions_ab as ab

    paths = ab._gradient_audit_paths(str(tmp_path))
    env_by_arm = {a: ab._arm_child_env(a, {}, "required", paths[a]) for a in ab.ARM_ORDER}
    fake = lambda exe, env: {"ok": False, "reasons": ["gradient_audit import failed: boom"]}  # noqa: E731
    diffs = ab._preflight_gradient_audit(env_by_arm, paths, runner=fake)
    assert any("import failed" in d for d in diffs)


def test_command_run_cannot_launch_when_preflight_fails(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    exp = tmp_path / "exp"
    (exp / ab.CONTROL).mkdir(parents=True)
    (exp / ab.CANDIDATE).mkdir(parents=True)
    manifest = {
        "anchor": {"path": "a.pth.tar", "sha256": "0" * 64},
        "recipe": {"start_global": 236, "depths": 20, "games": 1000, "max_positions": 250000},
        "observability": {"gradient_audit": {"required": True}},
    }
    (exp / "experiment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for arm in ab.ARM_ORDER:
        (exp / arm / "arm_manifest.json").write_text(json.dumps({"arm_id": arm, "depths": []}), encoding="utf-8")

    launched = []
    monkeypatch.setattr(ab, "_preflight_gradient_audit", lambda envs, paths: ["boom: audit disabled"])
    monkeypatch.setattr(ab, "_run_one_depth", lambda *a, **k: launched.append((a, k)) or {"exit_code": 0})

    import argparse

    rc = ab._command_run(argparse.Namespace(exp=str(exp), depths=20, gradient_audit="inherit"))
    assert rc == 1
    assert launched == []  # no worker launched
    assert (exp / "extension_c20" / "FAILED_MISSING_GRADIENT_AUDIT.json").exists()


def test_command_extend_refuses_when_source_depths_missing(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    src = tmp_path / "src"
    (src / ab.CONTROL).mkdir(parents=True)
    (src / ab.CANDIDATE).mkdir(parents=True)
    src_manifest = {"anchor": {"path": "a", "sha256": "0" * 64}, "recipe": {"start_global": 236, "depths": 10}}
    (src / "experiment_manifest.json").write_text(json.dumps(src_manifest), encoding="utf-8")
    # No verified depths recorded -> extend must refuse.
    for arm in ab.ARM_ORDER:
        (src / arm / "arm_manifest.json").write_text(json.dumps({"arm_id": arm, "depths": []}), encoding="utf-8")

    import argparse

    monkeypatch.setattr(ab, "EXP_BASE", str(tmp_path / "experiments"))
    args = argparse.Namespace(
        from_exp=str(src), run_id="audited_c20", from_depth=10, depths=20,
        expect_sample40_c10_sha=None, expect_control_c10_sha=None,
    )
    with pytest.raises(SystemExit):
        ab._command_extend(args)
