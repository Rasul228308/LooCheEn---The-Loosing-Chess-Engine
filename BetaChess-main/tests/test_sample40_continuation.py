"""sample40 monitored-continuation driver component tests (no GPU required).

Covers the pure scheduling/evidence/gate/verification logic in
``tools/run_sample40_continuation.py``. The real ``prepare``/``run`` subprocess
paths (GPU training) are exercised by the disposable smoke run, not here.
"""

import json
import os

import pytest

from tools import run_sample40_continuation as cont


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


class TestCadenceTests:
    def test_cadence_scheduling(self):
        c5 = cont.cadence_for_depth(5)
        assert c5 == {"light_report": True, "full_block": False, "decision": False}
        c10 = cont.cadence_for_depth(10)
        assert c10 == {"light_report": False, "full_block": True, "decision": True}
        c6 = cont.cadence_for_depth(6)
        assert c6 == {"light_report": False, "full_block": False, "decision": False}
        c20 = cont.cadence_for_depth(20)
        assert c20["full_block"] is True and c20["light_report"] is False

    def test_block_boundaries(self):
        assert cont.block_for_depth(1) == 1
        assert cont.block_for_depth(10) == 1
        assert cont.block_for_depth(11) == 2
        assert cont.block_for_depth(60) == 6
        assert list(cont._block_depths(2)) == [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]


class TestEvidenceReadersTests:
    def _arm(self, tmp_path):
        arm = tmp_path / "exp" / cont.ARM_ID
        arm.mkdir(parents=True)
        return str(arm)

    def test_latest_book_row_picks_last_match(self, tmp_path):
        arm = self._arm(tmp_path)
        _write_jsonl(
            os.path.join(arm, "book_validation_dashboard.jsonl"),
            [
                {"ckpt": "x_iter10.pth.tar", "value_accuracy": 0.8},
                {"ckpt": "x_iter10.pth.tar", "value_accuracy": 0.83},
                {"ckpt": "x_iter11.pth.tar", "value_accuracy": 0.9},
            ],
        )
        row = cont._latest_book_row(arm, "x_iter10.pth.tar")
        assert row["value_accuracy"] == 0.83
        assert cont._latest_book_row(arm, "missing.pth.tar") is None

    def test_suite_rows_filtered_by_hash(self, tmp_path):
        arm = self._arm(tmp_path)
        _write_jsonl(
            os.path.join(arm, "search_quality_dashboard.jsonl"),
            [
                {
                    "candidate_checkpoint_hash": "aaa",
                    "policy_ce": 1.0,
                    "top1_overlap": 0.4,
                },
                {
                    "candidate_checkpoint_hash": "bbb",
                    "policy_ce": 2.0,
                    "top1_overlap": 0.5,
                },
                {
                    "candidate_checkpoint_hash": "aaa",
                    "policy_ce": 3.0,
                    "top1_overlap": 0.6,
                },
            ],
        )
        rows = cont._suite_rows_for_hash(arm, "aaa")
        assert len(rows) == 2
        means = cont._suite_means_for_hash(arm, "aaa")
        assert means["policy_ce"] == 2.0
        assert means["top1_overlap"] == 0.5
        assert cont._suite_rows_for_hash(arm, "zzz") == []

    def test_holdout_row(self, tmp_path):
        arm = self._arm(tmp_path)
        _write_jsonl(
            os.path.join(arm, "holdout_diagnostic.jsonl"),
            [
                {"candidate_hash": "aaa", "policy": {"ce": 1.0}},
                {"candidate_hash": "bbb", "policy": {"ce": 2.0}},
            ],
        )
        assert cont._latest_holdout_row(arm, "bbb")["policy"]["ce"] == 2.0
        assert cont._latest_holdout_row(arm, "nope") is None


class TestSamplingAuditTests:
    def _arm(self, tmp_path):
        arm = tmp_path / "exp" / cont.ARM_ID
        arm.mkdir(parents=True)
        return str(arm)

    def _perf(self, arm, iteration, knob, positions, kept, reads=300, games=8):
        _write_jsonl(
            os.path.join(arm, f"perf_iteration_{iteration}.jsonl"),
            [
                {
                    "worker_stats": [
                        {
                            "max_positions_per_game": knob,
                            "positions": positions,
                            "positions_kept_after_sampling": kept,
                            "games": games,
                            "reads_per_game": reads,
                        }
                    ],
                    "effective": {
                        "effective_selfplay_reads": reads,
                        "effective_games_budget": games,
                    },
                }
            ],
        )

    def test_happy_knob_and_retention(self, tmp_path):
        arm = self._arm(tmp_path)
        self._perf(arm, 241, 40, 1000, 720)
        audit = cont._sampling_audit_evidence(
            arm, 241, knob=40, expected_reads=300, expected_games=8
        )
        assert audit["ok"] is True
        assert audit["retention"] == 0.72

    def test_knob_mismatch_fails(self, tmp_path):
        arm = self._arm(tmp_path)
        self._perf(arm, 241, 0, 1000, 1000)
        audit = cont._sampling_audit_evidence(
            arm, 241, knob=40, expected_reads=300, expected_games=8
        )
        assert audit["ok"] is False
        assert any("max_positions_per_game" in i for i in audit["issues"])

    def test_retention_outside_envelope_fails(self, tmp_path):
        arm = self._arm(tmp_path)
        self._perf(arm, 241, 40, 1000, 5)  # retention 0.005
        audit = cont._sampling_audit_evidence(
            arm, 241, knob=40, expected_reads=300, expected_games=8
        )
        assert audit["ok"] is False
        assert any("retention" in i for i in audit["issues"])

    def test_missing_perf_row_fails(self, tmp_path):
        arm = self._arm(tmp_path)
        audit = cont._sampling_audit_evidence(
            arm, 241, knob=40, expected_reads=300, expected_games=8
        )
        assert audit["ok"] is False
        assert "missing" in audit["reason"]

    def test_effective_mismatch_fails(self, tmp_path):
        arm = self._arm(tmp_path)
        self._perf(arm, 241, 40, 1000, 720, reads=200, games=50)
        audit = cont._sampling_audit_evidence(
            arm, 241, knob=40, expected_reads=300, expected_games=8
        )
        assert audit["ok"] is False


class TestPendingAndManifestTests:
    def _write_arm_manifest(self, exp, depths):
        path = os.path.join(exp, cont.ARM_ID, "arm_manifest.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        recs = [
            {
                "depth": d,
                "verified": True,
                "global_iteration": 241 + d - 1,
                "output_checkpoint_sha256": "0" * 64,
            }
            for d in depths
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"arm_id": cont.ARM_ID, "depths": recs}, f)

    def test_pending_depths_resumes_from_evidence(self, tmp_path):
        exp = str(tmp_path / "exp")
        self._write_arm_manifest(exp, [1, 2])
        assert cont.pending_depths(exp, 4) == [3, 4]
        assert cont._max_verified_depth(exp) == 2
        assert cont._verified_record(exp, 1)["depth"] == 1
        assert cont._verified_record(exp, 3) is None


class TestThresholdsTests:
    def _frozen(self):
        return {
            "block_size": 10,
            "families": {
                "book": {
                    "value_accuracy": {
                        "direction": "higher",
                        "data_present": True,
                        "hist_threshold": 0.03,
                        "abs_threshold": 0.05,
                        "effective_threshold": 0.05,
                    },
                    "win_move_top5": {
                        "direction": "higher",
                        "data_present": True,
                        "hist_threshold": 0.04,
                        "abs_threshold": 0.05,
                        "effective_threshold": 0.05,
                    },
                },
                "search_quality": {
                    "value_error": {
                        "direction": "lower",
                        "data_present": True,
                        "hist_threshold": 0.10,
                        "abs_threshold": 0.05,
                        "effective_threshold": 0.10,
                    },
                    "policy_ce": {"direction": "lower", "data_present": False},
                },
                "holdout": {"policy_ce": {"direction": "lower", "data_present": False}},
            },
        }

    def test_load_frozen_missing_file_advisory(self, tmp_path):
        out = cont._load_frozen_thresholds(str(tmp_path / "missing.json"))
        assert out["armed"] is False
        assert "advisory" in out["method"]

    def test_armed_families(self):
        armed = cont._armed_families(self._frozen())
        assert set(armed) == {"book", "search_quality"}

    def test_deterioration_direction(self):
        assert cont._metric_deterioration(0.8, 0.7, "higher") == pytest.approx(0.1)
        assert cont._metric_deterioration(0.8, 0.9, "higher") == 0.0
        assert cont._metric_deterioration(0.3, 0.5, "lower") == pytest.approx(0.2)
        assert cont._metric_deterioration(0.3, 0.1, "lower") == 0.0
        assert cont._metric_deterioration(None, 0.5, "higher") == 0.0

    def _seed(self):
        return {
            "book": {"value_accuracy": 0.80, "win_move_top5": 0.60},
            "search_quality": {"value_error": 0.30},
        }

    def _record(self, depth, book_va, book_top5, val_err):
        return {
            "depth": depth,
            "verified": True,
            "book": {"value_accuracy": book_va, "win_move_top5": book_top5},
            "suite": {"value_error": val_err},
        }

    def _exp_with_records(self, tmp_path, records):
        exp = str(tmp_path / "exp")
        path = os.path.join(exp, cont.ARM_ID, "arm_manifest.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"arm_id": cont.ARM_ID, "depths": records}, f)
        return exp

    def test_block_family_breaches(self):
        thresholds = {"families": self._frozen()["families"]}
        recs = [self._record(d, 0.71, 0.55, 0.45) for d in cont._block_depths(1)]
        fams = cont._block_family_breaches(thresholds, self._seed(), recs)
        assert fams["book"]["breached"] is True  # 0.80-0.71=0.09 > 0.05
        assert fams["search_quality"]["breached"] is True  # 0.45-0.30=0.15 > 0.10

    def test_gate_fires_after_two_consecutive_breached_blocks(self, tmp_path):
        thresholds = self._frozen()
        manifest = {"deterioration_gate": thresholds, "seed_baseline": self._seed()}
        # both blocks breach both families
        recs = []
        for block in (1, 2):
            for d in cont._block_depths(block):
                recs.append(self._record(d, 0.70, 0.55, 0.46))
        exp = self._exp_with_records(tmp_path, recs)
        gate = cont._evaluate_safety_gate(exp, manifest, block=2)
        assert gate["enabled"] is True
        assert gate["fire"] is True
        assert set(gate["armed_families"]) == {"book", "search_quality"}

    def test_gate_no_fire_on_single_good_block(self, tmp_path):
        thresholds = self._frozen()
        manifest = {"deterioration_gate": thresholds, "seed_baseline": self._seed()}
        recs = []
        for block in (1, 2):
            for d in cont._block_depths(block):
                recs.append(self._record(d, 0.80, 0.62, 0.29))  # no breach
        exp = self._exp_with_records(tmp_path, recs)
        gate = cont._evaluate_safety_gate(exp, manifest, block=2)
        assert gate["fire"] is False

    def test_gate_not_armed_when_only_one_family_has_data(self, tmp_path):
        frozen = self._frozen()
        frozen["families"]["search_quality"]["value_error"]["data_present"] = False
        manifest = {"deterioration_gate": frozen, "seed_baseline": self._seed()}
        recs = []
        for block in (1, 2):
            for d in cont._block_depths(block):
                recs.append(self._record(d, 0.70, 0.55, 0.46))
        exp = self._exp_with_records(tmp_path, recs)
        gate = cont._evaluate_safety_gate(exp, manifest, block=2)
        assert gate["enabled"] is False
        assert gate["fire"] is False
        assert "advisory-only" in gate["reason"]

    def test_gate_first_block_no_fire(self, tmp_path):
        manifest = {"deterioration_gate": self._frozen(), "seed_baseline": self._seed()}
        recs = [self._record(d, 0.70, 0.55, 0.46) for d in cont._block_depths(1)]
        exp = self._exp_with_records(tmp_path, recs)
        gate = cont._evaluate_safety_gate(exp, manifest, block=1)
        assert gate["fire"] is False


class TestWarmStartVerifyTests:
    def test_branch_state_change_detected(self, tmp_path):
        source = tmp_path / "source"
        state_dir = source / "datasets" / "human_antichess_strict"
        state_dir.mkdir(parents=True)
        (state_dir / "_shard_state.json").write_text(
            json.dumps({"a": 1}), encoding="utf-8"
        )
        manifest = {
            "warm_start": {
                "source_arm_root": str(source).replace("\\", "/"),
                "branch_shard_state_sha256": cont.ab._file_sha256(
                    str(state_dir / "_shard_state.json")
                ),
                "replay_dirs": [],
            }
        }
        assert cont._verify_warm_start(manifest) == []
        # tamper
        (state_dir / "_shard_state.json").write_text(
            json.dumps({"a": 2}), encoding="utf-8"
        )
        assert cont._verify_warm_start(manifest) != []

    def test_replay_dir_change_detected(self, tmp_path):
        target = tmp_path / "iter239"
        target.mkdir(parents=True)
        (target / "a.npz").write_bytes(b"x")
        manifest = {
            "warm_start": {
                "source_arm_root": str(tmp_path).replace("\\", "/"),
                "branch_shard_state_sha256": None,
                "replay_dirs": [
                    {
                        "name": "iter239",
                        "target": str(target).replace("\\", "/"),
                        **cont.ab._scan_immediate_meta(str(target)),
                    }
                ],
            }
        }
        assert cont._verify_warm_start(manifest) == []
        (target / "b.npz").write_bytes(b"y")
        assert cont._verify_warm_start(manifest) != []


class TestParamsFiniteTests:
    def test_missing_checkpoint_returns_not_checked(self, tmp_path):
        out = cont._params_finite(str(tmp_path / "nope.pth.tar"))
        assert out["checked"] is False
        assert out["reason"]


class TestDecisionReportContentTests:
    def _exp(self, tmp_path, manifest, records):
        exp = str(tmp_path / "exp")
        os.makedirs(os.path.join(exp, cont.ARM_ID, "model_data"), exist_ok=True)
        with open(
            os.path.join(exp, "experiment_manifest.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(manifest, f)
        with open(
            os.path.join(exp, cont.ARM_ID, "arm_manifest.json"), "w", encoding="utf-8"
        ) as f:
            json.dump({"arm_id": cont.ARM_ID, "depths": records}, f)
        return exp

    def test_decision_report_writes_md_and_json(self, tmp_path):
        manifest = {
            "kind": "sample40_monitored_continuation",
            "recipe": {"start_global": 241, "depths": 60},
            "continuation_seed": {
                "sha256": "d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8"
            },
            "deterioration_gate": {"families": {"book": {}}},
            "seed_baseline": {"book": {"value_accuracy": 0.8}},
            "no_arena_strength_claim": cont.NO_ARENA_CLAIM,
        }
        records = [
            {
                "depth": d,
                "verified": True,
                "book": {"value_accuracy": 0.79},
                "suite": {},
            }
            for d in cont._block_depths(1)
        ]
        exp = self._exp(tmp_path, manifest, records)
        holdout = {
            "status": "NOT_AVAILABLE",
            "reason": "frozen holdout evaluator not run",
        }
        path = cont._decision_report(
            exp,
            manifest,
            "c10",
            1,
            {"enabled": True, "fire": False},
            holdout,
            note="unit test",
        )
        assert os.path.exists(path)
        with open(
            os.path.join(exp, "reports", "c10", "decision_report.md"), encoding="utf-8"
        ) as f:
            md = f.read()
        assert cont.NO_ARENA_CLAIM in md
        assert "HOLDOUT_STATUS = NOT_AVAILABLE" in md
        assert "SAFETY_REVIEW_REQUIRED" not in md
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["no_arena_strength_claim"] == cont.NO_ARENA_CLAIM
        assert (
            data["decision_at_c60"]
            == "DECISION_REVIEW_REQUIRED (no auto-promotion; amendment 12)"
        )

    def test_decision_report_shows_safety_fire(self, tmp_path):
        manifest = {
            "recipe": {"start_global": 241, "depths": 60},
            "continuation_seed": {"sha256": "x" * 64},
            "deterioration_gate": {"families": {"book": {}}},
            "seed_baseline": {},
            "no_arena_strength_claim": cont.NO_ARENA_CLAIM,
        }
        records = [
            {"depth": d, "verified": True, "book": {}, "suite": {}}
            for d in cont._block_depths(1)
        ]
        exp = self._exp(tmp_path, manifest, records)
        gate = {"enabled": True, "fire": True, "block": 1}
        _ = cont._decision_report(
            exp,
            manifest,
            "c10",
            1,
            gate,
            {"status": "NOT_AVAILABLE", "reason": "n/a"},
            note="",
        )
        with open(
            os.path.join(exp, "reports", "c10", "decision_report.md"), encoding="utf-8"
        ) as f:
            md = f.read()
        assert "**SAFETY_REVIEW_REQUIRED**" in md
