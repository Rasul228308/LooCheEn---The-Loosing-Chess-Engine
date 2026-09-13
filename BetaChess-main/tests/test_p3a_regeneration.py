"""P3A regeneration workflow tests: run-all ordering/completeness + verifier."""

import json
import os

import pytest

from tools import book_posthoc_compare as bc
from tools import verify_p3a_regeneration as vp

CIDS = [
    "sample40_seed_iter241",
    "all_positions_control_iter241",
    "sample40_final_iter301",
]


def _mk_tree(root):
    for cid in CIDS:
        for tag in ("A", "B"):
            d = os.path.join(root, "repeatability_cpu", cid, tag)
            os.makedirs(d, exist_ok=True)
            with open(
                os.path.join(d, "canonical_per_fen.jsonl"), "w", encoding="utf-8"
            ) as f:
                f.write(
                    json.dumps({"fen_hash": "h", "value": 0.1}, sort_keys=True) + "\n"
                )
            with open(
                os.path.join(d, "canonical_metrics.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(
                    {"metrics": {"value_accuracy": 0.8}, "context": {"ckpt_id": cid}}, f
                )
    os.makedirs(os.path.join(root, "bootstrap"), exist_ok=True)
    with open(
        os.path.join(root, "bootstrap", "bootstrap_results.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {"paired_bootstrap_eligible_3026": {"final_minus_seed": {"mean": -0.0066}}},
            f,
        )
    os.makedirs(os.path.join(root, "followup_class_bootstrap"), exist_ok=True)
    with open(
        os.path.join(root, "followup_class_bootstrap", "class_bootstrap_results.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({"generated_at_utc": "t0", "pairs": {"x": {"won": {"n": 1}}}}, f)
    with open(os.path.join(root, "P3A_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_at_utc": "t0", "statements": ["s"]}, f)
    with open(
        os.path.join(root, "invocation_manifest.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "created_at_utc": "t0",
                "fixed_context": {
                    "corpus_sha256": "abc",
                    "ordered_fen_list_sha256": "def",
                    "settings_sha256": "s",
                    "evaluator_git_sha": "g",
                    "metric_definitions": {"m": "d"},
                },
                "gpu_tolerances": {"value_delta_mean_abs": 0.002},
                "near_tie_rule": {"top1_margin": 0.05},
                "candidates": {c: {"sha256": c} for c in CIDS},
                "repeatability_order": ["cpu_exactness"],
            },
            f,
        )
    os.makedirs(os.path.join(root, "repeatability_gpu"), exist_ok=True)
    with open(
        os.path.join(root, "repeatability_gpu", "gpu_status.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({"checkpoints": {c: {"gpu_status": "STABLE"} for c in CIDS}}, f)


class TestRunAllTests:
    def test_legs_place_out_before_subcommand(self):
        legs = bc._run_all_legs("/tmp/out", skip_cpu=False, no_summary=False)
        assert [leg[-1] for leg in legs] == bc.RUN_ALL_STAGES
        for leg in legs:
            assert leg[0] == "--out"
            assert leg[1] == "/tmp/out"

    def test_main_run_all_executes_all_legs(self, monkeypatch, tmp_path):
        captured = []

        def fake_leg(argv):
            captured.append(list(argv))
            return 0

        monkeypatch.setattr(bc, "_run_leg", fake_leg)
        rc = bc.main(["--out", str(tmp_path / "repro"), "run-all"])
        assert rc == 0
        assert [leg[-1] for leg in captured] == bc.RUN_ALL_STAGES
        assert all(leg[0] == "--out" for leg in captured)

    def test_incomplete_guard_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bc, "_run_leg", lambda argv: 0)
        with pytest.raises(SystemExit) as exc:
            bc.main(["--out", str(tmp_path / "repro"), "run-all", "--skip-cpu"])
        assert "INCOMPLETE_WORKFLOW" in str(exc.value)

    def test_allow_incomplete_permits_partial(self, monkeypatch, tmp_path):
        captured = []
        monkeypatch.setattr(bc, "_run_leg", lambda argv: captured.append(argv) or 0)
        rc = bc.main(
            [
                "--out",
                str(tmp_path / "repro"),
                "run-all",
                "--skip-cpu",
                "--allow-incomplete",
            ]
        )
        assert rc == 0
        assert "cpu-exactness" not in [leg[-1] for leg in captured]


class TestRegenerationVerifierTests:
    def test_match_on_identical_trees_with_volatile_differences(self, tmp_path):
        a = tmp_path / "orig"
        b = tmp_path / "repro"
        _mk_tree(str(a))
        _mk_tree(str(b))
        # change only volatile fields in b
        p = b / "P3A_summary.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["generated_at_utc"] = "different"
        p.write_text(json.dumps(d), encoding="utf-8")
        res = vp.verify(str(a), str(b))
        assert res["P3A_REGENERATION_MATCH"] is True

    def test_detects_nondeterministic_cpu(self, tmp_path):
        a = tmp_path / "orig"
        b = tmp_path / "repro"
        _mk_tree(str(a))
        _mk_tree(str(b))
        p = b / "repeatability_cpu" / CIDS[0] / "A" / "canonical_per_fen.jsonl"
        p.write_text(
            json.dumps({"fen_hash": "DIFFERENT", "value": 0.1}) + "\n", encoding="utf-8"
        )
        res = vp.verify(str(a), str(b))
        assert res["P3A_REGENERATION_MATCH"] is False
        assert "NONDETERMINISTIC_CPU_OUTPUT" in res["mismatch_classes"]

    def test_detects_bootstrap_mismatch(self, tmp_path):
        a = tmp_path / "orig"
        b = tmp_path / "repro"
        _mk_tree(str(a))
        _mk_tree(str(b))
        p = b / "bootstrap" / "bootstrap_results.json"
        p.write_text(
            json.dumps({"paired_bootstrap_eligible_3026": {"x": {"mean": 9}}}),
            encoding="utf-8",
        )
        res = vp.verify(str(a), str(b))
        assert res["P3A_REGENERATION_MATCH"] is False
        assert "BOOTSTRAP_RESULT_MISMATCH" in res["mismatch_classes"]

    def test_detects_input_mismatch(self, tmp_path):
        a = tmp_path / "orig"
        b = tmp_path / "repro"
        _mk_tree(str(a))
        _mk_tree(str(b))
        p = b / "invocation_manifest.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["fixed_context"]["corpus_sha256"] = "CHANGED"
        p.write_text(json.dumps(d), encoding="utf-8")
        res = vp.verify(str(a), str(b))
        assert res["P3A_REGENERATION_MATCH"] is False
        assert "INPUT_MISMATCH" in res["mismatch_classes"]
