"""Lifecycle tool tests: junction/hardlink awareness, fail-closed verify, safe delete."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from tools import finalize_experiment as fe


def _entry(path, rel, allocated, n_links, file_id):
    return fe.FileEntry(path=path, rel=rel, apparent=allocated, allocated=allocated, n_links=n_links, file_id=file_id)


class TestHardlinkReclaimTests:
    def test_exclusive_file_is_fully_reclaimable(self):
        entries = [_entry("C:/r/a.npz", "a.npz", 1000, 1, "vol:1:1")]
        assert fe.hardlink_reclaim(entries) == 1000

    def test_shared_file_with_outside_link_is_not_reclaimable(self):
        entries = [_entry("C:/r/a.npz", "a.npz", 1000, 2, "vol:1:1")]
        assert fe.hardlink_reclaim(entries) == 0

    def test_shared_file_with_all_links_inside_is_reclaimable_once(self):
        entries = [
            _entry("C:/r/a.npz", "a.npz", 1000, 2, "vol:1:1"),
            _entry("C:/r/b.npz", "b.npz", 1000, 2, "vol:1:1"),
        ]
        assert fe.hardlink_reclaim(entries) == 1000


class TestSelectDeletionsTests:
    def test_keep_split(self):
        scan = fe.ScanResult(
            root="C:/r",
            entries=[
                _entry("C:/r/keep/weights.pth", "keep/weights.pth", 10, 1, "v:1:1"),
                _entry("C:/r/logs/iter1.jsonl", "logs/iter1.jsonl", 5, 1, "v:1:2"),
            ],
        )
        delete, retain = fe.select_deletions(scan, {"C:/r/keep/weights.pth"})
        assert [e.rel for e in retain] == ["keep/weights.pth"]
        assert [e.rel for e in delete] == ["logs/iter1.jsonl"]


class TestGlobMatchTests:
    def test_doublestar_matches_zero_or_more_segments(self):
        assert fe.glob_match("reports/summary.md", "reports/**/*.md")
        assert fe.glob_match("reports/c10/decision.md", "reports/**/*.md")
        assert fe.glob_match("loss.png", "**/*.png")
        assert fe.glob_match("a/b/loss.png", "**/*.png")
        assert not fe.glob_match("loss.png", "reports/**/*.md")


class TestDiscardTests:
    def test_categorize(self):
        assert fe.categorize_discard("logs/iter1.log") == "temporary_logs"
        assert fe.categorize_discard("plots/old_iter1.png") == "redundant_charts"
        assert fe.categorize_discard("debug/trace_A.json") == "raw_traces"
        assert fe.categorize_discard("history.jsonl") == "raw_records"
        assert fe.categorize_discard("model_data/current_net_iter9.pth.tar") == "model_weights"

    def test_weights_flagged_as_not_recomputable(self):
        entries = [
            _entry("C:/r/model_data/current_net_iter9.pth.tar", "model_data/current_net_iter9.pth.tar", 1, 1, "v:1:1")
        ]
        assert any("model weight" in s for s in fe.no_longer_recomputable(entries))

    def test_summary_and_no_longer_recomputable(self):
        entries = [
            _entry("C:/r/logs/a.log", "logs/a.log", 10, 1, "v:1:1"),
            _entry("C:/r/history.jsonl", "history.jsonl", 20, 1, "v:1:2"),
        ]
        summary = fe.summarize_discarded(entries)
        assert summary["temporary_logs"]["count"] == 1
        assert summary["raw_records"]["bytes"] == 20
        statements = fe.no_longer_recomputable(entries)
        assert any("raw per-iteration" in s for s in statements)


class TestVerifyTests:
    def _make_run(self, tmp_path, *, with_checks=True):
        run = tmp_path / "run"
        (run / "plots").mkdir(parents=True)
        (run / "checkpoints").mkdir()
        (run / "reports").mkdir()
        (run / "REPORT.md").write_text("report", encoding="utf-8")
        (run / "manifest.json").write_text("{}", encoding="utf-8")
        (run / "summary.json").write_text("{}", encoding="utf-8")
        (run / "metrics.csv").write_text("iteration,arm,loss\n1,A,0.5\n", encoding="utf-8")
        (run / "reports" / "summary.md").write_text("s", encoding="utf-8")
        for plot in (
            "policy_ce",
            "value_loss",
            "top5_overlap",
            "entropy",
            "replay_composition",
            "mcts_reads",
            "train_val_loss",
        ):
            (run / "plots" / f"{plot}.png").write_bytes(b"png")
        ckpt = run / "checkpoints" / "final.pth.tar"
        ckpt.write_bytes(b"weights")
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        (run / "final_verification_record.json").write_text(
            json.dumps({"final_checkpoint_file": str(ckpt), "final_checkpoint_sha256": digest}), encoding="utf-8"
        )
        (run / fe.DISCARD_MANIFEST_NAME).write_text("rel_path,category,allocated_bytes\n", encoding="utf-8")
        spec = {
            "durable_artifacts": fe.DEFAULT_DURABLE,
            "mandatory_files": fe.MANDATORY_FILES,
            "chart_families": fe.CHART_FAMILIES,
            "required_globs": fe.DEFAULT_REQUIRED_GLOBS,
            "selected_checkpoints": ["checkpoints/final.pth.tar"],
        }
        if with_checks:
            script = (
                "import os,shutil;"
                "a=os.path.join(os.environ['REGEN_RUN_ROOT'],'metrics.csv');"
                "shutil.copy(a, os.path.join(os.environ['REGEN_OUT_ROOT'],'metrics.csv'))"
            )
            spec["regeneration_checks"] = [
                {
                    "artifact": "metrics.csv",
                    "generator": [sys.executable, "-c", script],
                    "sha256": hashlib.sha256((run / "metrics.csv").read_bytes()).hexdigest(),
                }
            ]
        (run / fe.SPEC_NAME).write_text(json.dumps(spec), encoding="utf-8")
        return str(run), spec

    def test_fails_closed_without_regeneration_checks(self, tmp_path):
        run, spec = self._make_run(tmp_path, with_checks=False)
        result = fe.verify(run, spec)
        assert not result.ok
        assert any("regeneration checks" in f for f in result.failures)

    def test_passes_when_all_prerequisites_present(self, tmp_path):
        run, spec = self._make_run(tmp_path, with_checks=True)
        result = fe.verify(run, spec)
        assert result.ok, result.failures

    def test_missing_metrics_table_fails(self, tmp_path):
        run, spec = self._make_run(tmp_path, with_checks=True)
        os.remove(os.path.join(run, "metrics.csv"))
        result = fe.verify(run, spec)
        assert not result.ok
        assert any("mandatory metrics_table" in f for f in result.failures)

    def test_missing_chart_family_fails(self, tmp_path):
        run, spec = self._make_run(tmp_path, with_checks=True)
        os.remove(os.path.join(run, "plots", "policy_ce.png"))
        result = fe.verify(run, spec)
        assert not result.ok
        assert any("chart family: policy_ce" in f for f in result.failures)

    def test_checkpoint_hash_mismatch_fails(self, tmp_path):
        run, spec = self._make_run(tmp_path, with_checks=True)
        (Path(run) / "checkpoints" / "final.pth.tar").write_bytes(b"tampered")
        result = fe.verify(run, spec)
        assert not result.ok
        assert any("checkpoint hash mismatch" in f for f in result.failures)


class TestScanPrunesJunctionsTests:
    def test_reparse_dir_is_pruned_not_traversed(self, tmp_path, monkeypatch):
        root = tmp_path / "run"
        (root / "real").mkdir(parents=True)
        (root / "real" / "a.txt").write_text("a", encoding="utf-8")
        (root / "linked").mkdir()
        (root / "linked" / "prod.txt").write_text("prod", encoding="utf-8")

        monkeypatch.setattr(fe, "is_reparse_point", lambda p: os.path.basename(p) == "linked")
        scan = fe.scan_run(str(root))
        assert len(scan.junctions) == 1
        assert scan.junctions[0].endswith("linked")
        assert [e.rel for e in scan.entries] == ["real/a.txt"]


class TestSafeDeleteTests:
    def test_dry_run_counts_without_deleting(self, tmp_path):
        root = tmp_path / "run"
        root.mkdir()
        f = root / "temp.log"
        f.write_text("x", encoding="utf-8")
        entry = _entry(str(f), "temp.log", 1, 1, "v:1:1")
        assert fe.junction_safe_delete(str(root), [entry], apply=False) == 1
        assert f.exists()

    def test_apply_deletes_and_is_idempotent(self, tmp_path):
        root = tmp_path / "run"
        root.mkdir()
        f = root / "temp.log"
        f.write_text("x", encoding="utf-8")
        entry = _entry(str(f), "temp.log", 1, 1, "v:1:1")
        assert fe.junction_safe_delete(str(root), [entry], apply=True) == 1
        assert not f.exists()
        assert fe.junction_safe_delete(str(root), [entry], apply=True) == 0

    def test_refuses_path_outside_root(self, tmp_path):
        root = tmp_path / "run"
        root.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("x", encoding="utf-8")
        entry = _entry(str(outside), "outside.txt", 1, 1, "v:1:1")
        with pytest.raises(RuntimeError):
            fe.junction_safe_delete(str(root), [entry], apply=True)


class TestFinalizeIntegrationTests:
    def _prep(self, tmp_path):
        run, spec = TestVerifyTests()._make_run(tmp_path, with_checks=True)
        (Path(run) / "logs").mkdir()
        (Path(run) / "logs" / "iter1.jsonl").write_text("raw", encoding="utf-8")
        (Path(run) / fe.SPEC_NAME).write_text(json.dumps(spec), encoding="utf-8")
        return run

    def test_cleanup_refused_without_marker(self, tmp_path):
        run = self._prep(tmp_path)
        assert fe.main(["finalize", "--run", run, "--cleanup", "--apply"]) == fe.EXIT_REFUSED

    def test_apply_writes_marker_then_cleanup_is_protected(self, tmp_path):
        run = self._prep(tmp_path)
        assert fe.main(["finalize", "--run", run, "--verify", "--apply"]) == fe.EXIT_OK
        assert (Path(run) / fe.FINALIZED_NAME).exists()
        assert (Path(run) / fe.DISCARD_MANIFEST_NAME).exists()
        # dry-run cleanup does not delete
        assert fe.main(["finalize", "--run", run, "--cleanup"]) == fe.EXIT_OK
        assert (Path(run) / "logs" / "iter1.jsonl").exists()
        # apply cleanup deletes disposable but keeps protected artifacts
        assert fe.main(["finalize", "--run", run, "--cleanup", "--apply"]) == fe.EXIT_OK
        assert not (Path(run) / "logs" / "iter1.jsonl").exists()
        assert (Path(run) / "REPORT.md").exists()
        assert (Path(run) / "metrics.csv").exists()
        assert (Path(run) / "checkpoints" / "final.pth.tar").exists()
