"""Replay-provenance / replay-age instrumentation tests (P4 extension).

Covers: age calculation, bucket boundaries, legacy-unavailable handling, source
classification, summary math, and the no-change-to-selection guarantee (the
instrumented loader must select the exact same rows with the recorder on/off).
"""

import json
import random

import numpy as np
import pytest

from beta_chess import replay_provenance as rp


def _write_shard(path: str, n: int, seed: int = 0) -> None:
    """Minimal valid columnar shard (one action per row, CSR invariant holds)."""
    rng = np.random.default_rng(seed)
    np.savez(
        path,
        states=rng.random((n, 8, 8, 16), dtype=np.float32),
        policy_indices=np.zeros(n, dtype=np.int64),
        policy_probs=np.ones(n, dtype=np.float32),
        policy_row_ptr=np.arange(n + 1, dtype=np.int64),
        values=np.zeros(n, dtype=np.float32),
    )


def _build_tree(root, iters=(10, 11, 12, 13), shards=2, rows=5):
    import os

    for it in iters:
        d = os.path.join(root, "datasets", f"iter{it}")
        os.makedirs(d, exist_ok=True)
        for s in range(shards):
            _write_shard(os.path.join(d, f"shard_{s}.npz"), rows, seed=it * 10 + s)


def _lifecycle(root, iters):
    import os

    with open(os.path.join(root, "training_lifecycle.jsonl"), "w", encoding="utf-8") as f:
        for it in iters:
            f.write(
                json.dumps(
                    {
                        "iteration": it,
                        "selfplay_generator_hash": f"gen{it}",
                        "candidate_output_hash": f"out{it}",
                    }
                )
                + "\n"
            )


class AgeBucketTests:
    def test_boundaries_are_exact(self):
        assert rp.age_bucket(0) == "current"
        assert rp.age_bucket(1) == "1-2"
        assert rp.age_bucket(2) == "1-2"
        assert rp.age_bucket(3) == "3-5"
        assert rp.age_bucket(5) == "3-5"
        assert rp.age_bucket(6) == "6-10"
        assert rp.age_bucket(10) == "6-10"
        assert rp.age_bucket(11) == "11+"
        assert rp.age_bucket(97) == "11+"
        assert rp.age_bucket(None) is None

    def test_bucket_labels_are_stable(self):
        assert [b[2] for b in rp.AGE_BUCKETS] == ["current", "1-2", "3-5", "6-10", "11+"]

    def test_source_classification(self):
        assert rp.classify_source("current_generation_selfplay") == "current_generation"
        assert rp.classify_source("replay_selfplay") == "replay"
        assert rp.classify_source("human") == "external"
        assert rp.classify_source("watkins") == "external"
        assert rp.classify_source("mystery") == "unknown"


class ReplayRecorderTests:
    def test_observed_age_uses_only_lifecycle_corroboration(self, tmp_path):
        _lifecycle(str(tmp_path), [11, 13])  # 12 deliberately absent (legacy)
        rec = rp.ReplayProvenanceRecorder(14, cwd=str(tmp_path))
        observed = rec.record_replay_group(
            insertion_iteration=13,
            keep_ratio=1.0,
            files_considered=4,
            files_selected=4,
            rows_loaded=100,
            rows_before_cap=0,
            rows_after_cap=100,
            replay_window_cap=47095,
        )
        legacy = rec.record_replay_group(
            insertion_iteration=12,
            keep_ratio=0.75,
            files_considered=4,
            files_selected=3,
            rows_loaded=90,
            rows_before_cap=100,
            rows_after_cap=190,
            replay_window_cap=47095,
        )
        assert observed["age_iterations"] == 1
        assert observed["age_bucket"] == "1-2"
        assert observed["age_status"] == "OBSERVED"
        assert observed["generator_checkpoint_hash"] == "gen13"
        # Legacy: age is NOT guessed from the directory name.
        assert legacy["age_iterations"] is None
        assert legacy["age_bucket"] is None
        assert legacy["age_status"] == "LEGACY_AGE_UNAVAILABLE"
        assert legacy["generator_hash_status"] == "UNAVAILABLE"
        # Counts are still observed.
        assert legacy["rows_loaded"] == 90

    def test_current_generation_and_external_classification(self, tmp_path):
        rec = rp.ReplayProvenanceRecorder(14, cwd=str(tmp_path))
        rec.record_replay_group(
            insertion_iteration=13,
            keep_ratio=1.0,
            files_considered=2,
            files_selected=2,
            rows_loaded=10,
            rows_before_cap=0,
            rows_after_cap=10,
        )
        summary = rec.summarize(current_generation_rows=61)
        assert summary["current_generation"]["source_class"] == "current_generation"
        assert summary["current_generation"]["age_iterations"] == 0
        assert summary["current_generation"]["age_bucket"] == "current"
        assert summary["current_generation"]["rows"] == 61
        rec.record_external(rows_loaded=235475, source_labels=["human", "watkins"])
        summary = rec.summarize(current_generation_rows=61)
        assert summary["external"]["source_class"] == "external"
        assert summary["external"]["age_status"] == "NOT_APPLICABLE_EXTERNAL"
        assert summary["external"]["age_iterations"] is None
        assert summary["external"]["source_labels"] == ["human", "watkins"]

    def test_summary_cap_accounting_and_buckets(self, tmp_path):
        _lifecycle(str(tmp_path), [7, 8, 9, 10, 11])
        rec = rp.ReplayProvenanceRecorder(12, cwd=str(tmp_path))
        # ages 1, 2, 3, 5 -> buckets 1-2 (x2) and 3-5 (x2); the cap discards rows.
        for ins, keep, loaded, before, after in (
            (11, 1.0, 100, 0, 100),
            (10, 0.75, 100, 100, 150),
            (9, 0.5, 80, 150, 150),
            (7, 0.25, 20, 150, 150),
        ):
            rec.record_replay_group(
                insertion_iteration=ins,
                keep_ratio=keep,
                files_considered=4,
                files_selected=1,
                rows_loaded=loaded,
                rows_before_cap=before,
                rows_after_cap=after,
                replay_window_cap=150,
            )
        s = rec.summarize()
        assert s["replay_rows_loaded_raw"] == 300
        assert s["replay_rows_retained"] == 150
        # Per-bucket retained sums are additive deltas and total the final window.
        assert s["age_buckets_detail"]["1-2"]["rows_loaded"] == 200
        assert s["age_buckets_detail"]["1-2"]["rows_retained"] == 150
        assert s["age_buckets_detail"]["3-5"]["rows_retained"] == 0
        assert s["age_buckets_detail"]["3-5"]["rows_discarded_by_cap"] == 100
        assert s["age_buckets_detail"]["6-10"]["n_source_groups"] == 0
        assert s["age_buckets_detail"]["11+"]["rows_loaded"] == 0
        total_retained = sum(b["rows_retained"] for b in s["age_buckets_detail"].values())
        assert total_retained == s["replay_rows_retained"]
        assert s["per_row_age_availability"] == "OBSERVED_AT_SHARD_GROUP_LEVEL"
        assert s["replay_window_cap"] == 150

    def test_stop_reason_recorded(self, tmp_path):
        rec = rp.ReplayProvenanceRecorder(14, cwd=str(tmp_path))
        rec.note_stop(10, "keep_ratio_zero")
        rec.note_stop(9, "ignore_second")  # first stop wins
        s = rec.summarize()
        assert s["window_stop_reason"] == "keep_ratio_zero"
        assert s["window_stop_insertion_iteration"] == 10
        rec.note_missing_dir(8)
        assert rec.summarize()["missing_replay_dirs"] == [8]

    def test_unavailable_when_no_groups(self, tmp_path):
        rec = rp.ReplayProvenanceRecorder(14, cwd=str(tmp_path))
        assert rec.summarize()["per_row_age_availability"] == "UNAVAILABLE"


@pytest.mark.parametrize("rows", [0, 1, 5])
def test_summarize_handles_external_row_counts(rows, tmp_path):
    rec = rp.ReplayProvenanceRecorder(14, cwd=str(tmp_path))
    rec.record_external(rows_loaded=rows)
    assert rec.summarize()["external"]["rows_loaded"] == rows


class LoaderIntegrationTests:
    """The instrumented loader must select EXACTLY the same rows (no RNG drift)."""

    def _load(self):
        from beta_chess.data_loader import load_some_previous_games

        return load_some_previous_games(13)  # selection iteration 14

    def test_instrumented_loader_selects_identical_rows(self, tmp_path, monkeypatch):
        _build_tree(str(tmp_path))
        _lifecycle(str(tmp_path), [10, 11, 12, 13])
        monkeypatch.chdir(tmp_path)

        monkeypatch.setenv("BETACHESS_REPLAY_PROVENANCE", "0")
        random.seed(4242)
        off = self._load()
        state_off = random.getstate()

        monkeypatch.setenv("BETACHESS_REPLAY_PROVENANCE", "1")
        random.seed(4242)
        rp.begin(14)
        on = self._load()
        summary = rp.finish(14, current_generation_rows=7)
        state_on = random.getstate()

        assert off is not None and on is not None
        assert len(off) == len(on)
        assert np.array_equal(np.asarray(off.states), np.asarray(on.states))
        # No extra RNG consumption: selection is byte-identical under a fixed seed.
        assert state_off == state_on
        assert summary is not None
        assert summary["n_source_groups"] == 3  # ages 1, 2, 3 (age 4 => keep_ratio 0)
        assert summary["age_buckets_detail"]["1-2"]["n_source_groups"] == 2
        assert summary["age_buckets_detail"]["3-5"]["n_source_groups"] == 1
        assert summary["window_stop_reason"] == "keep_ratio_zero"
        assert summary["per_row_age_availability"] == "OBSERVED_AT_SHARD_GROUP_LEVEL"
        with open(summary["provenance_file"], encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
        assert len(rows) == summary["n_source_groups"]
        assert {r["age_bucket"] for r in rows} == {"1-2", "3-5"}

    def test_cap_is_unchanged_and_discards_are_observed(self, tmp_path, monkeypatch):
        import config

        _build_tree(str(tmp_path))
        _lifecycle(str(tmp_path), [10, 11, 12, 13])
        monkeypatch.chdir(tmp_path)

        real = config.load_config()

        class _Training:
            max_replay_positions = 3

        fake = type("_FakeCfg", (), {"training": _Training(), "data": real.data})()

        monkeypatch.setattr(config, "load_config", lambda *a, **k: fake)
        monkeypatch.setenv("BETACHESS_REPLAY_PROVENANCE", "1")
        random.seed(99)
        rp.begin(14)
        cd = self._load()
        summary = rp.finish(14)
        assert len(cd) == 3  # the incremental cap is honored exactly
        capped = summary["age_buckets_detail"]["1-2"]
        assert capped["rows_retained"] == 3
        assert capped["rows_discarded_by_cap"] > 0
        assert summary["replay_window_cap"] == 3

    def test_disabled_recorder_writes_nothing(self, tmp_path, monkeypatch):
        _build_tree(str(tmp_path))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("BETACHESS_REPLAY_PROVENANCE", "0")
        assert rp.begin(14) is None
        assert rp.current() is None
        assert rp.finish(14) is None
        assert not (tmp_path / "datasets" / "iter14" / "_replay_provenance_sources.jsonl").exists()
