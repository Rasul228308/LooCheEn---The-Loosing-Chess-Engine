"""Replay-age family tests for the diagnostics generator (P4 extension)."""

import json
import os

from tools.generate_diagnostics import _load_replay_provenance, _replay_age_iters


def _write_obs(root, it, records):
    d = os.path.join(root, "datasets", f"iter{it}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "_replay_provenance_sources.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _group(sel, ins, bucket, status, loaded, running, discarded=0):
    return {
        "source_type": "replay_selfplay",
        "source_class": "replay",
        "selection_iteration": sel,
        "insertion_iteration": ins,
        "age_bucket": bucket,
        "age_status": status,
        "age_iterations": sel - ins if status == "OBSERVED" else None,
        "rows_loaded": loaded,
        "rows_running_after_cap": running,
        "rows_discarded_by_cap": discarded,
        "replay_window_cap": 47095,
    }


class ReplayAgeLoaderTests:
    def test_aggregates_observed_groups_and_additive_deltas(self, tmp_path):
        _write_obs(
            str(tmp_path),
            246,
            [
                _group(246, 245, "1-2", "OBSERVED", 60000, 47095, 12905),
                _group(246, 244, "1-2", "OBSERVED", 45000, 47095, 45000),
                _group(246, 243, "3-5", "OBSERVED", 30000, 47095, 30000),
            ],
        )
        out = _load_replay_provenance(str(tmp_path))
        assert list(out) == [246]
        s = out[246]["summary"]
        assert s["availability"] == "OBSERVED_AT_SHARD_GROUP_LEVEL"
        assert s["n_source_groups"] == 3
        assert s["age_min"] == 1 and s["age_max"] == 3
        assert s["replay_rows_loaded_raw"] == 135000
        assert s["replay_rows_retained"] == 47095
        assert s["age_buckets"]["1-2"]["rows_retained"] == 47095
        assert s["age_buckets"]["3-5"]["rows_retained"] == 0
        assert s["age_buckets"]["3-5"]["rows_discarded_by_cap"] == 30000
        assert s["replay_window_cap"] == 47095

    def test_legacy_groups_reported_unavailable_not_estimated(self, tmp_path):
        _write_obs(
            str(tmp_path),
            246,
            [
                _group(246, 245, None, "LEGACY_AGE_UNAVAILABLE", 100, 100),
            ],
        )
        s = _load_replay_provenance(str(tmp_path))[246]["summary"]
        assert s["availability"] == "LEGACY_AGE_UNAVAILABLE"
        assert s["age_buckets"]["unavailable"]["rows_loaded"] == 100
        assert s["age_min"] is None and s["age_max"] is None

    def test_lifecycle_summary_fallback(self, tmp_path):
        lifecycle = {
            300: {
                "replay_provenance": {
                    "n_source_groups": 4,
                    "age_buckets_detail": {
                        "1-2": {"n_source_groups": 2, "rows_loaded": 10, "rows_retained": 8},
                        "3-5": {"n_source_groups": 2, "rows_loaded": 6, "rows_retained": 2},
                    },
                    "replay_rows_loaded_raw": 16,
                    "replay_rows_retained": 10,
                    "replay_window_cap": 47095,
                    "per_row_age_availability": "OBSERVED_AT_SHARD_GROUP_LEVEL",
                }
            }
        }
        out = _load_replay_provenance(str(tmp_path), lifecycle)
        assert out[300]["source"] == "training_lifecycle_summary"
        assert out[300]["summary"]["replay_rows_retained"] == 10
        assert out[300]["summary"]["availability"] == "OBSERVED_AT_SHARD_GROUP_LEVEL"

    def test_observation_file_wins_over_lifecycle(self, tmp_path):
        _write_obs(str(tmp_path), 246, [_group(246, 245, "1-2", "OBSERVED", 5, 5)])
        lifecycle = {
            246: {"replay_provenance": {"n_source_groups": 99, "age_buckets_detail": {}}}
        }
        out = _load_replay_provenance(str(tmp_path), lifecycle)
        assert out[246]["source"] == "replay_provenance_jsonl"
        assert out[246]["summary"]["n_source_groups"] == 1

    def test_iters_helper_and_absence(self, tmp_path):
        assert _replay_age_iters(str(tmp_path), None) == []
        _write_obs(str(tmp_path), 247, [_group(247, 246, "1-2", "OBSERVED", 1, 1)])
        assert _replay_age_iters(str(tmp_path), None) == [247]
        assert _replay_age_iters(str(tmp_path), {248: {"replay_provenance": {"n": 1}}}) == [
            247,
            248,
        ]
