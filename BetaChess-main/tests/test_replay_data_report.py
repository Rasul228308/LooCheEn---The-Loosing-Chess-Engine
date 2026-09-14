"""Replay/data-exposure report tests (pure summary function)."""

from tools.replay_data_report import summarize_rows


class TestReplaySummaryTests:
    def test_summary_math_and_ledger_join(self):
        life = [
            {
                "iteration": 241,
                "total_rows_before_dedup": 1000,
                "unique_rows_after_dedup": 900,
                "external_data_count": 300,
                "replay_rows_loaded": 700,
                "source_histogram": {"0": 700},
            },
            {
                "iteration": 242,
                "total_rows_before_dedup": 0,
                "unique_rows_after_dedup": 0,
                "external_data_count": 0,
                "replay_rows_loaded": 0,
            },
        ]
        ledger = {
            241: {
                "selected": 40,
                "stored": 50,
                "games": 1,
                "early": 1,
                "middle": 1,
                "late": 1,
                "game_length_sum": 50,
                "max_limit": 40,
            }
        }
        rows = summarize_rows(life, ledger)
        assert rows[0]["unique_fraction"] == 0.9
        assert rows[0]["external_fraction_of_loaded"] == 0.3
        assert rows[0]["replay_to_external_ratio"] == round(700 / 300, 4)
        assert rows[0]["ledger_observed_retention"] == 0.8
        assert rows[1]["unique_fraction"] is None
        assert rows[1]["external_fraction_of_loaded"] is None

    def test_sorted_by_iteration(self):
        life = [{"iteration": 5}, {"iteration": 2}, {"iteration": 9}]
        assert [r["iteration"] for r in summarize_rows(life)] == [2, 5, 9]
