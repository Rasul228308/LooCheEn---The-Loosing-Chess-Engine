"""Observed per-game sampling ledger tests (P3C; pure function)."""

from search.mcts import build_sampling_ledger_row


class TestSamplingLedgerTests:
    def test_row_fields_and_phase_counts(self):
        keep = list(range(40))
        plies = list(range(40))
        row = build_sampling_ledger_row(
            iteration=241,
            cpu=2,
            game_idx=7,
            model_hash="abc",
            game_length=120,
            keep_idx=keep,
            selected_plies=plies,
            termination_reason="threefold_repetition",
            unique_position_count=100,
            max_ppg=40,
        )
        assert row["schema"] == "sampling_ledger_v1"
        assert row["game_id"] == "iter241_cpu2_g7"
        assert row["stored_positions"] == 40
        assert row["selected_positions"] == 40
        assert row["first_selected_ply"] == 0
        assert row["last_selected_ply"] == 39
        assert (
            row["early_selected"] + row["middle_selected"] + row["late_selected"] == 40
        )
        assert row["sampling_mode"] == "evenly_spaced_v1"
        assert row["sampling_limit"] == 40
        assert row["termination_reason"] == "threefold_repetition"

    def test_all_plies_mode_and_empty(self):
        row = build_sampling_ledger_row(
            iteration=1,
            cpu=0,
            game_idx=0,
            model_hash=None,
            game_length=0,
            keep_idx=[],
            selected_plies=[],
            termination_reason=None,
            unique_position_count=None,
            max_ppg=0,
        )
        assert row["sampling_mode"] == "all_plies"
        assert row["first_selected_ply"] is None
        assert row["selected_positions"] == 0

    def test_index_hash_deterministic_and_order_sensitive(self):
        a = build_sampling_ledger_row(
            1, 0, 0, None, 10, [0, 2, 4], [0, 2, 4], None, None, 3
        )
        b = build_sampling_ledger_row(
            1, 0, 0, None, 10, [0, 2, 4], [0, 2, 4], None, None, 3
        )
        c = build_sampling_ledger_row(
            1, 0, 0, None, 10, [4, 2, 0], [4, 2, 0], None, None, 3
        )
        assert a["selected_index_hash"] == b["selected_index_hash"]
        assert a["selected_index_hash"] != c["selected_index_hash"]
