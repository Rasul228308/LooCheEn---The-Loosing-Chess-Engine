"""Diagnostics-report generator unit tests (pure, GPU/plot-free)."""

import json

from tools.diagnostics_report import (
    build_series,
    ckpt_iter,
    load_book,
    load_lifecycle,
    load_suite,
    select_iters,
)


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestParsersTests:
    def test_ckpt_iter(self):
        assert ckpt_iter("x_current_net_b8c128_iter236.pth.tar") == 236
        assert ckpt_iter(None) is None

    def test_lifecycle_latest_per_iteration(self, tmp_path):
        p = tmp_path / "life.jsonl"
        _write(p, [{"iteration": 3, "loss": 2.0}, {"iteration": 3, "loss": 1.5}, {"iteration": 4, "loss": 1.0}])
        out = load_lifecycle(str(p))
        assert out[3]["loss"] == 1.5
        assert out[4]["loss"] == 1.0

    def test_book_maps_ckpt_to_iteration_minus_one(self, tmp_path):
        p = tmp_path / "book.jsonl"
        _write(p, [{"ckpt": "current_net_b8c128_iter236.pth.tar", "value_accuracy": 0.8}])
        out = load_book(str(p))
        assert 235 in out
        assert out[235]["value_accuracy"] == 0.8

    def test_suite_join_via_output_hash(self, tmp_path):
        life = tmp_path / "life.jsonl"
        _write(life, [{"iteration": 100, "candidate_output_hash": "abc"}])
        suite = tmp_path / "suite.jsonl"
        _write(suite, [{"candidate_checkpoint_hash": "abc", "policy_ce": 2.0, "policy_kl": 0.5},
                       {"candidate_checkpoint_hash": "abc", "policy_ce": 3.0, "policy_kl": 0.7}])
        out = load_suite(str(suite), load_lifecycle(str(life)))
        assert out[100]["policy_ce"] == 2.5
        assert out[100]["policy_kl"] == 0.6


class TestWindowsTests:
    def test_select_modes(self):
        iters = list(range(220, 236))
        assert select_iters(iters, "all") == iters
        assert select_iters(iters, "rolling", anchor=235, window=10) == list(range(226, 236))
        assert select_iters(iters, "block", start=222, end=224) == [222, 223, 224]
        assert select_iters(iters, "single", anchor=235) == [235]

    def test_build_series_collects_metrics(self):
        life = {10: {"final_train_loss": 1.0, "best_val_loss": 1.5, "external_data_count": 200,
                     "unique_rows_after_dedup": 100}}
        book = {10: {"value_accuracy": 0.8, "win_move_top5": 0.6}}
        suite = {10: {"policy_ce": 2.0}}
        perf = {10: {"selfplay_s": 300.0}}
        s = build_series(life, book, suite, perf, [10])
        assert s["training"]["final_train_loss"] == {10: 1.0}
        assert s["book"]["value_accuracy"] == {10: 0.8}
        assert s["suite"]["policy_ce"] == {10: 2.0}
        assert s["data"]["external_data_count"] == {10: 200.0}
        assert s["resource"]["selfplay_s"] == {10: 300.0}
        assert s["training"]["best_val_loss"] == {10: 1.5}
