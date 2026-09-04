"""Phase-2 auditability tests: sampling mode, book accounting, pair accounting,
non-inferiority contract, and retrospective backfill tagging."""

import json

import pytest

from search.mcts import POSITION_SAMPLING_MODE, check_sampling_config

# ---------------------------------------------------------------------------
# 1. Validated position_sampling_mode setting + zero semantics
# ---------------------------------------------------------------------------


class TestSamplingModeConfigTests:
    def test_allowed_modes_constant_matches_implementation(self):
        from config import ALLOWED_POSITION_SAMPLING_MODES

        assert POSITION_SAMPLING_MODE in ALLOWED_POSITION_SAMPLING_MODES
        assert list(ALLOWED_POSITION_SAMPLING_MODES) == [POSITION_SAMPLING_MODE]

    def test_omitted_mode_resolves_to_default(self):
        from config import MCTSSettings

        assert MCTSSettings().position_sampling_mode == "evenly_spaced_v1"
        assert (
            MCTSSettings(position_sampling_mode="evenly_spaced_v1").position_sampling_mode
            == MCTSSettings().position_sampling_mode
        )

    def test_negative_cap_and_unknown_mode_fail_closed(self):
        from config import ALLOWED_POSITION_SAMPLING_MODES

        with pytest.raises(ValueError):
            check_sampling_config(-1, POSITION_SAMPLING_MODE)
        with pytest.raises(ValueError):
            check_sampling_config(40, "not_a_real_mode")
        with pytest.raises(ValueError):
            check_sampling_config(40, ALLOWED_POSITION_SAMPLING_MODES[0] + "_v999")

    def test_cap_zero_is_inactive_for_any_valid_mode(self):
        # cap 0 => retain every row; the guard permits any (validated) mode.
        assert check_sampling_config(0, POSITION_SAMPLING_MODE) == 0
        assert check_sampling_config(None, POSITION_SAMPLING_MODE) == 0

    def test_config_loader_rejects_unknown_mode(self, tmp_path):
        import config as config_module

        cfg_path = tmp_path / "settings.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "general": {},
                    "mcts": {"max_positions_per_game": 40, "position_sampling_mode": "nope"},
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

    def test_confirm_contract_from_config(self):
        from dataclasses import asdict

        from config import load_config
        from evaluation.confirm_contract import load_confirm_contract

        contract = load_confirm_contract(load_config())
        assert contract.margin_elo == 10.0
        assert 0 < contract.alpha < 1 and 0 < contract.beta < 1
        assert contract.max_pairs == max(1, contract.max_games // 2)
        d = asdict(contract)
        assert "-10.0" in d["declared_h0"] or "<= -10.0" in d["declared_h0"]


# ---------------------------------------------------------------------------
# 2. Book accounting (explicit population; FEN-set mismatch fails)
# ---------------------------------------------------------------------------


def _fake_results(fens_classes):
    out = []
    for (fen, cls) in fens_classes:
        winning = ["e2e4"] if cls in ("won", "lost") else []
        out.append(
            {
                "fen": fen,
                "classification": cls,
                "value": 1.0 if cls == "won" else (-1.0 if cls == "lost" else 0.05),
                "winning_moves": winning,
                "top5": ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3"],
            }
        )
    return out


class TestBookAccountingTests:
    def test_population_and_identical_eligible_sets(self):
        from tools.run_positions_ab_eval import _book_accounting_core

        base = [
            ("a", "won"),
            ("b", "lost"),
            ("c", "won"),
            ("d", "unproven"),
            ("e", "lost"),
        ]
        res = _fake_results(base)
        acc = _book_accounting_core(res, list(res), None, positions=5, seed=7)
        assert acc["n"] == 4  # 2 won + 2 lost, unproven excluded
        assert acc["eligible_set_identical"] is True
        assert len(acc["paired_fen_set_hash"]) == 64
        assert acc["bootstrap_resamples"] == 10000
        assert acc["mean_delta_candidate_minus_control"] == 0.0  # identical arms
        assert acc["label"].startswith("paired checkpoint comparison")

    def test_fen_set_mismatch_fails_closed(self):
        from tools.run_positions_ab_eval import _book_accounting_core

        res_c = _fake_results([("a", "won"), ("b", "lost")])
        res_b = _fake_results([("a", "won"), ("c", "won")])  # different FEN
        with pytest.raises(RuntimeError):
            _book_accounting_core(res_c, res_b, None, positions=2, seed=7)

    def test_accuracy_counts(self):
        from tools.run_positions_ab_eval import _book_accounting_core

        res_c = _fake_results([("a", "won"), ("b", "lost")])  # both correct
        res_b = _fake_results([("a", "won"), ("b", "lost")])
        acc = _book_accounting_core(res_c, res_b, None, positions=2, seed=7)
        assert acc["candidate_value_accuracy"] == 1.0
        assert acc["control_value_accuracy"] == 1.0


# ---------------------------------------------------------------------------
# 3. Direct-arena game/pair accounting
# ---------------------------------------------------------------------------


def _fake_arena(games_total=2, pair_outcomes=1):
    results = {
        "games": games_total,
        "candidate_wins": 1,
        "baseline_wins": 0,
        "draws": 0,
        "reads": 200,
        "temperature_tau": 0.0,
        "seed": 0,
        "suite_hash": "abc",
        "fen_suite": "mini.fen",
        "game_results": [
            {
                "candidate_color": "white",
                "candidate_score": 1.0,
                "start_fen": "fen1",
            },
            {
                "candidate_color": "black",
                "candidate_score": 1.0,
                "start_fen": "fen1",
            },
        ],
        "pair_outcomes": [{"pair": 1, "outcome": "2-0", "score": 2.0}] if pair_outcomes else [],
    }
    return results


class TestArenaAccountingTests:
    def test_games_never_conflated_with_pairs(self):
        from tools.run_positions_ab_eval import _arena_accounting

        acc = _arena_accounting("cmp", _fake_arena(), "sha")
        assert acc["games_total"] == 2
        assert acc["complete_color_swapped_pairs"] == 1
        assert acc["incomplete_pairs"] == 0
        assert acc["fen_coverage"]["unique_fens_seen"] == 1
        assert acc["candidate_white_score"] == 1.0
        assert acc["candidate_black_score"] == 1.0

    def test_incomplete_pairs_are_counted_not_hidden(self):
        from tools.run_positions_ab_eval import _arena_accounting

        res = _fake_arena(games_total=3, pair_outcomes=1)
        acc = _arena_accounting("cmp", res, "sha")
        assert acc["complete_color_swapped_pairs"] == 1
        assert acc["incomplete_pairs"] == 1


# ---------------------------------------------------------------------------
# 4. Non-inferiority decisive-pair SPRT
# ---------------------------------------------------------------------------


class TestNoninferiorityTests:
    def test_accept_when_candidate_dominates_pairs(self):
        from evaluation.noninferiority import noninferiority_sprt

        r = noninferiority_sprt([2.0] * 80, margin_elo=10, alpha=0.05, beta=0.10, max_pairs=80)
        assert r["stop_reason"] == "accept_noninferiority"
        assert 0 < r["decisive_pairs"] <= 80  # SPRT may stop early at the boundary
        assert r["split_pairs"] == 0
        assert r["successes"] == r["decisive_pairs"]

    def test_reject_when_candidate_loses_decisive_pairs(self):
        from evaluation.noninferiority import noninferiority_sprt

        r = noninferiority_sprt([0.0] * 80, margin_elo=10, alpha=0.05, beta=0.10, max_pairs=80)
        assert r["stop_reason"] == "reject_noninferiority"
        assert 0 < r["decisive_pairs"] <= 80
        assert r["successes"] == 0

    def test_inconclusive_at_budget(self):
        from evaluation.noninferiority import noninferiority_sprt

        # Equal mix of decisive wins/losses -> cannot resolve within budget.
        pairs = [2.0, 0.0] * 20
        r = noninferiority_sprt(pairs, margin_elo=10, alpha=0.05, beta=0.10, max_pairs=40)
        assert r["stop_reason"] == "max_pairs_inconclusive"

    def test_split_pairs_never_decide(self):
        from evaluation.noninferiority import decisive_pair_success, noninferiority_sprt

        assert decisive_pair_success(1.0) is None
        r = noninferiority_sprt([1.0] * 100, margin_elo=10, alpha=0.05, beta=0.10, max_pairs=100)
        assert r["decisive_pairs"] == 0
        assert r["stop_reason"] == "max_pairs_inconclusive"

    def test_no_mid_pair_stop_contract_fields(self):
        from evaluation.noninferiority import noninferiority_sprt

        r = noninferiority_sprt([2.0] * 80, margin_elo=10, alpha=0.05, beta=0.10, max_pairs=80)
        assert r["stop_reason"] in (
            "accept_noninferiority",
            "reject_noninferiority",
            "max_pairs_inconclusive",
        )
        assert r["outcome"] in ("accept_noninferiority", "reject_noninferiority", "inconclusive")


# ---------------------------------------------------------------------------
# 5. Retrospective backfill is tagged descriptive, never a confirmation
# ---------------------------------------------------------------------------


def test_backfill_is_retrospective_descriptive(monkeypatch, tmp_path):
    from tools import run_positions_ab as ab

    prod = tmp_path / "prodroot"
    (prod / "datasets" / "watkins").mkdir(parents=True)
    lines = [
        json.dumps({"classification": "won"}),
        json.dumps({"classification": "lost"}),
        json.dumps({"classification": "unproven"}),
    ]
    (prod / "datasets" / "watkins" / "book_positions.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (prod / "datasets" / "watkins" / "manifest.json").write_text(
        json.dumps([{"corpus": "book_positions.jsonl", "corpus_hash": "bcee36556eed4fb5", "positions": 3}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(ab, "ROOT", str(prod))
    exp = tmp_path / "exp"
    (exp / "evaluation").mkdir(parents=True)
    (exp / "experiment_manifest.json").write_text(
        json.dumps({"run_id": "abfull", "experiment_id": "posab", "report_kind": None}), encoding="utf-8"
    )
    (exp / "evaluation" / "final_evaluation_report.json").write_text(
        json.dumps({"evals": {"book_paired_bootstrap_sample40_minus_control": {"n": 3026}}}), encoding="utf-8"
    )
    import argparse

    rc = ab._command_backfill(argparse.Namespace(exp=str(exp)))
    assert rc == 0
    addendum = json.loads((exp / "evaluation" / "retrospective_accounting.json").read_text(encoding="utf-8"))
    assert addendum["report_kind"] == "retrospective_descriptive"
    assert addendum["abfull_did_not_use_confirm_contract"] is True
    assert addendum["preregistered_confirmation_required"] is True
    assert addendum["book_accounting"]["full_corpus_positions"] == 3
    assert addendum["book_accounting"]["eligible_labeled_positions"] == 2
    assert addendum["book_accounting"]["excluded_unproven_positions"] == 1
    # original authoritative report is untouched
    original = json.loads((exp / "evaluation" / "final_evaluation_report.json").read_text(encoding="utf-8"))
    assert "report_kind" not in original


def test_evaluator_hash_mismatch_fails_before_any_game(tmp_path):
    from tools.run_positions_ab_eval import _require_sha256

    p = tmp_path / "ckpt.pth.tar"
    p.write_bytes(b"weights")
    with pytest.raises(SystemExit):
        _require_sha256(str(p), "0" * 64, "candidate")
