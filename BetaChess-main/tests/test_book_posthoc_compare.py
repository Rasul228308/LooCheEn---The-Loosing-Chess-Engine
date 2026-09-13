"""P3A book post-hoc comparison unit tests (pure; no GPU, no checkpoint loading)."""

import json

from tools.book_posthoc_compare import (
    NEAR_TIE_RULE,
    _value_correct,
    _win_top5_hit,
    canonical_rows,
    compute_metrics,
    near_tie,
    ordered_fen_list_hash,
    paired_bootstrap,
)


def _row(fen, cls="won", value=1.0, top1="a1", winning=("a1",)):
    return {
        "fen": fen,
        "fen_hash": fen[::-1],  # deterministic surrogate hash
        "classification": cls,
        "line": "g3",
        "depth": 1,
        "value": value,
        "top1": top1,
        "top5": [top1, "a2", "a3", "a4", "a5"],
        "winning_moves": list(winning),
        "moves": {top1: "win"},
        "legal_move_count": 5,
        "top1_margin": 0.3,
        "top5_boundary_margin": None,
    }


class TestCanonicalRowsTests:
    def test_canonical_is_deterministic_and_sorted(self):
        rows = [_row("fen-b", value=0.123456789), _row("fen-a", value=-0.5)]
        a = canonical_rows(rows)
        b = canonical_rows(list(reversed(rows)))
        assert a == b
        assert [r["fen_hash"] for r in a] == sorted(r["fen_hash"] for r in a)
        assert all(r["value"] == round(r["value"], 6) for r in a)

    def test_ordered_fen_hash_changes_with_order(self):
        recs = [{"fen": "f1"}, {"fen": "f2"}]
        assert ordered_fen_list_hash(recs) != ordered_fen_list_hash(
            list(reversed(recs))
        )


class TestNearTieTests:
    def test_near_tie_definition(self):
        assert near_tie(0.01, None) is True  # top-1 margin below rule
        assert near_tie(0.3, None) is False
        assert near_tie(0.3, 0.02) is True  # 5th/6th boundary margin below rule
        assert near_tie(0.3, 0.2) is False
        assert NEAR_TIE_RULE["top1_margin"] == 0.05
        assert NEAR_TIE_RULE["top5_boundary_margin"] == 0.05


class TestComputeMetricsTests:
    def test_value_and_win_metrics(self):
        rows = [
            _row("w1", cls="won", value=1.0, top1="m1", winning=("m1",)),
            _row("w2", cls="won", value=1.0, top1="bad", winning=("m1",)),
            _row("l1", cls="lost", value=-1.0, top1="x", winning=()),
            _row("u1", cls="unproven", value=1.0, top1="x", winning=()),
        ]
        m = compute_metrics(rows)
        assert m["sample_size"] == 4
        assert m["labeled_eligible"] == 3
        assert m["unproven"] == 1
        # won positions: w1 top1 in winning -> correct; w2 top1 not in winning
        assert m["win_move_top1"] == 0.5
        # value_accuracy over won+lost: w1 +, w2 +, l1 - => 3/3
        assert m["value_accuracy"] == 1.0
        assert m["per_class_value_accuracy"]["won"]["n"] == 2
        assert m["per_class_value_accuracy"]["lost"]["n"] == 1


class TestPairedBootstrapTests:
    def test_paired_bootstrap_sane_on_constructed_data(self):
        base = [
            _row(f"f{i:03d}", cls="won", value=-1.0, top1="bad", winning=("m",))
            for i in range(200)
        ]
        final = [
            _row(f"f{i:03d}", cls="won", value=1.0, top1="m", winning=("m",))
            for i in range(200)
        ]
        res = paired_bootstrap(final, base, seed=7, resamples=2000)
        # final always correct (1.0), base never (-1.0) -> delta ~ +1.0
        assert res["n_eligible_paired"] == 200
        assert res["mean_delta_final_minus_base"] > 0.9
        lo, hi = res["bootstrap_95_ci"]
        assert lo > 0.9 and hi <= 1.0

    def test_paired_bootstrap_rejects_different_fen_sets(self):
        base = [_row(f"f{i:03d}") for i in range(100)]
        final = [_row(f"g{i:03d}") for i in range(100)]
        import pytest

        with pytest.raises(RuntimeError):
            paired_bootstrap(final, base)

    def test_serialization_is_stable(self):
        rows = [_row("fen-b", value=0.5), _row("fen-a", value=-0.25)]
        canon = canonical_rows(rows)
        s1 = json.dumps(canon, sort_keys=True)
        s2 = json.dumps(canon, sort_keys=True)
        assert s1 == s2


class TestStratifiedBootstrapTests:
    def _by_hash(self, rows):
        return {r["fen_hash"]: r for r in rows}

    def test_strata_separate_won_and_lost_directions(self):
        from tools.book_posthoc_compare import _paired_bootstrap

        base = [
            _row(f"w{i:03d}", cls="won", value=-1.0, top1="bad", winning=("m",))
            for i in range(120)
        ]
        base += [
            _row(f"l{i:03d}", cls="lost", value=-1.0, top1="x", winning=())
            for i in range(80)
        ]
        final = [
            _row(f"w{i:03d}", cls="won", value=1.0, top1="m", winning=("m",))
            for i in range(120)
        ]
        final += [
            _row(f"l{i:03d}", cls="lost", value=1.0, top1="x", winning=())
            for i in range(80)
        ]

        def _class(fen_map, cls):
            return {h: r for h, r in fen_map.items() if r["classification"] == cls}

        won = _paired_bootstrap(
            _class(self._by_hash(final), "won"),
            _class(self._by_hash(base), "won"),
            _value_correct,
            seed=7,
            resamples=2000,
        )
        lost = _paired_bootstrap(
            _class(self._by_hash(final), "lost"),
            _class(self._by_hash(base), "lost"),
            _value_correct,
            seed=7,
            resamples=2000,
        )
        assert won["n"] == 120 and won["mean_delta_final_minus_base"] > 0.9
        assert lost["n"] == 80 and lost["mean_delta_final_minus_base"] < -0.9

    def test_win_top5_indicator(self):
        row = _row("f1", cls="won", value=1.0, top1="a1", winning=("a3",))
        assert _win_top5_hit(row) is True  # a3 in top5 list
        row2 = _row("f2", cls="won", value=1.0, top1="a1", winning=("zz",))
        assert _win_top5_hit(row2) is False
