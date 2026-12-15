"""S4 Watkins pool upgrade: registry, method B sampling, repeats, share."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diagnostics"))

import v4w_round_data as rd  # noqa: E402
import v4w_watkins_registry as reg  # noqa: E402


def test_registry_train_and_holdout():
    data = reg.load()
    names = {t["name"] for t in data["trees"]}
    assert "f3d5_new.proof" in names
    train = [t for t in data["trees"] if t["role"] == "train"]
    holdout = [t for t in data["trees"] if t["role"] == "holdout"]
    assert len(train) == 8
    assert [t["name"] for t in holdout] == ["f3d5_new.proof"]
    for t in data["trees"]:
        assert t["format"] == reg.FORMAT
        assert t["root_result_for_stm"] == "won"
        assert t["node_count"] > 1_000_000
        assert t["parity_ok"] is True
        assert t["parity"]["mismatches"] == 0
        assert t["parity"]["black_to_move"] >= reg.MIN_BLACK
        assert Path(ROOT / t["path"]).exists()


def test_train_trees_uses_registry_filter(monkeypatch):
    fake = [
        {"path": "datasets/opening_book/easy12.done", "role": "train",
         "parity_ok": True},
        {"path": "datasets/opening_book/e3c6.done", "role": "train",
         "parity_ok": False},
        {"path": "datasets/opening_book/f3d5_new.proof", "role": "holdout",
         "parity_ok": True},
        {"path": "datasets/opening_book/missing.done", "role": "train",
         "parity_ok": True},
    ]
    monkeypatch.setattr(rd, "_registry_entries", lambda *a, **k: fake)
    trees = [t.name for t in rd._train_trees()]
    assert trees == ["easy12.done"]


def test_oracle_share_math():
    assert rd.oracle_rows_for_share(6_912_000, 0.10) == 768_000
    assert rd.oracle_rows_for_share(6_912_000, 0.20) == 1_728_000
    n5 = rd.oracle_rows_for_share(6_912_000, 0.05)
    assert n5 % 2 == 0
    for want, share in ((768_000, 0.10), (1_728_000, 0.20), (n5, 0.05)):
        frac = want / (6_912_000 + want)
        assert abs(frac - share) < 1e-4


def _rows_by_key(rows):
    out = {}
    for r in rows:
        key = rd.key_of_fen(r["fen"])
        out.setdefault(key, []).append(r)
    return out


@pytest.mark.parametrize("want,seed", [(800, 235 + 7)])
def test_sample_oracle_method_b(tmp_path, want, seed):
    forbidden = np.empty((0, 2), dtype=np.uint64)
    rows = rd.sample_oracle(7, tmp_path, want, forbidden, lambda *a: None)
    assert len(rows) == want
    assert all(r["line_id"] for r in rows)
    by_key = _rows_by_key(rows)
    assert max(len(v) for v in by_key.values()) <= rd.MAX_KEY_REPEATS
    for group in by_key.values():
        labels = {r["wdl_stm"] for r in group}
        assert len(labels) == 1, "same key with different labels"
    won = sum(r["wdl_stm"] > 0 for r in rows)
    lost = sum(r["wdl_stm"] < 0 for r in rows)
    assert abs(won - lost) <= 2
    targets = sum(1 for r in rows if r["policy_weight"] > 0)
    assert targets > 0
    assert all(r["policy_weight"] <= 0.1 for r in rows)
    # B1 parity regression: depth 1 after the first winning move is WON for
    # STM; odd depth -> +1, even depth -> -1. Targets must be legal replies
    # from the recorded side-to-move position, never opponent replies.
    import chess.variant
    for r in rows:
        assert r["wdl_stm"] == (1.0 if r["depth"] % 2 == 1 else -1.0), r
        if r["wdl_stm"] > 0:
            assert r["policy_targets_uci"] and r["policy_weight"] > 0, r
            legal = {m.uci() for m in
                     chess.variant.AntichessBoard(fen=r["fen"]).legal_moves}
            assert set(r["policy_targets_uci"]) <= legal, r
        else:
            assert r["policy_targets_uci"] == [] and r["policy_weight"] == 0.0, r
    assert (tmp_path / "oracle_used_digests_r7.npy").exists()


def test_sample_oracle_respects_forbidden(tmp_path):
    forbidden = np.empty((0, 2), dtype=np.uint64)
    rows = rd.sample_oracle(8, tmp_path, 200, forbidden, lambda *a: None)
    banned_key = rd.key_of_fen(rows[0]["fen"])
    lo, hi = rd.digest(banned_key)
    forb = np.asarray([(lo, hi)], dtype=np.uint64)
    rows2 = rd.sample_oracle(8, tmp_path, 200, forb, lambda *a: None)
    assert all(rd.key_of_fen(r["fen"]) != banned_key for r in rows2)
