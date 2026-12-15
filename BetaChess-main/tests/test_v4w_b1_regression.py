"""B1 regression fixture: Watkins oracle rows must be STM-consistent.

Round 1-6 sampler had an off-by-one parity bug: value labels were inverted
and WON policy targets were opponent replies.  The fixture rows below come
from the fixed method-B round-7 pool and pin both invariants:
  * wdl_stm=+1 rows carry legal policy targets with policy_weight 0.1;
  * wdl_stm=-1 rows carry no policy targets and policy_weight 0.0;
  * move_uci and every policy target are legal from the recorded FEN.
"""
from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.variant
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "v4w_b1_oracle_fixture.json"


def test_b1_oracle_fixture_parity_and_legal_targets():
    data = json.loads(FIXTURE.read_text())
    rows = data["rows"]
    assert len(rows) == 12
    labels = {r["wdl_stm"] for r in rows}
    assert labels == {1.0, -1.0}
    for row in rows:
        board = chess.variant.AntichessBoard(fen=row["fen"])
        legal = {m.uci() for m in board.legal_moves}
        assert row["move_uci"] in legal, row
        targets = row["policy_targets_uci"]
        if row["wdl_stm"] > 0:
            assert targets, row
            assert set(targets) <= legal, row
            assert row["policy_weight"] == pytest.approx(0.1), row
        else:
            assert targets == [], row
            assert row["policy_weight"] == 0.0, row
