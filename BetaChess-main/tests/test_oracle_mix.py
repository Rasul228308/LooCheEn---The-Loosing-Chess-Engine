"""Oracle-mix coverage and held-out filtering (VALUE_PILOT_SFV S4b)."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import chess
import chess.variant
import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.data_loader import SOURCE_CODES  # noqa: E402
from beta_chess.human_shards import open_pool  # noqa: E402
from beta_chess.oracle_mix import (  # noqa: E402
    load_oracle_rows,
    repeat_capped,
    write_oracle_training_shard,
)

START = chess.variant.AntichessBoard().fen()


def _fen_after(move: str) -> str:
    b = chess.variant.AntichessBoard()
    b.push_uci(move)
    return b.fen()


def _corpus(path: Path) -> Path:
    lines = [
        {"fen": _fen_after("d2d4"), "line": "f3d5_new",
         "classification": "won", "side_to_move": "white"},
        {"fen": _fen_after("e2e4"), "line": "keep",
         "classification": "won", "side_to_move": "white"},
        {"fen": START, "line": "keep", "classification": "lost", "side_to_move": "black"},
        {"fen": START, "line": "keep", "classification": "unproven", "side_to_move": "white"},
    ]
    with open(path, "w") as f:
        for row in lines:
            f.write(json.dumps(row) + "\n")
    return path


def test_heldout_and_cap_filtering(tmp_path):
    rows = load_oracle_rows(_corpus(tmp_path / "c.jsonl"))
    assert len(rows) == 3
    assert all(row["line"] != "f3d5_new" for row in rows)
    assert [row["wdl_stm"] for row in rows] == [1.0, 1.0, None]
    repeated = repeat_capped(rows, cap=2)
    assert len(repeated) == 6
    assert max(Counter((row["fen"], row["classification"]) for row in repeated).values()) == 2


def test_oracle_shard_source_policy_and_value(tmp_path):
    corpus = _corpus(tmp_path / "c.jsonl")
    out = tmp_path / "oracle"
    manifest = write_oracle_training_shard(corpus, out, cap=2)
    assert manifest["rows"] == 6
    cd = open_pool(out)
    assert np.all(cd.sources == SOURCE_CODES["oracle"])
    assert np.all(cd.policy_weights == 0.0)
    assert np.allclose(cd.value_weights, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert np.all(cd.game_weights == 1.0)
    # Held-out line FEN must not intersect the rows sent to the builder.
    with open(corpus) as f:
        raw = [json.loads(line) for line in f]
    hold = {r["fen"] for r in raw if r["line"] == "f3d5_new"}
    train = {r["fen"] for r in load_oracle_rows(corpus)}
    assert hold
    assert hold.isdisjoint(train)
