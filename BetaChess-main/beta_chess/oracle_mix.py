"""Oracle value rows for the VALUE_PILOT_SFV V3 mix.

The opening-book corpus stores proof classifications, not always exact
side-to-move WDL.  The inventory rule is used here:

    (won, white) or (lost, black) -> WDL_STM +1
    (lost, white) or (won, black) -> WDL_STM -1
    anything else                 -> value weight 0 (not trained on)

Training rows repeat each non-held-out position at most ``cap`` times.  The
held-out opening line is removed before any repeat.
"""
from __future__ import annotations

import gzip
import json
import os
import tempfile
from pathlib import Path

import chess.variant

from beta_chess.human_shards import build_shards

ORACLE_SOURCE = "oracle"


def wdl_stm(row: dict) -> float | None:
    cls = str(row.get("classification", "")).lower()
    side = str(row.get("side_to_move", "")).lower()
    if (cls, side) in (("won", "white"), ("lost", "black")):
        return 1.0
    if (cls, side) in (("lost", "white"), ("won", "black")):
        return -1.0
    return None


def load_oracle_rows(corpus, *, holdout_line: str = "f3d5_new") -> list[dict]:
    """Read the corpus, dropping the held-out line and unusable positions."""
    rows = []
    with open(corpus) as f:
        for line in f:
            row = json.loads(line)
            if str(row.get("line", "")) == holdout_line:
                continue
            board = chess.variant.AntichessBoard(row["fen"])
            moves = list(board.legal_moves)
            if not moves:
                continue
            rows.append(
                {
                    "fen": row["fen"],
                    "line": row.get("line", ""),
                    "move_uci": moves[0].uci(),
                    "wdl_stm": wdl_stm(row),
                    "classification": row.get("classification", ""),
                    "side_to_move": row.get("side_to_move", ""),
                }
            )
    return rows


def repeat_capped(rows, *, cap: int = 5) -> list[dict]:
    if cap < 1:
        raise ValueError("cap must be >= 1")
    return [row for row in rows for _ in range(int(cap))]


def write_oracle_training_shard(
    corpus,
    out_dir,
    *,
    holdout_line: str = "f3d5_new",
    cap: int = 5,
    lambda_h: float = 1.0,
) -> dict:
    """Build an oracle-only shard dir with source tag ``oracle``."""
    rows = repeat_capped(load_oracle_rows(corpus, holdout_line=holdout_line), cap=cap)
    if not rows:
        raise RuntimeError("no oracle training rows after holdout filtering")
    fd, tmp_name = tempfile.mkstemp(suffix=".jsonl.gz")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with gzip.open(tmp, "wt") as f:
            for row in rows:
                exact = row["wdl_stm"] is not None
                f.write(
                    json.dumps(
                        {
                            "fen": row["fen"],
                            "move_uci": row["move_uci"],
                            "wdl_stm": row["wdl_stm"] or 0.0,
                            # Zero policy weight: oracle rows only teach value.
                            "rating_factor": 0.0,
                            "length_factor": 1.0,
                            "speed_factor": 1.0,
                            "outcome_reliability": 1.0 if exact else 0.0,
                            "game_length_plies": 1,
                        }
                    )
                    + "\n"
                )
        manifest = build_shards(
            [tmp], out_dir, lambda_h=float(lambda_h), source_label=ORACLE_SOURCE
        )
    finally:
        tmp.unlink(missing_ok=True)
    manifest["cap"] = int(cap)
    manifest["lambda_h"] = float(lambda_h)
    manifest["holdout_line"] = holdout_line
    manifest["exact_rows"] = sum(1 for row in rows if row["wdl_stm"] is not None)
    return manifest
