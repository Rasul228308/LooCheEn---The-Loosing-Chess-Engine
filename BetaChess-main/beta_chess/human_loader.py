"""Load prepared human Antichess rows (JSONL.gz) into ColumnarData with legal masks.

The prepared row files (API v2 and monthly P1) store `fen` + `move_uci` and
per-row contract weights, not encoded states. This module is the bridge that
turns those rows into the columnar representation the trainer consumes:

- state  = encoding.encode_board(board).T -> (16,8,8) float32 CHW
- policy = one-hot over the played move             (source=human, code 6)
- legal  = encoding.legal_action_indices(board)     CSR mask for legal-masked CE
- value  = wdl_stm (already +1 / 0 / -1 side-to-move)
- policy_weight = rating_factor * length_factor * speed_factor
- value_weight  = outcome_reliability

Self-play/legacy rows do NOT carry a legal mask; human rows always do, so the
trainer can apply legal-masked policy CE only where the mask is present.

`cap` performs a uniform subsample: a first streaming pass counts lines (fast,
no chess work), then a second pass processes only the sampled indices. This
keeps the per-row encode work bounded by `cap` instead of the full corpus.

Memory: the full corpus is preallocated once (a single contiguous CHW states
array) and filled in place, so we never hold a Python list of per-row arrays
plus a stacked copy at the same time (that path OOM'd the first iteration-1
attempt at ~31 GB peak). Peak memory is ~16.5 GB for the 3.87M-row P1 corpus.
"""
from __future__ import annotations

import gzip
import json
import math
from collections.abc import Sequence

import chess
import chess.variant
import numpy as np

from beta_chess.data_loader import SOURCE_CODES, ColumnarData
from encoding import encode_action, encode_board, legal_action_indices

HUMAN = SOURCE_CODES["human"]


def _row_value(row: dict) -> float:
    # wdl_stm is +1 (side-to-move win), 0 (draw), -1 (loss). Matches the
    # scalar-value convention consumed by ChessLoss.scalar_value_to_wdl:
    #   > 0.5 -> win, < -0.5 -> loss, else draw.
    v = row.get("wdl_stm")
    if v is None:
        v = row.get("value", 0.0)
    return float(v)


def _policy_weight(row: dict) -> float:
    rf = float(row.get("rating_factor", 1.0))
    lf = float(row.get("length_factor", 1.0))
    sf = float(row.get("speed_factor", 1.0))
    return rf * lf * sf


def _value_weight(row: dict, lambda_h: float) -> float:
    # Contract: human_value = 0.5 * lambda_h * mean(vce * reliability). The
    # trainer's ChessLoss applies VALUE_LOSS_WEIGHT (0.5) * value_weight, so we
    # fold lambda_h in here: value_weight = reliability * lambda_h.
    return float(row.get("outcome_reliability", 1.0)) * lambda_h


def _count_lines(paths: Sequence[str]) -> int:
    total = 0
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for _ in fh:
                total += 1
    return total


def load_human_jsonl(
    paths: Sequence[str],
    *,
    cap: int | None = None,
    seed: int = 235,
    quiet: bool = False,
    lambda_h: float = 0.035,
) -> ColumnarData:
    """Parse human row files into ColumnarData.

    ``paths`` are the prepared JSONL.gz files. Rows with a played move that is
    not legal in its FEN are dropped (fail-closed) and counted, since a legal
    mask cannot be built for them.

    ``lambda_h`` scales the human value loss (contract `lambda_h`), folded into
    each row's value_weight so the trainer's generic ChessLoss matches the
    human-only contract exactly.

    Preallocates one contiguous CHW states array sized to the (upper-bounded)
    row count and fills in place; never holds both a list of per-row arrays and
    a stacked copy simultaneously.
    """
    total = _count_lines(paths)
    keep: set[int] | None = None
    if cap is not None and total > cap:
        rng = np.random.default_rng(seed)
        keep = {int(x) for x in rng.choice(total, size=cap, replace=False)}

    capacity = cap if cap is not None else total
    states_a = np.empty((capacity, 16, 8, 8), dtype=np.float32)
    played_a = np.empty(capacity, dtype=np.int64)
    values_a = np.empty(capacity, dtype=np.float32)
    q_values_a = np.empty(capacity, dtype=np.float32)
    policy_weights_a = np.empty(capacity, dtype=np.float32)
    value_weights_a = np.empty(capacity, dtype=np.float32)
    legal_lengths_a = np.empty(capacity, dtype=np.int64)

    # Legal-move CSR grows geometrically (unknown total upfront).
    legal_buf = np.empty(max(1024, capacity * 8), dtype=np.int64)
    legal_pos = 0

    seen = 0
    illegal = 0
    n = 0
    line_index = 0

    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if keep is not None and line_index not in keep:
                    line_index += 1
                    continue
                line_index += 1
                row = json.loads(line)
                seen += 1
                fen = row["fen"]
                move_uci = row["move_uci"]
                try:
                    board = chess.variant.AntichessBoard(fen)
                    move = board.parse_uci(move_uci)
                    if move not in board.legal_moves:
                        illegal += 1
                        continue
                except Exception:
                    illegal += 1
                    continue

                legal = np.asarray(legal_action_indices(board), dtype=np.int64)
                action = encode_action(move, board)
                m = int(legal.shape[0])
                if legal_pos + m > legal_buf.size:
                    new_buf = np.empty(max(legal_buf.size * 2, legal_pos + m), dtype=np.int64)
                    new_buf[:legal_pos] = legal_buf[:legal_pos]
                    legal_buf = new_buf
                legal_buf[legal_pos : legal_pos + m] = legal
                legal_pos += m

                states_a[n] = np.transpose(encode_board(board), (2, 0, 1))
                played_a[n] = action
                values_a[n] = _row_value(row)
                q_values_a[n] = _row_value(row)
                policy_weights_a[n] = _policy_weight(row)
                value_weights_a[n] = _value_weight(row, lambda_h)
                legal_lengths_a[n] = m
                n += 1

    states_a = states_a[:n]
    played_a = played_a[:n]
    values_a = values_a[:n]
    q_values_a = q_values_a[:n]
    policy_weights_a = policy_weights_a[:n]
    value_weights_a = value_weights_a[:n]
    legal_lengths_a = legal_lengths_a[:n]
    legal_flat_a = legal_buf[:legal_pos]
    legal_row_ptr = np.concatenate([[0], np.cumsum(legal_lengths_a)]).astype(np.int64)

    cd = ColumnarData(
        states=states_a,
        policy_indices=played_a,
        policy_probs=np.ones(n, dtype=np.float32),
        policy_row_ptr=np.arange(n + 1, dtype=np.int64),
        legal_indices=legal_flat_a,
        legal_row_ptr=legal_row_ptr,
        values=values_a,
        q_values=q_values_a,
        policy_weights=policy_weights_a,
        value_weights=value_weights_a,
        sources=np.full(n, HUMAN, dtype=np.int8),
        moves_left=np.full(n, math.nan, dtype=np.float32),
    )
    if not quiet:
        print(f"[human_loader] seen={seen} illegal={illegal} kept={n}")
    return cd
