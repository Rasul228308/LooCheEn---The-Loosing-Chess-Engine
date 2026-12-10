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
    assert [row["wdl_stm"] for row in rows] == [1.0, -1.0, None]
    repeated = repeat_capped(rows, cap=2)
    assert len(repeated) == 6
    assert max(Counter((row["fen"], row["classification"]) for row in repeated).values()) == 2


def test_wdl_sign_independent_of_colour_500_500():
    from beta_chess.oracle_mix import wdl_stm

    for colour in ("white", "black"):
        for cls, want in (("won", 1.0), ("lost", -1.0), ("unproven", None)):
            for _ in range(500 if cls != "unproven" else 1):
                assert wdl_stm({"classification": cls,
                                "side_to_move": colour}) == want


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


# ---------------------------------------------------------------------------
# S1a: Watkins win-tree labels must be side-to-move relative for both colours.
# Truth comes from the tree (odd depth = WON for STM, even = LOST), replayed
# and structurally checked with python-chess exactly like sfv_s6_label_parity.
# ---------------------------------------------------------------------------


def _train_trees():
    book_dir = APP / "datasets/opening_book"
    # Held-out f3d5_new.proof is deliberately excluded.
    return (
        sorted(book_dir.glob("*.done"))
        + sorted(book_dir.glob("*.rev"))
    )


def _child_indices(mm, first):
    from tools.watkins_book import win_node_info

    out = []
    j = int(first)
    while j:
        out.append(j)
        j = int(win_node_info(int(mm[j - 1]["data"]), j)["sibling"])
        if len(out) > 200:
            break
    return out


def _walk_label_sample(mm, prolog, rng):
    """One random walk; yields (fen, turn, truth, kids, legal_after)."""
    from tools.watkins_book import move_to_notation, win_node_info

    board = chess.variant.AntichessBoard(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
    )
    for raw in prolog:
        board.push(board.parse_uci(move_to_notation(int(raw))))
    idx, depth = 1, 1
    while idx and depth <= 400:
        data = int(mm[idx - 1]["data"])
        mv = move_to_notation(int(mm[idx - 1]["move"]))
        try:
            move = board.parse_uci(mv)
        except ValueError:
            return
        if move not in board.legal_moves:
            return
        board.push(move)
        info = win_node_info(data, idx)
        if info["kind"] != "child":
            return
        legal = {m.uci() for m in board.legal_moves}
        kids = [move_to_notation(int(mm[j - 1]["move"])) for j in _child_indices(mm, idx + 1)]
        truth = 1.0 if depth % 2 == 1 else -1.0
        yield board.fen(), board.turn, truth, kids, legal
        choices = _child_indices(mm, idx + 1)
        if not choices:
            return
        idx, depth = rng.choice(choices), depth + 1


def collect_label_samples(want: int = 200, seed: int = 235):
    """Walk the train trees; return ({turn: [(fen, truth)]}, structural_bad)."""
    import random

    from tools.watkins_book import open_win_tree

    trees = _train_trees()
    rng = random.Random(seed)
    got = {True: [], False: []}  # turn -> [(fen, truth)]
    structural = 0
    walks = 0
    ti = 0
    while (len(got[True]) < want or len(got[False]) < want) and walks < 20000:
        path = trees[ti % len(trees)]
        ti += 1
        walks += 1
        mm, _size, prolog = open_win_tree(str(path))
        try:
            for fen, turn, truth, kids, legal in _walk_label_sample(mm, prolog, rng):
                # Structural certificate check (sfv_s6 parity logic).
                if any(k not in legal for k in kids):
                    structural += 1
                if turn and len(got[True]) < want:
                    got[True].append((fen, truth))
                elif (not turn) and len(got[False]) < want:
                    got[False].append((fen, truth))
                if len(got[True]) >= want and len(got[False]) >= want:
                    break
        finally:
            del mm
    return got, structural


def test_watkins_labels_match_tree_for_both_colours():
    import pytest

    from beta_chess.oracle_mix import wdl_stm

    if not _train_trees():
        pytest.skip("no Watkins train trees present")

    want = 200
    got, structural = collect_label_samples(want)
    assert len(got[True]) == want
    assert len(got[False]) == want
    assert structural == 0

    def label_ok(samples, side):
        bad = 0
        for _fen, truth in samples:
            cls = "won" if truth > 0 else "lost"
            row = {"classification": cls, "side_to_move": side}
            if wdl_stm(row) != truth:
                bad += 1
        return bad

    def buggy_ok(samples, turn_is_white):
        # The pre-fix path flipped every black-to-move label.
        bad = 0
        for _fen, truth in samples:
            cls = "won" if truth > 0 else "lost"
            side = "white" if turn_is_white else "black"
            value = 1.0 if cls == "won" else -1.0
            if side == "black":
                value = -value
            if value != truth:
                bad += 1
        return bad

    assert label_ok(got[True], "white") == 0
    assert label_ok(got[False], "black") == 0
    # And the old buggy path must fail this test.
    assert buggy_ok(got[True], True) == 0
    assert buggy_ok(got[False], False) == want
