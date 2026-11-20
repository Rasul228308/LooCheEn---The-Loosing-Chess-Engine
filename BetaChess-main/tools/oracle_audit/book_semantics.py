#!/usr/bin/env python3
"""Book marker semantics and the disproof trap.

A `.book` node's `good`/`bad` fields describe side-to-move success/failure
under Watkins' White-must-win regime.  They are not a fixed White WDL.

Run:
    /home/youpiter/work/venv/bin/python book_semantics.py
"""

from __future__ import annotations


def classify(marker: str, side_to_move: str) -> str:
    if marker == "won":
        return "WHITE_WIN" if side_to_move == "white" else "BLACK_SUCCESS_OR_DRAW"
    if marker == "lost":
        return "WHITE_CANNOT_WIN" if side_to_move == "white" else "WHITE_WIN"
    if marker == "draw":
        return "DRAW_OR_BLACK_SUCCESS"
    return "UNPROVEN"


def exact_white_wdl(marker: str, side_to_move: str) -> int | None:
    """Return +1 only for a decisive White win; otherwise no exact label."""
    label = classify(marker, side_to_move)
    if label == "WHITE_WIN":
        return 1
    return None


def main() -> int:
    assert classify("won", "white") == "WHITE_WIN"
    assert classify("lost", "black") == "WHITE_WIN"
    assert classify("lost", "white") == "WHITE_CANNOT_WIN"
    assert classify("won", "black") == "BLACK_SUCCESS_OR_DRAW"
    assert classify("draw", "white") == "DRAW_OR_BLACK_SUCCESS"
    assert classify("unproven", "black") == "UNPROVEN"

    assert exact_white_wdl("won", "white") == 1
    assert exact_white_wdl("lost", "black") == 1
    assert exact_white_wdl("lost", "white") is None, "disproof must not become -1"
    assert exact_white_wdl("won", "black") is None, "Black success may be only a draw"
    assert exact_white_wdl("draw", "white") is None

    print("PASS won/White and lost/Black are decisive White wins")
    print("PASS lost/White is WHITE_CANNOT_WIN, not a decisive loss")
    print("PASS won/Black is BLACK_SUCCESS_OR_DRAW, not necessarily a Black win")
    print("PASS draw/unproven are not exact three-class labels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
