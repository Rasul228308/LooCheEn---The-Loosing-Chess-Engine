#!/usr/bin/env python3
"""Verify the tiny Watkins win-tree fixture and its extraction contract.

The fixture is an 86-byte subtree extracted from a verified `e3c6.done`
win-tree.  It is intentionally small enough that the original C verifier
(`LOSINGv1/verify`) can certify it directly.

This script is deliberately self-contained.  It does not import
`tools.watkins_book`, because that decoder currently maps promotion codes
incorrectly (code 2 is a knight, not a bishop).  The corrected mapping is
defined here and tested explicitly.

Run:
    /home/youpiter/work/venv/bin/python verify_fixture.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import chess
import chess.variant

HERE = Path(__file__).resolve().parent
DEFAULT_PROOF = HERE / "fixture" / "e3c6_white_win_2ply.proof"
DEFAULT_META = HERE / "fixture" / "e3c6_white_win_2ply.json"
DEFAULT_VERIFY = Path("/home/youpiter/work/watkins/LOSINGv1/verify")

# C Notate() uses "01nbrqk7": code 2=n, 3=b, 4=r, 5=q, 6=k.
# `tools/watkins_book.py` currently maps 1=n, 2=b, 3=r, 4=q, 5=k.
PROMO = {2: "n", 3: "b", 4: "r", 5: "q", 6: "k"}

WIN_CHILD = 1
WIN_TRANS = 2
WIN_TRANS_SIB = 3


class FixtureError(Exception):
    pass


class UnsupportedHistory(FixtureError):
    pass


class UnsupportedClock(FixtureError):
    pass


class UnresolvedTransposition(FixtureError):
    pass


class UnsolvedMove(FixtureError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_move(raw: int) -> str | None:
    """Decode a Watkins 16-bit move using the C verifier's promotion codes."""
    if raw in (0xFEDC, 0xEDC):
        return None
    if (raw >> 12) > 8 or (raw >> 12) == 7:
        raise UnsolvedMove(f"unsolved marker 0x{raw:04x}")
    fr = (raw >> 6) & 0x3F
    to = raw & 0x3F
    uci = (
        f"{chr(ord('a') + (fr & 7))}{1 + ((fr >> 3) & 7)}"
        f"{chr(ord('a') + (to & 7))}{1 + ((to >> 3) & 7)}"
    )
    promo = (raw >> 12) & 7
    if promo:
        if promo not in PROMO:
            raise FixtureError(f"invalid promotion code {promo} in 0x{raw:04x}")
        uci += PROMO[promo]
    return uci


def read_proof(path: Path):
    raw = path.read_bytes()
    if len(raw) < 6:
        raise FixtureError("proof is shorter than its 6-byte header")
    size, prolog_count = struct.unpack_from("<IH", raw, 0)
    if size < 2:
        raise FixtureError(f"invalid size header {size}")
    off = 6
    prolog = list(struct.unpack_from(f"<{prolog_count}H", raw, off))
    off += 2 * prolog_count
    nodes = []
    for index in range(1, size):
        data, move = struct.unpack_from("<IH", raw, off)
        off += 6
        nodes.append({"index": index, "data": data, "move": move})
    if off != len(raw):
        raise FixtureError(f"trailing bytes: consumed {off} of {len(raw)}")
    return size, prolog, nodes


def node_info(node: dict) -> dict:
    data = node["data"]
    kind = data >> 30
    ref = data & 0x3FFFFFFF
    index = node["index"]
    if kind == WIN_CHILD:
        return {"kind": "child", "child": index + 1, "sibling": ref, "trans": 0}
    if kind == WIN_TRANS:
        return {"kind": "trans", "child": 0, "sibling": 0, "trans": ref}
    if kind == WIN_TRANS_SIB:
        return {"kind": "trans_sib", "child": 0, "sibling": index + 1, "trans": ref}
    return {"kind": "leaf", "child": 0, "sibling": ref, "trans": 0}


def position_key(board) -> str:
    """Repetition identity: board, side, castling, en-passant; no counters."""
    return " ".join(board.fen().split()[:4])


def prolog_digest(prolog: list[int]) -> str:
    return hashlib.sha256(b"".join(struct.pack("<H", m) for m in prolog)).hexdigest()


def replay_prolog(prolog: list[int], start_fen: str | None = None):
    board = chess.variant.AntichessBoard(start_fen) if start_fen else chess.variant.AntichessBoard()
    seen = {position_key(board)}
    for ply, raw in enumerate(prolog, start=1):
        uci = decode_move(raw)
        if uci is None:
            raise FixtureError("NULL in prolog is not supported by this fixture")
        move = board.parse_uci(uci)
        if move not in board.legal_moves:
            raise FixtureError(f"illegal prolog move {uci} at ply {ply}: {board.fen()}")
        board.push(move)
        key = position_key(board)
        if key in seen:
            raise UnsupportedHistory(f"repeated position in prolog at ply {ply}")
        seen.add(key)
    return board


def repetition_indexes(uci_moves: list[str]) -> list[int]:
    """Return plies where a board position repeats, counters excluded."""
    board = chess.variant.AntichessBoard()
    seen = {position_key(board)}
    repeats = []
    for ply, uci in enumerate(uci_moves, start=1):
        move = board.parse_uci(uci)
        if move not in board.legal_moves:
            raise FixtureError(f"illegal cycle move {uci} at ply {ply}")
        board.push(move)
        key = position_key(board)
        if key in seen:
            repeats.append(ply)
        seen.add(key)
    return repeats


def winner_wdl(side_to_move: bool, winner: bool = chess.WHITE) -> int:
    """WDL from side-to-move perspective for a decisive proof winner."""
    return 1 if side_to_move == winner else -1


def exact_label(
    *,
    proof_status: str,
    side_to_move: bool,
    winner: bool,
    history: str,
    history_digest: str,
    expected_history_digest: str,
    halfmove_clock: int | None,
    expected_halfmove_clock: int,
) -> int:
    """Return an exact WDL only inside the exact-proof-path contract.

    The category string is not identity.  The history digest must match the
    exact prolog, and the halfmove clock must match the reconstructed path.
    """
    if proof_status != "VERIFIED":
        raise FixtureError(f"proof status is {proof_status!r}, not VERIFIED")
    if history != "proof_path":
        raise UnsupportedHistory(f"history {history!r} is not the verified proof path")
    if history_digest != expected_history_digest:
        raise UnsupportedHistory(
            f"history digest {history_digest!r} != certified path {expected_history_digest!r}"
        )
    if halfmove_clock != expected_halfmove_clock:
        raise UnsupportedClock(
            f"halfmove clock {halfmove_clock} != proof-path clock {expected_halfmove_clock}"
        )
    return winner_wdl(side_to_move, winner)


def resolve_trans(node: dict, verified_targets: set[int]) -> str:
    info = node_info(node)
    if info["kind"] not in ("trans", "trans_sib"):
        return "NO_TRANS"
    target = info["trans"]
    if target not in verified_targets:
        raise UnresolvedTransposition(f"transposition target {target} is not verified")
    return "VERIFIED_TRANS"


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)


def run_checks(proof: Path, meta_path: Path, run_external: bool) -> None:
    meta = json.loads(meta_path.read_text())
    assert_true(proof.exists(), f"missing proof {proof}")
    assert_true(sha256(proof) == meta["fixture_sha256"], "fixture sha256 mismatch")

    source = Path("/home/youpiter/work/betachess/BetaChess-main") / meta["source_artifact"]
    if source.exists():
        assert_true(sha256(source) == meta["source_sha256"], "source artifact sha256 mismatch")

    size, prolog, nodes = read_proof(proof)
    assert_true(size == meta["fixture_size_header"], f"size {size} != metadata")
    assert_true(len(prolog) == meta["fixture_prolog_count"], "prolog count mismatch")
    assert_true(len(nodes) == meta["fixture_node_count"], "node count mismatch")
    assert_true(len(nodes) == 2, "fixture must have exactly two nodes")
    digest = prolog_digest(prolog)
    assert_true(digest == meta["history_digest"], "history digest mismatch")

    # Promotion decoder contract: C codes 2..6 are N, B, R, Q, K.
    for code, piece in ((2, "n"), (3, "b"), (4, "r"), (5, "q"), (6, "k")):
        raw = (code << 12) | 0x201  # a2-b1
        assert_true(decode_move(raw) == f"a2b1{piece}", f"promotion code {code} must be {piece}")
    try:
        decode_move(0x1201)  # code 1 is not a supported piece
        raise AssertionError("promotion code 1 was accepted")
    except FixtureError:
        pass
    try:
        decode_move(0x7FFF)
        raise AssertionError("unsolved marker was not rejected")
    except UnsolvedMove:
        pass
    promo_board = chess.variant.AntichessBoard("7k/P7/8/8/8/8/8/7K w - - 0 1")
    promo_moves = {m.uci() for m in promo_board.legal_moves if m.uci().startswith("a7a8")}
    assert_true(promo_moves == {"a7a8n", "a7a8b", "a7a8r", "a7a8q", "a7a8k"}, f"promotion replay {promo_moves}")

    # State reconstruction and sign at the root.
    board = replay_prolog(prolog)
    assert_true(board.fen() == meta["root_fen"], f"root FEN {board.fen()} != metadata")
    assert_true(board.turn == chess.WHITE, "fixture root must be White to move")
    assert_true(board.halfmove_clock == 0, "fixture root halfmove clock must be 0")
    assert_true(
        winner_wdl(board.turn, chess.WHITE) == 1,
        "root White-to-move WDL must be +1",
    )
    assert_true(
        exact_label(
            proof_status=meta["proof_status"],
            side_to_move=board.turn,
            winner=chess.WHITE,
            history="proof_path",
            history_digest=digest,
            expected_history_digest=meta["history_digest"],
            halfmove_clock=board.halfmove_clock,
            expected_halfmove_clock=0,
        )
        == 1,
        "root exact label must be +1",
    )

    root = nodes[0]
    root_info = node_info(root)
    assert_true(root_info["kind"] == "child", "root must have a child")
    assert_true(root_info["sibling"] == 0, "root must not have a sibling")
    root_uci = decode_move(root["move"])
    assert_true(root_uci == "h3f4", f"root move {root_uci} != h3f4")
    assert_true(root_uci in [m.uci() for m in board.legal_moves], "root move is illegal")
    assert_true(
        sorted(m.uci() for m in board.legal_moves) == sorted(meta["root_legal_moves"]),
        "root legal-move set mismatch",
    )

    # Black reply: only legal move and losing WDL from Black's perspective.
    after_root = board.copy()
    after_root.push(after_root.parse_uci(root_uci))
    assert_true(after_root.turn == chess.BLACK, "side after root must be Black")
    assert_true(
        [m.uci() for m in after_root.legal_moves] == meta["black_legal_moves"],
        "Black reply set mismatch",
    )
    assert_true(
        winner_wdl(after_root.turn, chess.WHITE) == -1,
        "Black-to-move WDL must be -1 for a White-win proof",
    )
    assert_true(
        exact_label(
            proof_status=meta["proof_status"],
            side_to_move=after_root.turn,
            winner=chess.WHITE,
            history="proof_path",
            history_digest=digest,
            expected_history_digest=meta["history_digest"],
            halfmove_clock=after_root.halfmove_clock,
            expected_halfmove_clock=1,
        )
        == -1,
        "Black reply exact label must be -1",
    )

    reply = nodes[1]
    reply_info = node_info(reply)
    assert_true(reply_info["kind"] == "leaf", "reply must be a leaf")
    reply_uci = decode_move(reply["move"])
    assert_true(reply_uci == "h4f4", f"reply move {reply_uci} != h4f4")
    assert_true(reply_uci in [m.uci() for m in after_root.legal_moves], "reply is illegal")

    # Terminal: White has no pieces, no legal moves, White wins under FICS.
    terminal = after_root.copy()
    terminal.push(terminal.parse_uci(reply_uci))
    assert_true(terminal.turn == chess.WHITE, "terminal must be White to move")
    assert_true(len(list(terminal.legal_moves)) == 0, "terminal must have no legal moves")
    assert_true(
        len(terminal.pieces(chess.PAWN, chess.WHITE)) == 0
        and len(terminal.pieces(chess.KNIGHT, chess.WHITE)) == 0
        and len(terminal.pieces(chess.BISHOP, chess.WHITE)) == 0
        and len(terminal.pieces(chess.ROOK, chess.WHITE)) == 0
        and len(terminal.pieces(chess.QUEEN, chess.WHITE)) == 0
        and len(terminal.pieces(chess.KING, chess.WHITE)) == 0,
        "terminal must have no White pieces",
    )
    assert_true(terminal.fen() == meta["terminal_fen"], "terminal FEN mismatch")
    assert_true(
        winner_wdl(terminal.turn, chess.WHITE) == 1,
        "terminal White-to-move WDL must be +1",
    )

    # Sign inversion check: changing the declared winner flips both signs.
    assert_true(winner_wdl(chess.WHITE, chess.BLACK) == -1, "White-to-move must flip for Black winner")
    assert_true(winner_wdl(chess.BLACK, chess.BLACK) == 1, "Black-to-move must be +1 for Black winner")

    # Unsupported history and clocks must never become exact labels.
    for bad_history in ("external_game", "repetition", "unknown", "inverted"):
        try:
            exact_label(
                proof_status=meta["proof_status"],
                side_to_move=chess.WHITE,
                winner=chess.WHITE,
                history=bad_history,
                history_digest=digest,
                expected_history_digest=meta["history_digest"],
                halfmove_clock=0,
                expected_halfmove_clock=0,
            )
            raise AssertionError(f"history {bad_history!r} was accepted")
        except UnsupportedHistory:
            pass
    for bad_clock in (1, 10, 50, 125):
        try:
            exact_label(
                proof_status=meta["proof_status"],
                side_to_move=chess.WHITE,
                winner=chess.WHITE,
                history="proof_path",
                history_digest=digest,
                expected_history_digest=meta["history_digest"],
                halfmove_clock=bad_clock,
                expected_halfmove_clock=0,
            )
            raise AssertionError(f"clock {bad_clock} was accepted")
        except UnsupportedClock:
            pass
    try:
        exact_label(
            proof_status=meta["proof_status"],
            side_to_move=chess.BLACK,
            winner=chess.WHITE,
            history="proof_path",
            history_digest=digest,
            expected_history_digest=meta["history_digest"],
            halfmove_clock=0,
            expected_halfmove_clock=1,
        )
        raise AssertionError("Black reply with a mismatched clock was accepted")
    except UnsupportedClock:
        pass
    try:
        exact_label(
            proof_status="DERIVED_BOOK",
            side_to_move=chess.WHITE,
            winner=chess.WHITE,
            history="proof_path",
            history_digest=digest,
            expected_history_digest=meta["history_digest"],
            halfmove_clock=0,
            expected_halfmove_clock=0,
        )
        raise AssertionError("unverified proof was accepted")
    except FixtureError:
        pass

    try:
        exact_label(
            proof_status=meta["proof_status"],
            side_to_move=chess.WHITE,
            winner=chess.WHITE,
            history="proof_path",
            history_digest="0" * 64,
            expected_history_digest=meta["history_digest"],
            halfmove_clock=0,
            expected_halfmove_clock=0,
        )
        raise AssertionError("different history digest was accepted")
    except UnsupportedHistory:
        pass

    # Actual reversible cycle: repetition identity excludes move counters.
    cycle = ["g1f3", "g8f6", "f3g1", "f6g8"]
    repeats = repetition_indexes(cycle * 2)
    assert_true(repeats == [4, 5, 6, 7, 8], f"unexpected repetition indexes {repeats}")
    cycle_board = chess.variant.AntichessBoard()
    initial_key = position_key(cycle_board)
    for uci in cycle:
        cycle_board.push(cycle_board.parse_uci(uci))
    assert_true(position_key(cycle_board) == initial_key, "cycle key did not repeat")
    assert_true(cycle_board.fen() != chess.variant.AntichessBoard().fen(), "counter FEN unexpectedly equal")

    # Unknown transpositions are not exact; a verified target is accepted.
    unknown_trans = {"index": 3, "data": (WIN_TRANS << 30) | 99, "move": 0}
    try:
        resolve_trans(unknown_trans, set())
        raise AssertionError("unknown transposition was accepted")
    except UnresolvedTransposition:
        pass
    assert_true(
        resolve_trans(unknown_trans, {99}) == "VERIFIED_TRANS",
        "verified transposition target was rejected",
    )
    trans_sib = {"index": 3, "data": (WIN_TRANS_SIB << 30) | 99, "move": 0}
    assert_true(node_info(trans_sib)["sibling"] == 4, "trans_sib sibling contract changed")

    # The original C verifier must accept the tiny tree.
    if run_external:
        assert_true(DEFAULT_VERIFY.exists(), f"missing verifier {DEFAULT_VERIFY}")
        proc = subprocess.run(
            [str(DEFAULT_VERIFY), str(proof)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = proc.stdout + proc.stderr
        assert_true("FAILURE" not in out, f"verifier failed:\n{out}")
        assert_true("\nOK\n" in out, f"verifier did not print OK:\n{out}")
        assert_true("Tree size is 3" in out, f"unexpected verifier size:\n{out}")

    print("PASS fixture hash and header")
    print("PASS promotion codes 2..6 (N/B/R/Q/K) and actual replay")
    print("PASS root FEN, legal moves, White-to-move WDL +1")
    print("PASS Black reply set, Black-to-move WDL -1")
    print("PASS terminal: no White pieces, no legal moves, WDL +1")
    print("PASS sign inversion")
    print("PASS unsupported history and clock rejection")
    print("PASS actual reversible-cycle repetition detection")
    print("PASS unknown transposition rejection and verified-target handling")
    if run_external:
        print(f"PASS external verifier: {DEFAULT_VERIFY}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, default=DEFAULT_PROOF)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--no-external", action="store_true", help="skip the C verifier")
    args = parser.parse_args(argv)
    try:
        run_checks(args.proof, args.meta, not args.no_external)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
