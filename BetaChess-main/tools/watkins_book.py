"""Unified decoder for Watkins Losing-Chess proof artifacts.

Two on-disk formats are supported (both match the C reference verbatim):

* ``.book`` — a 44-byte ``PN_NODE`` proof book (good/bad proof-search numbers,
  full W/L/D via zero-ness). Reference: ``dump_book.c`` / ``losing.h``.
* ``.done`` / ``.proof`` / ``.rev`` — a 6-byte ``WIN_NODE`` win-tree (proven
  winning lines). Reference: ``dump_wintree.c`` / ``parse_win.c``.

Both encode the same kind of ground truth (proven W/L/D), so this module maps
them onto a common model used by ``tools/validate_book.py``.

Correctness notes:

* Move encoding is identical in both formats: FROM = bits 6-11, TO = bits 0-5,
  PROM = bits 12-14 (NKBRQ), bit 15 = ep flag. Square numbering is a1=0
  (file + 8*rank), matching python-chess.
* A ``.book`` node is WON for the side to move when ``bad == 0``, LOST when
  ``good == 0``, DRAW when both are 0, otherwise unproven. A move to child C is
  WINNING for the mover iff ``C.good == 0``, LOSING iff ``C.bad == 0``.
* A win-tree node reached after the prolog+path is a proven-winning position
  for the side to move; its child arc(s) are the proven winning moves.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterator

import numpy as np

NODE_STRUCT = struct.Struct("<IIIQIIIIIHBB")
NODE_SIZE = NODE_STRUCT.size

WIN_DTYPE = np.dtype([("data", "<u4"), ("move", "<u2")])
WIN_NODE_SIZE = 6
_WIN_CHILD = 1
_WIN_TRANS = 2
_WIN_TRANS_SIB = 3

_PROMO_MAP = {1: "n", 2: "b", 3: "r", 4: "q", 5: "k"}


def move_to_notation(raw_move: int) -> str:
    """Convert a raw 16-bit move to UCI notation (mirrors the C ``Notate``)."""
    if raw_move in (0xFEDC, 0xEDC):
        return "NULL"
    if (raw_move >> 12) > 8 or (raw_move >> 12) == 7:
        raw_move ^= 0xF000
    fr = (raw_move >> 6) & 0x3F
    to = raw_move & 0x3F
    file_from = fr & 7
    rank_from = (fr >> 3) & 7
    file_to = to & 7
    rank_to = (to >> 3) & 7
    notation = f"{chr(ord('a') + file_from)}{rank_from + 1}{chr(ord('a') + file_to)}{rank_to + 1}"
    promo = (raw_move >> 12) & 7
    if promo in _PROMO_MAP:
        notation += _PROMO_MAP[promo]
    return notation


# ---------------------------------------------------------------------------
# .book (PN_NODE)
# ---------------------------------------------------------------------------


def decode_book_node(raw: bytes, node_index: int) -> dict:
    """Decode one 44-byte .book node into a dict (matches dump_book.c order)."""
    good, bad, size, hash_value, trans, loop, parent, sibling, child, move, killer, flags = NODE_STRUCT.unpack(raw)
    return {
        "index": node_index,
        "good": good,
        "bad": bad,
        "size": size,
        "hash": hash_value,
        "trans": trans,
        "loop": loop,
        "parent": parent,
        "sibling": sibling,
        "child": child,
        "move": move,
        "move_notation": move_to_notation(move),
        "killer": killer,
        "flags": flags,
    }


def iter_book_nodes(path: str, max_nodes: int | None = None) -> Iterator[dict]:
    """Stream .book nodes (node 0 = the size header)."""
    with open(path, "rb") as handle:
        root_raw = handle.read(NODE_SIZE)
        if len(root_raw) != NODE_SIZE:
            raise ValueError(f"{path!r} is too small to be a valid Watkins .book file")
        root_node = decode_book_node(root_raw, 0)
        node_count = root_node["size"]
        yield root_node
        if max_nodes is not None:
            node_count = min(int(node_count), int(max_nodes))
        for node_index in range(1, int(node_count)):
            raw = handle.read(NODE_SIZE)
            if len(raw) != NODE_SIZE:
                break
            yield decode_book_node(raw, node_index)


def book_node_count(path: str) -> int:
    """Total node count from the .book header (no full read)."""
    with open(path, "rb") as f:
        raw = f.read(NODE_SIZE)
    return decode_book_node(raw, 0)["size"]


BOOK_DTYPE = np.dtype(
    [
        ("good", "<u4"), ("bad", "<u4"), ("size", "<u4"), ("hash", "<u8"),
        ("trans", "<u4"), ("loop", "<u4"), ("parent", "<u4"),
        ("sibling", "<u4"), ("child", "<u4"), ("move", "<u2"),
        ("killer", "u1"), ("flags", "u1"),
    ]
)


def open_book(path: str):
    """Memory-map the .book node array (avoids 17M Python dicts).

    Returns (memmap, size). Node 0 is the size header; nodes 1..size-1 are
    positions (parent/sibling/child are array indices).
    """
    size = book_node_count(path)
    mm = np.memmap(path, dtype=BOOK_DTYPE, mode="r", shape=(size,))
    return mm, size


# ---------------------------------------------------------------------------
# win-tree (.done / .proof / .rev)
# ---------------------------------------------------------------------------


def win_tree_header(path: str):
    """Read the win-tree header: (node0_data, size, prolog_raw, prolog_count)."""
    with open(path, "rb") as f:
        hdr = f.read(6)
        if len(hdr) < 6:
            raise ValueError(f"{path!r} too small for a win-tree file")
        data0, move0 = struct.unpack("<IH", hdr)
        size = data0 & 0x3FFFFFFF
        prolog_count = move0
        prolog = [struct.unpack("<H", f.read(2))[0] for _ in range(prolog_count)]
    return size, prolog, prolog_count


def open_win_tree(path: str):
    """Memory-map the win-tree node array. Returns (memmap, size, prolog).

    Nodes are indexed 1..size-1 (node 0 is the header). Child = next index;
    sibling / trans target = the node's ``data`` field (bits 30-31 encode the
    kind). The array is a pre-order traversal, so child is always index+1.
    """
    size, prolog, _count = win_tree_header(path)
    offset = 6 + len(prolog) * 2
    mm = np.memmap(path, dtype=WIN_DTYPE, mode="r", offset=offset, shape=(size - 1,))
    return mm, size, prolog


def win_kind(data: int) -> int:
    return int(data >> 30)


def win_ref(data: int) -> int:
    return int(data & 0x3FFFFFFF)


def win_node_info(data: int, index: int):
    """Structural info for a win-tree node: kind, child, sibling, trans target."""
    kind = win_kind(data)
    ref = win_ref(data)
    if kind == _WIN_CHILD:
        return {"kind": "child", "child": index + 1, "sibling": ref or 0, "trans": 0}
    if kind == _WIN_TRANS:
        return {"kind": "trans", "child": 0, "sibling": 0, "trans": ref}
    if kind == _WIN_TRANS_SIB:
        return {"kind": "trans_sib", "child": 0, "sibling": index + 1, "trans": ref}
    return {"kind": "leaf", "child": 0, "sibling": ref or 0, "trans": 0}


def win_is_unsolved(move: int) -> bool:
    return move not in (0xFEDC, 0xEDC) and ((move >> 12) > 8 or (move >> 12) == 7)


# ---------------------------------------------------------------------------
# Position reconstruction + common classification
# ---------------------------------------------------------------------------

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def replay_to_fen(uci_moves, start_fen=START_FEN):
    """Replay UCI moves on an AntichessBoard. Returns FEN or None if illegal."""
    import chess.variant

    board = chess.variant.AntichessBoard(start_fen)
    for u in uci_moves:
        if u in ("NULL", None):
            return None
        try:
            move = board.parse_uci(u)
        except ValueError:
            return None
        if move not in board.legal_moves:
            return None
        board.push(move)
    return board.fen()


def book_position_fen(nodes, node_index):
    """Reconstruct a .book node's FEN by replaying its parent chain (standard start)."""
    path = []
    n, seen = node_index, set()
    while n > 1 and n not in seen:
        seen.add(n)
        path.append(nodes[n]["move_notation"])
        n = nodes[n]["parent"]
    return replay_to_fen(list(reversed(path)))


def detect_format(path: str) -> str:
    """Heuristic format detection by extension + header sanity."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".book":
        return "book"
    if ext in (".done", ".proof", ".rev", ".win", ".wintree"):
        return "wintree"
    raise ValueError(f"unknown Watkins artifact format for {path!r} ({ext})")


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()
