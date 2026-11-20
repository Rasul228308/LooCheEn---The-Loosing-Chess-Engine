#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Bounded g3-family book dependency-closure prototype.

This does not certify a full book.  It resolves one solved node, replays its
parent chain, classifies its side-to-move marker, traverses its child/sibling
closure, and reports unresolved leaves.  A missing closure keeps the exact
WDL at `None`.

Run:
    /home/youpiter/work/venv/bin/python g3_prototype.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import chess.variant

REPO = Path("/home/youpiter/work/betachess/BetaChess-main")
sys.path.insert(0, str(REPO))
from book_semantics import classify  # noqa: E402

import tools.watkins_book as wb  # noqa: E402
from tools.watkins_book import move_to_notation, open_book  # noqa: E402

# The current production decoder maps promotion codes incorrectly.  The C
# verifier uses 2=N, 3=B, 4=R, 5=Q, 6=K.
wb._PROMO_MAP.clear()
wb._PROMO_MAP.update({2: "n", 3: "b", 4: "r", 5: "q", 6: "k"})

BOOK = Path("/home/youpiter/work/watkins/LOSINGv1/BOOKS/split_full/g2g3_h7h5.book")
NODE = 3
OUT = Path(__file__).resolve().parent / "fixture" / "g2g3_h7h5_node3_dependency.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent_path(mm, index: int) -> list[tuple[int, str]]:
    out = []
    n = index
    seen = set()
    while n > 1 and n not in seen:
        seen.add(n)
        out.append((n, move_to_notation(int(mm[n]["move"]))))
        n = int(mm[n]["parent"])
    return list(reversed(out))


def replay_path(path: list[tuple[int, str]]):
    board = chess.variant.AntichessBoard()
    for index, uci in path:
        move = board.parse_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal path move {uci} at node {index}: {board.fen()}")
        board.push(move)
    return board


def closure(mm, root: int):
    stack = [root]
    seen = set()
    nodes = 0
    leaves = []
    trans = 0
    while stack:
        i = stack.pop()
        if i in seen or i <= 1:
            continue
        seen.add(i)
        nodes += 1
        if int(mm[i]["trans"]) != i:
            trans += 1
            continue
        child = int(mm[i]["child"])
        sibling = int(mm[i]["sibling"])
        if child:
            stack.append(child)
        if sibling:
            stack.append(sibling)
        if not child and not sibling:
            leaves.append(i)
    return {"nodes": nodes, "leaves": leaves, "trans_skipped": trans}


def main() -> int:
    if not BOOK.exists():
        print(f"missing book {BOOK}", file=sys.stderr)
        return 1
    mm, size = open_book(str(BOOK))
    node = mm[NODE]
    path = parent_path(mm, NODE)
    board = replay_path(path)
    side = "white" if board.turn == chess.WHITE else "black"
    marker = classify(
        "won" if (int(node["bad"]) == 0 and int(node["good"]) != 0) else
        "lost" if (int(node["good"]) == 0 and int(node["bad"]) != 0) else
        "unproven",
        side,
    )
    candidate_wdl = 1 if marker == "WHITE_WIN" else None
    close = closure(mm, NODE)

    # Resolve leaf dependencies only enough to distinguish terminal from
    # unexpanded.  No terminal leaf is assumed.
    terminal_leaves = 0
    unresolved_leaves = 0
    for leaf in close["leaves"]:
        try:
            leaf_board = replay_path(parent_path(mm, leaf))
        except Exception:
            unresolved_leaves += 1
            continue
        if len(list(leaf_board.legal_moves)) == 0:
            terminal_leaves += 1
        else:
            unresolved_leaves += 1

    payload = {
        "prototype": "g3_book_node_dependency_closure_v1",
        "source_book": str(BOOK),
        "source_sha256": sha256(BOOK),
        "source_size_bytes": BOOK.stat().st_size,
        "source_nodes": size,
        "node_index": NODE,
        "node_move": move_to_notation(int(node["move"])),
        "node_good": int(node["good"]),
        "node_bad": int(node["bad"]),
        "node_trans": int(node["trans"]),
        "node_child": int(node["child"]),
        "node_sibling": int(node["sibling"]),
        "parent_path": [{"node": i, "move": u} for i, u in path],
        "fen": board.fen(),
        "side_to_move": side,
        "legal_move_count": len(list(board.legal_moves)),
        "book_marker": marker,
        "candidate_wdl_stm": candidate_wdl,
        "certified_wdl_stm": None,
        "closure": {
            "nodes": close["nodes"],
            "leaf_count": len(close["leaves"]),
            "terminal_leaf_count": terminal_leaves,
            "unresolved_leaf_count": unresolved_leaves,
            "trans_skipped": close["trans_skipped"],
        },
        "status": "UNRESOLVED_MISSING_DEPENDENCIES" if unresolved_leaves else "CERTIFIED_TERMINAL_CLOSURE",
        "ruleset_id": "watkins_joint_fics_international_v1",
        "perspective": "side_to_move",
        "oracle_policy_weight": 0.0,
        "oracle_moves_left_weight": 0.0,
        "oracle_q_weight": 0.0,
        "oracle_eligible": False,
        "note": (
            "A solved marker is a claim. The node's exact WDL stays None "
            "until every leaf dependency is terminal or independently checked."
        ),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"book {BOOK.name} sha256 {payload['source_sha256']}")
    print(f"node {NODE} {payload['node_move']} side={side} marker={marker}")
    print(f"fen {payload['fen']} legal={payload['legal_move_count']}")
    print(f"closure nodes={close['nodes']} leaves={len(close['leaves'])} terminal={terminal_leaves} unresolved={unresolved_leaves}")
    print(f"candidate_wdl={candidate_wdl} certified_wdl={payload['certified_wdl_stm']} status={payload['status']}")
    print(f"out {OUT}")
    assert board.fen() == payload["fen"]
    assert candidate_wdl == 1
    assert payload["certified_wdl_stm"] is None
    assert payload["status"] == "UNRESOLVED_MISSING_DEPENDENCIES"
    assert payload["oracle_policy_weight"] == 0.0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
