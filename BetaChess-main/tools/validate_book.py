#!/usr/bin/env python
"""Unified Watkins opening-book validation tool.

Builds one deterministic, deduplicated corpus from every proof artifact in
``datasets/watkins/`` (both the 44-byte ``.book`` and the 6-byte win-tree
``.done/.proof/.rev`` formats), then scores a candidate checkpoint against it.

Steps:

  build:   extract sampled positions from every artifact, merge/dedup by FEN,
           reconcile cross-source classifications, emit
           ``datasets/watkins/book_positions.jsonl`` + ``manifest.json``.
  score:   load the corpus, run the model (single-forward policy by default,
           optional ``--reads`` MCTS) and emit one row per candidate to
           ``book_validation_dashboard.jsonl``.
  manifest: regenerate only the artifact manifest.

The corpus is validation-only for now; its schema is deliberately reusable as
weakly-supervised training data later (value labels are exact W/L/D).

Usage:
  python tools/validate_book.py build   [--book-dir datasets/watkins] [--positions 2500] [--seed 7]
  python tools/validate_book.py score   --ckpt model_data/current_net_b8c128_iter114.pth.tar \\
      [--reads 0] [--positions 2000]
  python tools/validate_book.py manifest [--book-dir datasets/watkins]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.watkins_book import (  # noqa: E402
    detect_format,
    move_to_notation,
    open_book,
    open_win_tree,
    replay_to_fen,
    sha256_file,
    win_node_info,
)

DEFAULT_BOOK_DIR = os.path.join(ROOT, "datasets", "watkins")
CORPUS_PATH = os.path.join(DEFAULT_BOOK_DIR, "book_positions.jsonl")
MANIFEST_PATH = os.path.join(DEFAULT_BOOK_DIR, "manifest.json")
DASHBOARD_PATH = os.path.join(ROOT, "book_validation_dashboard.jsonl")

WINTREE_EXTS = (".done", ".proof", ".rev", ".win", ".wintree")


def _board_outcome(board):
    try:
        return board.outcome(claim_draw=True)
    except TypeError:
        return board.outcome()


# ---------------------------------------------------------------------------
# .book extraction (g3 + e3 subtrees, full classification)
# ---------------------------------------------------------------------------


def _book_class(good: int, bad: int) -> str:
    if bad == 0 and good == 0:
        return "draw"
    if bad == 0:
        return "won"
    if good == 0:
        return "lost"
    return "unproven"


def _book_subtree(mm, root_index, max_nodes=300000):
    """DFS the .book subtree via child/sibling pointers (skips trans dups)."""
    out = []
    stack = [root_index]
    seen = set()
    while stack and len(out) < max_nodes:
        idx = stack.pop()
        if idx in seen or idx <= 1:
            continue
        seen.add(idx)
        if int(mm[idx]["trans"]) != idx:
            continue
        out.append(idx)
        if int(mm[idx]["child"]):
            stack.append(int(mm[idx]["child"]))
        if int(mm[idx]["sibling"]):
            stack.append(int(mm[idx]["sibling"]))
    return out


def _book_node(mm, idx):
    """Accessor returning plain ints (avoids numpy scalar friction)."""
    return {
        "good": int(mm[idx]["good"]),
        "bad": int(mm[idx]["bad"]),
        "parent": int(mm[idx]["parent"]),
        "child": int(mm[idx]["child"]),
        "sibling": int(mm[idx]["sibling"]),
        "trans": int(mm[idx]["trans"]),
        "move": move_to_notation(int(mm[idx]["move"])),
    }


def extract_book(mm, rng, sample_cap):
    """Sample positions from the g3 + e3 subtrees with per-move classification."""
    import chess.variant

    records = []
    for label, root_idx in (("g3", 8), ("e3", 6)):
        idxs = _book_subtree(mm, root_idx)
        rng.shuffle(idxs)
        depth_buckets = defaultdict(list)
        for idx in idxs:
            depth = 0
            n = idx
            while n > 1:
                n = int(mm[n]["parent"])
                depth += 1
                if depth > 64:
                    break
            depth_buckets[min(depth, 32)].append(idx)
        per_depth = max(1, sample_cap // 2 // max(1, len(depth_buckets)))
        for bucket in sorted(depth_buckets):
            for idx in depth_buckets[bucket][:per_depth]:
                node = _book_node(mm, idx)
                path = []
                n, seen = idx, set()
                while n > 1 and n not in seen:
                    seen.add(n)
                    path.append(_book_node(mm, n)["move"])
                    n = int(mm[n]["parent"])
                fen = replay_to_fen(list(reversed(path)))
                if fen is None:
                    continue
                board = chess.variant.AntichessBoard(fen)
                if _board_outcome(board) is not None:
                    continue
                moves = {}
                c = node["child"]
                while c:
                    cc = _book_node(mm, c)
                    moves[cc["move"]] = _book_class(cc["good"], cc["bad"])
                    c = cc["sibling"]
                winning = [m for m, cls in moves.items() if cls == "won"]
                records.append(
                    {
                        "fen": fen,
                        "side_to_move": "white" if " w " in fen else "black",
                        "classification": _book_class(node["good"], node["bad"]),
                        "line": label,
                        "depth": len(path),
                        "moves": moves,
                        "winning_moves": winning,
                    }
                )
    return records


# ---------------------------------------------------------------------------
# win-tree extraction (proven winning lines)
# ---------------------------------------------------------------------------


def _win_children(mm, idx):
    """Yield the child-chain indices of a win-tree node (first-child/next-sib)."""
    d = int(mm[idx - 1]["data"])
    info = win_node_info(d, idx)
    c = info["child"]
    while c:
        yield c
        cd = int(mm[c - 1]["data"])
        c = win_node_info(cd, c)["sibling"]


def _root_children(mm):
    """Children of the implicit prolog-root = node 1 + its sibling chain."""
    c = 1
    while c:
        yield c
        c = win_node_info(int(mm[c - 1]["data"]), c)["sibling"]


def _seed_board(root_fen, mm, idx):
    """Board at win-tree node ``idx`` (parent position + this node's move)."""
    import chess.variant

    board = chess.variant.AntichessBoard(root_fen)
    u = move_to_notation(int(mm[idx - 1]["move"]))
    if u in ("NULL", None):
        return None
    try:
        mv = board.parse_uci(u)
    except ValueError:
        return None
    if mv not in board.legal_moves:
        return None
    board.push(mv)
    return board


def determine_winner(mm, start_fen, budget=40000):
    """Return the proven winner ('white'/'black'/'draw') from the first
    terminal leaf found in a bounded DFS, else None (excluded from the hard set)."""
    import chess.variant

    stack = []
    for c in _root_children(mm):
        cb = _seed_board(start_fen, mm, c)
        if cb is not None:
            stack.append((c, cb, 0))
    visited = 0
    while stack and visited < budget:
        idx, board, depth = stack.pop()
        visited += 1
        if depth > 300:
            continue
        outcome = _board_outcome(board)
        if outcome is not None:
            return ("draw" if outcome.winner is None else ("white" if outcome.winner == chess.WHITE else "black"))
        for c in _win_children(mm, idx):
            cuci = move_to_notation(int(mm[c - 1]["move"]))
            if cuci in ("NULL", None):
                continue
            cboard = board.copy()
            try:
                cm = cboard.parse_uci(cuci)
            except ValueError:
                continue
            if cm not in cboard.legal_moves:
                continue
            cboard.push(cm)
            stack.append((c, cboard, depth + 1))
    return None


def extract_wintree(mm, start_fen, winner, rng, sample_cap, source):
    """Sample win-tree positions; nodes where the side to move == winner are
    WON with ``winning_moves`` = the child-arc moves (loser nodes get their
    explored replies labelled ``loss``)."""
    import chess.variant

    budget = sample_cap * 80
    depth_buckets = defaultdict(list)
    stack = []
    for c in _root_children(mm):
        cb = _seed_board(start_fen, mm, c)
        if cb is not None:
            stack.append((c, cb, [move_to_notation(int(mm[c - 1]["move"]))]))
    visited = 0
    while stack and visited < budget:
        idx, board, path = stack.pop()
        visited += 1
        d = int(mm[idx - 1]["data"])
        info = win_node_info(d, idx)
        if info["trans"]:
            continue
        depth = len(path)
        depth_buckets[min(depth, 40)].append((idx, board, path, d))
        for c in _win_children(mm, idx):
            cuci = move_to_notation(int(mm[c - 1]["move"]))
            if cuci in ("NULL", None):
                continue
            cboard = board.copy()
            try:
                cm = cboard.parse_uci(cuci)
            except ValueError:
                continue
            if cm not in cboard.legal_moves:
                continue
            cboard.push(cm)
            stack.append((c, cboard, path + [cuci]))

    records = []
    per_depth = max(1, sample_cap // max(1, len(depth_buckets)))
    for bucket in sorted(depth_buckets):
        rng.shuffle(depth_buckets[bucket])
        for idx, board, path, _d in depth_buckets[bucket][:per_depth]:
            if _board_outcome(board) is not None:
                continue
            side = "white" if board.turn == chess.WHITE else "black"
            is_winner = side == winner
            child_moves = [move_to_notation(int(mm[c - 1]["move"])) for c in _win_children(mm, idx)]
            moves = {}
            if not is_winner:
                for m in child_moves:
                    moves[m] = "loss"
            records.append(
                {
                    "fen": board.fen(),
                    "side_to_move": side,
                    "classification": "won" if is_winner else "lost",
                    "line": os.path.splitext(source)[0],
                    "depth": len(path),
                    "moves": moves,
                    "winning_moves": child_moves if is_winner else [],
                }
            )
    return records


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build(book_dir, positions, seed):
    rng = np.random.RandomState(seed)
    files = sorted(
        f for f in os.listdir(book_dir)
        if f.lower().endswith((".book", ".done", ".proof", ".rev"))
    )
    manifest = []
    all_records = []

    for fname in files:
        path = os.path.join(book_dir, fname)
        fmt = detect_format(path)
        entry = {
            "file": fname,
            "format": fmt,
            "size_bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
        }
        records = []
        if fmt == "book":
            mm, size = open_book(path)
            entry["node_count"] = size
            records = extract_book(mm, rng, positions // max(1, len(files)) * 2)
        else:
            mm, size, prolog = open_win_tree(path)
            entry["node_count"] = size
            prolog_uci = [move_to_notation(m) for m in prolog]
            entry["prolog"] = prolog_uci
            start_fen = replay_to_fen(prolog_uci)
            entry["start_fen"] = start_fen
            winner = determine_winner(mm, start_fen) if start_fen else None
            entry["winner"] = winner
            if start_fen and winner in ("white", "black"):
                records = extract_wintree(mm, start_fen, winner, rng, positions // max(1, len(files)), fname)
            else:
                print(f"[book] {fname}: start={start_fen is not None} winner={winner} — excluded from hard set")
        for rec in records:
            rec["source"] = fname
        all_records.extend(records)
        manifest.append(entry)
        print(f"[book] {fname}: {fmt} nodes={entry.get('node_count')} -> {len(records)} positions")

    # merge / dedup / reconcile
    by_fen = {}
    contradictions = []
    for rec in all_records:
        fen = rec["fen"]
        if fen not in by_fen:
            rec["sources"] = [rec["source"]]
            by_fen[fen] = rec
            continue
        prev = by_fen[fen]
        if (
            prev["classification"] != rec["classification"]
            and rec["classification"] != "unproven"
            and prev["classification"] != "unproven"
        ):
            contradictions.append(
                (fen, prev["classification"], rec["classification"], prev["source"], rec["source"])
            )
            prev["classification"] = "contradictory"
        prev["winning_moves"] = sorted(set(prev["winning_moves"]) | set(rec["winning_moves"]))
        prev["sources"] = sorted(set(prev["sources"]) | {rec["source"]})
        prev["moves"].update(rec.get("moves", {}))

    records = list(by_fen.values())
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    corpus_hash = hashlib.sha256(body.encode()).hexdigest()[:16]
    corpus_path = os.path.join(book_dir, "book_positions.jsonl")
    manifest_path = os.path.join(book_dir, "manifest.json")
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(body)
    manifest.append(
        {
            "corpus": os.path.basename(CORPUS_PATH),
            "positions": len(records),
            "corpus_hash": corpus_hash,
            "contradictions": len(contradictions),
        }
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[book] corpus: {len(records)} unique positions, hash={corpus_hash}")
    print(f"[book] classes: {dict(Counter(r['classification'] for r in records))}")
    print(f"[book] sources: {dict(Counter(s for r in records for s in r['sources']))}")
    if contradictions:
        print(f"[book] {len(contradictions)} cross-source contradictions (excluded):")
        for c in contradictions[:10]:
            print(f"[book]   {c}")


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def load_corpus(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def _compute_metrics(results, reads=0):
    """Aggregate per-position scoring results into the dashboard metric row."""
    won = [r for r in results if r["winning_moves"]]
    win_top1 = sum(1 for r in won if r["top1"] in r["winning_moves"]) / max(1, len(won))
    win_top5 = sum(1 for r in won if any(t in r["winning_moves"] for t in r["top5"])) / max(1, len(won))
    # Mixed positions: a winning move exists AND at least one explored losing
    # move — the "only the winning sequence survives" case. loss_move_rate =
    # fraction where top-1 is a proven losing move (a genuine mistake).
    mixed = [r for r in results if r["winning_moves"] and any(cls == "loss" for cls in r["moves"].values())]
    loss_rate = sum(1 for r in mixed if r["moves"].get(r["top1"]) == "loss") / max(1, len(mixed))
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}
    val_scored = [r for r in results if r["classification"] in val_target]

    def _val_correct(r):
        t = val_target[r["classification"]]
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    val_acc = sum(1 for r in val_scored if _val_correct(r)) / max(1, len(val_scored))
    return {
        "reads": reads,
        "n_positions": len(results),
        "n_win_positions": len(won),
        "n_mixed_positions": len(mixed),
        "win_move_top1": round(win_top1, 4),
        "win_move_top5": round(win_top5, 4),
        "loss_move_rate": round(loss_rate, 4),
        "value_accuracy": round(val_acc, 4),
        "by_class": dict(Counter(r["classification"] for r in results)),
    }


def score_corpus(ckpt, reads=0, positions=2000, seed=7, corpus_path=CORPUS_PATH):
    """Score a checkpoint against the book corpus and return (results, metrics).

    Single shared implementation for the per-iteration dashboard hook, the
    ``score`` CLI, and report-time paired checkpoints (temp_sweep_report) so
    the metrics cannot diverge across contexts (move legality, perspective,
    class filtering, top-k handling). Does NOT write the dashboard.
    """
    import chess.variant
    import torch

    import encoding
    from beta_chess.trainer import get_device
    from evaluation.arena import load_net_from_checkpoint

    net = load_net_from_checkpoint(ckpt)
    device = get_device()
    net.to(device).eval()

    corpus = load_corpus(corpus_path)
    usable = [r for r in corpus if r["classification"] != "contradictory"]
    rng = np.random.RandomState(seed)
    rng.shuffle(usable)
    sample = usable[:positions]

    results = []
    for rec in sample:
        board = chess.variant.AntichessBoard(rec["fen"])
        if reads and reads > 0:
            from search.mcts import UCT_search

            _, root = UCT_search(board, reads, net, root=None, search_mode="eval")
            policy = np.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=np.float32)
            if getattr(root, "action_idxes", None) is not None and root.action_idxes.size:
                policy[root.action_idxes] = root.child_number_visits / max(
                    1.0, float(root.child_number_visits.sum())
                )
            value = float(root.total_value) / max(1.0, float(root.number_visits))  # side-to-move
        else:
            s = encoding.encode_board(board).transpose(2, 0, 1)
            with torch.inference_mode():
                priors, value_out, _ = net(torch.from_numpy(s[None]).float().to(device))
            policy = priors[0].detach().cpu().numpy()
            # The value head is trained on side-to-move targets (trainer z_value),
            # so v[0,0]-v[0,2] is already the side-to-move value — no flip.
            value = float((value_out[0, 0] - value_out[0, 2]).item())

        legal = {m.uci(): int(encoding.encode_action(m, board)) for m in board.legal_moves}
        ranked = sorted(legal, key=lambda u: -policy[legal[u]])
        results.append(
            {
                "fen": rec["fen"],
                "classification": rec["classification"],
                "line": rec["line"],
                "depth": rec["depth"],
                "value": value,
                "top1": ranked[0] if ranked else None,
                "top5": ranked[:5],
                "winning_moves": rec["winning_moves"],
                "moves": rec.get("moves", {}),
            }
        )

    metrics = _compute_metrics(results, reads)
    with open(corpus_path, encoding="utf-8") as f:
        metrics["corpus_hash"] = hashlib.sha256(f.read().encode()).hexdigest()[:16]
    metrics["ckpt"] = os.path.basename(ckpt)
    return results, metrics


def score(ckpt, reads, positions, seed):
    """Dashboard-appending wrapper over the shared ``score_corpus`` core."""
    _results, metrics = score_corpus(ckpt, reads=reads, positions=positions, seed=seed)
    with open(DASHBOARD_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--book-dir", default=DEFAULT_BOOK_DIR)
    pb.add_argument("--positions", type=int, default=2500)
    pb.add_argument("--seed", type=int, default=7)

    ps = sub.add_parser("score")
    ps.add_argument("--ckpt", required=True)
    ps.add_argument("--reads", type=int, default=0)
    ps.add_argument("--positions", type=int, default=2000)
    ps.add_argument("--seed", type=int, default=7)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(args.book_dir, args.positions, args.seed)
    elif args.cmd == "score":
        score(args.ckpt, args.reads, args.positions, args.seed)


if __name__ == "__main__":
    main()
