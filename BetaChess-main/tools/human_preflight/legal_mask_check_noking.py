#!/usr/bin/env python3
"""Check legal-move masks against prepared human rows (sample only)."""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import chess.variant

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
sys.path.insert(0, str(REPO))
import encoding  # noqa: E402

DATA = Path('/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/prepared/human-antichess-prefight-v1-20261101.train.clean.noking.jsonl.gz')
OUT = Path(__file__).resolve().parent / 'out' / 'legal_mask_check_noking.json'

def mask_for(row):
    board = chess.variant.AntichessBoard(row['fen'])
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    idxs = [encoding.encode_action(m, board) for m in legal]
    if len(set(idxs)) != len(idxs):
        from collections import Counter
        dup = [k for k,v in Counter(idxs).items() if v>1]
        by_idx = {i: [m.uci() for m in legal if encoding.encode_action(m, board)==i] for i in dup}
        raise AssertionError(f'duplicate encoded legal move: {by_idx}; fen={row["fen"]}')
    if row['move_index'] not in idxs:
        raise AssertionError(f"target not legal: {row['move_index']} not in {idxs}")
    if row['move_uci'] not in [m.uci() for m in legal]:
        raise AssertionError(f"uci not legal: {row['move_uci']}")
    return len(legal), len(idxs)

def main():
    rng = random.Random(235)
    rows = []
    with gzip.open(DATA, 'rt') as f:
        for line in f:
            rows.append(json.loads(line))
    sample = rng.sample(rows, 2000)
    counts = []
    for row in sample:
        n, k = mask_for(row); counts.append(n)
    forced = sum(1 for n in counts if n == 1)
    report = {
        'status': 'PASS',
        'sampled_rows': len(sample),
        'legal_moves_min_max_mean': [min(counts), max(counts), sum(counts)/len(counts)],
        'forced_move_rows': forced,
        'target_legal_all': True,
        'mask_width': encoding.MOVE_REPRESENTATION_SIZE,
        'input_key_includes_halfmove': True,
        'note': 'Mask is computed by replaying the row FEN and encoding every legal action. No training rows were encoded or written.',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
