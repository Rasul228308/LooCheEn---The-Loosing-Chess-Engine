#!/usr/bin/env python3
"""Check Antichess king-promotion / policy encoding collisions."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import chess
import chess.variant

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
sys.path.insert(0, str(REPO))
import encoding  # noqa: E402

DATA = Path('/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/prepared/human-antichess-prefight-v1-20261101.train.clean.jsonl.gz')
OUT = Path(__file__).resolve().parent / 'out' / 'encoding_collision.json'

def main():
    rows = 0
    played_king = 0
    any_legal_king = 0
    dup_rows = 0
    max_dup = 0
    examples = []
    with gzip.open(DATA, 'rt') as f:
        for line in f:
            d = json.loads(line); rows += 1
            if d['move_uci'].endswith('k'):
                played_king += 1
            board = chess.variant.AntichessBoard(d['fen'])
            legal = list(board.legal_moves)
            if any(m.promotion == chess.KING for m in legal):
                any_legal_king += 1
            idxs = [encoding.encode_action(m, board) for m in legal]
            if len(set(idxs)) != len(idxs):
                dup_rows += 1
                max_dup = max(max_dup, len(idxs) - len(set(idxs)))
                if len(examples) < 5:
                    examples.append({'game_id': d['game_id'], 'ply': d['ply'], 'fen': d['fen'], 'played': d['move_uci']})
    report = {
        'status': 'BLOCK',
        'rows': rows,
        'played_king_promotions': played_king,
        'rows_with_any_legal_king_promotion': any_legal_king,
        'rows_with_duplicate_encoded_legal_moves': dup_rows,
        'max_duplicate_count': max_dup,
        'examples': examples,
        'cause': 'encoding.encode_action maps pawn promotion to KING onto the QUEEN move plane; decode_action cannot distinguish g2g1k from g2g1q',
        'consequence': 'policy target and legal-move mask are ambiguous for these positions; 1901 played king promotions cannot be learned correctly',
        'mitigation_proposed': 'Do not train on rows whose played move is a king promotion; for rows with any legal king promotion, either exclude or add a policy plane / target mapping. Requires architecture/encoding coordination before training.',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
