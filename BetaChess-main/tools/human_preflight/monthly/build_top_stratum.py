#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""Build the T3 top-account stratum rows (train-only, no training).

Selection reproduces diagnostics/t3_top_accounts.py exactly: admitted games,
API gids removed, held-out bucket removed, human-vs-bot removed, then games
with >=1 of the 50 top accounts. Band caps do NOT apply. Rows are capped at
120 human plies per game and written to one train JSONL.gz.

`--mask-only` writes the per-row uint8 top-mover mask (1 = mover is a top
account) from the post-filtered JSONL, so the mask aligns with the shards.
The loss multiplier itself is a config value applied at load; it never
changes the shards.

Usage:
  python tools/human_preflight/monthly/build_top_stratum.py \
      --months 2025-11 2026-10 --out datasets/.../prepared/top_stratum_2025-11_2026-10
  python tools/human_preflight/monthly/build_top_stratum.py --mask-only --out <same>
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import chess
import chess.pgn
import chess.variant
from compression import zstd

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
ROOT = REPO / 'datasets' / 'human_antichess_preflight'
CAP = 120
VERSION = 'top-stratum-t3-optionB-v1'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def hid(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def fkey(fen: str) -> str:
    return ' '.join(fen.split()[:4])


def ikey(fen: str) -> str:
    parts = fen.split()
    return f'{fkey(fen)}|{min(int(parts[4]), 100)}'


def even_sample(items: list, cap: int) -> list:
    if len(items) <= cap:
        return items
    if cap <= 1:
        return [items[len(items) // 2]]
    idx = [round(i * (len(items) - 1) / (cap - 1)) for i in range(cap)]
    return [items[i] for i in sorted(set(idx))]


def result_wdl(result: str, side_white: bool):
    if result == '1-0':
        return 1 if side_white else -1
    if result == '0-1':
        return -1 if side_white else 1
    if result == '1/2-1/2':
        return 0
    return None


def bucket(account: str) -> bool:
    salt = 'heldout-account-v2-20261120'
    return int(hashlib.sha256((salt + ':' + account.casefold()).encode()).hexdigest()[:8], 16) % 20 == 0


def game_id(headers) -> str:
    raw = headers.get('GameId')
    if raw:
        return raw
    m = re.search(r'/([A-Za-z0-9]{8})$', headers.get('Site', ''))
    return m.group(1) if m else hid(str(headers))


def load_games(path: Path):
    with zstd.ZstdFile(path, 'rb') as raw, io.TextIOWrapper(raw, encoding='utf-8', errors='replace') as text:
        while True:
            game = chess.pgn.read_game(text)
            if game is None:
                return
            yield game


def is_bot_title(headers, color: str) -> bool:
    return (headers.get(f'{color}Title') or '').strip().upper() == 'BOT'


def speed(initial: int, increment: int) -> str:
    seconds = initial + 40 * increment
    if seconds <= 29:
        return 'ultra'
    if seconds <= 179:
        return 'bullet'
    if seconds <= 479:
        return 'blitz'
    return 'rapid' if seconds <= 1499 else 'classical'


def build(months, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    report_path = ROOT / 'prepared' / 'human-antichess-prefight-v2-20261102.prepare_report.json'
    report = json.loads(report_path.read_text())
    api_ids = set(report['train_game_ids']) | set(report['validation_game_ids'])
    top = {a['id'] for a in json.loads((ROOT / 'raw' / 'acquisition_meta.json').read_text())['accounts']}

    counters = Counter()
    rows_by_month = Counter()
    games_by_month = Counter()
    top_rows_by_month = Counter()
    per_account = Counter()
    gids = []
    files = {m: ROOT / 'monthly' / m / f'lichess_db_antichess_rated_{m}.pgn.zst' for m in months}
    dest = out / 'train.jsonl.gz'
    with gzip.open(dest, 'wt', encoding='utf-8', compresslevel=3) as fh:
        for month in months:
            source = files[month]
            for game in load_games(source):
                counters['games_seen'] += 1
                hd = game.headers
                gid = game_id(hd)
                if hd.get('Variant') != 'Antichess':
                    counters['variant'] += 1
                    continue
                tc_raw = hd.get('TimeControl', '')
                tc = re.fullmatch(r'(\d+)\+(\d+)', tc_raw)
                if not tc:
                    counters['invalid_tc'] += 1
                    continue
                initial, increment = int(tc.group(1)), int(tc.group(2))
                sp = speed(initial, increment)
                if sp not in ('bullet', 'blitz'):
                    counters['speed_excluded'] += 1
                    continue
                result = hd.get('Result', '*')
                term = hd.get('Termination', '')
                try:
                    wr, br = int(hd['WhiteElo']), int(hd['BlackElo'])
                except Exception:
                    counters['invalid_rating'] += 1
                    continue
                if (wr + br) / 2 < 1500:
                    counters['rating_below_1500'] += 1
                    continue
                if term == 'Abandoned' or result not in ('1-0', '0-1', '1/2-1/2'):
                    counters['unusable_result'] += 1
                    continue
                wb, bb = is_bot_title(hd, 'White'), is_bot_title(hd, 'Black')
                if wb and bb:
                    counters['bot_vs_bot'] += 1
                    continue
                counters['admitted'] += 1
                if gid in api_ids:
                    counters['api_gid'] += 1
                    continue
                white, black = hd.get('White', ''), hd.get('Black', '')
                if bucket(white) or bucket(black):
                    counters['heldout'] += 1
                    continue
                if wb or bb:
                    counters['human_vs_bot'] += 1
                    continue
                wt, bt = white in top, black in top
                if not (wt or bt):
                    counters['non_top'] += 1
                    continue
                counters['top_games'] += 1
                plies = list(game.mainline())
                game_len = len(plies)
                fullmoves = (game_len + 1) // 2
                length_factor = 0.40 if fullmoves < 25 else (1.10 if fullmoves < 50 else 1.00)
                board = chess.variant.AntichessBoard()
                ucis = []
                game_rows = []
                illegal = False
                for node in plies:
                    move = node.move
                    try:
                        ac = board.parse_uci(move.uci())
                        if not board.is_legal(ac):
                            raise ValueError('illegal')
                    except Exception:
                        counters['illegal_move'] += 1
                        illegal = True
                        break
                    side_white = board.turn == chess.WHITE
                    mover_rating = wr if side_white else br
                    rf = (0.25 if mover_rating < 1500 else 0.50 if mover_rating < 2000
                          else 0.75 if mover_rating < 2200 else 1.0)
                    sf = 0.70 if sp == 'bullet' else 1.00
                    outcome_rel = 1.0 if term == 'Normal' else 0.5
                    row = {
                        'source': 'human',
                        'version': VERSION,
                        'game_id': gid,
                        'split': 'train',
                        'ply': len(ucis) + 1,
                        'side_to_move': 'white' if side_white else 'black',
                        'fen': board.fen(),
                        'raw_board_key': fkey(board.fen()),
                        'input_key': ikey(board.fen()),
                        'move_uci': ac.uci(),
                        'wdl_stm': result_wdl(result, side_white),
                        'player': white if side_white else black,
                        'player_rating': mover_rating,
                        'opponent': black if side_white else white,
                        'opponent_rating': br if side_white else wr,
                        'opponent_is_bot': False,
                        'mover_is_bot': False,
                        'time_control': tc_raw,
                        'initial_seconds': initial,
                        'increment_seconds': increment,
                        'speed': sp,
                        'termination': term,
                        'result': result,
                        'game_length_plies': game_len,
                        'game_length_fullmoves': fullmoves,
                        'clock_seconds': node.clock(),
                        'analysis_available': False,
                        'source_file': str(source.relative_to(ROOT)),
                        'rating_factor': rf,
                        'length_factor': length_factor,
                        'speed_factor': sf,
                        'outcome_reliability': outcome_rel,
                        'opening_prefix_4': ' '.join(ucis[:4]),
                        'opening_prefix_8': ' '.join(ucis[:8]),
                    }
                    band = '1500-1999' if mover_rating < 2000 else ('2000-2199' if mover_rating < 2200 else '2200+')
                    row['rating_band'] = band
                    row['row_id'] = hid(f"{gid}|{row['ply']}|{row['input_key']}|{ac.uci()}")
                    game_rows.append(row)
                    ucis.append(ac.uci())
                    board.push(ac)
                if illegal:
                    counters['games_illegal'] += 1
                    continue
                if not game_rows:
                    counters['no_human_rows'] += 1
                    continue
                if len(game_rows) > CAP:
                    counters['rows_capped'] += len(game_rows) - CAP
                    game_rows = even_sample(game_rows, CAP)
                for row in game_rows:
                    fh.write(json.dumps(row, sort_keys=True) + '\n')
                    top_rows_by_month[month] += int(row['player'] in top)
                    per_account[row['player']] += 1
                counters['rows_written'] += len(game_rows)
                rows_by_month[month] += len(game_rows)
                games_by_month[month] += 1
                gids.append(gid)
    counters['top_mover_rows'] = sum(top_rows_by_month.values())
    counters['distinct_games'] = len(set(gids))
    out_report = {
        'version': VERSION,
        'months': list(months),
        'selection': ('t3_top_accounts: admitted, api gid excluded, heldout bucket excluded, '
                      'hvb excluded, >=1 top account'),
        'cap_rows_per_game': CAP,
        'counters': dict(counters),
        'games_by_month': dict(games_by_month),
        'rows_by_month': dict(rows_by_month),
        'top_mover_rows_by_month': dict(top_rows_by_month),
        'per_account_rows': dict(sorted(per_account.items())),
        'files': {'train.jsonl.gz': {'bytes': dest.stat().st_size, 'sha256': sha256_file(dest)}},
        'training': False,
        'production_changes': False,
    }
    (out / 'build_report.json').write_text(json.dumps(out_report, indent=2) + '\n')
    keys = ('counters', 'games_by_month', 'rows_by_month', 'top_mover_rows_by_month')
    print(json.dumps({k: out_report[k] for k in keys}, indent=2))
    return 0


def mask_only(out: Path) -> int:
    top = {a['id'] for a in json.loads((ROOT / 'raw' / 'acquisition_meta.json').read_text())['accounts']}
    src = out / 'train.jsonl.gz'
    rows = 0
    top_rows = 0
    payload = bytearray()
    with gzip.open(src, 'rt', encoding='utf-8') as fh:
        for line in fh:
            row = json.loads(line)
            flag = 1 if row['player'] in top else 0
            payload.append(flag)
            rows += 1
            top_rows += flag
    path = out / 'top_mover_mask.u8'
    path.write_bytes(bytes(payload))
    meta = {
        'dtype': 'uint8',
        'rows': rows,
        'top_mover_rows': top_rows,
        'definition': '1 = row mover is one of the 50 top accounts',
        'source': 'train.jsonl.gz',
        'source_sha256': sha256_file(src),
        'mask_sha256': sha256_file(path),
        'training': False,
    }
    (out / 'top_mover_mask.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--months', nargs='+', default=['2025-11', '2026-10'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mask-only', action='store_true')
    args = ap.parse_args(argv)
    if args.mask_only:
        return mask_only(args.out)
    return build(args.months, args.out)


if __name__ == '__main__':
    raise SystemExit(main())
