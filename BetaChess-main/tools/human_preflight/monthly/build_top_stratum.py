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

try:
    from .account_norm import account_in, normalize_account, normalize_accounts
except ImportError:
    from account_norm import account_in, normalize_account, normalize_accounts

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
ROOT = REPO / 'datasets' / 'human_antichess_preflight'
CAP = 120
VERSION = 'top-stratum-t3-optionB-v1'
VERSION_CASEFOLD = 'top-stratum-t3-optionB-v2'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def hid(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rel_path(path: Path) -> str:
    """Pool-relative path when inside ROOT, absolute string otherwise."""
    p = Path(path).expanduser().resolve()
    try:
        return str(p.relative_to(ROOT.expanduser().resolve()))
    except ValueError:
        return str(p)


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
    return int(hashlib.sha256((salt + ':' + normalize_account(account)).encode()).hexdigest()[:8], 16) % 20 == 0


def load_gid_file(path: Path) -> set[str]:
    """Read game ids from a monthly selection JSON (`{"games": [{"gid": ...}]}`)."""
    doc = json.loads(path.read_text())
    games = doc.get('games', doc) if isinstance(doc, dict) else doc
    return {g['gid'] for g in games}


def frozen_eval_keys() -> set[str]:
    """Input keys used by the frozen search-quality and opening evaluation sets."""
    keys = set()
    suite = json.loads((REPO / 'search_quality_suite.json').read_text())
    for pos in suite.get('positions', []):
        keys.add(ikey(pos['fen']))
    for name in ('mini_suite.fen', 'mini_suite_v1.fen'):
        for line in (REPO / 'evaluation' / 'openings' / name).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                keys.add(ikey(line))
    return keys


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


def build(months, out: Path, *, legacy_exact_accounts: bool = False,
          exclude_gids=(), version: str | None = None,
          drop_frozen_eval: bool = False) -> int:
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = ROOT / 'prepared' / 'human-antichess-prefight-v2-20261102.prepare_report.json'
    report = json.loads(report_path.read_text())
    api_ids = set(report['train_game_ids']) | set(report['validation_game_ids'])
    accounts = json.loads((ROOT / 'raw' / 'acquisition_meta.json').read_text())['accounts']
    top = normalize_accounts((a.get('username') or a['id'] for a in accounts),
                             legacy_exact=legacy_exact_accounts)
    exclude_gids = set(exclude_gids)
    frozen = frozen_eval_keys() if drop_frozen_eval else set()
    version = version or (VERSION if legacy_exact_accounts else VERSION_CASEFOLD)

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
                wt = account_in(white, top, legacy_exact=legacy_exact_accounts)
                bt = account_in(black, top, legacy_exact=legacy_exact_accounts)
                if not (wt or bt):
                    counters['non_top'] += 1
                    continue
                counters['top_games_before_regular_dedupe'] += 1
                if gid in exclude_gids:
                    counters['regular_pool_gid'] += 1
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
                        'version': version,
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
                        'source_file': rel_path(source),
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
                written = 0
                for row in game_rows:
                    if frozen and row['input_key'] in frozen:
                        counters['frozen_eval_rows'] += 1
                        continue
                    fh.write(json.dumps(row, sort_keys=True) + '\n')
                    top_rows_by_month[month] += int(
                        account_in(row['player'], top, legacy_exact=legacy_exact_accounts))
                    per_account[normalize_account(row['player'],
                                                  legacy_exact=legacy_exact_accounts)] += 1
                    written += 1
                if not written:
                    counters['frozen_eval_games'] += 1
                    continue
                counters['rows_written'] += written
                rows_by_month[month] += written
                games_by_month[month] += 1
                gids.append(gid)
    counters['top_mover_rows'] = sum(top_rows_by_month.values())
    counters['distinct_games'] = len(set(gids))
    out_report = {
        'version': version,
        'months': list(months),
        'selection': ('t3_top_accounts: admitted, api gid excluded, heldout bucket excluded, '
                      'hvb excluded, >=1 top account, regular-pool gids excluded'),
        'account_matching': 'legacy_exact' if legacy_exact_accounts else 'casefold',
        'exclude_gids': len(exclude_gids),
        'drop_frozen_eval': drop_frozen_eval,
        'frozen_eval_keys': len(frozen),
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


def mask_only(out: Path, *, legacy_exact_accounts: bool = False,
              sources=(), mask_out: Path | None = None,
              mask_name: str = 'top_mover_mask') -> int:
    accounts = json.loads((ROOT / 'raw' / 'acquisition_meta.json').read_text())['accounts']
    top = normalize_accounts((a.get('username') or a['id'] for a in accounts),
                             legacy_exact=legacy_exact_accounts)
    out = Path(out).expanduser().resolve()
    srcs = [Path(p).expanduser().resolve() for p in sources] if sources else [out / 'train.jsonl.gz']
    dest_dir = Path(mask_out).expanduser().resolve() if mask_out is not None else out
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows = 0
    top_rows = 0
    payload = bytearray()
    source_sha = {}
    for src in srcs:
        source_sha[src.name] = sha256_file(src)
        with gzip.open(src, 'rt', encoding='utf-8') as fh:
            for line in fh:
                row = json.loads(line)
                flag = 1 if account_in(row['player'], top,
                                       legacy_exact=legacy_exact_accounts) else 0
                payload.append(flag)
                rows += 1
                top_rows += flag
    path = dest_dir / f'{mask_name}.u8'
    path.write_bytes(bytes(payload))
    meta = {
        'dtype': 'uint8',
        'rows': rows,
        'top_mover_rows': top_rows,
        'definition': '1 = row mover is one of the 50 top accounts',
        'account_matching': 'legacy_exact' if legacy_exact_accounts else 'casefold',
        'source': srcs[0].name if len(srcs) == 1 else [str(s) for s in srcs],
        'source_sha256': source_sha[srcs[0].name] if len(srcs) == 1 else source_sha,
        'sources_sha256': source_sha,
        'mask_sha256': sha256_file(path),
        'training': False,
    }
    (dest_dir / f'{mask_name}.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--months', nargs='+', default=['2025-11', '2026-10'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mask-only', action='store_true')
    ap.add_argument('--legacy-exact-accounts', action='store_true',
                    help='match account names case-sensitively (pre-casefold builds only)')
    ap.add_argument('--exclude-gids-from', type=Path, action='append', default=[],
                    help='selection JSON whose game ids must be excluded (repeatable)')
    ap.add_argument('--mask-source', type=Path, action='append', default=[],
                    help='JSONL row source for --mask-only (default: OUT/train.jsonl.gz)')
    ap.add_argument('--mask-out', type=Path, default=None,
                    help='directory for --mask-only output (default: --out)')
    ap.add_argument('--mask-name', default='top_mover_mask')
    ap.add_argument('--version', default=None)
    ap.add_argument('--drop-frozen-eval', action='store_true',
                    help='drop rows whose input key is in the frozen evaluation suites')
    args = ap.parse_args(argv)
    if args.mask_only:
        return mask_only(args.out, legacy_exact_accounts=args.legacy_exact_accounts,
                         sources=args.mask_source, mask_out=args.mask_out,
                         mask_name=args.mask_name)
    exclude_gids = set()
    for path in args.exclude_gids_from:
        exclude_gids |= load_gid_file(path)
    return build(args.months, args.out, legacy_exact_accounts=args.legacy_exact_accounts,
                 exclude_gids=exclude_gids, version=args.version,
                 drop_frozen_eval=args.drop_frozen_eval)


if __name__ == '__main__':
    raise SystemExit(main())
