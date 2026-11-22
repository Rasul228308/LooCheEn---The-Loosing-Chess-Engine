#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""Build P1 monthly Option B row files from the 2026-10 dump.

Read-only source: one approved .pgn.zst. No training, no optimizer, no API
manifest overwrite, no production change. New builds default to header-first
selection: headers pick the selected gids, movetext is parsed only for those
games. --legacy-parser restores the full chess.pgn parse of every block.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn
import chess.variant
from compression import zstd

try:
    from .account_norm import account_in, normalize_accounts
except ImportError:
    from account_norm import account_in, normalize_accounts

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
ROOT = REPO / 'datasets' / 'human_antichess_preflight'
sys.path.insert(0, str(REPO))


VERSION = 'monthly-p1-2026-10-optionB-v1'
OUT = ROOT / 'prepared' / 'monthly_p1_2026-10_optionB'
SOURCE = ROOT / 'monthly' / '2026-10' / 'lichess_db_antichess_rated_2026-10.pgn.zst'
CAP = 120
BOT_TITLES = {'BOT'}
BOT_IDS = {'variantsbot', 'torombot', 'anti-bot'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rel_path(path: Path) -> str:
    """Repo-relative path when inside ROOT, absolute string otherwise."""
    p = Path(path).expanduser().resolve()
    try:
        return str(p.relative_to(ROOT.expanduser().resolve()))
    except ValueError:
        return str(p)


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


def is_bot_headers(headers, color: str) -> bool:
    title = (headers.get(f'{color}Title') or '').strip().upper()
    name = (headers.get(color) or '').strip().lower()
    return title in BOT_TITLES or name in BOT_IDS


def game_id(headers) -> str:
    raw = headers.get('GameId')
    if raw:
        return raw
    site = headers.get('Site', '')
    m = re.search(r'/([A-Za-z0-9]{8})$', site)
    return m.group(1) if m else hid(str(headers))


def load_games(path: Path):
    with zstd.ZstdFile(path, 'rb') as raw, io.TextIOWrapper(raw, encoding='utf-8', errors='replace') as text:
        while True:
            game = chess.pgn.read_game(text)
            if game is None:
                return
            yield game


TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]$')


def unescape_header(value: str) -> str:
    return value.replace('\\"', '"').replace('\\\\', '\\')


def iter_header_blocks(path: Path):
    """Yield (header_lines, movetext, headers) without replaying the game."""
    headers: dict[str, str] = {}
    header_lines: list[str] = []
    movetext: list[str] = []
    state = 'header'
    with zstd.ZstdFile(path, 'rb') as raw, io.TextIOWrapper(raw, encoding='utf-8', errors='replace') as text:
        while True:
            line = text.readline()
            if not line:
                break
            stripped = line.strip()
            if state == 'header':
                if not stripped:
                    if headers:
                        state = 'moves'
                    continue
                m = TAG_RE.match(stripped)
                if m:
                    headers[m.group(1)] = unescape_header(m.group(2))
                    header_lines.append(line)
                continue
            if stripped:
                movetext.append(line)
                continue
            yield header_lines, ''.join(movetext), headers
            headers, header_lines, movetext = {}, [], []
            state = 'header'
    if state == 'moves' and headers:
        yield header_lines, ''.join(movetext), headers


def iter_selected_games(path: Path, chosen: set[str], counters: Counter):
    """Parse only blocks whose header gid is in chosen (header-first default)."""
    for header_lines, movetext, headers in iter_header_blocks(path):
        counters['games_seen'] += 1
        gid = game_id(headers)
        if gid not in chosen:
            counters['header_skipped'] += 1
            continue
        counters['games_parsed'] += 1
        game = chess.pgn.read_game(io.StringIO(''.join(header_lines) + '\n' + movetext))
        if game is None:
            counters['header_parse_none'] += 1
            continue
        yield game


def frozen_keys() -> set[str]:
    keys = set()
    suite = json.loads((REPO / 'search_quality_suite.json').read_text())
    for p in suite.get('positions', []):
        keys.add(ikey(p['fen']))
    for name in ('mini_suite.fen', 'mini_suite_v1.fen'):
        for line in (REPO / 'evaluation' / 'openings' / name).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                keys.add(ikey(line))
    return keys


def main(argv=None) -> int:
    global OUT, SOURCE, VERSION
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--month', default='2026-10')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--legacy-parser', action='store_true',
                    help='full chess.pgn parse of every block (pre-header-first behavior)')
    ap.add_argument('--legacy-exact-accounts', action='store_true',
                    help='match API accounts by exact case instead of casefold')
    args = ap.parse_args(argv)
    month = args.month
    OUT = (args.out or ROOT / 'prepared' / f'monthly_p1_{month}_optionB').expanduser().resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE = ROOT / 'monthly' / month / f'lichess_db_antichess_rated_{month}.pgn.zst'
    VERSION = f'monthly-p1-{month}-optionB-v1'
    selection_path = OUT / 'selection.json'
    selection = json.loads(selection_path.read_text())
    chosen = {g['gid']: g for g in selection['games']}
    if len(chosen) != selection['selected']:
        raise SystemExit('selection duplicate gid')

    report = json.loads((ROOT / 'prepared' / 'human-antichess-prefight-v2-20261102.prepare_report.json').read_text())
    api_ids = set(report['train_game_ids']) | set(report['validation_game_ids'])
    raw_accounts = json.loads((ROOT / 'raw' / 'acquisition_meta.json').read_text())['accounts']
    api_accounts = normalize_accounts(
        [a['id'] if args.legacy_exact_accounts else (a.get('username') or a['id'])
         for a in raw_accounts],
        legacy_exact=args.legacy_exact_accounts,
    )

    frozen = frozen_keys()
    files = {
        'train': gzip.open(OUT / 'train.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3),  # noqa: SIM115
        'validation': gzip.open(OUT / 'validation.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3),  # noqa: SIM115
        'account_validation': gzip.open(OUT / 'account_validation.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3),  # noqa: SIM115
        'both_heldout': gzip.open(OUT / 'both_heldout.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3),  # noqa: SIM115
    }
    split_for_class = {
        'T_train': None,  # uses game_split
        'V1_one': 'account_validation',
        'V2_both': 'both_heldout',
    }
    counters = Counter()
    rows_by_file = Counter()
    games_by_file = Counter()
    rows_by_band = Counter()
    rows_by_speed = Counter()
    games_by_band = Counter()
    games_by_speed = Counter()
    term_by_file = defaultdict(Counter)
    accounts = set()
    movers_by_file = defaultdict(set)
    frozen_hits = defaultdict(set)
    selected_seen = set()
    seen_ids = set()
    accepted_games = []

    def write_row(row, fh):
        fh.write(json.dumps(row, sort_keys=True) + '\n')
        rows_by_file[row['split']] += 1
        rows_by_band[(row['split'], row['rating_band'])] += 1
        rows_by_speed[(row['split'], row['speed'])] += 1
        movers_by_file[row['split']].add(row['player'])
        if row['input_key'] in frozen:
            frozen_hits[row['split']].add(row['input_key'])

    game_iter = load_games(SOURCE) if args.legacy_parser else iter_selected_games(SOURCE, chosen, counters)
    for game in game_iter:
        if args.legacy_parser:
            counters['games_seen'] += 1
        hd = game.headers
        gid = game_id(hd)
        meta = chosen.get(gid)
        if meta is None:
            continue
        selected_seen.add(gid)
        if gid in seen_ids:
            counters['duplicate_gid'] += 1
            continue
        seen_ids.add(gid)
        if (gid in api_ids
                or account_in(hd.get('White'), api_accounts)
                or account_in(hd.get('Black'), api_accounts)):
            counters['api_overlap'] += 1
            continue
        result = hd.get('Result', '*')
        term = hd.get('Termination', '')
        sp = meta['speed']
        if result not in ('1-0', '0-1', '1/2-1/2'):
            counters['unusable_result'] += 1
            continue
        wb, bb = is_bot_headers(hd, 'White'), is_bot_headers(hd, 'Black')
        if wb and bb:
            counters['bot_vs_bot'] += 1
            continue
        try:
            tc = hd['TimeControl']
            m = re.fullmatch(r'(\d+)\+(\d+)', tc)
            initial, increment = int(m.group(1)), int(m.group(2))
            wr, br = int(hd['WhiteElo']), int(hd['BlackElo'])
        except Exception:
            counters['invalid_headers'] += 1
            continue
        avg = (wr + br) / 2
        if avg < 1500:
            counters['rating_below_1500'] += 1
            continue
        if term == 'Abandoned':
            counters['abandoned'] += 1
            continue
        cls = meta['class']
        split = meta['game_split'] if cls == 'T_train' else split_for_class[cls]
        if split not in files:
            counters['bad_split'] += 1
            continue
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
            mover_bot = wb if side_white else bb
            if not mover_bot:
                mover_rating = wr if side_white else br
                rf = (0.25 if mover_rating < 1500 else
                      (0.50 if mover_rating < 2000 else
                       (0.75 if mover_rating < 2200 else 1.00)))
                sf = 0.70 if sp == 'bullet' else 1.00
                outcome_rel = 1.0 if term == 'Normal' else 0.5
                if wb or bb:
                    outcome_rel = min(outcome_rel, 0.5)
                row = {
                    'source': 'human',
                    'version': VERSION,
                    'game_id': gid,
                    'split': split,
                    'ply': len(ucis) + 1,
                    'side_to_move': 'white' if side_white else 'black',
                    'fen': board.fen(),
                    'raw_board_key': fkey(board.fen()),
                    'input_key': ikey(board.fen()),
                    'move_uci': ac.uci(),
                    'wdl_stm': result_wdl(result, side_white),
                    'player': hd.get('White' if side_white else 'Black'),
                    'player_rating': mover_rating,
                    'opponent': hd.get('Black' if side_white else 'White'),
                    'opponent_rating': br if side_white else wr,
                    'opponent_is_bot': bb if side_white else wb,
                    'mover_is_bot': False,
                    'time_control': tc,
                    'initial_seconds': initial,
                    'increment_seconds': increment,
                    'speed': sp,
                    'termination': term,
                    'result': result,
                    'game_length_plies': game_len,
                    'game_length_fullmoves': fullmoves,
                    'clock_seconds': node.clock(),
                    'analysis_available': False,
                    'source_file': rel_path(SOURCE),
                    'rating_factor': rf,
                    'length_factor': length_factor,
                    'speed_factor': sf,
                    'outcome_reliability': outcome_rel,
                    'opening_prefix_4': ' '.join(ucis[:4]),
                    'opening_prefix_8': ' '.join(ucis[:8]),
                }
                row['rating_band'] = ('1500-1999' if mover_rating < 2000
                                      else ('2000-2199' if mover_rating < 2200 else '2200+'))
                row['row_id'] = hid(f"{gid}|{row['ply']}|{row['input_key']}|{ac.uci()}")
                game_rows.append(row)
            ucis.append(ac.uci())
            board.push(ac)
        if illegal:
            continue
        if not game_rows:
            counters['no_human_rows'] += 1
            continue
        if len(game_rows) > CAP:
            counters['rows_capped'] += len(game_rows) - CAP
            game_rows = even_sample(game_rows, CAP)
        for row in game_rows:
            write_row(row, files[split])
        counters['games_written'] += 1
        games_by_file[split] += 1
        games_by_band[(split, meta['band'])] += 1
        games_by_speed[(split, sp)] += 1
        term_by_file[split][term] += 1
        accounts.update((hd.get('White'), hd.get('Black')))
        if wb or bb:
            counters['human_vs_bot_games'] += 1
        accepted_games.append({
            'game_id': gid, 'split': split, 'class': cls, 'rows': len(game_rows),
            'speed': sp, 'termination': term, 'opponent_is_bot': bool(wb or bb),
        })

    for fh in files.values():
        fh.close()

    missing = set(chosen) - selected_seen
    if missing:
        counters['selection_not_found'] = len(missing)

    file_info = {}
    for split in files:
        p = OUT / f'{split}.jsonl.gz'
        file_info[split] = {'path': rel_path(p), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}

    out = {
        'version': VERSION,
        'source': {
            'path': rel_path(SOURCE),
            'bytes': SOURCE.stat().st_size,
            'sha256': sha256_file(SOURCE),
        },
        'selection': {'path': rel_path(selection_path), 'sha256': sha256_file(selection_path)},
        'admission': selection['admission'],
        'parser': 'legacy_full' if args.legacy_parser else 'header_first',
        'account_matching': 'legacy_exact' if args.legacy_exact_accounts else 'casefold',
        'row_schema': 'move_index omitted; action encoded at load from move_uci; cap 120 human rows/game',
        'counters': dict(counters),
        'selected_games': len(chosen),
        'selection_missing': len(missing),
        'games_by_file': dict(games_by_file),
        'rows_by_file': dict(rows_by_file),
        'games_by_band': {f'{k[0]}:{k[1]}': v for k, v in sorted(games_by_band.items())},
        'rows_by_band': {f'{k[0]}:{k[1]}': v for k, v in sorted(rows_by_band.items())},
        'games_by_speed': {f'{k[0]}:{k[1]}': v for k, v in sorted(games_by_speed.items())},
        'rows_by_speed': {f'{k[0]}:{k[1]}': v for k, v in sorted(rows_by_speed.items())},
        'terminations': {k: dict(v) for k, v in term_by_file.items()},
        'distinct_accounts': len(accounts),
        'distinct_movers_by_file': {k: len(v) for k, v in movers_by_file.items()},
        'frozen_eval': {
            'keys': len(frozen),
            'hits_by_file': {k: len(v) for k, v in frozen_hits.items()},
            'train_dropped': 0,
            'note': 'exact input keys retained in row files; training loader must drop train hits',
        },
        'files': file_info,
        'row_counts_check': {k: {'rows': rows_by_file[k], 'file': file_info[k]} for k in files},
        'accepted_games_sha256': hid(json.dumps(sorted(accepted_games, key=lambda x: x['game_id']), sort_keys=True)),
        'training': False,
        'smoke': False,
        'production_changes': False,
    }
    (OUT / 'build_report.json').write_text(json.dumps(out, indent=2) + '\n')
    (OUT / 'manifest.json').write_text(json.dumps({
        'manifest_version': VERSION,
        'status': 'P1_ROW_FILES_BUILT_NOT_TRAINED',
        'source_month': month,
        'selection_sha256': out['selection']['sha256'],
        'files': file_info,
        'counts': {'games': sum(games_by_file.values()), 'rows': sum(rows_by_file.values())},
        'splits': {
            'train': 'T_train + game_split=train',
            'validation': 'T_train + game_split=validation',
            'account_validation': 'V1_one held-out accounts',
            'both_heldout': 'V2_both held-out accounts',
        },
        'row_id_format': 'sha256(game_id|ply|input_key|move_uci)',
        'training': False,
    }, indent=2) + '\n')
    for name in ('build_report.json', 'manifest.json'):
        (OUT / f'{name}.sha256').write_text(sha256_file(OUT / name) + '  ' + name + '\n')
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
