#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""Post-filter P1 train rows for frozen-eval keys and verify all outputs."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
ROOT = REPO / 'datasets' / 'human_antichess_preflight'
OUT = ROOT / 'prepared' / 'monthly_p1_2026-10_optionB'
VERSION = 'monthly-p1-2026-10-optionB-v1'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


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
    global OUT, VERSION
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--month', default='2026-10')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--rebuild-report', action='store_true',
                    help='rebuild build_report.json and manifest.json from the row JSONL')
    args = ap.parse_args(argv)
    OUT = (args.out or ROOT / 'prepared' / f'monthly_p1_{args.month}_optionB').expanduser().resolve()
    VERSION = f'monthly-p1-{args.month}-optionB-v1'
    frozen = frozen_keys()
    train = OUT / 'train.jsonl.gz'
    orig = OUT / 'train.jsonl.gz.orig'
    tmp = OUT / 'train.jsonl.gz.tmp'
    if args.rebuild_report and not orig.exists():
        shutil.copy2(train, orig)
    dropped = 0
    kept = 0
    dropped_games = set()
    with (gzip.open(train, 'rt', encoding='utf-8') as src,
          gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=3) as dst):
        for line in src:
            row = json.loads(line)
            if row['input_key'] in frozen:
                dropped += 1
                dropped_games.add(row['game_id'])
                continue
            dst.write(line)
            kept += 1
    os.replace(tmp, train)

    counters = Counter()
    rows_by_file = Counter()
    games_by_file = Counter()
    rows_by_band = Counter()
    rows_by_speed = Counter()
    games_by_band = Counter()
    games_by_speed = Counter()
    term_by_file = defaultdict(Counter)
    movers_by_file = defaultdict(set)
    accounts = set()
    frozen_hits = defaultdict(set)
    seen_rows = set()
    games_seen = defaultdict(set)
    gid_files = defaultdict(set)
    game_rows = Counter()
    game_first = {}
    bad = Counter()
    api_accounts = {a['id'] for a in json.loads((ROOT / 'raw' / 'acquisition_meta.json').read_text())['accounts']}
    api_report = json.loads((
        ROOT / 'prepared' / 'human-antichess-prefight-v2-20261102.prepare_report.json').read_text())
    api_ids = set(api_report['train_game_ids']) | set(api_report['validation_game_ids'])

    for split in ('train', 'validation', 'account_validation', 'both_heldout'):
        p = OUT / f'{split}.jsonl.gz'
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                counters['rows'] += 1
                rows_by_file[split] += 1
                if r['split'] != split:
                    bad['split_mismatch'] += 1
                if 'move_index' in r:
                    bad['move_index_present'] += 1
                if r['move_uci'] == '':
                    bad['empty_move'] += 1
                if r['row_id'] in seen_rows:
                    bad['duplicate_row_id'] += 1
                seen_rows.add(r['row_id'])
                gid = r['game_id']
                gid_files[gid].add(split)
                game_rows[gid] += 1
                game_first.setdefault(gid, r)
                if gid not in games_seen[split]:
                    games_seen[split].add(gid)
                    games_by_file[split] += 1
                    games_by_band[(split, r['rating_band'])] += 1
                    games_by_speed[(split, r['speed'])] += 1
                rows_by_band[(split, r['rating_band'])] += 1
                rows_by_speed[(split, r['speed'])] += 1
                term_by_file[split][r['termination']] += 1
                movers_by_file[split].add(r['player'])
                accounts.update((r['player'], r['opponent']))
                if r['input_key'] in frozen:
                    frozen_hits[split].add(r['input_key'])
                if r['player'] in api_accounts or r['opponent'] in api_accounts or gid in api_ids:
                    bad['api_overlap'] += 1
                if r['mover_is_bot']:
                    bad['bot_mover'] += 1
                if r['opponent_is_bot'] and r['outcome_reliability'] > 0.5:
                    bad['bot_reliability_above_0.5'] += 1
                if r['speed'] == 'bullet' and r['speed_factor'] != 0.70:
                    bad['bullet_speed_factor'] += 1
                if r['speed'] == 'blitz' and r['speed_factor'] != 1.00:
                    bad['blitz_speed_factor'] += 1
                expected_band = ('1500-1999' if r['player_rating'] < 2000
                                 else ('2000-2199' if r['player_rating'] < 2200 else '2200+'))
                if r['rating_band'] != expected_band:
                    bad['rating_band_mismatch'] += 1
                expected_key = ikey(r['fen'])
                if r['input_key'] != expected_key:
                    bad['input_key_mismatch'] += 1
                expected_wdl = None
                if r['result'] == '1-0':
                    expected_wdl = 1 if r['side_to_move'] == 'white' else -1
                elif r['result'] == '0-1':
                    expected_wdl = -1 if r['side_to_move'] == 'white' else 1
                elif r['result'] == '1/2-1/2':
                    expected_wdl = 0
                if r['wdl_stm'] != expected_wdl:
                    bad['wdl_mismatch'] += 1

    cross_split = {g: sorted(v) for g, v in gid_files.items() if len(v) > 1}
    selection = json.loads((OUT / 'selection.json').read_text())
    sel_gids = {g['gid'] for g in selection['games']}
    row_gids = set(gid_files)
    if selection['selected'] != len(sel_gids):
        raise SystemExit(f'selection count mismatch: selected={selection["selected"]} '
                         f'unique={len(sel_gids)}')
    if not row_gids <= sel_gids:
        raise SystemExit(f'row gids outside selection: {len(row_gids - sel_gids)}')
    zero_move = len(sel_gids - row_gids)
    if selection['selected'] != len(row_gids) + zero_move:
        raise SystemExit(f'games_selected != games_with_rows + zero_move_games: '
                         f'{selection["selected"]} != {len(row_gids)} + {zero_move}')
    out = {
        'version': VERSION,
        'postfilter': {
            'frozen_train_rows_dropped': dropped,
            'frozen_train_games_affected': len(dropped_games),
            'train_rows_kept': kept,
        },
        'rows_by_file': dict(rows_by_file),
        'games_by_file': dict(games_by_file),
        'total_rows': sum(rows_by_file.values()),
        'total_games': sum(games_by_file.values()),
        'games_with_rows': len(row_gids),
        'zero_move_games': zero_move,
        'rows_by_band': {f'{k[0]}:{k[1]}': v for k, v in sorted(rows_by_band.items())},
        'games_by_band': {f'{k[0]}:{k[1]}': v for k, v in sorted(games_by_band.items())},
        'rows_by_speed': {f'{k[0]}:{k[1]}': v for k, v in sorted(rows_by_speed.items())},
        'games_by_speed': {f'{k[0]}:{k[1]}': v for k, v in sorted(games_by_speed.items())},
        'terminations': {k: dict(v) for k, v in term_by_file.items()},
        'distinct_accounts_all_splits': len(accounts),
        'distinct_movers_by_file': {k: len(v) for k, v in movers_by_file.items()},
        'frozen_eval': {'keys': len(frozen), 'hits_by_file': {k: len(v) for k, v in frozen_hits.items()}},
        'cross_split_games': {'count': len(cross_split), 'sample': dict(list(cross_split.items())[:10])},
        'bad': dict(bad),
        'files': {s: {
            'path': rel_path(OUT / f'{s}.jsonl.gz'),
            'bytes': (OUT / f'{s}.jsonl.gz').stat().st_size,
            'sha256': sha256_file(OUT / f'{s}.jsonl.gz'),
        } for s in ('train', 'validation', 'account_validation', 'both_heldout')},
    }
    (OUT / 'verification.json').write_text(json.dumps(out, indent=2) + '\n')

    if args.rebuild_report:
        sel_by_gid = {g['gid']: g for g in selection['games']}
        accepted = []
        for gid in sorted(game_rows):
            r = game_first[gid]
            meta = sel_by_gid[gid]
            accepted.append({
                'game_id': gid,
                'split': r['split'],
                'class': meta['class'],
                'rows': game_rows[gid],
                'speed': meta['speed'],
                'termination': r['termination'],
                'opponent_is_bot': bool(r['opponent_is_bot']),
            })
        accepted_sha = hashlib.sha256(
            json.dumps(sorted(accepted, key=lambda x: x['game_id']), sort_keys=True).encode()
        ).hexdigest()
        source = ROOT / 'monthly' / args.month / f'lichess_db_antichess_rated_{args.month}.pgn.zst'
        row_counts = {
            s: {'rows': rows_by_file[s], 'file': out['files'][s]}
            for s in ('train', 'validation', 'account_validation', 'both_heldout')
        }
        report = {
            'version': VERSION,
            'source': {
                'path': rel_path(source),
                'bytes': source.stat().st_size,
                'sha256': sha256_file(source),
            },
            'selection': {
                'path': rel_path(OUT / 'selection.json'),
                'sha256': sha256_file(OUT / 'selection.json'),
            },
            'admission': selection.get('admission', ''),
            'row_schema': 'move_index omitted; action encoded at load from move_uci; cap 120 human rows/game',
            'counters': {
                'games_written': len(row_gids),
                'no_human_rows': zero_move,
                'frozen_train_rows_dropped': dropped,
                'frozen_train_games_affected': len(dropped_games),
            },
            'selected_games': selection['selected'],
            'selection_missing': 0,
            'zero_move_games': zero_move,
            'games_by_file': out['games_by_file'],
            'rows_by_file': out['rows_by_file'],
            'games_by_band': out['games_by_band'],
            'rows_by_band': out['rows_by_band'],
            'games_by_speed': out['games_by_speed'],
            'rows_by_speed': out['rows_by_speed'],
            'terminations': out['terminations'],
            'distinct_accounts': len(accounts),
            'distinct_movers_by_file': out['distinct_movers_by_file'],
            'frozen_eval': {
                'keys': len(frozen),
                'hits_by_file': out['frozen_eval']['hits_by_file'],
                'train_dropped': dropped,
                'note': 'exact frozen input keys removed from train; hits remain in evaluation splits',
            },
            'files': out['files'],
            'row_counts_check': row_counts,
            'accepted_games_sha256': accepted_sha,
            'accepted_games_sha256_basis': 'postfiltered_row_files',
            'row_files_reselected': True,
            'report_rebuilt_from_jsonl': True,
            'training': False,
            'smoke': False,
            'production_changes': False,
        }
        (OUT / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
        (OUT / 'build_report.json.sha256').write_text(
            sha256_file(OUT / 'build_report.json') + '  build_report.json\n')
        manifest = {
            'manifest_version': VERSION,
            'status': 'P1_ROW_FILES_BUILT_NOT_TRAINED',
            'source_month': args.month,
            'selection_sha256': sha256_file(OUT / 'selection.json'),
            'files': out['files'],
            'counts': {'games': len(row_gids), 'rows': sum(rows_by_file.values())},
            'splits': {
                'train': 'T_train + game_split=train',
                'validation': 'T_train + game_split=validation',
                'account_validation': 'V1_one held-out accounts',
                'both_heldout': 'V2_both held-out accounts',
            },
            'row_id_format': 'sha256(game_id|ply|input_key|move_uci)',
            'zero_move_games': zero_move,
            'report_rebuilt_from_jsonl': True,
            'training': False,
        }
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        (OUT / 'manifest.json.sha256').write_text(
            sha256_file(OUT / 'manifest.json') + '  manifest.json\n')
    else:
        report = json.loads((OUT / 'build_report.json').read_text())
        report['counters']['frozen_train_rows_dropped'] = dropped
        report['counters']['games_written'] = sum(games_by_file.values())
        report['rows_by_file'] = dict(rows_by_file)
        report['games_by_file'] = dict(games_by_file)
        report['rows_by_band'] = out['rows_by_band']
        report['games_by_band'] = out['games_by_band']
        report['rows_by_speed'] = out['rows_by_speed']
        report['games_by_speed'] = out['games_by_speed']
        report['terminations'] = out['terminations']
        report['distinct_accounts'] = len(accounts)
        report['distinct_movers_by_file'] = out['distinct_movers_by_file']
        report['frozen_eval'] = {
            'keys': len(frozen),
            'hits_by_file': out['frozen_eval']['hits_by_file'],
            'train_dropped': dropped,
            'note': 'exact frozen input keys removed from train; hits remain in evaluation splits',
        }
        report['files'] = out['files']
        report['row_counts_check'] = {
            s: {'rows': rows_by_file[s], 'file': out['files'][s]}
            for s in ('train', 'validation', 'account_validation', 'both_heldout')
        }
        (OUT / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
        (OUT / 'build_report.json.sha256').write_text(
            sha256_file(OUT / 'build_report.json') + '  build_report.json\n')
        manifest = json.loads((OUT / 'manifest.json').read_text())
        manifest['files'] = out['files']
        manifest['counts'] = {'games': sum(games_by_file.values()), 'rows': sum(rows_by_file.values())}
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        (OUT / 'manifest.json.sha256').write_text(
            sha256_file(OUT / 'manifest.json') + '  manifest.json\n')
    (OUT / 'verification.json.sha256').write_text(
        sha256_file(OUT / 'verification.json') + '  verification.json\n')
    print(json.dumps(out, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
