#!/usr/bin/env python3
"""Integrity gates for monthly P1 pools and top strata (read-only).

Checks per pool: row counts agree across JSONL, shard manifest, shard marker,
shard arrays, mask and build report; no duplicate legal indices per row; no
API account/gid; no held-out account; no bot row; no frozen-eval row.

Across pools: game-id overlap is zero.

Writes only diagnostics/logs/p4_integrity_gates.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
ROOT = REPO / 'datasets' / 'human_antichess_preflight'
PREP = ROOT / 'prepared'
ACQ = ROOT / 'raw' / 'acquisition_meta.json'
V2 = PREP / 'human-antichess-prefight-v2-20261102.prepare_report.json'
SPLITS = ('train', 'validation', 'account_validation', 'both_heldout')
ACC = 'heldout-account-v2-20261120'

failures: list[str] = []


def fail(check: str, detail: str) -> None:
    failures.append(f'{check}: {detail}')
    print(f'FAIL {check} {detail}')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def heldout(account: str) -> bool:
    return int(hashlib.sha256((ACC + ':' + account.casefold()).encode()).hexdigest()[:8], 16) % 20 == 0


def frozen_keys() -> set[str]:
    keys = set()
    for p in json.loads((REPO / 'search_quality_suite.json').read_text()).get('positions', []):
        keys.add(ikey(p['fen']))
    for name in ('mini_suite.fen', 'mini_suite_v1.fen'):
        for line in (REPO / 'evaluation' / 'openings' / name).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                keys.add(ikey(line))
    return keys


def ikey(fen: str) -> str:
    parts = fen.split()
    return f'{" ".join(parts[:4])}|{min(int(parts[4]), 100)}'


def jsonl_files(pool: Path) -> list[Path]:
    return [pool / f'{s}.jsonl.gz' for s in SPLITS if (pool / f'{s}.jsonl.gz').is_file()]


def scan_rows(path: Path, frozen: set[str], api_accounts: set[str], api_ids: set[str],
              train_gates: bool, check_api_accounts: bool = True) -> tuple[int, set[str]]:
    rows = 0
    gids: set[str] = set()
    bad = {'api_account': 0, 'api_gid': 0, 'heldout': 0, 'bot': 0, 'frozen': 0}
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            rows += 1
            gids.add(r['game_id'])
            if not train_gates:
                continue
            player = str(r['player'])
            opponent = str(r['opponent'])
            if check_api_accounts and (player.casefold() in api_accounts
                                       or opponent.casefold() in api_accounts):
                bad['api_account'] += 1
            if r['game_id'] in api_ids:
                bad['api_gid'] += 1
            if heldout(player) or heldout(opponent):
                bad['heldout'] += 1
            if r['mover_is_bot'] or r['opponent_is_bot']:
                bad['bot'] += 1
            if r['input_key'] in frozen:
                bad['frozen'] += 1
    for key, n in bad.items():
        if n:
            fail('row_scan', f'{path}: {key}={n}')
    return rows, gids


def check_shards(pool: Path, label: str, jsonl_rows: int) -> dict:
    shard = pool / 'train_shards_u8'
    man = json.loads((shard / 'manifest.json').read_text())
    comp = json.loads((shard / '_COMPLETE.json').read_text())
    rows = int(man['rows'])
    if not (rows == int(comp['rows']) == int(comp['seen']) == int(man['seen']) == jsonl_rows):
        fail('row_counts', f'{label}: manifest={rows} marker={comp["rows"]}/{comp["seen"]} '
                           f'jsonl={jsonl_rows}')
        return {'rows': rows, 'dup_legal_rows': -1}

    if sha256(shard / 'manifest.json') != comp['manifest_sha256']:
        fail('manifest_sha', label)
    for name, expected in man.get('input_sha256', {}).items():
        p = pool / 'train.jsonl.gz'
        if sha256(p) != expected:
            fail('jsonl_sha', f'{label}:{name}')

    states = (shard / 'states.npy').stat().st_size
    if (states != int(man['states_bytes']) or states < rows * 1024
            or states - rows * 1024 >= 1024):
        fail('states_size', f'{label}: {states} vs {man["states_bytes"]} vs {rows * 1024}')
    for name in ('moves.npy', 'values.npy', 'policy_weights.npy', 'value_weights.npy',
                 'sources.npy'):
        if (shard / name).stat().st_size == 0:
            fail('shard_array', f'{label}:{name} empty')
    if int(man['illegal']) or int(comp['all_zero_rows']):
        fail('illegal', f'{label}: {man["illegal"]}/{comp["all_zero_rows"]}')

    ptr = np.load(shard / 'legal_row_ptr.npy', mmap_mode='r')
    legal = np.load(shard / 'legal_indices.npy', mmap_mode='r')
    if len(ptr) != rows + 1 or int(ptr[0]) != 0 or int(ptr[-1]) != len(legal):
        fail('legal_ptr', f'{label}: ptr={len(ptr)} rows={rows} end={int(ptr[-1])} legal={len(legal)}')
        return {'rows': rows, 'dup_legal_rows': -1}
    starts = np.asarray(ptr[:-1], dtype=np.int64)
    ends = np.asarray(ptr[1:], dtype=np.int64)
    boundary = np.zeros(len(legal), dtype=bool)
    boundary[starts[starts < len(legal)]] = True
    monotonic = (bool(np.all((legal[1:] > legal[:-1]) | boundary[1:]))
                 if len(legal) > 1 else True)
    dup_rows = 0
    if not monotonic:
        for s, e in zip(starts, ends, strict=False):
            a = np.sort(np.asarray(legal[s:e]))
            if a.size > 1 and np.any(a[1:] == a[:-1]):
                dup_rows += 1
        if dup_rows:
            fail('duplicate_legal', f'{label}: {dup_rows} rows')
    return {'rows': rows, 'dup_legal_rows': dup_rows}


def check_pool(pool: Path, label: str, frozen: set[str], api_accounts: set[str],
               api_ids: set[str], check_api_accounts: bool = True) -> dict:
    train = pool / 'train.jsonl.gz'
    shard = pool / 'train_shards_u8'
    mask_p = shard / 'top_mover_mask.u8'
    meta_p = shard / 'top_mover_mask.json'
    for p in (train, shard / 'manifest.json', shard / '_COMPLETE.json', mask_p, meta_p):
        if not p.is_file():
            fail('missing', f'{label}:{p}')
            return {'label': label, 'error': 'missing'}

    rows, gids = scan_rows(train, frozen, api_accounts, api_ids, train_gates=True,
                           check_api_accounts=check_api_accounts)
    shard_info = check_shards(pool, label, rows)

    mask = np.fromfile(mask_p, dtype=np.uint8)
    meta = json.loads(meta_p.read_text())
    if mask.size != rows or int(meta['rows']) != rows:
        fail('mask_rows', f'{label}: mask={mask.size} meta={meta["rows"]} jsonl={rows}')
    if int(meta['top_mover_rows']) != int(mask.sum()):
        fail('mask_meta', f'{label}: {meta["top_mover_rows"]} vs {int(mask.sum())}')
    if meta.get('source_sha256') != sha256(train):
        fail('mask_source_sha', label)

    report_p = pool / 'build_report.json'
    report_rows = None
    if report_p.is_file():
        report = json.loads(report_p.read_text())
        report_rows = report.get('row_counts_check', {}).get('train', {}).get('rows')
        if report_rows is None:
            report_rows = report.get('counters', {}).get('rows_written')
        if report_rows is not None and int(report_rows) != rows:
            fail('report_rows', f'{label}: {report_rows} vs {rows}')
        if ('counters' in report and 'top_mover_rows' in report['counters']
                and int(report['counters']['top_mover_rows']) != int(mask.sum())):
            fail('report_top_rows', label)
    verification_p = pool / 'verification.json'
    verification_rows = None
    if verification_p.is_file():
        verification = json.loads(verification_p.read_text())
        verification_rows = verification['rows_by_file'].get('train', 0)
        if verification_rows != rows:
            fail('verification_rows', f'{label}: {verification_rows} vs {rows}')
        if verification.get('bad'):
            fail('verification_bad', f'{label}: {verification["bad"]}')
    manifest_p = pool / 'manifest.json'
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text())
        if int(manifest['counts']['rows']) != rows:
            fail('pool_manifest_rows', f'{label}: {manifest["counts"]["rows"]} vs {rows}')

    all_gids = set(gids)
    for p in jsonl_files(pool):
        if p.name != 'train.jsonl.gz':
            _, part = scan_rows(p, frozen, api_accounts, api_ids, train_gates=False)
            all_gids |= part
    return {
        'label': label,
        'rows': rows,
        'games': len(all_gids),
        'top_mover_rows': int(mask.sum()),
        'shard': shard_info,
        'report_rows': report_rows,
        'verification_rows': verification_rows,
        'gids': all_gids,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pool', action='append', required=True,
                    help='label=path (repeatable)')
    ap.add_argument('--top-pool', action='append', default=[],
                    help='label whose rows may involve API accounts, e.g. top_v2_2026-09; '
                         'API gid/heldout/bot/frozen gates still apply')
    ap.add_argument('--out', type=Path, default=REPO / 'diagnostics/logs/p4_integrity_gates.json')
    args = ap.parse_args(argv)

    specs = []
    for item in args.pool:
        label, _, path = item.partition('=')
        specs.append((label, Path(path).expanduser().resolve()))
    acq = json.loads(ACQ.read_text())
    api_accounts = {(a.get('username') or a['id']).casefold() for a in acq['accounts']}
    api_accounts |= {a['id'].casefold() for a in acq['accounts']}
    v2 = json.loads(V2.read_text())
    api_ids = set(v2['train_game_ids']) | set(v2['validation_game_ids'])
    frozen = frozen_keys()

    results = []
    for label, pool in specs:
        print(f'[gate] {label} rows/mask/legal/api/heldout/bot/frozen')
        results.append(check_pool(pool, label, frozen, api_accounts, api_ids,
                                  check_api_accounts=label not in set(args.top_pool)))

    for i, a in enumerate(results):
        for b in results[i + 1:]:
            if 'gids' not in a or 'gids' not in b:
                continue
            n = len(a['gids'] & b['gids'])
            if n:
                fail('gid_overlap', f'{a["label"]}|{b["label"]}={n}')

    payload = {
        'pools': [{k: v for k, v in r.items() if k != 'gids'} for r in results],
        'overlap_pairs': {
            f'{a["label"]}|{b["label"]}': len(a['gids'] & b['gids'])
            for i, a in enumerate(results) for b in results[i + 1:]
            if 'gids' in a and 'gids' in b
        },
        'failures': failures,
        'ok': not failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({'ok': payload['ok'], 'failures': failures,
                      'overlap_pairs': payload['overlap_pairs']}, indent=2))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
