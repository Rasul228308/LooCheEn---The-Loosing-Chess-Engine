"""Case-insensitive Lichess account matching (casefold) regression tests."""

import hashlib
import json
from pathlib import Path

import pytest

from tools.human_preflight.monthly import p1_select
from tools.human_preflight.monthly.account_norm import (
    account_in,
    normalize_account,
    normalize_accounts,
)

ROOT = Path('/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight')
SALT = 'heldout-account-v2-20261120'
REGISTERED = {
    '2026-10': ('433092b1428908d11622894037e16ba4431091c2c5a8b9c3f10a35b29172d90a', 99969),
    '2025-11': ('12b725dbce6fcb3e31c2bc92ea55a64ac3c3f7a3e65f112270a6aebc9b7eec63', 90975),
}
FLAGS = {'2026-10': {}, '2025-11': {'exclude_human_vs_bot': True, 'train_only': True}}


def _game(gid, white, black, white_title='', black_title=''):
    return {
        'gid': gid,
        'w': white,
        'b': black,
        'wt': white_title,
        'bt': black_title,
        'we': 1900,
        'be': 1900,
        'sp': 'blitz',
        'var': 'Antichess',
        'term': 'Normal',
        'res': '1-0',
    }


def test_normalize_account_mixed_case():
    assert normalize_account('ToPmOver_42') == 'topmover_42'
    assert normalize_account('ToPmOver_42', legacy_exact=True) == 'ToPmOver_42'
    assert normalize_accounts(['Alice', 'ALICE', 'bob']) == {'alice', 'bob'}
    assert normalize_accounts(['Alice', 'ALICE', 'bob'], legacy_exact=True) == {'Alice', 'ALICE', 'bob'}
    assert account_in('ALICE', normalize_accounts(['alice'])) is True
    assert (
        account_in('ALICE', normalize_accounts(['alice'], legacy_exact=True), legacy_exact=True)
        is False
    )


def test_api_account_exclusion_mixed_case():
    games = [_game('g1', 'TopMover', 'bob')]
    summary, selected, _ = p1_select.select_games(
        games, api_accounts={'topmover'}, targets={'1500-1999': 10},
    )
    assert selected == []
    assert summary['api_excluded'] == 1

    summary, selected, _ = p1_select.select_games(
        games,
        api_accounts={'topmover'},
        targets={'1500-1999': 10},
        legacy_exact_accounts=True,
    )
    assert [g['gid'] for g in selected] == ['g1']
    assert summary['api_excluded'] == 0


def test_bucket_same_for_case_variants():
    seen = {p1_select.bucket(name) for name in ('NehaBetea', 'nehabetea', 'NEHABETEA')}
    assert len(seen) == 1
    seen = {p1_select.bucket(name) for name in ('SomeOne', 'someone', 'SOMEONE')}
    assert len(seen) == 1


def _admitted(g):
    return (
        g['var'] == 'Antichess'
        and g['sp'] in ('bullet', 'blitz')
        and g['we'] is not None
        and g['be'] is not None
        and (g['we'] + g['be']) / 2 >= 1500
        and g['term'] != 'Abandoned'
        and not (g['wt'].upper() == 'BOT' and g['bt'].upper() == 'BOT')
        and g['res'] in ('1-0', '0-1', '1/2-1/2')
    )


def _heldout(name):
    digest = hashlib.sha256((SALT + ':' + name.casefold()).encode()).hexdigest()
    return int(digest[:8], 16) % 20 == 0


@pytest.mark.skipif(not (ROOT / 'monthly/2026-10/games_meta.jsonl').exists(), reason='local datasets absent')
def test_legacy_reproduces_registered_outputs():
    report = json.loads(
        (ROOT / 'prepared/human-antichess-prefight-v2-20261102.prepare_report.json').read_text()
    )
    api_ids = set(report['train_game_ids']) | set(report['validation_game_ids'])
    accounts = json.loads((ROOT / 'raw/acquisition_meta.json').read_text())['accounts']

    games_by_month = {}
    for month in ('2025-11', '2026-10'):
        with open(ROOT / 'monthly' / month / 'games_meta.jsonl') as f:
            games_by_month[month] = [json.loads(line) for line in f]

    # Historical top-stratum count with exact-case matching.
    top_exact = {a['id'] for a in accounts}
    top_games = 0
    for games in games_by_month.values():
        for g in games:
            if not _admitted(g) or g['gid'] in api_ids:
                continue
            if _heldout(g['w']) or _heldout(g['b']):
                continue
            if g['wt'].upper() == 'BOT' or g['bt'].upper() == 'BOT':
                continue
            if g['w'] in top_exact or g['b'] in top_exact:
                top_games += 1
    assert top_games == 13671

    # Historical P1 selection hashes with exact-case account exclusion.
    api_accounts = {a['id'] for a in accounts}
    for month, (expected_hash, expected_n) in REGISTERED.items():
        summary, selected, _ = p1_select.select_games(
            games_by_month[month],
            month,
            api_ids=api_ids,
            api_accounts=api_accounts,
            legacy_exact_accounts=True,
            **FLAGS[month],
        )
        gids = sorted(g['gid'] for g in selected)
        actual_hash = hashlib.sha256('\n'.join(gids).encode()).hexdigest()
        assert len(selected) == expected_n
        assert actual_hash == expected_hash
        assert summary['legacy_exact_accounts'] is True
