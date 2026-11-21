"""Regression tests for the monthly P1 selector human-vs-bot flag."""

from tools.human_preflight.monthly import p1_select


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


def _games():
    return [
        _game('human1', 'alice', 'bob'),
        _game('hvb1', 'carol', 'CatNail', black_title='BOT'),
        _game('botbot1', 'CatNail', 'anti-bot', white_title='BOT', black_title='BOT'),
    ]


def test_default_keeps_human_vs_bot():
    summary, selected, manifest = p1_select.select_games(_games())
    gids = [g['gid'] for g in selected]
    assert summary['selected'] == 2
    assert 'hvb1' in gids
    assert summary['selected_human_vs_bot'] == 1
    assert summary['hvb_excluded_from_pool'] == 0
    assert [g['gid'] for g in manifest] == ['hvb1']


def test_flag_excludes_human_vs_bot():
    summary, selected, manifest = p1_select.select_games(_games(), exclude_human_vs_bot=True)
    gids = [g['gid'] for g in selected]
    assert summary['selected'] == 1
    assert gids == ['human1']
    assert summary['selected_human_vs_bot'] == 0
    assert summary['hvb_excluded_from_pool'] == 1
    assert [g['gid'] for g in manifest] == ['hvb1']


def test_p1_gid_dedupe_applies_before_cap():
    summary, selected, _ = p1_select.select_games(_games(), exclude_gids={'human1'}, targets={'1500-1999': 10})
    gids = [g['gid'] for g in selected]
    assert gids == ['hvb1']
    assert summary['p1_dedupe_excluded'] == 1
