"""Header-first block scan in the monthly P1 builder."""
from __future__ import annotations

from collections import Counter

from compression import zstd

from tools.human_preflight.monthly import build_monthly_p1 as bmp


def _block(gid: str, white: str = 'Alice', black: str = 'Bob', moves: str = '1. e4 e5') -> str:
    return (
        '[Event "Rated Antichess game"]\n'
        f'[Site "https://lichess.org/{gid}"]\n'
        f'[GameId "{gid}"]\n'
        f'[White "{white}"]\n'
        f'[Black "{black}"]\n'
        '[Result "1-0"]\n'
        '\n'
        f'{moves}\n'
        '\n'
    )


def test_iter_selected_games_skips_unselected_blocks(tmp_path):
    src = tmp_path / 'month.pgn.zst'
    payload = _block('aaaaaaaa') + _block('bbbbbbbb', moves='1. a4 b5 2. axb5')
    src.write_bytes(zstd.compress(payload.encode()))

    counters = Counter()
    games = list(bmp.iter_selected_games(src, {'bbbbbbbb'}, counters))

    assert [g.headers['GameId'] for g in games] == ['bbbbbbbb']
    assert counters['games_seen'] == 2
    assert counters['header_skipped'] == 1
    assert counters['games_parsed'] == 1
    assert len(list(games[0].mainline())) == 3
