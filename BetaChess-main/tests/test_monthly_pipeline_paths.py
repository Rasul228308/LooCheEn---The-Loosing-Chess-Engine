"""Monthly P1 pipeline path handling and end-to-end smoke test.

Regression: `--out` may be relative even though ROOT is absolute. Every stage
must resolve it before building report paths.
Smoke: ~200 synthetic antichess games through build, postfilter, shards and the
mask sidecar, including all report/sidecar files.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from compression import zstd

from tools import human_shard_builder as hsb
from tools.human_preflight.monthly import build_monthly_p1 as bmp
from tools.human_preflight.monthly import build_top_stratum as bts
from tools.human_preflight.monthly import postfilter_monthly_p1 as pfm

MONTH = '2026-10'
MOVES = '1. e4 e5 2. Nf3 Nc6'


def _block(gid: str, white: str, black: str, moves: str = MOVES) -> str:
    body = f'{moves}\n' if moves else ''
    return (
        '[Event "Rated Antichess game"]\n'
        f'[Site "https://lichess.org/{gid}"]\n'
        f'[GameId "{gid}"]\n'
        f'[White "{white}"]\n'
        f'[Black "{black}"]\n'
        '[Result "1-0"]\n'
        '[TimeControl "300+0"]\n'
        '[Termination "Normal"]\n'
        '[WhiteElo "1900"]\n'
        '[BlackElo "1900"]\n'
        '\n'
        f'{body}'
        '\n'
    )


def _fixture(tmp_path: Path, games: int, zero_move_last: bool = False):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'search_quality_suite.json').write_text(json.dumps({'positions': []}))
    openings = repo / 'evaluation' / 'openings'
    openings.mkdir(parents=True)
    (openings / 'mini_suite.fen').write_text('')
    (openings / 'mini_suite_v1.fen').write_text('')

    root = tmp_path / 'datasets' / 'human_antichess_preflight'
    month_dir = root / 'monthly' / MONTH
    month_dir.mkdir(parents=True)
    blocks = []
    for i in range(games):
        moves = '' if zero_move_last and i == games - 1 else MOVES
        blocks.append(_block(f'{i:08d}', f'user{i}', f'rival{i}', moves))
    pgn = ''.join(blocks)
    (month_dir / f'lichess_db_antichess_rated_{MONTH}.pgn.zst').write_bytes(zstd.compress(pgn.encode()))

    prepared = root / 'prepared'
    prepared.mkdir()
    (prepared / 'human-antichess-prefight-v2-20261102.prepare_report.json').write_text(
        json.dumps({'train_game_ids': [], 'validation_game_ids': []}))
    raw = root / 'raw'
    raw.mkdir()
    (raw / 'acquisition_meta.json').write_text(json.dumps({'accounts': []}))
    return repo, root


def _write_selection(out: Path, games: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    selection = {
        'selected': games,
        'admission': {},
        'games': [
            {'gid': f'{i:08d}', 'class': 'T_train', 'game_split': 'train',
             'band': '1500-1999', 'speed': 'blitz', 'human_vs_bot': False}
            for i in range(games)
        ],
    }
    (out / 'selection.json').write_text(json.dumps(selection))


def _patch(monkeypatch, repo: Path, root: Path) -> None:
    monkeypatch.setattr(bmp, 'REPO', repo)
    monkeypatch.setattr(bmp, 'ROOT', root)
    monkeypatch.setattr(pfm, 'REPO', repo)
    monkeypatch.setattr(pfm, 'ROOT', root)
    monkeypatch.setattr(bts, 'ROOT', root)


def _build(monkeypatch, tmp_path: Path, games: int, out_arg: str,
           zero_move_last: bool = False) -> Path:
    repo, root = _fixture(tmp_path, games, zero_move_last=zero_move_last)
    _patch(monkeypatch, repo, root)
    out = (tmp_path / out_arg).resolve()
    _write_selection(out, games)
    monkeypatch.chdir(tmp_path)
    assert bmp.main(['--month', MONTH, '--out', out_arg]) == 0
    return out


def test_relative_out_resolves(tmp_path, monkeypatch):
    out = _build(monkeypatch, tmp_path, 3, 'relative_pool')

    report = json.loads((out / 'build_report.json').read_text())
    assert report['counters']['games_written'] == 3
    assert Path(report['files']['train']['path']).is_absolute()
    assert (out / 'manifest.json').is_file()


def test_absolute_out_resolves(tmp_path, monkeypatch):
    out = _build(monkeypatch, tmp_path, 3, str(tmp_path / 'absolute_pool'))

    report = json.loads((out / 'build_report.json').read_text())
    assert report['counters']['games_written'] == 3
    assert Path(report['files']['train']['path']).is_absolute()


def test_smoke_all_stages_200_games(tmp_path, monkeypatch):
    games = 200
    out = _build(monkeypatch, tmp_path, games, 'smoke_pool')

    # Stage 2: postfilter rewrites train and all report/sidecar files.
    monkeypatch.chdir(tmp_path)
    assert pfm.main(['--month', MONTH, '--out', 'smoke_pool']) == 0
    verification = json.loads((out / 'verification.json').read_text())
    assert verification['total_games'] == games
    assert verification['total_rows'] == games * 4
    assert verification['bad'] == {}
    for name in ('verification.json.sha256', 'manifest.json.sha256', 'build_report.json.sha256'):
        assert (out / name).is_file()

    # Stage 3: uint8 shards from a relative --source/--out.
    assert hsb.main(['--source', 'smoke_pool/train.jsonl.gz',
                     '--out', 'smoke_pool/train_shards_u8']) == 0
    shard_dir = out / 'train_shards_u8'
    shard_manifest = json.loads((shard_dir / 'manifest.json').read_text())
    marker = json.loads((shard_dir / '_COMPLETE.json').read_text())
    assert shard_manifest['rows'] == verification['total_rows']
    assert marker['seen'] == marker['rows'] == verification['total_rows']
    assert marker['illegal'] == marker['all_zero_rows'] == 0

    # Stage 4: top-mover mask sidecar beside the shards.
    bts.mask_only(Path('smoke_pool'), sources=[Path('smoke_pool/train.jsonl.gz')],
                  mask_out=Path('smoke_pool/train_shards_u8'))
    mask = (shard_dir / 'top_mover_mask.u8').read_bytes()
    mask_meta = json.loads((shard_dir / 'top_mover_mask.json').read_text())
    assert len(mask) == verification['total_rows']
    assert mask_meta['rows'] == verification['total_rows']
    assert mask_meta['top_mover_rows'] == 0
    assert (out / 'build_report.json').is_file()
    assert (out / 'manifest.json').is_file()
    assert (out / 'selection.json').is_file()
    with gzip.open(out / 'train.jsonl.gz', 'rt') as fh:
        assert sum(1 for _ in fh) == verification['total_rows']


def test_rebuild_report_fallback_zero_move(tmp_path, monkeypatch):
    games = 200
    out = _build(monkeypatch, tmp_path, games, 'fallback_pool', zero_move_last=True)
    before = (out / 'train.jsonl.gz').read_bytes()
    (out / 'build_report.json').replace(out / 'build_report.json.bak')
    (out / 'manifest.json').replace(out / 'manifest.json.bak')

    monkeypatch.chdir(tmp_path)
    assert pfm.main(['--month', MONTH, '--out', 'fallback_pool', '--rebuild-report']) == 0

    assert (out / 'train.jsonl.gz.orig').read_bytes() == before
    verification = json.loads((out / 'verification.json').read_text())
    assert verification['total_games'] == games - 1
    assert verification['total_rows'] == (games - 1) * 4
    assert verification['games_with_rows'] == games - 1
    assert verification['zero_move_games'] == 1
    assert verification['bad'] == {}

    report = json.loads((out / 'build_report.json').read_text())
    assert report['report_rebuilt_from_jsonl'] is True
    assert report['selected_games'] == games
    assert report['zero_move_games'] == 1
    assert report['counters']['games_written'] == games - 1
    assert report['counters']['no_human_rows'] == 1
    assert report['row_counts_check']['train']['rows'] == (games - 1) * 4

    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['counts'] == {'games': games - 1, 'rows': (games - 1) * 4}
    assert manifest['report_rebuilt_from_jsonl'] is True
    for name in ('build_report.json.sha256', 'manifest.json.sha256', 'verification.json.sha256'):
        assert (out / name).is_file()

    assert hsb.main(['--source', 'fallback_pool/train.jsonl.gz',
                     '--out', 'fallback_pool/train_shards_u8']) == 0
    bts.mask_only(Path('fallback_pool'), sources=[Path('fallback_pool/train.jsonl.gz')],
                  mask_out=Path('fallback_pool/train_shards_u8'))
    assert len((out / 'train_shards_u8' / 'top_mover_mask.u8').read_bytes()) == (games - 1) * 4
