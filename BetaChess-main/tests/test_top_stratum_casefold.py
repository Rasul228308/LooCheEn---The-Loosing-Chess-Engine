"""Casefold account matching in the top-stratum mask sidecar."""
from __future__ import annotations

import gzip
import json

from tools.human_preflight.monthly import build_top_stratum as bts


def _write_acquisition(root):
    raw = root / 'raw'
    raw.mkdir(parents=True)
    (raw / 'acquisition_meta.json').write_text(json.dumps({
        'accounts': [{'id': 'topmover_42', 'username': 'TopMover_42'}],
    }))


def _write_rows(path, players):
    with gzip.open(path, 'wt', encoding='utf-8') as fh:
        for i, player in enumerate(players):
            fh.write(json.dumps({'player': player, 'ply': i + 1}) + '\n')


def test_mask_sidecar_mixed_case(tmp_path, monkeypatch):
    monkeypatch.setattr(bts, 'ROOT', tmp_path)
    _write_acquisition(tmp_path)
    src = tmp_path / 'rows.jsonl.gz'
    _write_rows(src, ['TopMover_42', 'TOPMOVER_42', 'someone_else'])
    out = tmp_path / 'pool'
    side = tmp_path / 'pool' / 'train_shards_u8'

    bts.mask_only(out, sources=[src], mask_out=side)

    assert (side / 'top_mover_mask.u8').read_bytes() == bytes([1, 1, 0])
    meta = json.loads((side / 'top_mover_mask.json').read_text())
    assert meta['rows'] == 3
    assert meta['top_mover_rows'] == 2
    assert meta['account_matching'] == 'casefold'


def test_mask_sidecar_legacy_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(bts, 'ROOT', tmp_path)
    _write_acquisition(tmp_path)
    src = tmp_path / 'rows.jsonl.gz'
    _write_rows(src, ['TopMover_42', 'TOPMOVER_42'])
    out = tmp_path / 'pool'

    bts.mask_only(out, sources=[src], mask_out=out, legacy_exact_accounts=True)

    assert (out / 'top_mover_mask.u8').read_bytes() == bytes([1, 0])
    meta = json.loads((out / 'top_mover_mask.json').read_text())
    assert meta['account_matching'] == 'legacy_exact'
    assert meta['top_mover_rows'] == 1


def test_load_gid_file_selection(tmp_path):
    path = tmp_path / 'selection.json'
    path.write_text(json.dumps({'games': [{'gid': 'aaa'}, {'gid': 'bbb'}]}))
    assert bts.load_gid_file(path) == {'aaa', 'bbb'}


def test_bucket_same_for_case_variants():
    assert len({bts.bucket(n) for n in ('NehaBetea', 'nehabetea', 'NEHABETEA')}) == 1
