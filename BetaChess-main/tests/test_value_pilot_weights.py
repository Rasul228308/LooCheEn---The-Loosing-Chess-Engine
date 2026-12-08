"""Per-game value weighting (VALUE_PILOT_SFV S4a) on synthetic shards."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.data_loader import BoardData, collate_sparse_batch  # noqa: E402
from beta_chess.human_shards import open_pool  # noqa: E402
from beta_chess.value_weighting import (  # noqa: E402
    game_value_weights,
    normalize_batch_weights,
)


def _write_shard(path: Path, rows: int = 4, lengths=None, policy_weights=None) -> Path:
    path.mkdir(parents=True)
    np.save(path / "states.npy", np.zeros((rows, 16, 8, 8), dtype=np.uint8))
    np.save(path / "legal_row_ptr.npy", np.arange(rows + 1, dtype=np.int64) * 2)
    np.save(path / "legal_indices.npy", np.zeros(rows * 2, dtype=np.int64))
    np.save(path / "moves.npy", np.zeros(rows, dtype=np.int64))
    np.save(path / "values.npy", np.zeros(rows, dtype=np.float32))
    np.save(path / "policy_weights.npy",
            np.ones(rows, dtype=np.float32) if policy_weights is None
            else np.asarray(policy_weights, dtype=np.float32))
    np.save(path / "value_weights.npy", np.ones(rows, dtype=np.float32))
    np.save(path / "sources.npy", np.ones(rows, dtype=np.int8))
    if lengths is not None:
        np.save(path / "game_lengths.npy", np.asarray(lengths, dtype=np.int32))
    (path / "manifest.json").write_text(
        json.dumps({"rows": rows, "capacity": rows, "seen": rows, "illegal": 0})
    )
    (path / "_COMPLETE.json").write_text(
        json.dumps({"rows": rows, "all_zero_rows": 0})
    )
    return path


def test_game_weights_finite_for_short_and_long_games():
    w = game_value_weights([1, 200])
    assert np.all(np.isfinite(w))
    assert w[0] == 1.0
    assert abs(float(w[1]) - 1.0 / np.sqrt(200.0)) < 1e-7


def test_batch_weights_renormalise_to_mean_one():
    w = game_value_weights([1, 3, 60, 200])
    out = normalize_batch_weights(w)
    assert abs(float(out.mean()) - 1.0) <= 1e-6
    assert np.all(np.isfinite(out))


def test_loader_returns_per_game_weights_and_keeps_policy_weights(tmp_path):
    shard = _write_shard(tmp_path / "s", rows=4, lengths=[1, 4, 60, 200],
                         policy_weights=[0.0, 1.0, 1.0, 1.0])
    cd = open_pool(shard, memmap_arrays=True)
    assert cd.game_weights is not None
    assert np.allclose(cd.game_weights, game_value_weights([1, 4, 60, 200]))
    data = BoardData.from_columns(cd)
    item = data[1]
    assert abs(float(item[14]) - 0.5) < 1e-7
    assert float(data[0][6]) == 0.0
    batch = collate_sparse_batch([data[i] for i in range(len(data))])
    assert batch[14].shape == (4,)
    assert torch_allclose(batch[6], data.policy_weights)


def test_no_sidecar_keeps_unit_game_weights(tmp_path):
    shard = _write_shard(tmp_path / "s", rows=2)
    cd = open_pool(shard)
    assert cd.game_weights is None
    data = BoardData.from_columns(cd)
    assert all(float(data[i][14]) == 1.0 for i in range(len(data)))


def torch_allclose(a, b):
    return bool(np.allclose(np.asarray(a), np.asarray(b)))
