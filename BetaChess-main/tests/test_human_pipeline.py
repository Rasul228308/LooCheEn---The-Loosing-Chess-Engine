"""Tests for the human-pool memmap path, D6 sampler, guard, probe and config.

No training. Synthetic shard directories are built under tmp_path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.data_loader import UniformPassSampler  # noqa: E402


def test_uniform_pass_sampler_covers_all_rows_without_replacement():
    sampler = UniformPassSampler(17, base_seed=235)
    first = list(sampler)
    second = list(sampler)
    assert sorted(first) == list(range(17))
    assert sorted(second) == list(range(17))
    assert first == np.random.default_rng(235).permutation(17).tolist()
    assert second == np.random.default_rng(236).permutation(17).tolist()
    assert first != second
    assert len(first) == len(set(first)) == 17
