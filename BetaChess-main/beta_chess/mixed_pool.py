"""Full5-lite pool: top-stratum rows plus a seeded replay subset.

The replay subset is a runtime index view (no shard build): positions are
sampled uniformly without replacement from the concatenation of the regular
monthly pools and sorted for read locality, then mapped back to
(directory, local row). Numerical provenance: ``docs/NUMERICAL_DECISIONS.md``
(full5-lite section). This module only exposes deterministic index math plus a
lazy memmap dataset; it never writes corpora.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from beta_chess.human_shards import HumanPoolDataset, open_pool_dataset


def build_replay_index(replay_dirs, *, rows: int, seed: int = 235) -> np.ndarray:
    """Sorted, unique row positions sampled uniformly over the replay pools.

    ``rows`` positions are drawn without replacement from ``sum(shard_rows)``
    (seed ``seed``) and sorted ascending so chunk reads stay local.
    """
    total = int(len(HumanPoolDataset(replay_dirs)))
    take = int(rows)
    if take <= 0 or take > total:
        raise ValueError(f"replay rows {take} outside 1..{total}")
    idx = np.random.default_rng(int(seed)).permutation(total)[:take]
    idx.sort()
    return idx.astype(np.int64)


def plan_segment_spans(
    n_rows: int,
    *,
    chunk_rows: int = 512,
    segments: int = 10,
    chunks_per_segment: int = 2_500,
    seed: int = 235,
    top_rows: int | None = None,
) -> list[list[tuple[int, int]]]:
    """One seeded chunk permutation, cut into sequential segment slices.

    Chunk ids are the full ``n_rows // chunk_rows`` chunks; the first
    ``segments * chunks_per_segment`` ids of ``default_rng(seed).permutation``
    are taken and split in order. The discarded chunks include the tail rows
    that do not fill a chunk. Spans are global row ranges into the mixture.

    When ``top_rows`` is given (the first rows are the oracle/top shard), the
    plan requires full coverage (``need == n_chunks``) and stratifies chunks
    so every segment receives the same number of top and replay chunks. This
    keeps the oracle share uniform across segments for mixed batches.
    """
    chunk_rows = int(chunk_rows)
    n_chunks = int(n_rows) // chunk_rows
    need = int(segments) * int(chunks_per_segment)
    if chunk_rows <= 0 or need <= 0 or need > n_chunks:
        raise ValueError(
            f"cannot plan {segments}x{chunks_per_segment} chunks from {n_chunks}"
        )
    rng = np.random.default_rng(int(seed))
    if top_rows is None:
        perm = rng.permutation(n_chunks)[:need]
        out: list[list[tuple[int, int]]] = []
        for s in range(int(segments)):
            part = perm[s * int(chunks_per_segment) : (s + 1) * int(chunks_per_segment)]
            out.append(
                [(int(c) * chunk_rows, (int(c) + 1) * chunk_rows) for c in part]
            )
        return out
    top_chunks = int(top_rows) // chunk_rows
    rest_chunks = n_chunks - top_chunks
    if (
        top_chunks <= 0
        or rest_chunks <= 0
        or need != n_chunks
        or int(top_rows) % chunk_rows != 0
        or top_chunks % int(segments) != 0
        or rest_chunks % int(segments) != 0
    ):
        raise ValueError(
            "stratified plan needs full chunk coverage, chunk-aligned top_rows "
            f"and equal top/replay chunks per segment: top={top_chunks} "
            f"rest={rest_chunks} segments={segments} need={need}/{n_chunks}"
        )
    top_perm = rng.permutation(top_chunks)
    rest_perm = top_chunks + rng.permutation(rest_chunks)
    per_top = top_chunks // int(segments)
    per_rest = rest_chunks // int(segments)
    out = []
    for s in range(int(segments)):
        part = np.concatenate([
            top_perm[s * per_top : (s + 1) * per_top],
            rest_perm[s * per_rest : (s + 1) * per_rest],
        ])
        np.random.default_rng(int(seed) + 7919 * (s + 1)).shuffle(part)
        out.append(
            [(int(c) * chunk_rows, (int(c) + 1) * chunk_rows) for c in part]
        )
    return out


class ReplayMixtureDataset:
    """Top rows followed by a seeded, sorted subset of the replay pools.

    Global row ``i < len(top)`` is ``top[i]``; ``i >= len(top)`` is
    ``replay[replay_index[i - len(top)]]``. ``chunk_spans`` uses global
    contiguous chunks so a chunk may cross the top/replay seam (one chunk at
    most); ``__getitem__`` resolves every row individually.
    """

    is_lazy_human_pool = True

    def __init__(
        self,
        top_dirs,
        replay_dirs,
        replay_index,
        *,
        top_mover_multiplier: float = 1.0,
    ):
        if isinstance(top_dirs, (str, bytes)):
            top_dirs = [top_dirs]
        if isinstance(replay_dirs, (str, bytes)):
            replay_dirs = [replay_dirs]
        self._top = open_pool_dataset(
            list(top_dirs), top_mover_multiplier=top_mover_multiplier
        )
        self._replay = open_pool_dataset(list(replay_dirs))
        idx = np.asarray(replay_index, dtype=np.int64)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("replay_index must be a non-empty 1-D array")
        if idx.size > len(self._replay):
            raise ValueError("replay_index larger than the replay pool")
        if int(idx.max()) >= len(self._replay) or int(idx.min()) < 0:
            raise ValueError("replay_index out of range")
        if idx.size > 1 and bool((np.diff(idx) <= 0).any()):
            raise ValueError("replay_index must be sorted and unique")
        self._replay_index = idx
        self._top_rows = int(len(self._top))
        offsets = np.cumsum([0] + list(self._replay.shard_rows)).astype(np.int64)
        self._replay_dir = (
            np.searchsorted(offsets, idx, side="right") - 1
        ).astype(np.int16)
        self._replay_row = idx - offsets[self._replay_dir]

    def __len__(self) -> int:
        return self._top_rows + int(self._replay_index.size)

    @property
    def n_top(self) -> int:
        return self._top_rows

    @property
    def replay_rows(self) -> int:
        return int(self._replay_index.size)

    @property
    def shard_dirs(self):
        return tuple(self._top.shard_dirs) + tuple(self._replay.shard_dirs)

    @property
    def shard_rows(self):
        return (
            tuple(int(r) for r in self._top.shard_rows)
            + tuple(int(r) for r in self._replay.shard_rows)
        )

    def source_histogram(self) -> dict[int, int]:
        counts = dict(self._top.source_histogram())
        for spec, offset in zip(
            self._replay._specs, self._replay._offsets[:-1], strict=False
        ):
            lo = int(np.searchsorted(self._replay_index, offset, side="left"))
            hi = int(
                np.searchsorted(self._replay_index, offset + int(spec["rows"]), side="left")
            )
            if hi <= lo:
                continue
            local = self._replay_index[lo:hi] - offset
            codes = np.load(
                Path(spec["dir"]) / "sources.npy",
                mmap_mode="r",
            )
            values, n = np.unique(np.asarray(codes[local]), return_counts=True)
            for code, count in zip(values, n, strict=False):
                counts[int(code)] = counts.get(int(code), 0) + int(count)
        return counts

    def chunk_spans(self, chunk_rows: int = 512) -> list[tuple[int, int]]:
        step = int(chunk_rows)
        if step <= 0:
            raise ValueError("chunk_rows must be positive")
        n = len(self)
        return [(start, min(start + step, n)) for start in range(0, n - step + 1, step)]

    def __getitem__(self, idx):
        i = int(idx)
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        if i < self._top_rows:
            return self._top[i]
        j = i - self._top_rows
        replay_global = int(self._replay._offsets[self._replay_dir[j]]) + int(
            self._replay_row[j]
        )
        return self._replay[replay_global]


def open_replay_mixture(
    top_dirs,
    replay_dirs,
    *,
    replay_rows: int | None = None,
    replay_seed: int = 235,
    replay_index=None,
    top_mover_multiplier: float = 1.0,
) -> ReplayMixtureDataset:
    if replay_index is None:
        if replay_rows is None:
            raise ValueError("replay_rows is required when replay_index is omitted")
        idx = build_replay_index(replay_dirs, rows=replay_rows, seed=replay_seed)
    else:
        idx = replay_index
    return ReplayMixtureDataset(
        top_dirs,
        replay_dirs,
        idx,
        top_mover_multiplier=top_mover_multiplier,
    )
