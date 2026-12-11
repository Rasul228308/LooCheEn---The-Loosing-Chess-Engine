"""Shard-based human data path, mirroring the self-play shard pipeline.

The self-play path writes NPZ shards and streams them; this module does the
same for human rows, but stores states compactly (uint8) and exposes a
memmap-backed ``ColumnarData`` so training never loads the whole corpus into
RAM.

Two stages:

1. ``build_shards`` (one-time): read prepared JSONL.gz row files and write
   ``states.npy`` (uint8, CHW), a legal-action CSR pair, targets and weights,
   plus ``manifest.json``. Restart cost after this is a memmap open, not a
   13-minute re-encode.
2. ``open_pool`` (per run): memmap ``states.npy`` and load the small arrays,
   returning a ``ColumnarData`` whose ``states`` is a read-only memmap view.
   ``BoardData`` converts uint8 -> float32 one item at a time.

Channel 14 (halfmove clock) is the only non-binary channel. It is stored as
``round(clamp(halfmove/100, 0, 1) * 255)`` and divided by 255 on load. The
quantization step is 1/255 ~= 0.0039 and is recorded in the numerical register.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import shutil
import time
from array import array
from pathlib import Path

import chess
import chess.variant
import numpy as np

from beta_chess.data_loader import SOURCE_CODES, ColumnarData
from beta_chess.value_weighting import game_value_weights
from encoding import (
    INPUT_CHANNELS,
    encode_action,
    encode_board,
    legal_action_indices,
)

SOURCE_HUMAN = SOURCE_CODES["human"]
HALFMOVE_CHANNEL = 14
HALFMOVE_SCALE = 255.0


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _all_zero_rows(states, n: int, chunk: int = 100_000) -> int:
    """Count rows in ``states[:n]`` whose every element is zero."""
    total = 0
    view = states[:n]
    for start in range(0, n, chunk):
        block = np.asarray(view[start:start + chunk])
        flat = block.reshape(block.shape[0], -1)
        total += int((~flat.any(axis=1)).sum())
    return total


def _write_marker(out: Path, manifest: dict, all_zero: int, states_path: Path) -> dict:
    marker = {
        "version": 1,
        "rows": int(manifest["rows"]),
        "capacity": int(manifest["capacity"]),
        "seen": int(manifest["seen"]),
        "illegal": int(manifest["illegal"]),
        "all_zero_rows": int(all_zero),
        "states_bytes": int(states_path.stat().st_size),
        "states_sha256": _sha256_file(states_path),
        "manifest_sha256": _sha256_file(out / "manifest.json"),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "_COMPLETE.json").write_text(json.dumps(marker, indent=2) + "\n")
    return marker


def _count_lines(paths) -> int:
    total = 0
    for p in paths:
        with gzip.open(p, "rt") as f:
            for _ in f:
                total += 1
    return total


def _quantize_state(board) -> np.ndarray:
    """Encode a board to uint8 CHW, quantizing only the halfmove channel."""
    enc = np.transpose(encode_board(board), (2, 0, 1)).copy()  # (16,8,8) f32
    out = np.zeros(enc.shape, dtype=np.uint8)
    out[:HALFMOVE_CHANNEL] = (enc[:HALFMOVE_CHANNEL] > 0.5).astype(np.uint8)
    out[HALFMOVE_CHANNEL] = np.uint8(round(float(enc[HALFMOVE_CHANNEL, 0, 0]) * HALFMOVE_SCALE))
    out[HALFMOVE_CHANNEL + 1 :] = (enc[HALFMOVE_CHANNEL + 1 :] > 0.5).astype(np.uint8)
    return out


def build_shards(
    paths,
    out_dir,
    *,
    cap: int | None = None,
    seed: int = 235,
    lambda_h: float = 0.035,
    source_label: str = "human",
    quiet: bool = False,
) -> dict:
    """Encode prepared JSONL.gz rows into uint8 memmap-able shards.

    Returns the manifest dict. Idempotent only in the sense that it overwrites
    the named files; callers should build into a fresh directory.
    """
    if source_label not in SOURCE_CODES:
        raise ValueError(f"unknown source label {source_label!r}")
    source_code = SOURCE_CODES[source_label]
    paths = [str(p) for p in paths]
    out = Path(out_dir)
    building = Path(str(out) + ".building")
    if building.exists():
        shutil.rmtree(building)
    building.mkdir(parents=True, exist_ok=True)

    total = _count_lines(paths)
    if cap is not None and cap < total:
        rng = random.Random(seed)
        keep = set(rng.sample(range(total), cap))
        capacity = cap
    else:
        keep = None
        capacity = total

    states_path = building / "states.npy"
    states = np.lib.format.open_memmap(
        states_path, mode="w+", dtype=np.uint8,
        shape=(capacity, INPUT_CHANNELS, 8, 8),
    )
    moves = np.empty(capacity, dtype=np.int64)
    policy_indices = array("q")
    policy_probs = array("f")
    policy_row_ptr = array("q", [0])
    values = np.empty(capacity, dtype=np.float32)
    policy_weights = np.empty(capacity, dtype=np.float32)
    value_weights = np.empty(capacity, dtype=np.float32)
    sources = np.empty(capacity, dtype=np.int8)
    game_lengths = np.empty(capacity, dtype=np.int32)
    legal_indices = array("q")
    legal_row_ptr = array("q", [0])

    n = 0
    seen = 0
    illegal = 0
    for path in paths:
        with gzip.open(path, "rt") as f:
            for line in f:
                if keep is not None and seen not in keep:
                    seen += 1
                    continue
                seen += 1
                row = json.loads(line)
                board = chess.variant.AntichessBoard(row["fen"])
                try:
                    move = board.parse_uci(row["move_uci"])
                except ValueError:
                    illegal += 1
                    continue
                if move not in board.legal_moves:
                    illegal += 1
                    continue
                states[n] = _quantize_state(board)
                # Optional multi-move policy target (VALUE_V4W oracle rows):
                # uniform over the listed proven-winning moves. Human rows
                # omit the field and keep the historical one-hot played move.
                targets = row.get("policy_targets_uci")
                encoded = []
                if targets:
                    for target_uci in targets:
                        try:
                            target_move = board.parse_uci(str(target_uci))
                        except ValueError:
                            continue
                        if target_move in board.legal_moves:
                            encoded.append(encode_action(target_move, board))
                if not encoded:
                    encoded = [encode_action(move, board)]
                moves[n] = encoded[0]
                prob = 1.0 / len(encoded)
                policy_indices.extend(int(a) for a in encoded)
                policy_probs.extend(float(prob) for _ in encoded)
                policy_row_ptr.append(len(policy_indices))
                values[n] = float(row["wdl_stm"])
                policy_weights[n] = (
                    float(row["rating_factor"])
                    * float(row["length_factor"])
                    * float(row["speed_factor"])
                )
                value_weights[n] = float(row["outcome_reliability"]) * float(lambda_h)
                sources[n] = source_code
                game_lengths[n] = int(row.get("game_length_plies") or 1)
                legal = legal_action_indices(board)
                legal_indices.extend(int(a) for a in legal)
                legal_row_ptr.append(len(legal_indices))
                n += 1
    states.flush()
    all_zero = _all_zero_rows(states, n)
    del states

    # The memmap keeps its pre-allocated capacity in the .npy header; the
    # manifest row count is authoritative and every consumer slices [:rows].
    legal_idx = np.frombuffer(legal_indices, dtype=np.int64)
    legal_ptr = np.frombuffer(legal_row_ptr, dtype=np.int64)
    np.save(building / "legal_indices.npy", legal_idx)
    np.save(building / "legal_row_ptr.npy", legal_ptr)
    np.save(building / "moves.npy", moves[:n])
    np.save(building / "policy_indices.npy",
            np.frombuffer(policy_indices, dtype=np.int64))
    np.save(building / "policy_probs.npy",
            np.frombuffer(policy_probs, dtype=np.float32))
    np.save(building / "policy_row_ptr.npy",
            np.frombuffer(policy_row_ptr, dtype=np.int64))
    np.save(building / "values.npy", values[:n])
    np.save(building / "policy_weights.npy", policy_weights[:n])
    np.save(building / "value_weights.npy", value_weights[:n])
    np.save(building / "sources.npy", sources[:n])
    np.save(building / "game_lengths.npy", game_lengths[:n])

    manifest = {
        "version": 1,
        "rows": int(n),
        "capacity": int(capacity),
        "seen": int(seen),
        "illegal": int(illegal),
        "states_bytes": int(states_path.stat().st_size),
        "states_dtype": "uint8",
        "halfmove_scale": HALFMOVE_SCALE,
        "inputs": paths,
        "input_sha256": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths
        },
    }
    (building / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    marker = _write_marker(building, manifest, all_zero, states_path)
    if out.exists():
        shutil.rmtree(out)
    building.rename(out)
    if not quiet:
        print(
            f"[human_shards] rows={n} seen={seen} illegal={illegal} "
            f"states={manifest['states_bytes'] / 1e9:.2f} GB "
            f"all_zero_rows={all_zero} "
            f"states_sha256={marker['states_sha256'][:12]}"
        )
    return manifest


def finalize_shard_dir(out_dir) -> dict:
    """Retrofit a ``_COMPLETE.json`` marker onto an existing pre-marker cache."""
    out = Path(out_dir)
    manifest = json.loads((out / "manifest.json").read_text())
    rows = int(manifest["rows"])
    states_path = out / "states.npy"
    states = np.load(states_path, mmap_mode="r")
    if states.shape[0] < rows:
        raise RuntimeError(
            f"{states_path} has {states.shape[0]} rows < manifest rows {rows}"
        )
    all_zero = _all_zero_rows(states, rows)
    del states
    marker = _write_marker(out, manifest, all_zero, states_path)
    print(
        f"[human_shards] finalized {out} rows={rows} all_zero_rows={all_zero} "
        f"states_sha256={marker['states_sha256'][:12]}"
    )
    return marker


def _shard_rows(out_dir, *, max_rows: int | None = None) -> tuple[Path, int]:
    """Validate a built shard dir and return ``(path, rows)``."""
    out = Path(out_dir)
    marker_path = out / "_COMPLETE.json"
    if not marker_path.exists():
        raise RuntimeError(
            f"shard dir {out} has no _COMPLETE.json marker; "
            "rebuild it or call finalize_shard_dir()"
        )
    manifest = json.loads((out / "manifest.json").read_text())
    marker = json.loads(marker_path.read_text())
    if int(marker["rows"]) != int(manifest["rows"]):
        raise RuntimeError(
            f"shard dir {out} marker/manifest row mismatch: "
            f"{marker['rows']} != {manifest['rows']}"
        )
    if int(marker.get("all_zero_rows", -1)) != 0:
        raise RuntimeError(
            f"shard dir {out} has {marker.get('all_zero_rows')} all-zero rows"
        )
    rows = int(manifest["rows"])
    if max_rows is not None:
        rows = min(rows, int(max_rows))
    return out, rows


def open_pool(
    out_dir,
    *,
    max_rows: int | None = None,
    memmap_arrays: bool = False,
) -> ColumnarData:
    """Open a built shard directory as a ColumnarData.

    ``states`` is always a read-only memmap. With ``memmap_arrays=True`` the
    legal CSR and per-row metadata are memmapped too, so constructing the
    object does not read them into RAM; ``BoardData`` then keeps the views.
    """
    out, rows = _shard_rows(out_dir, max_rows=max_rows)
    mode = "r" if memmap_arrays else None

    def _load(name):
        return np.load(out / f"{name}.npy", mmap_mode=mode)

    states = _load("states")[:rows]
    legal_row_ptr = _load("legal_row_ptr")[: rows + 1]
    legal_indices = _load("legal_indices")
    game_weights = None
    lengths_path = out / "game_lengths.npy"
    if lengths_path.exists():
        lengths = np.asarray(_load("game_lengths")[:rows])
        if lengths.size != rows:
            raise RuntimeError(
                f"game_lengths rows {lengths.size} != shard rows {rows} ({lengths_path})"
            )
        game_weights = game_value_weights(lengths)
    if (out / "policy_indices.npy").exists():
        policy_indices = np.asarray(_load("policy_indices"), dtype=np.int64)
        policy_probs = np.asarray(_load("policy_probs"), dtype=np.float32)
        policy_row_ptr_full = np.asarray(
            _load("policy_row_ptr"), dtype=np.int64
        )
        if (policy_row_ptr_full.size != _shard_rows(out)[1] + 1
                or int(policy_row_ptr_full[-1]) != policy_indices.size
                or int(policy_row_ptr_full[0]) != 0):
            raise RuntimeError(f"invalid policy CSR in {out}")
        policy_row_ptr = policy_row_ptr_full[: rows + 1]
    else:
        policy_indices = np.asarray(_load("moves")[:rows], dtype=np.int64)
        policy_probs = np.ones(rows, dtype=np.float32)
        policy_row_ptr = np.arange(rows + 1, dtype=np.int64)
    return ColumnarData(
        states=states,
        policy_indices=policy_indices,
        policy_probs=policy_probs,
        policy_row_ptr=policy_row_ptr,
        values=_load("values")[:rows],
        q_values=_load("values")[:rows],
        policy_weights=_load("policy_weights")[:rows],
        value_weights=_load("value_weights")[:rows],
        sources=_load("sources")[:rows],
        moves_left=np.full(rows, np.nan, dtype=np.float32),
        legal_indices=legal_indices[: legal_row_ptr[-1]],
        legal_row_ptr=legal_row_ptr,
        game_weights=game_weights,
    )


class HumanPoolDataset:
    """Multi-directory, memmap-only human pool for DataLoader workers.

    The object itself stores only shard paths and row counts, so spawning
    DataLoader workers pickles a few hundred bytes instead of the corpus.
    Each process opens the memmaps on first item access and keeps them for
    that process. ``open_pool(..., memmap_arrays=True)`` means the legal CSR
    and metadata stay file-backed too.
    """

    is_lazy_human_pool = True

    def __init__(
        self,
        shard_dirs,
        *,
        max_rows: int | None = None,
        top_mover_multiplier: float = 1.0,
        allow_eval_only: bool = False,
    ):
        if isinstance(shard_dirs, (str, os.PathLike)):
            shard_dirs = [shard_dirs]
        self._top_mover_multiplier = float(top_mover_multiplier)
        specs = []
        remaining = None if max_rows is None else int(max_rows)
        for shard_dir in shard_dirs:
            if remaining is not None and remaining <= 0:
                break
            out, rows = _shard_rows(shard_dir, max_rows=remaining)
            # Eval-only shards (API-gid set) carry a marker; the trainer must
            # never open them. Evaluation loaders pass allow_eval_only=True.
            if (out / "EVAL_ONLY.json").exists() and not allow_eval_only:
                raise RuntimeError(f"refusing eval-only shard dir in training pool: {out}")
            specs.append({"dir": str(out), "rows": rows})
            if remaining is not None:
                remaining -= rows
        if not specs:
            raise RuntimeError("HumanPoolDataset needs at least one shard dir")
        self._specs = tuple(specs)
        self._offsets = np.cumsum([0] + [s["rows"] for s in specs]).astype(np.int64)
        self._rows = int(self._offsets[-1])
        self._cache = None
        self._cache_pid = None

    def __len__(self):
        return self._rows

    @property
    def shard_dirs(self):
        return tuple(s["dir"] for s in self._specs)

    @property
    def shard_rows(self):
        return tuple(int(s["rows"]) for s in self._specs)

    def source_histogram(self) -> dict[int, int]:
        """Per-source row counts without building a Python string list."""
        counts: dict[int, int] = {}
        for spec in self._specs:
            codes = np.load(Path(spec["dir"]) / "sources.npy", mmap_mode="r")[: spec["rows"]]
            values, n = np.unique(np.asarray(codes), return_counts=True)
            for code, count in zip(values, n, strict=False):
                counts[int(code)] = counts.get(int(code), 0) + int(count)
        return counts

    def chunk_spans(self, chunk_rows: int = 512) -> list[tuple[int, int]]:
        """Contiguous chunks in global row space; never cross a dir boundary."""
        step = int(chunk_rows)
        if step <= 0:
            raise ValueError("chunk_rows must be positive")
        spans = []
        for spec, offset in zip(self._specs, self._offsets[:-1], strict=False):
            rows = int(spec["rows"])
            base = int(offset)
            for start in range(0, rows, step):
                spans.append((base + start, base + min(start + step, rows)))
        return spans

    def _ensure_cache(self):
        pid = os.getpid()
        if self._cache is not None and self._cache_pid == pid:
            return self._cache
        from torch.utils.data import ConcatDataset

        from beta_chess.data_loader import BoardData

        datasets = []
        for spec in self._specs:
            cd = open_pool(spec["dir"], max_rows=spec["rows"], memmap_arrays=True)
            mask_path = Path(spec["dir"]) / "top_mover_mask.u8"
            if mask_path.exists():
                mask = np.fromfile(mask_path, dtype=np.uint8)
                if mask.size != int(spec["rows"]):
                    raise RuntimeError(
                        f"top-mover mask rows {mask.size} != shard rows {spec['rows']} ({mask_path})"
                    )
                if self._top_mover_multiplier != 1.0:
                    scale = 1.0 + (self._top_mover_multiplier - 1.0) * mask.astype(np.float32)
                    cd.policy_weights = np.asarray(cd.policy_weights, dtype=np.float32) * scale
            datasets.append(BoardData.from_columns(cd))
        self._cache = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
        self._cache_pid = pid
        return self._cache

    def __getitem__(self, idx):
        return self._ensure_cache()[idx]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = None
        state["_cache_pid"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


def open_pool_dataset(shard_dirs, *, max_rows: int | None = None, top_mover_multiplier: float = 1.0,
                      allow_eval_only: bool = False) -> HumanPoolDataset:
    """Open one or more shard dirs as a memmap-only multi-directory dataset."""
    return HumanPoolDataset(
        shard_dirs,
        max_rows=max_rows,
        top_mover_multiplier=top_mover_multiplier,
        allow_eval_only=allow_eval_only,
    )
