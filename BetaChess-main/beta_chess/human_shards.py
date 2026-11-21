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
import random
import shutil
import time
from array import array
from pathlib import Path

import chess
import chess.variant
import numpy as np

from beta_chess.data_loader import SOURCE_CODES, ColumnarData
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
    quiet: bool = False,
) -> dict:
    """Encode prepared JSONL.gz rows into uint8 memmap-able shards.

    Returns the manifest dict. Idempotent only in the sense that it overwrites
    the named files; callers should build into a fresh directory.
    """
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
    values = np.empty(capacity, dtype=np.float32)
    policy_weights = np.empty(capacity, dtype=np.float32)
    value_weights = np.empty(capacity, dtype=np.float32)
    sources = np.empty(capacity, dtype=np.int8)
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
                moves[n] = encode_action(move, board)
                values[n] = float(row["wdl_stm"])
                policy_weights[n] = (
                    float(row["rating_factor"])
                    * float(row["length_factor"])
                    * float(row["speed_factor"])
                )
                value_weights[n] = float(row["outcome_reliability"]) * float(lambda_h)
                sources[n] = SOURCE_HUMAN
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
    np.save(building / "values.npy", values[:n])
    np.save(building / "policy_weights.npy", policy_weights[:n])
    np.save(building / "value_weights.npy", value_weights[:n])
    np.save(building / "sources.npy", sources[:n])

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


def open_pool(out_dir, *, max_rows: int | None = None) -> ColumnarData:
    """Open a built shard directory as a memmap-backed ColumnarData."""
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
    rows = manifest["rows"] if max_rows is None else min(manifest["rows"], max_rows)
    states = np.load(out / "states.npy", mmap_mode="r")
    states = states[:rows]
    legal_indices = np.load(out / "legal_indices.npy")
    legal_row_ptr = np.load(out / "legal_row_ptr.npy")[: rows + 1]
    return ColumnarData(
        states=states,
        policy_indices=np.load(out / "moves.npy")[:rows].astype(np.int64),
        policy_probs=np.ones(rows, dtype=np.float32),
        policy_row_ptr=np.arange(rows + 1, dtype=np.int64),
        values=np.load(out / "values.npy")[:rows],
        q_values=np.load(out / "values.npy")[:rows],
        policy_weights=np.load(out / "policy_weights.npy")[:rows],
        value_weights=np.load(out / "value_weights.npy")[:rows],
        sources=np.load(out / "sources.npy")[:rows],
        moves_left=np.full(rows, np.nan, dtype=np.float32),
        legal_indices=legal_indices[: legal_row_ptr[-1]],
        legal_row_ptr=legal_row_ptr,
    )
