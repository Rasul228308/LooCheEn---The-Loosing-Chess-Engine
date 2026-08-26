"""Multi-format data importer (Phase 7).

Streams PGN / PGN.zst / NPZ / FEN inputs into the human-games NPZ shard
schema (states + move indices + outcomes), with game-level filters
(variant, rating, time control, termination) and position-level filters
(skip terminal positions). Multiprocesses across files (spawn).

Usage:
  python -m data_generation.importer --inputs games/ --format auto \\
      --out datasets/human_new --min-rating 1800 --shard-size 10000
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
from datetime import datetime

from data_generation.readers import (
    GameFilters,
    detect_format,
    iter_fen,
    iter_rows,
)
from data_generation.writer import ShardWriter

WORKER_CHUNK_ROWS = 5000
FEN_WARNING = (
    "[importer] WARNING: FEN/EPD import has NO outcome or move targets "
    "(value=0.0, move=first legal action) — NOT suitable for supervised training"
)


def collect_inputs(inputs, fmt):
    files = []
    for entry in inputs:
        if os.path.isdir(entry):
            for root, _, names in os.walk(entry):
                for name in names:
                    path = os.path.join(root, name)
                    detected = detect_format(path)
                    if fmt == "auto":
                        if detected is not None:
                            files.append((path, detected))
                    elif detected == fmt or name.endswith(f".{fmt}") or name.endswith(fmt):
                        files.append((path, fmt))
        elif os.path.isfile(entry):
            detected = detect_format(entry)
            if fmt == "auto":
                if detected is None:
                    raise SystemExit(f"cannot detect format of {entry}; use --format")
                files.append((entry, detected))
            else:
                files.append((entry, fmt))
        else:
            raise SystemExit(f"input not found: {entry}")
    files.sort()
    return files


def _worker_file(job):
    path, fmt, source, filters, max_plies = job
    chunks = []
    chunk = []
    if fmt == "fen":
        for row in iter_fen(path, source=source):
            chunk.append(row)
            if len(chunk) >= WORKER_CHUNK_ROWS:
                chunks.append(chunk)
                chunk = []
    else:
        for rows in iter_rows(path, fmt, source=source, filters=filters, max_plies=max_plies):
            if isinstance(rows, dict):
                chunk.append(rows)
            else:
                chunk.extend(rows)
            if len(chunk) >= WORKER_CHUNK_ROWS:
                chunks.append(chunk)
                chunk = []
    if chunk:
        chunks.append(chunk)
    return path, chunks


def run_import(inputs, out, fmt="auto", shard_size=10000, workers=1, source=None, filters=None, max_plies=None):
    """Import files/dirs into the shard schema; returns (row_count, per_file)."""
    filters = filters or GameFilters()
    files = collect_inputs(inputs, fmt)
    if not files:
        raise SystemExit("no importable files found")

    fmt_used = files[0][1]
    if source is None:
        source = {"pgn": "lichess", "pgnz": "lichess", "fen": "fen"}.get(fmt_used, "human")
    if fmt_used == "fen":
        print(FEN_WARNING)

    jobs = [(path, f, source, filters, max_plies) for path, f in files]
    per_file = {}
    total = 0
    writer = ShardWriter(out, shard_size=shard_size, source=source)

    def _ingest(path, chunks):
        nonlocal total
        n = 0
        for chunk in chunks:
            writer.add_rows(chunk)
            n += len(chunk)
        per_file[path] = n
        total += n

    if workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for path, chunks in pool.imap_unordered(_worker_file, jobs):
                _ingest(path, chunks)
    else:
        for job in jobs:
            path, chunks = _worker_file(job)
            _ingest(path, chunks)

    writer.close()

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": [str(i) for i in inputs],
        "format": fmt_used,
        "out": out,
        "shard_size": shard_size,
        "source": source,
        "filters": {
            "min_rating": filters.min_rating,
            "time_control": filters.time_control,
            "termination": filters.termination,
            "skip_terminal_positions": filters.skip_terminal,
        },
        "total_rows": total,
        "per_file": per_file,
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[importer] {total} rows from {len(files)} files -> {out}")
    return total, per_file


def main():
    parser = argparse.ArgumentParser(description="Import PGN/PGN.zst/NPZ/FEN data into training shards.")
    parser.add_argument("--inputs", nargs="+", required=True, help="files or directories")
    parser.add_argument("--format", choices=["auto", "pgn", "pgnz", "npz", "fen"], default="auto")
    parser.add_argument("--out", required=True, help="output dir for shards")
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1, help="spawn workers across files")
    parser.add_argument("--source", default=None, help="source tag override")
    parser.add_argument("--min-rating", type=int, default=None, help="keep games where both Elos >= rating")
    parser.add_argument("--time-control", default=None, help="exact TimeControl header, e.g. '600+0'")
    parser.add_argument("--termination", default=None, help="exact Termination header, e.g. 'Normal'")
    parser.add_argument("--keep-terminal-positions", action="store_true", help="keep already-terminal positions")
    parser.add_argument("--max-plies", type=int, default=None, help="cap rows per game")
    args = parser.parse_args()

    filters = GameFilters(
        min_rating=args.min_rating,
        time_control=args.time_control,
        termination=args.termination,
        skip_terminal=not args.keep_terminal_positions,
    )
    run_import(
        args.inputs,
        args.out,
        fmt=args.format,
        shard_size=args.shard_size,
        workers=args.workers,
        source=args.source,
        filters=filters,
        max_plies=args.max_plies,
    )


if __name__ == "__main__":
    sys.exit(main())
