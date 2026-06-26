#!/usr/bin/env python

import argparse
import gzip
import io
import os
from contextlib import contextmanager

import chess
import chess.pgn
import chess.variant
import numpy as np

import encoding


def parse_fen_file(path, max_plies):
    positions = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            fen = line.strip()
            if not fen or fen.startswith("#"):
                continue
            try:
                board = chess.variant.AntichessBoard(fen)
            except ValueError:
                print(f"Skipping invalid FEN: {fen}")
                continue
            positions.append(encoding.encode_board(board))
    return positions


@contextmanager
def _open_pgn_text(path):
    if path.endswith(".zst"):
        import zstandard as zstd
        with open(path, "rb") as raw:
            reader = zstd.ZstdDecompressor().stream_reader(raw)
            with io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as text:
                yield text
        return
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as text:
            yield text
        return
    with open(path, "r", encoding="utf-8", errors="replace") as text:
        yield text


def parse_pgn_file(path, max_plies):
    positions = []
    with _open_pgn_text(path) as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            board = chess.variant.AntichessBoard()
            for ply, move in enumerate(game.mainline_moves()):
                if move not in board.legal_moves:
                    break
                board.push(move)
                if ply < max_plies:
                    positions.append(encoding.encode_board(board))
    return positions


def write_npz_shard(positions, output_dir, shard_index):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"book_start_shard_{shard_index:06d}.npz")
    states = np.asarray(positions, dtype=np.float32)
    np.savez_compressed(path, states=states)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert FEN lists or PGN games into book-start NPZ shards."
    )
    parser.add_argument("input", nargs="+", help="Input .fen, .pgn, .pgn.gz, or .pgn.zst files.")
    parser.add_argument("--output-dir", default="datasets/book_starts")
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--max-plies", type=int, default=8)
    args = parser.parse_args(argv)

    positions = []
    for path in args.input:
        if path.lower().endswith((".pgn", ".pgn.gz", ".pgn.zst")):
            new_positions = parse_pgn_file(path, args.max_plies)
            print(f"Extracted {len(new_positions)} positions from {path}")
            positions.extend(new_positions)
        else:
            new_positions = parse_fen_file(path, args.max_plies)
            print(f"Loaded {len(new_positions)} FENs from {path}")
            positions.extend(new_positions)

    print(f"Total positions: {len(positions)}")
    shard_index = 0
    while positions:
        chunk = positions[:args.shard_size]
        positions = positions[args.shard_size:]
        written = write_npz_shard(chunk, args.output_dir, shard_index)
        print(f"Wrote {len(chunk)} positions to {written}")
        shard_index += 1

    print(f"Done. {shard_index} shards written to {args.output_dir}")


if __name__ == "__main__":
    main()
