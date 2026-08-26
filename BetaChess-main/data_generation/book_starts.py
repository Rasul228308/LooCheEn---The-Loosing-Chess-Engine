#!/usr/bin/env python

"""Book-start position sampling with decaying probability per iteration.

Config is read from the global Config cache (config.load_config()) at each
call site, so phase overrides and CLI flags are always respected.
"""

import os
import random

import chess
import chess.variant
import numpy as np

import encoding

_cached_positions = None


def _get_book_starts_cfg():
    from config import load_config

    return load_config().book_starts


def book_start_probability_for_iteration(iteration):
    bs = _get_book_starts_cfg()
    if not bs.enabled:
        return 0.0
    return bs.start_probability * (bs.decay_per_iteration ** max(0, iteration))


def _iter_shard_files(folder):
    if not folder or not os.path.isdir(folder):
        return []
    files = []
    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            if filename.lower().endswith(".npz"):
                files.append(os.path.join(root, filename))
    return sorted(files)


def load_book_positions():
    global _cached_positions
    if _cached_positions is not None:
        return _cached_positions

    data_dir = _get_book_starts_cfg().data_dir
    _cached_positions = []
    shard_paths = _iter_shard_files(data_dir)
    if not shard_paths:
        print(f"No book-start shards found in {data_dir}")
        return _cached_positions

    print(f"Loading book-start positions from {len(shard_paths)} shards in {data_dir}")
    for path in shard_paths:
        try:
            with np.load(path, allow_pickle=False) as shard:
                if "states" in shard:
                    states = shard["states"]
                    _cached_positions.extend(states[idx].astype(np.float32) for idx in range(len(states)))
        except Exception as exc:
            print(f"Error loading book-start shard {path}: {exc}")

    print(f"Loaded {len(_cached_positions)} book-start positions")
    return _cached_positions


def sample_book_board(iteration):
    bs = _get_book_starts_cfg()
    if not bs.enabled:
        return chess.variant.AntichessBoard(), False

    prob = book_start_probability_for_iteration(iteration)
    if random.random() >= prob:
        return chess.variant.AntichessBoard(), False

    positions = load_book_positions()
    if not positions:
        return chess.variant.AntichessBoard(), False

    encoded = random.choice(positions)
    board = encoding.decode_board(encoded)
    return board, True
