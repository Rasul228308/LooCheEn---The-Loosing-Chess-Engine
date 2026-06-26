import json
import os
import random

import chess
import chess.variant
import numpy as np

import encoding

BOOK_START_ENABLED = False
BOOK_START_PROBABILITY = 0.25
BOOK_START_DECAY = 0.9
BOOK_START_MAX_PLIES = 8
BOOK_START_DATA_DIR = "datasets/book_starts"

_settings_loaded = False
_cached_positions = None


def load_settings_book_starts():
    global BOOK_START_ENABLED, BOOK_START_PROBABILITY, BOOK_START_DECAY
    global BOOK_START_MAX_PLIES, BOOK_START_DATA_DIR, _settings_loaded

    if _settings_loaded:
        return
    _settings_loaded = True

    try:
        with open("settings.json") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return

    book_settings = data.get("book_starts", {})
    BOOK_START_ENABLED = bool(book_settings.get("enabled", BOOK_START_ENABLED))
    BOOK_START_PROBABILITY = float(
        book_settings.get("start_probability", BOOK_START_PROBABILITY)
    )
    BOOK_START_DECAY = float(book_settings.get("decay_per_iteration", BOOK_START_DECAY))
    BOOK_START_MAX_PLIES = int(book_settings.get("max_plies", BOOK_START_MAX_PLIES))
    BOOK_START_DATA_DIR = str(
        book_settings.get("data_dir", BOOK_START_DATA_DIR)
    )

    print("Loaded book-start settings")
    print(f"BOOK_START_ENABLED: {BOOK_START_ENABLED}")
    print(f"BOOK_START_PROBABILITY: {BOOK_START_PROBABILITY}")
    print(f"BOOK_START_DECAY: {BOOK_START_DECAY}")
    print(f"BOOK_START_MAX_PLIES: {BOOK_START_MAX_PLIES}")
    print(f"BOOK_START_DATA_DIR: {BOOK_START_DATA_DIR}")


def book_start_probability_for_iteration(iteration):
    if not BOOK_START_ENABLED:
        return 0.0
    return BOOK_START_PROBABILITY * (BOOK_START_DECAY ** max(0, iteration))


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

    _cached_positions = []
    shard_paths = _iter_shard_files(BOOK_START_DATA_DIR)
    if not shard_paths:
        print(f"No book-start shards found in {BOOK_START_DATA_DIR}")
        return _cached_positions

    print(f"Loading book-start positions from {len(shard_paths)} shards in {BOOK_START_DATA_DIR}")
    for path in shard_paths:
        try:
            with np.load(path, allow_pickle=False) as shard:
                if "states" in shard:
                    states = shard["states"]
                    _cached_positions.extend(
                        states[idx].astype(np.float32) for idx in range(len(states))
                    )
        except Exception as exc:
            print(f"Error loading book-start shard {path}: {exc}")

    print(f"Loaded {len(_cached_positions)} book-start positions")
    return _cached_positions


def sample_book_board(iteration):
    if not BOOK_START_ENABLED:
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
