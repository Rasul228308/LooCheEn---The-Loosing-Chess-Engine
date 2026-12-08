"""Per-game value weighting for the VALUE_PILOT_SFV runs.

Row weight is ``1 / sqrt(game_length_plies)``.  The trainer normalises the
weights of every batch to mean 1 before multiplying the baked (reliability *
lambda_h) value weight, so the mean value-loss scale is unchanged.
"""
from __future__ import annotations

import numpy as np


def game_value_weights(game_lengths) -> np.ndarray:
    """Return finite ``1/sqrt(len)`` weights for a 1-D game-length array."""
    lengths = np.asarray(game_lengths, dtype=np.float64)
    if lengths.ndim != 1:
        raise ValueError(f"game_lengths must be 1-D, got shape {lengths.shape}")
    if lengths.size == 0:
        return np.ones(0, dtype=np.float32)
    if not np.all(np.isfinite(lengths)):
        raise ValueError("game_lengths contains non-finite values")
    if np.any(lengths < 1.0):
        raise ValueError("game_lengths must be >= 1")
    return (1.0 / np.sqrt(lengths)).astype(np.float32)


def normalize_batch_weights(weights) -> np.ndarray:
    """Scale a 1-D weight batch to mean 1 (within float32 round-off)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"weights must be 1-D, got shape {w.shape}")
    if w.size == 0:
        return np.ones(0, dtype=np.float32)
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain non-finite values")
    mean = float(w.mean())
    if not np.isfinite(mean) or mean <= 0.0:
        raise ValueError(f"weights must have a positive finite mean, got {mean}")
    return (w / mean).astype(np.float32)
