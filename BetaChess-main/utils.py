"""
Shared utilities used across multiple BetaChess modules.

Centralizes functions and constants that were previously duplicated in up to
5 different files, reducing the risk of inconsistent behavior.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths — single source of truth (replaces hardcoded strings)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent
SETTINGS_PATH = PROJECT_ROOT / "settings.json"
MODEL_DATA_DIR = PROJECT_ROOT / "model_data"
DATASETS_DIR = PROJECT_ROOT / "datasets"
ENGINE_PATH = PROJECT_ROOT / "engines" / "fairy-stockfish.exe"
EVAL_PGNS_DIR = PROJECT_ROOT / "eval_pgns"


# ---------------------------------------------------------------------------
# Shared functions
# ---------------------------------------------------------------------------


def white_result_value(result_str: str, white: bool) -> float:
    """Convert a python-chess result string to a value from White's perspective.

    Args:
        result_str: One of "1-0", "0-1", "1/2-1/2", or "*".
        white: Whether the player whose perspective we want is White.

    Returns:
        +1 for White win, -1 for Black win, 0 for draw, 0 for unknown.
        The sign is flipped if white=False.

    Previously duplicated identically in:
      - MCTS.py:257  (white_result_value)
      - human_import.py:25  (white_result_value)
      - generate_stockfish_data.py:44  (white_result_value)
    """
    mapping = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}
    base = mapping.get(result_str, 0.0)
    return base if white else -base


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return PROJECT_ROOT
