"""Search package — MCTS dispatcher, native Rust backend facade, legacy
pure-Python backend, and transposition table.

Aggregates the legacy module's public names (``mcts_legacy`` has no
``__all__``) so ``from search import <symbol>`` and the old ``MCTS.<symbol>``
usage both keep working. The dispatcher functions are rebound after the
legacy star-import so they shadow the legacy implementations, matching the
old module's define-after-star behavior.
"""
from search.mcts import *  # noqa: F403
from search.mcts_legacy import *  # noqa: F403
from search.mcts import (
    MCTS_self_play,
    UCT_search,
    get_policy,
    update_root_node,
)
from search.mcts_legacy import (
    _best_visited_move,
    _evaluate_leaf_batch,
    _mcts_params,
)
from search.native_search import resolve_backend
