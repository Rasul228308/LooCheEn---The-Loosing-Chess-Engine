"""Search package — MCTS public API, native Rust backend facade, and shared
self-play support helpers.

The legacy pure-Python MCTS implementation (``search/mcts_legacy``) has been
retired; the native Rust search (``search/native_search``, backed by
``betachess_native``) is the only search backend. Shared backend-agnostic
helpers live in ``search.common``. Import failures of the native extension
raise an actionable error (never a silent Python fallback).
"""

from search.mcts import *  # noqa: F403
from search.common import *  # noqa: F403
from search.mcts import (
    MCTS_self_play,
    UCT_search,
    get_policy,
    update_root_node,
)
from search.common import _mcts_params
from search.native_search import native_available, require_native_backend, resolve_backend
