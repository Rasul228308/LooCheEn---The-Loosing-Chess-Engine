"""Benchmark: forced-root fast path + native search counters.

Runs isolated searches over curated Antichess roots in two modes:

- ``warm``: one handle per arm, 2 warmup searches, then REPEATS timed
  re-searches of the same retained root (TT/subtree hits) -> median.
- ``cold``: a FRESH handle (fresh tree+TT) per repeat, no warmup -> every
  row is one complete search from scratch, including its own NN work.

Only the ``cold`` mode is an end-to-end single-search cost; the ``warm``
mode only measures structural/TT-hit behavior. Rows with ``nn_evals=0``
are cached re-searches (child TT q-hits) and MUST NOT be read as
end-to-end inference speed.

The net is an untrained ChessNet (random weights): counters are
structural properties of the search loop, not of policy quality.
Prints one CSV row per repeat to stdout.

Timer boundaries: ``wall_ms`` wraps exactly one ``handle.search()`` call
(python->pyo3 FEN/move-stack parsing, native ``run()``, policy/visit array
conversions, ``root_stats()``). Excluded from every row: net/training
initialization, ``NetHandle``/handle construction (timed separately in
``init_ms``), the two warmup searches, profiler accumulation, process
start/import cost.

Counter definitions (all reported by the native run, never fabricated):
- ``simulations``: select_leaf calls performed this run (budget clamp
  makes this 1 under the fast path).
- ``nn_evals``: ``inference_count`` = number of network_inference BATCH
  calls (a batch can evaluate many leaves; 0 means the run evaluated
  every reachable leaf entirely from q-cache/TT hits).
- ``tt_hits``: TT q-probe hits this run. ``tt_policy_hits``: q hits whose
  entry also carried priors (sparse policy reuse). Counters reset per
  run; TT contents persist across searches in a game (Phase 6 design).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess.variant  # noqa: E402

import config  # noqa: E402
from beta_chess.model import ChessNet  # noqa: E402
from search import native_search  # noqa: E402
from search.common import _mcts_params  # noqa: E402

POSITIONS = {
    "forced": "8/8/8/8/8/4r3/3P4/4k3 w - - 0 1",
    "few": "4k3/8/8/8/8/8/8/4K3 b - - 0 1",
    "many": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
}
READ_BUDGETS = (64, 200)
REPEATS = 12
WARMUP = 2


def run_arm(net, base_params, name, fen, legal, reads, fast, mode):
    p = dict(base_params)
    p["forced_root_fast_path"] = fast
    board = chess.variant.AntichessBoard(fen)
    if mode == "warm":
        handle = native_search.NativeSearchHandle(net, p)
        for _ in range(WARMUP):
            handle.search(board, reads, False, "forced")
    for rep in range(REPEATS):
        t0 = time.perf_counter()
        if mode == "cold":
            handle = native_search.NativeSearchHandle(net, p)
        init_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        best = handle.search(board, reads, False, "forced")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        t = handle.last_timings
        print(
            f"{name},{legal},{reads},{int(fast)},{mode},{init_ms:.3f},{rep},"
            f"{wall_ms:.2f},{handle.last_simulations},"
            f"{t.get('inference_count', -1)},{t.get('tt_hits', -1)},"
            f"{t.get('tt_policy_hits', -1)},{handle.last_status},{best}"
        )


def main():
    net = ChessNet()
    net.eval()
    params = _mcts_params(config.load_config())
    params["inference_batch_size"] = 16

    print(
        "position,legal_moves,reads,fast_path,mode,init_ms,repeat,wall_ms,"
        "simulations,nn_evals,tt_hits,tt_policy_hits,status,best_action"
    )
    for name, fen in POSITIONS.items():
        legal = chess.variant.AntichessBoard(fen).legal_moves.count()
        fast_matrix = (False, True) if legal == 1 else (False,)
        for reads in READ_BUDGETS:
            for fast in fast_matrix:
                for mode in ("warm", "cold"):
                    run_arm(net, params, name, fen, legal, reads, fast, mode)


if __name__ == "__main__":
    main()
