import json
import statistics
import time

import chess.variant
import torch

import config
from beta_chess.model import ChessNet
from search import _mcts_params
from search.native_search import InferStats, NativeSearchHandle

FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def run(seed, params_source):
    if seed is not None:
        torch.manual_seed(seed)
    net = ChessNet().eval().cuda()
    params = dict(_mcts_params(config.load_config() if params_source == "config" else None))
    params["inference_batch_size"] = 16
    stats = InferStats(max_batch_size=16)
    handle = NativeSearchHandle(net, params, infer_stats=stats)
    board = chess.variant.AntichessBoard(FEN)
    for _ in range(2):
        handle.search(board, 64, False, "forced")
    walls = []
    for _ in range(7):
        t0 = time.perf_counter()
        handle.search(board, 64, False, "forced")
        walls.append((time.perf_counter() - t0) * 1000.0)
    t = handle.last_timings
    return {
        "median_ms": round(statistics.median(walls), 2),
        "walls": [round(w, 1) for w in walls],
        "nn_leaves": int(t.get("inference_count", -1)),
        "tt_hits": int(t.get("tt_hits", -1)),
        "stats": stats.summary(),
    }


out = {}
for seed in (0, 1, 2, None):
    out[f"seed{seed}"] = run(seed, "config")
out["none_params"] = run(0, "none")
print(json.dumps(out, indent=1))
