import json
import statistics
import time

import chess
import chess.variant
import torch

from beta_chess.model import ChessNet
from search import _mcts_params
from search.native_search import NativeSearchHandle

POSITIONS = {
    "forced": ("8/8/8/8/8/4r3/3P4/4k3 w - - 0 1", False),
    "few": ("4k3/8/8/8/8/8/8/4K3 b - - 0 1", False),
    "many": ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", False),
}
READS = 64
WARMUP = 2
REPEATS = 7


def run(threads, batch, cudnn_benchmark):
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.manual_seed(0)
    net = ChessNet().eval().cuda()
    params = dict(_mcts_params(None))
    params["inference_batch_size"] = batch
    out = {}
    for name, (fen, fast) in POSITIONS.items():
        p = dict(params)
        p["forced_root_fast_path"] = fast
        board = chess.variant.AntichessBoard(fen)
        handle = NativeSearchHandle(net, p)
        for _ in range(WARMUP):
            handle.search(board, READS, False, "forced")
        walls = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            handle.search(board, READS, False, "forced")
            walls.append((time.perf_counter() - t0) * 1000.0)
        t = handle.last_timings
        out[name] = {
            "median_ms": round(statistics.median(walls), 2),
            "min_ms": round(min(walls), 2),
            "max_ms": round(max(walls), 2),
            "nn_leaves": int(t.get("inference_count", -1)),
            "tt_hits": int(t.get("tt_hits", -1)),
        }
    return out


def main():
    results = {}
    for cudnn in (False, True):
        for threads in (4, 1):
            for batch in (16, 64):
                key = f"cudnn{int(cudnn)}_threads{threads}_batch{batch}"
                results[key] = run(threads, batch, cudnn)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
