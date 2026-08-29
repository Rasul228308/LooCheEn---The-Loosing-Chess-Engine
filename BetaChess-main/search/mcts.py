#!/usr/bin/env python
"""MCTS public API — dispatches to the native Rust backend
(``betachess_native`` via ``search/native_search``) or the legacy pure-Python
implementation (``search/mcts_legacy``).

The legacy implementation lives in ``search/mcts_legacy`` and is re-exported
here, so existing callers and tests keep working unchanged. Backend selection:
env ``BETACHESS_MCTS_BACKEND`` -> ``settings.json`` ``mcts.backend`` -> legacy.
"""

import json
import os
import time

import chess
import chess.variant
import torch

import encoding
from data_generation import book_starts
from search import native_search

# Re-export the legacy public API (tests + callers reference these on MCTS).
from search.mcts_legacy import *  # noqa: F401,F403
from search.mcts_legacy import (  # noqa: F401
    UNKNOWN_TERMINAL_VALUE,
    DummyNode,
    MCTSProfiler,
    UCTNode,
    _best_visited_move,
    _evaluate_leaf_batch,
    _mcts_params,
    network_value_to_q,
    save_as_npz,
    select_action_by_temperature,
    should_add_root_noise,
    terminal_value,
    white_result_value,
)


def _backend():
    return native_search.resolve_backend()


def UCT_search(
    game_state,
    num_reads,
    net,
    root=None,
    add_root_noise=None,
    search_mode=None,
    profiler=None,
    tt=None,
    cfg=None,
    params=None,
    infer_stats=None,
):
    """Dispatch to the native or legacy search backend."""
    if _backend() == "native":
        return native_search.uct_search(
            game_state,
            num_reads,
            net,
            root=root,
            add_root_noise=add_root_noise,
            search_mode=search_mode,
            profiler=profiler,
            params=params,
            infer_stats=infer_stats,
        )
    import search.mcts_legacy as _legacy

    return _legacy.UCT_search(
        game_state,
        num_reads,
        net,
        root=root,
        add_root_noise=add_root_noise,
        search_mode=search_mode,
        profiler=profiler,
        tt=tt,
        cfg=cfg,
        params=params,
    )


def get_policy(root):
    if isinstance(root, native_search.NativeSearchHandle):
        return root.policy
    import search.mcts_legacy as _legacy

    return _legacy.get_policy(root)


def update_root_node(root, selected_move, next_game_state, params=None):
    if isinstance(root, native_search.NativeSearchHandle):
        return native_search.update_root_node(root, selected_move, next_game_state, params)
    import search.mcts_legacy as _legacy

    return _legacy.update_root_node(root, selected_move, next_game_state, params)


def MCTS_self_play(chessnet, cpu, iteration, output_dir=None, num_games=None, resume_from=0, cfg=None, num_reads=None):
    """Self-play game generation. Search internals dispatch to the native or
    legacy backend; the game orchestration, temperature sampling, and NPZ
    saving are shared and backend-agnostic."""
    params = _mcts_params(cfg)
    torch_threads = int(params.get("threads_per_worker", 2))
    torch.set_num_threads(max(1, torch_threads))

    white_wins = 0
    black_wins = 0
    draws = 0
    all_games = []
    total_moves = 0

    # Per-call Dirichlet decay: each worker computes its own decayed alpha from
    # the base config value (no cross-call global mutation).
    params = dict(params)
    if num_reads is not None:
        params["num_reads"] = int(num_reads)
    params["dirichlet_alpha"] = params["dirichlet_alpha"] * (params["dirichlet_alpha_decay"] ** max(0, iteration))
    sp_value_weight = min(
        params["sp_value_max"], params["sp_value_initial"] + params["sp_value_ramp"] * max(0, iteration)
    )

    n_games = num_games if num_games is not None else params["num_games"]
    folder = output_dir if output_dir is not None else f"./datasets/iter{iteration}/"
    os.makedirs(folder, exist_ok=True)
    ckpt_path = os.path.join(folder, f"_mcts_worker_{cpu}_iter{iteration}_ckpt.json")

    # Per-worker observability (T2): one MCTSProfiler + one InferStats per
    # worker, aggregated in memory and flushed ONCE at worker completion —
    # never per-call disk I/O in the search hot loop.
    profiler = MCTSProfiler()
    infer_stats = native_search.InferStats(max_batch_size=params.get("inference_batch_size"))
    _worker_t0 = time.time()
    positions_generated = 0
    shard_write_s = 0.0

    for game_idx in range(n_games):
        if game_idx < resume_from:
            continue
        current_board, used_book = book_starts.sample_book_board(iteration)
        if used_book:
            print(f"Book start: game {game_idx} from {current_board.fen()}")
        dataset = []
        root = None
        game_moves = 0

        while terminal_value(current_board) is None and current_board.fullmove_number <= params["game_move_limit"]:
            board_state = encoding.encode_board(current_board)
            side_to_move = current_board.turn
            _, root = UCT_search(
                current_board,
                params["num_reads"],
                chessnet,
                root,
                search_mode="selfplay",
                params=params,
                profiler=profiler,
                infer_stats=infer_stats,
            )
            policy = get_policy(root)
            root_q = float(root.total_value) / max(1.0, float(root.number_visits))
            selected_move = select_action_by_temperature(current_board, policy, search_mode="selfplay", params=params)
            decoded_move = encoding.decode_action(selected_move, current_board)
            positions_generated += 1

            current_ply = current_board.fullmove_number
            dataset.append([board_state, policy, side_to_move, root_q, current_ply])
            current_board.push(decoded_move)
            root = update_root_node(root, selected_move, current_board, params=params)

            total_moves += 1
            game_moves += 1
            if total_moves % 100 == 1:
                print(
                    f"[CPU {cpu}] Game {game_idx + 1}/{n_games} | "
                    f"Move {current_board.fullmove_number} | "
                    f"W:{white_wins} D:{draws} B:{black_wins} | "
                    f"Played: {decoded_move.uci()}"
                )

        white_value = white_result_value(current_board)
        if white_value > 0:
            white_wins += 1
        elif white_value < 0:
            black_wins += 1
        else:
            draws += 1

        print(
            f"[CPU {cpu}] Game {game_idx + 1}/{n_games} done: "
            f"{game_moves} moves | "
            f"W:{white_wins} D:{draws} B:{black_wins}"
        )

        total_plies = current_board.fullmove_number
        dataset_with_values = []
        for state, policy, side_to_move, root_q, current_ply in dataset:
            z_value = white_value if side_to_move == chess.WHITE else -white_value
            q_value = root_q if side_to_move == chess.WHITE else -root_q
            moves_left = max(0.0, float(total_plies - current_ply)) / max(1.0, float(params["game_move_limit"]))
            dataset_with_values.append(
                {
                    "state": state,
                    "policy": policy,
                    "value": z_value,
                    "q_value": q_value,
                    "source": "selfplay",
                    "policy_weight": 1.0,
                    "value_weight": sp_value_weight,
                    "moves_left": moves_left,
                }
            )

        all_games.append(dataset_with_values)

        if (game_idx + 1) % 100 == 0 and (game_idx + 1) > resume_from:
            _t_shard = time.perf_counter()
            partial_path = save_as_npz(
                all_games, cpu, iteration, output_dir=output_dir, suffix=f"_partial_{game_idx + 1}"
            )
            shard_write_s += time.perf_counter() - _t_shard
            print(f"[CPU {cpu}] Checkpoint saved: {len(all_games)} games to {partial_path}")
            ckpt_data = {
                "game_idx": game_idx + 1,
                "white_wins": white_wins,
                "black_wins": black_wins,
                "draws": draws,
                "total_moves": total_moves,
            }
            with open(ckpt_path, "w") as cf:
                json.dump(ckpt_data, cf)
            all_games = []

    if all_games:
        _t_shard = time.perf_counter()
        path = save_as_npz(all_games, cpu, iteration, output_dir=output_dir)
        shard_write_s += time.perf_counter() - _t_shard
        print(f"Saved {len(all_games)} games to {path}")

    sentinel_path = os.path.join(folder, f"_mcts_worker_{cpu}_done")
    with open(sentinel_path, "w") as sf:
        sf.write(f"{len(all_games)} games\n")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    # Worker perf flush — one aggregate JSON at completion (no per-call I/O).
    _perf = {
        "cpu": cpu,
        "iteration": iteration,
        "worker_wall_s": round(time.time() - _worker_t0, 3),
        "games": n_games,
        "moves": total_moves,
        "positions": positions_generated,
        "reads_per_game": int(params["num_reads"]),
        "shard_write_s": round(shard_write_s, 3),
        "profiler": profiler.summary_rows(),
        "infer": infer_stats.summary(),
    }
    perf_path = os.path.join(folder, f"_perf_worker_{cpu}.json")
    with open(perf_path, "w") as pf:
        json.dump(_perf, pf)
