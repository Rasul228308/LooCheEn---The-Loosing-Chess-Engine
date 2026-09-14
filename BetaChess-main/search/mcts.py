#!/usr/bin/env python
"""MCTS public API — dispatches to the native Rust backend
(``betachess_native`` via ``search/native_search``) or the legacy pure-Python
implementation (``search/mcts_legacy``).

The legacy implementation lives in ``search/mcts_legacy`` and is re-exported
here, so existing callers and tests keep working unchanged. Backend selection:
env ``BETACHESS_MCTS_BACKEND`` -> ``settings.json`` ``mcts.backend`` -> legacy.
"""

import hashlib
import json
import os
import time

import chess
import chess.variant
import torch

import encoding
from config import load_config
from data_generation import book_starts, quality_gate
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


POSITION_SAMPLING_MODE = "evenly_spaced_v1"
POSITION_SAMPLING_VERSION = 1


def _evenly_spaced_keep(n: int, k: int) -> list[int]:
    """Deterministic endpoint-inclusive evenly-spaced index selector (v1).

    Returns the indices of ``dataset`` rows to KEEP when a self-play game has
    ``n`` plies and the position-sampling cap is ``k`` (>0). ``k >= n`` keeps
    everything. ``k < 2`` degenerates to a single sample (the game's first ply)
    rather than emitting nothing. Index ``i`` maps to ``round(i*(n-1)/(k-1))``,
    so the first and last plies are always retained and the span of the whole
    game (opening through endgame) is always represented. No RNG: identical for
    a given ``(n, k)`` everywhere, which keeps both A/B arms reproducible.
    """
    if k <= 0 or k >= n or n <= 0:
        return list(range(n))
    if k == 1:
        return [0]
    span = n - 1
    step = span / float(k - 1)
    return [int(round(i * step)) for i in range(k)]


def check_sampling_config(max_positions_per_game, position_sampling_mode) -> int:
    """Validate the resolved position-sampling cap+mode (shared by both backends).

    Negative caps fail closed; a cap > 0 requires the implemented mode
    (POSITION_SAMPLING_MODE), because an unknown mode must never silently change
    which rows reach training. Returns the non-negative integer cap.
    """
    cap = int(max_positions_per_game or 0)
    if cap < 0:
        raise ValueError(f"max_positions_per_game must be >= 0, got {cap}")
    if cap > 0 and position_sampling_mode != POSITION_SAMPLING_MODE:
        raise ValueError(
            f"cap {cap} requires mode {POSITION_SAMPLING_MODE!r}, got {position_sampling_mode!r} "
            f"— unknown mode must fail closed"
        )
    return cap


def _keep_within_game(dataset: list, max_positions: int) -> list:
    """Subsample a finished game's per-ply rows to the per-game cap.

    Applied to the whole per-game ``dataset`` list AFTER the game terminates
    (value ``z`` and ``moves_left`` are computed later from the final result and
    total plies, so dropping rows here never corrupts their semantics — the
    position-sampling A/B only changes which correlated in-game positions reach
    the shard). ``max_positions <= 0`` is the untouched production path.
    """
    if max_positions is None or int(max_positions) <= 0:
        return dataset
    keep = _evenly_spaced_keep(len(dataset), int(max_positions))
    return [dataset[i] for i in keep]


def build_sampling_ledger_row(
    iteration, cpu, game_idx, model_hash, game_length, keep_idx,
    selected_plies, termination_reason, unique_position_count, max_ppg,
):
    """Compact observed per-game sampling evidence (P3C). Pure/testable."""
    total = int(game_length) if game_length else 0
    third = total / 3.0 if total else 0.0
    early = mid = late = 0
    for ply in selected_plies:
        if third and ply < third:
            early += 1
        elif third and ply < 2 * third:
            mid += 1
        else:
            late += 1
    return {
        "schema": "sampling_ledger_v1",
        "game_id": f"iter{iteration}_cpu{cpu}_g{game_idx}",
        "worker_id": cpu,
        "iteration": int(iteration),
        "model_hash": model_hash,
        "game_length": total,
        "stored_positions": len(keep_idx),
        "selected_positions": len(selected_plies),
        "selected_index_hash": hashlib.sha1(
            ",".join(str(i) for i in keep_idx).encode("utf-8")
        ).hexdigest()[:16],
        "first_selected_ply": (selected_plies[0] if selected_plies else None),
        "last_selected_ply": (selected_plies[-1] if selected_plies else None),
        "early_selected": early,
        "middle_selected": mid,
        "late_selected": late,
        "termination_reason": termination_reason,
        "unique_position_count": unique_position_count,
        "sampling_mode": POSITION_SAMPLING_MODE if int(max_ppg) > 0 else "all_plies",
        "sampling_limit": int(max_ppg),
    }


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


def _gate_run_id():
    """Run identity shared across spawned workers (set by pipeline.py)."""
    rid = os.environ.get("BETACHESS_RUN_ID")
    if rid:
        return rid
    from tools.perf_iteration import run_id

    return run_id()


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

    # Phase 1 game-quality gate (tag-only telemetry; default off). When
    # disabled this block leaves the loop behavior byte-for-byte unchanged.
    gate_cfg = (cfg or load_config()).selfplay_quality_gate
    mode_req, mode_eff, degraded = quality_gate.resolve_mode(gate_cfg)
    if degraded is not None:
        print(
            f"[QUALITY-GATE] requested mode={mode_req!r} NOT implemented; "
            f"degrading to effective mode={mode_eff!r} ({degraded})"
        )
    gate_enabled = gate_cfg.enabled and mode_eff == "tag_only"
    aggregator = None
    gate_records = []
    gate_records_sealed = 0
    ledger_records = []  # P3C observed per-game sampling ledger (buffered, flushed once)
    gate_run_id = None
    gate_model_hash = None
    gate_search_hash = None
    if gate_enabled:
        aggregator = quality_gate.GameQualityAggregator(gate_cfg, mode_req, mode_eff, degraded)
        gate_run_id = _gate_run_id()
        gate_model_hash = quality_gate.model_state_hash(chessnet)
        gate_search_hash = quality_gate.search_config_hash(params)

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
    kept_positions_total = 0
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
        if gate_enabled:
            gate_start_fen = current_board.fen()
            gate_start_source = "book" if used_book else "startpos"
            gate_unique_positions = set()
            gate_uci_moves = []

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
            if gate_enabled:
                # Canonical repetition-equivalence key of the pre-move position
                # (excludes move counters; matches the positions in the dataset).
                gate_unique_positions.add(quality_gate.position_key_raw(current_board))
            dataset.append([board_state, policy, side_to_move, root_q, current_ply])
            current_board.push(decoded_move)
            if gate_enabled:
                gate_uci_moves.append(decoded_move.uci())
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

        if gate_enabled:
            rec = quality_gate.build_game_record(
                run_id=gate_run_id,
                iteration=iteration,
                worker_id=cpu,
                game_idx=game_idx,
                model_hash=gate_model_hash,
                parent_model_hash=None,
                search_config_hash=gate_search_hash,
                start_fen_hash=quality_gate.fen_hash(gate_start_fen),
                start_source=gate_start_source,
                seed=0,  # native search seed; Python temperature sampling uses the global np RNG
                shard_id=None,  # assigned at shard-flush boundaries below
                board=current_board,
                game_move_limit=int(params["game_move_limit"]),
                ply_count=game_moves,
                unique_positions=gate_unique_positions,
                white_value=white_value,
                uci_moves=gate_uci_moves,
                gate=gate_cfg,
                mode_requested=mode_req,
                mode_effective=mode_eff,
                degraded_reason=degraded,
            )
            gate_records.append(rec)
            aggregator.record(rec)

        total_plies = current_board.fullmove_number
        dataset_with_values = []
        # Position-sampling A/B: drop correlated in-game rows AFTER the game
        # ends (see _keep_within_game) so z/moves_left stay exact; kept rows are
        # counted for the perf ledger so the candidate arm's ~40/game is auditable.
        max_ppg = check_sampling_config(
            params.get("max_positions_per_game"), params.get("position_sampling_mode")
        )
        stored_count = len(dataset)
        if max_ppg > 0:
            keep_idx = _evenly_spaced_keep(stored_count, max_ppg)
            dataset = _keep_within_game(dataset, max_ppg)
        else:
            keep_idx = list(range(stored_count))
        selected_plies = [int(row[4]) for row in dataset]
        _gate_last = gate_records[-1] if (gate_enabled and gate_records) else None
        ledger_records.append(
            build_sampling_ledger_row(
                iteration=iteration,
                cpu=cpu,
                game_idx=game_idx,
                model_hash=gate_model_hash,
                game_length=total_plies,
                keep_idx=keep_idx,
                selected_plies=selected_plies,
                termination_reason=(_gate_last or {}).get("termination_reason"),
                unique_position_count=(_gate_last or {}).get("unique_position_count"),
                max_ppg=max_ppg,
            )
        )
        kept_positions_total += len(dataset)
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
            if gate_enabled:
                _shard_id = f"cpu{cpu}_partial_{game_idx + 1}"
                for rec in gate_records[gate_records_sealed:]:
                    rec["shard_id"] = _shard_id
                gate_records_sealed = len(gate_records)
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
        if gate_enabled:
            _shard_id = f"cpu{cpu}"
            for rec in gate_records[gate_records_sealed:]:
                rec["shard_id"] = _shard_id
            gate_records_sealed = len(gate_records)

    sentinel_path = os.path.join(folder, f"_mcts_worker_{cpu}_done")
    with open(sentinel_path, "w") as sf:
        sf.write(f"{len(all_games)} games\n")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    # Phase 1 quality-gate flush (atomic; once per worker, never per-move I/O).
    gate_summary = None
    if gate_enabled:
        gate_games_path = os.path.join(folder, f"_gate_games_worker_{cpu}.jsonl")
        lines = "".join(json.dumps(rec) + "\n" for rec in gate_records)
        quality_gate.atomic_write_text(gate_games_path, lines)
        gate_summary = aggregator.summary()
        print(
            f"[QUALITY-GATE] worker {cpu}: {gate_summary['attempted_games']} games, "
            f"early-threefold @ply16={gate_summary['early_threefold_rate_ply16']:.3f}, "
            f"mode={gate_summary['mode_effective']} -> {gate_games_path}"
        )

    # P3C observed per-game sampling ledger — one atomic flush per worker.
    if ledger_records:
        ledger_path = os.path.join(folder, f"_sampling_ledger_worker_{cpu}.jsonl")
        lines = "".join(json.dumps(rec, sort_keys=True) + "\n" for rec in ledger_records)
        with open(ledger_path, "w", encoding="utf-8") as lf:
            lf.write(lines)
        print(f"[SAMPLING-LEDGER] worker {cpu}: {len(ledger_records)} games -> {ledger_path}")

    # Worker perf flush — one aggregate JSON at completion (no per-call I/O).
    _perf = {
        "cpu": cpu,
        "iteration": iteration,
        "worker_wall_s": round(time.time() - _worker_t0, 3),
        "games": n_games,
        "moves": total_moves,
        "positions": positions_generated,
        "positions_kept_after_sampling": kept_positions_total,
        "sampling_ledger_rows": len(ledger_records),
        "max_positions_per_game": int(params.get("max_positions_per_game") or 0),
        "position_sampling_mode": POSITION_SAMPLING_MODE,
        "position_sampling_algorithm_version": POSITION_SAMPLING_VERSION,
        "reads_per_game": int(params["num_reads"]),
        "shard_write_s": round(shard_write_s, 3),
        "profiler": profiler.summary_rows(),
        "infer": infer_stats.summary(),
        "quality_gate": gate_summary,
    }
    perf_path = os.path.join(folder, f"_perf_worker_{cpu}.json")
    with open(perf_path, "w") as pf:
        json.dump(_perf, pf)
