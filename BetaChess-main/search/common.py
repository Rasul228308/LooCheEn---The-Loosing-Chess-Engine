"""Shared self-play/search support code — backend-agnostic helpers.

These helpers were moved verbatim out of ``search/mcts_legacy`` when the
legacy pure-Python MCTS implementation was retired (the native Rust search is
now the only backend). They are shared infrastructure used by the self-play
loop, the native backend, data generation and tools — they are NOT part of the
retired Python search tree machinery.
"""

import os
import time
from collections import defaultdict
from contextlib import contextmanager

import chess
import numpy as np
import torch

import encoding

MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE
UNKNOWN_TERMINAL_VALUE = object()


def _mcts_params(cfg=None):
    """Resolve all MCTS tunables into a plain dict.

    cfg=None -> read module globals (backward compat for existing callers).
    cfg given -> read cfg.mcts (+ cfg.runtime.profile_resources override).

    In resource_mode=auto the hardware plan (resources.get_plan) overrides
    inference_batch_size / tt_capacity / threads_per_worker; spawned workers
    recompute the deterministic plan on demand (no state to inherit).
    """
    if cfg is None:
        from config import load_config

        cfg = load_config()
    m = cfg.mcts
    g = cfg.general
    profile = cfg.runtime.profile_resources
    if profile is None:
        profile = cfg.general.profile_resources
    plan = None
    try:
        from resources import auto_enabled, get_plan

        if auto_enabled(cfg):
            plan = get_plan(cfg)
    except Exception:
        plan = None
    if plan is not None:
        batch_size = plan.inference_batch_size
        tt_capacity = plan.tt_capacity
        threads_per_worker = plan.threads_per_worker
    else:
        batch_size = m.inference_batch_size
        tt_capacity = m.tt_capacity or 100_000
        threads_per_worker = g.threads_per_worker or 2
    # Position-sampling cap: env override wins so the branch driver can run
    # 0-vs-40 per arm without mutating the shared settings.json. 0 = disabled /
    # retain every training row; values below zero fail configuration validation.
    max_positions_per_game = int(os.environ.get("BETACHESS_MAX_POSITIONS_PER_GAME") or m.max_positions_per_game or 0)
    if max_positions_per_game < 0:
        raise ValueError(
            "max_positions_per_game must be >= 0 "
            "(0 = disabled / retain every training row; k>0 is experimental branch-only)"
        )
    return {
        "c_puct": m.c_puct,
        "fpu_reduction": m.fpu_reduction,
        "virtual_loss": m.virtual_loss,
        "dirichlet_alpha": m.dirichlet_alpha,
        "dirichlet_epsilon": m.dirichlet_epsilon,
        "dirichlet_alpha_decay": m.dirichlet_alpha_decay,
        "inference_batch_size": batch_size,
        "enable_batching": m.enable_inference_batching,
        "tt_capacity": tt_capacity,
        "threads_per_worker": threads_per_worker,
        "add_root_noise": m.add_root_noise,
        # Forced-root fast path: native-only knob (search.rs SearchParams).
        "forced_root_fast_path": m.forced_root_fast_path,
        # SEARCH_FORCED experimental flags (default OFF).
        "forced_chain": bool(getattr(m, "forced_chain", False)),
        "mcts_solver": bool(getattr(m, "mcts_solver", False)),
        "max_forced_chain": int(getattr(m, "max_forced_chain", 64)),
        "value_q_zero": bool(getattr(m, "value_q_zero", False)),
        "value_calibration_bias": list(getattr(m, "value_calibration_bias", (0.0, 0.0))),
        "search_mode": m.mode,
        "subtree_reuse": m.probability_of_subtree_reuse,
        "self_play_temperature": m.self_play_temperature,
        "temperature_moves": m.temperature_moves,
        "eval_temperature": m.eval_temperature,
        "num_games": m.num_games,
        "num_reads": m.num_reads,
        "game_move_limit": m.game_move_limit,
        # Position-sampling A/B (resolved + validated above; 0 = all plies).
        "max_positions_per_game": max_positions_per_game,
        "position_sampling_mode": str(m.position_sampling_mode or "evenly_spaced_v1"),
        "sp_value_initial": m.selfplay_value_weight_initial,
        "sp_value_ramp": m.selfplay_value_weight_ramp_per_iter,
        "sp_value_max": m.selfplay_value_weight_max,
        "profile_resources": profile,
    }


class MCTSProfiler:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.counts = defaultdict(int)
        self._batch_size_sum = 0
        self._batch_size_count = 0
        self._batch_size_min = None
        self._batch_size_max = None

    @contextmanager
    def section(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name, elapsed):
        self.seconds[name] += float(elapsed)
        self.counts[name] += 1

    def increment(self, name, count=1):
        self.seconds.setdefault(name, 0.0)
        self.counts[name] += int(count)

    def record_inference_batch_size(self, n):
        if n <= 0:
            return
        self._batch_size_sum += int(n)
        self._batch_size_count += 1
        if self._batch_size_min is None or n < self._batch_size_min:
            self._batch_size_min = int(n)
        if self._batch_size_max is None or n > self._batch_size_max:
            self._batch_size_max = int(n)

    def inference_batch_stats(self):
        if self._batch_size_count == 0:
            return None, None, None
        avg = self._batch_size_sum / self._batch_size_count
        return self._batch_size_min, avg, self._batch_size_max

    def total_seconds(self):
        return sum(self.seconds.values())

    def summary_rows(self):
        total = max(self.total_seconds(), 1e-12)
        rows = []
        for name in sorted(self.seconds, key=self.seconds.get, reverse=True):
            seconds = self.seconds[name]
            count = self.counts[name]
            rows.append(
                {
                    "phase": name,
                    "seconds": seconds,
                    "count": count,
                    "percent": 100.0 * seconds / total,
                    "seconds_per_call": seconds / max(1, count),
                }
            )
        return rows

    def format(self):
        lines = ["MCTS phase profile (nested timings are non-exclusive)"]
        for row in self.summary_rows():
            lines.append(
                f"{row['phase']}: {row['seconds']:.6f}s "
                f"({row['percent']:.1f}%, calls={row['count']}, "
                f"avg={row['seconds_per_call']:.6f}s)"
            )
        return "\n".join(lines)


@contextmanager
def profile_section(profiler, name):
    if profiler is None:
        yield
    else:
        with profiler.section(name):
            yield


def should_add_root_noise(search_mode=None, add_root_noise=None, params=None):
    if add_root_noise is not None:
        return bool(add_root_noise)
    if params is not None:
        mode = params["search_mode"] if search_mode is None else str(search_mode)
        if mode in {"eval", "analysis"}:
            return False
        return params["add_root_noise"]
    mode = _mcts_params(None)["search_mode"] if search_mode is None else str(search_mode)
    if mode in {"eval", "analysis"}:
        return False
    return _mcts_params(None)["add_root_noise"]


def terminal_value(board):
    """Return side-to-move value for a terminal board, or None if not terminal."""
    try:
        outcome = board.outcome(claim_draw=True)
    except TypeError:
        outcome = board.outcome()

    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0

    if hasattr(board, "is_variant_win") and board.is_variant_win():
        return 1.0
    if hasattr(board, "is_variant_loss") and board.is_variant_loss():
        return -1.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    return None


def white_result_value(board):
    """Return final result from White's perspective, using 0 for unfinished/draw."""
    try:
        outcome = board.outcome(claim_draw=True)
    except TypeError:
        outcome = board.outcome()

    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def network_value_to_q(value_output):
    if isinstance(value_output, torch.Tensor):
        if value_output.ndim == 1:
            value_output = value_output.view(1, -1)
        if value_output.shape[-1] == 3:
            return value_output[..., 0] - value_output[..., 2]
        return value_output.view(-1)

    value_output = np.asarray(value_output)
    if value_output.ndim == 1:
        value_output = value_output.reshape(1, -1)
    if value_output.shape[-1] == 3:
        return value_output[..., 0] - value_output[..., 2]
    return value_output.reshape(-1)


def select_action_by_temperature(board, policy, search_mode=None, params=None):
    if params is None:
        params = _mcts_params(None)
    legal_moves = encoding.legal_action_indices(board)
    if not legal_moves:
        raise ValueError(f"No legal moves from board {board.fen()}")

    legal_probs = np.asarray(policy[legal_moves], dtype=np.float64)
    if float(legal_probs.sum()) <= 0.0:
        legal_probs = np.full(len(legal_moves), 1.0 / len(legal_moves))
    else:
        legal_probs = legal_probs / legal_probs.sum()

    mode = str(search_mode or params["search_mode"])
    temperature = params["eval_temperature"] if mode in ("eval", "analysis") else params["self_play_temperature"]

    if board.fullmove_number <= params["temperature_moves"] and temperature > 1e-6:
        scaled = np.power(legal_probs, 1.0 / temperature)
        scaled_sum = float(scaled.sum())
        scaled = np.full(len(legal_moves), 1.0 / len(legal_moves)) if scaled_sum <= 0.0 else scaled / scaled_sum
        return int(np.random.choice(legal_moves, p=scaled))

    return int(legal_moves[int(np.argmax(legal_probs))])


def save_as_npz(all_games, cpu, iteration, source="selfplay", output_dir=None, suffix=""):
    folder = output_dir if output_dir is not None else f"./datasets/iter{iteration}/"
    os.makedirs(folder, exist_ok=True)
    rows = []
    for game_data in all_games:
        rows.extend(game_data)
    if not rows:
        return ""
    states = []
    policy_indices_list = []
    policy_probs_list = []
    k_list = []
    values = []
    q_values = []
    moves_left_list = []
    for row in rows:
        states.append(np.asarray(row["state"], dtype=np.float32))
        # The dense visit policy (kept in memory for move selection by
        # get_policy / select_action_by_temperature) is written to disk as a
        # CSR sparse triple — only the ~20-50 nonzero entries per row are
        # stored (18.7 KB dense -> ~200 B sparse per row).
        policy = np.asarray(row["policy"], dtype=np.float32)
        idx = np.flatnonzero(policy)
        policy_indices_list.append(idx)
        policy_probs_list.append(policy[idx])
        k_list.append(len(idx))
        values.append(float(row["value"]))
        q_values.append(float(row["q_value"]))
        moves_left_list.append(float(row.get("moves_left", float("nan"))))
    policy_indices = (
        np.concatenate(policy_indices_list).astype(np.int64) if policy_indices_list else np.zeros(0, np.int64)
    )
    policy_probs = (
        np.concatenate(policy_probs_list).astype(np.float32) if policy_probs_list else np.zeros(0, np.float32)
    )
    policy_row_ptr = np.concatenate([[0], np.cumsum(k_list)]).astype(np.int64)
    path = os.path.join(folder, f"dataset_cpu{cpu}{suffix}.npz")
    np.savez_compressed(
        path,
        states=np.asarray(states, dtype=np.float32),
        policy_indices=policy_indices,
        policy_probs=policy_probs,
        policy_row_ptr=policy_row_ptr,
        values=np.asarray(values, dtype=np.float32),
        q_values=np.asarray(q_values, dtype=np.float32),
        moves_left=np.asarray(moves_left_list, dtype=np.float32),
        sources=np.full(len(rows), source),
        policy_weights=np.ones(len(rows), dtype=np.float32),
        value_weights=np.ones(len(rows), dtype=np.float32),
    )
    return path
