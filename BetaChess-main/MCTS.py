#!/usr/bin/env python

import json
import math
import os
import pickle
import time
from contextlib import contextmanager
from collections import defaultdict

import chess
import chess.variant
import numpy as np
import torch

import encoding
import book_starts
import transposition
from beta_chess import get_device

MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE
UNKNOWN_TERMINAL_VALUE = object()

PROBABILITY_OF_SUBTREE_REUSE = 0.0
NUM_GAMES = 16
NUM_READS = 128
GAME_MOVE_LIMIT = 80
C_PUCT = 1.5
FPU_REDUCTION = 0.2
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25
DIRICHLET_ALPHA_DECAY = 0.95
ADD_ROOT_NOISE = True
SEARCH_MODE = "selfplay"
BATCH_SIZE_INFERENCE = 32
ENABLE_INFERENCE_BATCHING = True
SELF_PLAY_TEMPERATURE = 1.0
TEMPERATURE_MOVES = 12
VIRTUAL_LOSS = 1.0
EVAL_TEMPERATURE = 0.0
INFERENCE_BACKEND = "pytorch"

SP_VALUE_WEIGHT_INITIAL = 0.30
SP_VALUE_WEIGHT_RAMP = 0.02
SP_VALUE_WEIGHT_MAX = 1.00

ONNX_SESSION = None
_eval_cache = None

PROFILE_RESOURCES = False

_settings_loaded = False


def load_settings():
    global NUM_GAMES, NUM_READS, GAME_MOVE_LIMIT, PROBABILITY_OF_SUBTREE_REUSE
    global BATCH_SIZE_INFERENCE, ENABLE_INFERENCE_BATCHING, C_PUCT, FPU_REDUCTION
    global DIRICHLET_ALPHA, DIRICHLET_EPSILON, DIRICHLET_ALPHA_DECAY, SELF_PLAY_TEMPERATURE
    global TEMPERATURE_MOVES, ADD_ROOT_NOISE, SEARCH_MODE
    global VIRTUAL_LOSS, EVAL_TEMPERATURE, INFERENCE_BACKEND
    global SP_VALUE_WEIGHT_INITIAL, SP_VALUE_WEIGHT_RAMP, SP_VALUE_WEIGHT_MAX
    global ONNX_SESSION, PROFILE_RESOURCES, _settings_loaded

    if _settings_loaded:
        return
    _settings_loaded = True

    with open("settings.json") as f:
        data = json.load(f)

    general = data.get("general", {})
    PROFILE_RESOURCES = bool(general.get("profile_resources", PROFILE_RESOURCES))
    settings = data.get("mcts", {})
    NUM_GAMES = int(settings.get("num_games", NUM_GAMES))
    NUM_READS = int(settings.get("num_reads", NUM_READS))
    GAME_MOVE_LIMIT = int(settings.get("game_move_limit", GAME_MOVE_LIMIT))
    PROBABILITY_OF_SUBTREE_REUSE = float(
        settings.get("probability_of_subtree_reuse", PROBABILITY_OF_SUBTREE_REUSE)
    )
    BATCH_SIZE_INFERENCE = int(
        settings.get("inference_batch_size", BATCH_SIZE_INFERENCE)
    )
    ENABLE_INFERENCE_BATCHING = bool(
        settings.get("enable_inference_batching", ENABLE_INFERENCE_BATCHING)
    )
    C_PUCT = float(settings.get("c_puct", C_PUCT))
    FPU_REDUCTION = float(settings.get("fpu_reduction", FPU_REDUCTION))
    DIRICHLET_ALPHA = float(settings.get("dirichlet_alpha", DIRICHLET_ALPHA))
    DIRICHLET_EPSILON = float(settings.get("dirichlet_epsilon", DIRICHLET_EPSILON))
    DIRICHLET_ALPHA_DECAY = float(settings.get("dirichlet_alpha_decay", DIRICHLET_ALPHA_DECAY))
    ADD_ROOT_NOISE = bool(settings.get("add_root_noise", ADD_ROOT_NOISE))
    SEARCH_MODE = str(settings.get("mode", SEARCH_MODE))
    SELF_PLAY_TEMPERATURE = float(
        settings.get("self_play_temperature", SELF_PLAY_TEMPERATURE)
    )
    TEMPERATURE_MOVES = int(settings.get("temperature_moves", TEMPERATURE_MOVES))
    VIRTUAL_LOSS = float(settings.get("virtual_loss", VIRTUAL_LOSS))
    EVAL_TEMPERATURE = float(settings.get("eval_temperature", EVAL_TEMPERATURE))
    INFERENCE_BACKEND = str(settings.get("inference_backend", INFERENCE_BACKEND))
    SP_VALUE_WEIGHT_INITIAL = float(settings.get("selfplay_value_weight_initial", SP_VALUE_WEIGHT_INITIAL))
    SP_VALUE_WEIGHT_RAMP = float(settings.get("selfplay_value_weight_ramp_per_iter", SP_VALUE_WEIGHT_RAMP))
    SP_VALUE_WEIGHT_MAX = float(settings.get("selfplay_value_weight_max", SP_VALUE_WEIGHT_MAX))

    print("Loaded MCTS settings")
    print(f"NUM_GAMES: {NUM_GAMES}")
    print(f"NUM_READS: {NUM_READS}")
    print(f"GAME_MOVE_LIMIT: {GAME_MOVE_LIMIT}")
    print(f"C_PUCT: {C_PUCT}")
    print(f"FPU_REDUCTION: {FPU_REDUCTION}")
    print(f"DIRICHLET_ALPHA: {DIRICHLET_ALPHA}")
    print(f"DIRICHLET_EPSILON: {DIRICHLET_EPSILON}")
    print(f"DIRICHLET_ALPHA_DECAY: {DIRICHLET_ALPHA_DECAY}")
    print(f"ADD_ROOT_NOISE: {ADD_ROOT_NOISE}")
    print(f"SEARCH_MODE: {SEARCH_MODE}")
    print(f"PROBABILITY_OF_SUBTREE_REUSE: {PROBABILITY_OF_SUBTREE_REUSE}")
    print(f"ENABLE_INFERENCE_BATCHING: {ENABLE_INFERENCE_BATCHING}")
    print(f"BATCH_SIZE_INFERENCE: {BATCH_SIZE_INFERENCE}")
    print(f"VIRTUAL_LOSS: {VIRTUAL_LOSS}")
    print(f"EVAL_TEMPERATURE: {EVAL_TEMPERATURE}")
    print(f"INFERENCE_BACKEND: {INFERENCE_BACKEND}")

    global ONNX_SESSION
    if INFERENCE_BACKEND == "onnx":
        onnx_path = settings.get("onnx_path", "model_data/chessnet.onnx")
        if os.path.exists(onnx_path):
            try:
                from onnx_export import load_onnx_session
                ONNX_SESSION = load_onnx_session(onnx_path)
                print(f"Loaded ONNX session from {onnx_path}")
            except Exception as exc:
                print(f"Could not load ONNX session: {exc}")
                ONNX_SESSION = None
        else:
            print(f"ONNX model not found at {onnx_path}; falling back to PyTorch")
            ONNX_SESSION = None

    book_starts.load_settings_book_starts()


DEVICE = get_device()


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


def should_add_root_noise(search_mode=None, add_root_noise=None):
    if add_root_noise is not None:
        return bool(add_root_noise)
    mode = SEARCH_MODE if search_mode is None else str(search_mode)
    if mode in {"eval", "analysis"}:
        return False
    return ADD_ROOT_NOISE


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


class UCTNode:
    def __init__(
        self,
        game,
        move,
        parent=None,
        c_puct=None,
        add_root_noise=None,
        search_mode=None,
        profiler=None,
    ):
        self.game = game
        self.move = move
        self.is_expanded = False
        self.parent = parent
        self.children = {}
        self.child_priors = np.empty(0, dtype=np.float32)
        self.child_total_value = np.empty(0, dtype=np.float32)
        self.child_number_visits = np.empty(0, dtype=np.float32)
        self.action_idxes = np.empty(0, dtype=np.int32)
        self.action_to_slot = {}
        self.c_puct = C_PUCT if c_puct is None else c_puct
        self.search_mode = SEARCH_MODE if search_mode is None else str(search_mode)
        self.add_root_noise = should_add_root_noise(self.search_mode, add_root_noise)
        self.profiler = profiler
        self._terminal_value = UNKNOWN_TERMINAL_VALUE

    def _parent_slot(self):
        return self.parent.action_to_slot[int(self.move)]

    @property
    def number_visits(self):
        if isinstance(self.parent, DummyNode):
            return self.parent.child_number_visits[self.move]
        return self.parent.child_number_visits[self._parent_slot()]

    @number_visits.setter
    def number_visits(self, value):
        if isinstance(self.parent, DummyNode):
            self.parent.child_number_visits[self.move] = value
        else:
            self.parent.child_number_visits[self._parent_slot()] = value

    @property
    def total_value(self):
        if isinstance(self.parent, DummyNode):
            return self.parent.child_total_value[self.move]
        return self.parent.child_total_value[self._parent_slot()]

    @total_value.setter
    def total_value(self, value):
        if isinstance(self.parent, DummyNode):
            self.parent.child_total_value[self.move] = value
        else:
            self.parent.child_total_value[self._parent_slot()] = value

    def parent_q(self):
        if isinstance(self.parent, DummyNode):
            return 0.0
        visits = max(1.0, float(self.number_visits))
        return -float(self.total_value) / visits

    def child_scores(self):
        visited = self.child_number_visits > 0
        q = np.empty_like(self.child_total_value, dtype=np.float32)
        if visited.any():
            q[visited] = self.child_total_value[visited] / self.child_number_visits[visited]

        if self.action_idxes.size:
            parent_q = self.parent_q()
            explored_prior = float(self.child_priors[visited].sum())
            fpu = parent_q - FPU_REDUCTION * math.sqrt(max(0.0, explored_prior))
            q[~visited] = fpu

        parent_visits = max(1.0, float(self.number_visits))
        u_scale = self.c_puct * math.sqrt(parent_visits)
        u = u_scale * np.maximum(self.child_priors, 0.0) / (1.0 + self.child_number_visits)
        return q + u

    def get_terminal_value(self):
        if self._terminal_value is UNKNOWN_TERMINAL_VALUE:
            self._terminal_value = terminal_value(self.game)
        return self._terminal_value

    def select_leaf(self):
        with profile_section(self.profiler, "select_leaf"):
            current = self
            current.number_visits += 1.0

            while current.is_expanded and current.get_terminal_value() is None:
                best_move = current.best_child()
                if VIRTUAL_LOSS > 0.0 and ENABLE_INFERENCE_BATCHING:
                    slot = current.action_to_slot[int(best_move)]
                    current.child_number_visits[slot] += VIRTUAL_LOSS
                    current.child_total_value[slot] -= VIRTUAL_LOSS
                current = current.maybe_add_child(best_move)
                current.number_visits += 1.0

            return current

    def best_child(self):
        if not self.action_idxes.size:
            raise ValueError(f"No legal moves from board {self.game.fen()}")

        scores = self.child_scores()
        return int(self.action_idxes[int(np.argmax(scores))])

    def maybe_add_child(self, move):
        if move not in self.children:
            with profile_section(self.profiler, "child_copy_push"):
                copy_board = self.game.copy()
                copy_board.push(encoding.decode_action(move, copy_board))
            self.children[move] = UCTNode(
                copy_board,
                move,
                parent=self,
                c_puct=self.c_puct,
                add_root_noise=self.add_root_noise,
                search_mode=self.search_mode,
                profiler=self.profiler,
            )
        else:
            self.children[move].profiler = self.profiler
        return self.children[move]

    def add_dirichlet_noise(self, child_priors, alpha=None):
        if child_priors.size == 0 or DIRICHLET_EPSILON <= 0.0:
            return child_priors
        if alpha is None:
            alpha = DIRICHLET_ALPHA
        noise = np.random.dirichlet(
            np.full([child_priors.size], alpha, dtype=np.float32)
        ).astype(np.float32)
        return ((1.0 - DIRICHLET_EPSILON) * child_priors) + (
            DIRICHLET_EPSILON * noise
        )

    def expand(self, child_priors):
        with profile_section(self.profiler, "expand_legal_actions"):
            action_idxs = np.asarray(
                encoding.legal_action_indices(self.game), dtype=np.int32
            )
        if action_idxs.size == 0:
            self.is_expanded = False
            self.action_idxes = np.empty(0, dtype=np.int32)
            self.action_to_slot = {}
            return

        with profile_section(self.profiler, "expand_priors"):
            priors = np.asarray(child_priors, dtype=np.float32).reshape(-1)
            legal_priors = np.maximum(priors[action_idxs], 0.0)
            prior_sum = float(legal_priors.sum())
            if prior_sum > 0.0:
                legal_priors = legal_priors / prior_sum
            else:
                legal_priors = np.full(
                    action_idxs.size, 1.0 / action_idxs.size, dtype=np.float32
                )

            if (
                self.add_root_noise
                and self.parent is not None
                and self.parent.parent is None
            ):
                legal_priors = self.add_dirichlet_noise(legal_priors)

            self.is_expanded = True
            self.action_idxes = action_idxs
            self.action_to_slot = {
                int(action): slot for slot, action in enumerate(self.action_idxes)
            }
            self.child_priors = legal_priors.astype(np.float32, copy=False)
            self.child_total_value = np.zeros(action_idxs.size, dtype=np.float32)
            self.child_number_visits = np.zeros(action_idxs.size, dtype=np.float32)

    def backup(self, value_estimate):
        with profile_section(self.profiler, "backup"):
            value = float(value_estimate)
            current = self
            while current.parent is not None:
                current.total_value += -value
                value = -value
                current = current.parent


class DummyNode:
    def __init__(self):
        self.parent = None
        self.child_total_value = defaultdict(float)
        self.child_number_visits = defaultdict(float)


def _evaluate_leaf_batch(leaf_batch, net, eval_cache=None, tt=None, profiler=None):
    unique_leaf_batch = []
    leaf_counts = []
    seen_leaf_ids = {}
    if profiler is not None:
        profiler.increment("requested_leaf_evaluations", len(leaf_batch))
    for leaf_node in leaf_batch:
        leaf_id = id(leaf_node)
        if leaf_id in seen_leaf_ids:
            leaf_counts[seen_leaf_ids[leaf_id]] += 1
            if profiler is not None:
                profiler.increment("deduplicated_pending_leaf")
        else:
            seen_leaf_ids[leaf_id] = len(unique_leaf_batch)
            unique_leaf_batch.append(leaf_node)
            leaf_counts.append(1)
    if profiler is not None:
        profiler.increment("network_leaf_evaluations", len(unique_leaf_batch))

    q_cache = {}
    need_inference = []

    for leaf_node in unique_leaf_batch:
        fen = leaf_node.game.fen()

        if tt is not None:
            entry = tt.probe(fen)
            if entry is not None:
                q_cache[id(leaf_node)] = entry.q_value
                if profiler is not None:
                    profiler.increment("tt_hits")
                if entry.raw_priors is not None and entry.action_indices is not None:
                    full_priors = np.zeros(MOVE_REPRESENTATION_SIZE, dtype=np.float32)
                    for i, action_idx in enumerate(entry.action_indices):
                        full_priors[int(action_idx)] = float(entry.raw_priors[i])
                    leaf_node.expand(full_priors)
                    if profiler is not None:
                        profiler.increment("tt_policy_hits")
                continue

        if eval_cache is not None:
            cached = eval_cache.get(fen)
            if cached is not None:
                q_cache[id(leaf_node)] = cached
                if profiler is not None:
                    profiler.increment("eval_cache_hits")
                continue
        need_inference.append(leaf_node)

    if need_inference:
        encoded_boards = []
        with profile_section(profiler, "batch_encode"):
            for leaf_node in need_inference:
                leaf_node.profiler = profiler
                encoded_s = encoding.encode_board(leaf_node.game).transpose(2, 0, 1)
                encoded_boards.append(encoded_s)

        with profile_section(profiler, "batch_tensor_build"):
            batch_np = np.stack(encoded_boards)
            batch_tensor = torch.from_numpy(batch_np).float().to(DEVICE)

        if profiler is not None:
            profiler.record_inference_batch_size(len(need_inference))

        gpu_track = PROFILE_RESOURCES and torch.cuda.is_available()
        if gpu_track:
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated()

        with profile_section(profiler, "network_inference"):
            if INFERENCE_BACKEND == "onnx" and ONNX_SESSION is not None:
                policy_np, value_np, _ = ONNX_SESSION.run(None, {"input": batch_np})
                child_priors_batch = policy_np
                q_batch = network_value_to_q(np.asarray(value_np)).reshape(-1)
            else:
                with torch.inference_mode():
                    outputs = net(batch_tensor)
                    child_priors_batch, value_batch = outputs[0], outputs[1]
                with profile_section(profiler, "network_output_to_numpy"):
                    child_priors_batch = child_priors_batch.detach().cpu().numpy()
                    q_batch = network_value_to_q(value_batch).detach().cpu().numpy().reshape(-1)

        for idx, leaf_node in enumerate(need_inference):
            q_val = float(q_batch[idx])
            q_cache[id(leaf_node)] = q_val
            fen = leaf_node.game.fen()
            leaf_node.expand(child_priors_batch[idx])

            if tt is not None:
                action_idxs = leaf_node.action_idxes
                if action_idxs.size > 0:
                    raw_legal = child_priors_batch[idx][action_idxs].astype(np.float32)
                    tt.store(fen, q_val, raw_priors=raw_legal,
                             action_indices=action_idxs.astype(np.int16))
                else:
                    tt.store_q_only(fen, q_val)

            if eval_cache is not None:
                eval_cache.put(fen, q_val)

        if gpu_track:
            delta = (torch.cuda.memory_allocated() - mem_before) / (1024 * 1024)
            peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"[MEM] MCTS batch={len(need_inference)}: delta={delta:.1f}MB peak={peak:.1f}MB")

    for idx, leaf_node in enumerate(unique_leaf_batch):
        q_val = q_cache[id(leaf_node)]
        if VIRTUAL_LOSS > 0.0:
            node = leaf_node
            while node.parent is not None and not isinstance(node.parent, DummyNode):
                slot = node.parent.action_to_slot.get(int(node.move))
                if slot is not None:
                    node.parent.child_number_visits[slot] -= VIRTUAL_LOSS
                    node.parent.child_total_value[slot] += VIRTUAL_LOSS
                node = node.parent
        for _ in range(leaf_counts[idx]):
            leaf_node.backup(q_val)


def _best_visited_move(game_state, root):
    if not root.action_idxes.size:
        legal_moves = encoding.legal_action_indices(game_state)
        if not legal_moves:
            raise ValueError(f"No legal moves from board {game_state.fen()}")
        return int(legal_moves[0])

    legal_child_visits = root.child_number_visits
    if legal_child_visits.size == 0:
        raise ValueError(f"No legal moves from board {game_state.fen()}")

    if float(legal_child_visits.sum()) <= 0.0:
        return int(root.action_idxes[0])

    return int(root.action_idxes[int(np.argmax(legal_child_visits))])


def UCT_search_with_batching(
    game_state,
    num_reads,
    net,
    root=None,
    add_root_noise=None,
    search_mode=None,
    profiler=None,
    tt=None,
):
    if root is None:
        with profile_section(profiler, "root_copy"):
            root_game = game_state.copy()
        root = UCTNode(
            root_game,
            move=None,
            parent=DummyNode(),
            add_root_noise=add_root_noise,
            search_mode=search_mode,
            profiler=profiler,
        )
    elif add_root_noise is not None or search_mode is not None or profiler is not None:
        if search_mode is not None:
            root.search_mode = str(search_mode)
        root.add_root_noise = should_add_root_noise(root.search_mode, add_root_noise)
        root.profiler = profiler

    eval_cache = transposition.EvalCache()
    if tt is None:
        tt = transposition.TranspositionTable()
    if not root.is_expanded:
        leaf = root.select_leaf()
        with profile_section(profiler, "terminal_check"):
            value = leaf.get_terminal_value()
        if value is not None:
            tt.store_q_only(leaf.game.fen(), value)
            leaf.backup(value)
            return _best_visited_move(game_state, root), root
        _evaluate_leaf_batch([leaf], net, eval_cache=eval_cache, tt=tt, profiler=profiler)
        num_reads = max(0, num_reads - 1)

    leaf_batch = []

    for i in range(num_reads):
        leaf = root.select_leaf()
        with profile_section(profiler, "terminal_check"):
            value = leaf.get_terminal_value()
        if value is not None:
            tt.store_q_only(leaf.game.fen(), value)
            leaf.backup(value)
            continue

        leaf_batch.append(leaf)

        if len(leaf_batch) >= BATCH_SIZE_INFERENCE or i == num_reads - 1:
            _evaluate_leaf_batch(leaf_batch, net, eval_cache=eval_cache, tt=tt, profiler=profiler)
            leaf_batch = []

    if leaf_batch:
        _evaluate_leaf_batch(leaf_batch, net, eval_cache=eval_cache, tt=tt, profiler=profiler)

    with profile_section(profiler, "best_move"):
        best_move = _best_visited_move(game_state, root)
    return best_move, root


def UCT_search(
    game_state,
    num_reads,
    net,
    root=None,
    add_root_noise=None,
    search_mode=None,
    profiler=None,
    tt=None,
):
    if ENABLE_INFERENCE_BATCHING:
        return UCT_search_with_batching(
            game_state,
            num_reads,
            net,
            root,
            add_root_noise=add_root_noise,
            search_mode=search_mode,
            profiler=profiler,
            tt=tt,
        )

    if root is None:
        with profile_section(profiler, "root_copy"):
            root_game = game_state.copy()
        root = UCTNode(
            root_game,
            move=None,
            parent=DummyNode(),
            add_root_noise=add_root_noise,
            search_mode=search_mode,
            profiler=profiler,
        )
    elif add_root_noise is not None or search_mode is not None or profiler is not None:
        if search_mode is not None:
            root.search_mode = str(search_mode)
        root.add_root_noise = should_add_root_noise(root.search_mode, add_root_noise)
        root.profiler = profiler

    eval_cache = transposition.EvalCache()
    if tt is None:
        tt = transposition.TranspositionTable()
    for _ in range(num_reads):
        leaf = root.select_leaf()
        with profile_section(profiler, "terminal_check"):
            value = leaf.get_terminal_value()
        if value is not None:
            tt.store_q_only(leaf.game.fen(), value)
            leaf.backup(value)
            continue

        fen = leaf.game.fen()
        cached_q = eval_cache.get(fen)
        if cached_q is None:
            entry = tt.probe(fen)
            if entry is not None:
                cached_q = entry.q_value
                if profiler is not None:
                    profiler.increment("tt_hits")
        if cached_q is not None:
            if profiler is not None:
                profiler.increment("eval_cache_hits")
            q_value = cached_q
        else:
            with profile_section(profiler, "single_encode"):
                encoded_s = encoding.encode_board(leaf.game).transpose(2, 0, 1)
            with profile_section(profiler, "single_tensor_build"):
                encoded_s = torch.from_numpy(encoded_s).float().to(DEVICE)

            with profile_section(profiler, "network_inference"):
                with torch.inference_mode():
                    outputs = net(encoded_s.unsqueeze(0))
                    child_priors, value_output = outputs[0], outputs[1]

            with profile_section(profiler, "network_output_to_numpy"):
                child_priors = child_priors.detach().cpu().numpy().reshape(-1)
                q_value = float(network_value_to_q(value_output).item())
            fen = leaf.game.fen()
            leaf.expand(child_priors)
            action_idxs = leaf.action_idxes
            if action_idxs.size > 0:
                raw_legal = child_priors[action_idxs].astype(np.float32)
                tt.store(fen, q_value, raw_priors=raw_legal, action_indices=action_idxs.astype(np.int16))
            else:
                tt.store_q_only(fen, q_value)
            eval_cache.put(fen, q_value)

        leaf.backup(q_value)

    with profile_section(profiler, "best_move"):
        best_move = _best_visited_move(game_state, root)
    return best_move, root


def update_root_node(root, selected_move, next_game_state):
    if (
        selected_move in root.children
        and np.random.random_sample() < PROBABILITY_OF_SUBTREE_REUSE
    ):
        new_root = root.children[selected_move]
        new_root.parent = DummyNode()
        new_root.number_visits = float(max(1.0, new_root.child_number_visits.sum()))
        return new_root

    return UCTNode(
        next_game_state.copy(),
        move=None,
        parent=DummyNode(),
        add_root_noise=root.add_root_noise,
        search_mode=root.search_mode,
        profiler=root.profiler,
    )


def get_policy(root):
    policy = np.zeros([MOVE_REPRESENTATION_SIZE], dtype=np.float32)
    if not root.action_idxes.size:
        return policy

    visits = root.child_number_visits
    visit_sum = float(visits.sum())
    if visit_sum > 0.0:
        policy[root.action_idxes] = visits / visit_sum
    else:
        policy[root.action_idxes] = 1.0 / len(root.action_idxes)

    return policy


def select_action_by_temperature(board, policy, search_mode=None):
    legal_moves = encoding.legal_action_indices(board)
    if not legal_moves:
        raise ValueError(f"No legal moves from board {board.fen()}")

    legal_probs = np.asarray(policy[legal_moves], dtype=np.float64)
    if float(legal_probs.sum()) <= 0.0:
        legal_probs = np.full(len(legal_moves), 1.0 / len(legal_moves))
    else:
        legal_probs = legal_probs / legal_probs.sum()

    mode = str(search_mode or SEARCH_MODE)
    temperature = EVAL_TEMPERATURE if mode in ("eval", "analysis") else SELF_PLAY_TEMPERATURE

    if board.fullmove_number <= TEMPERATURE_MOVES and temperature > 1e-6:
        scaled = np.power(legal_probs, 1.0 / temperature)
        scaled_sum = float(scaled.sum())
        if scaled_sum <= 0.0:
            scaled = np.full(len(legal_moves), 1.0 / len(legal_moves))
        else:
            scaled = scaled / scaled_sum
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
    policies = []
    values = []
    q_values = []
    moves_left_list = []
    for row in rows:
        states.append(np.asarray(row["state"], dtype=np.float32))
        policies.append(np.asarray(row["policy"], dtype=np.float32))
        values.append(float(row["value"]))
        q_values.append(float(row["q_value"]))
        moves_left_list.append(float(row.get("moves_left", float("nan"))))
    path = os.path.join(folder, f"dataset_cpu{cpu}{suffix}.npz")
    np.savez_compressed(
        path,
        states=np.asarray(states, dtype=np.float32),
        policies=np.asarray(policies, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        q_values=np.asarray(q_values, dtype=np.float32),
        moves_left=np.asarray(moves_left_list, dtype=np.float32),
        sources=np.full(len(rows), source),
        policy_weights=np.ones(len(rows), dtype=np.float32),
        value_weights=np.ones(len(rows), dtype=np.float32),
    )
    return path


def MCTS_self_play(chessnet, cpu, iteration, output_dir=None, num_games=None, resume_from=0):
    load_settings()

    white_wins = 0
    black_wins = 0
    draws = 0
    all_games = []
    total_moves = 0

    global DIRICHLET_ALPHA
    saved_alpha = DIRICHLET_ALPHA
    DIRICHLET_ALPHA = DIRICHLET_ALPHA * (DIRICHLET_ALPHA_DECAY ** max(0, iteration))
    sp_value_weight = min(SP_VALUE_WEIGHT_MAX, SP_VALUE_WEIGHT_INITIAL + SP_VALUE_WEIGHT_RAMP * max(0, iteration))

    n_games = num_games if num_games is not None else NUM_GAMES
    folder = output_dir if output_dir is not None else f"./datasets/iter{iteration}/"
    os.makedirs(folder, exist_ok=True)
    ckpt_path = os.path.join(folder, f"_mcts_worker_{cpu}_iter{iteration}_ckpt.json")

    for game_idx in range(n_games):
        if game_idx < resume_from:
            continue
        current_board, used_book = book_starts.sample_book_board(iteration)
        if used_book:
            print(f"Book start: game {game_idx} from {current_board.fen()}")
        dataset = []
        root = None
        game_moves = 0

        while (
            terminal_value(current_board) is None
            and current_board.fullmove_number <= GAME_MOVE_LIMIT
        ):
            board_state = encoding.encode_board(current_board)
            side_to_move = current_board.turn
            _, root = UCT_search(
                current_board,
                NUM_READS,
                chessnet,
                root,
                search_mode="selfplay",
            )
            policy = get_policy(root)
            root_q = float(root.total_value) / max(1.0, float(root.number_visits))
            selected_move = select_action_by_temperature(current_board, policy, search_mode="selfplay")
            decoded_move = encoding.decode_action(selected_move, current_board)

            current_ply = current_board.fullmove_number
            dataset.append([board_state, policy, side_to_move, root_q, current_ply])
            current_board.push(decoded_move)
            root = update_root_node(root, selected_move, current_board)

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
            moves_left = max(0.0, float(total_plies - current_ply)) / max(1.0, float(GAME_MOVE_LIMIT))
            dataset_with_values.append({
                "state": state,
                "policy": policy,
                "value": z_value,
                "q_value": q_value,
                "source": "selfplay",
                "policy_weight": 1.0,
                "value_weight": sp_value_weight,
                "moves_left": moves_left,
            })

        all_games.append(dataset_with_values)

        if (game_idx + 1) % 100 == 0 and (game_idx + 1) > resume_from:
            partial_path = save_as_npz(all_games, cpu, iteration, output_dir=output_dir,
                                       suffix=f"_partial_{game_idx + 1}")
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

    DIRICHLET_ALPHA = saved_alpha

    if all_games:
        path = save_as_npz(all_games, cpu, iteration, output_dir=output_dir)
        print(f"Saved {len(all_games)} games to {path}")

    sentinel_path = os.path.join(folder, f"_mcts_worker_{cpu}_done")
    with open(sentinel_path, "w") as sf:
        sf.write(f"{len(all_games)} games\n")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
