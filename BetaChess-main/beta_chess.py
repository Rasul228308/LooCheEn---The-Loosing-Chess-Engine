#!/usr/bin/env python

import gc
import json
import os
import pickle
import random
import time
from collections import Counter, defaultdict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

try:
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401
except ImportError:
    SummaryWriter = None  # type: ignore[assignment]

import encoding

matplotlib.use("Agg")

INPUT_CHANNELS = encoding.INPUT_CHANNELS
MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE
NUM_RESIDUAL_BLOCKS = 8
CONV_CHANNELS = 128
SE_CHANNELS = 16
POLICY_CHANNELS = 32
VALUE_FC_SIZE = 64
BATCH_SIZE = 64
PATIENCE = 32
PRINT_INTERVAL = 16
LEARNING_RATE = 0.002
LR_STEP_SIZE = 64
LR_GAMMA = 0.5
NUM_EPOCHS = 256
POLICY_LOSS_WEIGHT = 1.0
VALUE_LOSS_WEIGHT = 1.0
Q_LOSS_WEIGHT = 0.5
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 5
GRAD_CLIP_NORM = 1.0
MOVES_LEFT_LOSS_WEIGHT = 0.1
MOVES_LEFT_FC_SIZE = 64
LR_SCHEDULER = "cosine"
GRADIENT_ACCUMULATION_STEPS = 1
SAVE_LOSS_PLOT = False
USE_AMSGRAD = False
MAX_TRAIN_POSITIONS_AUTO = True
PROFILE_RESOURCES = False
CHECKPOINT_PREFIX = "current_net_trained8"
MAX_REPLAY_POSITIONS = 50000
MAX_TRAIN_POSITIONS = 150000
MAX_EXTERNAL_POSITIONS = 50000
HUMAN_DATA_DIR = "datasets/human_antichess"
BOOK_DATA_DIR = "datasets/book"
SOLVED_DATA_DIR = "datasets/solved"
LEGACY_DATA_DIR = "datasets/legacy_model"
STOCKFISH_DATA_DIR = "datasets/stockfish"
OPENING_BOOK_DATA_DIR = "datasets/opening_book"
SOURCE_FRACTION_LIMITS = {
    "lichess": 0.2,
    "book": 0.1,
    "solved": 0.1,
    "opening_book": 0.05,
}
SOURCE_WEIGHTS = {
    "selfplay": (1.0, 1.0, 1.0),
    "solved": (1.0, 1.0, 0.0),
    "book": (0.2, 0.0, 0.0),
    "lichess": (0.15, 0.0, 0.0),
    "opening_book": (0.0, 0.8, 0.0),
    "stockfish": (0.5, 0.5, 0.0),
    "unknown": (1.0, 1.0, 0.0),
}
PER_BATCH_SOURCE_QUOTAS = False
SOURCE_BATCH_QUOTAS = {}
AUGMENT_SYMMETRY = False
CURRICULUM_ENABLED = False
CURRICULUM_PHASES = []
CHECKPOINT_INTERVAL_EPOCHS = 0
LICHESS_EXHAUSTED_FLOOR = 0.02
MAX_LICHESS_SHARDS_PER_ITER = 8
LICHESS_WINDOW_RAM_AWARE = True
_FORCE_NUM_WORKERS = None
WATCHDOG_ENABLED = False
WATCHDOG_GPU_MAX_TEMP = 80
WATCHDOG_RAM_MAX_MB = 0
WATCHDOG_CPU_MAX_USAGE = 95
WATCHDOG_CONSECUTIVE_CHECKS = 2

_settings_loaded = False


def load_settings():
    global INPUT_CHANNELS, NUM_RESIDUAL_BLOCKS, BATCH_SIZE, PATIENCE, PRINT_INTERVAL
    global LEARNING_RATE, LR_STEP_SIZE, LR_GAMMA, NUM_EPOCHS, CONV_CHANNELS
    global SE_CHANNELS, POLICY_CHANNELS, VALUE_FC_SIZE, POLICY_LOSS_WEIGHT
    global VALUE_LOSS_WEIGHT, Q_LOSS_WEIGHT, MAX_REPLAY_POSITIONS, MAX_TRAIN_POSITIONS
    global \
        MAX_EXTERNAL_POSITIONS, \
        HUMAN_DATA_DIR, \
        BOOK_DATA_DIR, \
        SOLVED_DATA_DIR, \
        LEGACY_DATA_DIR, \
        STOCKFISH_DATA_DIR, \
        OPENING_BOOK_DATA_DIR
    global SOURCE_FRACTION_LIMITS, SOURCE_WEIGHTS, PER_BATCH_SOURCE_QUOTAS, SOURCE_BATCH_QUOTAS, AUGMENT_SYMMETRY
    global CURRICULUM_ENABLED, CURRICULUM_PHASES, CHECKPOINT_INTERVAL_EPOCHS
    global WEIGHT_DECAY, WARMUP_EPOCHS, GRAD_CLIP_NORM, MOVES_LEFT_LOSS_WEIGHT, MOVES_LEFT_FC_SIZE, LR_SCHEDULER
    global GRADIENT_ACCUMULATION_STEPS, SAVE_LOSS_PLOT, PROFILE_RESOURCES, USE_AMSGRAD
    global DEVICE_SETTING, _DEVICE
    global MAX_TRAIN_POSITIONS_AUTO, CHECKPOINT_PREFIX
    global LICHESS_EXHAUSTED_FLOOR
    global MAX_LICHESS_SHARDS_PER_ITER, LICHESS_WINDOW_RAM_AWARE
    global WATCHDOG_ENABLED, WATCHDOG_GPU_MAX_TEMP, WATCHDOG_RAM_MAX_MB
    global WATCHDOG_CPU_MAX_USAGE, WATCHDOG_CONSECUTIVE_CHECKS
    global _settings_loaded

    if _settings_loaded:
        return
    _settings_loaded = True

    from config import load_config

    cfg = load_config()
    t = cfg.training
    d = cfg.data
    g = cfg.general
    wd = cfg.watchdog

    DEVICE_SETTING = str(g.device)
    global _DEVICE
    _DEVICE = get_best_available_device(DEVICE_SETTING)
    PROFILE_RESOURCES = bool(g.profile_resources)
    INPUT_CHANNELS = int(t.input_channels)
    NUM_RESIDUAL_BLOCKS = int(t.num_residual_blocks)
    BATCH_SIZE = int(t.batch_size)
    PATIENCE = int(t.patience)
    PRINT_INTERVAL = int(t.print_interval)
    LEARNING_RATE = float(t.learning_rate)
    LR_STEP_SIZE = int(t.lr_step_size)
    LR_GAMMA = float(t.lr_gamma)
    NUM_EPOCHS = int(t.num_epochs)
    CONV_CHANNELS = int(t.conv_channels)
    SE_CHANNELS = int(t.se_channels)
    POLICY_CHANNELS = int(t.policy_channels)
    VALUE_FC_SIZE = int(t.value_fc_size)
    POLICY_LOSS_WEIGHT = float(t.policy_loss_weight)
    VALUE_LOSS_WEIGHT = float(t.value_loss_weight)
    Q_LOSS_WEIGHT = float(t.q_loss_weight)
    MOVES_LEFT_LOSS_WEIGHT = float(t.moves_left_loss_weight)
    MOVES_LEFT_FC_SIZE = int(t.moves_left_fc_size)
    WEIGHT_DECAY = float(t.weight_decay)
    WARMUP_EPOCHS = int(t.warmup_epochs)
    GRAD_CLIP_NORM = float(t.grad_clip_norm)
    LR_SCHEDULER = str(t.lr_scheduler)
    GRADIENT_ACCUMULATION_STEPS = int(t.gradient_accumulation_steps)
    SAVE_LOSS_PLOT = bool(t.save_loss_plot)
    USE_AMSGRAD = bool(t.use_amsgrad)
    MAX_TRAIN_POSITIONS_AUTO = bool(t.max_train_positions_auto)
    MAX_REPLAY_POSITIONS = int(t.max_replay_positions)
    MAX_TRAIN_POSITIONS = int(t.max_train_positions)
    MAX_EXTERNAL_POSITIONS = int(d.max_external_positions)
    HUMAN_DATA_DIR = str(d.human_data_dir)
    BOOK_DATA_DIR = str(d.book_data_dir)
    SOLVED_DATA_DIR = str(d.solved_data_dir)
    LEGACY_DATA_DIR = str(d.legacy_data_dir)
    OPENING_BOOK_DATA_DIR = str(d.opening_book_data_dir)
    STOCKFISH_DATA_DIR = str(d.stockfish_data_dir)
    SOURCE_FRACTION_LIMITS = {
        "lichess": float(d.max_lichess_fraction),
        "book": float(d.max_book_fraction),
        "solved": float(d.max_solved_fraction),
        "stockfish": float(d.max_stockfish_fraction),
        "legacy": float(d.max_legacy_fraction),
        "opening_book": float(d.max_opening_book_fraction),
    }
    SOURCE_WEIGHTS = {
        "selfplay": (
            float(d.selfplay_policy_weight),
            float(d.selfplay_value_weight),
            float(getattr(d, "selfplay_moves_left_weight", 1.0)),
        ),
        "solved": (
            float(d.solved_policy_weight),
            float(d.solved_value_weight),
            float(getattr(d, "solved_moves_left_weight", 0.0)),
        ),
        "book": (
            float(d.book_policy_weight),
            float(d.book_value_weight),
            float(getattr(d, "book_moves_left_weight", 0.0)),
        ),
        "lichess": (
            float(d.lichess_policy_weight),
            float(d.lichess_value_weight),
            float(getattr(d, "lichess_moves_left_weight", 0.0)),
        ),
        "stockfish": (
            float(d.stockfish_policy_weight),
            float(d.stockfish_value_weight),
            float(getattr(d, "stockfish_moves_left_weight", 0.0)),
        ),
        "legacy": (
            float(d.legacy_policy_weight),
            float(d.legacy_value_weight),
            float(d.legacy_moves_left_weight),
        ),
        "opening_book": (
            float(d.opening_book_policy_weight),
            float(d.opening_book_value_weight),
            float(getattr(d, "opening_book_moves_left_weight", 0.0)),
        ),
        "unknown": (
            float(d.unknown_policy_weight),
            float(d.unknown_value_weight),
            float(getattr(d, "unknown_moves_left_weight", 0.0)),
        ),
    }
    PER_BATCH_SOURCE_QUOTAS = bool(d.per_batch_source_quotas)
    SOURCE_BATCH_QUOTAS = d.source_batch_quotas
    AUGMENT_SYMMETRY = bool(d.augment_symmetry)

    CURRICULUM_ENABLED = bool(d.curriculum_enabled)
    CURRICULUM_PHASES = d.curriculum_phases
    LICHESS_EXHAUSTED_FLOOR = float(d.lichess_exhausted_floor)
    MAX_LICHESS_SHARDS_PER_ITER = int(d.max_lichess_shards_per_iter)
    LICHESS_WINDOW_RAM_AWARE = bool(d.lichess_window_ram_aware)

    WATCHDOG_ENABLED = bool(wd.enabled)
    WATCHDOG_GPU_MAX_TEMP = int(wd.gpu_max_temp_c)
    WATCHDOG_RAM_MAX_MB = int(wd.ram_max_mb)
    WATCHDOG_CPU_MAX_USAGE = int(wd.cpu_max_usage_pct)
    WATCHDOG_CONSECUTIVE_CHECKS = int(wd.consecutive_checks)

    CHECKPOINT_INTERVAL_EPOCHS = int(t.checkpoint_interval_epochs)
    CHECKPOINT_PREFIX = f"current_net_b{NUM_RESIDUAL_BLOCKS}c{CONV_CHANNELS}"

    if INPUT_CHANNELS != encoding.INPUT_CHANNELS:
        raise ValueError(
            f"settings.json training.input_channels={INPUT_CHANNELS} does not match "
            f"encoding.INPUT_CHANNELS={encoding.INPUT_CHANNELS}"
        )

    print("Loaded training settings")
    print(f"INPUT_CHANNELS: {INPUT_CHANNELS}")
    print(f"NUM_RESIDUAL_BLOCKS: {NUM_RESIDUAL_BLOCKS}")
    print(f"CONV_CHANNELS: {CONV_CHANNELS}")
    print(f"SE_CHANNELS: {SE_CHANNELS}")
    print(f"POLICY_CHANNELS: {POLICY_CHANNELS}")
    print(f"VALUE_FC_SIZE: {VALUE_FC_SIZE}")
    print(f"POLICY_LOSS_WEIGHT: {POLICY_LOSS_WEIGHT}")
    print(f"VALUE_LOSS_WEIGHT: {VALUE_LOSS_WEIGHT}")
    print(f"Q_LOSS_WEIGHT: {Q_LOSS_WEIGHT}")
    print(f"MOVES_LEFT_LOSS_WEIGHT: {MOVES_LEFT_LOSS_WEIGHT}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"LEARNING_RATE: {LEARNING_RATE}")
    print(f"WEIGHT_DECAY: {WEIGHT_DECAY}")
    print(f"WARMUP_EPOCHS: {WARMUP_EPOCHS}")
    print(f"GRAD_CLIP_NORM: {GRAD_CLIP_NORM}")
    print(f"LR_SCHEDULER: {LR_SCHEDULER}")
    print(f"GRADIENT_ACCUMULATION_STEPS: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"SAVE_LOSS_PLOT: {SAVE_LOSS_PLOT}")
    print(f"NUM_EPOCHS: {NUM_EPOCHS}")
    print(f"MAX_REPLAY_POSITIONS: {MAX_REPLAY_POSITIONS}")
    print(f"MAX_TRAIN_POSITIONS: {MAX_TRAIN_POSITIONS}")
    print(f"MAX_EXTERNAL_POSITIONS: {MAX_EXTERNAL_POSITIONS}")
    print(
        f"EXTERNAL_DATA_DIRS: lichess={HUMAN_DATA_DIR}, "
        f"stockfish={STOCKFISH_DATA_DIR}, "
        f"book={BOOK_DATA_DIR}, solved={SOLVED_DATA_DIR}"
    )
    print(f"SOURCE_FRACTION_LIMITS: {SOURCE_FRACTION_LIMITS}")
    print(f"SOURCE_WEIGHTS: {SOURCE_WEIGHTS}")
    if WATCHDOG_ENABLED:
        limits = []
        if WATCHDOG_GPU_MAX_TEMP > 0:
            limits.append(f"GPU>{WATCHDOG_GPU_MAX_TEMP}C")
        if WATCHDOG_RAM_MAX_MB > 0:
            limits.append(f"RAM>{WATCHDOG_RAM_MAX_MB}MB")
    if WATCHDOG_CPU_MAX_USAGE < 100:
        limits.append(f"CPU>{WATCHDOG_CPU_MAX_USAGE}%")
    print(f"WATCHDOG: {' '.join(limits)} after {WATCHDOG_CONSECUTIVE_CHECKS} consecutive checks")


def get_model_config():
    return {
        "input_channels": INPUT_CHANNELS,
        "move_representation_size": MOVE_REPRESENTATION_SIZE,
        "num_residual_blocks": NUM_RESIDUAL_BLOCKS,
        "conv_channels": CONV_CHANNELS,
        "se_channels": SE_CHANNELS,
        "policy_channels": POLICY_CHANNELS,
        "value_fc_size": VALUE_FC_SIZE,
        "moves_left_fc_size": MOVES_LEFT_FC_SIZE,
        "value_head": "wdl",
        "policy_head": "conv_8x8x73",
    }


_DEVICE = None
DEVICE_SETTING = "auto"


def get_best_available_device(device_setting="auto"):
    if device_setting not in ("auto", ""):
        requested = torch.device(device_setting)
        if requested.type == "cuda" and not torch.cuda.is_available():
            print("CUDA requested but not available; falling back to CPU")
            return torch.device("cpu")
        if requested.type == "cuda":
            vram = torch.cuda.get_device_properties(requested.index or 0).total_memory / (1024**3)
            print(f"Using {requested} ({vram:.1f}GB VRAM)")
        return requested
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram > 1.0:
            print(f"Auto-detected CUDA ({vram:.1f}GB VRAM)")
            return torch.device("cuda")
        print(f"CUDA available but only {vram:.1f}GB VRAM; using CPU")
    return torch.device("cpu")


def get_device(cfg=None):
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    if cfg is not None:
        _DEVICE = get_best_available_device(cfg.general.device)
    else:
        _DEVICE = get_best_available_device(DEVICE_SETTING)
    return _DEVICE


DEVICE = get_device()


def compile_model(net, mode="reduce-overhead"):
    """Compile a ChessNet. Returns compiled module or original on failure."""
    if not hasattr(torch, "compile"):
        print("torch.compile is unavailable in this PyTorch build; keeping eager model")
        return net
    try:
        compiled = torch.compile(net, mode=mode)
    except Exception as exc:
        print(f"torch.compile failed during setup: {exc}; keeping eager model")
        return net
    try:
        with torch.inference_mode():
            dummy = torch.randn(1, INPUT_CHANNELS, 8, 8, device=next(net.parameters()).device)
            compiled(dummy)
    except Exception as exc:
        print(f"compiled model failed warm-up; falling back to eager: {exc}")
        return net
    return compiled


class BoardData(Dataset):
    def __init__(self, dataset, augment_symmetry=False):
        self.X = dataset[:, 0]
        self.y_p = dataset[:, 1]
        self.y_v = dataset[:, 2]
        self.y_q = dataset[:, 3]
        self.policy_weights = dataset[:, 4]
        self.value_weights = dataset[:, 5]
        self.sources = dataset[:, 6]
        self.moves_left = dataset[:, 7]
        self.augment_symmetry = augment_symmetry

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        state_raw = np.asarray(self.X[idx], dtype=np.float32)
        policy = np.asarray(self.y_p[idx], dtype=np.float32)
        value = np.float32(self.y_v[idx])
        q_value = np.float32(self.y_q[idx])
        policy_weight = np.float32(self.policy_weights[idx])
        value_weight = np.float32(self.value_weights[idx])
        source = str(self.sources[idx])
        moves_left = np.float32(self.moves_left[idx])

        if self.augment_symmetry and random.random() < 0.5:
            flipped_state = encoding.flip_board_lr(state_raw)
            policy = encoding.flip_policy_lr(state_raw, policy)
            state_raw = flipped_state

        state = np.ascontiguousarray(state_raw.transpose(2, 0, 1))
        return state, policy, value, q_value, policy_weight, value_weight, source, moves_left

    def source_counts(self):
        return Counter(str(source) for source in self.sources)


class SourceQuotaBatchSampler:
    def __init__(self, dataset, batch_size, source_quotas):
        self.batch_size = batch_size
        self.source_indices = defaultdict(list)
        for idx, source in enumerate(dataset.sources):
            self.source_indices[str(source)].append(idx)
        self.quotas = {}
        for src, val in source_quotas.items():
            if isinstance(val, float):
                self.quotas[str(src)] = int(val * batch_size)
            else:
                self.quotas[str(src)] = int(val)
        self.quota_sources = set(self.quotas.keys())
        total = sum(len(v) for v in self.source_indices.values())
        self._num_batches = max(1, (total + batch_size - 1) // batch_size)

    def __len__(self):
        return self._num_batches

    def __iter__(self):
        import random

        pools = {s: list(idxs) for s, idxs in self.source_indices.items()}
        for s in pools:
            random.shuffle(pools[s])
        ptrs = dict.fromkeys(pools, 0)
        for src in self.quota_sources:
            if src not in ptrs:
                ptrs[src] = 0
        total_available = sum(len(v) for v in pools.values())
        emitted = 0
        consumed_set = set()
        while emitted < total_available:
            batch = []
            for src, max_count in self.quotas.items():
                pool = pools.get(src, [])
                available = [idx for idx in pool if idx not in consumed_set]
                avail = min(max_count, len(available))
                take_now = available[:avail]
                batch.extend(take_now)
                consumed_set.update(take_now)
            needed = self.batch_size - len(batch)
            if needed > 0:
                remaining = []
                for _src, pool in pools.items():
                    for idx in pool:
                        if idx not in consumed_set:
                            remaining.append(idx)
                take = remaining if len(remaining) <= needed else random.sample(remaining, needed)
                batch.extend(take)
                consumed_set.update(take)
            random.shuffle(batch)
            if batch:
                yield batch
                emitted += len(batch)


class ConvBlock(nn.Module):
    def __init__(self, input_channels=None, conv_channels=None):
        super().__init__()
        in_ch = input_channels if input_channels is not None else INPUT_CHANNELS
        conv_ch = conv_channels if conv_channels is not None else CONV_CHANNELS
        self._in_ch = in_ch
        self.conv = nn.Conv2d(in_ch, conv_ch, 3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(conv_ch)

    def forward(self, x):
        x = x.view(-1, self._in_ch, 8, 8)
        return F.relu(self.bn(self.conv(x)))


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, se_channels):
        super().__init__()
        self.fc1 = nn.Linear(channels, se_channels)
        self.fc2 = nn.Linear(se_channels, channels * 2)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        se = F.relu(self.fc1(pooled))
        scale, bias = self.fc2(se).chunk(2, dim=1)
        scale = torch.sigmoid(scale).view(-1, x.size(1), 1, 1)
        bias = bias.view(-1, x.size(1), 1, 1)
        return (scale * x) + bias


class ResBlock(nn.Module):
    def __init__(self, channels, se_channels=None):
        super().__init__()
        se_ch = se_channels if se_channels is not None else SE_CHANNELS
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(0.15)
        self.se = SqueezeExcitation(channels, se_ch) if se_ch > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.drop(out)
        out = self.se(out)
        out = out + residual
        return F.relu(out)


class OutBlock(nn.Module):
    def __init__(self, conv_channels=None, policy_channels=None, value_fc_size=None, moves_left_fc_size=None):
        super().__init__()
        conv_ch = conv_channels if conv_channels is not None else CONV_CHANNELS
        pol_ch = policy_channels if policy_channels is not None else POLICY_CHANNELS
        v_fc = value_fc_size if value_fc_size is not None else VALUE_FC_SIZE
        ml_fc = moves_left_fc_size if moves_left_fc_size is not None else MOVES_LEFT_FC_SIZE

        self.policy_conv1 = nn.Conv2d(conv_ch, pol_ch, kernel_size=3, padding=1)
        self.policy_bn1 = nn.BatchNorm2d(pol_ch)
        self.policy_drop = nn.Dropout2d(0.1)
        self.policy_conv2 = nn.Conv2d(pol_ch, 73, kernel_size=1)

        self.value_conv = nn.Conv2d(conv_ch, 32, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, v_fc)
        self.value_drop = nn.Dropout(0.1)
        self.value_fc2 = nn.Linear(v_fc, 3)

        self.moves_left_conv = nn.Conv2d(conv_ch, 32, kernel_size=1)
        self.moves_left_bn = nn.BatchNorm2d(32)
        self.moves_left_fc1 = nn.Linear(32 * 8 * 8, ml_fc)
        self.moves_left_drop = nn.Dropout(0.1)
        self.moves_left_fc2 = nn.Linear(ml_fc, 1)

    def forward(self, x):
        policy = F.relu(self.policy_bn1(self.policy_conv1(x)))
        policy = self.policy_drop(policy)
        policy = self.policy_conv2(policy)
        policy = policy.permute(0, 2, 3, 1).contiguous()
        policy = policy.view(-1, MOVE_REPRESENTATION_SIZE)
        policy = F.softmax(policy, dim=1)

        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.reshape(-1, 32 * 8 * 8)
        value = F.relu(self.value_fc1(value))
        value = self.value_drop(value)
        value = F.softmax(self.value_fc2(value), dim=1)

        moves_left = F.relu(self.moves_left_bn(self.moves_left_conv(x)))
        moves_left = moves_left.reshape(-1, 32 * 8 * 8)
        moves_left = F.relu(self.moves_left_fc1(moves_left))
        moves_left = self.moves_left_drop(moves_left)
        moves_left = self.moves_left_fc2(moves_left)
        moves_left = torch.sigmoid(moves_left)

        return policy, value, moves_left


class ChessNet(nn.Module):
    def __init__(
        self,
        input_channels=None,
        num_residual_blocks=None,
        conv_channels=None,
        se_channels=None,
        policy_channels=None,
        value_fc_size=None,
        moves_left_fc_size=None,
    ):
        load_settings()
        super().__init__()
        in_ch = input_channels if input_channels is not None else INPUT_CHANNELS
        nr = num_residual_blocks if num_residual_blocks is not None else NUM_RESIDUAL_BLOCKS
        conv_ch = conv_channels if conv_channels is not None else CONV_CHANNELS
        se_ch = se_channels if se_channels is not None else SE_CHANNELS
        pol_ch = policy_channels if policy_channels is not None else POLICY_CHANNELS
        v_fc = value_fc_size if value_fc_size is not None else VALUE_FC_SIZE
        ml_fc = moves_left_fc_size if moves_left_fc_size is not None else MOVES_LEFT_FC_SIZE

        self.conv = ConvBlock(input_channels=in_ch, conv_channels=conv_ch)
        self.res_blocks = nn.ModuleList([ResBlock(conv_ch, se_channels=se_ch) for _ in range(nr)])
        self.outblock = OutBlock(
            conv_channels=conv_ch, policy_channels=pol_ch, value_fc_size=v_fc, moves_left_fc_size=ml_fc
        )

    def forward(self, x):
        x = self.conv(x)
        for block in self.res_blocks:
            x = block(x)
        return self.outblock(x)


def scalar_value_to_wdl(value):
    value = value.view(-1)
    target = torch.empty((value.shape[0], 3), device=value.device, dtype=torch.float32)
    target[:, 0] = (value > 0.5).float()
    target[:, 2] = (value < -0.5).float()
    target[:, 1] = 1.0 - target[:, 0] - target[:, 2]
    return target


def wdl_to_q(value_output):
    if value_output.ndim == 1:
        value_output = value_output.view(1, -1)
    if value_output.shape[-1] == 3:
        return value_output[..., 0] - value_output[..., 2]
    return value_output.view(-1)


def get_q_loss_weight(iteration):
    if iteration <= 3:
        return min(0.1, Q_LOSS_WEIGHT)
    elif iteration <= 8:
        return min(0.25, Q_LOSS_WEIGHT)
    elif iteration <= 15:
        return min(0.4, Q_LOSS_WEIGHT)
    else:
        return Q_LOSS_WEIGHT


class ChessLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        target_value,
        value_pred,
        target_policy,
        policy_pred,
        policy_weight=None,
        value_weight=None,
        target_moves_left=None,
        moves_left_pred=None,
        moves_left_weight=None,
        return_parts=False,
    ):
        policy_pred = policy_pred.clamp_min(1e-8)
        value_pred = value_pred.clamp_min(1e-8)

        policy_error = -(target_policy.float() * policy_pred.log()).sum(dim=1)
        target_wdl = scalar_value_to_wdl(target_value.float())
        value_error = -(target_wdl * value_pred.log()).sum(dim=1)
        policy_weight = torch.ones_like(policy_error) if policy_weight is None else policy_weight.float().view(-1)
        value_weight = torch.ones_like(value_error) if value_weight is None else value_weight.float().view(-1)

        policy_component = POLICY_LOSS_WEIGHT * policy_weight * policy_error
        value_component = VALUE_LOSS_WEIGHT * value_weight * value_error

        if target_moves_left is not None and moves_left_pred is not None:
            valid = ~torch.isnan(target_moves_left)
            if valid.any():
                ml_error = F.smooth_l1_loss(
                    moves_left_pred.view(-1)[valid],
                    target_moves_left.view(-1)[valid],
                    reduction="none",
                )
                if moves_left_weight is None:
                    moves_left_weight = torch.ones_like(ml_error)
                else:
                    moves_left_weight = moves_left_weight.float().view(-1)[valid]
                moves_left_component = MOVES_LEFT_LOSS_WEIGHT * moves_left_weight * ml_error
            else:
                moves_left_component = torch.zeros(1, device=value_pred.device)
        else:
            moves_left_component = torch.zeros(1, device=value_pred.device)

        total_error = (policy_component + value_component + moves_left_component).mean()
        if return_parts:
            return (
                total_error,
                policy_component.mean(),
                value_component.mean(),
                moves_left_component.mean(),
            )
        return total_error


def _source_weights(source, cfg=None):
    source = str(source or "unknown").lower()
    if cfg is not None and source in cfg.data._phase_source_weights:
        return cfg.data._phase_source_weights[source]
    if cfg is None:
        from config import load_config

        cfg = load_config()
        if source in cfg.data._phase_source_weights:
            return cfg.data._phase_source_weights[source]
    pw, vw, mw = SOURCE_WEIGHTS.get(source, SOURCE_WEIGHTS["unknown"])
    return pw, vw, mw


def _one_hot_policy(move_index):
    move_index = int(move_index)
    if move_index < 0 or move_index >= MOVE_REPRESENTATION_SIZE:
        raise ValueError(f"move index {move_index} outside policy range")
    policy = np.zeros(MOVE_REPRESENTATION_SIZE, dtype=np.float32)
    policy[move_index] = 1.0
    return policy


def _coerce_policy(policy_like):
    if np.isscalar(policy_like):
        return _one_hot_policy(policy_like)

    policy = np.asarray(policy_like)
    if policy.shape == ():
        return _one_hot_policy(policy.item())
    if policy.shape == (1,):
        return _one_hot_policy(policy[0])
    if policy.shape == (MOVE_REPRESENTATION_SIZE,):
        return policy.astype(np.float32)

    raise ValueError(f"unsupported policy shape {policy.shape}")


def _coerce_dict_row(row):
    state = np.asarray(row.get("state"))
    if state.shape != (8, 8, INPUT_CHANNELS):
        return None

    if "policy" in row:
        policy = _coerce_policy(row["policy"])
    elif "move" in row:
        policy = _coerce_policy(row["move"])
    elif "move_index" in row:
        policy = _coerce_policy(row["move_index"])
    elif "policy_or_move" in row:
        policy = _coerce_policy(row["policy_or_move"])
    else:
        return None

    has_value = "value" in row
    value = float(row.get("value", 0.0))
    q_value = float(row.get("q_value", value))
    source = str(row.get("source", "selfplay")).lower()
    policy_weight, value_weight, moves_left_weight = _source_weights(source)

    if "weight" in row:
        policy_weight = float(row["weight"])
        value_weight = float(row["weight"])
    if "policy_weight" in row:
        policy_weight = float(row["policy_weight"])
    if "value_weight" in row:
        value_weight = float(row["value_weight"])
    if not has_value:
        value_weight = 0.0

    moves_left = float(row.get("moves_left", float("nan")))

    return [
        state.astype(np.float32),
        policy.astype(np.float32),
        value,
        q_value,
        policy_weight,
        value_weight,
        source,
        moves_left,
    ]


def _coerce_sequence_row(row):
    if len(row) < 3:
        return None

    state = np.asarray(row[0])
    if state.shape != (8, 8, INPUT_CHANNELS):
        return None

    policy = _coerce_policy(row[1])
    value = float(row[2])
    source = "selfplay"
    explicit_weight = None
    policy_weight = None
    value_weight = None

    if len(row) >= 4:
        if isinstance(row[3], str):
            source = row[3].lower()
        elif np.isscalar(row[3]):
            explicit_weight = float(row[3])

    if len(row) >= 5:
        if isinstance(row[4], str):
            source = row[4].lower()
        elif np.isscalar(row[4]):
            if isinstance(row[3], str):
                explicit_weight = float(row[4])
            else:
                policy_weight = float(row[4])

    if len(row) >= 6 and np.isscalar(row[5]):
        value_weight = float(row[5])

    q_value = value

    source_policy_weight, source_value_weight, _ = _source_weights(source)
    if explicit_weight is not None:
        source_policy_weight = explicit_weight
        source_value_weight = explicit_weight
    if policy_weight is not None:
        source_policy_weight = policy_weight
    if value_weight is not None:
        source_value_weight = value_weight

    return [
        state.astype(np.float32),
        policy.astype(np.float32),
        value,
        q_value,
        source_policy_weight,
        source_value_weight,
        source,
        float("nan"),
    ]


def _coerce_dataset_rows(dataset):
    rows = []
    for row in dataset:
        try:
            coerced = _coerce_dict_row(row) if isinstance(row, dict) else _coerce_sequence_row(row)
        except (TypeError, ValueError):
            coerced = None
        if coerced is not None:
            rows.append(coerced)
    return rows


def describe_rows(rows, label):
    counts = Counter()
    policy_weight_sums = defaultdict(float)
    value_weight_sums = defaultdict(float)
    for row in rows:
        source = str(row[6])
        counts[source] += 1
        policy_weight_sums[source] += float(row[4])
        value_weight_sums[source] += float(row[5])

    if not counts:
        print(f"{label}: no compatible rows")
        return

    print(f"{label}: {len(rows)} compatible rows")
    for source in sorted(counts):
        print(
            f"  {source}: count={counts[source]}, "
            f"policy_weight_sum={policy_weight_sums[source]:.2f}, "
            f"value_weight_sum={value_weight_sums[source]:.2f}"
        )


def _iter_shard_files(folder):
    if not folder or not os.path.isdir(folder):
        return []

    supported = (".pkl", ".pickle", ".npz")
    files = []
    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            if filename.lower().endswith(supported):
                files.append(os.path.join(root, filename))
    return sorted(files)


def _apply_fallback_source(raw_rows, fallback_source):
    rows = []
    for row in raw_rows:
        if isinstance(row, dict):
            copied = dict(row)
            copied.setdefault("source", fallback_source)
            rows.append(copied)
        else:
            try:
                if len(row) == 3:
                    rows.append(list(row) + [fallback_source])
                else:
                    rows.append(row)
            except TypeError:
                rows.append(row)
    return rows


def _rows_from_npz(path, fallback_source):
    rows = []
    with np.load(path, allow_pickle=True, encoding="latin1") as shard:
        if "rows" in shard:
            raw_rows = _apply_fallback_source(shard["rows"].tolist(), fallback_source)
            return _coerce_dataset_rows(raw_rows)

        if "states" not in shard:
            return []

        states = shard["states"]
        if "policies" in shard:
            policies_or_moves = shard["policies"]
        elif "moves" in shard:
            policies_or_moves = shard["moves"]
        elif "move_indices" in shard:
            policies_or_moves = shard["move_indices"]
        else:
            return []

        values = shard["values"] if "values" in shard else np.zeros(len(states))
        sources = shard["sources"] if "sources" in shard else np.full(len(states), fallback_source, dtype=object)
        q_values = shard.get("q_values", None)
        moves_left_arr = shard.get("moves_left", None)
        policy_weights = shard.get("policy_weights", None)
        value_weights = shard.get("value_weights", None)

        spw, svw, smw = _source_weights(fallback_source)
        for idx in range(len(states)):
            policy = _coerce_policy(policies_or_moves[idx])
            val = float(values[idx])
            q_v = float(q_values[idx]) if q_values is not None else val
            ml = float(moves_left_arr[idx]) if moves_left_arr is not None else float("nan")
            src = str(sources[idx])
            pw = float(policy_weights[idx]) if policy_weights is not None else spw
            vw = float(value_weights[idx]) if value_weights is not None else svw
            rows.append(
                [
                    np.asarray(states[idx], dtype=np.float32),
                    policy.astype(np.float32),
                    val,
                    q_v,
                    pw,
                    vw,
                    src,
                    ml,
                ]
            )

    return rows


def _load_training_shard(path, fallback_source):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".npz":
        return _rows_from_npz(path, fallback_source)

    with open(path, "rb") as pickle_in:
        raw_rows = _apply_fallback_source(pickle.load(pickle_in), fallback_source)
        return _coerce_dataset_rows(raw_rows)


def _load_lichess_shard_state():
    if not HUMAN_DATA_DIR or not os.path.isdir(HUMAN_DATA_DIR):
        return None
    state_path = os.path.join(HUMAN_DATA_DIR, "_shard_state.json")
    if os.path.exists(state_path):
        try:
            with open(state_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, KeyError):
            print(f"[ShardState] corrupt state file at {state_path}, reinitializing")
            os.remove(state_path)
    files = _iter_shard_files(HUMAN_DATA_DIR)
    if not files:
        return None
    total = len(files)
    order = list(range(total))
    random.shuffle(order)
    state = {
        "total_shards": total,
        "consumed_shards": 0,
        "shard_order": order,
        "fully_consumed": False,
    }
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w") as f:
        json.dump(state, f)
    return state


def _save_lichess_shard_state(state):
    if not HUMAN_DATA_DIR:
        return
    state_path = os.path.join(HUMAN_DATA_DIR, "_shard_state.json")
    with open(state_path, "w") as f:
        json.dump(state, f)


def _ram_safe_lichess_shards(cfg=None):
    _ram_aware = LICHESS_WINDOW_RAM_AWARE if cfg is None else cfg.data.lichess_window_ram_aware
    _max_shards = MAX_LICHESS_SHARDS_PER_ITER if cfg is None else cfg.data.max_lichess_shards_per_iter
    if not _ram_aware:
        return _max_shards
    try:
        import psutil

        free_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
        safe_for_lichess_mb = free_ram_mb * 0.5
        max_shards = max(8, min(_max_shards, int(safe_for_lichess_mb)))
        return max_shards
    except ImportError:
        return _max_shards


def load_external_training_rows(cfg=None):
    if cfg is not None:
        d = cfg.data
        _human = d.human_data_dir
        _stockfish = d.stockfish_data_dir
        _book = d.book_data_dir
        _solved = d.solved_data_dir
        _legacy = d.legacy_data_dir
        _opening = d.opening_book_data_dir
        _max_ext = d.max_external_positions
        _window_aware = d.lichess_window_ram_aware
    else:
        _human = HUMAN_DATA_DIR
        _stockfish = STOCKFISH_DATA_DIR
        _book = BOOK_DATA_DIR
        _solved = SOLVED_DATA_DIR
        _legacy = LEGACY_DATA_DIR
        _opening = OPENING_BOOK_DATA_DIR
        _max_ext = MAX_EXTERNAL_POSITIONS
        _window_aware = LICHESS_WINDOW_RAM_AWARE

    source_dirs = [
        ("lichess", _human),
        ("stockfish", _stockfish),
        ("book", _book),
        ("solved", _solved),
        ("legacy", _legacy),
        ("opening_book", _opening),
    ]
    loaded_rows = []
    loaded_files = 0
    lichess_exhausted = False

    for source, folder in source_dirs:
        files = _iter_shard_files(folder)
        if not files:
            continue

        if source == "lichess":
            state = _load_lichess_shard_state()
            if state is None:
                continue
            total = state["total_shards"]
            order = state["shard_order"]
            consumed = state["consumed_shards"]
            if cfg is not None:
                window_size = max(1, min(_ram_safe_lichess_shards(cfg=cfg), total))
            else:
                window_size = max(1, min(_ram_safe_lichess_shards(), total))
            if consumed >= total:
                state["fully_consumed"] = True
            window_start = consumed % total
            window_end = min(window_start + window_size, total)
            selected_indices = order[window_start:window_end]
            selected_files = [files[i] for i in selected_indices]
            state["consumed_shards"] += len(selected_indices)
            if state["consumed_shards"] >= total and not state["fully_consumed"]:
                state["fully_consumed"] = True
            _save_lichess_shard_state(state)
            lichess_exhausted = state["fully_consumed"]
            print(
                f"loading {len(selected_files)}/{total} {source} shard files from {folder} (window={window_size}, RAM-aware={_window_aware})"
            )
            for path in selected_files:
                try:
                    shard_rows = _load_training_shard(path, source)
                    loaded_rows.extend(shard_rows)
                    loaded_files += 1
                    loaded_rows = _cap_rows(loaded_rows, _max_ext)
                    gc.collect()
                except Exception as exc:
                    print(f"Error loading external shard {path}: {exc}")
            continue

        print(f"loading {len(files)} {source} shard files from {folder}")
        for path in files:
            try:
                shard_rows = _load_training_shard(path, source)
                loaded_rows.extend(shard_rows)
                loaded_files += 1
                loaded_rows = _cap_rows(loaded_rows, _max_ext)
                gc.collect()
            except Exception as exc:
                print(f"Error loading external shard {path}: {exc}")

    print(f"loaded {loaded_files} external shard files")
    loaded_rows = _cap_rows(loaded_rows, _max_ext)
    describe_rows(loaded_rows, "external training data")
    return loaded_rows, lichess_exhausted


def apply_source_fraction_limits(rows, fraction_limits=None):
    if not rows:
        return rows

    if fraction_limits is None:
        fraction_limits = SOURCE_FRACTION_LIMITS

    kept = list(rows)
    for source, limit in fraction_limits.items():
        if limit >= 1.0:
            continue
        if limit <= 0.0:
            kept = [row for row in kept if str(row[6]) != source]
            continue

        while kept:
            total = len(kept)
            source_indices = [i for i, row in enumerate(kept) if str(row[6]) == source]
            max_source_rows = int(limit * total)
            if len(source_indices) <= max_source_rows:
                break

            keep_set = set(random.sample(source_indices, max_source_rows))
            kept = [row for i, row in enumerate(kept) if str(row[6]) != source or i in keep_set]

    return kept


def _cap_rows(rows, limit):
    if limit <= 0 or len(rows) <= limit:
        return rows
    return random.sample(rows, limit)


def get_curriculum_fraction_limits(iteration, lichess_exhausted=False):
    if not CURRICULUM_ENABLED or not CURRICULUM_PHASES:
        return SOURCE_FRACTION_LIMITS

    iteration = int(iteration)
    for phase in CURRICULUM_PHASES:
        start = int(phase.get("start_iter", 0))
        end = int(phase.get("end_iter", 999999))
        if start <= iteration < end:
            limits = {
                "lichess": float(phase.get("max_lichess", SOURCE_FRACTION_LIMITS.get("lichess", 0.2))),
                "book": float(phase.get("max_book", SOURCE_FRACTION_LIMITS.get("book", 0.1))),
                "solved": float(phase.get("max_solved", SOURCE_FRACTION_LIMITS.get("solved", 0.1))),
                "stockfish": float(phase.get("max_stockfish", SOURCE_FRACTION_LIMITS.get("stockfish", 0.5))),
                "legacy": float(phase.get("max_legacy", SOURCE_FRACTION_LIMITS.get("legacy", 0.3))),
                "opening_book": float(phase.get("max_opening_book", SOURCE_FRACTION_LIMITS.get("opening_book", 0.05))),
            }
            if "lichess_decay_per_iter" in phase:
                decay = float(phase["lichess_decay_per_iter"])
                limits["lichess"] = max(0.0, limits["lichess"] - decay * (iteration - start))
            if "stockfish_decay_per_iter" in phase:
                decay = float(phase["stockfish_decay_per_iter"])
                limits["stockfish"] = max(0.0, limits["stockfish"] - decay * (iteration - start))
            if lichess_exhausted and limits["lichess"] > LICHESS_EXHAUSTED_FLOOR:
                limits["lichess"] = LICHESS_EXHAUSTED_FLOOR
                print(f"[Curriculum] iter {iteration}: lichess exhausted, floor={LICHESS_EXHAUSTED_FLOOR}")
            print(f"[Curriculum] iter {iteration} phase {start}-{end}: limits={limits}")
            return limits

    return SOURCE_FRACTION_LIMITS


def _find_curriculum_phase(iteration):
    if not CURRICULUM_ENABLED or not CURRICULUM_PHASES:
        return None
    iteration = int(iteration)
    for phase in CURRICULUM_PHASES:
        start = int(phase.get("start_iter", 0))
        end = int(phase.get("end_iter", 999999))
        if start <= iteration < end:
            return phase
    return None


def get_phase_source_weights(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return None
    override = phase.get("source_weights")
    if not override:
        return None
    result = {}
    for src, vals in override.items():
        if isinstance(vals, (list, tuple)) and len(vals) >= 3:
            result[src] = (float(vals[0]), float(vals[1]), float(vals[2]))
        elif isinstance(vals, dict):
            result[src] = (
                float(vals.get("policy", 1.0)),
                float(vals.get("value", 1.0)),
                float(vals.get("moves_left", 0.0)),
            )
    return result if result else None


def get_phase_batch_quotas(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return None
    return phase.get("batch_quotas")


def get_phase_sf_config(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return {}
    cfg = {}
    cfg["_phase_start"] = int(phase.get("start_iter", 0))
    if "stockfish_initial_games" in phase:
        cfg["initial_games"] = int(phase["stockfish_initial_games"])
    if "stockfish_decay_rate" in phase:
        cfg["decay_rate"] = float(phase["stockfish_decay_rate"])
    if "lichess_equiv" in phase:
        cfg["lichess_equiv"] = int(phase["lichess_equiv"])
    return cfg


def get_phase_lichess_shards(iteration):
    phase = _find_curriculum_phase(iteration)
    if phase is None:
        return None
    return phase.get("lichess_shards_per_iter")


def get_phase_config(iteration):
    config = {
        "fraction_limits": get_curriculum_fraction_limits(iteration),
        "source_weights": get_phase_source_weights(iteration),
        "batch_quotas": get_phase_batch_quotas(iteration),
        "sf_config": get_phase_sf_config(iteration),
        "lichess_shards": get_phase_lichess_shards(iteration),
    }
    phase = _find_curriculum_phase(iteration)
    if phase:
        config["phase_start"] = int(phase.get("start_iter", 0))
        config["phase_end"] = int(phase.get("end_iter", 999999))
    return config


def load_some_previous_games(iteration):
    if iteration < 0:
        print("loaded 0 files")
        return np.array([], dtype=object)

    loaded_rows = []
    total_loaded_files = 0

    for prev_iter in range(iteration, -1, -1):
        prev_iter_folder = f"datasets/iter{prev_iter}"

        if not os.path.exists(prev_iter_folder):
            continue

        all_files = [os.path.join(prev_iter_folder, file) for file in os.listdir(prev_iter_folder)]
        keep_ratio = max(0.0, 1.0 - (iteration - prev_iter) * 0.25)
        num_files_to_load = int(len(all_files) * keep_ratio)
        total_loaded_files += num_files_to_load

        print(f"loading {num_files_to_load} files from iter{prev_iter}")

        if num_files_to_load < 1:
            break

        files_to_load = random.sample(all_files, num_files_to_load)

        for file in files_to_load:
            try:
                rows = _load_training_shard(file, "self_play")
                loaded_rows.extend(rows)
            except Exception as e:
                print(f"Error loading {file}: {e}")

        loaded_rows = _cap_rows(loaded_rows, MAX_REPLAY_POSITIONS)

    print(f"loaded {total_loaded_files} files")

    if len(loaded_rows) == 0:
        return np.array([], dtype=object)

    return np.array(loaded_rows, dtype=object)


def save_model_checkpoint(net, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "model_config": get_model_config(),
        },
        path,
    )


def load_model_checkpoint(net, path, strict=True):
    if not os.path.exists(path):
        return False

    checkpoint = torch.load(path, map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    current_state = net.state_dict()
    compatible = {}
    skipped = []

    for key, value in state_dict.items():
        if key in current_state and current_state[key].shape == value.shape:
            compatible[key] = value
        else:
            skipped.append(key)

    missing = [key for key in current_state if key not in compatible]
    if strict and (skipped or missing):
        print(
            f"Checkpoint {path} is not compatible with the current model "
            f"({len(skipped)} mismatched, {len(missing)} missing tensors)."
        )
        return False

    current_state.update(compatible)
    net.load_state_dict(current_state)
    if skipped or missing:
        print(
            f"Loaded compatible subset from {path}; skipped {len(skipped)} "
            f"mismatched and {len(missing)} missing tensors."
        )
    return True


try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


def _log_memory(label):
    if not _HAS_PSUTIL:
        return
    try:
        process = psutil.Process(os.getpid())
        rss_mb = process.memory_info().rss / (1024 * 1024)
        parts = [f"[MEM] {label}: RSS={rss_mb:.1f}MB"]
        if torch.cuda.is_available():
            alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            parts.append(f" GPU_alloc={alloc_mb:.1f}MB GPU_peak={peak_mb:.1f}MB")
        print("".join(parts))
    except Exception:
        pass


def _log_memory_light(label):
    """Lightweight memory log — always available (no psutil required for basic info)."""
    try:
        import psutil

        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        parts = [f"[MEM] {label}: RSS={rss_mb:.0f}MB"]
        if torch.cuda.is_available():
            try:
                alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
                parts.append(f"GPU_alloc={alloc_mb:.0f}MB")
            except Exception:
                pass
        print(" ".join(parts))
    except ImportError:
        print(f"[MEM] {label}: (psutil not available)")
    except Exception:
        pass


def _check_watchdog(consecutive_violations, cfg=None):
    """Check GPU temp, RAM, CPU usage. Return (ok: bool, violations: int, msg: str)."""
    if cfg is not None:
        _enabled = cfg.watchdog.enabled
        _gpu_temp = cfg.watchdog.gpu_max_temp_c
        _ram_mb = cfg.watchdog.ram_max_mb
        _cpu_pct = cfg.watchdog.cpu_max_usage_pct
        _checks = cfg.watchdog.consecutive_checks
    else:
        _enabled = WATCHDOG_ENABLED
        _gpu_temp = WATCHDOG_GPU_MAX_TEMP
        _ram_mb = WATCHDOG_RAM_MAX_MB
        _cpu_pct = WATCHDOG_CPU_MAX_USAGE
        _checks = WATCHDOG_CONSECUTIVE_CHECKS

    if not _enabled:
        return True, 0, ""

    violations = 0
    msgs = []

    if _gpu_temp > 0 and torch.cuda.is_available():
        try:
            import subprocess

            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            temp = int(result.stdout.strip().split("\n")[0])
            msgs.append(f"GPU={temp}C")
            if temp > _gpu_temp:
                violations += 1
                msgs[-1] = f"GPU={temp}C > {_gpu_temp}C"
        except Exception as e:
            msgs.append(f"GPU=? (nvidia-smi failed: {e})")

    if _ram_mb > 0:
        try:
            import psutil

            rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
            msgs.append(f"RAM={rss_mb:.0f}MB")
            if rss_mb > _ram_mb:
                violations += 1
                msgs[-1] = f"RAM={rss_mb:.0f}MB > {_ram_mb}MB"
        except ImportError:
            msgs.append("RAM=? (psutil not available)")
        except Exception as e:
            msgs.append(f"RAM=? ({e})")

    if _cpu_pct < 100:
        try:
            import psutil

            cpu_pct = psutil.cpu_percent(interval=0.5)
            msgs.append(f"CPU={cpu_pct:.0f}%")
            if cpu_pct > _cpu_pct:
                violations += 1
                msgs[-1] = f"CPU={cpu_pct:.0f}% > {_cpu_pct}%"
        except ImportError:
            msgs.append("CPU=? (psutil not available)")
        except Exception as e:
            msgs.append(f"CPU=? ({e})")

    msg = "[WATCHDOG] " + " | ".join(msgs)

    if violations > 0:
        consecutive_violations += 1
        if consecutive_violations >= _checks:
            print(f"{msg} -- TRIGGERED ({consecutive_violations}/{_checks} consecutive)")
            return False, consecutive_violations, msg
        else:
            print(f"{msg} -- warning ({consecutive_violations}/{_checks})")
            return True, consecutive_violations, msg
    else:
        if consecutive_violations > 0:
            print(f"{msg} -- recovered (violations cleared)")
        return True, 0, msg


def _estimate_dataset_memory(rows):
    """Estimate total memory footprint of a list of training rows."""
    if not rows:
        return 0
    try:
        sample = rows[0]
        state_bytes = np.asarray(sample[0]).nbytes if sample[0] is not None else 4096
        policy_bytes = np.asarray(sample[1]).nbytes if sample[1] is not None else 18688
        per_row_raw = state_bytes + policy_bytes + 256
        list_overhead = len(rows) * 72
        np_overhead = len(rows) * 8
        total = len(rows) * per_row_raw + list_overhead + np_overhead
        return int(total)
    except Exception:
        return len(rows) * 25000


def _safe_num_workers(dataset_size_bytes, max_workers=4):
    """Determine safe num_workers for DataLoader based on available RAM."""
    try:
        import psutil

        avail = psutil.virtual_memory().available
    except ImportError:
        print("[DataLoader] psutil not available; defaulting to num_workers=0")
        return 0

    overhead_per_worker = int(dataset_size_bytes * 1.3)
    for nw in range(max_workers, -1, -1):
        total_est = dataset_size_bytes + nw * overhead_per_worker
        if total_est < 0.55 * avail:
            if nw == 0:
                print(
                    f"[DataLoader] Low memory: dataset={dataset_size_bytes / 1024**2:.0f}MB, "
                    f"avail={avail / 1024**2:.0f}MB -> forcing num_workers=0"
                )
            return nw
    print("[DataLoader] Very low memory: forcing num_workers=0")
    return 0


def detect_optimal_dataset_sizes():
    try:
        import psutil

        avail_mb = psutil.virtual_memory().available / (1024**2)
    except ImportError:
        return 100000, 30000, 30000
    BYTES_PER_POSITION = 80 * 1024
    SAFETY_FACTOR = 0.35
    max_positions = int((avail_mb * 1024**2) * SAFETY_FACTOR / BYTES_PER_POSITION)
    max_positions = max(5000, min(max_positions, 300000))
    replay = int(max_positions * 0.25)
    external = int(max_positions * 0.25)
    print(
        f"[AUTO] RAM={avail_mb:.0f}MB, safety={SAFETY_FACTOR} -> max_train={max_positions}, replay={replay}, ext={external}"
    )
    return max_positions, replay, external


def _crash_path(iteration):
    return f"model_data/crash_resume_iter{iteration + 1}.pth.tar"


def _save_crash_checkpoint(
    net,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    counter,
    ema_val,
    train_losses,
    val_losses,
    saved_best,
    scaler,
    iteration,
    train_policy_losses=None,
    train_value_losses=None,
    train_moves_left_losses=None,
    val_policy_losses=None,
    val_value_losses=None,
    val_moves_left_losses=None,
):
    path = _crash_path(iteration)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "model_state_dict": net.state_dict(),
        "model_config": get_model_config(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "counter": int(counter),
        "ema_val": None if ema_val is None else float(ema_val),
        "train_losses": [float(x) for x in train_losses],
        "val_losses": [float(x) for x in val_losses],
        "saved_best": bool(saved_best),
    }
    if train_policy_losses is not None:
        state["train_policy_losses"] = [float(x) for x in train_policy_losses]
        state["train_value_losses"] = [float(x) for x in train_value_losses]
        state["train_moves_left_losses"] = [float(x) for x in train_moves_left_losses]
        state["val_policy_losses"] = [float(x) for x in val_policy_losses]
        state["val_value_losses"] = [float(x) for x in val_value_losses]
        state["val_moves_left_losses"] = [float(x) for x in val_moves_left_losses]
    torch.save(state, path)
    print(f"[Crash] Checkpoint saved at epoch {epoch} → {path}")


def _load_crash_checkpoint(net, optimizer, scheduler, scaler, iteration):
    path = _crash_path(iteration)
    if not os.path.exists(path):
        return None
    try:
        state = torch.load(path, map_location=DEVICE)
        saved_config = state.get("model_config")
        if saved_config is not None:
            current_config = get_model_config()
            if saved_config != current_config:
                print(
                    f"[Crash] Skip stale resume checkpoint — model config changed:\n"
                    f"  saved:   {saved_config}\n"
                    f"  current: {current_config}"
                )
                os.remove(path)
                return None
        net.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        state_dict_scaler = state.get("scaler_state_dict", {})
        if state_dict_scaler:
            scaler.load_state_dict(state_dict_scaler)
        result = {
            "epoch": state["epoch"],
            "best_val_loss": state["best_val_loss"],
            "counter": state["counter"],
            "ema_val": state.get("ema_val"),
            "train_losses": state.get("train_losses", []),
            "val_losses": state.get("val_losses", []),
            "train_policy_losses": state.get("train_policy_losses", []),
            "train_value_losses": state.get("train_value_losses", []),
            "train_moves_left_losses": state.get("train_moves_left_losses", []),
            "val_policy_losses": state.get("val_policy_losses", []),
            "val_value_losses": state.get("val_value_losses", []),
            "val_moves_left_losses": state.get("val_moves_left_losses", []),
            "saved_best": state.get("saved_best", False),
        }
        print(f"[Crash] Resuming from epoch {result['epoch']} ({path})")
        return result
    except Exception as exc:
        print(f"[Crash] Failed to load crash checkpoint {path}: {exc}")
        return None


def _delete_crash_checkpoint(iteration):
    path = _crash_path(iteration)
    if os.path.exists(path):
        try:
            os.remove(path)
            print(f"[Crash] Deleted resume checkpoint {path}")
        except OSError:
            pass


def _ema_smooth(data, alpha=0.9):
    smoothed = []
    if not data:
        return smoothed
    s = data[0]
    for x in data:
        s = alpha * s + (1.0 - alpha) * x
        smoothed.append(s)
    return smoothed


def train(net, dataset, iteration=0, cfg=None):
    load_settings()
    if cfg is None:
        from config import load_config

        cfg = load_config()

    global MAX_TRAIN_POSITIONS, MAX_REPLAY_POSITIONS, MAX_EXTERNAL_POSITIONS
    if MAX_TRAIN_POSITIONS_AUTO:
        MAX_TRAIN_POSITIONS, MAX_REPLAY_POSITIONS, MAX_EXTERNAL_POSITIONS = detect_optimal_dataset_sizes()

    rows = _cap_rows(_coerce_dataset_rows(dataset), MAX_TRAIN_POSITIONS)
    _t0 = time.time()
    previous_games = load_some_previous_games(iteration - 1)
    if len(previous_games) > 0:
        rows.extend(previous_games.tolist())
        rows = _cap_rows(rows, MAX_TRAIN_POSITIONS)
    print(f"[TIMING] load_some_previous_games = {time.time() - _t0:.1f}s, {len(previous_games)} rows")

    _t0 = time.time()
    external_rows, lichess_exhausted = load_external_training_rows()
    if external_rows:
        rows.extend(external_rows)
        curriculum_limits = get_curriculum_fraction_limits(iteration, lichess_exhausted)
        rows = apply_source_fraction_limits(rows, fraction_limits=curriculum_limits)
        rows = _cap_rows(rows, MAX_TRAIN_POSITIONS)
    if lichess_exhausted:
        print(
            f"[Data] iteration {iteration}: all lichess shards consumed, cycling with floor={LICHESS_EXHAUSTED_FLOOR}"
        )
    print(
        f"[TIMING] load_external_training_rows = {time.time() - _t0:.1f}s, {len(external_rows) if external_rows else 0} rows"
    )

    describe_rows(rows, "combined training data")

    # Deduplicate by state tensor (same FEN = same state bytes)
    seen = set()
    deduped = []
    for row in rows:
        key = np.asarray(row[0]).tobytes()
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    if len(deduped) < len(rows):
        print(f"Deduplication: {len(rows)} -> {len(deduped)} ({len(rows) - len(deduped)} duplicates removed)")
        rows = deduped

    _log_memory_light("Post-dedup (before array conversion)")

    if len(rows) < 2:
        print("Not enough compatible training rows; skipping training")
        return None

    dataset = np.array(rows, dtype=object)
    _log_memory_light(f"After np.array(dtype=object): {len(dataset)} rows")
    est_bytes = _estimate_dataset_memory(rows)
    print(f"[Data] Estimated dataset memory: {est_bytes / 1024**2:.0f}MB ({len(dataset)} rows)")
    np.random.shuffle(dataset)

    net.to(DEVICE)
    net.train()
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    criterion = ChessLoss().to(DEVICE)
    optimizer = optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, amsgrad=USE_AMSGRAD)
    if LR_SCHEDULER == "cosine":
        warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, total_iters=max(1, WARMUP_EPOCHS))
        cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, NUM_EPOCHS - WARMUP_EPOCHS), eta_min=1e-5
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            [warmup_scheduler, cosine_scheduler],
            milestones=[max(1, WARMUP_EPOCHS)],
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    split_idx = max(1, int(len(dataset) * 0.85))
    if split_idx >= len(dataset):
        split_idx = len(dataset) - 1

    train_set = BoardData(dataset[:split_idx], augment_symmetry=AUGMENT_SYMMETRY)
    val_set = BoardData(dataset[split_idx:], augment_symmetry=False)
    print(f"train source counts: {dict(train_set.source_counts())}")
    print(f"validation source counts: {dict(val_set.source_counts())}")

    pin_memory = torch.cuda.is_available()

    # Auto-detect safe num_workers (or use override)
    est_bytes = _estimate_dataset_memory(rows)
    if _FORCE_NUM_WORKERS is not None:
        nw = _FORCE_NUM_WORKERS
        print(f"[DataLoader] Forced num_workers={nw} (CLI override)")
    else:
        nw = _safe_num_workers(est_bytes, max_workers=min(4, os.cpu_count() or 2))

    if nw == 0:
        print("[DataLoader] Using num_workers=0 (main process only) — slower but safe")

    # Wrapper to safely create DataLoader with fallback
    def _safe_create_loader(dataset_obj, shuffle, batch_size, nw, pin_memory):
        persistent = nw > 0
        try:
            loader = DataLoader(
                dataset_obj,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=nw,
                pin_memory=pin_memory,
                prefetch_factor=4 if nw > 0 else None,
                persistent_workers=persistent,
            )
            if nw > 0:
                _ = next(iter(loader))
            return loader, nw
        except (MemoryError, RuntimeError) as e:
            print(f"[DataLoader] num_workers={nw} failed ({type(e).__name__}: {e}); falling back to num_workers=0")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return DataLoader(
                dataset_obj,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=0,
                pin_memory=pin_memory,
            ), 0

    if PER_BATCH_SOURCE_QUOTAS and SOURCE_BATCH_QUOTAS:
        train_sources = set(train_set.sources)
        quota_sources_available = train_sources & set(SOURCE_BATCH_QUOTAS.keys())
        if not quota_sources_available:
            train_loader, _ = _safe_create_loader(train_set, True, BATCH_SIZE, nw, pin_memory)
        else:
            batch_sampler = SourceQuotaBatchSampler(train_set, BATCH_SIZE, SOURCE_BATCH_QUOTAS)
            try:
                train_loader = DataLoader(
                    train_set,
                    batch_sampler=batch_sampler,
                    num_workers=nw,
                    pin_memory=pin_memory,
                    prefetch_factor=4 if nw > 0 else None,
                    persistent_workers=nw > 0,
                )
            except (MemoryError, RuntimeError) as e:
                print(
                    f"[DataLoader] SourceQuotaBatchSampler + num_workers={nw} failed: {e}; falling back to num_workers=0"
                )
                gc.collect()
                train_loader = DataLoader(
                    train_set,
                    batch_sampler=batch_sampler,
                    num_workers=0,
                    pin_memory=pin_memory,
                )
    else:
        train_loader, actual_nw = _safe_create_loader(train_set, True, BATCH_SIZE, nw, pin_memory)

    val_loader, _ = _safe_create_loader(val_set, False, BATCH_SIZE, nw, pin_memory)

    _log_memory_light("Post-DataLoader creation")

    try:
        best_val_loss = float("inf")
        best_checkpoint_path = f"model_data/{CHECKPOINT_PREFIX}_iter{iteration + 1}.pth.tar"
        saved_best = False
        counter = 0
        watchdog_violations = 0
        train_losses = []
        val_losses = []
        train_policy_losses = []
        train_value_losses = []
        train_moves_left_losses = []
        val_policy_losses = []
        val_value_losses = []
        val_moves_left_losses = []
        ema_val = None
        start_epoch = 0

        # Resume from crash checkpoint if it exists
        resume_state = _load_crash_checkpoint(net, optimizer, scheduler, scaler, iteration)
        if resume_state is not None:
            start_epoch = resume_state["epoch"]
            best_val_loss = resume_state["best_val_loss"]
            counter = resume_state["counter"]
            ema_val = resume_state["ema_val"]
            train_losses = resume_state["train_losses"]
            val_losses = resume_state["val_losses"]
            train_policy_losses = resume_state.get("train_policy_losses", []) or []
            train_value_losses = resume_state.get("train_value_losses", []) or []
            train_moves_left_losses = resume_state.get("train_moves_left_losses", []) or []
            val_policy_losses = resume_state.get("val_policy_losses", []) or []
            val_value_losses = resume_state.get("val_value_losses", []) or []
            val_moves_left_losses = resume_state.get("val_moves_left_losses", []) or []
            saved_best = resume_state["saved_best"]

        print(f"Process ID: {os.getpid()} Training...")

        q_loss_weight = get_q_loss_weight(iteration)
        print(f"Q-loss weight for iteration {iteration}: {q_loss_weight}")

        if PROFILE_RESOURCES:
            _log_memory("Train start")
            gc.collect()

        _log_memory_light("Training loop start")

        writer = SummaryWriter(f"runs/iter_{iteration}") if SummaryWriter is not None else None
        _global_step = 0

        for epoch in range(start_epoch, NUM_EPOCHS):
            net.train()
            total_train_loss = 0.0
            total_train_policy_loss = 0.0
            total_train_value_loss = 0.0
            total_train_moves_left_loss = 0.0
            if PROFILE_RESOURCES:
                cum_data_ms = 0.0
                cum_fwd_ms = 0.0
                cum_bwd_opt_ms = 0.0
            else:
                cum_data_ms = cum_fwd_ms = cum_bwd_opt_ms = 0.0

            for i, data in enumerate(train_loader, 0):
                if PROFILE_RESOURCES:
                    t0 = time.perf_counter()
                state, policy, z_value, q_value, policy_weight, value_weight, _, moves_left = data
                state = state.to(DEVICE, non_blocking=True).float()
                policy = policy.to(DEVICE, non_blocking=True).float()
                z_value = z_value.to(DEVICE, non_blocking=True).float()
                q_value = q_value.to(DEVICE, non_blocking=True).float()
                value = (1.0 - q_loss_weight) * z_value + q_loss_weight * q_value
                policy_weight = policy_weight.to(DEVICE, non_blocking=True).float()
                value_weight = value_weight.to(DEVICE, non_blocking=True).float()
                moves_left = moves_left.to(DEVICE, non_blocking=True).float()
                if PROFILE_RESOURCES:
                    t1 = time.perf_counter()

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    policy_pred, value_pred, moves_left_pred = net(state)
                    loss, policy_loss, value_loss, moves_left_loss = criterion(
                        value,
                        value_pred,
                        policy,
                        policy_pred,
                        policy_weight,
                        value_weight,
                        target_moves_left=moves_left,
                        moves_left_pred=moves_left_pred,
                        return_parts=True,
                    )
                if PROFILE_RESOURCES:
                    t2 = time.perf_counter()

                scaler.scale(loss).backward()
                if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                if PROFILE_RESOURCES:
                    t3 = time.perf_counter()
                total_train_loss += loss.item()
                total_train_policy_loss += policy_loss.item()
                total_train_value_loss += value_loss.item()
                total_train_moves_left_loss += moves_left_loss.item()
                if PROFILE_RESOURCES:
                    cum_data_ms += (t1 - t0) * 1000.0
                    cum_fwd_ms += (t2 - t1) * 1000.0
                    cum_bwd_opt_ms += (t3 - t2) * 1000.0

                if (i + 1) % PRINT_INTERVAL == 0:
                    q_pred = wdl_to_q(value_pred[0]).item()
                    print(
                        f"Process ID: {os.getpid()} [Epoch: {epoch + 1}, "
                        f"{(i + 1) * BATCH_SIZE}/{len(train_set)} points] "
                        f"average loss per batch: {total_train_loss / (i + 1):.6f}"
                    )
                    print(
                        f"Loss parts: policy={total_train_policy_loss / (i + 1):.6f}, "
                        f"value={total_train_value_loss / (i + 1):.6f}"
                    )
                    print(f"Policy: target={policy[0].argmax().item()}, pred={policy_pred[0].argmax().item()}")
                    print(f"Value: target={value[0].item()}, pred_q={q_pred:.4f}")

            if epoch % 4 == 3 or epoch == NUM_EPOCHS - 1:
                net.eval()
                total_val_loss = torch.tensor(0.0, device=DEVICE)
                total_val_policy_loss = torch.tensor(0.0, device=DEVICE)
                total_val_value_loss = torch.tensor(0.0, device=DEVICE)
                total_val_moves_left_loss = torch.tensor(0.0, device=DEVICE)

                with torch.inference_mode():
                    for _i, data in enumerate(val_loader, 0):
                        (
                            state,
                            policy,
                            z_value,
                            q_value,
                            policy_weight,
                            value_weight,
                            _,
                            moves_left,
                        ) = data
                        state = state.to(DEVICE, non_blocking=True).float()
                        policy = policy.to(DEVICE, non_blocking=True).float()
                        z_value = z_value.to(DEVICE, non_blocking=True).float()
                        q_value = q_value.to(DEVICE, non_blocking=True).float()
                        value = (1.0 - q_loss_weight) * z_value + q_loss_weight * q_value
                        policy_weight = policy_weight.to(DEVICE, non_blocking=True).float()
                        value_weight = value_weight.to(DEVICE, non_blocking=True).float()
                        moves_left = moves_left.to(DEVICE, non_blocking=True).float()

                        policy_pred, value_pred, moves_left_pred = net(state)
                        loss, policy_loss, value_loss, moves_left_loss = criterion(
                            value,
                            value_pred,
                            policy,
                            policy_pred,
                            policy_weight,
                            value_weight,
                            target_moves_left=moves_left,
                            moves_left_pred=moves_left_pred,
                            return_parts=True,
                        )
                        total_val_loss += loss
                        total_val_policy_loss += policy_loss
                        total_val_value_loss += value_loss
                        total_val_moves_left_loss += moves_left_loss

                avg_val_loss = total_val_loss.item() / max(1, len(val_loader))
                avg_val_policy_loss = total_val_policy_loss.item() / max(1, len(val_loader))
                avg_val_value_loss = total_val_value_loss.item() / max(1, len(val_loader))
                avg_val_moves_left_loss = total_val_moves_left_loss.item() / max(1, len(val_loader))
            else:
                avg_val_loss = best_val_loss
                avg_val_policy_loss = 0.0
                avg_val_value_loss = 0.0
                avg_val_moves_left_loss = 0.0

            batches = max(1, len(train_loader))
            avg_train_loss = total_train_loss / batches
            avg_train_policy_loss = total_train_policy_loss / batches
            avg_train_value_loss = total_train_value_loss / batches
            avg_train_moves_left_loss = total_train_moves_left_loss / batches

            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            train_policy_losses.append(avg_train_policy_loss)
            train_value_losses.append(avg_train_value_loss)
            train_moves_left_losses.append(avg_train_moves_left_loss)
            if epoch % 4 == 3 or epoch == NUM_EPOCHS - 1:
                val_policy_losses.append(avg_val_policy_loss)
                val_value_losses.append(avg_val_value_loss)
                val_moves_left_losses.append(avg_val_moves_left_loss)
            else:
                val_policy_losses.append(float("nan"))
                val_value_losses.append(float("nan"))
                val_moves_left_losses.append(float("nan"))
            print(
                f"Epoch {epoch + 1}: train_loss={avg_train_loss:.6f} "
                f"(policy={avg_train_policy_loss:.6f}, value={avg_train_value_loss:.6f}, "
                f"moves_left={avg_train_moves_left_loss:.6f})"
                + (
                    f", val_loss={avg_val_loss:.6f} "
                    f"(policy={avg_val_policy_loss:.6f}, value={avg_val_value_loss:.6f}, "
                    f"moves_left={avg_val_moves_left_loss:.6f})"
                    if epoch % 4 == 3 or epoch == NUM_EPOCHS - 1
                    else ""
                )
            )
            if PROFILE_RESOURCES:
                print(
                    f"Epoch timing: data_load={cum_data_ms:.0f}ms "
                    f"forward={cum_fwd_ms:.0f}ms backward+opt={cum_bwd_opt_ms:.0f}ms "
                    f"({cum_data_ms / batches:.2f}/{cum_fwd_ms / batches:.2f}/{cum_bwd_opt_ms / batches:.2f}ms per batch)"
                )

            if PROFILE_RESOURCES:
                _log_memory(f"Epoch {epoch + 1} end")

            val_did_run = epoch % 4 == 3 or epoch == NUM_EPOCHS - 1
            if val_did_run:
                ema_val = avg_val_loss if ema_val is None else 0.9 * ema_val + 0.1 * avg_val_loss
                if ema_val < best_val_loss - 1e-5:
                    best_val_loss = ema_val
                    counter = 0
                    print("Early stopping counter reset (EMA smoothed)")
                    if epoch % 4 == 0 or epoch == NUM_EPOCHS - 1:
                        save_model_checkpoint(net, best_checkpoint_path)
                        saved_best = True
                else:
                    counter += 1
                    print(f"Early stopping counter: {counter} out of {PATIENCE} (EMA val: {ema_val:.6f})")
                    print(f"Best val loss: {best_val_loss}")

            if counter >= PATIENCE:
                print("Early stopping")
                break

            scheduler.step()

            _global_step += 1
            if writer is not None:
                writer.add_scalar("Loss/train_total", avg_train_loss, _global_step)
                writer.add_scalar("Loss/train_policy", avg_train_policy_loss, _global_step)
                writer.add_scalar("Loss/train_value", avg_train_value_loss, _global_step)
                writer.add_scalar("Loss/train_moves_left", avg_train_moves_left_loss, _global_step)
                writer.add_scalar("LR", optimizer.param_groups[0]["lr"], _global_step)
                if val_did_run:
                    writer.add_scalar("Loss/val_total", avg_val_loss, _global_step)
                    writer.add_scalar("Loss/val_policy", avg_val_policy_loss, _global_step)
                    writer.add_scalar("Loss/val_value", avg_val_value_loss, _global_step)
                    writer.add_scalar("Loss/val_moves_left", avg_val_moves_left_loss, _global_step)

            if CHECKPOINT_INTERVAL_EPOCHS > 0 and (epoch + 1) % CHECKPOINT_INTERVAL_EPOCHS == 0:
                _save_crash_checkpoint(
                    net,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    best_val_loss,
                    counter,
                    ema_val,
                    train_losses,
                    val_losses,
                    saved_best,
                    scaler,
                    iteration,
                    train_policy_losses,
                    train_value_losses,
                    train_moves_left_losses,
                    val_policy_losses,
                    val_value_losses,
                    val_moves_left_losses,
                )

            ok, watchdog_violations, wd_msg = _check_watchdog(watchdog_violations)
            if not ok:
                print(f"[WATCHDOG] Shutting down gracefully -- {wd_msg}")
                _save_crash_checkpoint(
                    net,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    best_val_loss,
                    counter,
                    ema_val,
                    train_losses,
                    val_losses,
                    saved_best,
                    scaler,
                    iteration,
                    train_policy_losses,
                    train_value_losses,
                    train_moves_left_losses,
                    val_policy_losses,
                    val_value_losses,
                    val_moves_left_losses,
                )
                print("[WATCHDOG] Checkpoint saved. Resume later with: python pipeline.py")
                raise SystemExit(0)

        if PROFILE_RESOURCES:
            _log_memory("Train complete")

        if SAVE_LOSS_PLOT:
            plt.style.use("seaborn-v0_8-darkgrid")
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(
                f"Iteration {iteration} — Training Curves\n"
                f"Model: {NUM_RESIDUAL_BLOCKS} blocks × {CONV_CHANNELS} ch | "
                f"Device: {DEVICE} | Batch: {BATCH_SIZE}×{GRADIENT_ACCUMULATION_STEPS}",
                fontsize=12,
                fontweight="bold",
            )

            epochs = list(range(1, len(train_losses) + 1))
            val_mask = [not (isinstance(v, float) and np.isnan(v)) for v in val_losses]
            val_epochs = [e for e, m in zip(epochs, val_mask, strict=False) if m]
            val_vals = [v for v, m in zip(val_losses, val_mask, strict=False) if m]

            # ---- Top-Left: Total Loss ----
            ax = axes[0, 0]
            ax.plot(
                epochs,
                train_losses,
                color="#1f77b4",
                alpha=0.35,
                linewidth=0.7,
                label="Train (raw)",
            )
            ax.plot(
                epochs,
                _ema_smooth(train_losses, 0.92),
                color="#1f77b4",
                linewidth=1.6,
                label="Train (smoothed)",
            )
            if val_epochs:
                ax.plot(
                    epochs,
                    val_losses,
                    color="#ff7f0e",
                    alpha=0.40,
                    linewidth=0.7,
                    label="Val (raw)",
                    drawstyle="steps-post",
                )
                ax.plot(
                    val_epochs,
                    val_vals,
                    color="#ff7f0e",
                    linewidth=1.8,
                    label="Val",
                    marker="o",
                    markersize=3,
                )
            ax.set_ylabel("Loss", fontsize=10)
            ax.set_title("Total Loss (Weighted Sum)", fontsize=11, fontweight="bold")
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
            ax.grid(True, alpha=0.25)

            # ---- Top-Right: Policy Loss ----
            ax = axes[0, 1]
            ax.plot(
                epochs,
                train_policy_losses,
                color="#2ca02c",
                alpha=0.35,
                linewidth=0.7,
                label="Train (raw)",
            )
            ax.plot(
                epochs,
                _ema_smooth(train_policy_losses, 0.92),
                color="#2ca02c",
                linewidth=1.6,
                label="Train (smoothed)",
            )
            val_pol = [v for v, m in zip(val_policy_losses, val_mask, strict=False) if m]
            if val_pol:
                ax.plot(
                    val_epochs,
                    val_pol,
                    color="#d62728",
                    linewidth=1.8,
                    label="Val",
                    marker="o",
                    markersize=3,
                )
            ax.set_ylabel("Cross-Entropy", fontsize=10)
            ax.set_title("Policy Loss (4672-way)", fontsize=11, fontweight="bold")
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
            ax.grid(True, alpha=0.25)

            # ---- Bottom-Left: Value Loss ----
            ax = axes[1, 0]
            ax.plot(
                epochs,
                train_value_losses,
                color="#9467bd",
                alpha=0.35,
                linewidth=0.7,
                label="Train (raw)",
            )
            ax.plot(
                epochs,
                _ema_smooth(train_value_losses, 0.92),
                color="#9467bd",
                linewidth=1.6,
                label="Train (smoothed)",
            )
            val_val = [v for v, m in zip(val_value_losses, val_mask, strict=False) if m]
            if val_val:
                ax.plot(
                    val_epochs,
                    val_val,
                    color="#d62728",
                    linewidth=1.8,
                    label="Val",
                    marker="o",
                    markersize=3,
                )
            ax.set_ylabel("Cross-Entropy", fontsize=10)
            ax.set_xlabel("Epoch", fontsize=10)
            ax.set_title("Value Loss (WDL 3-way)", fontsize=11, fontweight="bold")
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
            ax.grid(True, alpha=0.25)

            # ---- Bottom-Right: Moves-Left Loss ----
            ax = axes[1, 1]
            ax.plot(
                epochs,
                train_moves_left_losses,
                color="#8c564b",
                alpha=0.35,
                linewidth=0.7,
                label="Train (raw)",
            )
            ax.plot(
                epochs,
                _ema_smooth(train_moves_left_losses, 0.92),
                color="#8c564b",
                linewidth=1.6,
                label="Train (smoothed)",
            )
            val_ml = [v for v, m in zip(val_moves_left_losses, val_mask, strict=False) if m]
            if val_ml:
                ax.plot(
                    val_epochs,
                    val_ml,
                    color="#d62728",
                    linewidth=1.8,
                    label="Val",
                    marker="o",
                    markersize=3,
                )
            ax.set_ylabel("Smooth L1", fontsize=10)
            ax.set_xlabel("Epoch", fontsize=10)
            ax.set_title("Moves-Left Loss", fontsize=11, fontweight="bold")
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
            ax.grid(True, alpha=0.25)

            plt.tight_layout()
            plt.savefig(
                f"loss_vs_epoch_iter{iteration}.png",
                dpi=150,
                bbox_inches="tight",
                facecolor="white",
                edgecolor="none",
            )
            plt.close(fig)

        _delete_crash_checkpoint(iteration)

        if saved_best:
            load_model_checkpoint(net, best_checkpoint_path, strict=True)
            _cleanup_old_checkpoints()
            if writer is not None:
                writer.close()
            return best_checkpoint_path
        if writer is not None:
            writer.close()
        return None
    except MemoryError as e:
        try:
            if writer is not None:
                writer.close()
        except Exception:
            pass
        print(f"[FATAL] MemoryError during training at epoch {epoch if 'epoch' in dir() else '?'}: {e}")
        _log_memory_light("MemoryError crash")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            _save_crash_checkpoint(
                net,
                optimizer,
                scheduler,
                epoch if "epoch" in dir() else start_epoch,
                best_val_loss,
                counter,
                ema_val,
                train_losses,
                val_losses,
                saved_best,
                scaler,
                iteration,
                train_policy_losses,
                train_value_losses,
                train_moves_left_losses,
                val_policy_losses,
                val_value_losses,
                val_moves_left_losses,
            )
        except Exception as save_err:
            print(f"[FATAL] Could not save crash checkpoint: {save_err}")
        raise
    except Exception as e:
        try:
            if writer is not None:
                writer.close()
        except Exception:
            pass
        print(f"[FATAL] Training crashed at epoch {epoch if 'epoch' in dir() else '?'}: {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()
        _log_memory_light("Training crash")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            _save_crash_checkpoint(
                net,
                optimizer,
                scheduler,
                epoch if "epoch" in dir() else start_epoch,
                best_val_loss,
                counter,
                ema_val,
                train_losses,
                val_losses,
                saved_best,
                scaler,
                iteration,
                train_policy_losses,
                train_value_losses,
                train_moves_left_losses,
                val_policy_losses,
                val_value_losses,
                val_moves_left_losses,
            )
        except Exception:
            pass
        raise


def _cleanup_old_checkpoints(keep_last=3):
    import glob

    pattern = f"model_data/{CHECKPOINT_PREFIX}_iter*.pth.tar"
    files = sorted(glob.glob(pattern))
    if len(files) <= keep_last:
        return
    for path in files[:-keep_last]:
        try:
            os.remove(path)
            print(f"Cleaned up old checkpoint: {path}")
        except OSError:
            pass


def create_beta_net(iteration=0):
    load_settings()
    net = ChessNet()
    current_path = os.path.dirname(os.path.realpath(__file__))
    save_path = os.path.join(
        current_path,
        "model_data",
        f"{CHECKPOINT_PREFIX}_iter{iteration}.pth.tar",
    )
    save_model_checkpoint(net, save_path)
    print(
        f"Initial network created with {NUM_RESIDUAL_BLOCKS} residual blocks, {CONV_CHANNELS} channels, WDL value head"
    )
    return net
