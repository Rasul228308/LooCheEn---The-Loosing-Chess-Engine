#!/usr/bin/env python

import json
import os
import pickle
import random
from collections import Counter, defaultdict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

import encoding

matplotlib.use("Agg")

INPUT_CHANNELS = encoding.INPUT_CHANNELS
MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE
NUM_RESIDUAL_BLOCKS = 6
CONV_CHANNELS = 128
SE_CHANNELS = 32
POLICY_CHANNELS = 80
VALUE_FC_SIZE = 128
BATCH_SIZE = 64
PATIENCE = 32
PRINT_INTERVAL = 16
LEARNING_RATE = 0.002
LR_STEP_SIZE = 64
LR_GAMMA = 0.5
NUM_EPOCHS = 256
POLICY_LOSS_WEIGHT = 1.0
VALUE_LOSS_WEIGHT = 1.0
CHECKPOINT_PREFIX = "current_net_trained8"
MAX_REPLAY_POSITIONS = 50000
MAX_TRAIN_POSITIONS = 150000
MAX_EXTERNAL_POSITIONS = 50000
HUMAN_DATA_DIR = "datasets/human_antichess"
BOOK_DATA_DIR = "datasets/book"
SOLVED_DATA_DIR = "datasets/solved"
SOURCE_FRACTION_LIMITS = {
    "lichess": 0.2,
    "book": 0.1,
    "solved": 0.1,
}
SOURCE_WEIGHTS = {
    "selfplay": (1.0, 1.0),
    "solved": (1.0, 1.0),
    "book": (0.2, 0.0),
    "lichess": (0.15, 0.0),
    "unknown": (1.0, 1.0),
}


def load_settings():
    global INPUT_CHANNELS, NUM_RESIDUAL_BLOCKS, BATCH_SIZE, PATIENCE, PRINT_INTERVAL
    global LEARNING_RATE, LR_STEP_SIZE, LR_GAMMA, NUM_EPOCHS, CONV_CHANNELS
    global SE_CHANNELS, POLICY_CHANNELS, VALUE_FC_SIZE, POLICY_LOSS_WEIGHT
    global VALUE_LOSS_WEIGHT, MAX_REPLAY_POSITIONS, MAX_TRAIN_POSITIONS
    global MAX_EXTERNAL_POSITIONS, HUMAN_DATA_DIR, BOOK_DATA_DIR, SOLVED_DATA_DIR
    global SOURCE_FRACTION_LIMITS, SOURCE_WEIGHTS

    with open("settings.json") as f:
        data = json.load(f)

    settings = data.get("training", {})
    data_settings = data.get("data", {})
    INPUT_CHANNELS = int(settings.get("input_channels", encoding.INPUT_CHANNELS))
    NUM_RESIDUAL_BLOCKS = int(settings.get("num_residual_blocks", NUM_RESIDUAL_BLOCKS))
    BATCH_SIZE = int(settings.get("batch_size", BATCH_SIZE))
    PATIENCE = int(settings.get("patience", PATIENCE))
    PRINT_INTERVAL = int(settings.get("print_interval", PRINT_INTERVAL))
    LEARNING_RATE = float(settings.get("learning_rate", LEARNING_RATE))
    LR_STEP_SIZE = int(settings.get("lr_step_size", LR_STEP_SIZE))
    LR_GAMMA = float(settings.get("lr_gamma", LR_GAMMA))
    NUM_EPOCHS = int(settings.get("num_epochs", NUM_EPOCHS))
    CONV_CHANNELS = int(settings.get("conv_channels", CONV_CHANNELS))
    SE_CHANNELS = int(settings.get("se_channels", SE_CHANNELS))
    POLICY_CHANNELS = int(settings.get("policy_channels", POLICY_CHANNELS))
    VALUE_FC_SIZE = int(settings.get("value_fc_size", VALUE_FC_SIZE))
    POLICY_LOSS_WEIGHT = float(settings.get("policy_loss_weight", POLICY_LOSS_WEIGHT))
    VALUE_LOSS_WEIGHT = float(settings.get("value_loss_weight", VALUE_LOSS_WEIGHT))
    MAX_REPLAY_POSITIONS = int(
        settings.get("max_replay_positions", MAX_REPLAY_POSITIONS)
    )
    MAX_TRAIN_POSITIONS = int(settings.get("max_train_positions", MAX_TRAIN_POSITIONS))
    MAX_EXTERNAL_POSITIONS = int(
        data_settings.get("max_external_positions", MAX_EXTERNAL_POSITIONS)
    )
    HUMAN_DATA_DIR = str(data_settings.get("human_data_dir", HUMAN_DATA_DIR))
    BOOK_DATA_DIR = str(data_settings.get("book_data_dir", BOOK_DATA_DIR))
    SOLVED_DATA_DIR = str(data_settings.get("solved_data_dir", SOLVED_DATA_DIR))
    SOURCE_FRACTION_LIMITS = {
        "lichess": float(data_settings.get("max_lichess_fraction", 0.2)),
        "book": float(data_settings.get("max_book_fraction", 0.1)),
        "solved": float(data_settings.get("max_solved_fraction", 0.1)),
    }
    SOURCE_WEIGHTS = {
        "selfplay": (
            float(data_settings.get("selfplay_policy_weight", 1.0)),
            float(data_settings.get("selfplay_value_weight", 1.0)),
        ),
        "solved": (
            float(data_settings.get("solved_policy_weight", 1.0)),
            float(data_settings.get("solved_value_weight", 1.0)),
        ),
        "book": (
            float(data_settings.get("book_policy_weight", 0.2)),
            float(data_settings.get("book_value_weight", 0.0)),
        ),
        "lichess": (
            float(data_settings.get("lichess_policy_weight", 0.15)),
            float(data_settings.get("lichess_value_weight", 0.0)),
        ),
        "unknown": (
            float(data_settings.get("unknown_policy_weight", 1.0)),
            float(data_settings.get("unknown_value_weight", 1.0)),
        ),
    }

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
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"LEARNING_RATE: {LEARNING_RATE}")
    print(f"NUM_EPOCHS: {NUM_EPOCHS}")
    print(f"MAX_REPLAY_POSITIONS: {MAX_REPLAY_POSITIONS}")
    print(f"MAX_TRAIN_POSITIONS: {MAX_TRAIN_POSITIONS}")
    print(f"MAX_EXTERNAL_POSITIONS: {MAX_EXTERNAL_POSITIONS}")
    print(
        f"EXTERNAL_DATA_DIRS: lichess={HUMAN_DATA_DIR}, "
        f"book={BOOK_DATA_DIR}, solved={SOLVED_DATA_DIR}"
    )
    print(f"SOURCE_FRACTION_LIMITS: {SOURCE_FRACTION_LIMITS}")
    print(f"SOURCE_WEIGHTS: {SOURCE_WEIGHTS}")


def get_model_config():
    return {
        "input_channels": INPUT_CHANNELS,
        "move_representation_size": MOVE_REPRESENTATION_SIZE,
        "num_residual_blocks": NUM_RESIDUAL_BLOCKS,
        "conv_channels": CONV_CHANNELS,
        "se_channels": SE_CHANNELS,
        "policy_channels": POLICY_CHANNELS,
        "value_fc_size": VALUE_FC_SIZE,
        "value_head": "wdl",
        "policy_head": "conv_8x8x73",
    }


def get_best_available_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = get_best_available_device()


class BoardData(Dataset):
    def __init__(self, dataset):
        self.X = dataset[:, 0]
        self.y_p = dataset[:, 1]
        self.y_v = dataset[:, 2]
        self.policy_weights = dataset[:, 3]
        self.value_weights = dataset[:, 4]
        self.sources = dataset[:, 5]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        state = np.asarray(self.X[idx], dtype=np.float32).transpose(2, 0, 1)
        policy = np.asarray(self.y_p[idx], dtype=np.float32)
        value = np.float32(self.y_v[idx])
        policy_weight = np.float32(self.policy_weights[idx])
        value_weight = np.float32(self.value_weights[idx])
        source = str(self.sources[idx])
        return state, policy, value, policy_weight, value_weight, source

    def source_counts(self):
        return Counter(str(source) for source in self.sources)


class ConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(INPUT_CHANNELS, CONV_CHANNELS, 3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(CONV_CHANNELS)

    def forward(self, x):
        x = x.view(-1, INPUT_CHANNELS, 8, 8)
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
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = (
            SqueezeExcitation(channels, SE_CHANNELS)
            if SE_CHANNELS > 0
            else nn.Identity()
        )

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + residual
        return F.relu(out)


class OutBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy_conv1 = nn.Conv2d(
            CONV_CHANNELS, POLICY_CHANNELS, kernel_size=3, padding=1
        )
        self.policy_bn1 = nn.BatchNorm2d(POLICY_CHANNELS)
        self.policy_conv2 = nn.Conv2d(POLICY_CHANNELS, 73, kernel_size=1)

        self.value_conv = nn.Conv2d(CONV_CHANNELS, 32, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, VALUE_FC_SIZE)
        self.value_fc2 = nn.Linear(VALUE_FC_SIZE, 3)

    def forward(self, x):
        policy = F.relu(self.policy_bn1(self.policy_conv1(x)))
        policy = self.policy_conv2(policy)
        policy = policy.permute(0, 2, 3, 1).contiguous()
        policy = policy.view(-1, MOVE_REPRESENTATION_SIZE)
        policy = F.softmax(policy, dim=1)

        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(-1, 32 * 8 * 8)
        value = F.relu(self.value_fc1(value))
        value = F.softmax(self.value_fc2(value), dim=1)

        return policy, value


class ChessNet(nn.Module):
    def __init__(self):
        load_settings()
        super().__init__()
        self.conv = ConvBlock()
        self.res_blocks = nn.ModuleList(
            [ResBlock(CONV_CHANNELS) for _ in range(NUM_RESIDUAL_BLOCKS)]
        )
        self.outblock = OutBlock()

    def forward(self, x):
        x = self.conv(x)
        for block in self.res_blocks:
            x = block(x)
        return self.outblock(x)


def scalar_value_to_wdl(value):
    value = value.view(-1)
    target = torch.zeros((value.shape[0], 3), device=value.device, dtype=torch.float32)
    target[:, 0] = (value > 0.5).float()
    target[:, 1] = (value.abs() <= 0.5).float()
    target[:, 2] = (value < -0.5).float()
    return target


def wdl_to_q(value_output):
    if value_output.ndim == 1:
        value_output = value_output.view(1, -1)
    if value_output.shape[-1] == 3:
        return value_output[..., 0] - value_output[..., 2]
    return value_output.view(-1)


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
        return_parts=False,
    ):
        policy_pred = policy_pred.clamp_min(1e-8)
        value_pred = value_pred.clamp_min(1e-8)

        policy_error = -(target_policy.float() * policy_pred.log()).sum(dim=1)
        target_wdl = scalar_value_to_wdl(target_value.float())
        value_error = -(target_wdl * value_pred.log()).sum(dim=1)
        if policy_weight is None:
            policy_weight = torch.ones_like(policy_error)
        else:
            policy_weight = policy_weight.float().view(-1)
        if value_weight is None:
            value_weight = torch.ones_like(value_error)
        else:
            value_weight = value_weight.float().view(-1)

        policy_component = POLICY_LOSS_WEIGHT * policy_weight * policy_error
        value_component = VALUE_LOSS_WEIGHT * value_weight * value_error
        total_error = (policy_component + value_component).mean()
        if return_parts:
            return total_error, policy_component.mean(), value_component.mean()
        return total_error


def _source_weights(source):
    source = str(source or "unknown").lower()
    return SOURCE_WEIGHTS.get(source, SOURCE_WEIGHTS["unknown"])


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
    source = str(row.get("source", "selfplay")).lower()
    policy_weight, value_weight = _source_weights(source)

    if not has_value and "value_weight" not in row:
        value_weight = 0.0
    if "weight" in row:
        policy_weight = float(row["weight"])
        value_weight = float(row["weight"])
    if "policy_weight" in row:
        policy_weight = float(row["policy_weight"])
    if "value_weight" in row:
        value_weight = float(row["value_weight"])

    return [
        state.astype(np.float32),
        policy.astype(np.float32),
        value,
        policy_weight,
        value_weight,
        source,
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

    source_policy_weight, source_value_weight = _source_weights(source)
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
        source_policy_weight,
        source_value_weight,
        source,
    ]


def _coerce_dataset_rows(dataset):
    rows = []
    for row in dataset:
        try:
            if isinstance(row, dict):
                coerced = _coerce_dict_row(row)
            else:
                coerced = _coerce_sequence_row(row)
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
        source = str(row[5])
        counts[source] += 1
        policy_weight_sums[source] += float(row[3])
        value_weight_sums[source] += float(row[4])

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
    with np.load(path, allow_pickle=True) as shard:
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
        sources = (
            shard["sources"]
            if "sources" in shard
            else np.full(len(states), fallback_source, dtype=object)
        )
        policy_weights = shard["policy_weights"] if "policy_weights" in shard else None
        value_weights = shard["value_weights"] if "value_weights" in shard else None

        for idx in range(len(states)):
            row = {
                "state": states[idx],
                "policy_or_move": policies_or_moves[idx],
                "value": values[idx],
                "source": str(sources[idx]),
            }
            if policy_weights is not None:
                row["policy_weight"] = float(policy_weights[idx])
            if value_weights is not None:
                row["value_weight"] = float(value_weights[idx])
            rows.append(row)

    return _coerce_dataset_rows(rows)


def _load_training_shard(path, fallback_source):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".npz":
        return _rows_from_npz(path, fallback_source)

    with open(path, "rb") as pickle_in:
        raw_rows = _apply_fallback_source(pickle.load(pickle_in), fallback_source)
        return _coerce_dataset_rows(raw_rows)


def load_external_training_rows():
    source_dirs = [
        ("lichess", HUMAN_DATA_DIR),
        ("book", BOOK_DATA_DIR),
        ("solved", SOLVED_DATA_DIR),
    ]
    loaded_rows = []
    loaded_files = 0

    for source, folder in source_dirs:
        files = _iter_shard_files(folder)
        if not files:
            continue
        print(f"loading {len(files)} {source} shard files from {folder}")

        for path in files:
            try:
                shard_rows = _load_training_shard(path, source)
                loaded_rows.extend(shard_rows)
                loaded_files += 1
                loaded_rows = _cap_rows(loaded_rows, MAX_EXTERNAL_POSITIONS)
            except Exception as exc:
                print(f"Error loading external shard {path}: {exc}")

    print(f"loaded {loaded_files} external shard files")
    loaded_rows = _cap_rows(loaded_rows, MAX_EXTERNAL_POSITIONS)
    describe_rows(loaded_rows, "external training data")
    return loaded_rows


def apply_source_fraction_limits(rows):
    if not rows:
        return rows

    kept = list(rows)
    for source, limit in SOURCE_FRACTION_LIMITS.items():
        if limit >= 1.0:
            continue
        if limit <= 0.0:
            kept = [row for row in kept if str(row[5]) != source]
            continue

        while kept:
            total = len(kept)
            source_rows = [row for row in kept if str(row[5]) == source]
            max_source_rows = int(limit * total)
            if len(source_rows) <= max_source_rows:
                break

            keep_source = set(
                id(row) for row in random.sample(source_rows, max_source_rows)
            )
            kept = [
                row
                for row in kept
                if str(row[5]) != source or id(row) in keep_source
            ]

    return kept


def _cap_rows(rows, limit):
    if limit <= 0 or len(rows) <= limit:
        return rows
    return random.sample(rows, limit)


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

        all_files = [
            os.path.join(prev_iter_folder, file) for file in os.listdir(prev_iter_folder)
        ]
        keep_ratio = max(0.0, 1.0 - (iteration - prev_iter) * 0.25)
        num_files_to_load = int(len(all_files) * keep_ratio)
        total_loaded_files += num_files_to_load

        print(f"loading {num_files_to_load} files from iter{prev_iter}")

        if num_files_to_load < 1:
            break

        files_to_load = random.sample(all_files, num_files_to_load)

        for file in files_to_load:
            try:
                with open(file, "rb") as pickle_in:
                    loaded_rows.extend(_coerce_dataset_rows(pickle.load(pickle_in)))
                loaded_rows = _cap_rows(loaded_rows, MAX_REPLAY_POSITIONS)
            except Exception as e:
                print(f"Error loading {file}: {e}")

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

    missing = [key for key in current_state.keys() if key not in compatible]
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


def train(net, dataset, iteration=0):
    load_settings()

    rows = _cap_rows(_coerce_dataset_rows(dataset), MAX_TRAIN_POSITIONS)
    describe_rows(rows, "current iteration data")
    previous_games = load_some_previous_games(iteration - 1)
    if len(previous_games) > 0:
        rows.extend(previous_games.tolist())
        rows = _cap_rows(rows, MAX_TRAIN_POSITIONS)
    describe_rows(rows, "self-play plus replay data")

    external_rows = load_external_training_rows()
    if external_rows:
        rows.extend(external_rows)
        describe_rows(rows, "combined data before source limits")
        rows = apply_source_fraction_limits(rows)
        rows = _cap_rows(rows, MAX_TRAIN_POSITIONS)

    describe_rows(rows, "combined training data")

    if len(rows) < 2:
        print("Not enough compatible training rows; skipping training")
        return None

    dataset = np.array(rows, dtype=object)
    np.random.shuffle(dataset)

    net.to(DEVICE)
    net.train()

    criterion = ChessLoss().to(DEVICE)
    optimizer = optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA
    )
    scaler = GradScaler(enabled=torch.cuda.is_available())

    split_idx = max(1, int(len(dataset) * 0.85))
    if split_idx >= len(dataset):
        split_idx = len(dataset) - 1

    train_set = BoardData(dataset[:split_idx])
    val_set = BoardData(dataset[split_idx:])
    print(f"train source counts: {dict(train_set.source_counts())}")
    print(f"validation source counts: {dict(val_set.source_counts())}")

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory
    )

    best_val_loss = float("inf")
    best_checkpoint_path = f"model_data/{CHECKPOINT_PREFIX}_iter{iteration + 1}.pth.tar"
    saved_best = False
    counter = 0
    train_losses = []
    val_losses = []

    print(f"Process ID: {os.getpid()} Training...")

    for epoch in range(NUM_EPOCHS):
        net.train()
        total_train_loss = 0.0
        total_train_policy_loss = 0.0
        total_train_value_loss = 0.0

        for i, data in enumerate(train_loader, 0):
            state, policy, value, policy_weight, value_weight, _ = data
            state = state.to(DEVICE).float()
            policy = policy.to(DEVICE).float()
            value = value.to(DEVICE).float()
            policy_weight = policy_weight.to(DEVICE).float()
            value_weight = value_weight.to(DEVICE).float()

            with autocast(enabled=torch.cuda.is_available()):
                policy_pred, value_pred = net(state)
                loss, policy_loss, value_loss = criterion(
                    value,
                    value_pred,
                    policy,
                    policy_pred,
                    policy_weight,
                    value_weight,
                    return_parts=True,
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            total_train_loss += loss.item()
            total_train_policy_loss += policy_loss.item()
            total_train_value_loss += value_loss.item()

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

        net.eval()
        total_val_loss = 0.0
        total_val_policy_loss = 0.0
        total_val_value_loss = 0.0

        with torch.no_grad():
            for i, data in enumerate(val_loader, 0):
                state, policy, value, policy_weight, value_weight, _ = data
                state = state.to(DEVICE).float()
                policy = policy.to(DEVICE).float()
                value = value.to(DEVICE).float()
                policy_weight = policy_weight.to(DEVICE).float()
                value_weight = value_weight.to(DEVICE).float()

                policy_pred, value_pred = net(state)
                loss, policy_loss, value_loss = criterion(
                    value,
                    value_pred,
                    policy,
                    policy_pred,
                    policy_weight,
                    value_weight,
                    return_parts=True,
                )
                total_val_loss += loss.item()
                total_val_policy_loss += policy_loss.item()
                total_val_value_loss += value_loss.item()

        avg_train_loss = total_train_loss / max(1, len(train_loader))
        avg_val_loss = total_val_loss / max(1, len(val_loader))
        avg_train_policy_loss = total_train_policy_loss / max(1, len(train_loader))
        avg_train_value_loss = total_train_value_loss / max(1, len(train_loader))
        avg_val_policy_loss = total_val_policy_loss / max(1, len(val_loader))
        avg_val_value_loss = total_val_value_loss / max(1, len(val_loader))

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        print(
            f"Epoch {epoch + 1}: train_loss={avg_train_loss:.6f} "
            f"(policy={avg_train_policy_loss:.6f}, value={avg_train_value_loss:.6f}), "
            f"val_loss={avg_val_loss:.6f} "
            f"(policy={avg_val_policy_loss:.6f}, value={avg_val_value_loss:.6f})"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
            print("Early stopping counter reset")
            save_model_checkpoint(net, best_checkpoint_path)
            saved_best = True
        else:
            counter += 1
            print(f"Early stopping counter: {counter} out of {PATIENCE}")
            print(f"Best val loss: {best_val_loss}")
            print(f"Avg val loss: {avg_val_loss}")

        if counter >= PATIENCE:
            print("Early stopping")
            break

        scheduler.step()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    epoch_range = range(1, len(train_losses) + 1)

    ax1.plot(epoch_range, train_losses, label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train Loss vs Epoch")
    ax1.legend()

    ax2.plot(epoch_range, val_losses, label="Validation Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Validation Loss vs Epoch")
    ax2.legend()

    plt.savefig(f"loss_vs_epoch_iter{iteration}.png")
    plt.close(fig)

    if saved_best:
        load_model_checkpoint(net, best_checkpoint_path, strict=True)
        return best_checkpoint_path
    return None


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
        f"Initial network created with {NUM_RESIDUAL_BLOCKS} residual blocks, "
        f"{CONV_CHANNELS} channels, WDL value head"
    )
    return net
