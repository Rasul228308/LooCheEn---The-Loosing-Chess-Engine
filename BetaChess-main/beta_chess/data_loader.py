"""BetaChess data loading — NPZ/pickle shards, Lichess state, dataset classes."""

import gc
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np

import encoding
from encoding import INPUT_CHANNELS, MOVE_REPRESENTATION_SIZE


def _get_data_defaults():
    """Lazy-load data config from cached config."""
    from config import load_config

    d = load_config().data
    return d


def _source_weights(source, cfg=None):
    source = str(source or "unknown").lower()
    if cfg is not None and source in cfg.data._phase_source_weights:
        return cfg.data._phase_source_weights[source]
    if cfg is None:
        from config import load_config

        cfg = load_config()
        if source in cfg.data._phase_source_weights:
            return cfg.data._phase_source_weights[source]
    d = _get_data_defaults()
    sw = {
        "selfplay": (d.selfplay_policy_weight, d.selfplay_value_weight, 1.0),
        "solved": (d.solved_policy_weight, d.solved_value_weight, 0.0),
        "book": (d.book_policy_weight, d.book_value_weight, 0.0),
        "lichess": (d.lichess_policy_weight, d.lichess_value_weight, 0.0),
        "stockfish": (d.stockfish_policy_weight, d.stockfish_value_weight, 0.0),
        "legacy": (d.legacy_policy_weight, d.legacy_value_weight, d.legacy_moves_left_weight),
        "opening_book": (d.opening_book_policy_weight, d.opening_book_value_weight, 0.0),
        "unknown": (d.unknown_policy_weight, d.unknown_value_weight, 0.0),
    }
    pw, vw, mw = sw.get(source, sw["unknown"])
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
    import pickle

    extension = os.path.splitext(path)[1].lower()
    if extension == ".npz":
        return _rows_from_npz(path, fallback_source)

    with open(path, "rb") as pickle_in:
        raw_rows = _apply_fallback_source(pickle.load(pickle_in), fallback_source)
        return _coerce_dataset_rows(raw_rows)


def _load_lichess_shard_state():
    d = _get_data_defaults()
    data_dir = d.human_data_dir
    if not data_dir or not os.path.isdir(data_dir):
        return None
    state_path = os.path.join(data_dir, "_shard_state.json")
    if os.path.exists(state_path):
        try:
            with open(state_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, KeyError):
            print(f"[ShardState] corrupt state file at {state_path}, reinitializing")
            os.remove(state_path)
    files = _iter_shard_files(data_dir)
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
    d = _get_data_defaults()
    data_dir = d.human_data_dir
    if not data_dir:
        return
    state_path = os.path.join(data_dir, "_shard_state.json")
    with open(state_path, "w") as f:
        json.dump(state, f)


def _ram_safe_lichess_shards(cfg=None):
    d = cfg.data if cfg is not None else _get_data_defaults()
    _ram_aware = d.lichess_window_ram_aware
    _max_shards = d.max_lichess_shards_per_iter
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
        d = _get_data_defaults()
        _human = d.human_data_dir
        _stockfish = d.stockfish_data_dir
        _book = d.book_data_dir
        _solved = d.solved_data_dir
        _legacy = d.legacy_data_dir
        _opening = d.opening_book_data_dir
        _max_ext = d.max_external_positions
        _window_aware = d.lichess_window_ram_aware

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
        d = _get_data_defaults()
        fraction_limits = {
            "lichess": d.max_lichess_fraction,
            "book": d.max_book_fraction,
            "solved": d.max_solved_fraction,
            "stockfish": d.max_stockfish_fraction,
            "legacy": d.max_legacy_fraction,
            "opening_book": d.max_opening_book_fraction,
        }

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


def load_some_previous_games(iteration):
    if iteration < 0:
        print("loaded 0 files")
        return np.array([], dtype=object)

    d = _get_data_defaults()
    _max_replay = d.max_replay_positions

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

        loaded_rows = _cap_rows(loaded_rows, _max_replay)

    print(f"loaded {total_loaded_files} files")

    if len(loaded_rows) == 0:
        return np.array([], dtype=object)

    return np.array(loaded_rows, dtype=object)


class BoardData:
    """PyTorch Dataset wrapping a numpy object array of training positions."""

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
    """Batch sampler that enforces per-source quotas in each batch."""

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
