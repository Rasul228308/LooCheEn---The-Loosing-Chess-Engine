"""BetaChess data loading — NPZ/pickle shards, Lichess state, dataset classes."""

import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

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
        "opening_book": (d.opening_book_policy_weight, d.opening_book_value_weight, 0.0),
        "unknown": (d.unknown_policy_weight, d.unknown_value_weight, 0.0),
    }
    pw, vw, mw = sw.get(source, sw["unknown"])
    return pw, vw, mw


# ---------------------------------------------------------------------------
# Columnar training-data representation (Phase: columnar end-to-end)
#
# The on-disk NPZ shards are already columnar (states / policies|moves /
# values / sources / weights as typed (N, ...) arrays). The legacy loader
# (_rows_from_npz) took those arrays apart into ~8 per-row Python objects
# (np.asarray, .astype, float() boxings, str()) — ~400k rows x 8 allocations
# of build + teardown churn, measured at ~1100 s/iteration in the perf pass.
# The columnar path below keeps the data as typed contiguous arrays for the
# whole pipeline (load -> dedup -> fraction limits -> BoardData tensors).
# The per-row path survives only as the legacy fallback for old .pkl /
# "rows"-key .npz shards, bridged by rows_to_columnar.
# ---------------------------------------------------------------------------

# Source labels -> integer codes. Codes (int8) replace str()-per-row tags on
# the hot path while staying small enough for np.bincount / boolean masks.
SOURCE_CODES = {
    "selfplay": 0,
    "lichess": 1,
    "book": 2,
    "solved": 3,
    "legacy": 4,
    "opening_book": 5,
    "human": 6,
    "unknown": 7,
}
SOURCE_CODE_TO_LABEL = {code: label for label, code in SOURCE_CODES.items()}


def _normalize_source(label):
    """Canonicalize any source tag to one of SOURCE_CODES.

    Handles bytes (older latin1 pickles), case, and the "self_play" replay-
    loader fallback tag. Pre-fix, "self_play" rows fell through
    _source_weights' label dict to the *unknown* weights — a silent
    weighting bug the columnar path fixes by canonicalizing to "selfplay".
    """
    if isinstance(label, bytes):
        label = label.decode("latin1")
    label = str(label or "unknown").strip().lower().replace("-", "_")
    if label == "self_play":
        label = "selfplay"
    return SOURCE_CODES.get(label, SOURCE_CODES["unknown"])


@dataclass
class ColumnarData:
    """One shard's training data as typed columnar arrays (no per-row objects).

    Field layout mirrors the row contract [state, policy, value, q_value,
    policy_weight, value_weight, source, moves_left] so the columnar path is
    drop-in equivalent to the legacy row path everywhere a row list was used.
    """

    states: np.ndarray  # (N, 8, 8, 16) float32, HWC like the row path
    policies: np.ndarray  # (N, 4672) float32
    values: np.ndarray  # (N,) float32
    q_values: np.ndarray  # (N,) float32
    policy_weights: np.ndarray  # (N,) float32
    value_weights: np.ndarray  # (N,) float32
    sources: np.ndarray  # (N,) int8 codes (see SOURCE_CODES)
    moves_left: np.ndarray  # (N,) float32 (NaN where unknown)

    def __len__(self):
        return len(self.states)

    def __bool__(self):
        # Truthiness = "has rows", so `if cd:` works like `if rows:` did.
        return len(self.states) > 0


def _one_hot_policies(move_indices):
    """Vectorized one-hot for (N,) scalar move indices -> (N, 4672) float32.

    Replaces the per-row _one_hot_policy loop (N x np.zeros + setitem).
    Same output as the legacy path, one allocation, ~1-2 s at 235k rows.
    """
    move_indices = np.asarray(move_indices, dtype=np.int64)
    bad = (move_indices < 0) | (move_indices >= MOVE_REPRESENTATION_SIZE)
    if np.any(bad):
        raise ValueError(f"move indices outside policy range: {move_indices[bad][:5]}")
    policies = np.zeros((len(move_indices), MOVE_REPRESENTATION_SIZE), dtype=np.float32)
    policies[np.arange(len(move_indices)), move_indices] = 1.0
    return policies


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

    # Loader-contract rows (the 8-field format produced by _rows_from_npz /
    # legacy shards): [state, policy, value, q_value, pw, vw, source,
    # moves_left]. Re-coercing them must be lossless — the legacy branch
    # below only reads the source from positions 3/4 (the short-row
    # contract), which silently reset source -> selfplay, q_value -> value
    # and moves_left -> NaN whenever loader output was re-coerced.
    if len(row) >= 8 and isinstance(row[6], str):
        source = row[6].lower()
        q_value = float(row[3])
        moves_left = float(row[7])
        source_policy_weight, source_value_weight, _ = _source_weights(source)
        policy_weight = float(row[4]) if np.isscalar(row[4]) else source_policy_weight
        value_weight = float(row[5]) if np.isscalar(row[5]) else source_value_weight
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


def describe_columnar(cd, label):
    """describe_rows twin over ColumnarData (np.bincount, no per-row loop).

    Counts and weight sums are computed per source code with masks — the
    legacy version walked every row and str()-tagged it per call.
    """
    if cd is None or len(cd) == 0:
        print(f"{label}: no compatible rows")
        return

    print(f"{label}: {len(cd)} compatible rows")
    codes, counts = np.unique(cd.sources, return_counts=True)
    for code, count in zip(codes, counts, strict=True):
        src = SOURCE_CODE_TO_LABEL.get(int(code), "unknown")
        mask = cd.sources == code
        print(
            f"  {src}: count={int(count)}, "
            f"policy_weight_sum={float(cd.policy_weights[mask].sum()):.2f}, "
            f"value_weight_sum={float(cd.value_weights[mask].sum()):.2f}"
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

        spw, svw, _ = _source_weights(fallback_source)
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


def _rows_from_npz_columnar(path, fallback_source):
    """Load a columnar NPZ shard straight into ColumnarData (no per-row objects).

    This is the fix for the measured ~1100 s/iteration "per-row Python object
    tax": _rows_from_npz rebuilt ~8 Python objects per row (np.asarray /
    .astype copies, float() boxings, str()) and then train() tore them down
    again under memory pressure. Here the typed arrays come straight out of
    the file. Returns None when the shard is not in the columnar schema so
    callers can fall back to the legacy row path.

    Handles the three policy variants written across the repo:
      policies     (N, 4672) full policies          — self-play shards
      moves        (N,) scalar move indices         — importer human schema
      move_indices (N,) scalar indices              — legacy solved shards
    """
    with np.load(path, allow_pickle=True, encoding="latin1") as shard:
        if "rows" in shard or "states" not in shard:
            return None

        states = shard["states"]
        n = len(states)
        if n == 0:
            return None

        if "policies" in shard:
            policies = np.asarray(shard["policies"], dtype=np.float32)
        elif "moves" in shard:
            policies = _one_hot_policies(shard["moves"])
        elif "move_indices" in shard:
            policies = _one_hot_policies(shard["move_indices"])
        else:
            return None

        values = (
            np.asarray(shard["values"], dtype=np.float32)
            if "values" in shard
            else np.zeros(n, dtype=np.float32)
        )
        q_values = (
            np.asarray(shard["q_values"], dtype=np.float32) if "q_values" in shard else values.copy()
        )
        moves_left = (
            np.asarray(shard["moves_left"], dtype=np.float32)
            if "moves_left" in shard
            else np.full(n, np.nan, dtype=np.float32)
        )
        # Weight defaults mirror the legacy loader: fallback-source config.
        spw, svw, _ = _source_weights(fallback_source)
        policy_weights = (
            np.asarray(shard["policy_weights"], dtype=np.float32)
            if "policy_weights" in shard
            else np.full(n, spw, dtype=np.float32)
        )
        value_weights = (
            np.asarray(shard["value_weights"], dtype=np.float32)
            if "value_weights" in shard
            else np.full(n, svw, dtype=np.float32)
        )
        # Sources: object column of labels (or a scalar fallback) -> int8
        # codes. The per-item normalize loop is O(N) cheap string work
        # (~0.1 s at 235k) — NOT the allocation-heavy tax the columnar path
        # removes (those were 8 numpy objects per row, reallocated twice).
        if "sources" in shard:
            raw_sources = shard["sources"]
            if raw_sources.ndim == 0:
                sources = np.full(n, _normalize_source(raw_sources.item()), dtype=np.int8)
            else:
                sources = np.array([_normalize_source(s) for s in raw_sources], dtype=np.int8)
        else:
            sources = np.full(n, _normalize_source(fallback_source), dtype=np.int8)

        return ColumnarData(
            states=np.asarray(states, dtype=np.float32),
            policies=policies,
            values=values,
            q_values=q_values,
            policy_weights=policy_weights,
            value_weights=value_weights,
            sources=sources,
            moves_left=moves_left,
        )


def rows_to_columnar(rows):
    """Stack the legacy per-row representation into ColumnarData.

    Bridge for legacy .pkl / "rows"-key .npz shards and for any caller that
    still builds rows. One-time cost; once every shard is columnar this path
    only sees genuinely legacy data (see data_generation/to_columnar.py).
    """
    if not rows:
        return None
    states = np.stack([np.asarray(r[0], dtype=np.float32) for r in rows])
    policies = np.stack([np.asarray(r[1], dtype=np.float32) for r in rows])
    values = np.asarray([float(r[2]) for r in rows], dtype=np.float32)
    q_values = np.asarray([float(r[3]) for r in rows], dtype=np.float32)
    policy_weights = np.asarray([float(r[4]) for r in rows], dtype=np.float32)
    value_weights = np.asarray([float(r[5]) for r in rows], dtype=np.float32)
    sources = np.asarray([_normalize_source(r[6]) for r in rows], dtype=np.int8)
    moves_left = np.asarray(
        [float(r[7]) if len(r) > 7 else float("nan") for r in rows], dtype=np.float32
    )
    return ColumnarData(
        states=states,
        policies=policies,
        values=values,
        q_values=q_values,
        policy_weights=policy_weights,
        value_weights=value_weights,
        sources=sources,
        moves_left=moves_left,
    )


def _load_training_shard(path, fallback_source):
    """Load one shard as ColumnarData (None when it holds no compatible rows).

    Columnar NPZ shards load straight into typed arrays; legacy .pkl /
    "rows"-key .npz shards go through the per-row coercion and are stacked
    by rows_to_columnar (the documented legacy fallback — see
    data_generation/to_columnar.py for converting them permanently).
    """
    import pickle

    extension = os.path.splitext(path)[1].lower()
    if extension == ".npz":
        cd = _rows_from_npz_columnar(path, fallback_source)
        if cd is not None:
            return cd
        return rows_to_columnar(_rows_from_npz(path, fallback_source))

    with open(path, "rb") as pickle_in:
        raw_rows = _apply_fallback_source(pickle.load(pickle_in), fallback_source)
        return rows_to_columnar(_coerce_dataset_rows(raw_rows))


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
        free_ram_mb = None
        try:
            from resources import get_hardware

            free_ram_mb = get_hardware().ram_available_mb or None
        except Exception:
            free_ram_mb = None
        if not free_ram_mb:
            import psutil

            free_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
        safe_for_lichess_mb = free_ram_mb * 0.5
        max_shards = max(8, min(_max_shards, int(safe_for_lichess_mb)))
        return max_shards
    except ImportError:
        return _max_shards


def load_external_training_rows(cfg=None):
    """Load external (human/book/solved/legacy/opening) data as ColumnarData.

    Returns (ColumnarData | None, lichess_exhausted). Shards are loaded
    columnar and concatenated in bounded batches — the per-shard
    ``gc.collect()`` of the legacy version existed only to recycle the
    per-row object churn and is gone with it.
    """
    if cfg is not None:
        d = cfg.data
        _human = d.human_data_dir
        _book = d.book_data_dir
        _solved = d.solved_data_dir
        _legacy = d.legacy_data_dir
        _opening = d.opening_book_data_dir
        _max_ext = d.max_external_positions
        _window_aware = d.lichess_window_ram_aware
    else:
        d = _get_data_defaults()
        _human = d.human_data_dir
        _book = d.book_data_dir
        _solved = d.solved_data_dir
        _legacy = d.legacy_data_dir
        _opening = d.opening_book_data_dir
        _max_ext = d.max_external_positions
        _window_aware = d.lichess_window_ram_aware

    source_dirs = [
        ("lichess", _human),
        ("book", _book),
        ("solved", _solved),
        ("legacy", _legacy),
        ("opening_book", _opening),
    ]
    loaded_cd = None
    loaded_files = 0
    lichess_exhausted = False

    def _absorb(pending_shards):
        """Concatenate a batch of shards and keep the cap bounded.

        Concatenating every shard individually would be O(n^2) copies, so
        shards accumulate and flush in batches; the running total is capped
        at _max_ext after each flush (same bound the legacy loader kept).
        """
        nonlocal loaded_cd, loaded_files
        batch = _concat_columnar(pending_shards)
        if batch is None:
            return
        loaded_cd = batch if loaded_cd is None else _concat_columnar([loaded_cd, batch])
        if len(loaded_cd) > _max_ext:
            loaded_cd = _cap_columnar(loaded_cd, _max_ext)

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
            pending = []
            pending_total = 0
            for path in selected_files:
                try:
                    cd = _load_training_shard(path, source)
                    if cd is None or len(cd) == 0:
                        continue
                    pending.append(cd)
                    pending_total += len(cd)
                    loaded_files += 1
                    if pending_total >= _max_ext:
                        _absorb(pending)
                        pending = []
                        pending_total = 0
                except Exception as exc:
                    print(f"Error loading external shard {path}: {exc}")
            _absorb(pending)
            continue

        print(f"loading {len(files)} {source} shard files from {folder}")
        pending = []
        pending_total = 0
        for path in files:
            try:
                cd = _load_training_shard(path, source)
                if cd is None or len(cd) == 0:
                    continue
                pending.append(cd)
                pending_total += len(cd)
                loaded_files += 1
                if pending_total >= _max_ext:
                    _absorb(pending)
                    pending = []
                    pending_total = 0
            except Exception as exc:
                print(f"Error loading external shard {path}: {exc}")
        _absorb(pending)

    print(f"loaded {loaded_files} external shard files")
    loaded_cd = _cap_columnar(loaded_cd, _max_ext)
    describe_columnar(loaded_cd, "external training data")
    return loaded_cd, lichess_exhausted


def apply_source_fraction_limits(rows, fraction_limits=None):
    if not rows:
        return rows

    if fraction_limits is None:
        d = _get_data_defaults()
        fraction_limits = {
            "lichess": d.max_lichess_fraction,
            "book": d.max_book_fraction,
            "solved": d.max_solved_fraction,
            "legacy": d.max_legacy_fraction,
            "opening_book": d.max_opening_book_fraction,
        }

    kept = list(rows)
    total = len(rows)
    for source, limit in fraction_limits.items():
        if limit >= 1.0:
            continue
        if limit <= 0.0:
            kept = [row for row in kept if str(row[6]) != source]
            continue

        source_indices = [i for i, row in enumerate(kept) if str(row[6]) == source]
        max_source_rows = int(limit * total)
        if len(source_indices) > max_source_rows:
            keep_set = set(random.sample(source_indices, max_source_rows))
            kept = [row for i, row in enumerate(kept) if str(row[6]) != source or i in keep_set]

    return kept


def apply_source_fraction_limits_columnar(cd, fraction_limits=None):
    """Vectorized source-fraction limiting (int codes + boolean masks).

    The legacy apply_source_fraction_limits rescans the (shrinking) kept
    rows per source with str(row[6]) comparisons — O(sources x N) Python
    work. Here each source is one code mask on the kept set, and dropping is
    a single np.random.choice of indices. Drop amounts match the legacy
    semantics exactly (progressive per-source filtering); only the RNG
    differs (numpy vs the random module), so the *sets* differ but the
    per-source counts and total are identical.
    """
    if cd is None or len(cd) == 0:
        return cd

    if fraction_limits is None:
        d = _get_data_defaults()
        fraction_limits = {
            "lichess": d.max_lichess_fraction,
            "book": d.max_book_fraction,
            "solved": d.max_solved_fraction,
            "legacy": d.max_legacy_fraction,
            "opening_book": d.max_opening_book_fraction,
        }

    keep = np.ones(len(cd), dtype=bool)
    for source, limit in fraction_limits.items():
        code = SOURCE_CODES.get(source)
        if code is None or limit >= 1.0:
            continue
        kept_pos = np.flatnonzero(keep)
        mask = cd.sources[kept_pos] == code
        count = int(mask.sum())
        if count == 0:
            continue
        if limit <= 0.0:
            keep[kept_pos[mask]] = False
            continue
        max_source_rows = int(limit * len(cd))
        if count > max_source_rows:
            drop_rel = np.random.choice(np.flatnonzero(mask), count - max_source_rows, replace=False)
            keep[kept_pos[drop_rel]] = False

    if keep.all():
        return cd
    return _slice_columnar(cd, np.flatnonzero(keep))


def _cap_rows(rows, limit):
    if limit <= 0 or len(rows) <= limit:
        return rows
    return random.sample(rows, limit)


def _slice_columnar(cd, idx):
    """Index a ColumnarData by an integer array or a slice.

    Shared by cap / dedup / fraction-limiting / train-val splits. Integer
    arrays fancy-index (copies); slices keep views (zero-copy, used by the
    train/val split so the two sets share one allocation).
    """
    return ColumnarData(
        states=cd.states[idx],
        policies=cd.policies[idx],
        values=cd.values[idx],
        q_values=cd.q_values[idx],
        policy_weights=cd.policy_weights[idx],
        value_weights=cd.value_weights[idx],
        sources=cd.sources[idx],
        moves_left=cd.moves_left[idx],
    )


def _concat_columnar(shards):
    """Concatenate ColumnarData shards into one (np.concatenate per field).

    Returns None when every input is empty/None — callers treat None the
    same way they treated an empty row list. Shards are single allocations,
    so this is one copy per field per call (no per-row work).
    """
    shards = [s for s in shards if s is not None and len(s) > 0]
    if not shards:
        return None
    if len(shards) == 1:
        return shards[0]
    return ColumnarData(
        states=np.concatenate([s.states for s in shards]),
        policies=np.concatenate([s.policies for s in shards]),
        values=np.concatenate([s.values for s in shards]),
        q_values=np.concatenate([s.q_values for s in shards]),
        policy_weights=np.concatenate([s.policy_weights for s in shards]),
        value_weights=np.concatenate([s.value_weights for s in shards]),
        sources=np.concatenate([s.sources for s in shards]),
        moves_left=np.concatenate([s.moves_left for s in shards]),
    )


def _estimate_columnar_memory(cd):
    """Memory footprint of a ColumnarData (replaces the rows-list estimator).

    The legacy _estimate_dataset_memory sampled a row and extrapolated;
    here the arrays ARE the representation, so their nbytes is exact.
    """
    if cd is None:
        return 0
    return int(
        cd.states.nbytes
        + cd.policies.nbytes
        + cd.values.nbytes
        + cd.q_values.nbytes
        + cd.policy_weights.nbytes
        + cd.value_weights.nbytes
        + cd.sources.nbytes
        + cd.moves_left.nbytes
    )


def _cap_columnar(cd, limit):
    """Cap a ColumnarData by random row selection (index slice, no row objects).

    Legacy _cap_rows does random.sample over the row list; the columnar twin
    samples positions and slices the arrays.
    """
    if limit <= 0 or len(cd) <= limit:
        return cd
    idx = np.sort(random.sample(range(len(cd)), limit))
    return _slice_columnar(cd, idx)


def dedup_columnar(cd):
    """Deduplicate by exact state bytes, order-preserving, vectorized.

    Legacy dedup hashed np.asarray(row[0]).tobytes() per row (~26 s at 165k
    rows). Here rows are sorted by a cheap (byte-sum, byte-xor) hash key —
    equal rows always share the key, so they become adjacent, and full 4KB
    equality is then only compared between same-key neighbors (a handful of
    memcmp calls on real data instead of a full np.unique sort of 4096-wide
    rows, measured 67 s). Equal keys with unequal rows are compared and
    correctly kept. Sorting the kept first-occurrence indices restores the
    legacy set()-like order.
    """
    if cd is None or len(cd) < 2:
        return cd
    view = np.ascontiguousarray(cd.states).view(np.uint8).reshape(len(cd), -1)
    key_sum = view.sum(axis=1, dtype=np.uint64)
    key_xor = np.bitwise_xor.reduce(view, axis=1)
    order = np.lexsort((key_xor, key_sum))
    rows = view[order]
    keep = np.ones(len(rows), dtype=bool)
    if len(rows) > 1:
        s = key_sum[order]
        x = key_xor[order]
        same_key = (s[:-1] == s[1:]) & (x[:-1] == x[1:])
        for i in np.flatnonzero(same_key):
            if np.array_equal(rows[i], rows[i + 1]):
                keep[i + 1] = False
    first_idx = np.sort(order[keep])
    if len(first_idx) == len(cd):
        return cd
    return _slice_columnar(cd, first_idx)


def load_some_previous_games(iteration):
    """Load replay rows from previous iterations as a single ColumnarData.

    Returns None when nothing is loaded (previously an empty object array).
    Sentinel ``*_done`` files are skipped outright — they are text markers,
    not shards, and only ever produced "unpickling stack underflow" noise.
    """
    if iteration < 0:
        print("loaded 0 files")
        return None

    from config import load_config

    _max_replay = load_config().training.max_replay_positions

    loaded_cd = None
    total_loaded_files = 0

    for prev_iter in range(iteration, -1, -1):
        prev_iter_folder = f"datasets/iter{prev_iter}"

        if not os.path.exists(prev_iter_folder):
            continue

        all_files = [
            os.path.join(prev_iter_folder, file)
            for file in os.listdir(prev_iter_folder)
            if not file.endswith("_done")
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
                cd = _load_training_shard(file, "self_play")
                if cd is not None and len(cd) > 0:
                    loaded_cd = cd if loaded_cd is None else _concat_columnar([loaded_cd, cd])
            except Exception as e:
                print(f"Error loading {file}: {e}")

        # Cap incrementally like the legacy loader did, so replay memory
        # stays bounded while walking back through the iteration folders.
        if loaded_cd is not None:
            loaded_cd = _cap_columnar(loaded_cd, _max_replay)

    print(f"loaded {total_loaded_files} files")
    return loaded_cd


class BoardData:
    """PyTorch Dataset wrapping training positions as contiguous tensors.

    Two construction paths:
      - ``BoardData(dataset)``: legacy — numpy *object* array of per-row
        lists, stacked once in __init__ (kept for tests + legacy callers).
      - ``BoardData.from_columns(cd)``: columnar — receives a ColumnarData of
        already-stacked typed arrays and skips the intermediate object
        representation entirely (the fix for the ~1100 s/iter per-row object
        tax measured in the perf pass).

    __getitem__ is pure tensor indexing in both cases. (Per-sample
    conversion in __getitem__ measured 0.006 ms/sample pre-vectorization —
    the loader cost was dominated by numpy->torch collation, ~37 ms/batch at
    256 on the dev box.)
    """

    def __init__(self, dataset, augment_symmetry=False):
        # dataset[:, 0] states are (H, W, C) = (8, 8, 16); stack once and
        # transpose vectorized to (N, C, H, W).
        states = np.stack(dataset[:, 0]).transpose(0, 3, 1, 2)
        self.X = torch.from_numpy(np.ascontiguousarray(states)).float()
        self.y_p = torch.from_numpy(np.stack(dataset[:, 1]).astype(np.float32))
        self.y_v = torch.from_numpy(np.asarray(dataset[:, 2], dtype=np.float32))
        self.y_q = torch.from_numpy(np.asarray(dataset[:, 3], dtype=np.float32))
        self.policy_weights = torch.from_numpy(np.asarray(dataset[:, 4], dtype=np.float32))
        self.value_weights = torch.from_numpy(np.asarray(dataset[:, 5], dtype=np.float32))
        self.sources = [str(source) for source in dataset[:, 6]]
        self.moves_left = torch.from_numpy(np.asarray(dataset[:, 7], dtype=np.float32))
        self.augment_symmetry = augment_symmetry
        # Free the object-array wrappers (raw numpy arrays are kept alive by
        # the tensors above, so this releases only row objects).
        del dataset

    @classmethod
    def from_columns(cls, cd, augment_symmetry=False):
        """Build BoardData from a ColumnarData without per-row objects.

        The legacy __init__ takes a numpy object array and stacks it; this
        path receives already-stacked typed arrays (straight from the NPZ
        shards via _rows_from_npz_columnar) and only does the HWC -> CHW
        transpose. `cls.__new__` skips the object-array init so no per-row
        Python object is ever materialized.
        """
        # (N, 8, 8, 16) HWC -> (N, 16, 8, 8) CHW, contiguous, zero-copy into
        # torch when the arrays are already f32-contiguous (npz default).
        self = cls.__new__(cls)
        self.X = torch.from_numpy(np.ascontiguousarray(cd.states.transpose(0, 3, 1, 2))).float()
        self.y_p = torch.from_numpy(np.ascontiguousarray(cd.policies)).float()
        self.y_v = torch.from_numpy(np.ascontiguousarray(cd.values)).float()
        self.y_q = torch.from_numpy(np.ascontiguousarray(cd.q_values)).float()
        self.policy_weights = torch.from_numpy(np.ascontiguousarray(cd.policy_weights)).float()
        self.value_weights = torch.from_numpy(np.ascontiguousarray(cd.value_weights)).float()
        # Source labels as a plain list (built once, ~30 ms at 235k): the
        # sampler and tests key off strings; codes stay the canonical int8
        # form on the data path.
        self.sources = [SOURCE_CODE_TO_LABEL.get(int(c), "unknown") for c in cd.sources.tolist()]
        self.moves_left = torch.from_numpy(np.ascontiguousarray(cd.moves_left)).float()
        self.augment_symmetry = augment_symmetry
        return self

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.augment_symmetry and random.random() < 0.5:
            # Rare path (disabled by default; policy-flip mapping is broken
            # per settings.json note) — operate via numpy on CPU tensors.
            state_hwc = self.X[idx].numpy().transpose(1, 2, 0)
            flipped_state = encoding.flip_board_lr(state_hwc)
            flipped_policy = encoding.flip_policy_lr(self.y_p[idx].numpy())
            return (
                torch.from_numpy(np.ascontiguousarray(flipped_state.transpose(2, 0, 1))),
                torch.from_numpy(flipped_policy),
                self.y_v[idx],
                self.y_q[idx],
                self.policy_weights[idx],
                self.value_weights[idx],
                self.sources[idx],
                self.moves_left[idx],
            )
        return (
            self.X[idx],
            self.y_p[idx],
            self.y_v[idx],
            self.y_q[idx],
            self.policy_weights[idx],
            self.value_weights[idx],
            self.sources[idx],
            self.moves_left[idx],
        )

    def source_counts(self):
        return Counter(source for source in self.sources)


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
        # Pointer-based epoch: each source pool is shuffled once, then
        # consumed front-to-back. The previous implementation rescanned every
        # pool per batch through a consumed-set (O(batches x total) — measured
        # ~1.3 s/batch at 165k rows, ~75% of every training epoch).
        pools = {s: list(idxs) for s, idxs in self.source_indices.items()}
        for s in pools:
            random.shuffle(pools[s])
        ptrs = dict.fromkeys(pools, 0)
        total_available = sum(len(v) for v in pools.values())
        emitted = 0
        while emitted < total_available:
            batch = []
            for src, max_count in self.quotas.items():
                pool = pools.get(src)
                if pool is None:
                    continue
                take = min(max_count, len(pool) - ptrs[src])
                if take > 0:
                    batch.extend(pool[ptrs[src] : ptrs[src] + take])
                    ptrs[src] += take
                    emitted += take
            needed = self.batch_size - len(batch)
            if needed > 0:
                # Fill from any remaining index, source order as fallback.
                for _src, pool in pools.items():
                    if needed <= 0:
                        break
                    take = min(needed, len(pool) - ptrs[_src])
                    if take > 0:
                        batch.extend(pool[ptrs[_src] : ptrs[_src] + take])
                        ptrs[_src] += take
                        emitted += take
                        needed -= take
            random.shuffle(batch)
            if batch:
                yield batch
