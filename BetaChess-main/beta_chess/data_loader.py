"""BetaChess data loading — NPZ/pickle shards, Lichess state, dataset classes."""

import contextlib
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

import beta_chess.origin_provenance as _origin
from encoding import INPUT_CHANNELS, MOVE_REPRESENTATION_SIZE

# uint8 shards store the halfmove channel quantized to 0..255; decode by /255.
_U8_HALFMOVE_CHANNEL = 14
_U8_HALFMOVE_SCALE = 255.0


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
        # Reserved: Lichess bot/engine games (not present in the dataset yet).
        # Slightly above human-lichess defaults once they exist; tune then.
        "lichess_bot": (d.lichess_policy_weight * 1.5, d.lichess_value_weight * 1.5, 0.0),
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
    # Forward-compatibility slot: Lichess bot/engine games are NOT present in
    # the current dataset (human_antichess_strict is human-only, all rows
    # tagged "lichess"). Reserved so a future bot ingestion becomes a
    # first-class source with independent quota/weights, no loader surgery.
    "lichess_bot": 8,
    "oracle": 9,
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

    Policy targets are stored as a CSR-style sparse triple instead of the
    dense (N, 4672) float32 matrix (18.7 KB/row -> ~175 MB at 400k rows vs
    ~7.5 GB dense):
      policy_indices  (Σk,) int64   move indices with nonzero target mass
      policy_probs    (Σk,) float32 π(a) at those indices
      policy_row_ptr  (N+1,) int64  row boundaries (row i = [ptr[i], ptr[i+1)))
    k = 1 for single-move external data, ~20-50 for MCTS visit policies.
    """

    states: np.ndarray  # (N, 8, 8, 16) float32, HWC like the row path
    policy_indices: np.ndarray  # (Σk,) int64
    policy_probs: np.ndarray  # (Σk,) float32
    policy_row_ptr: np.ndarray  # (N+1,) int64
    values: np.ndarray  # (N,) float32
    q_values: np.ndarray  # (N,) float32
    policy_weights: np.ndarray  # (N,) float32
    value_weights: np.ndarray  # (N,) float32
    sources: np.ndarray  # (N,) int8 codes (see SOURCE_CODES)
    moves_left: np.ndarray  # (N,) float32 (NaN where unknown)
    # Legal-action mask (optional CSR, same layout as the policy triple):
    # legal_indices (Σm,) int64 legal action indices; legal_row_ptr (N+1,) int64.
    # Present only for sources that need legal-masked policy CE (human rows);
    # None elsewhere so self-play/legacy keep plain support-gather CE.
    legal_indices: np.ndarray | None = None
    legal_row_ptr: np.ndarray | None = None
    # Origin provenance (optional; only populated when origin tracking is enabled).
    # origin_kind: int8 (see beta_chess.origin_provenance). origin_iteration:
    # int32 self-play generation iteration, or a sentinel for non-self-play.
    # provenance_resolution: int8 dedup survivor-rule outcome code.
    origin_kind: np.ndarray | None = None
    origin_iteration: np.ndarray | None = None
    provenance_resolution: np.ndarray | None = None
    # Per-game value multiplier ``1/sqrt(game_length_plies)`` (optional).
    game_weights: np.ndarray | None = None

    def __len__(self):
        return len(self.states)

    def __bool__(self):
        # Truthiness = "has rows", so `if cd:` works like `if rows:` did.
        return len(self.states) > 0


def dense_to_sparse(policies):
    """Dense (N, 4672) policy matrix -> (indices, probs, row_ptr) CSR triple.

    Vectorized support extraction — no per-row Python loop. The inverse is
    _dense_reconstruct (used by tests to compare against the dense path).
    """
    n = len(policies)
    idx_flat = np.flatnonzero(policies)
    k = np.count_nonzero(policies, axis=1)
    row_ptr = np.concatenate([[0], np.cumsum(k)]).astype(np.int64)
    if n == 0 or idx_flat.size == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
            np.zeros(n + 1, dtype=np.int64),
        )
    row_ids = np.repeat(np.arange(n), k)
    indices = (idx_flat - row_ids * MOVE_REPRESENTATION_SIZE).astype(np.int64)
    probs = policies.ravel()[idx_flat].astype(np.float32)
    return indices, probs, row_ptr


def _dense_reconstruct(indices, probs, row_ptr, n):
    """Inverse of dense_to_sparse: (indices, probs, row_ptr) -> (N, 4672) f32.

    Test helper for equivalence checks against the legacy dense path.
    """
    out = np.zeros((n, MOVE_REPRESENTATION_SIZE), dtype=np.float32)
    if len(indices) == 0:
        return out
    row_ids = np.repeat(np.arange(n), np.diff(row_ptr))
    out[row_ids, indices] = probs
    return out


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

    Handles the four policy-target variants written across the repo:
      policy_indices/probs/row_ptr  (Σk,) CSR triple — new sparse schema
      policies          (N, 4672) full dense policies — pre-sparse shards
      moves             (N,) scalar move indices     — importer human schema
      move_indices      (N,) scalar indices          — legacy solved shards
    """
    with np.load(path, allow_pickle=True, encoding="latin1") as shard:
        if "rows" in shard or "states" not in shard:
            return None

        states = shard["states"]
        n = len(states)
        if n == 0:
            return None

        if "policy_indices" in shard and "policy_probs" in shard and "policy_row_ptr" in shard:
            row_ptr = np.asarray(shard["policy_row_ptr"], dtype=np.int64)
            indices = np.asarray(shard["policy_indices"], dtype=np.int64)
            probs = np.asarray(shard["policy_probs"], dtype=np.float32)
            # Validate the CSR invariant (len(ptr) == n+1, ptr[-1] == k);
            # a malformed sparse shard falls back to the dense column if
            # present instead of mis-indexing rows.
            if not (len(row_ptr) == n + 1 and row_ptr[-1] == len(indices) and len(indices) == len(probs)):
                row_ptr = indices = probs = None
            if indices is None:
                if "policies" in shard:
                    indices, probs, row_ptr = dense_to_sparse(
                        np.asarray(shard["policies"], dtype=np.float32)
                    )
                else:
                    return None
        elif "policies" in shard:
            indices, probs, row_ptr = dense_to_sparse(np.asarray(shard["policies"], dtype=np.float32))
        elif "moves" in shard:
            indices = np.asarray(shard["moves"], dtype=np.int64)
            probs = np.ones(n, dtype=np.float32)
            row_ptr = np.arange(n + 1, dtype=np.int64)
        elif "move_indices" in shard:
            indices = np.asarray(shard["move_indices"], dtype=np.int64)
            probs = np.ones(n, dtype=np.float32)
            row_ptr = np.arange(n + 1, dtype=np.int64)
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
            policy_indices=indices,
            policy_probs=probs,
            policy_row_ptr=row_ptr,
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
    # Legacy rows carry dense policies (one-hot or soft visit distributions);
    # sparse-ify once here so every downstream consumer sees the same CSR
    # representation.
    indices, probs, row_ptr = dense_to_sparse(
        np.stack([np.asarray(r[1], dtype=np.float32) for r in rows])
    )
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
        policy_indices=indices,
        policy_probs=probs,
        policy_row_ptr=row_ptr,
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
    loaded_cd = tag_external(loaded_cd)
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


def _origin_arrays(cd):
    """Return (kind, iteration, resolution) arrays or (None, None, None).

    Only materializes arrays when origin tracking is enabled; when disabled the
    caller sees None and the existing data path is unchanged.
    """
    if cd is None:
        return None, None, None
    if cd.origin_kind is not None:
        return cd.origin_kind, cd.origin_iteration, cd.provenance_resolution
    if not _origin.enabled():
        return None, None, None
    n = len(cd)
    kind = np.empty(n, dtype=np.int8)
    for i, c in enumerate(cd.sources.tolist()):
        kind[i] = _origin.kind_from_source_code(c)
    it = np.empty(n, dtype=np.int32)
    for i, k in enumerate(kind.tolist()):
        it[i] = _origin.default_iteration_for_kind(k)
    res = np.full(n, _origin.RESOLUTION_SINGLETON, dtype=np.int8)
    return kind, it, res


def _attach_origin(res, kind, iteration, resolution=None):
    """Assign origin arrays onto a freshly built ColumnarData (no data copy)."""
    if kind is None:
        return res
    res.origin_kind = kind
    res.origin_iteration = iteration
    res.provenance_resolution = (
        resolution if resolution is not None else np.full(len(res), _origin.RESOLUTION_SINGLETON, dtype=np.int8)
    )
    return res


def tag_selfplay(cd, iteration):
    """Tag a self-play slice (fresh or replay) with its origin generation."""
    if cd is None or len(cd) == 0 or not _origin.enabled():
        return cd
    n = len(cd)
    res = _copy_shell(cd)
    res.origin_kind = np.full(n, _origin.ORIGIN_SELFPLAY, dtype=np.int8)
    res.origin_iteration = np.full(n, int(iteration), dtype=np.int32)
    res.provenance_resolution = np.full(n, _origin.RESOLUTION_SINGLETON, dtype=np.int8)
    return res


def tag_external(cd):
    """Tag non-self-play rows with source-derived kinds and sentinel iterations."""
    if cd is None or len(cd) == 0 or not _origin.enabled():
        return cd
    n = len(cd)
    kind = np.empty(n, dtype=np.int8)
    for i, c in enumerate(cd.sources.tolist()):
        kind[i] = _origin.kind_from_source_code(c)
    it = np.empty(n, dtype=np.int32)
    for i, k in enumerate(kind.tolist()):
        it[i] = _origin.default_iteration_for_kind(k)
    return _attach_origin(
        _copy_shell(cd), kind, it, np.full(n, _origin.RESOLUTION_SINGLETON, dtype=np.int8)
    )


def _legal_mask_after_index(cd, idx):
    """Slice/permute the optional legal-mask CSR to match a row index.

    Mirrors the policy-triple handling in _slice_columnar: a ``slice`` keeps
    arrays zero-copy and re-bases ``legal_row_ptr``; an integer array permutes
    the legal elements by row position. Returns ``(None, None)`` when the
    source carries no legal mask.
    """
    if cd.legal_indices is None or cd.legal_row_ptr is None:
        return None, None
    if isinstance(idx, slice):
        start, stop, step = idx.indices(len(cd))
        if step != 1 or stop <= start:
            return _legal_mask_after_index(cd, np.arange(len(cd))[idx])
        lptr = cd.legal_row_ptr
        return cd.legal_indices[lptr[start] : lptr[stop]], lptr[start : stop + 1] - lptr[start]
    idx = np.asarray(idx, dtype=np.int64)
    n = len(cd)
    row_ids = np.repeat(np.arange(n), np.diff(cd.legal_row_ptr))
    pos = np.full(n, -1, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    element_pos = pos[row_ids]
    keep = element_pos >= 0
    order = np.argsort(element_pos[keep], kind="stable")
    new_ptr = np.concatenate([[0], np.cumsum(np.diff(cd.legal_row_ptr)[idx])]).astype(np.int64)
    return cd.legal_indices[keep][order], new_ptr


def _copy_shell(cd):
    res = ColumnarData(
        states=cd.states,
        policy_indices=cd.policy_indices,
        policy_probs=cd.policy_probs,
        policy_row_ptr=cd.policy_row_ptr,
        legal_indices=cd.legal_indices,
        legal_row_ptr=cd.legal_row_ptr,
        values=cd.values,
        q_values=cd.q_values,
        policy_weights=cd.policy_weights,
        value_weights=cd.value_weights,
        sources=cd.sources,
        moves_left=cd.moves_left,
        game_weights=cd.game_weights,
    )
    return res


def _slice_columnar(cd, idx):
    """Index a ColumnarData by a slice or an integer array.

    Shared by cap / dedup / fraction-limiting / train-val splits.

    - ``slice`` (train/val split): dense fields stay zero-copy views; the
      sparse triple keeps its arrays and only re-bases row_ptr
      (``ptr[start:end+1] - ptr[start]``).
    - integer array (shuffle/dedup/cap): the CSR triple must be permuted in
      the new row order — a vectorized stable-argsort over the per-element
      row ids (no per-row Python loop; equal to concatenating each row's
      segment in the new order).
    """
    if isinstance(idx, slice):
        start, stop, step = idx.indices(len(cd))
        if step != 1 or stop <= start:
            # Non-contiguous slice: fall back to the permutation path.
            return _slice_columnar(cd, np.arange(len(cd))[idx])
        sel = slice(start, stop)
        ptr = cd.policy_row_ptr
        li, lp = _legal_mask_after_index(cd, idx)
        res = ColumnarData(
            states=cd.states[sel],
            policy_indices=cd.policy_indices[ptr[start] : ptr[stop]],
            policy_probs=cd.policy_probs[ptr[start] : ptr[stop]],
            policy_row_ptr=ptr[start : stop + 1] - ptr[start],
            legal_indices=li,
            legal_row_ptr=lp,
            values=cd.values[sel],
            q_values=cd.q_values[sel],
            policy_weights=cd.policy_weights[sel],
            value_weights=cd.value_weights[sel],
            sources=cd.sources[sel],
            moves_left=cd.moves_left[sel],
            game_weights=None if cd.game_weights is None else cd.game_weights[sel],
        )
        ok, oi, orr = _origin_arrays(cd)
        if ok is not None:
            _attach_origin(res, ok[sel], oi[sel], orr[sel])
        return res

    idx = np.asarray(idx, dtype=np.int64)
    # CSR reordering: each flat element belongs to a source row; map every
    # row to its output position (selected rows -> 0..len(idx)-1, others ->
    # -1), then stable-sort the selected elements by that position so row
    # ``idx[i]``'s segment lands contiguously with its within-row order
    # intact. Works for both full permutations and row subsets.
    n = len(cd)
    row_ids = np.repeat(np.arange(n), np.diff(cd.policy_row_ptr))
    pos = np.full(n, -1, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    element_pos = pos[row_ids]
    keep_elems = element_pos >= 0
    order = np.argsort(element_pos[keep_elems], kind="stable")
    new_ptr = np.concatenate([[0], np.cumsum(np.diff(cd.policy_row_ptr)[idx])]).astype(np.int64)
    li, lp = _legal_mask_after_index(cd, idx)
    res = ColumnarData(
        states=cd.states[idx],
        policy_indices=cd.policy_indices[keep_elems][order],
        policy_probs=cd.policy_probs[keep_elems][order],
        policy_row_ptr=new_ptr,
        legal_indices=li,
        legal_row_ptr=lp,
        values=cd.values[idx],
        q_values=cd.q_values[idx],
        policy_weights=cd.policy_weights[idx],
        value_weights=cd.value_weights[idx],
        sources=cd.sources[idx],
        moves_left=cd.moves_left[idx],
        game_weights=None if cd.game_weights is None else cd.game_weights[idx],
    )
    ok, oi, orr = _origin_arrays(cd)
    if ok is not None:
        _attach_origin(res, ok[idx], oi[idx], orr[idx])
    return res


def _concat_columnar(shards):
    """Concatenate ColumnarData shards into one (np.concatenate per field).

    Returns None when every input is empty/None — callers treat None the
    same way they treated an empty row list. Shards are single allocations,
    so this is one copy per field per call (no per-row work). The sparse
    triples concatenate with row_ptr offset by each shard's total k.
    """
    shards = [s for s in shards if s is not None and len(s) > 0]
    if not shards:
        return None
    if len(shards) == 1:
        return shards[0]
    ks = [s.policy_row_ptr[-1] for s in shards]
    offsets = np.cumsum([0] + ks[:-1])
    # Concat the row_ptr arrays, dropping each shard's leading boundary
    # element (ptr_i[-1] + off_i == ptr_{i+1}[0] + off_{i+1}); keeping both
    # would add a spurious zero-length row per boundary.
    ptr_parts = [shards[0].policy_row_ptr]
    for s, off in zip(shards[1:], offsets[1:], strict=True):
        ptr_parts.append(s.policy_row_ptr[1:] + off)
    if all(s.legal_indices is not None for s in shards):
        lk = [s.legal_row_ptr[-1] for s in shards]
        loffsets = np.cumsum([0] + lk[:-1])
        lptr_parts = [shards[0].legal_row_ptr]
        for s, off in zip(shards[1:], loffsets[1:], strict=True):
            lptr_parts.append(s.legal_row_ptr[1:] + off)
        li = np.concatenate([s.legal_indices for s in shards])
        lp = np.concatenate(lptr_parts)
    else:
        li = lp = None
    res = ColumnarData(
        states=np.concatenate([s.states for s in shards]),
        policy_indices=np.concatenate([s.policy_indices for s in shards]),
        policy_probs=np.concatenate([s.policy_probs for s in shards]),
        policy_row_ptr=np.concatenate(ptr_parts),
        legal_indices=li,
        legal_row_ptr=lp,
        values=np.concatenate([s.values for s in shards]),
        q_values=np.concatenate([s.q_values for s in shards]),
        policy_weights=np.concatenate([s.policy_weights for s in shards]),
        value_weights=np.concatenate([s.value_weights for s in shards]),
        sources=np.concatenate([s.sources for s in shards]),
        moves_left=np.concatenate([s.moves_left for s in shards]),
        game_weights=(
            np.concatenate([s.game_weights for s in shards])
            if all(s.game_weights is not None for s in shards)
            else None
        ),
    )
    kinds = [_origin_arrays(s) for s in shards]
    if kinds and kinds[0][0] is not None:
        _attach_origin(
            res,
            np.concatenate([k for k, _i, _r in kinds]),
            np.concatenate([i for _k, i, _r in kinds]),
            np.concatenate([r for _k, _i, r in kinds]),
        )
    return res


def _estimate_columnar_memory(cd):
    """Memory footprint of a ColumnarData (replaces the rows-list estimator).

    The legacy _estimate_dataset_memory sampled a row and extrapolated;
    here the arrays ARE the representation, so their nbytes is exact.
    """
    if cd is None:
        return 0
    total = (
        cd.states.nbytes
        + cd.policy_indices.nbytes
        + cd.policy_probs.nbytes
        + cd.policy_row_ptr.nbytes
        + cd.values.nbytes
        + cd.q_values.nbytes
        + cd.policy_weights.nbytes
        + cd.value_weights.nbytes
        + cd.sources.nbytes
        + cd.moves_left.nbytes
    )
    if cd.legal_indices is not None:
        total += cd.legal_indices.nbytes + cd.legal_row_ptr.nbytes
    if cd.origin_kind is not None:
        total += cd.origin_kind.nbytes + cd.origin_iteration.nbytes
        if cd.provenance_resolution is not None:
            total += cd.provenance_resolution.nbytes
    return int(total)


def _cap_columnar(cd, limit, rng=None):
    """Cap a ColumnarData by random row selection (index slice, no row objects).

    Legacy _cap_rows does random.sample over the row list; the columnar twin
    samples positions and slices the arrays. ``rng`` defaults to the module-level
    ``random`` (preserving legacy behavior exactly); the generation-aware replay
    path passes a seeded ``random.Random`` so selection is reproducible.
    """
    if limit <= 0 or len(cd) <= limit:
        return cd
    sampler = rng if rng is not None else random
    idx = np.sort(sampler.sample(range(len(cd)), limit))
    return _slice_columnar(cd, idx)


def dedup_columnar(cd, survivor_rule=None):
    """Deduplicate by exact state bytes, order-preserving, vectorized.

    When origin tracking is enabled the survivor of each true-duplicate group
    records a deterministic provenance resolution. The default survivor rule is
    the historical one (first occurrence in key-sorted order) so behavior is
    unchanged; ``DEDUP_RULE_FRESHEST_SELFPLAY`` selects the freshest self-play
    origin (then source priority, then stable input order) and is an explicit,
    separately-approved data change.
    """
    if cd is None or len(cd) < 2:
        return cd
    rule = survivor_rule or _origin.DEDUP_RULE_LEGACY_FIRST
    ok, oi, _orr = _origin_arrays(cd)
    tracking = ok is not None
    view = np.ascontiguousarray(cd.states).view(np.uint8).reshape(len(cd), -1)
    key_sum = view.sum(axis=1, dtype=np.uint64)
    key_xor = np.bitwise_xor.reduce(view, axis=1)
    order = np.lexsort((key_xor, key_sum))
    rows = view[order]
    keep = np.ones(len(rows), dtype=bool)
    res_sorted = np.full(len(rows), _origin.RESOLUTION_SINGLETON, dtype=np.int8)
    if len(rows) > 1:
        s = key_sum[order]
        x = key_xor[order]
        same_key = (s[:-1] == s[1:]) & (x[:-1] == x[1:])
        oi_s = oi[order] if tracking else None
        ok_s = ok[order] if tracking else None
        src_s = cd.sources[order] if tracking else None
        p = 0
        while p < len(rows):
            q = p + 1
            while q < len(rows) and same_key[q - 1]:
                q += 1
            if q - p > 1:
                reps = []
                classes = []
                for r in range(p, q):
                    cid = None
                    for c, rep in enumerate(reps):
                        if np.array_equal(rows[r], rows[rep]):
                            cid = c
                            break
                    if cid is None:
                        reps.append(r)
                        classes.append([r])
                    else:
                        classes[cid].append(r)
                removed = multi_origin = legacy_not_fresh = 0
                for cls in classes:
                    if len(cls) < 2:
                        continue
                    legacy_surv = cls[0]
                    survivor = legacy_surv
                    if tracking:
                        fresh_surv = legacy_surv
                        best_key = None
                        origins = set()
                        for m in cls:
                            is_sp = int(ok_s[m]) == _origin.ORIGIN_SELFPLAY and int(oi_s[m]) >= 0
                            if is_sp:
                                origins.add(int(oi_s[m]))
                            key = (
                                1 if is_sp else 0,
                                int(oi_s[m]) if is_sp else -(10**9),
                                -int(src_s[m]),
                                -m,
                            )
                            if best_key is None or key > best_key:
                                best_key = key
                                fresh_surv = m
                        if len(origins) > 1:
                            multi_origin += 1
                        if fresh_surv != legacy_surv:
                            legacy_not_fresh += 1
                        if rule == _origin.DEDUP_RULE_FRESHEST_SELFPLAY and fresh_surv != legacy_surv:
                            survivor = fresh_surv
                            res_sorted[survivor] = _origin.RESOLUTION_FRESHEST_SELFPLAY
                        elif fresh_surv != legacy_surv:
                            res_sorted[legacy_surv] = _origin.RESOLUTION_STABLE_TIEBREAK
                    for m in cls:
                        if m != survivor:
                            keep[m] = False
                    removed += len(cls) - 1
                if tracking:
                    _origin.note_dedup(removed, multi_origin, legacy_not_fresh)
            p = q
    first_sorted = np.flatnonzero(keep)
    first_idx = np.sort(order[first_sorted])
    if len(first_idx) == len(cd):
        return cd
    res = _slice_columnar(cd, first_idx)
    if tracking:
        _attach_origin(res, res.origin_kind, res.origin_iteration, res_sorted[first_sorted])
    return res


def policy_target_stats(cd):
    """Sparse-policy target statistics: per-row entropy (mean/p10/p90) and
    mean support (legal-action count) over a ColumnarData.

    Pure function of the CSR triple; the lifecycle row reports it per
    iteration to flag low self-play target diversity (low entropy and/or
    tiny support on the fresh self-play slice).
    """
    if cd is None or len(cd) == 0:
        return {
            "entropy_mean": None,
            "entropy_p10": None,
            "entropy_p90": None,
            "mean_support": None,
        }
    probs = cd.policy_probs
    row_ptr = cd.policy_row_ptr
    support = np.diff(row_ptr)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(probs > 0.0, probs * np.log(probs), 0.0)
    entropy = -np.add.reduceat(logs, row_ptr[:-1])
    return {
        "entropy_mean": float(np.mean(entropy)),
        "entropy_p10": float(np.percentile(entropy, 10)),
        "entropy_p90": float(np.percentile(entropy, 90)),
        "mean_support": float(np.mean(support)),
    }


def _load_replay_generation_aware(iteration, cfg, _max_replay, _prov):
    """Generation-aware replay selection: explicit recent generations + quotas.

    Newest generation first; each generation is taken up to
    ``training.replay_per_generation_positions`` (0 = the whole generation) and
    the shared global ``training.max_replay_positions`` cap, bounded by
    ``training.replay_hard_max_positions``. Loads at most
    ``training.replay_recent_generation_count`` generation directories TOTAL,
    including the newest (count=4 => newest + 3 preceding). Row selection is
    seeded by ``training.replay_selection_seed`` for reproducible identity/order.
    Mirrors ``beta_chess.replay_capacity.select_generation_aware`` (the tested
    policy); this streaming form loads one generation at a time to bound memory.

    Returns ``(loaded_cd, generations_used)`` so the caller can fail closed (or
    take the documented legacy fallback) when no generation is found.
    """
    from beta_chess.replay_capacity import resolve_capacity

    t = cfg.training
    per_gen = int(getattr(t, "replay_per_generation_positions", 0) or 0)
    max_gens = int(getattr(t, "replay_recent_generation_count", 0) or 0)
    hard = int(getattr(t, "replay_hard_max_positions", 0) or 0)
    allow_above = bool(getattr(t, "replay_allow_above_hard_max", False))
    seed = int(getattr(t, "replay_selection_seed", 0) or 0)
    global_cap = resolve_capacity(_max_replay, hard, allow_above)
    rng = random.Random(seed)
    loaded_cd = None
    total_loaded_files = 0
    gens_used = 0
    total_rows = 0
    for prev_iter in range(iteration, -1, -1):
        if max_gens and gens_used >= max_gens:
            if _prov is not None:
                _prov.note_stop(prev_iter, "generation_horizon")
            break
        if global_cap and total_rows >= global_cap:
            if _prov is not None:
                _prov.note_stop(prev_iter, "global_cap")
            break
        folder = os.path.join("datasets", f"iter{prev_iter}")
        if not os.path.isdir(folder):
            if _prov is not None:
                _prov.note_missing_dir(prev_iter)
            continue
        all_files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".npz", ".pkl"))
        ]
        if not all_files:
            if _prov is not None:
                _prov.note_stop(prev_iter, "no_replay_shard_files")
            continue
        gen_cd = None
        rows_available = 0
        files_loaded = 0
        for file in all_files:
            try:
                cd = _load_training_shard(file, "self_play")
            except Exception as e:  # pragma: no cover - defensive
                print(f"Error loading {file}: {e}")
                continue
            if cd is not None and len(cd) > 0:
                cd = tag_selfplay(cd, prev_iter)
                rows_available += len(cd)
                gen_cd = cd if gen_cd is None else _concat_columnar([gen_cd, cd])
                files_loaded += 1
        if gen_cd is None or rows_available == 0:
            if _prov is not None:
                _prov.note_stop(prev_iter, "no_replay_shard_files")
            continue
        quota = per_gen if per_gen > 0 else rows_available
        take = min(int(quota), int(rows_available))
        if global_cap:
            take = min(take, int(global_cap) - total_rows)
        if take <= 0:
            continue
        selected_cd = _cap_columnar(gen_cd, take, rng=rng)
        loaded_cd = selected_cd if loaded_cd is None else _concat_columnar([loaded_cd, selected_cd])
        total_rows += len(selected_cd)
        gens_used += 1
        total_loaded_files += files_loaded
        print(f"loading generation iter{prev_iter}: {len(selected_cd)}/{rows_available} rows")
        if _prov is not None:
            _prov.record_replay_group(
                insertion_iteration=prev_iter,
                keep_ratio=(len(selected_cd) / rows_available if rows_available else 0.0),
                files_considered=len(all_files),
                files_selected=files_loaded,
                rows_loaded=len(selected_cd),
                rows_before_cap=rows_available,
                rows_after_cap=total_rows,
                replay_window_cap=int(global_cap),
            )
    print(
        f"loaded {total_loaded_files} files (generation-aware: {gens_used} generations, "
        f"{total_rows}/{global_cap} rows, seed={seed})"
    )
    return loaded_cd, gens_used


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

    _cfg = load_config()
    _max_replay = _cfg.training.max_replay_positions

    loaded_cd = None
    total_loaded_files = 0

    # P4-extension observability: record the provenance/age of each replay group
    # the loop below already selects. Pure bookkeeping (no RNG use, no ordering
    # or cap change); None when the recorder is disabled.
    _prov = None
    try:
        from beta_chess import replay_provenance as _rp

        _prov = _rp.current()
    except Exception:
        _prov = None

    if bool(getattr(_cfg.training, "replay_generation_aware", False)):
        gen_cd, gens_used = _load_replay_generation_aware(iteration, _cfg, _max_replay, _prov)
        if gens_used > 0:
            return gen_cd
        if not bool(getattr(_cfg.training, "replay_generation_fallback_legacy", False)):
            raise RuntimeError(
                "generation-aware replay found no replay generations (datasets/iterN shards); "
                "set training.replay_generation_fallback_legacy=true to permit the legacy fallback"
            )
        print(
            "[REPLAY] generation-aware replay found no generations; "
            "replay_generation_fallback_legacy=true -> legacy fallback"
        )

    for prev_iter in range(iteration, -1, -1):
        prev_iter_folder = f"datasets/iter{prev_iter}"

        if not os.path.exists(prev_iter_folder):
            if _prov is not None:
                _prov.note_missing_dir(prev_iter)
            continue

        all_files = [
            os.path.join(prev_iter_folder, file)
            for file in os.listdir(prev_iter_folder)
            if file.lower().endswith((".npz", ".pkl"))
        ]
        keep_ratio = max(0.0, 1.0 - (iteration - prev_iter) * 0.25)
        num_files_to_load = int(len(all_files) * keep_ratio)
        total_loaded_files += num_files_to_load

        print(f"loading {num_files_to_load} files from iter{prev_iter}")

        if num_files_to_load < 1:
            if _prov is not None:
                _prov.note_stop(
                    prev_iter, "keep_ratio_zero" if all_files else "no_replay_shard_files"
                )
            break

        files_to_load = random.sample(all_files, num_files_to_load)

        rows_before = 0 if loaded_cd is None else len(loaded_cd)
        rows_loaded = 0
        for file in files_to_load:
            try:
                cd = _load_training_shard(file, "self_play")
                if cd is not None and len(cd) > 0:
                    cd = tag_selfplay(cd, prev_iter)
                    loaded_cd = cd if loaded_cd is None else _concat_columnar([loaded_cd, cd])
                    rows_loaded += len(cd)
            except Exception as e:
                print(f"Error loading {file}: {e}")

        # Cap incrementally like the legacy loader did, so replay memory
        # stays bounded while walking back through the iteration folders.
        if loaded_cd is not None:
            loaded_cd = _cap_columnar(loaded_cd, _max_replay)

        if _prov is not None:
            _prov.record_replay_group(
                insertion_iteration=prev_iter,
                keep_ratio=keep_ratio,
                files_considered=len(all_files),
                files_selected=num_files_to_load,
                rows_loaded=rows_loaded,
                rows_before_cap=rows_before,
                rows_after_cap=0 if loaded_cd is None else len(loaded_cd),
                replay_window_cap=int(_max_replay),
            )

    print(f"loaded {total_loaded_files} files")
    return loaded_cd


def _array_view(array):
    """Return ``array`` without copying C-contiguous input.

    Human shards are memmapped with ``mmap_mode="r"``. Calling
    ``np.ascontiguousarray`` on them materializes the whole array in RAM even
    when it is already C-contiguous, which defeats the memmap. Keep the view
    and let the DataLoader workers page it in on demand.
    """
    if isinstance(array, np.ndarray) and array.flags.c_contiguous:
        return array
    return np.ascontiguousarray(array)


def _pread_source(array):
    """Exact-offset reader for a memmap, with kernel read-ahead disabled."""
    if not isinstance(array, np.memmap):
        return None
    path = getattr(array, "filename", None)
    if not path:
        return None
    fd = os.open(path, os.O_RDONLY)
    with contextlib.suppress(AttributeError, OSError):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    return fd, int(getattr(array, "offset", 0)), int(array.strides[0])


class UniformPassSampler(torch.utils.data.Sampler[int]):
    """Uniform permutation per pass, seed = base_seed + pass_index.

    D6: every pass visits each row exactly once (without replacement), and the
    pass seed is deterministic from the base seed. The pass counter lives in
    the main process; DataLoader workers only receive indices.
    """

    def __init__(self, num_rows: int, base_seed: int):
        self.num_rows = int(num_rows)
        self.base_seed = int(base_seed)
        self._pass_index = 0

    def __iter__(self):
        seed = self.base_seed + self._pass_index
        self._pass_index += 1
        rng = np.random.default_rng(seed)
        yield from rng.permutation(self.num_rows).tolist()

    def __len__(self):
        return self.num_rows


class BlockShuffleSampler(torch.utils.data.Sampler[int]):
    """Block-shuffle permutation per pass, seed = base_seed + pass_index.

    Rows are grouped into contiguous chunks (normally 512 rows) that never
    cross a shard-directory boundary. Each pass shuffles chunk order, fills a
    buffer of ``buffer_chunks`` chunks, then emits those chunks in random order
    with rows shuffled inside each chunk. This keeps each 512-row read hot for
    its two batches and visits every row exactly once per pass (D6 deviation:
    order is block-shuffled, not a global uniform permutation).
    """

    def __init__(
        self,
        chunk_spans: list[tuple[int, int]],
        base_seed: int,
        *,
        buffer_chunks: int = 512,
    ):
        self.chunk_spans = [(int(a), int(b)) for a, b in chunk_spans if int(b) > int(a)]
        if not self.chunk_spans:
            raise ValueError("BlockShuffleSampler needs at least one non-empty chunk")
        self.base_seed = int(base_seed)
        self.buffer_chunks = int(buffer_chunks)
        if self.buffer_chunks <= 0:
            raise ValueError("buffer_chunks must be positive")
        self.num_rows = sum(b - a for a, b in self.chunk_spans)
        self._pass_index = 0

    def __iter__(self):
        seed = self.base_seed + self._pass_index
        self._pass_index += 1
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.chunk_spans))
        for pos in range(0, len(order), self.buffer_chunks):
            batch = order[pos : pos + self.buffer_chunks]
            # Emit one chunk at a time so a worker keeps each 512-row read in
            # RAM for the two batches it produces; row order inside the chunk
            # is shuffled, chunk order inside the buffer is shuffled.
            for j in batch:
                rows = np.arange(*self.chunk_spans[int(j)], dtype=np.int64)
                rng.shuffle(rows)
                yield from rows.tolist()

    def __len__(self):
        return self.num_rows


class MixedSourceBatchSampler:
    """Deterministic per-batch sampler that mixes top (oracle) and replay rows.

    ``BlockShuffleSampler`` emits contiguous chunks; wrapping it with a plain
    batched sampler gives 100% oracle or 100% human batches when sources are
    chunk-contiguous. Here each 256-row batch takes a proportional share from
    the top stream (rows ``< n_top``) and the replay stream. Both streams keep
    block-shuffled chunk order for read locality, and every row in the segment
    is emitted exactly once per pass (drop_last semantics).
    """

    def __init__(
        self,
        chunk_spans: list[tuple[int, int]],
        *,
        n_top: int,
        batch_size: int,
        base_seed: int,
        buffer_chunks: int = 512,
    ):
        self.chunk_spans = [(int(a), int(b)) for a, b in chunk_spans if int(b) > int(a)]
        if not self.chunk_spans:
            raise ValueError("MixedSourceBatchSampler needs at least one non-empty chunk")
        self.n_top = int(n_top)
        if self.n_top < 0:
            raise ValueError("n_top must be non-negative")
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.base_seed = int(base_seed)
        self.buffer_chunks = int(buffer_chunks)
        if self.buffer_chunks <= 0:
            raise ValueError("buffer_chunks must be positive")
        self.top_spans: list[tuple[int, int]] = []
        self.replay_spans: list[tuple[int, int]] = []
        for a, b in self.chunk_spans:
            if a < self.n_top:
                self.top_spans.append((a, min(b, self.n_top)))
            if b > self.n_top:
                self.replay_spans.append((max(a, self.n_top), b))
        self.num_rows = sum(b - a for a, b in self.chunk_spans)
        self.top_rows = sum(b - a for a, b in self.top_spans)
        self.replay_rows = sum(b - a for a, b in self.replay_spans)
        self.num_batches = self.num_rows // self.batch_size
        self._pass_index = 0

    @staticmethod
    def _row_stream(spans, rng, buffer_chunks):
        order = rng.permutation(len(spans))
        for pos in range(0, len(order), buffer_chunks):
            batch = order[pos : pos + buffer_chunks]
            for j in batch:
                a, b = spans[int(j)]
                rows = np.arange(a, b, dtype=np.int64)
                rng.shuffle(rows)
                yield from rows.tolist()

    def __iter__(self):
        seed = self.base_seed + self._pass_index
        self._pass_index += 1
        rng = np.random.default_rng(seed)
        top_iter = self._row_stream(self.top_spans, rng, self.buffer_chunks)
        replay_iter = self._row_stream(self.replay_spans, rng, self.buffer_chunks)
        taken_top = 0
        taken_replay = 0
        for b in range(self.num_batches):
            # Cumulative proportional quota: floor increments give 25/26
            # oracle rows per 256-row batch at the exact 10% share.
            target_top = (
                (b + 1) * self.batch_size * self.top_rows // self.num_rows
            )
            n_top = target_top - taken_top
            n_top = min(n_top, self.batch_size, self.top_rows - taken_top)
            n_replay = min(
                self.batch_size - n_top, self.replay_rows - taken_replay
            )
            if n_top + n_replay < self.batch_size:
                add_top = min(
                    self.batch_size - n_top - n_replay,
                    self.top_rows - taken_top - n_top,
                )
                n_top += add_top
            taken_top += n_top
            taken_replay += n_replay
            batch = [next(top_iter) for _ in range(n_top)]
            batch.extend(next(replay_iter) for _ in range(n_replay))
            yield batch

    def __len__(self):
        return self.num_batches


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
        self.X_u8 = None
        self.X = torch.from_numpy(np.ascontiguousarray(states)).float()
        # Legacy rows carry dense policies — convert to the sparse triple so
        # BoardData has ONE policy representation regardless of construction
        # path (the dense branch in ChessLoss remains only for direct calls).
        idx, probs, ptr = dense_to_sparse(np.stack(dataset[:, 1]).astype(np.float32))
        self.policy_indices = torch.from_numpy(idx)
        self.policy_probs = torch.from_numpy(probs)
        self.policy_row_ptr = torch.from_numpy(ptr)
        self.y_v = torch.from_numpy(np.asarray(dataset[:, 2], dtype=np.float32))
        self.y_q = torch.from_numpy(np.asarray(dataset[:, 3], dtype=np.float32))
        self.policy_weights = torch.from_numpy(np.asarray(dataset[:, 4], dtype=np.float32))
        self.value_weights = torch.from_numpy(np.asarray(dataset[:, 5], dtype=np.float32))
        self.sources = [str(source) for source in dataset[:, 6]]
        self.source_codes = np.array([_normalize_source(s) for s in self.sources], dtype=np.int8)
        self.moves_left = torch.from_numpy(np.asarray(dataset[:, 7], dtype=np.float32))
        self.game_weights = torch.ones(len(self.y_v), dtype=torch.float32)
        self.origin_kind = None
        self.origin_iteration = None
        self.legal_indices = None
        self.legal_row_ptr = None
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
        # The human loader stores states CHW already; detect and skip the
        # transpose so ascontiguousarray stays a no-op for that path.
        self = cls.__new__(cls)
        states = cd.states if cd.states.shape[1] == INPUT_CHANNELS else cd.states.transpose(0, 3, 1, 2)
        self.X_u8 = None
        if isinstance(states, np.ndarray) and states.dtype == np.uint8:
            # Compact uint8 shard (human path): keep the memmap view and
            # dequantize one item at a time in __getitem__ so the corpus is
            # never materialized as float32 in RAM.
            self.X_u8 = torch.from_numpy(states)
            self.X = None
        else:
            self.X = torch.from_numpy(_array_view(states)).float()
        self.policy_indices = torch.from_numpy(_array_view(cd.policy_indices))
        self.policy_probs = torch.from_numpy(_array_view(cd.policy_probs)).float()
        self.policy_row_ptr = torch.from_numpy(_array_view(cd.policy_row_ptr))
        self.y_v = torch.from_numpy(_array_view(cd.values)).float()
        self.y_q = torch.from_numpy(_array_view(cd.q_values)).float()
        self.policy_weights = torch.from_numpy(_array_view(cd.policy_weights)).float()
        self.value_weights = torch.from_numpy(_array_view(cd.value_weights)).float()
        # Source labels as a plain list (built once, ~30 ms at 235k): the
        # sampler and tests key off strings; codes stay the canonical int8
        # form on the data path.
        self.sources = [SOURCE_CODE_TO_LABEL.get(int(c), "unknown") for c in cd.sources.tolist()]
        self.source_codes = np.ascontiguousarray(cd.sources).astype(np.int8)
        self.moves_left = torch.from_numpy(_array_view(cd.moves_left)).float()
        if cd.game_weights is None:
            self.game_weights = torch.ones(len(self.y_v), dtype=torch.float32)
        else:
            self.game_weights = torch.from_numpy(_array_view(cd.game_weights)).float()
        # Origin provenance (numpy arrays) only when tracking is enabled and the
        # columnar data carries it; otherwise None (batch tuple gets sentinels).
        self.origin_kind = cd.origin_kind if (_origin.enabled() and cd.origin_kind is not None) else None
        self.origin_iteration = cd.origin_iteration if self.origin_kind is not None else None
        # Legal-action mask (optional CSR) carried through only when present,
        # so self-play/legacy data keep the plain support-gather policy CE.
        self.legal_indices = (
            torch.from_numpy(_array_view(cd.legal_indices))
            if cd.legal_indices is not None else None
        )
        self.legal_row_ptr = (
            torch.from_numpy(_array_view(cd.legal_row_ptr))
            if cd.legal_row_ptr is not None else None
        )
        self.augment_symmetry = augment_symmetry
        # Block-shuffle loader: keep a small per-shard LRU of contiguous
        # state/legal chunks so each random row draw hits RAM instead of a
        # cold 1 KB disk read. Only the uint8 human path uses this.
        self._chunk_rows = 512
        self._chunk_cache_limit = 64
        self._chunk_cache = {} if self.X_u8 is not None and isinstance(states, np.memmap) else None
        self._states_pread = _pread_source(states) if self._chunk_cache is not None else None
        self._states_tail = tuple(int(x) for x in states.shape[1:])
        self._legal_pread = _pread_source(cd.legal_indices)
        self._legal_dtype = np.dtype(cd.legal_indices.dtype) if self._legal_pread else None
        return self

    def _chunk_for(self, idx):
        start = (int(idx) // self._chunk_rows) * self._chunk_rows
        hit = self._chunk_cache.get(start)
        if hit is not None:
            return hit
        end = min(start + self._chunk_rows, len(self))
        if self._states_pread is not None:
            fd, offset, row_bytes = self._states_pread
            raw = os.pread(fd, (end - start) * row_bytes, offset + start * row_bytes)
            x_chunk = torch.from_numpy(
                np.frombuffer(raw, dtype=np.uint8).reshape((end - start,) + self._states_tail)
            ).clone()
        else:
            x_chunk = self.X_u8[start:end].clone()
        if self.legal_indices is not None:
            ls, le = int(self.legal_row_ptr[start]), int(self.legal_row_ptr[end])
            if self._legal_pread is not None:
                fd, offset, item_bytes = self._legal_pread
                raw = os.pread(fd, (le - ls) * item_bytes, offset + ls * item_bytes)
                legal_chunk = torch.from_numpy(
                    np.frombuffer(raw, dtype=self._legal_dtype).copy()
                )
            else:
                legal_chunk = self.legal_indices[ls:le].clone()
            ptr_chunk = self.legal_row_ptr[start : end + 1].clone() - ls
        else:
            legal_chunk = None
            ptr_chunk = None
        hit = (start, end, x_chunk, legal_chunk, ptr_chunk)
        if len(self._chunk_cache) >= self._chunk_cache_limit:
            self._chunk_cache.pop(next(iter(self._chunk_cache)))
        self._chunk_cache[start] = hit
        return hit

    def __len__(self):
        return len(self.X) if self.X is not None else len(self.X_u8)

    def __getitem__(self, idx):
        # Sparse policy segment for row idx: [ptr[idx], ptr[idx+1]).
        s, e = int(self.policy_row_ptr[idx]), int(self.policy_row_ptr[idx + 1])
        if self.augment_symmetry and random.random() < 0.5:
            # Rare path (disabled by default; flip_policy_lr is a broken
            # dense remap per settings.json note). With sparse targets the
            # correct fix is an INDEX remap, not a vector flip — implement
            # that when the flip is re-enabled; until then, guard loudly so
            # this branch cannot silently produce wrong data.
            raise NotImplementedError(
                "augment_symmetry requires a sparse policy index remap "
                "(flip_policy_lr is broken); re-enable after implementing the remap"
            )
        if self.X_u8 is not None:
            if self._chunk_cache is not None:
                start, _end, x_chunk, legal_chunk, ptr_chunk = self._chunk_for(idx)
                rel = int(idx) - start
                x = x_chunk[rel].float()
                x[_U8_HALFMOVE_CHANNEL] /= _U8_HALFMOVE_SCALE
                if legal_chunk is not None:
                    ls, le = int(ptr_chunk[rel]), int(ptr_chunk[rel + 1])
                    legal_idx = legal_chunk[ls:le]
                    legal_ptr = torch.tensor([0, le - ls], dtype=torch.int64)
                else:
                    legal_idx = torch.empty(0, dtype=torch.int64)
                    legal_ptr = torch.tensor([0, 0], dtype=torch.int64)
            else:
                x = self.X_u8[idx].float()
                x[_U8_HALFMOVE_CHANNEL] /= _U8_HALFMOVE_SCALE
                if self.legal_indices is not None:
                    ls, le = int(self.legal_row_ptr[idx]), int(self.legal_row_ptr[idx + 1])
                    legal_idx = self.legal_indices[ls:le]
                    legal_ptr = torch.tensor([0, le - ls], dtype=torch.int64)
                else:
                    legal_idx = torch.empty(0, dtype=torch.int64)
                    legal_ptr = torch.tensor([0, 0], dtype=torch.int64)
        else:
            x = self.X[idx]
            if self.legal_indices is not None:
                ls, le = int(self.legal_row_ptr[idx]), int(self.legal_row_ptr[idx + 1])
                legal_idx = self.legal_indices[ls:le]
                legal_ptr = torch.tensor([0, le - ls], dtype=torch.int64)
            else:
                legal_idx = torch.empty(0, dtype=torch.int64)
                legal_ptr = torch.tensor([0, 0], dtype=torch.int64)
        return (
            x,
            self.policy_indices[s:e],
            self.policy_probs[s:e],
            torch.tensor([0, e - s], dtype=torch.int64),
            self.y_v[idx],
            self.y_q[idx],
            self.policy_weights[idx],
            self.value_weights[idx],
            self.source_codes[idx],  # int8 source code — no string round-trip on hot path
            self.moves_left[idx],
            int(self.origin_kind[idx]) if self.origin_kind is not None else _origin.ORIGIN_UNKNOWN_LEGACY,
            int(self.origin_iteration[idx]) if self.origin_iteration is not None else _origin.UNKNOWN_SENTINEL,
            legal_idx,
            legal_ptr,
            self.game_weights[idx],
        )

    def source_counts(self):
        return Counter(source for source in self.sources)


def collate_sparse_batch(batch):
    """DataLoader collate_fn for BoardData's sparse-policy 10-tuples.

    Vectorized batch assembly — no per-row Python loop: dense fields stack,
    the sparse triples concatenate via torch.cat and the batch row_ptr is
    re-based from the per-sample lengths with a single cumsum. This is what
    keeps ragged CSR batching O(batch nnz) instead of O(rows) Python.
    """
    xs = torch.stack([b[0] for b in batch])
    ks = torch.tensor([len(b[1]) for b in batch], dtype=torch.int64)
    indices = torch.cat([b[1] for b in batch])
    probs = torch.cat([b[2] for b in batch])
    row_ptr = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(ks, 0)])
    y_v = torch.stack([b[4] for b in batch])
    y_q = torch.stack([b[5] for b in batch])
    policy_weights = torch.stack([b[6] for b in batch])
    value_weights = torch.stack([b[7] for b in batch])
    # source_codes: int8 array — stacked once so the trainer never does a per-batch
    # Python string→int normalization loop on the hot path.
    source_codes = torch.tensor(np.stack([b[8] for b in batch]), dtype=torch.int8)
    moves_left = torch.stack([b[9] for b in batch])
    # Origin provenance carried in the SAME batch as tensors/targets/sources so
    # per-example loss attribution stays aligned regardless of DataLoader
    # prefetch order (num_workers does not break within-batch correspondence).
    origin_kind = torch.tensor(np.stack([b[10] for b in batch]), dtype=torch.int8)
    origin_iteration = torch.tensor(np.stack([b[11] for b in batch]), dtype=torch.int32)
    # Legal-action mask (optional CSR): concatenate like the policy triple, but
    # collapse to an empty sentinel when no row carries a mask (self-play/legacy)
    # so the trainer and loss fall back to plain support-gather CE.
    legal_lengths = torch.tensor([len(b[12]) for b in batch], dtype=torch.int64)
    if int(legal_lengths.sum()) == 0:
        legal_indices = torch.empty(0, dtype=torch.int64)
        legal_row_ptr = torch.zeros(len(batch) + 1, dtype=torch.int64)
    else:
        legal_indices = torch.cat([b[12] for b in batch])
        legal_row_ptr = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(legal_lengths, 0)])
    game_weights = torch.stack([b[14] for b in batch])
    return (
        xs,
        indices,
        probs,
        row_ptr,
        y_v,
        y_q,
        policy_weights,
        value_weights,
        source_codes,
        moves_left,
        origin_kind,
        origin_iteration,
        legal_indices,
        legal_row_ptr,
        game_weights,
    )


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
