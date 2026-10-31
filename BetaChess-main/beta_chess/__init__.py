"""BetaChess core package — flat re-exports, no legacy shims.

All public API names are explicitly re-exported below. No namespace-copy
or __getattr__ fallback: importing beta_chess has no hidden side effects.
"""

# --- Trainer / device ---
# === Checkpoint I/O ===
from beta_chess.checkpoint import (  # noqa: F401
    get_model_config,
    load_model_checkpoint,
    save_model_checkpoint,
)

# === Curriculum scheduling ===
from beta_chess.curriculum import (  # noqa: F401
    get_curriculum_fraction_limits,
    get_phase_batch_quotas,
    get_phase_config,
    get_phase_lichess_shards,
    get_phase_source_weights,
)

# === Data loading ===
from beta_chess.data_loader import (  # noqa: F401
    SOURCE_CODE_TO_LABEL,
    SOURCE_CODES,
    BoardData,
    ColumnarData,
    SourceQuotaBatchSampler,
    _apply_fallback_source,
    _cap_columnar,
    _cap_rows,
    _coerce_dataset_rows,
    _coerce_policy,
    _concat_columnar,
    _dense_reconstruct,
    _estimate_columnar_memory,
    _iter_shard_files,
    _load_training_shard,
    _normalize_source,
    _rows_from_npz,
    _rows_from_npz_columnar,
    _slice_columnar,
    _source_weights,
    apply_source_fraction_limits,
    apply_source_fraction_limits_columnar,
    collate_sparse_batch,
    dedup_columnar,
    dense_to_sparse,
    describe_columnar,
    describe_rows,
    load_external_training_rows,
    load_some_previous_games,
    rows_to_columnar,
)

# === Loss functions ===
from beta_chess.loss import (  # noqa: F401
    ChessLoss,
    get_q_loss_weight,
    scalar_value_to_wdl,
    wdl_to_q,
)

# === Model architecture ===
from beta_chess.model import (  # noqa: F401
    ChessNet,
    ConvBlock,
    OutBlock,
    ResBlock,
    SqueezeExcitation,
)
from beta_chess.trainer import (  # noqa: F401
    DEVICE,
    compile_model,
    create_beta_net,
    get_best_available_device,
    get_device,
    resolve_device,
    set_device,
    train,
    verify_model_device,
)
