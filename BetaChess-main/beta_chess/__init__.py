"""BetaChess core package — delegates to _legacy during migration.

All imports and attribute access on 'beta_chess' are forwarded to the
_legacy module, preserving full backwards compatibility including
mutation of module-level globals by external code.

After extraction: update imports below to point to extracted sub-modules
instead of _legacy.
"""

# Import _legacy first (triggers import-time side effects: DEVICE = get_device(), etc.)
import sys as _sys

from beta_chess import _legacy as _legacy_module

# --- Re-export all public names from _legacy ---
# noqa markers below suppress F403 (undefined import) and F401 (unused import)
# since these are intentional re-exports for the package API.
# --- Re-export underscored globals that external code reads/mutates ---
from beta_chess._legacy import (  # noqa: F401  # noqa: F401
    _DEVICE,
    _FORCE_NUM_WORKERS,
    create_beta_net,
    get_best_available_device,
    get_device,
    load_settings,
    train,
)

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
    get_phase_sf_config,
    get_phase_source_weights,
)

# === Data loading ===
from beta_chess.data_loader import (  # noqa: F401
    BoardData,
    SourceQuotaBatchSampler,
    _apply_fallback_source,
    _cap_rows,
    _coerce_dataset_rows,
    _coerce_policy,
    _iter_shard_files,
    _load_training_shard,
    _source_weights,
    apply_source_fraction_limits,
    describe_rows,
    load_external_training_rows,
    load_some_previous_games,
)

# === Diagnostics ===
from beta_chess.diagnostics import (  # noqa: F401
    _check_watchdog,
    _safe_num_workers,
    detect_optimal_dataset_sizes,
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

# === Trainer ===
from beta_chess.trainer import (  # noqa: F401
    compile_model,
)

# --- Copy all remaining non-dunder names from _legacy into this namespace ---
# Handles config globals (NUM_RESIDUAL_BLOCKS, SOURCE_WEIGHTS, etc.) that
# external code reads via beta_chess.GLOBAL_NAME.
_self = _sys.modules[__name__]
for _k, _v in _legacy_module.__dict__.items():
    if not _k.startswith("__") and _k not in _self.__dict__:
        _self.__dict__[_k] = _v
del _self, _k, _v


# --- Fallback: any attribute not found above delegates to _legacy ---
def __getattr__(name: str):
    import sys as _sys

    mod = _sys.modules.get("beta_chess._legacy")
    if mod is not None:
        return getattr(mod, name)
    raise AttributeError(f"module 'beta_chess' has no attribute {name!r}")
