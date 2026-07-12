"""
Single source of truth for all BetaChess configuration.

Loads settings.json once and returns a typed Config object.
Designed to replace the 4 duplicate load_settings() scattered across the codebase.

Usage:
    from config import load_config
    cfg = load_config()
    print(cfg.training.learning_rate)
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SETTINGS_PATH = Path(__file__).parent / "settings.json"


# ---------------------------------------------------------------------------
# Dataclass definitions — one per settings.json top-level key
# ---------------------------------------------------------------------------


@dataclass
class GeneralSettings:
    num_processes: int = 4
    num_iterations: int = 60
    device: str = "auto"
    profile_resources: bool = False
    skip_mcts_until_iter: int = 1


@dataclass
class MCTSSettings:
    mode: str = "selfplay"
    num_games: int = 2048
    num_reads: int = 400
    game_move_limit: int = 80
    probability_of_subtree_reuse: float = 0.25
    inference_batch_size: int = 64
    enable_inference_batching: bool = True
    c_puct: float = 1.5
    fpu_reduction: float = 0.2
    dirichlet_alpha: float = 0.3
    dirichlet_alpha_decay: float = 0.95
    dirichlet_epsilon: float = 0.25
    selfplay_value_weight_initial: float = 0.30
    selfplay_value_weight_ramp_per_iter: float = 0.02
    selfplay_value_weight_max: float = 1.0
    add_root_noise: bool = True
    self_play_temperature: float = 1.0
    temperature_moves: int = 12
    virtual_loss: float = 1.0
    eval_temperature: float = 0.0
    inference_backend: str = "pytorch"
    onnx_path: str = "model_data/chessnet.onnx"


@dataclass
class TrainingSettings:
    input_channels: int = 16
    num_epochs: int = 256
    learning_rate: float = 0.002
    lr_step_size: int = 64
    lr_gamma: float = 0.5
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 5
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    batch_size: int = 256
    patience: int = 32
    print_interval: int = 16
    checkpoint_interval_epochs: int = 8
    num_residual_blocks: int = 12
    conv_channels: int = 256
    se_channels: int = 64
    policy_channels: int = 64
    value_fc_size: int = 80
    policy_loss_weight: float = 1.5
    value_loss_weight: float = 0.5
    q_loss_weight: float = 0.25
    moves_left_loss_weight: float = 0.2
    moves_left_fc_size: int = 80
    gradient_accumulation_steps: int = 1
    use_amsgrad: bool = False
    save_loss_plot: bool = True
    max_train_positions_auto: bool = True
    max_current_iteration_positions: int = 0
    max_replay_positions: int = 0
    max_train_positions: int = 0
    _force_num_workers: int | None = None


@dataclass
class DataSettings:
    selfplay_policy_weight: float = 1.0
    selfplay_value_weight: float = 1.0
    solved_policy_weight: float = 1.0
    solved_value_weight: float = 1.0
    book_policy_weight: float = 0.2
    book_value_weight: float = 0.0
    lichess_policy_weight: float = 0.5
    lichess_value_weight: float = 0.5
    opening_book_policy_weight: float = 0.0
    opening_book_value_weight: float = 0.8
    stockfish_policy_weight: float = 1.0
    stockfish_value_weight: float = 1.0
    legacy_policy_weight: float = 0.5
    legacy_value_weight: float = 0.3
    legacy_moves_left_weight: float = 0.3
    unknown_policy_weight: float = 1.0
    unknown_value_weight: float = 1.0
    human_data_dir: str = "datasets/human_antichess_strict"
    book_data_dir: str = "datasets/book"
    solved_data_dir: str = "datasets/solved"
    stockfish_data_dir: str = "datasets/stockfish"
    legacy_data_dir: str = "datasets/legacy_model"
    opening_book_data_dir: str = "datasets/opening_book"
    max_external_positions: int = 500000
    max_lichess_fraction: float = 0.5
    max_book_fraction: float = 0.1
    max_solved_fraction: float = 0.1
    max_stockfish_fraction: float = 0.5
    max_legacy_fraction: float = 0.3
    max_opening_book_fraction: float = 0.05
    augment_symmetry: bool = True
    per_batch_source_quotas: bool = True
    source_batch_quotas: dict[str, float] = field(
        default_factory=lambda: {"selfplay": 0.15, "lichess": 0.35, "stockfish": 0.50}
    )
    curriculum_enabled: bool = True
    lichess_exhausted_floor: float = 0.02
    max_lichess_shards_per_iter: int = 80
    lichess_window_ram_aware: bool = True
    curriculum_phases: list[dict[str, Any]] = field(default_factory=list)
    _phase_source_weights: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    _phase_batch_quotas: dict[str, float] = field(default_factory=dict)
    _phase_lichess_shards: int | None = None


@dataclass
class EvaluationSettings:
    enabled: bool = True
    num_games: int = 200
    num_reads: int = 400
    max_fullmoves: int = 120
    promotion_score: float = 0.55
    promotion_log: str = "promotion_history.jsonl"
    save_pgns: bool = True
    pgn_dir: str = "eval_pgns"
    use_sprt: bool = True
    sprt_min_games: int = 50
    sprt_alpha: float = 0.05
    sprt_beta: float = 0.05
    sprt_elo1: float = 15
    endgame_validation_enabled: bool = True
    solved_val_dir: str = "datasets/solved_val"
    endgame_regression_threshold: float = 0.05
    endgame_val_sample_size: int = 10000


@dataclass
class BookStartsSettings:
    enabled: bool = False
    start_probability: float = 0.25
    decay_per_iteration: float = 0.9
    max_plies: int = 8
    data_dir: str = "datasets/book_starts"


@dataclass
class LegacyGenerationSettings:
    checkpoint_path: str = "model_data/current_net_trained8_iter3.pth.tar"
    output_dir: str = "datasets/legacy_selfplay"
    num_iterations: int = 1
    games_per_worker: int = 64
    num_workers: int = 4
    num_reads: int = 256


@dataclass
class StockfishGenerationSettings:
    enabled: bool = True
    engine_path: str = "engines/fairy-stockfish.exe"
    depth: int = 12
    max_depth: int = 18
    depth_ramp_step: int = 3
    depth_penalty_factor: float = 0.85
    engine_threads: int = 2
    engine_hash_mb: int = 64
    num_workers: int = 4
    output_dir: str = "datasets/stockfish"
    positions_per_shard: int = 1000
    game_limit: int = 160
    total_games_target: int = 8000
    lichess_equiv_per_iter: int = 2000
    initial_games: int = 4000
    decay_per_iteration: float = 0.95
    min_games: int = 50


@dataclass
class DiagnosticsSettings:
    log_memory_every_iteration: bool = True
    log_timing_every_iteration: bool = True
    save_crash_checkpoints: bool = True
    crash_checkpoint_interval_epochs: int = 4
    verbose_data_loading: bool = False
    validate_shard_integrity: bool = True
    max_data_loading_retries: int = 3


@dataclass
class WatchdogSettings:
    enabled: bool = True
    gpu_max_temp_c: int = 80
    ram_max_mb: int = 0
    cpu_max_usage_pct: int = 95
    consecutive_checks: int = 2
    cooldown_minutes: int = 5


@dataclass
class Config:
    """Complete typed configuration loaded from settings.json."""

    general: GeneralSettings = field(default_factory=GeneralSettings)
    mcts: MCTSSettings = field(default_factory=MCTSSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    data: DataSettings = field(default_factory=DataSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    book_starts: BookStartsSettings = field(default_factory=BookStartsSettings)
    legacy_generation: LegacyGenerationSettings = field(default_factory=LegacyGenerationSettings)
    stockfish_generation: StockfishGenerationSettings = field(default_factory=StockfishGenerationSettings)
    diagnostics: DiagnosticsSettings = field(default_factory=DiagnosticsSettings)
    watchdog: WatchdogSettings = field(default_factory=WatchdogSettings)


# ---------------------------------------------------------------------------
# Single loader — called once by pipeline.py, cached globally
# ---------------------------------------------------------------------------

_config: Config | None = None


def _filter_for_dataclass(dc_class: type, raw_dict: dict) -> dict:
    """Return only keys from raw_dict that are fields of the given dataclass."""
    field_names = {f.name for f in dataclasses.fields(dc_class)}
    return {k: v for k, v in raw_dict.items() if k in field_names}


def load_config(path: Path = SETTINGS_PATH) -> Config:
    """Load and cache the configuration from settings.json.

    Called once by pipeline.py at startup. All other modules receive the
    config object via parameter injection instead of re-reading the file.
    """
    global _config
    if _config is not None:
        return _config

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    _config = Config(
        general=GeneralSettings(**_filter_for_dataclass(GeneralSettings, raw.get("general", {}))),
        mcts=MCTSSettings(**_filter_for_dataclass(MCTSSettings, raw.get("mcts", {}))),
        training=TrainingSettings(**_filter_for_dataclass(TrainingSettings, raw.get("training", {}))),
        data=DataSettings(**_filter_for_dataclass(DataSettings, raw.get("data", {}))),
        evaluation=EvaluationSettings(**_filter_for_dataclass(EvaluationSettings, raw.get("evaluation", {}))),
        book_starts=BookStartsSettings(**_filter_for_dataclass(BookStartsSettings, raw.get("book_starts", {}))),
        legacy_generation=LegacyGenerationSettings(
            **_filter_for_dataclass(LegacyGenerationSettings, raw.get("legacy_generation", {}))
        ),
        stockfish_generation=StockfishGenerationSettings(
            **_filter_for_dataclass(StockfishGenerationSettings, raw.get("stockfish_generation", {}))
        ),
        diagnostics=DiagnosticsSettings(**_filter_for_dataclass(DiagnosticsSettings, raw.get("diagnostics", {}))),
        watchdog=WatchdogSettings(**_filter_for_dataclass(WatchdogSettings, raw.get("watchdog", {}))),
    )
    return _config


def reload_config(path: Path = SETTINGS_PATH) -> Config:
    """Force re-read settings.json (clears cache). Use after modifying settings at runtime."""
    global _config
    _config = None
    return load_config(path)


def validate_config(cfg: Config) -> list[str]:
    """Return a list of validation errors (empty = valid)."""
    errors: list[str] = []

    if cfg.training.num_residual_blocks < 1:
        errors.append("training.num_residual_blocks must be >= 1")
    if cfg.training.conv_channels < 1:
        errors.append("training.conv_channels must be >= 1")
    if cfg.training.learning_rate <= 0:
        errors.append("training.learning_rate must be positive")
    if cfg.training.batch_size < 1:
        errors.append("training.batch_size must be >= 1")
    if cfg.training.patience < 0:
        errors.append("training.patience must be >= 0")

    if cfg.mcts.num_games < 1:
        errors.append("mcts.num_games must be >= 1")
    if cfg.mcts.num_reads < 1:
        errors.append("mcts.num_reads must be >= 1")
    if cfg.mcts.c_puct <= 0:
        errors.append("mcts.c_puct must be > 0")
    if cfg.mcts.dirichlet_alpha < 0:
        errors.append("mcts.dirichlet_alpha must be >= 0")
    if cfg.mcts.inference_batch_size < 1:
        errors.append("mcts.inference_batch_size must be >= 1")

    if cfg.general.num_iterations < 1:
        errors.append("general.num_iterations must be >= 1")
    if cfg.general.num_processes < 1:
        errors.append("general.num_processes must be >= 1")

    if cfg.evaluation.num_games < 1:
        errors.append("evaluation.num_games must be >= 1")
    if not (0 < cfg.evaluation.promotion_score <= 1):
        errors.append("evaluation.promotion_score must be in (0, 1]")

    if cfg.watchdog.enabled:
        if cfg.watchdog.gpu_max_temp_c < 0:
            errors.append("watchdog.gpu_max_temp_c must be >= 0")
        if cfg.watchdog.ram_max_mb < 0:
            errors.append("watchdog.ram_max_mb must be >= 0")

    return errors
