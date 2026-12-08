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

# Implemented position-sampling selectors. Must stay in sync with
# search.mcts.POSITION_SAMPLING_MODE (drift-guarded by tests/test_phase2_audit.py).
ALLOWED_POSITION_SAMPLING_MODES = ("evenly_spaced_v1",)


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
    resource_mode: str = "auto"
    calibrate_resources: bool = True
    threads_per_worker: int | None = None


@dataclass
class MCTSSettings:
    mode: str = "selfplay"
    num_games: int = 2048
    num_reads: int = 400
    backend: str = "legacy"
    num_reads_start: int = 200
    num_reads_max: int = 350
    num_reads_ramp_per_iter: int = 15
    game_move_limit: int = 80
    probability_of_subtree_reuse: float = 0.25
    inference_batch_size: int = 64
    enable_inference_batching: bool = True
    tt_capacity: int | None = None
    time_budget_minutes: float = 20.0
    c_puct: float = 1.5
    fpu_reduction: float = 0.2
    dirichlet_alpha: float = 0.3
    dirichlet_alpha_decay: float = 0.95
    dirichlet_epsilon: float = 0.25
    selfplay_value_weight_initial: float = 0.30
    selfplay_value_weight_ramp_per_iter: float = 0.02
    selfplay_value_weight_max: float = 1.0
    add_root_noise: bool = True
    # Forced-root fast path (native backend only): a nonterminal root with
    # exactly one legal move is resolved with a single simulation (evaluate
    # the forced child once; policy one-hot; q is a 1-simulation estimate).
    # Default False preserves the normal read budget everywhere — callers that
    # need a deeply-searched root value (self-play q labels) must opt in
    # explicitly because the q label semantics change.
    forced_root_fast_path: bool = False
    # SEARCH_FORCED experimental flags (native-only, default OFF).
    forced_chain: bool = False
    mcts_solver: bool = False
    max_forced_chain: int = 64
    value_q_zero: bool = False
    value_calibration_bias: tuple[float, float] = (0.0, 0.0)
    self_play_temperature: float = 1.0
    temperature_moves: int = 12
    virtual_loss: float = 1.0
    # Position-sampling A/B knob (one variable at a time): 0 = keep every ply of
    # each self-play game (production behavior); k>0 = write at most k plies per
    # game to the shards using the deterministic evenly_spaced_v1 selector
    # (search.mcts._evenly_spaced_keep). Override per process via env
    # BETACHESS_MAX_POSITIONS_PER_GAME so a branch driver can inject the knob
    # per arm without mutating the shared settings.json.
    max_positions_per_game: int = 0
    # Sampling-mode identity for audit records. The ONLY implemented selector is
    # "evenly_spaced_v1" (search.mcts.POSITION_SAMPLING_MODE). A cap > 0 with any
    # other mode fails configuration validation. With cap 0 the mode is recorded
    # but operationally inactive (every row is retained regardless of the value).
    position_sampling_mode: str = "evenly_spaced_v1"
    eval_temperature: float = 0.0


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
    overfit_val_rise_streak: int = 0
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
    # Generation-aware replay capacity (P4 replay-horizon workstream). Default
    # False preserves the legacy random keep-ratio loader exactly. When True the
    # loader retains explicit recent generations under a per-generation quota and
    # the shared global ``max_replay_positions`` cap, bounded by
    # ``replay_hard_max_positions`` (see beta_chess/replay_capacity.py).
    replay_generation_aware: bool = False
    # replay_recent_generation_count: TOTAL number of generation directories
    # eligible for selection, INCLUDING the newest. count=4 means the newest
    # generation plus the 3 preceding ones (4 directories total). The effective
    # rows are min(max_replay_positions, sum of the selected generations).
    replay_recent_generation_count: int = 0
    replay_per_generation_positions: int = 0
    replay_hard_max_positions: int = 250000
    replay_selection_seed: int = 0
    replay_allow_above_hard_max: bool = False
    replay_generation_fallback_legacy: bool = False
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
    unknown_policy_weight: float = 1.0
    unknown_value_weight: float = 1.0
    human_data_dir: str = "datasets/human_antichess_strict"
    book_data_dir: str = "datasets/book"
    solved_data_dir: str = "datasets/solved"
    legacy_data_dir: str = "datasets/legacy_model"
    opening_book_data_dir: str = "datasets/opening_book"
    max_external_positions: int = 500000
    max_lichess_fraction: float = 0.5
    min_lichess_fraction: float = 0.05
    max_book_fraction: float = 0.1
    max_solved_fraction: float = 0.1
    max_legacy_fraction: float = 0.3
    max_opening_book_fraction: float = 0.05
    augment_symmetry: bool = True
    per_batch_source_quotas: bool = True
    source_batch_quotas: dict[str, float] = field(default_factory=lambda: {"selfplay": 0.15, "lichess": 0.35})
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
    pgn_dir: str = "eval_pgns"
    use_sprt: bool = True
    sprt_min_games: int = 50
    sprt_max_games: int = 100
    sprt_alpha: float = 0.05
    sprt_beta: float = 0.1
    sprt_elo0: float = 0.0
    sprt_elo1: float = 8.0
    promotion_mode: str = "shadow"
    promotion_every_n_iters: int = 5
    promotion_baseline: str = "pinned_best"
    endgame_validation_enabled: bool = True
    solved_val_dir: str = "datasets/solved_val"
    endgame_regression_threshold: float = 0.05
    endgame_val_sample_size: int = 10000
    stop_after_consecutive_rejections: int = 0
    endgame_stop_regression_pct: float = 0.05
    endgame_floor: float = 0.0
    endgame_floor_from_iter: int = 2
    stop_on_plateau_iters: int = 0
    eval_temperature: float = 0.5
    eval_temperature_first_n_plies: int = 8
    paired_openings_fen: str = "evaluation/openings/mini_suite.fen"
    paired_opening_tau: float = 0.0
    search_quality_bench: bool = True
    search_quality_suite: str = "search_quality_suite.json"


@dataclass
class ConfirmationContractSettings:
    """Frozen Phase-3 confirmation contract (position-sampling A/B).

    Namespaced under ``experiments.position_sampling_confirmation`` and parsed
    ONLY by explicit ``--confirm`` paths. Ordinary pipeline startup and shadow
    SPRT never read or validate these fields. ``draw_probability`` and
    ``agreement_rho`` must be set to the independently calibrated values before
    ``--confirm prepare`` will accept the contract (fail closed).
    """

    margin_elo: float = 10.0
    alpha: float = 0.05
    beta: float = 0.10
    max_games: int = 4000
    max_pairs: int = 2000
    draw_probability: float | None = None
    agreement_rho: float | None = None
    protocol: str = "opening_bridge_paired_v1"
    reads: int = 200
    evaluation_temperature: float = 0.5
    temperature_plies: int = 8
    post_bridge_selection: str = "deterministic_argmax"


@dataclass
class ExperimentsSettings:
    """Top-level ``experiments`` namespace (confirmation-only config)."""

    position_sampling_confirmation: ConfirmationContractSettings | None = None


@dataclass
class BookStartsSettings:
    enabled: bool = False
    start_probability: float = 0.25
    decay_per_iteration: float = 0.9
    data_dir: str = "datasets/book_starts"


@dataclass
class LegacyGenerationSettings:
    checkpoint_path: str = "model_data/current_net_trained8_iter3.pth.tar"
    output_dir: str = "datasets/legacy_selfplay"
    num_iterations: int = 1
    num_workers: int = 4
    num_reads: int = 256


@dataclass
class DiagnosticsSettings:
    log_activations: bool = False
    # Behavior-neutral realized-minibatch provenance + loss attribution
    # (default off; see beta_chess/replay_contribution.py). When enabled, no
    # replay/loss/optimizer semantics change; only diagnostics are emitted.
    replay_contribution_enabled: bool = False
    # Dedup survivor rule: "legacy_first" (default, unchanged behavior) or
    # "freshest_selfplay" (an explicit, separately-approved data change).
    replay_dedup_survivor_rule: str = "legacy_first"


    # Bounded diagnostics orchestrator (tools/diagnostics_orchestrator.py).
    # All default OFF: nothing is collected unless explicitly opted in.
    orchestrator_enabled: bool = False
    orchestrator_offline_probes_enabled: bool = False
    orchestrator_probe_budget_ms: float = 5000.0
    orchestrator_expensive_probe_max: int = 3
    orchestrator_default_out_root: str = "diagnostics/orchestrator"


@dataclass
class WatchdogSettings:
    enabled: bool = True
    gpu_max_temp_c: int = 80
    ram_max_mb: int = 0
    cpu_max_usage_pct: int = 95
    consecutive_checks: int = 2


@dataclass
class MetricsSettings:
    """Phase 4 metrics system — tracking-only, no gate interaction.

    ``enabled`` gates the per-iteration hook in pipeline.py (default off;
    manual runs via tools/audit.py always work). Anchors are the promoted
    checkpoints from back_spacings iterations ago, tracked in
    ``model_data/anchors.json``. SPRT-vs-anchors is a session-end / manual
    run (reads 200+); the per-iteration quick mode uses ``quick_reads``.
    """

    enabled: bool = False
    holdout_dir: str = "datasets/holdout"
    holdout_lichess_rows: int = 10000
    holdout_selfplay_rows: int = 5000
    anchor_back_spacings: list[int] = field(default_factory=lambda: [5, 20])
    quick_reads: int = 50
    quick_games: int = 20
    sprt_reads: int = 200
    sprt_min_games: int = 20
    sprt_max_games: int = 60


@dataclass
class BenchmarkSettings:
    enabled: bool = False
    games: int = 60
    reads: int = 50
    max_fullmoves: int = 120
    carry_forward_floor: float = 0.45


@dataclass
class BookValidationSettings:
    """Unified Watkins opening-book validation (validation-only, default off).

    ``build`` (``tools/validate_book.py build``) decodes every proof artifact in
    ``book_dir`` (``.book`` + win-tree ``.done/.proof/.rev``) into one deduped,
    hashed corpus (``book_positions.jsonl``). ``score`` runs the candidate
    checkpoint on a sample of it (single-forward policy by default, optional
    ``--reads`` MCTS) and appends a row to ``book_validation_dashboard.jsonl``.
    The corpus is deliberately reusable later as weakly-supervised training data
    (value labels are exact W/L/D).
    """

    enabled: bool = False  # per-iteration pipeline hook (mirrors search-quality bench)
    book_dir: str = "datasets/watkins"
    positions: int = 1500  # positions scored per run
    reads: int = 0  # 0 = single-forward policy; >0 = low-reads MCTS
    seed: int = 7


@dataclass
class SelfplayQualityGateSettings:
    """Phase 1 self-play game-quality gate — tag-only telemetry (default off).

    Observability first: when enabled in ``tag_only`` mode the gate RECORDS a
    per-game quality record and a per-worker aggregate JSON. It NEVER filters
    training data, replaces games, or touches evaluation in this phase.
    ``min_game_ply`` and ``early_threefold_max_ply`` are REPORT-ONLY fields.

    ``exclude_train`` / ``early_stop_replace`` are NOT implemented yet: they
    log a high-severity warning and degrade to ``tag_only`` (see
    ``data_generation/quality_gate.resolve_mode``). ``strict_unimplemented_mode``
    makes development fail loudly with NotImplementedError instead.
    """

    enabled: bool = False
    mode: str = "tag_only"  # off | tag_only | exclude_train | early_stop_replace
    strict_unimplemented_mode: bool = False
    min_game_ply: int = 30  # report-only safety floor (never rejects in tag_only)
    early_threefold_max_ply: int = 16  # report-only pathological repetition bound
    replace_rejected: bool = False  # inert until early_stop_replace is implemented
    max_attempt_multiplier: float = 2.0  # inert until early_stop_replace is implemented
    warn_repetition_rate_ply12: float = 0.02
    warn_repetition_rate_ply20: float = 0.05
    hold_repetition_rate: float = 0.10
    stop_repetition_rate: float = 0.20


@dataclass
class RuntimeOverrides:
    """Mutable CLI overrides applied after settings.json is loaded.

    Pipeline CLI flags write here instead of mutating module globals
    (D2 cleanup). Readers resolve ``override if override is not None else setting``.
    """

    force_num_workers: int | None = None
    max_train_positions: int | None = None
    max_train_positions_auto: bool | None = None
    profile_resources: bool | None = None
    augment_symmetry: bool | None = None
    device: str | None = None
    source_batch_quotas: dict[str, float] | None = None
    max_lichess_shards_per_iter: int | None = None
    num_iterations: int | None = None
    skip_mcts: bool | None = None
    eval_enabled: bool | None = None
    max_runtime_minutes: float | None = None
    # Offline source-mixture ablations: "external_only" | "selfplay_only" |
    # "mixture" — the trainer skips its internal replay/external mixing and
    # trains ONLY on the pre-built pool (tools/ablate_mixtures.py).
    ablation_pool: str | None = None
    # Throughput-experiment plumbing (T5, all None-default = no-op):
    # force_num_processes overrides the MCTS worker count (plan/settings
    # otherwise); force_train_batch / force_grad_accum override the training
    # physical batch / accumulation (VRAM-calibrated plan otherwise);
    # use_amp is RESERVED (training forward already runs autocast; precision
    # experiments need parity checks first — do not wire without Experiment D).
    force_num_processes: int | None = None
    force_train_batch: int | None = None
    force_grad_accum: int | None = None
    use_amp: str | None = None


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
    diagnostics: DiagnosticsSettings = field(default_factory=DiagnosticsSettings)
    watchdog: WatchdogSettings = field(default_factory=WatchdogSettings)
    metrics: MetricsSettings = field(default_factory=MetricsSettings)
    benchmark: BenchmarkSettings = field(default_factory=BenchmarkSettings)
    book_validation: BookValidationSettings = field(default_factory=BookValidationSettings)
    selfplay_quality_gate: SelfplayQualityGateSettings = field(default_factory=SelfplayQualityGateSettings)
    experiments: ExperimentsSettings = field(default_factory=ExperimentsSettings)
    runtime: RuntimeOverrides = field(default_factory=RuntimeOverrides)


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
        diagnostics=DiagnosticsSettings(**_filter_for_dataclass(DiagnosticsSettings, raw.get("diagnostics", {}))),
        benchmark=BenchmarkSettings(**_filter_for_dataclass(BenchmarkSettings, raw.get("benchmark", {}))),
        book_validation=BookValidationSettings(
            **_filter_for_dataclass(BookValidationSettings, raw.get("book_validation", {}))
        ),
        watchdog=WatchdogSettings(**_filter_for_dataclass(WatchdogSettings, raw.get("watchdog", {}))),
        metrics=MetricsSettings(**_filter_for_dataclass(MetricsSettings, raw.get("metrics", {}))),
        selfplay_quality_gate=SelfplayQualityGateSettings(
            **_filter_for_dataclass(SelfplayQualityGateSettings, raw.get("selfplay_quality_gate", {}))
        ),
        experiments=ExperimentsSettings(
            position_sampling_confirmation=_load_confirmation_contract(raw.get("experiments", {}))
        ),
    )

    import encoding

    if _config.training.input_channels != encoding.INPUT_CHANNELS:
        raise ValueError(
            f"settings.json training.input_channels={_config.training.input_channels} does not match "
            f"encoding.INPUT_CHANNELS={encoding.INPUT_CHANNELS}"
        )
    if int(_config.mcts.max_positions_per_game or 0) < 0:
        raise ValueError(
            "settings.json mcts.max_positions_per_game must be >= 0 "
            "(0 = disabled / retain every training row of each game; "
            "k>0 is an EXPERIMENTAL branch-only candidate, never the production default)"
        )
    _mode = _config.mcts.position_sampling_mode
    if _mode not in ALLOWED_POSITION_SAMPLING_MODES:
        raise ValueError(
            f"settings.json mcts.position_sampling_mode={_mode!r} is not implemented; "
            f"supported modes: {list(ALLOWED_POSITION_SAMPLING_MODES)}"
        )

    _t = _config.training
    if int(_t.replay_selection_seed or 0) < 0:
        raise ValueError("settings.json training.replay_selection_seed must be >= 0")
    _hard = int(_t.replay_hard_max_positions or 0)
    _cap = int(_t.max_replay_positions or 0)
    if _hard > 0 and _cap > _hard and not bool(_t.replay_allow_above_hard_max):
        raise ValueError(
            f"settings.json training.max_replay_positions={_cap} exceeds "
            f"training.replay_hard_max_positions={_hard}; set "
            "training.replay_allow_above_hard_max=true to override explicitly"
        )
    if bool(_t.replay_generation_aware):
        if int(_t.replay_recent_generation_count or 0) < 1:
            raise ValueError(
                "settings.json training.replay_recent_generation_count must be >= 1 "
                "when training.replay_generation_aware is enabled"
            )
        if _cap <= 0:
            raise ValueError(
                "settings.json training.max_replay_positions must be > 0 "
                "when training.replay_generation_aware is enabled"
            )
    _rule = str(_config.diagnostics.replay_dedup_survivor_rule)
    if _rule not in ("legacy_first", "freshest_selfplay"):
        raise ValueError(
            f"settings.json diagnostics.replay_dedup_survivor_rule={_rule!r} is not supported; "
            "use 'legacy_first' (default) or 'freshest_selfplay'"
        )
    return _config


def _load_confirmation_contract(experiments_raw: dict) -> ConfirmationContractSettings | None:
    """Lazily parse the confirmation block (never validated in ordinary runs).

    ``experiments.position_sampling_confirmation`` is read ONLY on explicit
    ``--confirm`` paths; a missing/malformed block resolves to None here and is
    rejected later by ``evaluation.confirm_contract.load_confirm_contract``.
    """
    raw = experiments_raw.get("position_sampling_confirmation")
    if not isinstance(raw, dict) or len(raw) == 0:
        return None
    return ConfirmationContractSettings(**_filter_for_dataclass(ConfirmationContractSettings, raw))
