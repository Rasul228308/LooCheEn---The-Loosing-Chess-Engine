"""Human-only run overrides, kept OUTSIDE config.py (which is concurrent work).

These values are agent-proposed, not yet approved. They thread into
``beta_chess/trainer.py`` via :func:`get_human_run`, which reads ``cfg.human_run``
if that namespace exists (it does not in the concurrent config) and otherwise
returns the defaults below. No training starts until the guide approves.

Numerical provenance: see ``docs/NUMERICAL_DECISIONS.md``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HumanRunConfig:
    # Only these source labels are trained on (filter applied to ColumnarData).
    source_allowlist: tuple = ("human",)

    # Legal-masked policy CE for human rows. Self-play/legacy rows carry an
    # empty legal mask and keep plain support-gather CE automatically.
    legal_masked_policy: bool = True
    # Auxiliary illegal-mass penalty coefficient. Legal-masked CE has zero
    # gradient on illegal logits, so illegal mass drifts down; this term
    # (-lambda * log(sum_legal p)) adds +lambda*p_illegal gradient back.
    # lambda=1 recovers plain-CE pressure; lambda=0 is the old behaviour.
    # PROPOSED, not approved.
    legal_mass_lambda: float = 0.0

    # Constant LR (no cosine decay). ``warmup_steps`` ramps LR linearly from
    # start_factor to the base LR over that many optimizer steps.
    constant_lr: bool = True
    warmup_steps: int = 250
    warmup_start_factor: float = 0.001

    # Human value loss scale (contract ``lambda_h``). Folded into value_weight
    # by ``beta_chess/human_loader.py``; kept here so the run plan documents it.
    lambda_h: float = 0.035
    # VALUE_PILOT_SFV: scale the baked (reliability * lambda_h) value weights,
    # and optionally multiply by a per-game 1/sqrt(game_length_plies) weight
    # renormalised to mean 1 in every batch.  The shards bake lambda_h=0.035,
    # so V1 (0.3) uses scale 8.571428571 and V2 (1.0) uses 28.571428571.
    value_weight_scale: float = 1.0
    # VALUE_V4W S1c: global policy-loss scale. Oracle rows carry policy_weight
    # 0 in their shard, so a global 0.25 masks them while human policy is 0.25.
    policy_weight_scale: float = 1.0
    # VALUE_V4W S3: frozen policy KL anchor on oracle rows only.
    # ``policy_kl_teacher`` is a checkpoint path; 0 weight disables the term.
    policy_kl_teacher: str | None = None
    policy_kl_weight: float = 0.0
    per_game_value_weighting: bool = False
    skip_dedup: bool = True
    # Multi-directory human pool (D6). Empty keeps the legacy single-dir path.
    pool_shard_dirs: tuple = ()
    prepared_shard_dir: str | None = None
    # T3 top-mover loss multiplier, applied lazily from top_mover_mask.u8.
    # 1.0 = pilot A (no change), 2.0 = pilot B. PROPOSED, not approved.
    top_mover_multiplier: float = 1.0
    # D2: train on every row, keep the held-out split unused.
    train_fraction: float = 1.0
    no_validation: bool = True
    save_last: bool = True
    # D6: two uniform passes, each without replacement, seed = base + pass.
    passes: int = 2
    # 0 means "run the configured passes to exhaustion"; >0 stops mid-pass.
    max_steps: int = 0

    # D3: log-only probe over seeded decision rows from the validation split.
    probe_shard_dir: str | None = None
    probe_rows: int = 20_000
    probe_every_steps: int = 5_000
    probe_seed: int = 235
    probe_batch_size: int = 256
    probe_abort_after_step: int = 5_000
    probe_abort_consecutive: int = 2

    # Optional throughput floor over a fixed optimizer-step window. 0 disables.
    min_steps_per_s: float = 0.0
    min_steps_per_s_start: int = 6_000
    min_steps_per_s_end: int = 10_000

    preflight_mem_fraction: float = 0.80
    preflight_loader_copies: int = 1
    preflight_state_mode: str = "memmap"
    preflight_hard_floor_gb: float = 2.0
    watchdog_mem_floor_gb: float = 2.0
    num_workers: int = 2
    mp_start_method: str = "spawn"

    # Game-pool capacity (>= corpus size; uniform sampling + eviction).
    pool_capacity: int = 2_748_385

    # Deterministic shuffle seed so the pre-epoch row permutation is
    # reproducible across crash/resume (supervised single-pass: order only
    # needs to be stable, the exact seed is not load-bearing).
    shuffle_seed: int = 235

    # Full5-lite segmented run: fixed chunk spans for this segment (global row
    # indices into the mixture dataset). Empty keeps the whole-pool
    # BlockShuffleSampler. Never crosses segment boundaries by construction.
    segment_chunk_spans: tuple = ()
    # Global optimizer step at segment start (0 for the first segment).
    global_step_offset: int = 0
    # Deterministic RNG seed applied at train() entry (torch/numpy/random/cuda).
    # -1 keeps the process RNG. Segmented runs set 235 + segment index so a
    # restarted segment replays the same dropout/noise stream.
    rng_seed: int = -1
    # Optional global-step linear LR decay on top of the constant-LR scheduler
    # (full5-lite option B). 0 disables; start/end are global steps.
    lr_decay_start_step: int = 0
    lr_decay_end_step: int = 0
    lr_decay_min_factor: float = 0.1
    throughput_mark_step: int = 0
    throughput_out: str = ""

    # Telemetry cadence in optimizer steps (0 disables).
    telemetry_every_n_steps: int = 10

    # Checkpoint every iteration (not just every N epochs).
    checkpoint_every_iteration: bool = True

    # Intra-iteration crash-checkpoint cadence in optimizer steps (0 disables).
    checkpoint_every_n_steps: int = 500

    # Optional pilot naming. Empty keeps the historical current_net_b*c* name.
    checkpoint_prefix: str = ""
    # Optional D5c sidecar whose optimizer/scaler state initializes this run.
    # Model weights are loaded separately; scheduler state is deliberately not
    # restored so a constant-LR continuation uses no new warmup.
    init_optimizer_sidecar: str | None = None
    # Optional parameter-name prefixes to unfreeze (empty = train everything).
    # Used by V4 W1 (value head only); frozen modules stay in eval mode.
    trainable_prefixes: tuple = ()
    # Extra model-only checkpoints at exact optimizer steps (pilot spread rule).
    milestone_steps: tuple = ()
    # Smoke test only: keep the final crash checkpoint so a resume can be tested.
    keep_crash_checkpoint: bool = False

    # Tripwires.
    tripwire_nonfinite: bool = True
    tripwire_device_mismatch: bool = True
    tripwire_forbidden_source: bool = True
    tripwire_resume_mismatch: bool = True
    tripwire_grad_norm_threshold: float | None = None  # explicit; auto rule below

    # Auto grad-norm tripwire: threshold = factor * rolling median of the
    # first ``window`` step norms, active only after ``min_samples`` norms.
    # Median-relative, so it must clear the natural heavy tail: observed
    # finite spikes reach ~11x median within a single epoch while the update
    # stays bounded by grad_clip_norm. 50x is a divergence alarm, not a
    # step-sanity check.
    grad_norm_threshold_factor: float = 50.0
    grad_norm_threshold_window: int = 100
    grad_norm_threshold_min_samples: int = 50
    grad_norm_nonfinite_limit: int = 20  # consecutive non-finite norms before abort

    # Hard-forbidden source labels (raise on sight, even if allowlist filters).
    forbidden_sources: tuple = ("book", "solved", "oracle")


DEFAULTS = HumanRunConfig()


def _pick(hr, name):
    """Return ``hr.<name>``, falling back to the :data:`DEFAULTS` value."""
    return getattr(hr, name, getattr(DEFAULTS, name))


def get_human_run(cfg=None) -> HumanRunConfig:
    """Return the human-run override; falls back to :data:`DEFAULTS`."""
    if cfg is not None and getattr(cfg, "human_run", None) is not None:
        hr = cfg.human_run
        return HumanRunConfig(
            source_allowlist=tuple(_pick(hr, "source_allowlist")),
            legal_masked_policy=bool(_pick(hr, "legal_masked_policy")),
            legal_mass_lambda=float(_pick(hr, "legal_mass_lambda")),
            constant_lr=bool(_pick(hr, "constant_lr")),
            warmup_steps=int(_pick(hr, "warmup_steps")),
            warmup_start_factor=float(_pick(hr, "warmup_start_factor")),
            init_optimizer_sidecar=_pick(hr, "init_optimizer_sidecar"),
            trainable_prefixes=tuple(_pick(hr, "trainable_prefixes")),
            min_steps_per_s=float(_pick(hr, "min_steps_per_s")),
            min_steps_per_s_start=int(_pick(hr, "min_steps_per_s_start")),
            min_steps_per_s_end=int(_pick(hr, "min_steps_per_s_end")),
            lambda_h=float(_pick(hr, "lambda_h")),
            value_weight_scale=float(_pick(hr, "value_weight_scale")),
            policy_weight_scale=float(_pick(hr, "policy_weight_scale")),
            policy_kl_teacher=_pick(hr, "policy_kl_teacher"),
            policy_kl_weight=float(_pick(hr, "policy_kl_weight")),
            per_game_value_weighting=bool(_pick(hr, "per_game_value_weighting")),
            pool_shard_dirs=tuple(_pick(hr, "pool_shard_dirs")),
            top_mover_multiplier=float(_pick(hr, "top_mover_multiplier")),
            train_fraction=float(_pick(hr, "train_fraction")),
            no_validation=bool(_pick(hr, "no_validation")),
            save_last=bool(_pick(hr, "save_last")),
            passes=int(_pick(hr, "passes")),
            max_steps=int(_pick(hr, "max_steps")),
            probe_shard_dir=_pick(hr, "probe_shard_dir"),
            probe_rows=int(_pick(hr, "probe_rows")),
            probe_every_steps=int(_pick(hr, "probe_every_steps")),
            probe_seed=int(_pick(hr, "probe_seed")),
            probe_batch_size=int(_pick(hr, "probe_batch_size")),
            probe_abort_after_step=int(_pick(hr, "probe_abort_after_step")),
            probe_abort_consecutive=int(_pick(hr, "probe_abort_consecutive")),
            preflight_loader_copies=int(_pick(hr, "preflight_loader_copies")),
            preflight_state_mode=str(_pick(hr, "preflight_state_mode")),
            preflight_hard_floor_gb=float(_pick(hr, "preflight_hard_floor_gb")),
            pool_capacity=int(_pick(hr, "pool_capacity")),
            shuffle_seed=int(_pick(hr, "shuffle_seed")),
            segment_chunk_spans=tuple(
                tuple(int(v) for v in span)
                for span in _pick(hr, "segment_chunk_spans")
            ),
            global_step_offset=int(_pick(hr, "global_step_offset")),
            rng_seed=int(_pick(hr, "rng_seed")),
            lr_decay_start_step=int(_pick(hr, "lr_decay_start_step")),
            lr_decay_end_step=int(_pick(hr, "lr_decay_end_step")),
            lr_decay_min_factor=float(_pick(hr, "lr_decay_min_factor")),
            throughput_mark_step=int(_pick(hr, "throughput_mark_step")),
            throughput_out=str(_pick(hr, "throughput_out")),
            telemetry_every_n_steps=int(_pick(hr, "telemetry_every_n_steps")),
            checkpoint_every_iteration=bool(_pick(hr, "checkpoint_every_iteration")),
            checkpoint_every_n_steps=int(_pick(hr, "checkpoint_every_n_steps")),
            checkpoint_prefix=str(_pick(hr, "checkpoint_prefix")),
            milestone_steps=tuple(_pick(hr, "milestone_steps")),
            keep_crash_checkpoint=bool(_pick(hr, "keep_crash_checkpoint")),
            tripwire_nonfinite=bool(_pick(hr, "tripwire_nonfinite")),
            tripwire_device_mismatch=bool(_pick(hr, "tripwire_device_mismatch")),
            tripwire_forbidden_source=bool(_pick(hr, "tripwire_forbidden_source")),
            tripwire_resume_mismatch=bool(_pick(hr, "tripwire_resume_mismatch")),
            tripwire_grad_norm_threshold=_pick(hr, "tripwire_grad_norm_threshold"),
            grad_norm_threshold_factor=float(_pick(hr, "grad_norm_threshold_factor")),
            grad_norm_threshold_window=int(_pick(hr, "grad_norm_threshold_window")),
            grad_norm_threshold_min_samples=int(_pick(hr, "grad_norm_threshold_min_samples")),
            grad_norm_nonfinite_limit=int(_pick(hr, "grad_norm_nonfinite_limit")),
            forbidden_sources=tuple(_pick(hr, "forbidden_sources")),
        )
    return DEFAULTS
