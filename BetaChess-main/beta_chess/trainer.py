"""BetaChess trainer — training loop, device management, diagnostics helpers.

Config comes from config.load_config(); no module-level config globals.
"""

#!/usr/bin/env python

import gc
import hashlib
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401
except ImportError:
    SummaryWriter = None  # type: ignore[assignment]

import beta_chess.origin_provenance as _origin
import beta_chess.replay_contribution as _contrib
import encoding
from beta_chess.checkpoint import (
    _delete_crash_checkpoint,
    _load_crash_checkpoint,
    _save_crash_checkpoint,
    load_model_checkpoint,
    save_model_checkpoint,
)
from beta_chess.curriculum import get_curriculum_fraction_limits
from beta_chess.data_loader import (
    SOURCE_CODES,
    BoardData,
    ColumnarData,
    SourceQuotaBatchSampler,
    _cap_columnar,
    _cap_rows,
    _coerce_dataset_rows,
    _concat_columnar,
    _estimate_columnar_memory,
    _slice_columnar,
    apply_source_fraction_limits_columnar,
    collate_sparse_batch,
    dedup_columnar,
    describe_columnar,
    load_external_training_rows,
    load_some_previous_games,
    policy_target_stats,
    rows_to_columnar,
    tag_selfplay,
)
from beta_chess.loss import ChessLoss, get_q_loss_weight, wdl_to_q
from beta_chess.model import ChessNet

INPUT_CHANNELS = encoding.INPUT_CHANNELS
MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE

# P3B observational gradient audit (default OFF; see beta_chess/gradient_audit.py).
_GRADIENT_AUDIT_ENABLED = os.environ.get("BETACHESS_GRADIENT_AUDIT") == "1"
_GRADIENT_AUDIT_OUT = os.environ.get("BETACHESS_GRADIENT_AUDIT_OUT") or "gradient_audit.jsonl"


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


def resolve_device(device_setting="auto"):
    """Resolve an explicit device policy once, without runtime fallback.

    ``auto`` selects CUDA when it is available, otherwise CPU. ``cpu`` forces
    CPU. ``cuda``/``cuda:N`` requires that device to exist and raises a clear
    error otherwise. CUDA availability is only a selection condition; runtime
    CUDA/OOM failures are never converted into a CPU run.
    """
    text = str(device_setting or "auto").strip().lower()
    if text in ("", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    requested = torch.device(text)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device requested ({device_setting!r}) but CUDA is not available. "
                "Use --device cpu or --device auto."
            )
        index = 0 if requested.index is None else requested.index
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise RuntimeError(
                f"CUDA device requested ({device_setting!r}) but only {count} CUDA device(s) are available."
            )
        return torch.device(f"cuda:{index}")
    if requested.type != "cpu":
        raise ValueError(f"Unsupported device policy {device_setting!r}; expected auto, cpu, or cuda[:N].")
    return torch.device("cpu")


def verify_model_device(net, device):
    """Fail if any model parameter or buffer is not on the resolved device."""
    expected = torch.device(device)
    if expected.type == "cuda" and expected.index is None:
        expected = torch.device("cuda:0")
    for name, tensor in net.named_parameters():
        if tensor.device != expected:
            raise RuntimeError(f"Model parameter {name!r} is on {tensor.device}, expected {expected}.")
    for name, tensor in net.named_buffers():
        if tensor.device != expected:
            raise RuntimeError(f"Model buffer {name!r} is on {tensor.device}, expected {expected}.")
    return expected


_DEVICE = None


def get_device(cfg=None):
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    _DEVICE = get_best_available_device(cfg.general.device if cfg is not None else "auto")
    return _DEVICE


DEVICE = get_device()


def set_device(device):
    """Override the cached device (used by pipeline --device CLI flag)."""
    global _DEVICE
    _DEVICE = device


def _last_finite(xs):
    """Last non-NaN value of a per-epoch loss list (val lists carry NaN
    placeholders on skipped validation epochs)."""
    finite = [float(x) for x in xs if x is not None and x == x]
    return finite[-1] if finite else None


def train(net, dataset, iteration=0, cfg=None):
    if cfg is None:
        from config import load_config

        cfg = load_config()

    t = cfg.training
    d = cfg.data
    dg = cfg.diagnostics
    g = cfg.general
    rt = cfg.runtime

    # Resolve CLI-overridable values: runtime overrides win over settings.json.
    profile_resources = rt.profile_resources if rt.profile_resources is not None else g.profile_resources
    augment_symmetry = rt.augment_symmetry if rt.augment_symmetry is not None else d.augment_symmetry
    force_num_workers = rt.force_num_workers if rt.force_num_workers is not None else t._force_num_workers
    batch_quotas = d._phase_batch_quotas if d._phase_batch_quotas else d.source_batch_quotas
    ckpt_prefix = f"current_net_b{t.num_residual_blocks}c{t.conv_channels}"

    # Behavior-neutral realized-minibatch provenance (default off). When on it
    # tags origins, records draw/reuse/loss attribution, and changes NO sampling,
    # loss, optimizer, or replay semantics.
    _contrib_on = bool(getattr(dg, "replay_contribution_enabled", False))
    _origin.set_enabled(_contrib_on)
    if _contrib_on:
        _origin.reset_dedup_stats()
        print("[REPLAY-CONTRIB] realized-minibatch provenance enabled (behavior-neutral)")

    max_train_auto = (
        rt.max_train_positions_auto if rt.max_train_positions_auto is not None else t.max_train_positions_auto
    )
    plan = None
    try:
        from resources import auto_enabled, get_plan

        if auto_enabled(cfg):
            plan = get_plan(cfg)
    except Exception:
        plan = None
    if rt.max_train_positions is not None:
        max_train = rt.max_train_positions
    elif plan is not None:
        max_train = plan.max_train_positions
        print(f"[RESOURCE] max_train_positions={max_train} (auto plan)")
    elif max_train_auto:
        max_train = detect_optimal_dataset_sizes()[0]
    else:
        max_train = t.max_train_positions
    if plan is not None:
        cfg.data.max_external_positions = plan.max_external_positions
        cfg.data.max_replay_positions = plan.max_replay_positions

    # Columnar end-to-end: the dataset arrives as a ColumnarData (train
    # path) or a legacy row list (defensive fallback, bridged once). No
    # per-row Python object is ever materialized on the columnar path —
    # this is the fix for the ~1100 s/iter object tax measured in the perf
    # pass (per-row arrays were built at load, then torn down at return).
    # Fresh self-play slice carries its origin generation (no-op when disabled).
    if _contrib_on and isinstance(dataset, ColumnarData):
        dataset = tag_selfplay(dataset, iteration)
    if isinstance(dataset, ColumnarData):
        cd = _cap_columnar(dataset, max_train)
    else:
        cd = rows_to_columnar(_cap_rows(_coerce_dataset_rows(dataset), max_train))
    if cd is None:
        print("Not enough compatible training rows; skipping training")
        return None, {
            "final_train_loss": None,
            "best_val_loss": None,
            "epochs": 0,
            "overfit": False,
            "nan": False,
        }

    # Self-play slice statistics BEFORE replay/external mixing: target
    # entropy/support diversity and per-source row counts (lifecycle row).
    _selfplay_stats = policy_target_stats(cd)
    _source_histogram = {}
    codes, counts = np.unique(cd.sources, return_counts=True)
    _source_histogram = {int(c): int(n) for c, n in zip(codes, counts, strict=False)}
    _fresh_slice_rows = len(cd)  # current-generation slice, BEFORE replay mixing
    _replay_provenance_summary = None

    _t0 = time.time()
    ablation_pool = getattr(rt, "ablation_pool", None) or "mixture" if getattr(rt, "ablation_pool", None) is not None else None
    if ablation_pool is not None:
        # Offline source-mixture ablation: the caller pre-built the exact
        # pool (external-only / selfplay-only / mixture); the trainer must
        # NOT add its own replay/external mixing on top.
        previous_games, external_cd, lichess_exhausted = None, None, False
        print(f"[Ablation] ablation_pool={ablation_pool}: internal replay/external mixing skipped")
    else:
        # P4-extension observability: open a bounded recorder for this iteration's
        # replay selection. Observational only (never changes selection/caps).
        from beta_chess import replay_provenance as _replay_provenance

        _replay_provenance.begin(iteration)
        previous_games = load_some_previous_games(iteration - 1)
        if previous_games is not None and len(previous_games) > 0:
            cd = _concat_columnar([cd, previous_games])
            cd = _cap_columnar(cd, max_train)
        print(
            f"[TIMING] load_some_previous_games = {time.time() - _t0:.1f}s, "
            f"{len(previous_games) if previous_games is not None else 0} rows"
        )

        _t0 = time.time()
        external_cd, lichess_exhausted = load_external_training_rows()
        if external_cd is not None and len(external_cd) > 0:
            cd = _concat_columnar([cd, external_cd])
            curriculum_limits = get_curriculum_fraction_limits(iteration, lichess_exhausted)
            cd = apply_source_fraction_limits_columnar(cd, fraction_limits=curriculum_limits)
            cd = _cap_columnar(cd, max_train)
        if lichess_exhausted:
            print(
                f"[Data] iteration {iteration}: all lichess shards consumed, cycling with floor={d.lichess_exhausted_floor}"
            )
        print(
            f"[TIMING] load_external_training_rows = {time.time() - _t0:.1f}s, "
            f"{len(external_cd) if external_cd is not None else 0} rows"
        )
        # Close the provenance recorder: writes the compact per-group JSONL under
        # datasets/iter{N}/ and returns the lifecycle summary (never raises).
        try:
            _replay_provenance.record_external_rows(external_cd)
        except Exception as _prov_exc:  # pragma: no cover - observability only
            print(f"[REPLAY-PROVENANCE] external row record skipped: {_prov_exc}")
        _replay_provenance_summary = _replay_provenance.finish(
            iteration, current_generation_rows=_fresh_slice_rows
        )
    # Columnar arrays need no early-free dance: dropping the references
    # here frees plain numpy buffers (the legacy rows/external objects that
    # needed rows.clear()/del live only on the legacy fallback path).
    _external_rows_loaded = len(external_cd) if external_cd is not None else 0
    _replay_rows_loaded = len(previous_games) if previous_games is not None else 0
    del previous_games, external_cd

    describe_columnar(cd, "combined training data")

    # Deduplicate by exact state bytes, vectorized (np.unique over a uint8
    # view) — replaces the per-row tobytes() hashing loop (~26 s at 165k).
    total_rows_before_dedup = len(cd)
    deduped_cd = dedup_columnar(cd)
    if len(deduped_cd) < len(cd):
        print(f"Deduplication: {len(cd)} -> {len(deduped_cd)} ({len(cd) - len(deduped_cd)} duplicates removed)")
        cd = deduped_cd

    _log_memory_light("Post-dedup (columnar)")

    if len(cd) < 2:
        print("Not enough compatible training rows; skipping training")
        return None, {
            "final_train_loss": None,
            "best_val_loss": None,
            "epochs": 0,
            "overfit": False,
            "nan": False,
        }

    est_bytes = _estimate_columnar_memory(cd)
    print(f"[Data] Estimated dataset memory: {est_bytes / 1024**2:.0f}MB ({len(cd)} rows)")
    # Shuffle once by index permutation, then slice (arrays stay contiguous).
    cd = _slice_columnar(cd, np.random.permutation(len(cd)))

    net.to(DEVICE)
    net.train()
    if plan is not None:
        torch.set_num_threads(plan.training_threads)
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    criterion = ChessLoss().to(DEVICE)
    optimizer = optim.AdamW(
        net.parameters(),
        lr=t.learning_rate,
        weight_decay=t.weight_decay,
        amsgrad=t.use_amsgrad,
    )
    if t.lr_scheduler == "cosine":
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.001, total_iters=max(1, t.warmup_epochs)
        )
        cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, t.num_epochs - t.warmup_epochs), eta_min=1e-5
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            [warmup_scheduler, cosine_scheduler],
            milestones=[max(1, t.warmup_epochs)],
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=t.lr_step_size, gamma=t.lr_gamma)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    # Training-progress invariant: snapshot the net's flattened parameters at
    # entry so the pipeline can verify the checkpoint ACTUALLY changed after
    # training (the iter20-23 incident: the old gate reverted every trained
    # candidate to the baseline, producing byte-identical checkpoints while
    # training reported success).
    _base_flat = torch.cat([p.detach().reshape(-1) for p in net.parameters()]).to(DEVICE)
    _optimizer_steps = 0
    _batches_consumed = 0
    _grad_norms = []
    # Always-on step timers (T3 observability): host-side approximate, no
    # cuda.synchronize on the normal path; the sync (precise) measurement
    # stays behind profile_resources.
    _step_fwd_ms, _step_data_ms, _step_bwd_ms, _step_gap_ms = [], [], [], []

    split_idx = max(1, int(len(cd) * 0.85))
    if split_idx >= len(cd):
        split_idx = len(cd) - 1

    # Columnar construction: slices are zero-copy views; from_columns only
    # transposes states and wraps the arrays in tensors.
    train_set = BoardData.from_columns(_slice_columnar(cd, slice(0, split_idx)), augment_symmetry=augment_symmetry)
    val_set = BoardData.from_columns(_slice_columnar(cd, slice(split_idx, len(cd))), augment_symmetry=False)
    print(f"train source counts: {dict(train_set.source_counts())}")
    print(f"validation source counts: {dict(val_set.source_counts())}")

    pin_memory = torch.cuda.is_available()

    # Auto-detect safe num_workers (or use override)
    est_bytes = _estimate_columnar_memory(cd)
    _unique_rows_after_dedup = len(cd)
    # The combined arrays are only needed for the split above; dropping the
    # reference frees plain numpy buffers (the legacy path needed an explicit
    # early-free here because per-row Python objects were slow to tear down —
    # the columnar path has none).
    del cd
    if force_num_workers is not None:
        nw = force_num_workers
        print(f"[DataLoader] Forced num_workers={nw} (CLI override)")
    else:
        max_nw = plan.dataloader_max_workers if plan is not None else min(4, os.cpu_count() or 2)
        if max_nw == 0:
            nw = 0
            print("[RESOURCE] DataLoader num_workers=0 (auto plan: in-memory tensor dataset)")
        else:
            nw = _safe_num_workers(est_bytes, max_workers=max_nw, safety=0.6, overhead_factor=0.35)
            if plan is not None:
                print(f"[RESOURCE] DataLoader num_workers={nw} (auto plan, max {max_nw})")

    if nw == 0:
        print("[DataLoader] Using num_workers=0 (main process only) — slower but safe")

    # Training batch size / gradient accumulation: explicit runtime overrides
    # (T5 throughput plumbing) win, then the plan (auto mode) may scale them
    # from VRAM; the effective batch (physical * accum) grows with it.
    batch_size = t.batch_size
    accum_steps = t.gradient_accumulation_steps
    if rt.force_train_batch is not None:
        batch_size = max(1, int(rt.force_train_batch))
        if rt.force_grad_accum is not None:
            accum_steps = max(1, int(rt.force_grad_accum))
        print(
            f"[RESOURCE] train batch={batch_size} x accum={accum_steps} "
            f"(effective {batch_size * accum_steps}) from runtime override"
        )
    elif plan is not None and plan.train_batch_size is not None:
        batch_size = plan.train_batch_size
        accum_steps = plan.gradient_accumulation_steps or 1
        print(
            f"[RESOURCE] train batch={batch_size} x accum={accum_steps} "
            f"(effective {batch_size * accum_steps}) from VRAM calibration"
        )

    # Wrapper to safely create DataLoader with fallback. BoardData samples
    # carry a ragged sparse-policy triple, so every loader must use the
    # vectorized collate_fn (collate_sparse_batch).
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
                collate_fn=collate_sparse_batch,
            )
            if nw > 0:
                _ = next(iter(loader))
            return loader, nw
        except (MemoryError, RuntimeError) as e:
            print(f"[DataLoader] num_workers={nw} failed ({type(e).__name__}: {e}); falling back to num_workers=0")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return (
                DataLoader(
                    dataset_obj,
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=0,
                    pin_memory=pin_memory,
                    collate_fn=collate_sparse_batch,
                ),
                0,
            )

    recorder = None
    if _contrib_on:
        def _sha256_file(p):
            if not os.path.exists(p):
                return None
            hh = hashlib.sha256()
            with open(p, "rb") as fh:
                for ch in iter(lambda: fh.read(1 << 20), b""):
                    hh.update(ch)
            return hh.hexdigest()

        # Arm-isolated explicit output root injected by the experiment driver.
        # Fallback (non-arm runs) stays the historical relative path.
        out_root = os.environ.get("BETACHESS_REPLAY_CONTRIBUTION_OUT") or os.path.join(
            "diagnostics", "replay_contribution"
        )
        out_dir = os.path.join(out_root, f"iter{iteration}")
        _in_ckpt = os.path.join("model_data", f"{ckpt_prefix}_iter{iteration}.pth.tar")
        metadata = {
            "schema_version": _contrib.SCHEMA_VERSION,
            "experiment_id": os.environ.get("BETACHESS_EXPERIMENT_ID") or None,
            "run_id": os.environ.get("BETACHESS_RUN_ID") or None,
            "arm_id": os.environ.get("BETACHESS_ARM_ID") or "unknown",
            "arm_role": os.environ.get("BETACHESS_ARM_ROLE") or "unknown",
            "arm_root": os.environ.get("BETACHESS_ARM_ROOT") or os.path.abspath("."),
            "physical_output_root": os.path.abspath(out_root),
            "iteration": int(iteration),
            "code_revision": os.environ.get("BETACHESS_CODE_REV") or os.environ.get("BETACHESS_CODE_REVISION"),
            "resolved_settings_hash": os.environ.get("BETACHESS_RESOLVED_SETTINGS_HASH"),
            "replay_overlay_hash": os.environ.get("BETACHESS_REPLAY_OVERLAY_HASH"),
            "checkpoint_input_hash": _sha256_file(_in_ckpt),
            # Source-input manifest hash: binds replay telemetry to the frozen
            # input manifest for the current experiment. Injected by the driver
            # so the v3 manifest can verify that the same frozen inputs were used.
            "source_input_manifest_hash": os.environ.get("BETACHESS_SOURCE_INPUT_MANIFEST_HASH"),
            # The output checkpoint is written *after* train() returns, so it is
            # genuinely unknown here. Never pretend it is known: the immutable
            # final_iteration_manifest.json (written by the driver after the
            # pipeline hashes the output) carries the real linkage.
            "checkpoint_output_hash": "PENDING",
            "checkpoint_output_hash_status": "NOT_AVAILABLE_DURING_TRAIN",
            "replay_generation_aware": bool(getattr(t, "replay_generation_aware", False)),
            "max_replay_positions": int(getattr(t, "max_replay_positions", 0) or 0),
            "replay_recent_generation_count": int(getattr(t, "replay_recent_generation_count", 0) or 0),
            "sampler_id": "source_quota_batch_sampler",
            "batch_size": int(batch_size),
            "grad_accum": int(accum_steps),
            "origin_iteration_semantics": "self-play generation iteration; sentinel otherwise",
        }
        recorder = _contrib.ContributionRecorder(out_dir, metadata, len(train_set))
        # Stable source codebook (outside the batch loop): codes 0..N-1.
        recorder.num_sources = max(SOURCE_CODES.values()) + 1

    if d.per_batch_source_quotas and batch_quotas:
        train_sources = set(train_set.sources)
        quota_sources_available = train_sources & set(batch_quotas.keys())
        if not quota_sources_available:
            train_loader, _ = _safe_create_loader(train_set, True, batch_size, nw, pin_memory)
        else:
            batch_sampler = SourceQuotaBatchSampler(train_set, batch_size, batch_quotas)
            if recorder is not None:
                batch_sampler = _contrib.RecordingBatchSampler(batch_sampler, recorder, train_set)
            try:
                train_loader = DataLoader(
                    train_set,
                    batch_sampler=batch_sampler,
                    num_workers=nw,
                    pin_memory=pin_memory,
                    prefetch_factor=4 if nw > 0 else None,
                    persistent_workers=nw > 0,
                    collate_fn=collate_sparse_batch,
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
                    collate_fn=collate_sparse_batch,
                )
    else:
        train_loader, _ = _safe_create_loader(train_set, True, batch_size, nw, pin_memory)

    val_loader, _ = _safe_create_loader(val_set, False, batch_size, nw, pin_memory)

    _log_memory_light("Post-DataLoader creation")

    try:
        best_val_loss = float("inf")
        best_checkpoint_path = f"model_data/{ckpt_prefix}_iter{iteration + 1}.pth.tar"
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

        if profile_resources:
            _log_memory("Train start")
            gc.collect()

        _log_memory_light("Training loop start")

        writer = SummaryWriter(f"runs/iter_{iteration}") if SummaryWriter is not None else None
        _global_step = 0

        _train_loop_t0 = time.perf_counter()

        _val_curve = []  # (train_loss, val_loss) at val-check epochs, for overfit detection
        state = None  # last training batch, reused by the activation sampler

        for epoch in range(start_epoch, t.num_epochs):
            net.train()
            total_train_loss = 0.0
            total_train_policy_loss = 0.0
            total_train_value_loss = 0.0
            total_train_moves_left_loss = 0.0
            cum_data_ms = 0.0
            cum_fwd_ms = 0.0
            cum_bwd_opt_ms = 0.0
            cum_gap_ms = 0.0
            cum_sync_ms = 0.0
            cum_fetch_ms = 0.0

            _prev_batch_end = None
            _epoch_t0 = time.perf_counter()
            for i, data in enumerate(train_loader, 0):
                batch_start = time.perf_counter()
                if _prev_batch_end is not None:
                    cum_fetch_ms += (batch_start - _prev_batch_end) * 1000.0
                t0 = batch_start
                (
                    state,
                    policy_indices,
                    policy_probs,
                    policy_row_ptr,
                    z_value,
                    q_value,
                    policy_weight,
                    value_weight,
                    sources_batch,
                    moves_left,
                    origin_kind_batch,
                    origin_iteration_batch,
                ) = data
                state = state.to(DEVICE, non_blocking=True).float()
                policy_indices = policy_indices.to(DEVICE, non_blocking=True)
                policy_probs = policy_probs.to(DEVICE, non_blocking=True).float()
                policy_row_ptr = policy_row_ptr.to(DEVICE, non_blocking=True)
                z_value = z_value.to(DEVICE, non_blocking=True).float()
                q_value = q_value.to(DEVICE, non_blocking=True).float()
                value = (1.0 - q_loss_weight) * z_value + q_loss_weight * q_value
                policy_weight = policy_weight.to(DEVICE, non_blocking=True).float()
                value_weight = value_weight.to(DEVICE, non_blocking=True).float()
                moves_left = moves_left.to(DEVICE, non_blocking=True).float()
                t1 = time.perf_counter()

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    policy_pred, value_pred, moves_left_pred = net(state)
                    if recorder is not None:
                        loss, policy_loss, value_loss, moves_left_loss, _per_example = criterion(
                            value,
                            value_pred,
                            (policy_indices, policy_probs, policy_row_ptr),
                            policy_pred,
                            policy_weight,
                            value_weight,
                            target_moves_left=moves_left,
                            moves_left_pred=moves_left_pred,
                            return_parts=True,
                            return_per_example=True,
                        )
                    else:
                        loss, policy_loss, value_loss, moves_left_loss = criterion(
                            value,
                            value_pred,
                            (policy_indices, policy_probs, policy_row_ptr),
                            policy_pred,
                            policy_weight,
                            value_weight,
                            target_moves_left=moves_left,
                            moves_left_pred=moves_left_pred,
                            return_parts=True,
                        )
                        _per_example = None
                t2 = time.perf_counter()

                if _contrib.diagnostics_active(recorder, _per_example):
                    # Device-side grouped accumulation: the per-example loss
                    # vectors stay on DEVICE and are grouped by compact integer
                    # ids with index_add_. No per-batch GPU->CPU diagnostic sync.
                    # source_codes_batch is an int8 tensor from collate_sparse_batch
                    # (no Python string->int normalization on the hot path).
                    _src_t = sources_batch.to(torch.long, non_blocking=True)
                    _ok_t = origin_kind_batch.to(torch.long, non_blocking=True)
                    _oi_t = origin_iteration_batch.to(torch.long, non_blocking=True)
                    _age_t = _contrib.age_bucket_codes_tensor(_ok_t, _oi_t, iteration)
                    _gid = _contrib.group_ids_tensor(_src_t, _age_t, len(_origin.AGE_BUCKETS))
                    if recorder._count_t is None:
                        recorder.init_loss_accumulators(
                            DEVICE, recorder.num_sources, list(_per_example.keys())
                        )
                    recorder.accumulate_loss_device(_gid, dict(_per_example))

                scaler.scale(loss).backward()
                if (i + 1) % accum_steps == 0:
                    # P3B observational gradient audit (default OFF). When
                    # BETACHESS_GRADIENT_AUDIT=1 this records one durable JSONL
                    # row per optimizer attempt WITHOUT changing optimizer,
                    # clipping, GradScaler, or settings behavior. Evidence:
                    # 38/60 continuation iterations logged non-finite
                    # grad_norm_mean/max while losses and params stayed finite;
                    # this audit exists to explain that mechanism.
                    _ga_on = _GRADIENT_AUDIT_ENABLED
                    _ga_out = _GRADIENT_AUDIT_OUT
                    _ga_snapshot = None
                    _ga_scale_before = None
                    if _ga_on:
                        from beta_chess import gradient_audit as _ga

                        _ga_scale_before = float(scaler.get_scale())
                        _ga_snapshot = _ga.params_snapshot(net.named_parameters())
                    scaler.unscale_(optimizer)
                    grad_total = torch.nn.utils.clip_grad_norm_(net.parameters(), t.grad_clip_norm)
                    _grad_norms.append(float(grad_total))
                    scaler.step(optimizer)
                    scaler.update()
                    if _ga_on:
                        from beta_chess import gradient_audit as _ga

                        _ga.append_record(
                            _ga_out,
                            _ga.build_step_record(
                                iteration=iteration,
                                epoch=epoch,
                                batch_index=i,
                                optimizer_steps=_optimizer_steps,
                                amp_enabled=scaler.is_enabled(),
                                scale_before=_ga_scale_before,
                                scale_after=float(scaler.get_scale()),
                                unscale_called=True,
                                preclip_total_norm=grad_total,
                                postclip_total_norm=_ga.postclip_global_norm(net.parameters()),
                                grad_scan=_ga.scan_named_grads(net.named_parameters()),
                                snapshot=_ga_snapshot,
                                parameters=net.named_parameters(),
                                loss_finite=bool(torch.isfinite(loss).all().item()),
                                out_path=_ga_out,
                            ),
                        )
                    optimizer.zero_grad(set_to_none=True)
                    _optimizer_steps += 1
                _batches_consumed += 1
                t3 = time.perf_counter()
                total_train_loss += loss.item()
                total_train_policy_loss += policy_loss.item()
                total_train_value_loss += value_loss.item()
                total_train_moves_left_loss += moves_left_loss.item()
                # Always-on approximate step timers (T3; host-side, async
                # kernels — no cuda.synchronize on the normal path).
                cum_data_ms += (t1 - t0) * 1000.0
                cum_fwd_ms += (t2 - t1) * 1000.0
                cum_bwd_opt_ms += (t3 - t2) * 1000.0
                cum_gap_ms += (time.perf_counter() - t0) * 1000.0 - (t3 - t0) * 1000.0
                _step_data_ms.append((t1 - t0) * 1000.0)
                _step_fwd_ms.append((t2 - t1) * 1000.0)
                _step_bwd_ms.append((t3 - t2) * 1000.0)
                _step_gap_ms.append((time.perf_counter() - t0) * 1000.0 - (t3 - t0) * 1000.0)
                if profile_resources:
                    # Synchronized/precise sampled mode: how far the GPU queue
                    # is behind (~gap if GPU-bound, ~0 if the CPU stalls).
                    torch.cuda.synchronize()
                    cum_sync_ms += (time.perf_counter() - t3) * 1000.0
                _prev_batch_end = time.perf_counter()

                if (i + 1) % t.print_interval == 0:
                    q_pred = wdl_to_q(value_pred[0]).item()
                    print(
                        f"Process ID: {os.getpid()} [Epoch: {epoch + 1}, "
                        f"{(i + 1) * batch_size}/{len(train_set)} points] "
                        f"average loss per batch: {total_train_loss / (i + 1):.6f}"
                    )
                    print(
                        f"Loss parts: policy={total_train_policy_loss / (i + 1):.6f}, "
                        f"value={total_train_value_loss / (i + 1):.6f}"
                    )
                    # Target: the index with the max target mass in row 0
                    # (sparse triple; k=0 -> -1).
                    t0_s, t0_e = int(policy_row_ptr[0]), int(policy_row_ptr[1])
                    if t0_e > t0_s:
                        target_argmax = int(policy_indices[t0_s : t0_e][policy_probs[t0_s : t0_e].argmax()])
                    else:
                        target_argmax = -1
                    print(f"Policy: target={target_argmax}, pred={policy_pred[0].argmax().item()}")
                    print(f"Value: target={value[0].item()}, pred_q={q_pred:.4f}")

            if epoch % 4 == 3 or epoch == t.num_epochs - 1:
                net.eval()
                total_val_loss = torch.tensor(0.0, device=DEVICE)
                total_val_policy_loss = torch.tensor(0.0, device=DEVICE)
                total_val_value_loss = torch.tensor(0.0, device=DEVICE)
                total_val_moves_left_loss = torch.tensor(0.0, device=DEVICE)

                with torch.inference_mode():
                    for _i, data in enumerate(val_loader, 0):
                        (
                            state,
                            policy_indices,
                            policy_probs,
                            policy_row_ptr,
                            z_value,
                            q_value,
                            policy_weight,
                            value_weight,
                            _,
                            moves_left,
                            _,
                            _,
                        ) = data
                        state = state.to(DEVICE, non_blocking=True).float()
                        policy_indices = policy_indices.to(DEVICE, non_blocking=True)
                        policy_probs = policy_probs.to(DEVICE, non_blocking=True).float()
                        policy_row_ptr = policy_row_ptr.to(DEVICE, non_blocking=True)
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
                            (policy_indices, policy_probs, policy_row_ptr),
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
            if epoch % 4 == 3 or epoch == t.num_epochs - 1:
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
                    if epoch % 4 == 3 or epoch == t.num_epochs - 1
                    else ""
                )
            )
            if profile_resources:
                print(
                    f"Epoch timing: data_load={cum_data_ms:.0f}ms fetch={cum_fetch_ms:.0f}ms "
                    f"gap={cum_gap_ms:.0f}ms sync={cum_sync_ms:.0f}ms "
                    f"wall={(time.perf_counter() - _epoch_t0) * 1000:.0f}ms "
                    f"forward={cum_fwd_ms:.0f}ms backward+opt={cum_bwd_opt_ms:.0f}ms "
                    f"({cum_data_ms / batches:.2f}/{cum_fwd_ms / batches:.2f}/{cum_bwd_opt_ms / batches:.2f}ms per batch)"
                )

            if profile_resources:
                _log_memory(f"Epoch {epoch + 1} end")

            val_did_run = epoch % 4 == 3 or epoch == t.num_epochs - 1
            if val_did_run:
                if dg.log_activations:
                    _sample_activations(net, state, iteration, epoch + 1, _global_step, writer)
                if t.overfit_val_rise_streak > 0:
                    _val_curve.append((avg_train_loss, avg_val_loss))
                ema_val = avg_val_loss if ema_val is None else 0.9 * ema_val + 0.1 * avg_val_loss
                if ema_val < best_val_loss - 1e-5:
                    best_val_loss = ema_val
                    counter = 0
                    print("Early stopping counter reset (EMA smoothed)")
                    if epoch % 4 == 0 or epoch == t.num_epochs - 1:
                        save_model_checkpoint(net, best_checkpoint_path)
                        saved_best = True
                else:
                    counter += 1
                    print(f"Early stopping counter: {counter} out of {t.patience} (EMA val: {ema_val:.6f})")
                    print(f"Best val loss: {best_val_loss}")

            if counter >= t.patience:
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

            if t.checkpoint_interval_epochs > 0 and (epoch + 1) % t.checkpoint_interval_epochs == 0:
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

        if profile_resources:
            _log_memory("Train complete")

        if t.save_loss_plot:
            plt.style.use("seaborn-v0_8-darkgrid")
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(
                f"Iteration {iteration} — Training Curves\n"
                f"Model: {t.num_residual_blocks} blocks × {t.conv_channels} ch | "
                f"Device: {DEVICE} | Batch: {batch_size}×{accum_steps}",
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

        overfit = False
        if t.overfit_val_rise_streak > 0 and len(_val_curve) >= t.overfit_val_rise_streak + 1:
            streak = 0
            for i in range(1, len(_val_curve)):
                train_improved = _val_curve[i][0] < _val_curve[i - 1][0]
                val_rose = _val_curve[i][1] > _val_curve[i - 1][1]
                streak = streak + 1 if train_improved and val_rose else 0
                if streak >= t.overfit_val_rise_streak:
                    overfit = True
                    break
        # Training-progress invariant metrics: the flattened-parameter delta
        # between train() entry and exit, plus the actual optimizer steps and
        # batches consumed. The pipeline fail-fasts when training reports
        # success but the delta is ~0 (no-op checkpoint).
        _final_flat = torch.cat([p.detach().reshape(-1) for p in net.parameters()]).to(DEVICE)
        _param_delta_norm = float((_final_flat - _base_flat).norm().item())
        train_metrics = {
            "final_train_loss": float(train_losses[-1]) if train_losses else None,
            "best_val_loss": float(best_val_loss) if val_losses else None,
            "epochs": len(train_losses),
            "overfit": overfit,
            "nan": bool(train_losses and not np.isfinite(train_losses[-1])),
            "param_delta_norm": round(_param_delta_norm, 6),
            "optimizer_steps": _optimizer_steps,
            "batches_consumed": _batches_consumed,
            # Per-head losses (policy/value/moves-left), not just the total:
            # the train/val gap per head is the overfit-detection signal.
            "final_train_policy_loss": _last_finite(train_policy_losses),
            "final_train_value_loss": _last_finite(train_value_losses),
            "final_train_moves_left_loss": _last_finite(train_moves_left_losses),
            "final_val_policy_loss": _last_finite(val_policy_losses),
            "final_val_value_loss": _last_finite(val_value_losses),
            "final_val_moves_left_loss": _last_finite(val_moves_left_losses),
            # Gradient/update stats: clip_grad_norm_ returns the pre-clip
            # total norm (cheap, no extra computation).
            "grad_norm_mean": round(float(np.mean(_grad_norms)), 4) if _grad_norms else None,
            "grad_norm_max": round(float(np.max(_grad_norms)), 4) if _grad_norms else None,
            # Data composition: unique-state count and per-source rows.
            "total_rows_before_dedup": total_rows_before_dedup,
            "unique_rows_after_dedup": _unique_rows_after_dedup,
            "source_histogram": _source_histogram,
            "selfplay_target_entropy_mean": _selfplay_stats.get("entropy_mean"),
            "selfplay_target_entropy_p10": _selfplay_stats.get("entropy_p10"),
            "selfplay_target_entropy_p90": _selfplay_stats.get("entropy_p90"),
            "selfplay_mean_support": _selfplay_stats.get("mean_support"),
            # Resolved runtime values (settings/plan/CLI-override agnostic):
            # the lifecycle row records what was actually executed.
            "max_train_positions": max_train,
            "external_rows_loaded": _external_rows_loaded,
            "replay_rows_loaded": _replay_rows_loaded,
            "replay_provenance": _replay_provenance_summary,
            "effective_epochs": int(t.num_epochs),
            "effective_batch_size": int(batch_size),
            "effective_grad_accum": int(accum_steps),
            "effective_total_batch": int(batch_size * accum_steps),
            "effective_learning_rate": float(t.learning_rate),
            # Step-level training timing (T3): host-side approximate (async
            # kernels, no sync on the normal path; profile_resources adds
            # a sampled synchronized measurement).
            "train_loop_s": round(time.perf_counter() - _train_loop_t0, 3),
            "samples_per_s": round(
                (_batches_consumed * batch_size * accum_steps) / max(1e-9, time.perf_counter() - _train_loop_t0), 1
            ),
            "optimizer_steps_per_s": round(
                _optimizer_steps / max(1e-9, time.perf_counter() - _train_loop_t0), 3
            ),
            "step_fwd_ms_mean": round(float(np.mean(_step_fwd_ms)), 3) if _step_fwd_ms else None,
            "step_fwd_ms_p50": round(float(np.percentile(_step_fwd_ms, 50)), 3) if _step_fwd_ms else None,
            "step_fwd_ms_p99": round(float(np.percentile(_step_fwd_ms, 99)), 3) if _step_fwd_ms else None,
            "step_data_ms_mean": round(float(np.mean(_step_data_ms)), 3) if _step_data_ms else None,
            "step_bwd_opt_ms_mean": round(float(np.mean(_step_bwd_ms)), 3) if _step_bwd_ms else None,
            "step_gap_ms_mean": round(float(np.mean(_step_gap_ms)), 3) if _step_gap_ms else None,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else None,
            "train_timing_note": "host-side approximate (async kernels); synchronized/precise mode via profile_resources",
        }
        if recorder is not None:
            # Exactly ONE device->host transfer at iteration end for all grouped
            # loss aggregates (compact vectors only; zero per-batch syncs).
            if recorder._count_t is not None:
                recorder.finalize_loss_device()
            _out_ckpt = os.path.join("model_data", f"{ckpt_prefix}_iter{iteration + 1}.pth.tar")
            # Do not pretend the output hash is known: it does not exist until
            # the pipeline writes and hashes it. The driver writes the immutable
            # final_iteration_manifest.json with the real linkage afterwards.
            for _d in (recorder.base, recorder.metadata):
                _d["checkpoint_output_hash"] = "PENDING"
                _d["checkpoint_output_hash_status"] = "NOT_AVAILABLE_DURING_TRAIN"
            recorder.metadata["output_checkpoint_path"] = _out_ckpt.replace("\\", "/")
            recorder.metadata["output_checkpoint_present_at_train_return"] = bool(os.path.exists(_out_ckpt))
            recorder.metadata.update({
                "optimizer_steps": int(_optimizer_steps),
                "batches_consumed": int(_batches_consumed),
                "unique_rows_after_dedup": int(_unique_rows_after_dedup),
                "effective_total_batch": int(batch_size * accum_steps),
                "diagnostic_perf": dict(recorder._perf),
            })
            _snap = recorder.write()
            train_metrics["replay_contribution"] = {
                "output_dir": recorder.output_dir.replace("\\", "/"),
                "total_draws": _snap["total_draws"],
                "draw_by_age_bucket": _snap["draw_by_age_bucket"],
                "dedup": _snap["dedup"],
            }
            _origin.set_enabled(False)
        print(
            f"[TRAIN-PROGRESS] epochs={len(train_losses)} optimizer_steps={_optimizer_steps} "
            f"batches={_batches_consumed} param_delta_norm={_param_delta_norm:.6g}"
        )

        if saved_best:
            load_model_checkpoint(net, best_checkpoint_path, strict=True)
            if writer is not None:
                writer.close()
            return best_checkpoint_path, train_metrics
        if writer is not None:
            writer.close()
        return None, train_metrics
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


def create_beta_net(iteration=0):
    from config import load_config

    t = load_config().training
    net = ChessNet()
    # CWD-relative like tools/checkpoint_util.checkpoint_path — NOT
    # __file__-relative: since the C2 package split this module lives in
    # beta_chess/, so __file__-relative resolved to beta_chess/model_data/
    # and the fresh iter-0 checkpoint never landed where the pipeline loads
    # it from.
    save_path = os.path.join(
        "model_data",
        f"current_net_b{t.num_residual_blocks}c{t.conv_channels}_iter{iteration}.pth.tar",
    )
    save_model_checkpoint(net, save_path)
    print(
        f"Initial network created with {t.num_residual_blocks} residual blocks, "
        f"{t.conv_channels} channels, WDL value head"
    )
    return net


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


def _ema_smooth(data, alpha=0.9):
    smoothed = []
    if not data:
        return smoothed
    s = data[0]
    for x in data:
        s = alpha * s + (1.0 - alpha) * x
        smoothed.append(s)
    return smoothed


def _sample_activations(net, state, iteration, epoch, step, writer):
    """Sample per-layer activation stats on the last training batch and log them.

    Writes runs/iter_N/activations.jsonl plus TensorBoard dead% / participation
    ratio scalars. Non-fatal: any failure is logged and skipped.
    """
    from beta_chess import diagnostics as _diag

    if state is None:
        return
    act_log = f"runs/iter_{iteration}/activations.jsonl"
    try:
        stats = _diag.sample_layer_stats(net, state, DEVICE)
        _diag.write_activation_jsonl(act_log, iteration, epoch, step, stats)
        if writer is not None:
            for name, st in stats.items():
                writer.add_scalar(f"Act/dead_pct/{name}", st["dead_pct"], step)
                writer.add_scalar(f"Act/participation/{name}", st["participation_ratio"], step)
    except Exception as exc:
        print(f"[DIAG] activation sampling failed at epoch {epoch}: {exc}")


# --- inlined from diagnostics.py ---
def _log_memory(label):
    try:
        import psutil

        process = psutil.Process(os.getpid())
        rss_mb = process.memory_info().rss / (1024 * 1024)
        parts = [f"[MEM] {label}: RSS={rss_mb:.1f}MB"]
        if torch.cuda.is_available():
            alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            parts.append(f" GPU_alloc={alloc_mb:.1f}MB GPU_peak={peak_mb:.1f}MB")
        print("".join(parts))
    except ImportError:
        return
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
        from config import load_config

        wd = load_config().watchdog
        _enabled = wd.enabled
        _gpu_temp = wd.gpu_max_temp_c
        _ram_mb = wd.ram_max_mb
        _cpu_pct = wd.cpu_max_usage_pct
        _checks = wd.consecutive_checks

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


def _safe_num_workers(dataset_size_bytes, max_workers=4, safety=0.55, overhead_factor=1.3):
    """Determine safe num_workers for DataLoader based on available RAM.

    Each spawn worker duplicates the dataset (Windows spawn semantics), so
    workers are only allowed while ``dataset + n * overhead < safety * avail``.
    """
    try:
        import psutil

        avail = psutil.virtual_memory().available
    except ImportError:
        print("[DataLoader] psutil not available; defaulting to num_workers=0")
        return 0

    overhead_per_worker = int(dataset_size_bytes * overhead_factor)
    for nw in range(max_workers, -1, -1):
        total_est = dataset_size_bytes + nw * overhead_per_worker
        if total_est < safety * avail:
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
