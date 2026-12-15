"""BetaChess trainer — training loop, device management, diagnostics helpers.

Config comes from config.load_config(); no module-level config globals.
"""

#!/usr/bin/env python

import gc
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import BatchSampler, DataLoader, Subset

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
    load_resume_sidecar,
    save_model_checkpoint,
    save_resume_sidecar,
)
from beta_chess.curriculum import get_curriculum_fraction_limits
from beta_chess.data_loader import (
    SOURCE_CODES,
    BlockShuffleSampler,
    BoardData,
    ColumnarData,
    MixedSourceBatchSampler,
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
from beta_chess.human_run_config import get_human_run
from beta_chess.human_shards import open_pool_dataset
from beta_chess.loss import (
    ChessLoss,
    get_q_loss_weight,
    legal_masked_kl,
    legal_masked_policy_ce,
    wdl_to_q,
)
from beta_chess.memory_guard import check_available
from beta_chess.metrics import legal_count
from beta_chess.model import ChessNet

INPUT_CHANNELS = encoding.INPUT_CHANNELS
MOVE_REPRESENTATION_SIZE = encoding.MOVE_REPRESENTATION_SIZE


def _snapshot_rng_state():
    """Snapshot torch/cuda/numpy/python RNG for crash-resume reproducibility."""
    state = {"torch": torch.get_rng_state(), "random": random.getstate()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    state["numpy"] = np.random.get_state()
    return state


def _gpu_snapshot() -> str:
    """One-line nvidia-smi util/clock sample; never raises, never aborts a run."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        text = (proc.stdout or "").strip().replace("\n", " | ")
        return text if text else f"rc={proc.returncode} stderr={(proc.stderr or '').strip()[:120]}"
    except Exception as exc:  # noqa: BLE001 - telemetry must never stop training
        return f"unavailable: {type(exc).__name__}: {exc}"


def _read_rss_bytes():
    """Return (VmRSS, RssAnon, RssFile) in bytes from /proc/self/status (0 on miss)."""
    out = {"VmRSS": 0, "RssAnon": 0, "RssFile": 0}
    try:
        with open("/proc/self/status", errors="replace") as f:
            for line in f:
                for key in out:
                    if line.startswith(key + ":"):
                        out[key] = int(line.split()[1]) * 1024
                        break
    except OSError:
        pass
    return out["VmRSS"], out["RssAnon"], out["RssFile"]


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


def summarize_grad_norms(norms):
    """D4: finite-only mean/max plus a separate non-finite count."""
    values = [float(g) for g in norms]
    finite = [g for g in values if math.isfinite(g)]
    return {
        "mean": float(np.mean(finite)) if finite else None,
        "max": float(np.max(finite)) if finite else None,
        "nonfinite": len(values) - len(finite),
    }


class ProbeTracker:
    """D3 log-only probe abort rule: 2 consecutive rises above step-0 CE."""

    def __init__(self, baseline_ce, abort_after_step=5_000, consecutive=2):
        self.baseline_ce = None if baseline_ce is None else float(baseline_ce)
        self.abort_after_step = int(abort_after_step)
        self.consecutive = int(consecutive)
        self.streak = 0

    def observe(self, step, ce):
        if self.baseline_ce is None or not math.isfinite(float(ce)):
            self.streak = 0
            return False
        if int(step) <= self.abort_after_step:
            self.streak = 0
            return False
        if float(ce) > self.baseline_ce:
            self.streak += 1
        else:
            self.streak = 0
        return self.streak >= self.consecutive


def build_probe_indices(shard_dir, rows=20_000, seed=235):
    """D3: seeded decision rows (legal_count > 1) from a validation shard."""
    path = Path(shard_dir)
    with open(path / "_COMPLETE.json", encoding="utf-8") as fh:
        import json

        complete = json.load(fh)
    total = int(complete.get("rows", 0))
    ptr = np.load(path / "legal_row_ptr.npy", mmap_mode="r")
    decision = np.flatnonzero(np.diff(ptr[: total + 1]) > 1)
    take = min(int(rows), int(decision.size))
    picked = np.random.default_rng(int(seed)).choice(decision, size=take, replace=False)
    return np.sort(picked).tolist()


def evaluate_policy_probe(net, loader, device):
    """Legal-masked CE over the fixed D3 probe rows. Log-only, no gradients."""
    was_training = net.training
    net.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for data in loader:
            state = data[0].to(device).float()
            policy_indices = data[1].to(device)
            policy_probs = data[2].to(device).float()
            policy_row_ptr = data[3].to(device)
            legal_indices = data[12].to(device)
            legal_row_ptr = data[13].to(device)
            policy_pred, _, _ = net(state)
            ce = legal_masked_policy_ce(
                (policy_indices, policy_probs, policy_row_ptr),
                policy_pred,
                legal_indices,
                legal_row_ptr,
            )
            total += float(ce.sum())
            count += int(ce.numel())
    if was_training:
        net.train()
    return total / max(1, count)


def _set_trainable_prefixes(net, prefixes):
    """Freeze all parameters except those whose names start with a prefix."""
    prefixes = tuple(prefixes or ())
    if not prefixes:
        return None
    for name, param in net.named_parameters():
        param.requires_grad = any(name.startswith(p) for p in prefixes)
    _sync_frozen_eval(net)
    trainable = [p for p in net.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in net.parameters())
    print(f"[freeze] prefixes={prefixes} trainable_params={n_train} "
          f"total_params={n_total} ratio={n_train / max(1, n_total):.6f}", flush=True)
    return trainable


def _sync_frozen_eval(net):
    """Keep frozen BatchNorm/dropout modules in eval after every net.train()."""
    for module in net.modules():
        if module is net:
            continue
        if any(p.requires_grad for p in module.parameters(recurse=False)):
            continue
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                               torch.nn.BatchNorm3d, torch.nn.Dropout,
                               torch.nn.Dropout2d)):
            module.eval()


def train(net, dataset, iteration=0, cfg=None):
    if cfg is None:
        from config import load_config

        cfg = load_config()

    t = cfg.training
    d = cfg.data
    dg = cfg.diagnostics
    g = cfg.general
    rt = cfg.runtime
    hr = get_human_run(cfg)
    _lazy_pool = bool(getattr(dataset, "is_lazy_human_pool", False))
    _legal_masked = bool(hr.legal_masked_policy)
    _legal_mass_lambda = float(getattr(hr, "legal_mass_lambda", 0.0) or 0.0)
    # VALUE_V4W S3: frozen policy KL anchor on oracle rows only.
    _kl_teacher = None
    _kl_weight = float(getattr(hr, "policy_kl_weight", 0.0) or 0.0)
    _kl_path = getattr(hr, "policy_kl_teacher", None)
    if _kl_path and _kl_weight > 0.0:
        _kl_teacher = ChessNet()
        if not load_model_checkpoint(_kl_teacher, str(_kl_path), strict=True):
            raise RuntimeError(f"cannot load KL teacher {_kl_path}")
        _kl_teacher.to(DEVICE).eval()
        for _kl_param in _kl_teacher.parameters():
            _kl_param.requires_grad_(False)
        print(f"[KL] teacher={_kl_path} weight={_kl_weight}", flush=True)
    _manifest_identity = os.environ.get("BETACHESS_SOURCE_INPUT_MANIFEST_HASH")

    # Resolve CLI-overridable values: runtime overrides win over settings.json.
    profile_resources = rt.profile_resources if rt.profile_resources is not None else g.profile_resources
    augment_symmetry = rt.augment_symmetry if rt.augment_symmetry is not None else d.augment_symmetry
    force_num_workers = rt.force_num_workers if rt.force_num_workers is not None else t._force_num_workers
    batch_quotas = d._phase_batch_quotas if d._phase_batch_quotas else d.source_batch_quotas
    ckpt_prefix = getattr(hr, "checkpoint_prefix", "") or f"current_net_b{t.num_residual_blocks}c{t.conv_channels}"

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
    if _lazy_pool:
        # D6 lazy pool: already the selected shard set; no cap/filter/dedup.
        cd = dataset
        max_train = len(dataset)
    elif isinstance(dataset, ColumnarData):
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
    if _lazy_pool:
        _selfplay_stats = {}
        _source_histogram = dict(dataset.source_histogram())
    else:
        _selfplay_stats = policy_target_stats(cd)
        codes, counts = np.unique(cd.sources, return_counts=True)
        _source_histogram = {int(c): int(n) for c, n in zip(codes, counts, strict=False)}
    _fresh_slice_rows = len(cd)  # current-generation slice, BEFORE replay mixing

    # Human-run source allowlist: drop rows whose source is not allowed before
    # any shuffle/split. Off by default (empty allowlist = keep everything).
    if not _lazy_pool and getattr(hr, "source_allowlist", None):
        _allowed = {SOURCE_CODES.get(s, -1) for s in hr.source_allowlist}
        _keep = np.isin(cd.sources, list(_allowed))
        if not bool(_keep.all()):
            cd = _slice_columnar(cd, np.flatnonzero(_keep))

    # Forbidden-source tripwire: fail closed if a disallowed source is present.
    if getattr(hr, "forbidden_sources", None):
        _source_codes = _source_histogram.keys() if _lazy_pool else np.unique(cd.sources)
        if getattr(hr, "tripwire_forbidden_source", False):
            from beta_chess.source_policy import assert_no_forbidden_sources

            assert_no_forbidden_sources(_source_codes, hr.forbidden_sources)

    _replay_provenance_summary = None

    _t0 = time.time()
    ablation_pool = getattr(rt, "ablation_pool", None) or "mixture" if getattr(rt, "ablation_pool", None) is not None else None
    if _lazy_pool or ablation_pool is not None:
        # Lazy human pool is already the final static pool (D6). Offline
        # ablation also pre-built its exact pool; neither may mix replay.
        previous_games, external_cd, lichess_exhausted = None, None, False
        if _lazy_pool:
            print("[Pool] lazy shard pool: replay/external mixing skipped")
        else:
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

    if _lazy_pool:
        print(f"combined training data: {len(cd)} lazy rows")
    else:
        describe_columnar(cd, "combined training data")

    # Deduplicate by exact state bytes, vectorized (np.unique over a uint8
    # view) — replaces the per-row tobytes() hashing loop (~26 s at 165k).
    total_rows_before_dedup = len(cd)
    deduped_cd = cd if (_lazy_pool or getattr(hr, "skip_dedup", False)) else dedup_columnar(cd)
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

    est_bytes = 0 if _lazy_pool else _estimate_columnar_memory(cd)
    if _lazy_pool:
        print(f"[Data] Lazy memmap pool: {len(cd)} rows in {len(cd.shard_dirs)} shard dirs (no RAM copy)")
    else:
        print(f"[Data] Estimated dataset memory: {est_bytes / 1024**2:.0f}MB ({len(cd)} rows)")
    # Shuffle is deferred to the DataLoader's seeded RandomSampler (index
    # permutation only, no data copy). A full-array numpy permutation here
    # would double the in-memory footprint (the human corpus is ~16GB), so
    # the deterministic shuffle seed is applied at loader construction below.

    net.to(DEVICE)
    net.train()
    _rng_seed = int(getattr(hr, "rng_seed", -1) or -1)
    if _rng_seed >= 0:
        # Segmented runs: replay the same dropout/noise stream for a restarted
        # segment. Data order is seeded separately (shuffle_seed).
        random.seed(_rng_seed)
        np.random.seed(_rng_seed)
        torch.manual_seed(_rng_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_rng_seed)
        print(f"[rng] seeded torch/numpy/random/cuda with {_rng_seed}", flush=True)
    if plan is not None:
        torch.set_num_threads(plan.training_threads)
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    criterion = ChessLoss().to(DEVICE)
    _trainable_params = _set_trainable_prefixes(
        net, getattr(hr, "trainable_prefixes", ()))
    _opt_params = _trainable_params if _trainable_params is not None else list(net.parameters())
    optimizer = optim.AdamW(
        _opt_params,
        lr=t.learning_rate,
        weight_decay=t.weight_decay,
        amsgrad=t.use_amsgrad,
    )
    if hr.constant_lr:
        # Human-only run: constant LR. A positive warmup_steps keeps the short
        # ramp used by full1; zero means no new warmup (full2 continuation).
        if int(hr.warmup_steps) > 0:
            scheduler = optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=hr.warmup_start_factor,
                end_factor=1.0,
                total_iters=max(1, hr.warmup_steps),
            )
        else:
            scheduler = optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda _step: 1.0
            )
    elif t.lr_scheduler == "cosine":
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

    # Full-run continuation: restore optimizer/scaler state from the prior
    # run's D5c sidecar. The scheduler is not restored (constant-LR run).
    _init_sidecar = getattr(hr, "init_optimizer_sidecar", None)
    if _init_sidecar:
        _sidecar_base = str(_init_sidecar).removesuffix(".resume.pt")
        _opt_indices = None
        if _trainable_params is not None:
            _trainable_ids = {id(p) for p in _trainable_params}
            _opt_indices = [i for i, p in enumerate(net.parameters())
                            if id(p) in _trainable_ids]
        _init_state = load_resume_sidecar(
            _sidecar_base, optimizer=optimizer, scaler=scaler, scheduler=None,
            optimizer_param_indices=_opt_indices,
        )
        if _init_state is None:
            raise RuntimeError(f"cannot restore optimizer sidecar {_init_sidecar}")
        for _group in optimizer.param_groups:
            _group["lr"] = t.learning_rate
        print(
            f"[init] restored optimizer/scaler from {_init_sidecar} "
            f"optimizer_steps={_init_state.get('optimizer_steps')}",
            flush=True,
        )

    # Training-progress invariant: snapshot the net's flattened parameters at
    # entry so the pipeline can verify the checkpoint ACTUALLY changed after
    # training (the iter20-23 incident: the old gate reverted every trained
    # candidate to the baseline, producing byte-identical checkpoints while
    # training reported success).
    _base_flat = torch.cat([p.detach().reshape(-1) for p in net.parameters()]).to(DEVICE)
    _optimizer_steps = 0
    _batches_consumed = 0
    _speed_gate_t0 = None
    _speed_gate_s0 = None
    _speed_gate_done = False
    _throughput_marked = False
    _grad_norms = []
    _nonfinite_grads = 0
    _grad_skips = 0
    _clip_count = 0
    _amp_skips = 0
    _kl_sum = 0.0
    _kl_count = 0
    _uw_policy_sum = 0.0
    _uw_policy_count = 0
    _ep_policy_masked_sum = 0.0
    _ep_policy_masked_count = 0
    _ep_policy_decision_sum = 0.0
    _ep_policy_decision_count = 0
    # Always-on step timers (T3 observability): host-side approximate, no
    # cuda.synchronize on the normal path; the sync (precise) measurement
    # stays behind profile_resources.
    _step_fwd_ms, _step_data_ms, _step_bwd_ms, _step_gap_ms = [], [], [], []

    if _lazy_pool:
        # D2: every row trains, validation is disabled.
        train_set = dataset
        val_set = None
        print(f"train source counts: {dict(_source_histogram)}")
        print("validation: disabled (D2 train_fraction=1.0)")
    else:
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
    _unique_rows_after_dedup = len(cd)
    # The combined arrays are only needed for the split above; dropping the
    # reference frees plain numpy buffers (the legacy path needed an explicit
    # early-free here because per-row Python objects were slow to tear down —
    # the columnar path has none).
    del cd
    if force_num_workers is not None:
        nw = force_num_workers
        print(f"[DataLoader] Forced num_workers={nw} (CLI override)")
    elif _lazy_pool:
        nw = int(hr.num_workers)
        print(f"[DataLoader] Lazy pool num_workers={nw} (human_run override)")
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
    def _safe_create_loader(dataset_obj, shuffle, batch_size, nw, pin_memory, generator=None):
        persistent = nw > 0
        try:
            loader = DataLoader(
                dataset_obj,
                batch_size=batch_size,
                shuffle=shuffle,
                generator=generator,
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
                    generator=generator,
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

    _train_sampler = None
    if _lazy_pool:
        # Block-shuffled pass: 512-row chunks, 512-chunk shuffle buffer.
        # Seed = shuffle_seed + pass. Deviation from D6 exact-uniform order;
        # coverage is still each row exactly once per pass.
        # Segmented runs pass a fixed per-segment chunk list so the shuffle
        # buffer never crosses a segment boundary.
        _segment_spans = tuple(getattr(hr, "segment_chunk_spans", ()) or ())
        if _segment_spans:
            _chunk_spans = [tuple(int(v) for v in span) for span in _segment_spans]
            print(
                f"[segment] chunks={len(_chunk_spans)} seed={int(hr.shuffle_seed)} "
                f"global_step_offset={int(getattr(hr, 'global_step_offset', 0))}",
                flush=True,
            )
        else:
            _chunk_spans = train_set.chunk_spans(512)
        _n_top = getattr(train_set, "n_top", None)
        if _n_top is not None and 0 < int(_n_top) < len(train_set):
            # Mixed batches: every batch carries the proportional top (oracle)
            # share instead of chunk-pure 0/256 batches.
            _train_sampler = MixedSourceBatchSampler(
                _chunk_spans,
                n_top=int(_n_top),
                batch_size=int(batch_size),
                base_seed=int(hr.shuffle_seed),
                buffer_chunks=512,
            )
            _batch_sampler = _train_sampler
            print(
                f"[DataLoader] mixed batches: top={_train_sampler.top_rows} "
                f"replay={_train_sampler.replay_rows} "
                f"batch={batch_size} batches={len(_train_sampler)}",
                flush=True,
            )
        else:
            _train_sampler = BlockShuffleSampler(
                _chunk_spans,
                base_seed=int(hr.shuffle_seed),
                buffer_chunks=512,
            )
            _batch_sampler = BatchSampler(_train_sampler, batch_size, drop_last=True)
        train_loader = DataLoader(
            train_set,
            batch_sampler=_batch_sampler,
            num_workers=nw,
            pin_memory=pin_memory,
            prefetch_factor=4 if nw > 0 else None,
            persistent_workers=nw > 0,
            collate_fn=collate_sparse_batch,
        )
        val_loader = None
        print(
            f"[DataLoader] lazy pool: {len(train_set)} rows, batch={batch_size}, "
            f"drop_last=True, batches/pass={len(_batch_sampler)}"
        )
    elif d.per_batch_source_quotas and batch_quotas:
        train_sources = set(train_set.sources)
        quota_sources_available = train_sources & set(batch_quotas.keys())
        if not quota_sources_available:
            train_loader, _ = _safe_create_loader(train_set, False, batch_size, nw, pin_memory)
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
        _train_gen = torch.Generator().manual_seed(int(hr.shuffle_seed))
        train_loader, _ = _safe_create_loader(train_set, True, batch_size, nw, pin_memory, generator=_train_gen)

    if _lazy_pool:
        pass  # D2: no validation loader
    else:
        val_loader, _ = _safe_create_loader(val_set, False, batch_size, nw, pin_memory)

    _probe_loader = None
    _probe_tracker = None
    if _lazy_pool and getattr(hr, "probe_shard_dir", None):
        _probe_set = open_pool_dataset([hr.probe_shard_dir])
        _probe_indices = build_probe_indices(hr.probe_shard_dir, hr.probe_rows, hr.probe_seed)
        _probe_loader = DataLoader(
            Subset(_probe_set, _probe_indices),
            batch_size=int(hr.probe_batch_size),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_sparse_batch,
        )
        _probe_baseline = evaluate_policy_probe(net, _probe_loader, DEVICE)
        _probe_tracker = ProbeTracker(
            _probe_baseline,
            abort_after_step=hr.probe_abort_after_step,
            consecutive=hr.probe_abort_consecutive,
        )
        print(
            f"[probe] rows={len(_probe_indices)} baseline_ce={_probe_baseline:.6f} "
            f"every={hr.probe_every_steps} (log-only)"
        )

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
        _resumed_global_step = 0
        _resumed_batches_consumed = 0
        _resumed_optimizer_steps = 0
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
            _resumed_global_step = resume_state.get("global_step", 0) or 0
            _resumed_batches_consumed = resume_state.get("batches_consumed", 0) or 0
            _resumed_optimizer_steps = resume_state.get("optimizer_steps", 0) or 0

        print(f"Process ID: {os.getpid()} Training...")

        q_loss_weight = get_q_loss_weight(iteration)
        print(f"Q-loss weight for iteration {iteration}: {q_loss_weight}")

        if profile_resources:
            _log_memory("Train start")
            gc.collect()

        _log_memory_light("Training loop start")

        writer = SummaryWriter(f"runs/iter_{iteration}") if SummaryWriter is not None else None
        _global_step = _resumed_global_step
        _optimizer_steps = _resumed_optimizer_steps
        _batches_consumed = _resumed_batches_consumed

        _train_loop_t0 = time.perf_counter()
        # Log-only throughput telemetry (Step D): optimizer-step intervals.
        # Baseline = median of the first 1,000 intervals; warn below 60% of
        # that rate, at most once per 1,000 steps. Never aborts.
        _opt_step_dts = []
        _last_opt_step_t = None
        _baseline_steps_s = None
        _next_throughput_warn = 0

        _val_curve = []  # (train_loss, val_loss) at val-check epochs, for overfit detection
        state = None  # last training batch, reused by the activation sampler
        _epochs = int(hr.passes) if _lazy_pool else int(t.num_epochs)
        if _lazy_pool and resume_state is not None:
            # BlockShuffleSampler is deterministic for a given pass index.
            # Restore the pass being executed and skip already-consumed
            # batches, so a restart continues the same pass order instead of
            # reshuffling (full2 coverage rule).
            _saved_pass = resume_state.get("sampler_position")
            start_epoch = 0 if _saved_pass is None else max(0, int(_saved_pass))
            if _train_sampler is not None:
                _train_sampler._pass_index = start_epoch
            print(
                f"[Crash] lazy pool: continuing block-shuffle pass {start_epoch} "
                f"after {_resumed_batches_consumed} batches",
                flush=True,
            )
        _hit_max_steps = False
        _milestones = {int(s) for s in (getattr(hr, "milestone_steps", ()) or ())}

        def _sampler_pass_position():
            # BlockShuffleSampler._pass_index is the next pass to run; the
            # pass being executed is one less.
            return max(0, int(getattr(_train_sampler, "_pass_index", 1)) - 1)

        for epoch in range(start_epoch, _epochs):
            net.train()
            _sync_frozen_eval(net)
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
            _ep_policy_masked_sum = 0.0
            _ep_policy_masked_count = 0
            _ep_policy_decision_sum = 0.0
            _ep_policy_decision_count = 0

            _prev_batch_end = None
            _epoch_t0 = time.perf_counter()
            _val_due = (not hr.no_validation) and (
                epoch % 4 == 3 or epoch == _epochs - 1
            )
            # Fast-forward past batches already consumed before a mid-iteration
            # crash (train_loader is shuffle=False now, so order is deterministic).
            _skip_remaining = _resumed_batches_consumed if epoch == start_epoch else 0
            for i, data in enumerate(train_loader, 0):
                if _skip_remaining > 0:
                    _skip_remaining -= 1
                    continue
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
                    legal_indices,
                    legal_row_ptr,
                    game_weights,
                ) = data
                state = state.to(DEVICE, non_blocking=True).float()
                policy_indices = policy_indices.to(DEVICE, non_blocking=True)
                policy_probs = policy_probs.to(DEVICE, non_blocking=True).float()
                policy_row_ptr = policy_row_ptr.to(DEVICE, non_blocking=True)
                legal_indices = legal_indices.to(DEVICE, non_blocking=True)
                legal_row_ptr = legal_row_ptr.to(DEVICE, non_blocking=True)
                z_value = z_value.to(DEVICE, non_blocking=True).float()
                q_value = q_value.to(DEVICE, non_blocking=True).float()
                value = (1.0 - q_loss_weight) * z_value + q_loss_weight * q_value
                policy_weight = policy_weight.to(DEVICE, non_blocking=True).float()
                value_weight = value_weight.to(DEVICE, non_blocking=True).float()
                # Global per-row policy scale (VALUE_V4W S1c). Oracle rows carry
                # policy_weight 0 in the shard, so 0.25 * 0 == 0: masked.
                if getattr(hr, "policy_weight_scale", 1.0) != 1.0:
                    policy_weight = policy_weight * float(hr.policy_weight_scale)
                if hr.per_game_value_weighting:
                    game_weights = game_weights.to(DEVICE, non_blocking=True).float()
                    gw_mean = game_weights.mean()
                    if not torch.isfinite(gw_mean) or float(gw_mean) <= 0.0:
                        raise RuntimeError(
                            f"invalid per-game weight mean {float(gw_mean):.6g}"
                        )
                    value_weight = value_weight * (game_weights / gw_mean)
                if hr.value_weight_scale != 1.0:
                    value_weight = value_weight * float(hr.value_weight_scale)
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
                            legal_indices=legal_indices,
                            legal_row_ptr=legal_row_ptr,
                            legal_masked=_legal_masked,
                            legal_mass_lambda=_legal_mass_lambda,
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
                            legal_indices=legal_indices,
                            legal_row_ptr=legal_row_ptr,
                            legal_masked=_legal_masked,
                            legal_mass_lambda=_legal_mass_lambda,
                        )
                        _per_example = None
                t2 = time.perf_counter()

                _kl_value = None
                if _kl_teacher is not None:
                    _oracle_rows = sources_batch.to(torch.long) == 9
                    if bool(_oracle_rows.any()):
                        with torch.no_grad():
                            _teacher_policy, _, _ = _kl_teacher(state[_oracle_rows])
                        _teacher_full = torch.zeros_like(policy_pred)
                        _teacher_full[_oracle_rows] = _teacher_policy
                        _kl_rows = legal_masked_kl(
                            policy_pred.float(),
                            _teacher_full.float(),
                            legal_indices,
                            legal_row_ptr,
                            row_mask=_oracle_rows,
                        )
                        _kl_term = _kl_weight * _kl_rows[_oracle_rows].mean()
                        loss = loss + _kl_term
                        _kl_value = float(_kl_term.detach())
                        _kl_sum += _kl_value
                        _kl_count += 1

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

                if hr.tripwire_nonfinite and not bool(torch.isfinite(loss).all().item()):
                    raise RuntimeError(
                        f"non-finite loss at step {_optimizer_steps}: {float(loss.item())}"
                    )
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
                    # AMP fp16 overflow makes the unscaled grad norm
                    # non-finite long before the weights diverge; GradScaler
                    # is designed to skip those steps and lower the scale.
                    # Treat a non-finite norm as recoverable and fail only on
                    # a run of them.
                    if not bool(torch.isfinite(grad_total).item()):
                        _nonfinite_grads += 1
                        _grad_skips += 1
                        print(
                            f"[human] non-finite grad norm at step {_optimizer_steps} "
                            f"(consecutive {_nonfinite_grads}, total {_grad_skips}); "
                            f"GradScaler will skip"
                        )
                    else:
                        _nonfinite_grads = 0
                        if float(grad_total) >= float(t.grad_clip_norm) * 0.999:
                            _clip_count += 1
                        _gn_threshold = hr.tripwire_grad_norm_threshold
                        if (
                            _gn_threshold is None
                            and len(_grad_norms) >= hr.grad_norm_threshold_min_samples
                        ):
                            _finite_norms = [
                                g
                                for g in _grad_norms[-hr.grad_norm_threshold_window:]
                                if math.isfinite(g)
                            ]
                            if _finite_norms:
                                _gn_median = float(np.median(_finite_norms))
                                _gn_threshold = hr.grad_norm_threshold_factor * max(
                                    _gn_median, 1e-6
                                )
                        if _gn_threshold is not None and float(grad_total) > _gn_threshold:
                            raise RuntimeError(
                                f"grad norm {float(grad_total):.4f} exceeds threshold "
                                f"{_gn_threshold:.4f}"
                            )
                    scaler.step(optimizer)
                    _scale_before = float(scaler.get_scale())
                    scaler.update()
                    if float(scaler.get_scale()) < _scale_before:
                        _amp_skips += 1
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
                    if _optimizer_steps % 1000 == 0:
                        print(
                            f"[grad-skip] steps={_optimizer_steps} "
                            f"skipped={_grad_skips}",
                            flush=True,
                        )

                    # Log-only 1,000-step throughput mark (full5 ETA). Writes
                    # ``hr.throughput_out`` once; never affects the schedule.
                    _tp_mark = int(getattr(hr, "throughput_mark_step", 0) or 0)
                    if _tp_mark and not _throughput_marked and _optimizer_steps >= _tp_mark:
                        _throughput_marked = True
                        _tp_path = str(getattr(hr, "throughput_out", "") or "")
                        if _tp_path:
                            _tp_wall = time.perf_counter() - _train_loop_t0
                            _tp_rate = _optimizer_steps / max(1e-9, _tp_wall)
                            os.makedirs(os.path.dirname(_tp_path) or ".", exist_ok=True)
                            with open(_tp_path + ".tmp", "w", encoding="utf-8") as fh:
                                json.dump({
                                    "optimizer_steps": int(_optimizer_steps),
                                    "global_step": int(
                                        getattr(hr, "global_step_offset", 0) or 0
                                    ) + int(_optimizer_steps),
                                    "wall_s": round(_tp_wall, 3),
                                    "steps_s": round(_tp_rate, 3),
                                }, fh)
                            os.replace(_tp_path + ".tmp", _tp_path)
                            print(
                                f"[throughput] steps={_optimizer_steps} "
                                f"wall={_tp_wall:.1f}s steps_s={_tp_rate:.3f}",
                                flush=True,
                            )

                    # Optional throughput floor (full2: abort if the 6k-10k
                    # window runs below 8 optimizer steps/s).
                    _min_rate = float(getattr(hr, "min_steps_per_s", 0.0) or 0.0)
                    if _min_rate > 0:
                        _win_a = int(getattr(hr, "min_steps_per_s_start", 6_000))
                        _win_b = int(getattr(hr, "min_steps_per_s_end", 10_000))
                        if (
                            _speed_gate_t0 is None
                            and not _speed_gate_done
                            and _optimizer_steps >= _win_a
                        ):
                            if _optimizer_steps >= _win_b:
                                # Resumed past the measured window; the gate
                                # already ran for this run.
                                _speed_gate_done = True
                            else:
                                _speed_gate_t0 = time.perf_counter()
                                _speed_gate_s0 = _optimizer_steps
                        elif _speed_gate_t0 is not None and _optimizer_steps >= _win_b:
                            _rate = (_optimizer_steps - _speed_gate_s0) / max(
                                1e-9, time.perf_counter() - _speed_gate_t0
                            )
                            _speed_gate_done = True
                            print(
                                f"[speed-gate] steps {_speed_gate_s0}-{_optimizer_steps} "
                                f"rate={_rate:.2f}/s floor={_min_rate:.2f}/s",
                                flush=True,
                            )
                            if _rate < _min_rate:
                                raise RuntimeError(
                                    f"throughput {_rate:.2f} steps/s below floor "
                                    f"{_min_rate:.2f} over "
                                    f"{_speed_gate_s0}-{_optimizer_steps}"
                                )
                            _speed_gate_t0 = None
                    _now_opt = time.perf_counter()
                    if _last_opt_step_t is not None:
                        _opt_step_dts.append(_now_opt - _last_opt_step_t)
                    _last_opt_step_t = _now_opt
                    if _baseline_steps_s is None and len(_opt_step_dts) >= 1_000:
                        _first_1000 = _opt_step_dts[:1_000]
                        _baseline_steps_s = 1_000.0 / max(1e-9, float(np.median(_first_1000)))
                    if (
                        _baseline_steps_s is not None
                        and _optimizer_steps % 100 == 0
                        and _optimizer_steps >= _next_throughput_warn
                    ):
                        _recent = _opt_step_dts[-100:]
                        _rolling_steps_s = len(_recent) / max(1e-9, float(sum(_recent)))
                        if _rolling_steps_s < 0.60 * _baseline_steps_s:
                            print(
                                f"[throughput] step={_optimizer_steps} "
                                f"rolling_steps_s={_rolling_steps_s:.3f} "
                                f"baseline_steps_s={_baseline_steps_s:.3f} "
                                f"ratio={_rolling_steps_s / _baseline_steps_s:.3f} "
                                f"(log-only, no abort)",
                                flush=True,
                            )
                            _next_throughput_warn = _optimizer_steps + 1_000
                    if _optimizer_steps % 5_000 == 0:
                        print(f"[gpu] step={_optimizer_steps} {_gpu_snapshot()}", flush=True)
                    if hr.constant_lr:
                        scheduler.step()
                    # Full5-lite option B: linear decay as a function of the
                    # GLOBAL optimizer step (segment offset + local step). The
                    # constant-LR scheduler keeps base_lr at 1.0; the override
                    # writes the effective LR into every optimizer group.
                    _decay_end = int(getattr(hr, "lr_decay_end_step", 0) or 0)
                    if hr.constant_lr and _decay_end > 0:
                        _decay_start = int(getattr(hr, "lr_decay_start_step", 0) or 0)
                        _decay_min = float(getattr(hr, "lr_decay_min_factor", 0.1))
                        _global_opt = (
                            int(getattr(hr, "global_step_offset", 0) or 0)
                            + int(_optimizer_steps)
                        )
                        if _global_opt <= _decay_start:
                            _lr_factor = 1.0
                        elif _global_opt >= _decay_end:
                            _lr_factor = _decay_min
                        else:
                            _lr_factor = 1.0 - (1.0 - _decay_min) * (
                                (_global_opt - _decay_start)
                                / float(max(1, _decay_end - _decay_start))
                            )
                        for _group in optimizer.param_groups:
                            _group["lr"] = float(t.learning_rate) * _lr_factor
                    if (
                        hr.telemetry_every_n_steps
                        and _optimizer_steps % hr.telemetry_every_n_steps == 0
                    ):
                        check_available(hr.watchdog_mem_floor_gb)
                        _lr = float(optimizer.param_groups[0]["lr"])
                        _rss, _rss_anon, _rss_file = _read_rss_bytes()
                        _clip_frac = (
                            float(_clip_count) / max(1, _optimizer_steps)
                        )
                        print(
                            f"[human] step={_optimizer_steps} "
                            f"loss={float(loss.item()):.4f} "
                            f"policy={float(policy_loss.item()):.4f} "
                            f"value={float(value_loss.item()):.4f} "
                            f"lr={float(_lr):.2e} grad_norm={float(grad_total):.3f} "
                            f"kl={_kl_value if _kl_value is not None else 'na'} "
                            f"clip_frac={_clip_frac:.4f} amp_skips={_amp_skips} "
                            f"scale={float(scaler.get_scale()):.1f} "
                            f"rss={_rss/1e9:.2f}G anon={_rss_anon/1e9:.2f}G "
                            f"file={_rss_file/1e9:.2f}G"
                        )
                    if (
                        hr.checkpoint_every_n_steps
                        and _optimizer_steps % hr.checkpoint_every_n_steps == 0
                    ):
                        _save_crash_checkpoint(
                            net, optimizer, scheduler, epoch + 1, best_val_loss,
                            counter, ema_val, train_losses, val_losses, saved_best,
                            scaler, iteration,
                            train_policy_losses, train_value_losses,
                            train_moves_left_losses, val_policy_losses,
                            val_value_losses, val_moves_left_losses,
                            global_step=_global_step,
                            rng_state=_snapshot_rng_state(),
                            sampler_position=_sampler_pass_position(),
                            manifest_identity=_manifest_identity,
                            batches_consumed=_batches_consumed,
                            optimizer_steps=_optimizer_steps,
                        )
                    if _optimizer_steps in _milestones:
                        _ms_path = f"model_data/{ckpt_prefix}_step{_optimizer_steps:06d}.pth.tar"
                        save_model_checkpoint(net, _ms_path)
                        print(f"[milestone] step={_optimizer_steps} ckpt={_ms_path}", flush=True)
                if _probe_loader is not None and _optimizer_steps % hr.probe_every_steps == 0:
                    _probe_ce = evaluate_policy_probe(net, _probe_loader, DEVICE)
                    print(
                        f"[probe] step={_optimizer_steps} ce={_probe_ce:.6f} "
                        f"baseline={_probe_tracker.baseline_ce:.6f} (log-only)"
                    )
                    if _probe_tracker.observe(_optimizer_steps, _probe_ce):
                        raise RuntimeError(
                            f"probe CE {_probe_ce:.6f} > baseline "
                            f"{_probe_tracker.baseline_ce:.6f} at "
                            f"{_probe_tracker.streak} consecutive probes after step "
                            f"{hr.probe_abort_after_step}"
                        )
                if hr.max_steps and _optimizer_steps >= int(hr.max_steps):
                    _hit_max_steps = True
                _batches_consumed += 1
                t3 = time.perf_counter()
                total_train_loss += loss.item()
                total_train_policy_loss += policy_loss.item()
                total_train_value_loss += value_loss.item()
                total_train_moves_left_loss += moves_left_loss.item()
                _uw_ce = float(
                    (-policy_pred.detach().reshape(-1)[policy_indices] * policy_probs).sum()
                )
                _uw_policy_sum += _uw_ce
                _uw_policy_count += int(policy_row_ptr.numel() - 1)
                if legal_row_ptr.numel() > 1:
                    _lm_ce = legal_masked_policy_ce(
                        (policy_indices, policy_probs, policy_row_ptr),
                        policy_pred.detach(),
                        legal_indices,
                        legal_row_ptr,
                    )
                    _lc = legal_count(legal_row_ptr)
                    _dec = _lc > 1
                    _ep_policy_masked_sum += float(_lm_ce.sum())
                    _ep_policy_masked_count += int(_lm_ce.numel())
                    _ep_policy_decision_sum += float(_lm_ce[_dec].sum())
                    _ep_policy_decision_count += int(_dec.sum())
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

                if _hit_max_steps:
                    break

            if _hit_max_steps:
                break

            if _val_due:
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
                            legal_indices,
                            legal_row_ptr,
                            _game_weights,
                        ) = data
                        state = state.to(DEVICE, non_blocking=True).float()
                        policy_indices = policy_indices.to(DEVICE, non_blocking=True)
                        policy_probs = policy_probs.to(DEVICE, non_blocking=True).float()
                        policy_row_ptr = policy_row_ptr.to(DEVICE, non_blocking=True)
                        legal_indices = legal_indices.to(DEVICE, non_blocking=True)
                        legal_row_ptr = legal_row_ptr.to(DEVICE, non_blocking=True)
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
                            legal_indices=legal_indices,
                            legal_row_ptr=legal_row_ptr,
                            legal_masked=_legal_masked,
                            legal_mass_lambda=_legal_mass_lambda,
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
            if _val_due:
                val_policy_losses.append(avg_val_policy_loss)
                val_value_losses.append(avg_val_value_loss)
                val_moves_left_losses.append(avg_val_moves_left_loss)
            else:
                val_policy_losses.append(float("nan"))
                val_value_losses.append(float("nan"))
                val_moves_left_losses.append(float("nan"))
            _ep_ce_all = _ep_policy_masked_sum / max(1, _ep_policy_masked_count)
            _ep_ce_dec = _ep_policy_decision_sum / max(1, _ep_policy_decision_count)
            print(
                f"Epoch {epoch + 1}: train_loss={avg_train_loss:.6f} "
                f"(policy={avg_train_policy_loss:.6f}, value={avg_train_value_loss:.6f}, "
                f"moves_left={avg_train_moves_left_loss:.6f}) "
                f"policy_ce_all_rows={_ep_ce_all:.6f} "
                f"policy_ce_decision={_ep_ce_dec:.6f}"
                + (
                    f", val_loss={avg_val_loss:.6f} "
                    f"(policy={avg_val_policy_loss:.6f}, value={avg_val_value_loss:.6f}, "
                    f"moves_left={avg_val_moves_left_loss:.6f})"
                    if _val_due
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

            val_did_run = _val_due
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
                    if epoch % 4 == 0 or epoch == _epochs - 1:
                        save_model_checkpoint(net, best_checkpoint_path)
                        save_resume_sidecar(
                            best_checkpoint_path,
                            optimizer,
                            scaler,
                            scheduler,
                            global_step=_global_step,
                            optimizer_steps=_optimizer_steps,
                            sampler_position=_sampler_pass_position(),
                        )
                        saved_best = True
                else:
                    counter += 1
                    print(f"Early stopping counter: {counter} out of {t.patience} (EMA val: {ema_val:.6f})")
                    print(f"Best val loss: {best_val_loss}")

            if not hr.no_validation and counter >= t.patience:
                print("Early stopping")
                break

            if not hr.constant_lr:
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
                    global_step=_global_step,
                    rng_state=_snapshot_rng_state(),
                    sampler_position=_sampler_pass_position(),
                    manifest_identity=_manifest_identity,
                    batches_consumed=_batches_consumed,
                    optimizer_steps=_optimizer_steps,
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
                    global_step=_global_step,
                    rng_state=_snapshot_rng_state(),
                    sampler_position=_sampler_pass_position(),
                    manifest_identity=_manifest_identity,
                    batches_consumed=_batches_consumed,
                    optimizer_steps=_optimizer_steps,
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

        if not getattr(hr, "keep_crash_checkpoint", False):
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
        # Non-finite norms are AMP overflow events, not divergence; exclude
        # them from the summary statistics and count them separately.
        _grad_summary = summarize_grad_norms(_grad_norms)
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
            "grad_norm_mean": (
                round(_grad_summary["mean"], 4) if _grad_summary["mean"] is not None else None
            ),
            "grad_norm_max": (
                round(_grad_summary["max"], 4) if _grad_summary["max"] is not None else None
            ),
            "grad_norm_nonfinite": int(_grad_summary["nonfinite"]),
            "clip_fraction": round(float(_clip_count) / max(1, _optimizer_steps), 6),
            "kl_mean": round(_kl_sum / _kl_count, 6) if _kl_count else None,
            "amp_skips": int(_amp_skips),
            "unweighted_policy_ce_mean": (
                round(_uw_policy_sum / max(1, _uw_policy_count), 6)
            ),
            "epoch_policy_ce_all_rows": (
                round(_ep_policy_masked_sum / max(1, _ep_policy_masked_count), 6)
            ),
            "epoch_policy_ce_decision": (
                round(_ep_policy_decision_sum / max(1, _ep_policy_decision_count), 6)
            ),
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
        _grad_skip_frac = _grad_skips / max(1, _optimizer_steps)
        train_metrics["grad_skips"] = int(_grad_skips)
        train_metrics["grad_skip_frac"] = round(_grad_skip_frac, 6)
        if _grad_skip_frac > 0.05:
            print(
                f"[WARN] grad-skip fraction {_grad_skip_frac:.4f} > 0.05 "
                f"({_grad_skips}/{_optimizer_steps})",
                flush=True,
            )
        print(
            f"[TRAIN-PROGRESS] epochs={len(train_losses)} optimizer_steps={_optimizer_steps} "
            f"batches={_batches_consumed} param_delta_norm={_param_delta_norm:.6g}"
        )

        if saved_best:
            load_model_checkpoint(net, best_checkpoint_path, strict=True)
            if writer is not None:
                writer.close()
            return best_checkpoint_path, train_metrics
        if _lazy_pool and hr.save_last:
            # D2: save last only. Sidecar carries optimizer/GradScaler/
            # scheduler/sampler state; the model file format is unchanged.
            last_checkpoint_path = f"model_data/{ckpt_prefix}_iter{iteration + 1}.pth.tar"
            save_model_checkpoint(net, last_checkpoint_path)
            _sidecar = save_resume_sidecar(
                last_checkpoint_path,
                optimizer,
                scaler,
                scheduler,
                global_step=_global_step,
                optimizer_steps=_optimizer_steps,
                sampler_position=_sampler_pass_position(),
            )
            train_metrics["last_checkpoint_path"] = last_checkpoint_path
            train_metrics["resume_sidecar_path"] = _sidecar
            if writer is not None:
                writer.close()
            return last_checkpoint_path, train_metrics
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
                global_step=_global_step,
                rng_state=_snapshot_rng_state(),
                sampler_position=_sampler_pass_position(),
                manifest_identity=_manifest_identity,
                batches_consumed=_batches_consumed,
                optimizer_steps=_optimizer_steps,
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
                global_step=_global_step,
                rng_state=_snapshot_rng_state(),
                sampler_position=_sampler_pass_position(),
                manifest_identity=_manifest_identity,
                batches_consumed=_batches_consumed,
                optimizer_steps=_optimizer_steps,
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
