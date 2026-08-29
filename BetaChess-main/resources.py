"""
Hardware detection + adaptive resource planning (auto mode).

Detects the local machine once (CPU cores/threads, RAM, GPU/VRAM) and
derives allocations for every parallel/tunable knob in the pipeline:

- MCTS self-play workers and torch threads per worker
- NN inference batch size (VRAM-driven, calibrated)
- Rust transposition-table capacity (RAM-driven)
- Self-play reads ramp + game budget (measured per-step throughput)
- DataLoader workers, training batch size / gradient accumulation
- Dataset RAM caps (train / replay / external rows)

``resource_mode="auto"`` (default): the plan overrides settings.json values
for these knobs; explicit CLI/runtime overrides always win. Setting
``resource_mode="manual"`` in settings.json restores pure settings.json
behavior.

The plan is deterministic from hardware + config (+ optional calibration),
so it is safe to recompute in spawned workers (psutil/torch queries are
cheap). Calibration-dependent knobs (game budget, reads ramp, train batch)
only materialize in the main process where a CalibrationResult is set.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

_plan_cache_key: tuple | None = None


# ---------------------------------------------------------------------------
# Hardware profile
# ---------------------------------------------------------------------------


@dataclass
class HardwareProfile:
    cpu_cores: int
    cpu_threads: int
    ram_total_mb: int
    ram_available_mb: int
    gpu_name: str
    gpu_vram_mb: int
    gpu_free_mb: int
    device: str

    def summary(self) -> str:
        gpu = f"{self.gpu_name} ({self.gpu_vram_mb}MB VRAM)" if self.gpu_vram_mb else "no GPU"
        return (
            f"{self.cpu_cores}C/{self.cpu_threads}T, RAM {self.ram_total_mb}MB "
            f"({self.ram_available_mb}MB avail), {gpu}, device={self.device}"
        )


_HARDWARE: HardwareProfile | None = None


def detect_hardware(device=None) -> HardwareProfile:
    """Detect and cache the local hardware profile.

    ``device`` may be a torch.device / string / None (resolved via torch).
    """
    global _HARDWARE
    if _HARDWARE is not None:
        return _HARDWARE

    import os

    import torch

    if device is None:
        from beta_chess import get_device

        device = get_device()

    device_str = str(device)

    try:
        import psutil

        cpu_threads = psutil.cpu_count(logical=True) or os.cpu_count() or 4
        cpu_cores = psutil.cpu_count(logical=False) or cpu_threads
        vm = psutil.virtual_memory()
        ram_total_mb = int(vm.total / (1024 * 1024))
        ram_available_mb = int(vm.available / (1024 * 1024))
    except ImportError:
        cpu_threads = os.cpu_count() or 4
        cpu_cores = cpu_threads
        ram_total_mb = 0
        ram_available_mb = 0

    gpu_name = ""
    gpu_vram_mb = 0
    gpu_free_mb = 0
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = getattr(props, "name", "") or "CUDA GPU"
            gpu_vram_mb = int(props.total_memory / (1024 * 1024))
            mem = torch.cuda.mem_get_info(0)
            gpu_free_mb = int(mem[0] / (1024 * 1024))
        except Exception:
            gpu_vram_mb = 0

    _HARDWARE = HardwareProfile(
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_available_mb,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        gpu_free_mb=gpu_free_mb,
        device=device_str,
    )
    return _HARDWARE


def set_hardware(hw: HardwareProfile):
    """Override the cached profile (used by tests)."""
    global _HARDWARE
    _HARDWARE = hw


def get_hardware() -> HardwareProfile:
    return detect_hardware()


# ---------------------------------------------------------------------------
# Calibration result (measured per-step overhead, small-model reference)
# ---------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    reads_per_sec: float
    games_per_sec: float
    moves_per_game: float
    reads_per_nn_call: float
    batch_sizes_ms: dict
    bytes_per_sample: float
    model_params: int
    reads_used: int
    games_used: int

    def summary(self) -> str:
        return (
            f"reads/s={self.reads_per_sec:.0f} games/s={self.games_per_sec:.3f} "
            f"moves/game={self.moves_per_game:.1f} reads/NN-call={self.reads_per_nn_call:.2f} "
            f"bytes/sample={self.bytes_per_sample / 1024:.0f}KB params={self.model_params}"
        )


_CALIBRATION: CalibrationResult | None = None


def set_calibration(cal: CalibrationResult | None):
    global _CALIBRATION
    _CALIBRATION = cal


def get_calibration() -> CalibrationResult | None:
    return _CALIBRATION


PREFLIGHT_EXPECTED_TRAIN_POSITIONS = 188_380
# Calibration-derived game budget is noisy (+-6% run-to-run, measured on 16
# games): at time_budget 26 min it lands ~650-730. The floor guards the real
# risk — a fallback to the 40-game micro-regime or a no-calibration plan —
# not calibration noise.
PREFLIGHT_MIN_GAMES = 600


def preflight_checks(resolved: dict, expected_epochs: int = 24) -> list[dict]:
    """Check resolved runtime values against the recipe spec.

    Pure function over a resolved-values dict; the pipeline preflight
    (--preflight-only) prints the table and aborts before a long run when
    the auto-plan falls back to something other than the intended recipe.
    ``expected_epochs`` is the experiment's epoch budget (24 for the
    recipe-restoration spec, 6 for the update-ratio experiment from the
    2026-08-29 diagnosis). Returns [{"key", "ok", "actual", "expected"}...].
    """
    t = PREFLIGHT_EXPECTED_TRAIN_POSITIONS
    checks = [
        ("effective_games_budget", resolved.get("effective_games_budget"),
         lambda v: v is not None and v >= PREFLIGHT_MIN_GAMES, f">= {PREFLIGHT_MIN_GAMES}"),
        ("effective_epochs", resolved.get("effective_epochs"),
         lambda v: v == expected_epochs, f"== {expected_epochs}"),
        ("effective_train_positions", resolved.get("effective_train_positions"),
         lambda v: v is not None and abs(v - t) <= 0.05 * t, f"within +-5% of {t}"),
        ("effective_batch_size", resolved.get("effective_batch_size"),
         lambda v: v == 512, "== 512"),
        ("effective_grad_accum", resolved.get("effective_grad_accum"),
         lambda v: v == 2, "== 2"),
        ("effective_selfplay_reads", resolved.get("effective_selfplay_reads"),
         lambda v: v is not None and v <= 350, "<= 350"),
        ("promotion_mode", resolved.get("promotion_mode"),
         lambda v: v == "shadow", "== shadow"),
        ("benchmark_enabled", resolved.get("benchmark_enabled"),
         lambda v: v is False, "== false"),
    ]
    return [
        {"key": key, "ok": bool(pred(actual)), "actual": actual, "expected": expected}
        for key, actual, pred, expected in checks
    ]


# ---------------------------------------------------------------------------
# Resource plan
# ---------------------------------------------------------------------------


@dataclass
class ResourcePlan:
    num_processes: int
    threads_per_worker: int
    training_threads: int
    inference_batch_size: int
    tt_capacity: int
    num_games_budget: int | None
    reads_max: int | None
    dataloader_max_workers: int
    max_train_positions: int
    max_external_positions: int
    max_replay_positions: int
    train_batch_size: int | None
    gradient_accumulation_steps: int | None
    overrides: list = dataclasses.field(default_factory=list)

    def banner(self) -> str:
        lines = [
            f"  workers={self.num_processes} x {self.threads_per_worker} thread(s)",
            f"  inference_batch_size={self.inference_batch_size}",
            f"  tt_capacity={self.tt_capacity}",
            f"  games_budget={self.num_games_budget}  reads_max={self.reads_max}",
            f"  dataloader_workers={self.dataloader_max_workers}",
            f"  max_train={self.max_train_positions}  max_ext={self.max_external_positions}"
            f"  max_replay={self.max_replay_positions}",
            f"  train_batch={self.train_batch_size}  grad_accum={self.gradient_accumulation_steps}",
        ]
        if self.overrides:
            lines.append("  overrides settings.json: " + ", ".join(self.overrides))
        return "\n".join(lines)


_PLAN: ResourcePlan | None = None


def auto_enabled(cfg=None) -> bool:
    if cfg is None:
        from config import load_config

        cfg = load_config()
    return cfg.general.resource_mode == "auto"


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def plan_resources(hw: HardwareProfile, cfg=None, calib: CalibrationResult | None = None) -> ResourcePlan:
    """Derive the full resource plan for the given hardware profile.

    Pure function of (hw, cfg, calib) — deterministic, no module state
    beyond the config. ``calib=None`` yields static hardware-derived values
    (batch/TT/threads/workers/RAM caps still apply; budget knobs stay None).
    """
    if cfg is None:
        from config import load_config

        cfg = load_config()

    m = cfg.mcts
    g = cfg.general
    t = cfg.training
    on_gpu = hw.device == "cuda" or hw.device.startswith("cuda:")

    # --- CPU parallelism ---------------------------------------------------
    # CUDA workers: inference is ~99% GPU, so 1 torch thread/worker avoids
    # oversubscribing physical cores (previous hardcoded 2 threads/worker).
    # CPU-only workers need intra-op threads for the net forward.
    threads_per_worker = 1 if on_gpu else 2
    num_processes = _clamp(hw.cpu_threads // threads_per_worker, 1, 8)
    training_threads = _clamp(hw.cpu_threads, 1, 8)

    # --- NN inference batch size (VRAM-driven) ------------------------------
    if calib is not None and calib.bytes_per_sample > 0:
        if on_gpu and hw.gpu_free_mb:
            target_bytes = 0.60 * hw.gpu_free_mb * 1024 * 1024
            batch = int(target_bytes / calib.bytes_per_sample)
            batch = _clamp(batch, 32, 512)
        elif hw.ram_available_mb:
            # CPU: per-worker share of RAM, cap 128 to keep batch latency sane
            target_bytes = 0.30 * hw.ram_available_mb * 1024 * 1024 / max(1, num_processes)
            batch = _clamp(int(target_bytes / calib.bytes_per_sample), 16, 128)
        else:
            batch = m.inference_batch_size
    elif on_gpu and hw.gpu_vram_mb:
        # Static heuristic: 128 per 2GB VRAM, 8GB card -> 512
        batch = _clamp(128 * max(1, hw.gpu_vram_mb // 2048), 32, 512)
    else:
        batch = m.inference_batch_size

    # --- Rust TT capacity (RAM-driven, 64B/entry) ---------------------------
    if m.tt_capacity is not None:
        tt = m.tt_capacity
    elif hw.ram_total_mb:
        budget_bytes = 0.15 * hw.ram_total_mb * 1024 * 1024
        tt = _clamp(int(budget_bytes / 64 / max(1, num_processes)), 100_000, 2_000_000)
    else:
        tt = 100_000

    # --- Self-play budget (calibration-driven) ------------------------------
    num_games_budget = None
    reads_max = None
    if calib is not None and calib.reads_per_sec > 0 and calib.moves_per_game > 0:
        minutes = m.time_budget_minutes or 20.0
        ref_reads = max(1, int(m.num_reads_max or m.num_reads or 200))
        # Time per game grows ~linearly with reads; measured rps is a safe
        # lower bound for the high-reads regime (batch efficiency rises with
        # reads, so estimates stay conservative). Both budgets floor at the
        # settings values so auto mode never *reduces* the workload.
        games_budget = int(minutes * 60.0 * calib.reads_per_sec / (calib.moves_per_game * ref_reads))
        num_games_budget = _clamp(games_budget, m.num_games, max(1, m.num_games * 4))
        # Reads ramp ceiling: keep the whole MCTS phase within the budget.
        cap = int(minutes * 60.0 * calib.reads_per_sec / (num_games_budget * calib.moves_per_game))
        reads_max = _clamp(cap, int(m.num_reads_start), int(m.num_reads_max))

    # --- DataLoader / dataset caps (RAM-driven) ------------------------------
    # num_workers=0 for the in-memory tensor dataset: measured 9.2 ms/batch
    # vs 42.7 pre-vectorization, and workers add per-worker dataset pickling
    # (object arrays: GBs, tensors: raw buffers) with no measurable gain.
    # CLI --num-workers overrides for experiments.
    dataloader_max_workers = 0
    bytes_per_position = 80 * 1024
    if hw.ram_total_mb:
        max_train = _clamp(int(hw.ram_total_mb * 1024 * 1024 * 0.45 / bytes_per_position), 5000, 500_000)
    else:
        max_train = 120_000
    max_external = _clamp(int(max_train * 1.25), 50_000, 500_000)
    max_replay = _clamp(int(max_train * 0.25), 10_000, 100_000)

    # --- Training batch (VRAM-driven via calibration) ------------------------
    # Effective batch (physical * accum) is capped at 4x the configured batch
    # so auto-scaling exploits VRAM headroom without silently changing
    # training dynamics by an order of magnitude.
    train_batch = None
    grad_accum = None
    if calib is not None and calib.bytes_per_sample > 0 and on_gpu and hw.gpu_free_mb:
        # Training batch costs ~3x an inference sample (backward ~2x fwd).
        effective = int(0.50 * hw.gpu_free_mb * 1024 * 1024 / (3.0 * calib.bytes_per_sample))
        effective = min(effective, max(1, t.batch_size) * 4)
        if effective >= 64:
            # Largest power of two <= effective (stable physical batch).
            physical = 1 << (effective.bit_length() - 1)
            physical = _clamp(physical, 64, 512)
            accum = max(1, (effective + physical - 1) // physical)
            if physical != t.batch_size or accum != t.gradient_accumulation_steps:
                train_batch = physical
                grad_accum = accum

    overrides = []
    if g.resource_mode == "auto":
        overrides = [
            "num_processes",
            "threads_per_worker",
            "inference_batch_size",
            "tt_capacity",
            "dataloader_workers",
            "max_train_positions",
            "max_external_positions",
            "max_replay_positions",
        ]
        if num_games_budget is not None:
            overrides.append("num_games")
        if reads_max is not None:
            overrides.append("num_reads_ramp")
        if train_batch is not None:
            overrides += ["train_batch_size", "gradient_accumulation_steps"]

    return ResourcePlan(
        num_processes=num_processes,
        threads_per_worker=threads_per_worker,
        training_threads=training_threads,
        inference_batch_size=batch,
        tt_capacity=tt,
        num_games_budget=num_games_budget,
        reads_max=reads_max,
        dataloader_max_workers=dataloader_max_workers,
        max_train_positions=max_train,
        max_external_positions=max_external,
        max_replay_positions=max_replay,
        train_batch_size=train_batch,
        gradient_accumulation_steps=grad_accum,
        overrides=overrides,
    )


def set_plan(plan: ResourcePlan):
    global _PLAN
    _PLAN = plan


def get_plan(cfg=None, calib=None) -> ResourcePlan | None:
    """Return the cached plan, computing it on demand when absent.

    On-demand computation keeps spawned workers and standalone tools
    auto-aware without any explicit wiring (deterministic, cheap).
    """
    global _PLAN
    if _PLAN is None:
        if not auto_enabled(cfg):
            return None
        hw = get_hardware()
        _PLAN = plan_resources(hw, cfg=cfg, calib=_CALIBRATION if calib is None else calib)
    return _PLAN


def print_plan_banner(cfg=None):
    hw = detect_hardware()
    plan = get_plan(cfg)
    print("[RESOURCE] hardware:", hw.summary())
    if plan is None:
        print("[RESOURCE] resource_mode=manual — settings.json values in effect")
        return
    print(f"[RESOURCE] adaptive plan (resource_mode=auto):\n{plan.banner()}")
    cal = get_calibration()
    if cal is not None:
        print("[RESOURCE] calibration:", cal.summary())
