"""Memory guards for the human-only run.

``preflight_check`` estimates a run's peak resident set and refuses to start
when it exceeds a configurable fraction of ``MemAvailable``.

``check_available`` is a cheap synchronous probe the trainer calls every N
steps; it raises :class:`MemoryGuardError` when ``MemAvailable`` falls below a
floor, which the trainer's existing crash handler turns into a saved checkpoint
and a clean halt. ``RLIMIT_AS`` is deliberately not used: it breaks CUDA.

An optional :class:`MemoryWatchdog` polls in a background thread for callers
that want a faster signal.
"""

from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path


class MemoryGuardError(RuntimeError):
    """Raised when the run would exceed, or has fallen below, a memory bound."""


def meminfo_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def meminfo_swap_used_gb() -> float:
    total = free = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("SwapTotal:"):
                total = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                free = int(line.split()[1])
    return (total - free) / (1024 * 1024)


def estimate_peak_gb(
    *,
    model_params: int = 2_743_821,
    batch_size: int = 256,
    num_workers: int = 2,
    legal_bytes_per_row: float = 87.0,
    checkpoint_bytes: int = 0,
) -> float:
    """Estimate peak resident bytes for the shard path.

    Components: model + optimizer + activations for one batch, a small
    per-worker batch window (uint8 states decoded to float32), and the in-RAM
    legal CSR + weight arrays. The memmapped state corpus is excluded because it
    is paged on demand.
    """
    param_bytes = model_params * 4
    # AdamW keeps two moments plus the parameter copy.
    optimizer_bytes = param_bytes * 3
    # Float32 batch on the GPU is small; keep a CPU-side activation allowance.
    batch_bytes = batch_size * 16 * 8 * 8 * 4 * 8
    worker_window = num_workers * batch_bytes
    legal_bytes = legal_bytes_per_row * 4_000_000  # ~3-4M rows
    return (param_bytes + optimizer_bytes + batch_bytes + worker_window + legal_bytes + checkpoint_bytes) / 1e9


_POOL_ARRAYS = (
    "legal_indices.npy",
    "legal_row_ptr.npy",
    "moves.npy",
    "values.npy",
    "policy_weights.npy",
    "value_weights.npy",
    "sources.npy",
)


def pool_byte_sums(shard_dirs, *, max_rows: int | None = None) -> dict:
    """Sum on-disk bytes for one or more shard dirs.

    ``states_bytes`` comes from the manifest; legal CSR, weights and metadata
    come from the actual files. When ``max_rows`` truncates a shard, every
    component is scaled by the retained row fraction.
    """
    if isinstance(shard_dirs, (str, Path)):
        shard_dirs = [shard_dirs]
    totals = {"states_bytes": 0, "legal_bytes": 0, "weights_bytes": 0, "metadata_bytes": 0, "rows": 0}
    remaining = None if max_rows is None else int(max_rows)
    for shard_dir in shard_dirs:
        out = Path(shard_dir)
        manifest = json.loads((out / "manifest.json").read_text())
        full_rows = int(manifest["rows"])
        rows = full_rows if remaining is None else min(full_rows, remaining)
        if rows <= 0:
            break
        scale = rows / full_rows
        totals["rows"] += rows
        states = int(manifest.get("states_bytes") or (out / "states.npy").stat().st_size)
        totals["states_bytes"] += int(states * scale)
        for name in _POOL_ARRAYS:
            path = out / name
            size = path.stat().st_size if path.exists() else 0
            if name.startswith("legal_"):
                totals["legal_bytes"] += int(size * scale)
            elif name in ("policy_weights.npy", "value_weights.npy"):
                totals["weights_bytes"] += int(size * scale)
            else:
                totals["metadata_bytes"] += int(size * scale)
        if remaining is not None:
            remaining -= rows
            if remaining <= 0:
                break
    return totals


def estimate_pool_peak_gb(
    shard_dirs,
    *,
    model_params: int = 2_743_821,
    batch_size: int = 256,
    num_workers: int = 2,
    loader_copies: int = 1,
    state_mode: str = "shm",
    checkpoint_bytes: int = 0,
    max_rows: int | None = None,
) -> dict:
    """Estimate the human-pool run peak from real shard bytes.

    ``state_mode="shm"`` counts the states once per loader copy, which is what
    the spawn/DataLoader path does. ``state_mode="memmap"`` counts the states
    as reclaimable page cache and excludes them from the anonymous peak.
    ``loader_copies`` is 1 for the D2 train-only path and 2 for train+val.
    """
    if loader_copies < 1:
        raise ValueError("loader_copies must be >= 1")
    if state_mode not in ("shm", "memmap"):
        raise ValueError("state_mode must be 'shm' or 'memmap'")
    pool = pool_byte_sums(shard_dirs, max_rows=max_rows)
    param_bytes = model_params * 4
    optimizer_bytes = param_bytes * 3
    batch_bytes = batch_size * 16 * 8 * 8 * 4 * 8
    worker_window = num_workers * batch_bytes
    resident_bytes = pool["legal_bytes"] + pool["weights_bytes"] + pool["metadata_bytes"]
    state_bytes = pool["states_bytes"] * loader_copies if state_mode == "shm" else 0
    peak_bytes = (
        param_bytes
        + optimizer_bytes
        + batch_bytes
        + worker_window
        + state_bytes
        + resident_bytes
        + checkpoint_bytes
    )
    hard_floor_bytes = resident_bytes + 2 * 1024**3
    return {
        "peak_gb": peak_bytes / 1e9,
        "hard_floor_gb": hard_floor_bytes / 1e9,
        "resident_gb": resident_bytes / 1e9,
        "state_gb_counted": state_bytes / 1e9,
        "loader_copies": int(loader_copies),
        "state_mode": state_mode,
        "rows": pool["rows"],
        "states_bytes": pool["states_bytes"],
        "legal_bytes": pool["legal_bytes"],
        "weights_bytes": pool["weights_bytes"],
        "metadata_bytes": pool["metadata_bytes"],
    }


def preflight_pool_check(
    shard_dirs,
    *,
    fraction: float = 0.80,
    hard_floor_gb: float = 2.0,
    loader_copies: int = 1,
    state_mode: str = "shm",
    batch_size: int = 256,
    num_workers: int = 2,
    max_rows: int | None = None,
    label: str = "human-pool",
) -> dict:
    """Refuse a pool run unless both the fraction and hard floor pass."""
    info = estimate_pool_peak_gb(
        shard_dirs,
        batch_size=batch_size,
        num_workers=num_workers,
        loader_copies=loader_copies,
        state_mode=state_mode,
        max_rows=max_rows,
    )
    available = meminfo_available_gb()
    limit = available * fraction
    floor = info["resident_gb"] + hard_floor_gb
    if info["peak_gb"] > limit:
        raise MemoryGuardError(
            f"preflight: {label} estimated peak {info['peak_gb']:.2f} GB exceeds "
            f"{fraction:.0%} of MemAvailable ({available:.2f} GB -> {limit:.2f} GB)"
        )
    if floor > available:
        raise MemoryGuardError(
            f"preflight: {label} hard floor {floor:.2f} GB "
            f"(resident {info['resident_gb']:.2f} + {hard_floor_gb:.2f}) "
            f"exceeds MemAvailable {available:.2f} GB"
        )
    info.update(
        {
            "available_gb": available,
            "limit_gb": limit,
            "fraction": fraction,
            "hard_floor_limit_gb": floor,
        }
    )
    return info


def preflight_check(
    estimated_peak_gb: float,
    *,
    fraction: float = 0.80,
    label: str = "run",
) -> dict:
    available = meminfo_available_gb()
    limit = available * fraction
    if estimated_peak_gb > limit:
        raise MemoryGuardError(
            f"preflight: {label} estimated peak {estimated_peak_gb:.2f} GB exceeds "
            f"{fraction:.0%} of MemAvailable ({available:.2f} GB -> {limit:.2f} GB)"
        )
    return {
        "estimated_peak_gb": estimated_peak_gb,
        "available_gb": available,
        "limit_gb": limit,
        "fraction": fraction,
    }


def check_available(floor_gb: float) -> None:
    available = meminfo_available_gb()
    if available < floor_gb:
        raise MemoryGuardError(
            f"watchdog: MemAvailable {available:.2f} GB below floor {floor_gb:.2f} GB"
        )


class MemoryWatchdog(threading.Thread):
    """Background poller; calls ``on_breach(available_gb)`` once, then stops."""

    def __init__(self, *, floor_gb: float = 2.0, interval_s: float = 1.0, on_breach=None):
        super().__init__(daemon=True)
        self.floor_gb = floor_gb
        self.interval_s = interval_s
        self.on_breach = on_breach
        self._stop = threading.Event()
        self.breached = False
        self.min_available_gb = float("inf")

    def run(self) -> None:
        while not self._stop.is_set():
            available = meminfo_available_gb()
            self.min_available_gb = min(self.min_available_gb, available)
            if available < self.floor_gb:
                self.breached = True
                if self.on_breach is not None:
                    with contextlib.suppress(Exception):
                        self.on_breach(available)
                return
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
