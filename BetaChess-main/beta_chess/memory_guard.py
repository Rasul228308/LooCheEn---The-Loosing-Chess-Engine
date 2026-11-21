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
import threading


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
