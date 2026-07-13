"""BetaChess diagnostics — memory logging, resource watchdog, dataset sizing."""

import os

import torch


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


def _estimate_dataset_memory(rows):
    """Estimate total memory footprint of a list of training rows."""
    if not rows:
        return 0
    try:
        import numpy as np

        sample = rows[0]
        state_bytes = np.asarray(sample[0]).nbytes if sample[0] is not None else 4096
        policy_bytes = np.asarray(sample[1]).nbytes if sample[1] is not None else 18688
        per_row_raw = state_bytes + policy_bytes + 256
        list_overhead = len(rows) * 72
        np_overhead = len(rows) * 8
        total = len(rows) * per_row_raw + list_overhead + np_overhead
        return int(total)
    except Exception:
        return len(rows) * 25000


def _safe_num_workers(dataset_size_bytes, max_workers=4):
    """Determine safe num_workers for DataLoader based on available RAM."""
    try:
        import psutil

        avail = psutil.virtual_memory().available
    except ImportError:
        print("[DataLoader] psutil not available; defaulting to num_workers=0")
        return 0

    overhead_per_worker = int(dataset_size_bytes * 1.3)
    for nw in range(max_workers, -1, -1):
        total_est = dataset_size_bytes + nw * overhead_per_worker
        if total_est < 0.55 * avail:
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
