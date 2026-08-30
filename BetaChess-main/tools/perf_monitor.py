"""System-level monitor (T4) — 1-second GPU/CPU/RAM sampling alongside a run.

Windows-safe: ``nvidia-smi dmon`` is Linux-only, so each sample spawns
``nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm,
temperature.gpu --format=csv,noheader,nounits`` (absent driver -> zeros) and
polls one pipeline PID + children via psutil. Writes a CSV with wall
timestamps; join to the perf_iteration_<iter>.jsonl rows via run_id/time.

    python -m tools.perf_monitor --pid 1234 --interval 1 --out perf_monitor_run1.csv
"""

import argparse
import csv
import subprocess
import time

import psutil

GPU_QUERY = (
    "nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,"
    "clocks.sm,temperature.gpu,memory.total --format=csv,noheader,nounits"
)


def sample_gpu():
    """One nvidia-smi sample -> (util, mem_used_mb, power_w, sm_mhz, temp_c)."""
    try:
        out = subprocess.run(
            GPU_QUERY, shell=True, capture_output=True, text=True, timeout=5
        )
        fields = [f.strip() for f in (out.stdout or "").strip().split(",")]
        if len(fields) >= 5:
            def num(s):
                try:
                    return float(s)
                except ValueError:
                    return 0.0

            return num(fields[0]), num(fields[1]), num(fields[2]), num(fields[3]), num(fields[4])
    except Exception:
        pass
    return 0.0, 0.0, 0.0, 0.0, 0.0


def sample_proc(pid):
    """(cpu_percent, rss_mb) for pid + children; (0, 0) when unavailable."""
    try:
        proc = psutil.Process(pid)
        procs = [proc] + proc.children(recursive=True)
        cpu = sum(p.cpu_percent(interval=None) for p in procs)
        rss = sum(p.memory_info().rss for p in procs) / 1024**2
        return cpu, rss
    except Exception:
        return 0.0, 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, default=None, help="pipeline PID to monitor")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=0.0, help="seconds; 0 = until Ctrl+C")
    parser.add_argument("--until-pid-exit", action="store_true",
                        help="exit as soon as --pid is gone (block 3 incident: the "
                        "monitor sampled 12.8h of zeros after the pipeline finished)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out = args.out or f"perf_monitor_{int(time.time())}.csv"
    header = [
        "wall_s", "gpu_util_pct", "gpu_mem_used_mb", "gpu_power_w",
        "gpu_clocks_sm_mhz", "gpu_temp_c",
    ]
    if args.pid:
        header += ["proc_cpu_pct", "proc_rss_mb"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        t_end = time.time() + args.duration if args.duration > 0 else None
        while t_end is None or time.time() < t_end:
            if args.until_pid_exit and args.pid:
                try:
                    psutil.Process(args.pid)
                except psutil.NoSuchProcess:
                    break
            util, mem, power, clocks, temp = sample_gpu()
            row = [round(time.time(), 1), util, mem, power, clocks, temp]
            if args.pid:
                cpu, rss = sample_proc(args.pid)
                row += [round(cpu, 1), round(rss, 1)]
            writer.writerow(row)
            f.flush()
            time.sleep(max(0.05, args.interval))
    print(f"[monitor] wrote {out}")


if __name__ == "__main__":
    main()
