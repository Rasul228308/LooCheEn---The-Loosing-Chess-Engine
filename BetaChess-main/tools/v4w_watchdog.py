#!/usr/bin/env python3
"""V4W loop watchdog: independent process, one JSON line per check.

Checks (see docs/SKILL_STATE_VALUE.md):
  C1 process alive / not zombie / not stopped / not stuck in D
  C2 progress (step delta, or file growth per phase)
  C3 real work (GPU util/power/mem in train; CPU or games otherwise)
  C4 log health (age, finite loss, fatal needles)
  C5 resources (memory, swap, disk, GPU temp) + RSS/PSS report

Verdicts: OK | WARN (one failed check once) | FAIL (same check twice) |
          SPIN (high GPU util but no progress) | IO_BOUND (warn only).

Usage:
  python tools/v4w_watchdog.py                # forever, 600 s interval
  python tools/v4w_watchdog.py --once         # one real check
  python tools/v4w_watchdog.py --dry-run --log F --pid P --force-phase train \
      --prev-step 0 --fake-gpu 50,100,4000,45 --allow-any-pid
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V4W = ROOT / "diagnostics" / "human_only_run" / "value_pilots" / "v4w"
LOG = V4W / "loop.log"
NOHUP_LOG = V4W / "loop_nohup.log"
PIDFILE = V4W / "loop.pid"
HEALTH = V4W / "health.jsonl"
ALERT = V4W / "ALERT.txt"
WSTATE = V4W / "watchdog_state.json"
LOOP_STATE = V4W / "loop_state.json"
RESTART_ARGS = V4W / "restart_args.json"
PYTHON = Path("/home/youpiter/work/venv/bin/python")
DRIVER = ROOT / "diagnostics" / "v4w_loop.py"
INTERVAL_S = 600
TRAIN_DELTA_MIN = 3000
MAX_RESTARTS_PER_ROUND = 2
GRACE_S = 0  # no startup grace: a dead/frozen loop is visible immediately
DATA_FLAT_S = 1800
VALID_PHASES = ("data", "train", "checks", "arena", "decide")

STEP_RE = re.compile(r"^\[human\] step=(\d+)\s+loss=(\S+)")
SEG_RE = re.compile(r"^\[full5\] segment=(\d+)\b")
FATAL = ("Traceback", "CUDA error", "out of memory", "OutOfMemory", "Killed")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def tail_lines(path: Path, n: int = 300) -> list[str]:
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            block = min(size, 512 * 1024)
            f.seek(size - block)
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return data.splitlines()[-n:]


def read_tail(path: Path, n: int) -> list[str]:
    return tail_lines(path, n)


def gpu_sample(fake: str | None):
    if fake:
        parts = [p.strip() for p in fake.split(",")]
        try:
            return float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
        except (ValueError, IndexError):
            return None, None, None, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()[0]
        vals = [float(x.strip()) for x in out.split(",")]
        return vals[0], vals[1], vals[2], vals[3]
    except Exception:
        return None, None, None, None


def proc_state(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return None


def proc_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def proc_children(pid: int) -> list[int]:
    kids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == pid:
            kids.append(int(entry.name))
    return kids


def proc_descendants(pid: int) -> list[int]:
    """All descendants, breadth-first; used for trainer/arena worker memory."""
    out: list[int] = []
    seen: set[int] = set()
    stack = [pid]
    while stack:
        parent = stack.pop()
        for kid in proc_children(parent):
            if kid in seen:
                continue
            seen.add(kid)
            out.append(kid)
            stack.append(kid)
    return out


def dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def tree_cpu_s(pid: int | None) -> float:
    total = 0.0
    try:
        hz = float(os.sysconf("SC_CLK_TCK"))
    except (ValueError, OSError):
        hz = 100.0
    for p in ([pid] + proc_descendants(pid)) if pid else []:
        try:
            parts = Path(f"/proc/{p}/stat").read_text().split()
            total += (float(parts[13]) + float(parts[14])) / hz
        except (OSError, ValueError, IndexError):
            pass
    return round(total, 2)


def proc_mem(pid: int) -> dict:
    rss = pss = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                pss = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    return {"rss_mb": None if rss is None else round(rss, 1),
            "pss_mb": None if pss is None else round(pss, 1)}


def cpu_ticks(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(stat[11]) + int(stat[12])
    except (OSError, IndexError, ValueError):
        return None


def cpu_pct(pid: int, seconds: float = 2.0) -> float | None:
    a = cpu_ticks(pid)
    if a is None:
        return None
    time.sleep(seconds)
    b = cpu_ticks(pid)
    if b is None:
        return None
    return _pct(a, b, seconds)


def cpu_pct_many(pids: list[int], seconds: float = 2.0) -> float | None:
    """Max CPU% over a process family; one sleep for all (arena has 4 workers)."""
    first = {p: cpu_ticks(p) for p in pids}
    time.sleep(seconds)
    vals = []
    for p, a in first.items():
        if a is None:
            continue
        b = cpu_ticks(p)
        if b is not None:
            vals.append(_pct(a, b, seconds))
    return max(vals) if vals else None


def _pct(a: int, b: int, seconds: float) -> float:
    try:
        hz = os.sysconf("SC_CLK_TCK")
    except (ValueError, OSError):
        hz = 100
    return round((b - a) / hz / seconds * 100.0, 1)


def meminfo() -> tuple[float, float]:
    avail = swap = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1024.0
            elif line.startswith("SwapTotal:"):
                total = int(line.split()[1]) / 1024.0
            elif line.startswith("SwapFree:"):
                free = int(line.split()[1]) / 1024.0
    except OSError:
        return 0.0, 0.0
    if avail is None:
        avail = 0.0
    try:
        swap = total - free
    except NameError:
        swap = 0.0
    return round(avail, 1), round(swap, 1)


def disk_free() -> float:
    path = "/mnt/c" if os.path.isdir("/mnt/c") else "/"
    st = os.statvfs(path)
    return round(st.f_bavail * st.f_frsize / (1024 ** 3), 2)


def last_step(logpath: Path) -> tuple[int | None, int, float]:
    """Return (cumulative step, segment, last step-line age seconds).

    Scan the whole log: a segment has ~500 step lines, so a 400-line tail can
    miss the ``[full5] segment=N`` marker and make the counter jump backwards.
    """
    segment = 0
    step = None
    age = None
    with contextlib.suppress(OSError), logpath.open("r", errors="replace") as f:
        for line in f:
            m = SEG_RE.match(line)
            if m:
                segment = int(m.group(1))
            m = STEP_RE.match(line)
            if m:
                step = int(m.group(1))
    with contextlib.suppress(OSError):
        age = round(time.time() - logpath.stat().st_mtime, 1)
    if step is None:
        return None, segment, age if age is not None else 1e9
    return segment * 5000 + step, segment, age


def log_health(logpath: Path) -> tuple[bool, list[str]]:
    reasons = []
    lines = tail_lines(logpath, 200)
    for line in lines:
        for needle in FATAL:
            if needle in line:
                reasons.append(f"fatal log: {needle}")
    losses = []
    for line in lines[-100:]:
        m = STEP_RE.match(line)
        if m:
            losses.append(m.group(2))
    finite = True
    for tok in losses[-5:]:
        try:
            if not math.isfinite(float(tok)):
                finite = False
        except ValueError:
            finite = False
    if not finite:
        reasons.append("non-finite loss in last 5 step lines")
    return finite, reasons


def find_driver_pid() -> int | None:
    try:
        pid = int(PIDFILE.read_text().strip())
        if Path(f"/proc/{pid}").exists():
            return pid
    except (OSError, ValueError):
        pass
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        cmd = proc_cmdline(pid)
        if "v4w_loop.py" in cmd and "python" in cmd:
            return pid
    return None


def gpu_stats(fake: str | None) -> dict:
    samples = []
    for i in range(5):
        samples.append(gpu_sample(fake))
        if fake is None and i < 4:
            time.sleep(2)
    vals = [s for s in samples if s[0] is not None]
    if not vals:
        return {"util": None, "power": None, "mem": None, "temp": None}
    return {
        "util": round(sum(v[0] for v in vals) / len(vals), 1),
        "power": round(sum(v[1] for v in vals) / len(vals), 1),
        "mem": round(sum(v[2] for v in vals) / len(vals), 1),
        "temp": round(max(v[3] for v in vals), 1),
    }


def check(args, prev: dict, wstate: dict) -> dict:
    ts = time.time()
    st = read_json(LOOP_STATE, {}) or {}
    phase = args.force_phase or st.get("phase") or "unknown"
    if phase not in VALID_PHASES:
        phase = "unknown"
    rnd = st.get("round")
    pid = args.pid or find_driver_pid()
    reasons: list[str] = []
    warn_reasons: list[str] = []
    failed: set[str] = set()
    grace = False
    started = st.get("phase_started_utc")
    if started:
        try:
            t0 = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            grace = (datetime.now(timezone.utc) - t0).total_seconds() < GRACE_S
        except ValueError:
            pass

    alive = bool(pid and Path(f"/proc/{pid}").exists())
    state = proc_state(pid) if alive else None
    cmd = proc_cmdline(pid) if alive else ""
    ours = "v4w_loop.py" in cmd
    owner_ok = alive if args.dry_run or args.allow_any_pid else alive and ours

    # --- C1 process ---
    c1 = True
    if not alive:
        if grace:
            warn_reasons.append("C1 pid missing (grace)")
        else:
            c1 = False
            reasons.append("C1 pid missing")
    elif not owner_ok:
        c1 = False
        reasons.append("C1 pid not ours (cmdline lacks v4w_loop.py)")
    if state in ("Z", "T"):
        c1 = False
        reasons.append(f"C1 process state {state}")
    if state == "D" and prev.get("proc_state") == "D":
        c1 = False
        reasons.append("C1 state D twice (stuck IO)")
    if not c1:
        failed.add("C1")

    # --- data-phase signature (round_data.log, dir bytes, child CPU) ---
    data_sig = None
    data_flat_fail = None
    if phase == "data":
        round_dir = V4W / f"round_{rnd}" if rnd else None
        data_log = round_dir / "round_data.log" if round_dir else None
        lm = data_log.stat().st_mtime if data_log and data_log.exists() else 0.0
        db = dir_bytes(round_dir) if round_dir else 0
        cs = tree_cpu_s(pid) if pid and alive else 0.0
        prev_sig = wstate.get("data_sig") or {}
        if prev_sig.get("round") != rnd:
            flat_since = ts
        else:
            moved = (lm > float(prev_sig.get("log_mtime", 0))
                     or db > int(prev_sig.get("dir_bytes", 0))
                     or cs > float(prev_sig.get("cpu_s", 0.0)) + 0.5)
            flat_since = ts if moved else float(prev_sig.get("flat_since", ts))
        data_sig = {"round": rnd, "ts": ts, "log_mtime": lm,
                    "dir_bytes": db, "cpu_s": cs, "flat_since": flat_since}
        flat_for = ts - flat_since
        if flat_for >= DATA_FLAT_S:
            data_flat_fail = flat_for

    # --- C2 progress ---
    cur, segment, log_age = last_step(args.log)
    prev_step = args.prev_step if args.prev_step is not None else wstate.get("last_step")
    prev_ts = wstate.get("last_ts")
    delta = None
    steps_s = None
    c2 = True
    if phase == "train":
        if cur is None:
            if grace:
                warn_reasons.append("C2 no step line (grace)")
            else:
                c2 = False
                reasons.append("C2 no step line")
        elif prev_step is None or cur < prev_step:
            reasons.append("C2 baseline (new round/segment)")
        else:
            delta = cur - prev_step
            elapsed = (600.0 if args.prev_step is not None
                       else max(1.0, ts - prev_ts) if prev_ts else 600.0)
            steps_s = round(delta / elapsed, 2)
            if delta < TRAIN_DELTA_MIN:
                if grace:
                    warn_reasons.append(f"C2 step delta {delta} < {TRAIN_DELTA_MIN} (grace)")
                else:
                    c2 = False
                    warn_reasons.append(f"C2 step delta {delta} < {TRAIN_DELTA_MIN}")
    elif phase in ("checks", "arena"):
        if log_age > 600 and not grace:
            c2 = False
            reasons.append(f"C2 no file growth for {log_age:.0f}s")
    elif phase == "decide":
        started = st.get("phase_started_utc")
        if started:
            try:
                t0 = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                age = (datetime.now(timezone.utc) - t0).total_seconds()
                if age > 300:
                    c2 = False
                    reasons.append(f"C2 decide phase {age:.0f}s > 300s")
            except ValueError:
                pass
    elif phase == "unknown" and log_age > 600:
        c2 = False
        reasons.append(f"C2 unknown phase no file growth for {log_age:.0f}s")
    if data_flat_fail is not None:
        c2 = False
        reasons.append(
            f"C2 data flat {data_flat_fail:.0f}s (round_data.log, dir size and "
            f"child CPU time all unchanged)")
    if not c2:
        failed.add("C2")

    family = [pid] + proc_descendants(pid) if pid and alive else []
    procs = {}
    if pid and alive:
        procs[str(pid)] = {"role": "driver", **proc_mem(pid)}
        for kid in family[1:]:
            role = "arena" if "arena" in proc_cmdline(kid) else "worker"
            procs[str(kid)] = {"role": role, **proc_mem(kid)}
    rss = sum(v["rss_mb"] for v in procs.values() if v["rss_mb"] is not None)
    pss = sum(v["pss_mb"] for v in procs.values() if v["pss_mb"] is not None)
    cpu_val = args.fake_cpu if args.fake_cpu is not None else (
        cpu_pct_many(family) if family else None)

    g = gpu_stats(args.fake_gpu)
    # --- C3 real work ---
    c3 = True
    if phase == "train":
        if g["util"] is None:
            c3 = False
            reasons.append("C3 no GPU stats")
        else:
            # F11: GPU util/power/memory are WARN sources in train, never a
            # permanent stop.  A frozen step counter is C2's job.
            if g["util"] < 40:
                warn_reasons.append(
                    f"C3 low GPU util {g['util']}% (want >=40%)")
            if g["power"] < 60:
                warn_reasons.append(
                    f"C3 low GPU power {g['power']}W (want >=60W)")
            if g["mem"] < 3000:
                warn_reasons.append(
                    f"C3 low GPU mem {g['mem']}MB (want >=3000MB)")
            io_bound = g["util"] < 15 and c2
            if io_bound:
                warn_reasons.append("C3 IO_BOUND: low GPU util but steps advance")
    else:
        pct = cpu_val
        if phase in ("checks", "arena") and (pct is None or pct < 50):
            c3 = False
            reasons.append(f"C3 {phase} CPU {pct}% < 50%")
        if phase in ("decide", "unknown") and log_age > 600 and phase != "unknown":
            c3 = False
            reasons.append(f"C3 {phase} no progress")
    if not c3:
        failed.add("C3")

    # --- C4 log health ---
    finite, fatal_reasons = log_health(args.log)
    if finite is False or fatal_reasons:
        failed.add("C4")
    reasons.extend(fatal_reasons)
    if phase == "train" and log_age > 300 and not grace:
        failed.add("C4")
        reasons.append(f"C4 last log line {log_age:.0f}s ago")
    if finite is False:
        reasons.append("C4 non-finite loss")

    # --- C5 resources ---
    mem_avail, swap = meminfo()
    free_gb = disk_free()
    c5 = True
    if mem_avail < 2000:
        c5 = False
        reasons.append(f"C5 MemAvailable {mem_avail} MB")
    if swap >= 4096:
        c5 = False
        reasons.append(f"C5 swap {swap} MB")
    if free_gb < 25:
        c5 = False
        reasons.append(f"C5 disk {free_gb} GB")
    if g["temp"] is not None and g["temp"] >= 85:
        c5 = False
        reasons.append(f"C5 GPU temp {g['temp']} C")
    if not c5:
        failed.add("C5")

    # --- memory report (procs gathered above, includes arena/trainer workers) ---

    # --- verdict / streak ---
    streak = dict(wstate.get("fail_streak", {}))
    for cid in list(streak):
        if cid not in failed:
            streak.pop(cid, None)
    for cid in failed:
        streak[cid] = int(streak.get(cid, 0)) + 1
    if failed and any(streak.get(c) == 1 for c in failed):
        verdict = "WARN"
    elif failed:
        verdict = "FAIL"
    else:
        verdict = "OK"
    if phase == "train" and g["util"] is not None and g["util"] >= 90 and not c2:
        verdict = "SPIN" if verdict != "FAIL" else "FAIL"
        reasons.append("SPIN: GPU busy but no step progress")
    elif phase == "train" and g["util"] is not None and g["util"] < 15 and c2:
        if verdict == "OK":
            verdict = "IO_BOUND"
        reasons.append("IO_BOUND: low GPU util, steps advancing")
    if verdict in ("WARN", "SPIN", "IO_BOUND") and warn_reasons:
        reasons.extend(warn_reasons)

    line = {
        "ts": now(),
        "phase": phase,
        "round": rnd,
        "phase_started_utc": st.get("phase_started_utc"),
        "stop_reason": st.get("stop_reason"),
        "pid_alive": alive,
        "proc_state": state,
        "step": cur,
        "step_delta": delta,
        "steps_per_s": steps_s,
        "last_log_age_s": log_age,
        "gpu_util_avg": g["util"],
        "gpu_power_w": g["power"],
        "gpu_mem_mb": g["mem"],
        "gpu_temp_c": g["temp"],
        "cpu_pct": cpu_val,
        "rss_mb": round(rss, 1),
        "pss_mb": round(pss, 1),
        "mem_available_mb": mem_avail,
        "swap_used_mb": swap,
        "disk_free_gb": free_gb,
        "loss_finite": finite,
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warn_reasons,
        "procs": procs,
        "failed_checks": sorted(failed),
        "fail_streak": streak,
        "data_sig": data_sig,
    }
    return line, streak


def alert(text: str) -> None:
    ALERT.parent.mkdir(parents=True, exist_ok=True)
    with ALERT.open("a") as f:
        f.write(f"=== {now()} ===\n{text}\n")


def restart_args() -> str:
    """Resume command for this loop (F4/F11): read, never hard-code.

    ``restart_args.json`` is written next to the loop state at launch, e.g.
    ``{"max_rounds": 40, "max_new_rounds": 3, "wall_hours": 48,
    "no_control": true}``.  Without it the driver resumes at the first
    unfinished round on its own (no ``--start-round``).
    """
    cfg = read_json(RESTART_ARGS, {}) or {}
    parts = [f"--max-rounds {int(cfg.get('max_rounds', 40))}",
             f"--wall-hours {float(cfg.get('wall_hours', 48.0))}"]
    if cfg.get("start_round") is not None:
        parts.append(f"--start-round {int(cfg['start_round'])}")
    if cfg.get("max_new_rounds") is not None:
        parts.append(f"--max-new-rounds {int(cfg['max_new_rounds'])}")
    if cfg.get("no_control"):
        parts.append("--no-control")
    return " ".join(parts)


def restart_driver() -> int | None:
    """Restart detached (setsid), so the restart survives the watchdog shell."""
    inner = (
        f"echo $$ > {shlex.quote(str(PIDFILE))}; "
        f"exec {shlex.quote(str(PYTHON))} {shlex.quote(str(DRIVER))} "
        f"{restart_args()} "
        f">> {shlex.quote(str(NOHUP_LOG))} 2>&1"
    )
    cmd = f"cd {shlex.quote(str(ROOT))} && setsid -f bash -c {shlex.quote(inner)}"
    subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=30)
    for _ in range(20):
        try:
            pid = int(PIDFILE.read_text().strip())
            if Path(f"/proc/{pid}").exists():
                return pid
        except (OSError, ValueError):
            pass
        time.sleep(0.2)
    return None


def startup_state(wstate: dict, cur_pid) -> dict:
    """Reset transient watchdog state on launch; drop stale restart counts."""
    if wstate.get("driver_pid") != cur_pid:
        wstate["restart_count"] = 0
        wstate["restart_round"] = None
    wstate["driver_pid"] = cur_pid
    wstate["fail_streak"] = {}
    wstate["last_step"] = None
    wstate["last_ts"] = None
    wstate["proc_state"] = None
    wstate["data_sig"] = None
    return wstate


def act(line: dict, streak: dict, wstate: dict) -> bool:
    """Returns False when the watchdog must exit."""
    rnd = line.get("round") or 0
    if wstate.get("restart_round") != rnd:
        wstate["restart_round"] = rnd
        wstate["restart_count"] = 0
    count = int(wstate.get("restart_count", 0))
    reasons = "; ".join(line["reasons"]) or "unknown"
    alert(f"round {rnd} verdict {line['verdict']} pid {line.get('pid_alive')}\n{reasons}")
    if line["verdict"] != "FAIL":
        return True
    # F4: a permanent stop (stop_reason set) must not be restarted.
    if line.get("stop_reason"):
        alert(f"round {rnd}: loop stopped ({line['stop_reason']}), not restarting")
        return False
    pid = find_driver_pid()
    if pid and "v4w_loop.py" in proc_cmdline(pid):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
        for _ in range(60):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(1)
        if Path(f"/proc/{pid}").exists():
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
    if count >= MAX_RESTARTS_PER_ROUND:
        alert(f"round {rnd}: restart limit {MAX_RESTARTS_PER_ROUND} reached, watchdog exiting")
        return False
    newpid = restart_driver()
    wstate["restart_count"] = count + 1
    wstate["driver_pid"] = newpid
    alert(f"WATCHDOG RESTART {count + 1} round {rnd}: new pid {newpid}")
    with (ROOT / "docs" / "SKILL_STATE_VALUE.md").open("a") as f:
        f.write(f"\n- WATCHDOG RESTART {count + 1} round {rnd} at {now()} (new pid {newpid})\n")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--force-phase")
    ap.add_argument("--prev-step", type=int)
    ap.add_argument("--fake-gpu")
    ap.add_argument("--fake-cpu", type=float)
    ap.add_argument("--allow-any-pid", action="store_true")
    ap.add_argument("--interval", type=int, default=INTERVAL_S)
    args = ap.parse_args()

    wstate = read_json(WSTATE, {}) or {}
    wstate = startup_state(wstate, find_driver_pid())
    prev = {"proc_state": None}
    while True:
        line, streak = check(args, prev, wstate)
        if args.dry_run:
            print(json.dumps(line, indent=2, sort_keys=True))
        else:
            HEALTH.parent.mkdir(parents=True, exist_ok=True)
            with HEALTH.open("a") as f:
                f.write(json.dumps(line, sort_keys=True) + "\n")
            wstate["last_step"] = line["step"]
            wstate["last_ts"] = time.time()
            wstate["proc_state"] = line["proc_state"]
            wstate["fail_streak"] = streak
            wstate["data_sig"] = line.get("data_sig")
            wstate["driver_pid"] = find_driver_pid()
            write_json(WSTATE, wstate)
        if line["verdict"] == "FAIL" and not args.dry_run and not act(line, streak, wstate):
            return 1
        if args.once or args.dry_run:
            return 0
        prev = {"proc_state": line["proc_state"]}
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
