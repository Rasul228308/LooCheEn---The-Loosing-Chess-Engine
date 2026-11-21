# Human-only memory and resource policy

Status: proposed 2026-11-21. The `.wslconfig` below is a proposal; the owner
applies it. Nothing here edits Windows files.

## Current environment (measured)

| Item | Value |
|---|---|
| Host RAM | 32 GB (per `.wslconfig` comment; Windows side) |
| WSL2 ceiling | `memory=25GB`, `swap=8GB`, `processors=4` |
| WSL visible | MemTotal 25,645,608 kB (24.5 GiB), Swap 8 GiB |
| CPUs | 4 |
| cgroup v2 | `memory.max=max` (no limit) |
| earlyoom | not installed |
| systemd-oomd | not active |
| Disk `/dev/sdd` | 1,007 G total, 927 G free |

## Proposed `.wslconfig`

Path (Windows): `C:\Users\Rassul J\.wslconfig`.

```ini
[wsl2]
# Host has 32 GB. 24 GB leaves ~8 GB for Windows; WSL page cache grows toward
# this cap. Lower to 20 GB if the host becomes sluggish.
memory=24GB
swap=8GB
processors=4

localhostForwarding=true
dnsTunneling=false
autoProxy=true

[experimental]
autoMemoryReclaim=gradual
sparseVhd=true
```

Change from the current file: `memory=25GB` → `memory=24GB`. Everything else is
unchanged and already correct. Apply by editing the Windows file and running
`wsl --shutdown` from Windows (the owner does this, not the agent).

Rationale: the shard pool keeps the corpus on disk (3.96 GB memmap) and the
resident set near the batch/worker window (~1 GB). The ceiling is no longer the
bottleneck; 24 GB keeps a large page cache and a comfortable Windows margin.

## Preflight (startup)

`preflight_check(estimate_peak_gb(...), fraction=0.80)` refuses to start when
estimated peak RSS exceeds **80% of MemAvailable** (proposed, registered in
`docs/NUMERICAL_DECISIONS.md`). With b8c128 / batch 256 / 2 workers the
estimate is ~0.42 GB (excludes the memmapped corpus).

## Watchdog (runtime)

`MemoryWatchdog(floor_gb=2.0)` samples `/proc/meminfo`. The trainer calls
`check_available(2.0)` every telemetry interval (10 optimizer steps); below the
floor it raises, the crash handler writes an atomic checkpoint, and the run
halts cleanly. No `RLIMIT_AS` is used because it breaks CUDA allocations.

Thresholds: preflight fraction **0.80** and watchdog floor **2.0 GB** are
proposed, not approved.

## Isolation

Neither a cgroup limit nor `earlyoom` is available. The kernel OOM killer still
chooses a victim process, so the preflight + watchdog are the protection. If a
cgroup is desired later, run training under a systemd scope with
`MemoryMax=20G` so only that scope is killed.

## Disk floor

Keep at least **50 GB free** on `/dev/sdd` before and during training. Current
free: 927 GB. Checkpoints are written atomically (`torch.save` to a temp file
then `os.replace`) and rotated, keeping the last 3 crash checkpoints.

## One heavy job at a time

Do not run P3 download or prep while training. The P3 re-download (2025-11,
2025-12) resumes after training pauses.
