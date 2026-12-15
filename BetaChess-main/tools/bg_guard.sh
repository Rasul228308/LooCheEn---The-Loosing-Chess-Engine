#!/usr/bin/env bash
# bg_guard.sh - run a CPU-only background job under the v4w health policy (F10).
#
# Gate: the last 3 lines of health.jsonl must show steps/s >= 14 and
# MemAvailable >= 4096 MB.  The job runs at `nice -n 19 ionice -c3` with one
# BLAS/OpenMP thread, and is killed if two consecutive health samples show
# steps/s < 10 (loop stalled) or MemAvailable < 4096 MB.
#
# Usage: tools/bg_guard.sh -- <command> [args...]
# Env overrides (testing): BG_GUARD_HEALTH, BG_GUARD_SKIP_GATE=1,
#                          BG_GUARD_POLL_S, BG_GUARD_KILL_STEPS_S, BG_GUARD_MEM_MB
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V4W="$ROOT/diagnostics/human_only_run/value_pilots/v4w"
HEALTH="${BG_GUARD_HEALTH:-$V4W/health.jsonl}"
POLL_S="${BG_GUARD_POLL_S:-60}"
KILL_STEPS_S="${BG_GUARD_KILL_STEPS_S:-10}"
MEM_MB="${BG_GUARD_MEM_MB:-4096}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [ "$#" -gt 0 ] && [ "$1" = "--" ]; then shift; fi
if [ "$#" -eq 0 ]; then
  echo "usage: tools/bg_guard.sh -- <command> [args...]" >&2
  exit 2
fi

read_health() {
  python3 - "$HEALTH" "$1" <<'PY'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1])
want = sys.argv[2]
rows = []
if p.exists():
    for line in p.read_text(errors="replace").splitlines()[-3:]:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
if want == "gate":
    ok = (len(rows) == 3
          and all(float(r.get("steps_per_s") or 0) >= 14 for r in rows)
          and all(int(r.get("mem_available_mb") or 0) >= 4096 for r in rows))
    print("1" if ok else "0")
else:
    last = rows[-1] if rows else {}
    fresh = p.exists() and (time.time() - p.stat().st_mtime) < 120
    training = bool(last.get("pid_alive")) and last.get("phase") == "train"
    rate = last.get("steps_per_s") or 0
    if not (fresh and training):
        rate = 999
    print(rate, last.get("mem_available_mb") or 0)
PY
}

if [ "${BG_GUARD_SKIP_GATE:-0}" != "1" ]; then
  if [ "$(read_health gate)" != "1" ]; then
    echo "bg_guard: REFUSED (need last 3 health lines steps/s>=14 and MemAvailable>=4096MB)" >&2
    exit 3
  fi
fi

LOCK="$V4W/bg_guard.lock"
exec 9>"$LOCK" || exit 4
if ! flock -n 9; then
  echo "bg_guard: another guarded job already running" >&2
  exit 5
fi

echo "bg_guard: start nice19 ionice-c3 threads=1: $*" >&2
nice -n 19 ionice -c3 "$@" &
child=$!
echo "bg_guard: pid $child"

low=0
while kill -0 "$child" 2>/dev/null; do
  sleep "$POLL_S"
  read -r rate mem < <(read_health last)
  rate="${rate:-0}"; mem="${mem:-0}"
  low_flag=0
  awk -v r="$rate" -v k="$KILL_STEPS_S" 'BEGIN{exit !(r+0 < k+0)}' && low_flag=1
  if [ "$low_flag" = "1" ] || [ "${mem%.*}" -lt "$MEM_MB" ] 2>/dev/null; then
    low=$((low + 1))
    echo "bg_guard: pressure sample rate=$rate mem=$mem ($low/2)" >&2
    if [ "$low" -ge 2 ]; then
      echo "bg_guard: KILL (steps/s<$KILL_STEPS_S or mem<${MEM_MB}MB twice)" >&2
      kill -TERM "$child" 2>/dev/null
      sleep 5
      kill -KILL "$child" 2>/dev/null
      break
    fi
  else
    low=0
  fi
done
wait "$child"
rc=$?
echo "bg_guard: done rc=$rc" >&2
exit "$rc"
