#!/usr/bin/env bash
# Restart the V4W driver + watchdog after a WSL reboot.
# Usage: bash tools/start_v4w.sh
# Optional: CLEAR_STOP=1 bash tools/start_v4w.sh  (clears a normal stop_reason)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V4W="$ROOT/diagnostics/human_only_run/value_pilots/v4w"
PY=/home/youpiter/work/venv/bin/python
cd "$ROOT" || exit 1
mkdir -p "$V4W"

if [ "${CLEAR_STOP:-0}" = "1" ]; then
  "$PY" - "$V4W/loop_state.json" <<'PY'
import json, sys
p = sys.argv[1]
s = json.load(open(p))
s["stop_reason"] = None
json.dump(s, open(p, "w"), indent=2, sort_keys=True)
PY
fi

if [ -f "$V4W/loop.pid" ] && kill -0 "$(cat "$V4W/loop.pid")" 2>/dev/null; then
  echo "driver already running pid $(cat "$V4W/loop.pid")"
else
  setsid -f bash -c "echo \$\$ > '$V4W/loop.pid'; exec '$PY' '$ROOT/diagnostics/v4w_loop.py' --max-rounds 33 --start-round 4 --wall-hours 48 >> '$V4W/loop_nohup.log' 2>&1"
  sleep 2
  echo "driver pid $(cat "$V4W/loop.pid")"
fi

if [ -f "$V4W/watchdog.pid" ] && kill -0 "$(cat "$V4W/watchdog.pid")" 2>/dev/null; then
  echo "watchdog already running pid $(cat "$V4W/watchdog.pid")"
else
  setsid -f bash -c "echo \$\$ > '$V4W/watchdog.pid'; exec '$PY' '$ROOT/tools/v4w_watchdog.py' >> '$V4W/watchdog_nohup.log' 2>&1"
  sleep 2
  echo "watchdog pid $(cat "$V4W/watchdog.pid")"
fi
