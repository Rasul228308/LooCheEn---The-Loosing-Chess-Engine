#!/usr/bin/env python3
"""VALUE_V4W_LOOP driver (S3).

One round = value-focused Watkins round:
  data -> train 6x5000 steps -> eval -> arena -> decide.

Auto-resumes from ``v4w/loop_state.json``.  Stop at the next round boundary by
touching ``v4w/PAUSE``.  All round checkpoints are kept.

Usage:
  python diagnostics/v4w_loop.py --max-rounds 8 --wall-hours 10
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
DRIVER = ROOT / "diagnostics" / "full_run5_driver.py"
DATA_BUILDER = ROOT / "diagnostics" / "v4w_round_data.py"
VALUE_EVAL = ROOT / "diagnostics" / "value_eval.py"
PILOT_EVAL = ROOT / "diagnostics" / "pilot_eval.py"
ARENA = ROOT / "evaluation" / "arena_tournament.py"
ARENA_EXTRA = ROOT / "diagnostics" / "v4w_arena_extra.py"

PREP = ROOT / "datasets" / "human_antichess_preflight" / "prepared"
V4W = ROOT / "diagnostics" / "human_only_run" / "value_pilots" / "v4w"
STATE_PATH = V4W / "loop_state.json"
DOCS = ROOT / "docs" / "SKILL_STATE_VALUE.md"

V2B_DIR = ROOT / "diagnostics" / "human_only_run" / "value_pilots" / "sfv_v2b"
V2B_MODEL = V2B_DIR / "model_data" / "sfv_v2b_seg02_iter1.pth.tar"
V2B_SIDECAR = V2B_DIR / "model_data" / "sfv_v2b_seg02_iter1.pth.tar.resume.pt"
V2B_BOUNDARY = V2B_DIR / "sfv_v2b_seg02_boundary.json"

HUMAN_DIRS = [
    PREP / "top_stratum_v2_2026-07_casefold" / "train_shards_u8",
    PREP / "top_stratum_v2_2026-08_casefold" / "train_shards_u8",
    PREP / "top_stratum_v2_2026-09_casefold" / "train_shards_u8",
    PREP / "monthly_p1_2026-07_optionB" / "train_shards_u8",
    PREP / "monthly_p1_2026-08_optionB" / "train_shards_u8",
    PREP / "monthly_p1_2026-09_optionB" / "train_shards_u8",
]
HUMAN_TOTAL = 17145534
VAL_SHARDS = PREP / "monthly_p1_2026-10_optionB" / "validation_shards_u8"
VAL_JSONL = PREP / "monthly_p1_2026-10_optionB" / "validation.jsonl.gz"
TRAIN200K_SHARDS = PREP / "monthly_p1_2026-10_optionB" / "train_shards_u8"
TRAIN200K_JSONL = PREP / "monthly_p1_2026-10_optionB" / "train.jsonl.gz"
ORACLE_CLEAN = ROOT / "diagnostics/human_only_run/value_pilots/oracle_holdout_clean/shard"
ORACLE_CLEAN_JSONL = ROOT / "diagnostics/human_only_run/value_pilots/oracle_holdout_clean/rows.jsonl.gz"
ORACLE_ALL = ROOT / "diagnostics/human_only_run/value_pilots/oracle_holdout_all/shard"
ORACLE_ALL_JSONL = ROOT / "diagnostics/human_only_run/value_pilots/oracle_holdout_all/rows.jsonl.gz"

VALUE_SCALE = "28.571428571"
POLICY_SCALE = "1.0"
KL_WEIGHT = "0.3"
PROBE_ABORT_DELTA = "0.05"
SEGMENTS = 6
STEPS_PER_SEGMENT = 5000
READS = 400
MAX_NEW_ROUNDS = 30
WALL_HOURS = 48.0
MIN_STEPS_S = 6.0
SAME_TREE_DIR = V4W / "oracle_same_tree_holdout"
SAME_TREE_SHARDS = SAME_TREE_DIR / "shard"
SAME_TREE_JSONL = SAME_TREE_DIR / "rows.jsonl.gz"


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def disk_free_gb(path=None):
    """Free GB on the output filesystem (and /mnt/c when present)."""
    if path is not None:
        return shutil.disk_usage(str(path)).free / (1024 ** 3)
    paths = [ROOT]
    if Path("/mnt/c").is_dir():
        paths.append(Path("/mnt/c"))
    return min(shutil.disk_usage(str(p)).free / (1024 ** 3) for p in paths)


def log(msg, path=None):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(line + "\n")


def run(cmd, env, logpath, timeout, cwd=None):
    logpath.parent.mkdir(parents=True, exist_ok=True)
    with open(logpath, "a") as f:
        f.write(f"$ {' '.join(str(c) for c in cmd)}\n")
        f.flush()
        try:
            p = subprocess.run([str(c) for c in cmd], env=env, stdout=f,
                               stderr=subprocess.STDOUT, timeout=timeout,
                               cwd=None if cwd is None else str(cwd))
            return p.returncode
        except subprocess.TimeoutExpired:
            f.write(f"\nTIMEOUT after {timeout}s\n")
            return 124


def tail(path, n=15):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except FileNotFoundError:
        return f"<missing {path}>"


def fatal_log_hit(path):
    """NaN/Inf loss/CUDA/OOM/process-death markers in the last 200 log lines.

    A non-finite grad norm that GradScaler skips is normal AMP recovery, not a
    hard break (the spec hard break is a NaN/Inf loss).
    """
    try:
        lines = Path(path).read_text(errors="replace").splitlines()[-200:]
    except FileNotFoundError:
        return None
    needles = ("CUDA error", "out of memory", "OutOfMemory",
               "Traceback", "Killed")
    for line in reversed(lines):
        for needle in needles:
            if needle in line:
                return line.strip()[:240]
        tokens = line.split()
        for tok in tokens:
            if tok.lower().startswith("loss="):
                val = tok.split("=", 1)[1].strip(",;")
                if val.lower() in ("nan", "inf", "+inf", "-inf"):
                    return line.strip()[:240]
    return None


# Only these log hits may stop the loop permanently (F1): NaN/Inf loss, CUDA
# error, OOM.  A bare Traceback or Killed is a crash the watchdog retries.
ALLOWED_LOG_HITS = ("CUDA error", "out of memory", "OutOfMemory",
                    "loss=nan", "loss=inf", "loss=+inf", "loss=-inf")


def allowed_log_hit(hit):
    low = (hit or "").lower()
    if "cuda" in low or "out of memory" in low or "outofmemory" in low:
        return True
    return "loss=nan" in low or "loss=inf" in low or "loss=+inf" in low or "loss=-inf" in low


class LoopStop(RuntimeError):  # noqa: N818
    """Allowed stop: sets stop_reason and stops the loop for good (F4).

    Anything else that escapes a round is a crash: main() leaves stop_reason
    unset and exits non-zero so the watchdog can restart the loop.
    """

    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.stop_reason = str(reason)
        self.detail = str(detail or reason)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def read_sidecar_steps(path):
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)
    return int(obj.get("optimizer_steps", 0))


def validate_sidecar(path):
    """Bad sidecar = HARD BREAK.  Adam moments must be present, not only a step count."""
    import torch

    p = Path(path)
    if not p.exists():
        return f"missing sidecar {p}"
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        return f"unreadable sidecar {p}: {exc}"
    opt = obj.get("optimizer_state_dict") or {}
    state = opt.get("state") or {}
    groups = opt.get("param_groups") or []
    if not state or not groups:
        return f"sidecar {p.name} has no Adam state"
    if "scaler_state_dict" not in obj:
        return f"sidecar {p.name} has no GradScaler state"
    return None


def write_phase(st, phase, k):
    """Phase marker parsed by the external watchdog."""
    st["phase"] = phase
    st["phase_started_utc"] = now()
    st["round"] = int(k)
    write_json(STATE_PATH, st)


# --------------------------------------------------------------------- state


def initial_state():
    b = load_json(V2B_BOUNDARY)
    return {
        "created_at": now(),
        "started_at": time.time(),
        "best": {
            "name": "v2b",
            "path": str(V2B_MODEL),
            "sidecar": str(V2B_SIDECAR),
            "sha256": sha256(V2B_MODEL),
            "sidecar_sha256": sha256(V2B_SIDECAR),
            "sidecar_steps": read_sidecar_steps(V2B_SIDECAR),
            "probe_ce": float(b["probe_ce"]),
            "round": 0,
        },
        "stall_count": 0,
        "degrade_streak": 0,
        "control_done": False,
        "control_pending": False,
        "oracle_enabled": True,
        "rounds": [],
        "stop_reason": None,
        "best_metrics": None,
    }


def load_state():
    if STATE_PATH.exists():
        st = load_json(STATE_PATH)
        if state_is_consistent(st):
            for key, val in (("degrade_streak", 0), ("control_done", False),
                             ("control_pending", False), ("oracle_enabled", True),
                             ("phase", "decide"), ("round", 0)):
                st.setdefault(key, val)
            return st
        raise RuntimeError("loop_state is inconsistent with BEST files; refusing to reset")
    st = initial_state()
    write_json(STATE_PATH, st)
    return st


def state_is_consistent(st):
    """Resume guard: BEST files must still hash to what the state recorded."""
    try:
        best = st["best"]
        p = Path(best["path"])
        sp = Path(best["sidecar"])
        if not p.exists() or not sp.exists():
            return False
        if sha256(p) != best["sha256"] or sha256(sp) != best["sidecar_sha256"]:
            return False
        return validate_sidecar(sp) is None
    except Exception:
        return False


# ---------------------------------------------------------------------- data


def ensure_round_data(k, logpath, control=False):
    rdir = V4W / f"round_{k}"
    marker = rdir / f"round_{k}_data.json"
    if marker.exists():
        return marker
    lock = V4W / f"round_{k}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if marker.exists():
            return marker
        env = build_env()
        cmd = [PY, DATA_BUILDER, "--round", str(k)]
        if control:
            cmd.append("--control")
        rc = run(cmd, env, logpath, timeout=7200)
        if rc != 0 or not marker.exists():
            raise RuntimeError(f"round data build failed rc={rc}; see {logpath}")
    return marker


# -------------------------------------------------------------------- training


def round_overrides(k, best, run_dir, control=False):
    top_shards = [str(run_dir / "human_top_shard")] if control else [str(run_dir / "oracle_shard")]
    return {
        "TOP_SHARDS": top_shards,
        "REPLAY_SHARDS": [str(d) for d in HUMAN_DIRS],
        "TOP_ROWS": 768000,
        "REPLAY_TOTAL": HUMAN_TOTAL,
        "REPLAY_ROWS": 6912000,
        "SEGMENTS": SEGMENTS,
        "CHUNKS_PER_SEGMENT": 2500,
        "STEPS_PER_SEGMENT": STEPS_PER_SEGMENT,
        "LR_START_STEP": 10 ** 9,
        "LR_END_STEP": 10 ** 9 + 1,
        "LR_MIN_FACTOR": 1.0,
        "RUN_DIR": str(run_dir),
        "BASE": best["path"],
        "SIDECAR": best["sidecar"],
    }


def build_env(overrides_path=None, prefix=None, kl_teacher=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if overrides_path is not None:
        env["FULL5_OVERRIDES"] = str(overrides_path)
    if prefix is not None:
        env["SFV_PREFIX"] = prefix
    env["SFV_VALUE_SCALE"] = VALUE_SCALE
    env["SFV_PER_GAME"] = "1"
    env["SFV_ALLOW_ORACLE"] = "1"
    env["SFV_POLICY_SCALE"] = POLICY_SCALE
    env["FULL5_PROBE_ABORT_DELTA"] = PROBE_ABORT_DELTA
    if kl_teacher is not None:
        env["SFV_KL_TEACHER"] = str(kl_teacher)
        env["SFV_KL_WEIGHT"] = KL_WEIGHT
    return env


def quick_value_eval(model, out, logpath):
    env = build_env()
    rc = run([PY, VALUE_EVAL, "--model", str(model), "--shards", str(VAL_SHARDS),
              "--jsonl", str(VAL_JSONL), "--rows", "20000", "--seed", "235",
              "--out", str(out)], env, logpath, timeout=1800)
    if rc != 0 or not Path(out).exists():
        return None
    return load_json(out)


def train_round(k, st, logpath, control=False):
    run_dir = V4W / f"round_{k}"
    best = st["best"]
    bad = validate_sidecar(best["sidecar"])
    if bad:
        raise LoopStop("BREAK_SIDECAR", f"bad BEST sidecar: {bad}")
    overrides_path = run_dir / "full5_overrides.json"
    write_json(overrides_path, round_overrides(k, best, run_dir, control=control))
    prefix = f"sfv_v4w_r{k}_seg"
    # Recipe: KL anchor 0.3 toward the frozen V2b teacher, not current BEST.
    env = build_env(overrides_path, prefix, kl_teacher=str(V2B_MODEL))
    base_cmd = [PY, DRIVER, "--base", best["path"], "--base-sha", best["sha256"],
                "--sidecar", best["sidecar"], "--sidecar-sha", best["sidecar_sha256"],
                "--sidecar-steps", str(best["sidecar_steps"]),
                "--expected-entry-ce", f"{best['probe_ce']:.10f}",
                "--run-dir", str(run_dir), "--disk-floor-gb", "25"]

    if not (run_dir / "full5_run_spec.json").exists():
        rc = run(base_cmd + ["--dry-run"], env, logpath, timeout=3600)
        if rc != 0:
            raise RuntimeError(f"round {k} dry-run failed rc={rc}")

    seg_metrics = []
    for seg in range(SEGMENTS):
        pause = V4W / "PAUSE"
        if pause.exists():
            raise LoopStop("PAUSED", "PAUSE file present")
        model = run_dir / "model_data" / f"{prefix}{seg:02d}_iter1.pth.tar"
        bpath = run_dir / f"{prefix}{seg:02d}_boundary.json"
        if bpath.exists() and model.exists():
            log(f"round {k} segment {seg}: checkpoint exists, skip", logpath)
        else:
            t0 = time.time()
            rc = run(base_cmd + ["--worker", "--segment", str(seg)], env,
                     logpath, timeout=3600, cwd=run_dir)
            if rc != 0:
                hit = fatal_log_hit(logpath)
                if rc == 7:
                    raise LoopStop("BREAK_PROBE",
                                   f"probe gate aborted round {k} seg {seg}: "
                                   f"{hit or 'probe CE over gate'}")
                if rc == 6 and "speed gate" in tail(logpath, 40):
                    raise LoopStop("BREAK_SPEED",
                                   f"driver speed gate round {k} seg {seg}")
                if hit and allowed_log_hit(hit):
                    raise LoopStop("BREAK_FATAL",
                                   f"seg {seg}: {hit}")
                raise RuntimeError(f"train failed round {k} seg {seg} rc={rc}; "
                                   f"tail:\n{tail(logpath, 20)}")
            if not bpath.exists():
                raise RuntimeError(f"round {k} seg {seg}: no boundary json")
            log(f"round {k} segment {seg}: trained in {time.time()-t0:.0f}s", logpath)
        b = load_json(bpath)
        qout = run_dir / f"quick_seg{seg}_val20k.json"
        q = quick_value_eval(model, qout, logpath)
        rec = {
            "segment": seg,
            "global_step": int(b.get("global_step_end", 0)),
            "probe_ce": b.get("probe_ce"),
            "clip_fraction": b.get("metrics", {}).get("clip_fraction"),
            "kl_mean": b.get("metrics", {}).get("kl_mean"),
            "steps_s": b.get("timing", {}).get("steps_s"),
            "model": str(model),
            "model_sha256": b.get("model_sha256"),
            "human_value_ce_20k": None if q is None else q.get("value_ce"),
            "mem_available_gb": round(mem_available_gb(), 2),
        }
        if b.get("timing", {}).get("steps_s") is not None and b["timing"]["steps_s"] < MIN_STEPS_S:
            raise LoopStop("BREAK_SPEED",
                           f"steps/s {b['timing']['steps_s']} < {MIN_STEPS_S} "
                           f"at round {k} seg {seg}")
        hit = fatal_log_hit(logpath)
        if hit:
            if allowed_log_hit(hit):
                raise LoopStop("BREAK_FATAL", f"fatal log line: {hit}")
            raise RuntimeError(f"crash log line: {hit}")
        seg_metrics.append(rec)
        log(f"round {k} seg {seg}: probe {rec['probe_ce']:.6f} clip "
            f"{rec['clip_fraction']:.4f} steps/s {rec['steps_s']:.2f} "
            f"hval {rec['human_value_ce_20k']} mem {rec['mem_available_gb']}GB", logpath)
        write_json(run_dir / f"train_seg{seg}.json", rec)

    first = [m["steps_s"] for m in seg_metrics[:2] if m.get("steps_s") is not None]
    if first:
        avg2 = sum(first) / len(first)
        log(f"round {k} steps/s seg0+seg1 avg={avg2:.2f} (gate {MIN_STEPS_S})", logpath)
        if avg2 < MIN_STEPS_S:
            raise LoopStop("BREAK_SPEED",
                           f"steps/s {avg2:.2f} < {MIN_STEPS_S} over seg0+seg1")

    final_model = run_dir / "model_data" / f"{prefix}{SEGMENTS-1:02d}_iter1.pth.tar"
    final_boundary = run_dir / f"{prefix}{SEGMENTS-1:02d}_boundary.json"
    final_sidecar = Path(str(final_model) + ".resume.pt")
    for p in (final_model, final_sidecar, final_boundary):
        if not p.exists():
            raise RuntimeError(f"missing round artefact {p}")
    bad = validate_sidecar(final_sidecar)
    if bad:
        raise RuntimeError(f"BREAK bad candidate sidecar: {bad}")
    return {
        "model": str(final_model),
        "sidecar": str(final_sidecar),
        "boundary": str(final_boundary),
        "sha256": sha256(final_model),
        "sidecar_sha256": sha256(final_sidecar),
        "sidecar_steps": read_sidecar_steps(final_sidecar),
        "probe_ce": float(load_json(final_boundary)["probe_ce"]),
        "segments": seg_metrics,
    }


# ----------------------------------------------------------------------- eval


def _value_eval(model, shards, jsonl, rows, out, logpath, timeout=3600):
    out = Path(out)
    if out.exists():
        return load_json(out)
    cmd = [PY, VALUE_EVAL, "--model", str(model), "--shards", str(shards),
           "--jsonl", str(jsonl), "--seed", "235", "--out", str(out)]
    if rows:
        cmd += ["--rows", str(rows)]
    rc = run(cmd, build_env(), logpath, timeout=timeout)
    if rc != 0 or not out.exists():
        raise RuntimeError(f"value eval {out.name} failed rc={rc}")
    return load_json(out)


def _pilot_eval(model, name, out, logpath):
    out = Path(out)
    if out.exists():
        return load_json(out)
    rc = run([PY, PILOT_EVAL, "--checkpoint", f"{name}={model}",
              "--out", str(out)], build_env(), logpath, timeout=7200)
    if rc != 0 or not out.exists():
        raise RuntimeError(f"pilot eval failed rc={rc}")
    return load_json(out)


def pilot_masks(pilot):
    sets = pilot.get("sets", pilot)
    name = next(iter(sets))
    return sets[name]["sets"]


def cheap_checks(k, cand, st, logpath):
    """Cheap checks first: policy CE/king, value CE, oracle CE, random arena."""
    run_dir = V4W / f"round_{k}"
    model = cand["model"]
    vals = {}
    vals["validation_100k"] = _value_eval(
        model, VAL_SHARDS, VAL_JSONL, 100000,
        run_dir / "value_validation_100k.json", logpath)
    vals["oracle_clean"] = _value_eval(
        model, ORACLE_CLEAN, ORACLE_CLEAN_JSONL, None,
        run_dir / "value_oracle_clean.json", logpath)
    vals["oracle_all"] = _value_eval(
        model, ORACLE_ALL, ORACLE_ALL_JSONL, None,
        run_dir / "value_oracle_all.json", logpath)
    vals["oracle_same_tree"] = _value_eval(
        model, SAME_TREE_SHARDS, SAME_TREE_JSONL, None,
        run_dir / "value_oracle_same_tree.json", logpath)
    vals["oracle_train20k"] = _value_eval(
        model, run_dir / "oracle_shard", run_dir / "oracle_rows.jsonl.gz", 20000,
        run_dir / "value_oracle_train20k.json", logpath)
    pilot = _pilot_eval(model, f"v4w_r{k}", run_dir / "pilot_eval.json", logpath)

    masks = pilot_masks(pilot)["validation"]["masks"]["all"]
    pce = float(masks["policy_ce_decision"])
    king = float(masks["king_top1"])

    out = run_dir / "arena_random.json"
    if not out.exists():
        rc = run([PY, ARENA_EXTRA, "--model", model, "--mode", "random",
                  "--name", f"v4w_r{k}", "--out", str(out)],
                 build_env(), logpath, timeout=5400)
        if rc != 0 or not out.exists():
            raise RuntimeError(f"random arena failed rc={rc}")
    r = load_json(out)["pairing"]
    random_res = {"wins": r["wins"], "draws": r["draws"],
                  "losses": r["losses"], "score": r["candidate_score_rate"]}

    bestm = st["best_metrics"]
    bpce = policy_ce(bestm)
    bvce = value_ce(bestm, "validation_100k")
    bking = king_top1(bestm)

    warns = []
    hard = None
    if bpce is not None and pce > bpce + 0.05:
        hard = f"policy CE {pce:.4f} > BEST {bpce:.4f} +0.05"
    elif bpce is not None and pce > bpce + 0.01:
        warns.append(f"policy_ce +{pce - bpce:.4f}")
    if bvce is not None and value_ce(vals, "validation_100k") > bvce + 0.05:
        hard = f"human value CE {value_ce(vals, 'validation_100k'):.4f} > BEST {bvce:.4f} +0.05"
    elif bvce is not None and value_ce(vals, "validation_100k") > bvce + 0.01:
        warns.append(f"value_ce +{value_ce(vals, 'validation_100k') - bvce:.4f}")
    # King top-1 is log-only.  Never a stop reason (user rule 2.1).
    king_delta = None if bking is None else king - bking
    if king_delta is not None and king_delta < -0.03:
        warns.append(f"king_top1 {king_delta:+.4f}")
    if random_res["wins"] < 90:
        hard = f"vs random wins {random_res['wins']}/100 < 90"
    if hard:
        warns.append(f"HARD: {hard}")

    return {"value": vals, "pilot": pilot, "vs_random": random_res,
            "policy_ce_validation": pce, "king_top1": king,
            "king_delta_vs_best": king_delta,
            "warns": warns, "hard_break": hard}


def _best_metrics_key(best):
    return {
        "sha256": best.get("sha256"),
        "path": best.get("path"),
        "sidecar_sha256": best.get("sidecar_sha256"),
        "sidecar_steps": best.get("sidecar_steps"),
        "probe_ce": best.get("probe_ce"),
    }


def best_metrics(st, logpath, src_dir=None):
    best = st["best"]
    cached = st.get("best_metrics")
    cache_key = _best_metrics_key(best)
    if cached and cached.get("cache_key") == cache_key:
        return cached
    base = V4W / f"baseline_{best['sha256'][:12]}"
    base.mkdir(parents=True, exist_ok=True)
    if cached and cached.get("sha256") != best["sha256"]:
        log(f"best_metrics: stale cache sha={cached.get('sha256', '?')[:12]} "
            f"for best={best['sha256'][:12]}; recomputing", logpath)
    if src_dir is not None:
        for name in ("value_validation_100k.json", "value_oracle_clean.json",
                     "value_oracle_all.json", "value_oracle_same_tree.json",
                     "pilot_eval.json"):
            src = Path(src_dir) / name
            if src.exists() and src.stat().st_size > 0:
                shutil.copyfile(src, base / name)
    tmp = {"model": best["path"], "sha256": best["sha256"],
           "cache_key": cache_key}
    vals = {}
    vals["validation_100k"] = _value_eval(
        best["path"], VAL_SHARDS, VAL_JSONL, 100000,
        base / "value_validation_100k.json", logpath)
    vals["oracle_clean"] = _value_eval(
        best["path"], ORACLE_CLEAN, ORACLE_CLEAN_JSONL, None,
        base / "value_oracle_clean.json", logpath)
    vals["oracle_all"] = _value_eval(
        best["path"], ORACLE_ALL, ORACLE_ALL_JSONL, None,
        base / "value_oracle_all.json", logpath)
    vals["oracle_same_tree"] = _value_eval(
        best["path"], SAME_TREE_SHARDS, SAME_TREE_JSONL, None,
        base / "value_oracle_same_tree.json", logpath)
    pilot = _pilot_eval(best["path"], "v2b", base / "pilot_eval.json", logpath)
    vals["pilot"] = pilot
    tmp["value"] = vals
    st["best_metrics"] = tmp
    write_json(STATE_PATH, st)
    return tmp


def policy_ce(metrics, setname="validation", mask="all"):
    metrics = metrics.get("value", metrics)
    sets = metrics["pilot"].get("sets", metrics["pilot"])
    try:
        cname = next(iter(sets))
        return float(sets[cname]["sets"][setname]["masks"][mask]["policy_ce_decision"])
    except Exception:
        return None


def value_ce(metrics, key="validation"):
    metrics = metrics.get("value", metrics)
    return float(metrics[key]["value_ce"])


def king_top1(metrics, setname="validation", mask="all"):
    metrics = metrics.get("value", metrics)
    try:
        return float(pilot_masks(metrics["pilot"])[setname]["masks"][mask]["king_top1"])
    except Exception:
        return None


# ---------------------------------------------------------------------- arena


def arena_round(k, cand, st, logpath):
    run_dir = V4W / f"round_{k}"
    best = st["best"]
    res = {}
    out = run_dir / "arena_best.json"
    if not out.exists():
        rc = run([PY, ARENA, "--model", f"v4w_r{k}={cand['model']}",
                  "--model", f"best={best['path']}",
                  "--pairing", f"v4w_r{k}:best",
                  "--openings", "150", "--reads", str(READS),
                  "--seeds-per-pair", "2",
                  "--forced-root-fast-path",
                  "--workers", "4", "--seed", "235", "--out", str(out)],
                 build_env(), logpath, timeout=10800)
        if rc != 0 or not out.exists():
            raise RuntimeError(f"arena failed rc={rc}")
    a = load_json(out)
    p = a["pairings"][0]
    res["vs_best"] = {
        "wins": p.get("wins"), "draws": p.get("draws"), "losses": p.get("losses"),
        "score": p.get("candidate_score_rate"),
        "elo": p.get("elo_estimate"), "ci": p.get("elo_ci_95_pairs"),
    }

    if k % 4 == 0:
        out = run_dir / "arena_fsf.json"
        if not out.exists():
            rc = run([PY, ARENA_EXTRA, "--model", cand["model"], "--mode", "fsf",
                      "--name", f"v4w_r{k}", "--nodes", "1000", "--out", str(out)],
                     build_env(), logpath, timeout=14400)
            if rc != 0 or not out.exists():
                raise RuntimeError(f"fsf arena failed rc={rc}")
        f = load_json(out)["pairing"]
        res["vs_fsf"] = {"wins": f["wins"], "draws": f["draws"], "losses": f["losses"],
                         "score": f["candidate_score_rate"]}
    write_json(run_dir / "arena_summary.json", res)
    return res


# -------------------------------------------------------------------- decide


def decide(k, st, checks, arena):
    if checks.get("hard_break"):
        return "BREAK", {"why": checks["hard_break"]}
    if not arena or "vs_best" not in arena:
        return "BREAK", {"why": "arena missing (cheap checks failed?)"}

    elo = arena["vs_best"]["elo"]
    ci = arena["vs_best"]["ci"]
    if elo is None or ci is None:
        return "BREAK", {"why": "arena Elo missing"}
    lo, hi = float(ci[0]), float(ci[1])
    if hi < 0:
        return "DEGRADE", {"why": f"Elo {elo:.1f} CI [{lo:.1f},{hi:.1f}] entirely below 0"}
    if float(elo) > 0:
        return "IMPROVE", {"why": f"Elo {elo:.1f} CI [{lo:.1f},{hi:.1f}]"}
    if lo <= 0 <= hi:
        return "STALL", {"why": f"Elo {elo:.1f} CI [{lo:.1f},{hi:.1f}] includes 0"}
    return "STALL", {"why": f"unexpected Elo {elo:.1f} CI [{lo:.1f},{hi:.1f}]"}


# ----------------------------------------------------------------------- main


def summary_line(k, st, rec):
    b = st["best"]
    e = rec.get("arena", {}).get("vs_best", {})
    orc = rec.get("oracle", {})
    warns = ";".join(rec.get("warns") or []) or "none"
    ci = e.get("ci")
    return (f"- v4w round {k} | steps/s {rec.get('steps_s')} | "
            f"Elo {e.get('elo')} [{ci}] | king top-1 {rec.get('king_top1')} "
            f"({rec.get('king_delta_vs_best')} vs BEST) | "
            f"policy CE {rec.get('policy_ce_validation')} | "
            f"human value CE {rec.get('value_ce_validation_100k')} | "
            f"oracle CE train {orc.get('train20k')} / same {orc.get('same_tree')} / "
            f"f3d5 {orc.get('f3d5')} / book {orc.get('book')} | "
            f"control {int(bool(rec.get('control')))} oracle {int(bool(rec.get('oracle')))} | "
            f"WARNs {warns} | {rec['decision']} | "
            f"BEST {b['name']} {b['sha256']} | stall {st['stall_count']} | "
            f"degrade {st.get('degrade_streak', 0)}")


def append_doc(line):
    DOCS.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCS, "a") as f:
        f.write(line.rstrip() + "\n")


def final_fsf(st, logpath):
    """FSF n1000 (1,600 reads, 300 games) for the final BEST; log-only."""
    best = st["best"]
    out = V4W / f"best_{best['sha256'][:12]}_arena_fsf.json"
    if out.exists():
        return
    run([PY, ARENA_EXTRA, "--model", best["path"], "--mode", "fsf",
         "--name", "best_final", "--nodes", "1000", "--out", str(out)],
        build_env(), logpath, timeout=14400)
    log(f"final BEST FSF arena -> {out}", logpath)


def next_start_round(rounds, requested=None):
    """Never rerun a finished round: resume at max(requested, last+1)."""
    resume = max((int(r.get("round", 0)) for r in rounds), default=0) + 1
    return max(requested or 0, resume)


def build_resume_candidate(k, st, logpath):
    """Rebuild a finished candidate from disk after a checks-phase stop."""
    run_dir = V4W / f"round_{k}"
    prefix = f"sfv_v4w_r{k}_seg"
    model = run_dir / "model_data" / f"{prefix}{SEGMENTS-1:02d}_iter1.pth.tar"
    sidecar = Path(str(model) + ".resume.pt")
    for p in (model, sidecar):
        if not p.exists():
            raise RuntimeError(f"resume: missing {p}")
    bad = validate_sidecar(sidecar)
    if bad:
        raise RuntimeError(f"resume: bad sidecar {bad}")
    probes = [json.loads(x) for x in
              (run_dir / "full5_probes.jsonl").read_text().splitlines()
              if x.strip()]
    probe_ce = None
    for pr in probes:
        if int(pr.get("segment", -1)) == SEGMENTS - 1:
            probe_ce = float(pr["probe_ce"])
    if probe_ce is None:
        raise RuntimeError("resume: no final-segment probe entry")
    segs = []
    for seg in range(SEGMENTS):
        p = run_dir / f"train_seg{seg}.json"
        if p.exists():
            segs.append(load_json(p))
    rate_p = run_dir / "full5_rate_1k.json"
    rate = load_json(rate_p) if rate_p.exists() else {}
    segs.append({
        "segment": SEGMENTS - 1,
        "global_step": SEGMENTS * STEPS_PER_SEGMENT,
        "probe_ce": probe_ce,
        "clip_fraction": None,
        "kl_mean": None,
        "steps_s": rate.get("steps_s"),
        "model": str(model),
        "model_sha256": sha256(model),
        "human_value_ce_20k": None,
        "mem_available_gb": round(mem_available_gb(), 2),
        "resumed_at_checks": True,
    })
    return {"model": str(model), "sidecar": str(sidecar), "boundary": None,
            "sha256": sha256(model), "sidecar_sha256": sha256(sidecar),
            "sidecar_steps": read_sidecar_steps(sidecar),
            "probe_ce": probe_ce, "segments": segs}


def resume_round_checks(k, logpath):
    """Resume a round at phase=checks without retraining (config-stop fix)."""
    st = load_state()
    st["stop_reason"] = None
    st["break_detail"] = None
    write_json(STATE_PATH, st)
    cand = build_resume_candidate(k, st, logpath)
    log(f"round {k}: RESUME at checks (no retraining) "
        f"model={cand['model']} probe={cand['probe_ce']:.6f} "
        f"sha={cand['sha256'][:12]} sidecar_steps={cand['sidecar_steps']}",
        logpath)
    control = False
    oracle_on = True
    write_phase(st, "checks", k)
    checks = {}
    arena = {}
    try:
        checks = cheap_checks(k, cand, st, logpath)
        if checks["hard_break"] is None:
            write_phase(st, "arena", k)
            arena = arena_round(k, cand, st, logpath)
        write_phase(st, "decide", k)
        decision, why = decide(k, st, checks, arena)
    except LoopStop as exc:
        st["stop_reason"] = exc.stop_reason
        st["break_detail"] = exc.detail
        write_json(STATE_PATH, st)
        log(f"STOP {exc.stop_reason}: {exc.detail}", logpath)
        return 0
    except Exception as exc:  # noqa: BLE001
        st["last_crash"] = {"at": now(),
                            "detail": f"{type(exc).__name__}: {exc}"}
        write_json(STATE_PATH, st)
        log(f"CRASH (retryable, no stop_reason): "
            f"{type(exc).__name__}: {exc}", logpath)
        return 3
    if decision == "BREAK":
        if checks.get("hard_break"):
            st["stop_reason"] = "BREAK_CE"
            st["break_detail"] = str(checks["hard_break"])
            write_json(STATE_PATH, st)
            log(f"STOP BREAK_CE: {checks['hard_break']}", logpath)
            return 0
        st["last_crash"] = {"at": now(), "detail": f"arena decision BREAK: {why}"}
        write_json(STATE_PATH, st)
        log(f"CRASH (retryable, no stop_reason): arena BREAK: {why}", logpath)
        return 3
    segs = cand["segments"]
    vals = checks.get("value", {})
    rec = {
        "round": k,
        "started_at": now(),
        "control": bool(control),
        "candidate": cand,
        "steps_s": segs[-1]["steps_s"],
        "clip_fraction": segs[-1].get("clip_fraction"),
        "kl_mean": segs[-1].get("kl_mean"),
        "policy_ce_validation": checks.get("policy_ce_validation"),
        "king_top1": checks.get("king_top1"),
        "king_delta_vs_best": checks.get("king_delta_vs_best"),
        "value_ce_validation_100k": (vals.get("validation_100k") or {}).get("value_ce"),
        "oracle": {
            "train20k": (vals.get("oracle_train20k") or {}).get("value_ce"),
            "same_tree": (vals.get("oracle_same_tree") or {}).get("value_ce"),
            "f3d5": (vals.get("oracle_all") or {}).get("value_ce"),
            "book": (vals.get("oracle_clean") or {}).get("value_ce"),
        },
        "warns": checks.get("warns", []),
        "arena": {**arena, "vs_random": checks.get("vs_random")},
        "decision": decision,
        "decision_why": why,
        "resumed_at_checks": True,
    }
    st["rounds"] = list(st["rounds"]) + [rec]
    if decision == "IMPROVE":
        nm = f"v4w_r{k}"
        st["best"] = {
            "name": nm, "path": cand["model"], "sidecar": cand["sidecar"],
            "sha256": cand["sha256"], "sidecar_sha256": cand["sidecar_sha256"],
            "sidecar_steps": cand["sidecar_steps"],
            "probe_ce": cand["probe_ce"], "round": k,
        }
        st["best_metrics"] = None
        st["stall_count"] = 0
        st["degrade_streak"] = 0
        best_metrics(st, logpath, src_dir=V4W / f"round_{k}")
    elif decision == "STALL":
        st["stall_count"] = int(st.get("stall_count", 0)) + 1
    elif decision == "DEGRADE":
        st["degrade_streak"] = int(st.get("degrade_streak", 0)) + 1
    write_json(V4W / f"round_{k}" / "decision.json",
               {"decision": decision, "why": why,
                "control": bool(control), "oracle": bool(oracle_on)})
    if decision not in ("IMPROVE", "STALL", "DEGRADE"):
        st["stop_reason"] = f"STOP_{decision}"
    write_json(STATE_PATH, st)
    append_doc(summary_line(k, st, rec))
    log(f"round {k}: {decision} ({why}) best={st['best']['name']} "
        f"stall={st['stall_count']} degrade={st.get('degrade_streak', 0)}",
        logpath)
    if decision == "STALL" and st["stall_count"] >= 2 and st.get("control_done"):
        st["stop_reason"] = "STOP_STALL"
        write_json(STATE_PATH, st)
        log("STOP after 2 stalls (control already done)", logpath)
    if st.get("degrade_streak", 0) >= 2:
        st["stop_reason"] = "STOP_DEGRADE"
        write_json(STATE_PATH, st)
        log("STOP after 2 consecutive DEGRADE rounds", logpath)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--start-round", type=int, default=None)
    ap.add_argument("--wall-hours", type=float, default=WALL_HOURS)
    ap.add_argument("--max-new-rounds", type=int, default=None,
                    help="new-round cap for this invocation (default MAX_NEW_ROUNDS)")
    ap.add_argument("--no-control", action="store_true",
                    help="never schedule a control round (F7)")
    ap.add_argument("--resume-checks", type=int, default=None,
                    help="resume round K at phase=checks without retraining")
    args = ap.parse_args(argv)
    V4W.mkdir(parents=True, exist_ok=True)
    logpath = V4W / "loop.log"
    if args.resume_checks is not None:
        return resume_round_checks(int(args.resume_checks), logpath)

    st = load_state()
    log(f"loop start: best={st['best']['name']} sha={st['best']['sha256'][:12]} "
        f"rounds_done={len(st['rounds'])} stop={st['stop_reason']}", logpath)

    if st["stop_reason"]:
        log(f"loop already stopped: {st['stop_reason']}", logpath)
        return 0

    bad = validate_sidecar(st["best"]["sidecar"])
    if bad:
        st["stop_reason"] = "BREAK_SIDECAR"
        st["break_detail"] = bad
        write_json(STATE_PATH, st)
        log(f"STOP BREAK_SIDECAR: {bad}", logpath)
        return 2

    best_metrics(st, logpath)

    start_k = next_start_round(st["rounds"], args.start_round)

    for k in range(start_k, args.max_rounds + 1):
        new_done = sum(1 for r in st["rounds"] if r["round"] >= start_k)
        cap_new = MAX_NEW_ROUNDS if args.max_new_rounds is None else int(args.max_new_rounds)
        if new_done >= cap_new:
            st["stop_reason"] = "CAP_ROUNDS"
            write_json(STATE_PATH, st)
            log(f"STOP CAP_ROUNDS ({new_done} new rounds)", logpath)
            break

        elapsed_h = (time.time() - st["started_at"]) / 3600.0
        if elapsed_h >= args.wall_hours:
            st["stop_reason"] = "CAP_TIME"
            write_json(STATE_PATH, st)
            log(f"STOP CAP_TIME after {elapsed_h:.2f}h", logpath)
            break
        if disk_free_gb() < 25.0:
            st["stop_reason"] = "CAP_DISK"
            write_json(STATE_PATH, st)
            log(f"STOP CAP_DISK free={disk_free_gb():.1f}GB", logpath)
            break
        if (V4W / "PAUSE").exists():
            st["stop_reason"] = "PAUSED"
            write_json(STATE_PATH, st)
            log("STOP PAUSED", logpath)
            break

        control = ((not args.no_control)
                   and bool(st.get("control_pending"))
                   and not bool(st.get("control_done")))
        oracle_on = (not control) and bool(st.get("oracle_enabled", True))
        log(f"=== round {k} start disk={disk_free_gb():.1f}GB "
            f"mem={mem_available_gb():.1f}GB control={int(control)} "
            f"oracle={int(oracle_on)} ===", logpath)
        log(f"round {k} recipe: policy_scale={POLICY_SCALE} "
            f"oracle_policy={0.1 if oracle_on else 0.0} "
            f"kl_weight={KL_WEIGHT} kl_teacher=v2b:{sha256(V2B_MODEL)[:12]} "
            f"value_scale={VALUE_SCALE} lambda_h human=0.035 "
            f"oracle={0.105 if oracle_on else 0.0} "
            f"legal_mass=1.0 batch=256 lr=3e-4 clip=1.0", logpath)
        checks = {}
        arena = {}
        try:
            write_phase(st, "data", k)
            ensure_round_data(k, logpath, control=not oracle_on)
            write_phase(st, "train", k)
            cand = train_round(k, st, logpath, control=not oracle_on)
            write_phase(st, "checks", k)
            checks = cheap_checks(k, cand, st, logpath)
            if checks["hard_break"] is None:
                write_phase(st, "arena", k)
                arena = arena_round(k, cand, st, logpath)
            write_phase(st, "decide", k)
            decision, why = decide(k, st, checks, arena)
        except LoopStop as exc:
            st["stop_reason"] = exc.stop_reason
            st["break_detail"] = exc.detail
            write_json(STATE_PATH, st)
            log(f"STOP {exc.stop_reason}: {exc.detail}", logpath)
            break
        except Exception as exc:  # noqa: BLE001
            # Not an allowed stop (F4): leave stop_reason unset and exit
            # non-zero so the watchdog restarts the loop with resume args.
            st["last_crash"] = {"at": now(),
                                "detail": f"{type(exc).__name__}: {exc}"}
            write_json(STATE_PATH, st)
            log(f"CRASH (retryable, no stop_reason): "
                f"{type(exc).__name__}: {exc}", logpath)
            return 3

        if decision == "BREAK":
            if checks.get("hard_break"):
                st["stop_reason"] = "BREAK_CE"
                st["break_detail"] = str(checks["hard_break"])
                write_json(STATE_PATH, st)
                log(f"STOP BREAK_CE: {checks['hard_break']}", logpath)
                break
            st["last_crash"] = {"at": now(), "detail": f"arena decision BREAK: {why}"}
            write_json(STATE_PATH, st)
            log(f"CRASH (retryable, no stop_reason): arena BREAK: {why}", logpath)
            return 3

        segs = cand["segments"]
        vals = checks.get("value", {})
        rec = {
            "round": k,
            "started_at": now(),
            "control": bool(control),
            "candidate": cand,
            "steps_s": segs[-1]["steps_s"],
            "clip_fraction": segs[-1].get("clip_fraction"),
            "kl_mean": segs[-1].get("kl_mean"),
            "policy_ce_validation": checks.get("policy_ce_validation"),
            "king_top1": checks.get("king_top1"),
            "king_delta_vs_best": checks.get("king_delta_vs_best"),
            "value_ce_validation_100k": (vals.get("validation_100k") or {}).get("value_ce"),
            "oracle": {
                "train20k": (vals.get("oracle_train20k") or {}).get("value_ce"),
                "same_tree": (vals.get("oracle_same_tree") or {}).get("value_ce"),
                "f3d5": (vals.get("oracle_all") or {}).get("value_ce"),
                "book": (vals.get("oracle_clean") or {}).get("value_ce"),
            },
            "warns": checks.get("warns", []),
            "arena": {**arena, "vs_random": checks.get("vs_random")},
            "decision": decision,
            "decision_why": why,
        }
        st["rounds"] = list(st["rounds"]) + [rec]

        if decision == "IMPROVE":
            nm = f"v4w_r{k}"
            st["best"] = {
                "name": nm, "path": cand["model"], "sidecar": cand["sidecar"],
                "sha256": cand["sha256"], "sidecar_sha256": cand["sidecar_sha256"],
                "sidecar_steps": cand["sidecar_steps"],
                "probe_ce": cand["probe_ce"], "round": k,
            }
            st["best_metrics"] = None
            st["stall_count"] = 0
            st["degrade_streak"] = 0
            best_metrics(st, logpath, src_dir=V4W / f"round_{k}")
            if control:
                st["oracle_enabled"] = False
                log("CONTROL IMPROVE: recipe oracle=false for all following rounds",
                    logpath)
        elif decision == "STALL":
            st["stall_count"] = int(st.get("stall_count", 0)) + 1
            if control:
                st["stall_count"] = 0
        elif decision == "DEGRADE":
            if not control:
                st["degrade_streak"] = int(st.get("degrade_streak", 0)) + 1
            if control:
                st["stall_count"] = 0

        if control:
            st["control_done"] = True
            st["control_pending"] = False
            log(f"control round {k} done: {decision}; oracle_enabled="
                f"{st.get('oracle_enabled')}", logpath)

        write_json(V4W / f"round_{k}" / "decision.json",
                   {"decision": decision, "why": why,
                    "control": bool(control), "oracle": bool(oracle_on)})
        if decision not in ("IMPROVE", "STALL", "DEGRADE"):
            st["stop_reason"] = f"STOP_{decision}"
        write_json(STATE_PATH, st)
        append_doc(summary_line(k, st, rec))
        log(f"round {k}: {decision} ({why}) best={st['best']['name']} "
            f"stall={st['stall_count']} degrade={st.get('degrade_streak', 0)}", logpath)

        if decision not in ("IMPROVE", "STALL", "DEGRADE"):
            log(f"STOP after {decision}", logpath)
            break
        if decision == "STALL" and st["stall_count"] >= 2:
            if not st.get("control_done"):
                st["control_pending"] = True
                write_json(STATE_PATH, st)
                log("stall_count=2 -> next round is CONTROL (oracle rows off)", logpath)
            else:
                st["stop_reason"] = "STOP_STALL"
                write_json(STATE_PATH, st)
                log("STOP after 2 stalls (control already done)", logpath)
                break
        if st.get("degrade_streak", 0) >= 2:
            st["stop_reason"] = "STOP_DEGRADE"
            write_json(STATE_PATH, st)
            log("STOP after 2 consecutive DEGRADE rounds", logpath)
            break

    if st["stop_reason"] is None:
        st["stop_reason"] = "CAP_ROUNDS"
        write_json(STATE_PATH, st)
    if not str(st["stop_reason"]).startswith(("BREAK", "PAUSED")):
        try:
            final_fsf(st, logpath)
        except Exception as exc:  # noqa: BLE001
            log(f"final FSF arena failed (log-only): {exc}", logpath)
    log(f"loop done: stop={st['stop_reason']}", logpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
