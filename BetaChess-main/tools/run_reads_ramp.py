#!/usr/bin/env python
"""Autonomous reads-ramp driver (Option B, 5 blocks x 5 iterations).

Runs the aggressive self-play reads ramp fully unattended. Each block pins
``mcts.num_reads = num_reads_start = num_reads_max`` in settings.json, runs
``python pipeline.py --games 1000 --max-positions 250000 --end-iter <end>``
(which auto-resumes from the checkpoint), verifies the block completed to the
expected iteration, and logs the block's wall + book value_accuracy rows.

  block  reads  iters        end-iter   est.
  1      600    119-123      124        ~60 min
  2      900    124-128      129        ~75 min
  3      1200   129-133      134        ~90 min
  4      1600   134-138      139        ~110 min
  5      2000   139-143      144        ~130 min
                                        ~9 h total (incl. SPRT/bench/book)

Per-block logs:   logs/reads_ramp_block{N}_stdout.log
Overview log:     logs/reads_ramp_run.log

Usage:
  python tools/run_reads_ramp.py                # run all 5 blocks
  python tools/run_reads_ramp.py --start-block 3  # resume from block 3
  python tools/run_reads_ramp.py --dry-run         # print the plan only
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)  # make `import tools.*` work when run as a script
SETTINGS = os.path.join(ROOT, "settings.json")
CHECKPOINT = os.path.join(ROOT, "training_checkpoint.json")
DASHBOARD = os.path.join(ROOT, "book_validation_dashboard.jsonl")
LOG_DIR = os.path.join(ROOT, "logs")
OVERVIEW = os.path.join(LOG_DIR, "reads_ramp_run.log")

BLOCKS = [
    (600, 124),
    (900, 129),
    (1200, 134),
    (1600, 139),
    (2000, 144),
]
GAMES = 1000
MAX_POSITIONS = 250000
BLOCK_TIMEOUT_S = 8 * 3600  # 8h safety net per reads-ramp block (2000-reads blocks run ~5.5h)

# --------------------------------------------------------------------------
# Temperature sweep mode (--sweep temp). Same driver pattern as the reads
# ramp, but one pipeline process PER ITERATION (not per arm) so the 50-min
# health timeout, retry, conicg verification, and deadline gate all apply to
# a single unambiguous unit of work. Checkpoint lineage is first-class: each
# iteration must advance training_checkpoint.json by exactly one or it is
# retried/flaggeed, never "re-runned" blindly.
# --------------------------------------------------------------------------

ITER_TIMEOUT_S = 50 * 60          # hard health limit per iteration
SLOW_ITER_WARN_S = 30 * 60      # soft warning threshold
TEMP_ITERS_PER_ARM = 3
DEADLINE_GRACE_S = 10 * 60        # let an in-flight iter finish within grace

TEMP_STAGE1_ARMS = [
    {"arm_id": "tau_0.70_moves_30", "temperature": 0.70, "temperature_moves": 30, "stage": 1},
    {"arm_id": "tau_0.80_moves_30", "temperature": 0.80, "temperature_moves": 30, "stage": 1},
    {"arm_id": "tau_0.90_moves_30", "temperature": 0.90, "temperature_moves": 30, "stage": 1},
    {"arm_id": "tau_1.00_moves_30", "temperature": 1.00, "temperature_moves": 30, "stage": 1},
    {"arm_id": "tau_1.10_moves_30", "temperature": 1.10, "temperature_moves": 30, "stage": 1},
    {"arm_id": "tau_1.20_moves_30", "temperature": 1.20, "temperature_moves": 30, "stage": 1},
    {"arm_id": "tau_1.30_moves_30", "temperature": 1.30, "temperature_moves": 30, "stage": 1},
]
TEMP_STAGE2_CONTROLS = [
    {"arm_id": "tau_1.00_moves_30_stage2", "temperature": 1.00, "temperature_moves": 30, "stage": 2, "control": True},
    {"arm_id": "prod_1.00_moves_12", "temperature": 1.00, "temperature_moves": 12, "stage": 2, "control": True},
]
TEMP_READS = 300        # reads pinned for every temp arm (start=max=300)
TEMP_GAMES = 1000
TEMP_MAX_POSITIONS = 250000

SWEEP_PLAN_PATH = os.path.join(LOG_DIR, "sweep_plan.json")
SWEEP_METRICS_PATH = os.path.join(LOG_DIR, "sweep_metrics.jsonl")
SWEEP_ARM_SUMMARIES_PATH = os.path.join(LOG_DIR, "sweep_arm_summaries.jsonl")
SWEEP_PROD_SNAPSHOT = os.path.join(LOG_DIR, "production_settings_snapshot.json")
SCREENING_DEFAULTS = [0.90, 1.10]   # deterministic fallback stage-2 candidates


def set_reads(reads: int) -> None:
    """Pin self-play reads to ``reads`` in settings.json (also lifts the
    auto-plan cap, since plan.reads_max = clamp(cap, start, max) = reads)."""
    with open(SETTINGS, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["mcts"]["num_reads"] = reads
    cfg["mcts"]["num_reads_start"] = reads
    cfg["mcts"]["num_reads_max"] = reads
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def last_completed() -> int:
    with open(CHECKPOINT, encoding="utf-8") as f:
        return int(json.load(f)["last_completed_iteration"])


def block_value_accs(start_iter: int, end_iter: int):
    """value_accuracy rows from the book dashboard for this block's OWN
    candidates (iteration start+1..end-1 -> candidates start+2..end)."""
    if not os.path.exists(DASHBOARD):
        return []
    out = []
    with open(DASHBOARD, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = row.get("ckpt", "")
            try:
                it = int(name.split("iter")[1].split(".")[0])
            except (IndexError, ValueError):
                continue
            if start_iter + 1 < it <= end_iter:
                out.append((it, row.get("value_accuracy"), row.get("win_move_top5")))
    return sorted(out)


def run_block(reads: int, end_iter: int, block_idx: int) -> None:
    start = last_completed()
    print(f"\n[ramp] BLOCK {block_idx}/5: reads={reads} iters=[{start + 1},{end_iter})", flush=True)
    set_reads(reads)
    os.makedirs(LOG_DIR, exist_ok=True)
    out_path = os.path.join(LOG_DIR, f"reads_ramp_block{block_idx}_stdout.log")
    with open(out_path, "w", encoding="utf-8") as out:
        t0 = time.time()
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",  # unbuffered stdout so the block log shows [TIME]/[BOOK] in real time
                    "pipeline.py",
                    "--games",
                    str(GAMES),
                    "--max-positions",
                    str(MAX_POSITIONS),
                    "--end-iter",
                    str(end_iter),
                ],
                cwd=ROOT,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=BLOCK_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            got = last_completed()
            msg = (
                f"[ramp] BLOCK {block_idx}: TIMED OUT after {BLOCK_TIMEOUT_S / 3600:.0f}h "
                f"(block too slow at reads={reads}); pipeline was killed. "
                f"last_completed={got} (block covers {start + 1}-{end_iter - 1}). "
                f"Resume with: python tools/run_reads_ramp.py --start-block {block_idx}"
            )
            print(msg, flush=True)
            with open(OVERVIEW, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            raise SystemExit(msg) from None
        wall_s = time.time() - t0
    expected = end_iter - 1
    got = last_completed()
    accs = block_value_accs(start, end_iter)
    ok = proc.returncode == 0 and got == expected
    summary = (
        f"[ramp] BLOCK {block_idx}: reads={reads} wall={wall_s / 60:.1f} min "
        f"exit={proc.returncode} last_completed={got} (expected {expected}) "
        f"{'OK' if ok else 'FAILED'} value_acc={[a[1] for a in accs]} win_top5={[a[2] for a in accs]}"
    )
    print(summary, flush=True)
    with open(OVERVIEW, "a", encoding="utf-8") as f:
        f.write(summary + "\n")
    if not ok:
        raise SystemExit(
            f"[ramp] block {block_idx} did not complete cleanly; fix and re-run "
            f"(--start-block {block_idx}); it resumes at iter {got + 1}. See {out_path}"
        )


# ---------------------------------------------------------------------------
# Temp-mode state: durable atomic plan, provenance, config switching
# ---------------------------------------------------------------------------


def _atomic_write_json(path: str, obj) -> None:
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".atomic.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _settings_dict() -> dict:
    with open(SETTINGS, encoding="utf-8") as f:
        return json.load(f)


def _settings_file_sha() -> str:
    with open(SETTINGS, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0:
            return out.stdout.strip()[:12]
    except Exception:
        pass
    return "unknown"


def _provenance(prod_sha: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k.startswith(("CUDA", "BETACHESS_"))}
    return {
        "launch_mode": "driver",
        "command_sha256": hashlib.sha256(" ".join(sys.argv).encode()).hexdigest()[:16],
        "python_executable": sys.executable,
        "cwd": os.getcwd(),
        "git_sha": _git_sha(),
        "settings_sha256": prod_sha,
        "env_overrides": env,
        "stdout_capture": "file_tee",
        "parent_pid": os.getppid(),
    }


def _snapshot_production() -> dict:
    cfg = _settings_dict()
    _atomic_write_json(SWEEP_PROD_SNAPSHOT, cfg)
    return cfg


def _restore_production(dry: bool = False) -> None:
    if not os.path.exists(SWEEP_PROD_SNAPSHOT):
        return
    with open(SWEEP_PROD_SNAPSHOT, encoding="utf-8") as f:
        cfg = json.load(f)
    if not dry:
        _atomic_write_json(SETTINGS, cfg)
    print(f"[sweep] production settings restored (sha={_settings_file_sha()})", flush=True)


def _apply_arm_config(arm: dict, reads: int = TEMP_READS) -> str:
    cfg = _settings_dict()
    m = cfg.setdefault("mcts", {})
    m["self_play_temperature"] = float(arm["temperature"])
    m["temperature_moves"] = int(arm["temperature_moves"])
    m["num_reads"] = int(reads)
    m["num_reads_start"] = int(reads)
    m["num_reads_max"] = int(reads)
    _atomic_write_json(SETTINGS, cfg)
    sha = _settings_file_sha()
    print(
        f"[sweep] arm {arm['arm_id']}: tau={arm['temperature']} moves={arm['temperature_moves']} "
        f"reads={reads} settings_sha={sha}",
        flush=True,
    )
    return sha


def _verify_arm_settings(arm: dict) -> tuple[bool, str]:
    m = _settings_dict().get("mcts", {})
    ok = abs(float(m.get("self_play_temperature", -1.0)) - float(arm["temperature"])) < 1e-9
    reason = None
    if not ok:
        reason = f"temperature {m.get('self_play_temperature')} != {arm['temperature']}"
    if ok and int(m.get("temperature_moves", -1)) != int(arm["temperature_moves"]):
        ok = False
        reason = f"temperature_moves {m.get('temperature_moves')} != {arm['temperature_moves']}"
    if ok and int(m.get("num_reads_max", -1)) != TEMP_READS:
        ok = False
        reason = f"num_reads_max {m.get('num_reads_max')} != {TEMP_READS}"
    return ok, reason


def _sweep_log(line: str) -> None:
    print(line, flush=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "temp_sweep_run.log"), "a", encoding="utf-8") as f:
        f.write(f"[{_now_utc()}] {line}\n")


def _last_completed() -> int:
    if not os.path.exists(CHECKPOINT):
        return -1
    with open(CHECKPOINT, encoding="utf-8") as f:
        return int(json.load(f).get("last_completed_iteration", -1))


def _ckpt_name(iteration: int) -> str:
    return f"current_net_b8c128_iter{iteration}.pth.tar"


# ---------------------------------------------------------------------------
# Plan / metrics ledger
# ---------------------------------------------------------------------------


def _load_plan() -> dict | None:
    if os.path.exists(SWEEP_PLAN_PATH):
        with open(SWEEP_PLAN_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


def _new_plan(start_iter: int, deadline_min: int, target_min: int) -> dict:
    now = time.time()
    prod = _snapshot_production()
    prod_sha = _settings_file_sha()

    def _iso(epoch: float) -> str:
        return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    plan: dict = {
        "schema_version": 1,
        "sweep_id": f"temp_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "mode": "temp",
        "git_sha": _git_sha(),
        "settings_sha256": prod_sha,
        "started_at_utc": _iso(now),
        "deadline_utc": _iso(now + (deadline_min or 660) * 60),
        "target_utc": _iso(now + (target_min or 480) * 60),
        "deadline_epoch": now + (deadline_min or 660) * 60,
        "target_epoch": now + (target_min or 480) * 60,
        "provenance": _provenance(prod_sha),
        "start_iteration": start_iter,
        "next_iteration": start_iter,
        "iteration_wall_s": [],
        "crossed_target": False,
        "arms": [],
        "stage2_appended": False,
        "status": "running",
        "prod_snapshot_sha256": prod_sha,
        "_prod_snapshot_used": prod,
    }
    base = start_iter
    for arm in TEMP_STAGE1_ARMS:
        created = dict(arm)
        created["iterations"] = [base, base + 1, base + 2]
        created["completed"] = []
        created["status"] = "planned"
        plan["arms"].append(created)
        base += 3
    return plan


def _save_plan(plan: dict) -> None:
    _atomic_write_json(SWEEP_PLAN_PATH, plan)


def _append_metrics(record: dict) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(SWEEP_METRICS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def _append_arm_summary(summary: dict) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(SWEEP_ARM_SUMMARIES_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, sort_keys=True) + "\n")


def _current_unit(plan: dict) -> tuple:
    nxt = int(plan["next_iteration"])
    for i, arm in enumerate(plan["arms"]):
        iters = arm.get("iterations", [])
        if nxt in iters:
            return i, iters.index(nxt)
    return None, None


def _ckpt_epoch() -> float:
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT, encoding="utf-8") as f:
            return float(json.load(f).get("timestamp", 0.0))
    return 0.0


# ---------------------------------------------------------------------------
# One-iteration runner (Popen + poll + SLOW_ITER + timeout + kill tree)
# ---------------------------------------------------------------------------


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        import psutil

        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except Exception:
                    pass
            parent.kill()
        except Exception:
            pass
    except ImportError:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            try:
                proc.kill()
            except Exception:
                pass
    for _ in range(20):
        if proc.poll() is not None:
            break
        time.sleep(0.5)


def _run_one_iteration(arm: dict, iteration: int, log_path: str, settings_sha: str) -> dict:
    cmd = [
        sys.executable,
        "-u",
        "pipeline.py",
        "--games",
        str(TEMP_GAMES),
        "--max-positions",
        str(TEMP_MAX_POSITIONS),
        "--end-iter",
        str(iteration + 1),
    ]
    t0 = time.time()
    attempt_info: dict = {"attempts": 0, "slowed": False, "exit_code": None, "timeout": False}
    with open(log_path, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        while True:
            time.sleep(20)
            elapsed = time.time() - t0
            if proc.poll() is not None:
                break
            if not attempt_info["slowed"] and elapsed >= SLOW_ITER_WARN_S:
                attempt_info["slowed"] = True
                _sweep_log(
                    f"[SLOW_ITER] iter={iteration} target={iteration + 1} elapsed={elapsed / 60:.1f}min "
                    f"last_completed={_last_completed()} ckpt_epoch={_ckpt_epoch():.0f}"
                )
            if elapsed >= ITER_TIMEOUT_S:
                attempt_info["timeout"] = True
                _sweep_log(
                    f"[TIMEOUT] iter={iteration} after {elapsed / 60:.1f}min; killing process tree"
                )
                _kill_process_tree(proc)
                break
        attempt_info["exit_code"] = proc.returncode
        attempt_info["attempts"] += 1
    elapsed_s = time.time() - t0
    ok = attempt_info["exit_code"] == 0 and _last_completed() >= iteration
    if not ok:
        _sweep_log(
            f"[ITER-FAIL] iter={iteration} exit={attempt_info['exit_code']} "
            f"last_completed={_last_completed()} timeout={attempt_info['timeout']}"
        )
    return {
        "started_at_utc": _now_utc(),
        "elapsed_s": elapsed_s,
        "exit_code": attempt_info["exit_code"],
        "timeout": attempt_info["timeout"],
        "slowed": attempt_info["slowed"],
        "ok": ok,
        "settings_sha": settings_sha,
    }


# ---------------------------------------------------------------------------
# Metrics harvesters (append-only JSONLs; null-with-reason semantics)
# ---------------------------------------------------------------------------

SEARCH_Q_PATH = os.path.join(ROOT, "search_quality_dashboard.jsonl")
LIFECYCLE_PATH = os.path.join(ROOT, "training_lifecycle.jsonl")
DATASETS_DIR = os.path.join(ROOT, "datasets")


def _iter_jsonl(path: str):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def _load_lifecycle_row(iteration: int) -> dict | None:
    rows = [r for r in _iter_jsonl(LIFECYCLE_PATH) if int(r.get("iteration", -1)) == iteration]
    return rows[-1] if rows else None


def _load_book_row(candidate_iter: int) -> dict | None:
    want = _ckpt_name(candidate_iter)
    rows = [r for r in _iter_jsonl(DASHBOARD) if r.get("ckpt") == want]
    if not rows:
        rows = [
            r for r in _iter_jsonl(DASHBOARD)
            if r.get("ckpt", "").endswith(f"iter{candidate_iter}.pth.tar")
        ]
    return rows[-1] if rows else None


def _load_search_quality(candidate_hash: str | None) -> dict:
    empty = {
        "rows": 0, "reason": None, "policy_ce": None, "policy_kl": None,
        "top1_overlap": None, "top5_overlap": None, "legal_mass_min": None,
    }
    if not candidate_hash:
        empty["reason"] = "no candidate hash"
        return empty
    rows = [r for r in _iter_jsonl(SEARCH_Q_PATH) if r.get("candidate_checkpoint_hash") == candidate_hash]
    if not rows:
        empty["reason"] = "no rows for hash"
        return empty
    ces = [r["policy_ce"] for r in rows if r.get("policy_ce") is not None]
    kls = [r["policy_kl"] for r in rows if r.get("policy_kl") is not None]
    masses = [r["legal_policy_mass"] for r in rows if r.get("legal_policy_mass") is not None]
    dec = [r for r in rows if r.get("sub_suite") == "decision_critical"]
    t1 = [r["top1_overlap"] for r in dec if r.get("top1_overlap") is not None]
    t5 = [r["top5_overlap"] for r in dec if r.get("top5_overlap") is not None]
    return {
        "rows": len(rows),
        "reason": None,
        "policy_ce": float(statistics.fmean(ces)) if ces else None,
        "policy_kl": float(statistics.fmean(kls)) if kls else None,
        "top1_overlap": float(statistics.fmean(t1)) if t1 else None,
        "top5_overlap": float(statistics.fmean(t5)) if t5 else None,
        "legal_mass_min": float(min(masses)) if masses else None,
    }


def _gate_report_for(iteration: int) -> dict | None:
    from tools.quality_gate_report import build_report, load_records

    d = os.path.join(DATASETS_DIR, f"iter{iteration}")
    records = load_records(d)
    if not records:
        return {"attempted_games": 0, "reason": f"no gate records in {d}"}
    rep = build_report(records, prefix_plies=8, top_k=10)
    rep["attempted_games"] = len(records)
    return rep


def _harvest(plan: dict, arm: dict, iteration: int, run_info: dict) -> dict:
    record = {
        "sweep_id": plan["sweep_id"],
        "arm_id": arm["arm_id"],
        "temperature": arm["temperature"],
        "temperature_moves": arm["temperature_moves"],
        "stage": arm.get("stage"),
        "pipeline_iteration": iteration,
        "started_at_utc": run_info["started_at_utc"],
        "elapsed_s": round(run_info["elapsed_s"], 1),
        "exit_code": run_info["exit_code"],
        "timeout": run_info["timeout"],
        "slowed": run_info["slowed"],
        "ok": run_info["ok"],
        "settings_sha": run_info["settings_sha"],
        "git_sha": plan["git_sha"],
    }
    lc = _load_lifecycle_row(iteration)
    record["lifecycle"] = lc if lc else {"missing_reason": "no lifecycle row"}
    cand_hash = (lc or {}).get("candidate_output_hash")
    record["candidate_hash"] = cand_hash
    book = _load_book_row(iteration + 1)
    if book:
        for k in ("n_positions", "value_accuracy", "win_move_top1", "win_move_top5"):
            record[k] = book.get(k)
    else:
        for k in ("n_positions", "value_accuracy", "win_move_top1", "win_move_top5"):
            record[k] = None
        record["book_missing_reason"] = f"no book row for {_ckpt_name(iteration + 1)}"
    sq = _load_search_quality(cand_hash)
    record["search_rows"] = sq["rows"]
    record["policy_ce"] = sq["policy_ce"]
    record["policy_kl"] = sq["policy_kl"]
    record["decision_top1_overlap"] = sq["top1_overlap"]
    record["decision_top5_overlap"] = sq["top5_overlap"]
    record["legal_policy_mass_min"] = sq["legal_mass_min"]
    gate = _gate_report_for(iteration)
    record["gate_expected_games"] = TEMP_GAMES
    if gate and gate.get("attempted_games"):
        record["gate_attempted_games"] = gate["attempted_games"]
        record["gate_early_threefold16"] = gate.get("early_threefold_rates", {}).get("rate_ply16")
        record["gate_fraction_top_prefixes"] = (
            gate.get("repeated_prefix_concentration", {}).get("fraction_in_top_prefixes")
        )
        record["gate_mean_gamelength"] = (gate.get("game_length_plies") or {}).get("mean")
    else:
        record["gate_attempted_games"] = 0
        record["gate_early_threefold16"] = None
        record["gate_fraction_top_prefixes"] = None
        record["gate_mean_gamelength"] = None
        record["gate_missing_reason"] = (gate or {}).get("reason", "no gate records")
    return record


# ---------------------------------------------------------------------------
# Arm summaries / stage-2 selection (pre-registered deterministic rules)
# ---------------------------------------------------------------------------


def _load_metrics(arm_id: str) -> list[dict]:
    return [r for r in _iter_jsonl(SWEEP_METRICS_PATH) if r.get("arm_id") == arm_id]


def _load_arm_summaries() -> list[dict]:
    return list(_iter_jsonl(SWEEP_ARM_SUMMARIES_PATH))


def _fmean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(statistics.fmean(vals)) if vals else None


def _policy_guardrail(records: list[dict]) -> dict:
    ce = _fmean([r.get("policy_ce") for r in records])
    kl = _fmean([r.get("policy_kl") for r in records])
    masses = [
        r.get("legal_policy_mass_min")
        for r in records
        if r.get("legal_policy_mass_min") is not None
    ]
    mass_min = min(masses) if masses else None
    ok = True
    reasons = []
    if ce is None or kl is None:
        ok = False
        reasons.append("no search-quality rows (policy CE/KL unavailable)")
    if mass_min is not None and abs(mass_min - 1.0) > 1e-6:
        ok = False
        reasons.append(f"legal-policy-mass {mass_min} outside 1e-6 tolerance")
    return {"ok": ok, "reasons": reasons, "policy_ce_mean": ce, "policy_kl_mean": kl,
            "legal_mass_min": mass_min}


def _build_arm_summary(arm: dict) -> dict:
    records = _load_metrics(arm["arm_id"])
    iters = [r["pipeline_iteration"] for r in records]
    gate_records = []
    for it in iters:
        d = os.path.join(DATASETS_DIR, f"iter{it}")
        from tools.quality_gate_report import load_records

        gate_records.extend(load_records(d))
    gate_report = None
    if gate_records:
        from tools.quality_gate_report import build_report

        gate_report = build_report(gate_records, prefix_plies=8, top_k=10)
    expected_games = len(iters) * TEMP_GAMES
    observed_games = (gate_report or {}).get("attempted_games", 0)
    coverage = observed_games / expected_games if expected_games else 0.0
    guard = _policy_guardrail(records)
    early16 = None
    frac_prefix = None
    if gate_report:
        early16 = gate_report.get("early_threefold_rates", {}).get("rate_ply16")
        frac_prefix = gate_report.get("repeated_prefix_concentration", {}).get("fraction_in_top_prefixes")
    return {
        "sweep_id": records[0].get("sweep_id") if records else None,
        "arm_id": arm["arm_id"],
        "temperature": arm["temperature"],
        "temperature_moves": arm["temperature_moves"],
        "stage": arm.get("stage"),
        "control": bool(arm.get("control")),
        "pipeline_iterations": iters,
        "n_records": len(records),
        "mean_elapsed_s": _fmean([r.get("elapsed_s") for r in records]),
        "value_accuracy_mean": _fmean([r.get("value_accuracy") for r in records]),
        "win_top1_mean": _fmean([r.get("win_move_top1") for r in records]),
        "win_top5_mean": _fmean([r.get("win_move_top5") for r in records]),
        "policy_ce_mean": guard["policy_ce_mean"],
        "policy_kl_mean": guard["policy_kl_mean"],
        "legal_mass_min": guard["legal_mass_min"],
        "policy_guardrail_ok": guard["ok"],
        "policy_guardrail_reasons": guard["reasons"],
        "early_threefold16": early16,
        "fraction_in_top_prefixes": frac_prefix,
        "attempted_games": observed_games,
        "expected_games": expected_games,
        "coverage": coverage,
    }


def _passes_screening(summary: dict, ctrl: dict) -> bool:
    if summary["coverage"] < 0.999:
        return False
    if not summary["policy_guardrail_ok"]:
        return False
    if summary["value_accuracy_mean"] is None or ctrl["value_accuracy_mean"] is None:
        return False
    if summary["value_accuracy_mean"] < ctrl["value_accuracy_mean"] - 0.04:
        return False
    if summary["win_top5_mean"] < ctrl["win_top5_mean"] - 0.04:
        return False
    if summary["early_threefold16"] is None or ctrl["early_threefold16"] is None:
        return False
    if summary["early_threefold16"] >= ctrl["early_threefold16"]:
        return False
    return True


def _append_stage2_arms(plan: dict) -> None:
    base2 = plan["start_iteration"] + len(TEMP_STAGE1_ARMS) * TEMP_ITERS_PER_ARM
    summaries = {s["arm_id"]: s for s in _load_arm_summaries()}
    ctrl = summaries.get("tau_1.00_moves_30")
    candidates: list[dict] = []
    if ctrl is None:
        for tau in SCREENING_DEFAULTS:
            candidates.append({
                "arm_id": f"cand_tau_{tau:.2f}_moves_30", "temperature": tau,
                "temperature_moves": 30, "stage": 2, "is_candidate": True,
                "selection_reason": "control missing (default probe)",
            })
    else:
        survivors = []
        for arm in TEMP_STAGE1_ARMS:
            if arm["arm_id"] == "tau_1.00_moves_30":
                continue
            s = summaries.get(arm["arm_id"])
            if s is not None and _passes_screening(s, ctrl):
                survivors.append(s)
        survivors.sort(key=lambda s: (s["early_threefold16"], -s["value_accuracy_mean"]))
        for s in survivors[:2]:
            candidates.append({
                "arm_id": f"cand_{s['arm_id']}", "temperature": s["temperature"],
                "temperature_moves": 30, "stage": 2, "is_candidate": True,
                "selection_reason": "screened",
            })
        for tau in SCREENING_DEFAULTS:
            if len(candidates) >= 2:
                break
            if any(abs(c["temperature"] - tau) < 1e-9 for c in candidates):
                continue
            candidates.append({
                "arm_id": f"cand_tau_{tau:.2f}_moves_30", "temperature": tau,
                "temperature_moves": 30, "stage": 2, "is_candidate": True,
                "selection_reason": "fallback probe (<2 screening survivors)",
            })
    stage2 = candidates + [dict(a) for a in TEMP_STAGE2_CONTROLS]
    for j, arm in enumerate(stage2):
        arm["iterations"] = [base2 + 3 * j, base2 + 3 * j + 1, base2 + 3 * j + 2]
        arm["completed"] = []
        arm["status"] = "planned"
        plan["arms"].append(arm)
    plan["stage2_appended"] = True
    _sweep_log(f"[STAGE2] selection: {[a['arm_id'] for a in stage2]}")


def _may_start_iter(plan: dict) -> bool:
    now = time.time()
    if now >= plan["deadline_epoch"]:
        _sweep_log("[DEADLINE] hard deadline reached; not starting further iterations")
        return False
    remaining = sum(TEMP_ITERS_PER_ARM - len(a["completed"]) for a in plan["arms"]
                    if a["status"] in ("planned", "running"))
    if remaining <= 0:
        return True
    vals = list(plan["iteration_wall_s"])
    est = 20 * 60.0
    if len(vals) >= 3:
        est = max(float(statistics.median(vals)), statistics.quantiles(vals, n=4)[2])
    if now + est * remaining + 15 * 60 > plan["deadline_epoch"]:
        _sweep_log(
            f"[DEADLINE] projected finish {now + est * remaining + 900:.0f} exceeds "
            f"deadline {plan['deadline_epoch']:.0f}; stopping"
        )
        return False
    return True


def _run_temp_sweep(args) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    plan = _load_plan()
    start = args.start_iter if args.start_iter is not None else _last_completed() + 1
    if plan is None:
        plan = _new_plan(start, args.deadline_minutes, args.target_minutes)
        _save_plan(plan)
    elif plan.get("mode") != "temp":
        raise SystemExit("existing sweep_plan.json is not mode=temp; remove it to start fresh")
    _sweep_log(f"[sweep] begin {plan['sweep_id']} start_iter={plan['start_iteration']} "
               f"deadline={plan['deadline_utc']} target={plan['target_utc']}")
    try:
        while True:
            unit = _current_unit(plan)
            if unit[0] is None:
                break
            arm_i, ordinal = unit
            arm = plan["arms"][arm_i]
            iteration = arm["iterations"][ordinal]
            if not _may_start_iter(plan):
                plan["status"] = "deadline_stopped"
                break
            if time.time() >= plan["target_epoch"] and not plan["crossed_target"]:
                plan["crossed_target"] = True
                _sweep_log(
                    "[TARGET_WINDOW_EXCEEDED] preferred 8h target passed; continuing toward "
                    f"{TEMP_ITERS_PER_ARM}-iter protocol until hard deadline"
                )
            settings_sha = _apply_arm_config(arm)
            ok, reason = _verify_arm_settings(arm)
            if not ok:
                raise RuntimeError(f"arm config verify failed: {reason}")
            log_path = os.path.join(LOG_DIR, f"temp_sweep_iter{iteration}_stdout.log")
            _sweep_log(f"[ITER] arm={arm['arm_id']} iter={iteration} reads={TEMP_READS} ")
            run_info = _run_one_iteration(arm, iteration, log_path, settings_sha)
            attempts = 1
            if not run_info["ok"]:
                attempts = 2
                _sweep_log(f"[RETRY] iter={iteration} second attempt")
                run_info = _run_one_iteration(arm, iteration, log_path, settings_sha)
            run_info["attempts"] = attempts
            record = _harvest(plan, arm, iteration, run_info)
            _append_metrics(record)
            plan["iteration_wall_s"].append(record.get("elapsed_s") or 0.0)
            if run_info["ok"]:
                arm["completed"].append(iteration)
                arm["status"] = "running"
            else:
                arm["status"] = "failed"
                _sweep_log(f"[ARM-FAIL] {arm['arm_id']} failed at iter {iteration}")
            plan["next_iteration"] = iteration + 1
            if len(arm["completed"]) >= TEMP_ITERS_PER_ARM:
                arm["status"] = "completed"
                _append_arm_summary(_build_arm_summary(arm))
                _sweep_log(f"[ARM_PROGRESS] {arm['arm_id']} completed "
                           f"(iters {arm['completed']})")
            stage1_done = all(a.get("stage") == 1 for a in plan["arms"]) and all(
                a["status"] in ("completed", "failed") for a in plan["arms"]
            )
            if stage1_done and not plan["stage2_appended"]:
                _append_stage2_arms(plan)
            _save_plan(plan)
        if plan.get("status") != "deadline_stopped":
            plan["status"] = "finished" if not plan["stage2_appended"] or \
                all(a["status"] in ("completed", "failed", "planned") for a in plan["arms"]) else "finished"
        _save_plan(plan)
    finally:
        _restore_production()
        _sweep_log(f"[sweep] FINISHED status={plan['status']} last_completed={_last_completed()}")


def _temp_self_test() -> int:
    sha_before = _settings_file_sha()
    _snapshot_production()
    arm = TEMP_STAGE1_ARMS[-1]
    _apply_arm_config(arm)
    ok1, reason1 = _verify_arm_settings(arm)
    _restore_production()
    sha_after = _settings_file_sha()
    ok2 = sha_before == sha_after
    ok3, reason3 = _verify_arm_settings(arm)
    print(f"[self-test] apply+verify={ok1} ({reason1}) restore_sha_matches={ok2} "
          f"post_restore_independent={not ok3} ({reason3})", flush=True)
    return 0 if (ok1 and ok2 and not ok3) else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", choices=["reads", "temp"], default="reads",
                    help="reads: original 5-block reads ramp; temp: temperature sweep")
    ap.add_argument("--start-block", type=int, default=1, help="reads mode: resume from this block (1-5)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without running")
    ap.add_argument("--start-iter", type=int, default=None,
                    help="temp mode: first pipeline iteration (default: checkpoint+1)")
    ap.add_argument("--deadline-minutes", type=int, default=660,
                    help="temp mode: hard no-new-iteration deadline (default 660 = 11h)")
    ap.add_argument("--target-minutes", type=int, default=480,
                    help="temp mode: preferred completion target (default 480 = 8h, soft)")
    ap.add_argument("--self-test", action="store_true",
                    help="temp mode: run the config round-trip self-test and exit")
    args = ap.parse_args()

    if args.sweep == "temp":
        if args.self_test:
            sys.exit(_temp_self_test())
        if args.dry_run:
            print(f"[sweep] TEMP SWEEP PLAN (last_completed={last_completed()})")
            base = (args.start_iter if args.start_iter is not None else last_completed() + 1)
            for arm in TEMP_STAGE1_ARMS:
                print(f"  stage1 {arm['arm_id']}: iters "
                      f"[{base},{base + TEMP_ITERS_PER_ARM}) tau={arm['temperature']} "
                      f"moves={arm['temperature_moves']} reads={TEMP_READS}")
                base += TEMP_ITERS_PER_ARM
            print(f"  stage2 (after screening): top-2 candidates + both controls, "
                  f"{TEMP_ITERS_PER_ARM} iters each, iters [{base},{base + 4 * TEMP_ITERS_PER_ARM})")
            print("  deadline=660min (hard) / target=480min (soft); 50min per-iteration timeout; 1 retry")
            return
        _run_temp_sweep(args)
        return

    print(f"[ramp] current last_completed = {last_completed()} (next block 1 starts at iter 119)")
    for i, (reads, end_iter) in enumerate(BLOCKS, start=1):
        if i < args.start_block:
            continue
        start = last_completed()
        print(f"[ramp]   block {i}: reads={reads} -> pipeline.py --games {GAMES} "
              f"--max-positions {MAX_POSITIONS} --end-iter {end_iter}  (iters [{start + 1},{end_iter}))")
        if not args.dry_run:
            run_block(reads, end_iter, i)
    if args.dry_run:
        print("[ramp] dry-run complete — no changes made.")
    else:
        print("\n[ramp] ramp finished. Ready for diagnostics (book value_accuracy + bench per block).")


if __name__ == "__main__":
    main()
