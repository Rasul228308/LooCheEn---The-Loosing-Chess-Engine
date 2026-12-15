"""V4W session fixes F1-F12: stop gate, probe gate, grad skips, crashes,
baseline cache, forced-root arena fast path, watchdog checks.

Every number here is asserted from code, not guessed:
F1 allowed stops, F2 FULL5_PROBE_ABORT_DELTA, F3 grad-skip WARN only,
F4 crash != stop, F5 phase transitions, F6b arena fast path, F8 baseline
cache per BEST, F9 --start-round, F11 watchdog dry-run verdicts.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diagnostics"))

import v4w_loop as loop_mod  # noqa: E402


def _state(**kw):
    st = {
        "best": {"name": "v4w_r5", "path": "p.pth", "sidecar": "s.pt",
                 "sha256": "a" * 64, "sidecar_sha256": "b" * 64,
                 "sidecar_steps": 5000, "probe_ce": 1.41, "round": 5},
        "rounds": [],
        "started_at": time.time(),
        "stop_reason": None,
        "control_pending": False,
        "control_done": False,
        "oracle_enabled": True,
        "stall_count": 0,
        "degrade_streak": 0,
    }
    st.update(kw)
    return st


# ---------------------------------------------------------------- F1 / F4


def test_allowed_log_hit_only_nan_cuda_oom():
    assert loop_mod.allowed_log_hit("CUDA error: device-side assert")
    assert loop_mod.allowed_log_hit("torch.OutOfMemoryError: out of memory")
    assert loop_mod.allowed_log_hit("[human] step=5 loss=nan policy=0.5")
    assert loop_mod.allowed_log_hit("[human] step=5 loss=inf policy=0.5")
    assert not loop_mod.allowed_log_hit("Traceback (most recent call last)")
    assert not loop_mod.allowed_log_hit("Killed")


def test_loopstop_carries_reason():
    exc = loop_mod.LoopStop("BREAK_SPEED", "steps/s 5 < 6")
    assert exc.stop_reason == "BREAK_SPEED"
    assert "5 < 6" in exc.detail


def test_crash_leaves_stop_reason_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    monkeypatch.setattr(loop_mod, "load_state", lambda: _state())
    monkeypatch.setattr(loop_mod, "validate_sidecar", lambda p: None)
    monkeypatch.setattr(loop_mod, "best_metrics", lambda *a, **k: None)

    def boom(*a, **k):
        raise RuntimeError("boom from ensure_round_data")

    monkeypatch.setattr(loop_mod, "ensure_round_data", boom)
    rc = loop_mod.main(["--max-new-rounds", "3", "--no-control"])
    st = json.loads((tmp_path / "loop_state.json").read_text())
    assert rc == 3
    assert st["stop_reason"] is None
    assert "boom" in st["last_crash"]["detail"]


def test_allowed_stop_sets_stop_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    monkeypatch.setattr(loop_mod, "load_state", lambda: _state())
    monkeypatch.setattr(loop_mod, "validate_sidecar", lambda p: None)
    monkeypatch.setattr(loop_mod, "best_metrics", lambda *a, **k: None)

    def stop(*a, **k):
        raise loop_mod.LoopStop("BREAK_SIDECAR", "bad sidecar")

    monkeypatch.setattr(loop_mod, "ensure_round_data", stop)
    rc = loop_mod.main(["--max-new-rounds", "3", "--no-control"])
    st = json.loads((tmp_path / "loop_state.json").read_text())
    assert rc == 0
    assert st["stop_reason"] == "BREAK_SIDECAR"
    assert "last_crash" not in st


# -------------------------------------------------------------------- F2


def test_probe_abort_delta_default_and_override(monkeypatch):
    monkeypatch.delenv("FULL5_PROBE_ABORT_DELTA", raising=False)
    if "full_run5_driver" in sys.modules:
        mod = importlib.reload(sys.modules["full_run5_driver"])
    else:
        mod = importlib.import_module("full_run5_driver")
    assert mod.PROBE_ABORT_DELTA == 0.01

    monkeypatch.setenv("FULL5_PROBE_ABORT_DELTA", "0.05")
    mod = importlib.reload(mod)
    assert mod.PROBE_ABORT_DELTA == 0.05
    monkeypatch.delenv("FULL5_PROBE_ABORT_DELTA", raising=False)
    importlib.reload(mod)


# -------------------------------------------------------------------- F3


def test_grad_skip_is_counted_never_fatal():
    src = (ROOT / "beta_chess" / "trainer.py").read_text()
    assert "_grad_skips += 1" in src
    assert "[grad-skip] steps=" in src
    assert "grad_skips" in src and "grad_skip_frac" in src
    # The old fatal raise on a run of non-finite grad norms is gone.
    assert "consecutive non-finite grad norms" not in src


# -------------------------------------------------------------------- F5


def test_phase_transitions_written(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    st = {"best": {"name": "x"}}
    for phase in ("data", "train", "checks", "arena", "decide"):
        loop_mod.write_phase(st, phase, 7)
        on_disk = json.loads((tmp_path / "loop_state.json").read_text())
        assert on_disk["phase"] == phase
        assert on_disk["round"] == 7
        assert on_disk["phase_started_utc"].endswith("Z")


# ------------------------------------------------------------------- F6b


def test_forced_root_fast_path_zero_reads(monkeypatch):
    import chess

    import evaluation.arena as arena

    fen = "rnbqkbnr/pppp1ppp/8/4p3/6P1/N7/PPPPPP1P/R1BQKBNR b - - 0 2"
    board = chess.variant.AntichessBoard(fen=fen)
    only = [m.uci() for m in board.legal_moves]
    assert len(only) == 1

    def must_not_search(*a, **k):
        raise AssertionError("UCT_search called on a 1-legal-move root")

    monkeypatch.setattr(arena, "UCT_search", must_not_search)
    stats = {}
    _res, moves, _term = arena.play_eval_game(
        None, None, num_reads=400, max_fullmoves=2,
        start_board=board, stats_out=stats, forced_root_fast_path=True)
    assert moves[0] == only[0]
    assert stats["black"]["forced_root_shortcuts"] == 1
    assert stats["black"]["reads_saved"] == 400


# -------------------------------------------------------------------- F8


def test_baseline_cache_follows_new_best(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    calls = {"n": 0}

    def fake_val(*a, **k):
        calls["n"] += 1
        return {"value_ce": 0.9 + calls["n"] * 1e-6}

    def fake_pilot(*a, **k):
        return {"v4w": {"sets": {"validation": {"masks": {"all": {
            "policy_ce_decision": 1.4, "king_top1": 0.5}}}}}}

    monkeypatch.setattr(loop_mod, "_value_eval", fake_val)
    monkeypatch.setattr(loop_mod, "_pilot_eval", fake_pilot)
    st = _state()
    m1 = loop_mod.best_metrics(st, tmp_path / "log")
    assert m1["sha256"] == "a" * 64
    n_after_first = calls["n"]
    # Same BEST -> cached, no new evals.
    loop_mod.best_metrics(st, tmp_path / "log")
    assert calls["n"] == n_after_first
    # Fake IMPROVE -> new BEST sha -> cache must recompute from the new model.
    st["best"] = dict(st["best"])
    st["best"]["sha256"] = "c" * 64
    st["best"]["path"] = str(tmp_path / "new.pth")
    m2 = loop_mod.best_metrics(st, tmp_path / "log")
    assert m2["sha256"] == "c" * 64
    assert calls["n"] > n_after_first


# -------------------------------------------------------------------- F9


def test_start_round_bug_regression(tmp_path, monkeypatch):
    """d7a36f1: a stale --start-round must never rerun a finished round."""
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    monkeypatch.setattr(loop_mod, "validate_sidecar", lambda p: None)
    monkeypatch.setattr(loop_mod, "best_metrics", lambda *a, **k: None)
    st = _state(rounds=[{"round": r} for r in range(1, 7)])
    monkeypatch.setattr(loop_mod, "load_state", lambda: st)
    seen = []

    def record(k, *a, **kw):
        seen.append(k)
        raise loop_mod.LoopStop("PAUSED", "test end")

    monkeypatch.setattr(loop_mod, "ensure_round_data", record)
    loop_mod.main(["--start-round", "4", "--max-new-rounds", "3", "--no-control"])
    assert seen == [7]


# ------------------------------------------------------------------- F11


def _load_watchdog():
    path = ROOT / "tools" / "v4w_watchdog.py"
    spec = importlib.util.spec_from_file_location("v4w_watchdog_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Args:
    def __init__(self, log, prev_step):
        self.log = log
        self.pid = os.getpid()
        self.allow_any_pid = True
        self.force_phase = "train"
        self.fake_gpu = "80,100,4000,60"
        self.fake_cpu = None
        self.prev_step = prev_step
        self.dry_run = True


def test_watchdog_healthy_and_frozen_and_zombie(tmp_path, monkeypatch):
    wd = _load_watchdog()
    log = tmp_path / "loop.log"
    log.write_text("[human] step=5000 loss=0.70 policy=0.5 value=0.2\n")

    line, _ = wd.check(_Args(log, 1000), {"proc_state": "R"}, {})
    assert line["verdict"] != "FAIL", line["reasons"]
    assert line["step_delta"] == 4000

    line, _ = wd.check(_Args(log, 5000), {"proc_state": "R"}, {})
    assert line["verdict"] == "WARN"
    assert any("C2 step delta" in r for r in line["reasons"] + line["warnings"])

    monkeypatch.setattr(wd, "proc_state", lambda pid: "Z")
    line, _ = wd.check(_Args(log, 1000), {"proc_state": "R"},
                       {"fail_streak": {"C1": 1}})
    assert line["verdict"] == "FAIL"
    assert any("C1 process state Z" in r for r in line["reasons"])


def test_watchdog_startup_reset_and_grace(tmp_path, monkeypatch):
    wd = _load_watchdog()
    ws = wd.startup_state({"driver_pid": 111, "restart_count": 2,
                           "restart_round": 7, "fail_streak": {"C4": 5}}, 222)
    assert ws["restart_count"] == 0
    assert ws["restart_round"] is None
    assert ws["fail_streak"] == {}
    assert ws["driver_pid"] == 222
    ws2 = wd.startup_state({"driver_pid": 222, "restart_count": 1,
                            "restart_round": 7}, 222)
    assert ws2["restart_count"] == 1

    log = tmp_path / "loop.log"
    log.write_text("[human] step=5000 loss=0.70 policy=0.5 value=0.2\n")
    old = 1797242139
    os.utime(log, (old, old))
    state = tmp_path / "loop_state.json"
    now = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state.write_text(json.dumps({"phase": "train", "round": 7,
                                 "phase_started_utc": now}))
    monkeypatch.setattr(wd, "LOOP_STATE", state)
    line, _ = wd.check(_Args(log, 5000), {"proc_state": "R"}, {})
    assert line["verdict"] != "FAIL", line["reasons"]


def test_watchdog_restart_args_from_file(tmp_path, monkeypatch):
    wd = _load_watchdog()
    p = tmp_path / "restart_args.json"
    p.write_text(json.dumps({"max_rounds": 40, "max_new_rounds": 3,
                             "wall_hours": 48, "no_control": True}))
    monkeypatch.setattr(wd, "RESTART_ARGS", p)
    args = wd.restart_args()
    assert "--max-rounds 40" in args
    assert "--max-new-rounds 3" in args
    assert "--no-control" in args
    assert "--start-round 4" not in args


def test_build_env_probe_delta_reaches_driver():
    import subprocess
    env = loop_mod.build_env(kl_teacher="x")
    assert env["FULL5_PROBE_ABORT_DELTA"] == "0.05"
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, 'diagnostics'); "
         "import full_run5_driver as d; print(d.PROBE_ABORT_DELTA)"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "0.05"
    print("driver PROBE_ABORT_DELTA =", out.stdout.strip())
    src = (ROOT / "diagnostics" / "full_run5_driver.py").read_text()
    assert "EFFECTIVE LIMITS" in src


def _data_args(log, pid):
    class A:
        pass
    a = A()
    a.log = log
    a.pid = pid
    a.allow_any_pid = True
    a.force_phase = None
    a.fake_gpu = "80,100,4000,60"
    a.fake_cpu = 60.0
    a.prev_step = None
    a.dry_run = True
    return a


def test_watchdog_data_phase_flat_vs_active(tmp_path, monkeypatch):
    wd = _load_watchdog()
    vdir = tmp_path / "v4w"
    (vdir / "round_9").mkdir(parents=True)
    dlog = vdir / "round_9" / "round_data.log"
    dlog.write_text("building " * 50)
    log = tmp_path / "loop.log"
    log.write_text("[human] step=1 loss=0.5 policy=0.1 value=0.1\n")
    state = tmp_path / "loop_state.json"
    state.write_text(json.dumps({
        "phase": "data", "round": 9,
        "phase_started_utc": "2020-01-01T00:00:00Z"}))
    monkeypatch.setattr(wd, "V4W", vdir)
    monkeypatch.setattr(wd, "LOOP_STATE", state)
    cpu = [10.0]
    monkeypatch.setattr(wd, "tree_cpu_s", lambda pid: cpu[0])
    args = _data_args(log, os.getpid())

    line, _ = wd.check(args, {"proc_state": "R"}, {})
    assert line["verdict"] != "FAIL", line["reasons"]
    assert line["data_sig"]["dir_bytes"] > 0

    flat = dict(line["data_sig"])
    flat["flat_since"] -= 1900
    line2, _ = wd.check(args, {"proc_state": "R"},
                        {"data_sig": flat, "fail_streak": {"C2": 1}})
    assert line2["verdict"] == "FAIL", line2["reasons"]
    assert any("C2 data flat" in r for r in line2["reasons"])

    # active build: dir bytes grow -> timer resets, no FAIL
    dlog.write_text(dlog.read_text() + "more progress " * 100)
    line3, _ = wd.check(args, {"proc_state": "R"}, {"data_sig": flat})
    assert line3["verdict"] != "FAIL", line3["reasons"]


def test_arena_pair_rate_uses_all_games_per_opening():
    sys.path.insert(0, str(ROOT))
    from evaluation.arena_tournament import summarize_pairing
    records = []
    for o in range(150):
        for s, sc in enumerate([1.0, 0.0, 0.0, 0.0]):
            records.append({
                "opening": o, "candidate_score": sc,
                "termination": "checkmate", "game_stats": {},
                "king_promotion_played": False, "king_promotion_available": False,
                "candidate_color": "white" if s % 2 == 0 else "black"})
    out = summarize_pairing(records, "cand", "base")
    assert out["pairs"] == 150
    assert abs(out["pair_score_rate"] - 0.25) < 1e-9
    lo, hi = out["elo_ci_95_pairs"]
    assert lo < out["elo_estimate"] < hi


# ---------------------------------------------------- B6 review-risk fixes


def test_train_round_uses_frozen_v2b_kl_teacher(tmp_path, monkeypatch):
    class StopAfterEnvError(Exception):
        pass

    seen = {}

    def fake_build_env(*a, **kw):
        seen["kl_teacher"] = kw.get("kl_teacher")
        raise StopAfterEnvError()

    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "validate_sidecar", lambda p: None)
    monkeypatch.setattr(loop_mod, "build_env", fake_build_env)
    st = _state()
    with __import__("pytest").raises(StopAfterEnvError):
        loop_mod.train_round(10, st, tmp_path / "log")
    assert seen["kl_teacher"] == str(loop_mod.V2B_MODEL)
    assert seen["kl_teacher"] != st["best"]["path"]


def test_best_metrics_cache_key_includes_path_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    calls = {"n": 0}

    def fake_val(*a, **k):
        calls["n"] += 1
        return {"value_ce": 0.9}

    def fake_pilot(*a, **k):
        return {"v4w": {"sets": {"validation": {"masks": {"all": {
            "policy_ce_decision": 1.4, "king_top1": 0.5}}}}}}

    monkeypatch.setattr(loop_mod, "_value_eval", fake_val)
    monkeypatch.setattr(loop_mod, "_pilot_eval", fake_pilot)
    st = _state()
    loop_mod.best_metrics(st, tmp_path / "log")
    first = calls["n"]
    loop_mod.best_metrics(st, tmp_path / "log")
    assert calls["n"] == first
    # Same sha but a different BEST path must not reuse the stale cache.
    st["best"] = dict(st["best"])
    st["best"]["path"] = str(tmp_path / "other.pth")
    loop_mod.best_metrics(st, tmp_path / "log")
    assert calls["n"] > first


def test_disk_free_gb_does_not_require_mnt_c(tmp_path):
    calls = []

    orig = loop_mod.shutil.disk_usage

    def fake(path):
        calls.append(str(path))
        return orig(tmp_path)

    loop_mod.shutil.disk_usage = fake
    try:
        free = loop_mod.disk_free_gb()
        assert free > 0
        assert any(str(ROOT) == p for p in calls)
        calls.clear()
        loop_mod.disk_free_gb(tmp_path)
        assert calls == [str(tmp_path)]
    finally:
        loop_mod.shutil.disk_usage = orig


def test_driver_has_no_stale_full4_sha_or_refusing_entry_gate():
    import importlib
    mod = importlib.import_module("full_run5_driver")
    assert mod.BASE_SHA is None
    assert mod.SIDECAR_SHA is None
    assert mod.EXPECTED_ENTRY_CE is None
    src = (ROOT / "diagnostics" / "full_run5_driver.py").read_text()
    assert "REFUSING entry probe" not in src
    assert "top_rows=TOP_ROWS" in src
    assert 'shutil.disk_usage("/mnt/c")' not in src


def test_watchdog_no_grace_for_missing_pid(tmp_path, monkeypatch):
    wd = _load_watchdog()
    log = tmp_path / "loop.log"
    log.write_text("[human] step=5000 loss=0.70 policy=0.5 value=0.2\n")
    now = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state = tmp_path / "loop_state.json"
    state.write_text(json.dumps({"phase": "train", "round": 7,
                                 "phase_started_utc": now}))
    monkeypatch.setattr(wd, "LOOP_STATE", state)
    args = _Args(log, 5000)
    args.pid = 9999999
    line, _ = wd.check(args, {"proc_state": "R"}, {})
    assert "C1" in line["failed_checks"]
    assert any("C1 pid missing" in r for r in line["reasons"])
