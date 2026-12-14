"""Round-4 loop rules: king is log-only, caps, phase field, decisions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diagnostics"))

import v4w_loop as loop_mod  # noqa: E402


def _pilot(policy_ce=1.41, king=0.20):
    return {"v4w_r4": {"sets": {"validation": {"masks": {"all": {
        "policy_ce_decision": policy_ce, "king_top1": king}}}}}}


def _best_metrics():
    return {
        "sha256": "a" * 64,
        "value": {"validation_100k": {"value_ce": 0.90},
                  "pilot": _pilot(1.42, 0.69)},
    }


def test_king_top1_is_log_only_and_low_king_still_improves(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "_value_eval",
                        lambda *a, **kw: {"value_ce": 0.89})
    monkeypatch.setattr(loop_mod, "_pilot_eval",
                        lambda *a, **kw: _pilot(1.41, 0.20))

    def fake_run(cmd, env, logpath, timeout, cwd=None):
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"pairing": {
            "wins": 98, "draws": 1, "losses": 1,
            "candidate_score_rate": 0.985}}))
        return 0

    monkeypatch.setattr(loop_mod, "run", fake_run)
    st = {"best_metrics": _best_metrics()}
    cand = {"model": str(tmp_path / "cand.pth")}
    checks = loop_mod.cheap_checks(4, cand, st, tmp_path / "log")
    assert checks["hard_break"] is None
    assert checks["king_top1"] == 0.20
    assert checks["king_delta_vs_best"] == pytest.approx(-0.49)
    assert any(w.startswith("king_top1") for w in checks["warns"])
    arena = {"vs_best": {"elo": 20.0, "ci": [5.0, 35.0]}}
    decision, _why = loop_mod.decide(4, st, checks, arena)
    assert decision == "IMPROVE"


@pytest.mark.parametrize("elo,ci,want", [
    (10.0, [2.0, 18.0], "IMPROVE"),
    (-2.0, [-10.0, 5.0], "STALL"),
    (-10.0, [-20.0, -2.0], "DEGRADE"),
])
def test_decision_rules(elo, ci, want):
    checks = {"hard_break": None}
    arena = {"vs_best": {"elo": elo, "ci": ci}}
    decision, _why = loop_mod.decide(4, {}, checks, arena)
    assert decision == want


def test_hard_break_policy_ce():
    checks = {"hard_break": "policy CE 1.50 > BEST 1.42 +0.05"}
    decision, _why = loop_mod.decide(4, {}, checks, {})
    assert decision == "BREAK"


def test_phase_field_written(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    st = {"best": {"name": "x"}}
    loop_mod.write_phase(st, "arena", 7)
    on_disk = json.loads((tmp_path / "loop_state.json").read_text())
    assert on_disk["phase"] == "arena"
    assert on_disk["round"] == 7
    assert on_disk["phase_started_utc"].endswith("Z")


def test_caps():
    assert loop_mod.MAX_NEW_ROUNDS == 30
    assert loop_mod.WALL_HOURS == 48.0
    assert loop_mod.MIN_STEPS_S == 6.0


def test_bad_sidecar_rejected(tmp_path):
    import torch

    good = tmp_path / "good.pt"
    torch.save({
        "optimizer_state_dict": {"state": {0: {"exp_avg": 1}},
                                 "param_groups": [{"lr": 3e-4}]},
        "scaler_state_dict": {"scale": 1.0},
    }, good)
    assert loop_mod.validate_sidecar(good) is None

    bad = tmp_path / "bad.pt"
    torch.save({"optimizer_state_dict": {"state": {}, "param_groups": []}}, bad)
    assert "no Adam state" in loop_mod.validate_sidecar(bad)
    assert "missing sidecar" in loop_mod.validate_sidecar(tmp_path / "nope.pt")


def test_nonfinite_grad_skip_is_not_a_hard_break(tmp_path):
    log = tmp_path / "loop.log"
    log.write_text(
        "[human] non-finite grad norm at step 4844 (consecutive 1); "
        "GradScaler will skip\n"
        "[human] step=4850 loss=0.7557 policy=0.5582 value=0.1976\n")
    assert loop_mod.fatal_log_hit(log) is None

    log.write_text("[human] step=4850 loss=nan policy=0.5 value=0.2\n")
    assert "loss=nan" in loop_mod.fatal_log_hit(log)


def test_resume_never_reruns_finished_round():
    rounds = [{"round": 1}, {"round": 2}, {"round": 3}, {"round": 4}]
    assert loop_mod.next_start_round(rounds, 4) == 5
    assert loop_mod.next_start_round(rounds, None) == 5
    assert loop_mod.next_start_round(rounds[:3], 4) == 4
    assert loop_mod.next_start_round([], 4) == 4
