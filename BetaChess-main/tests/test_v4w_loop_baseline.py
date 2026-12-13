"""Baseline cache must follow the current BEST checkpoint, not V2b."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diagnostics"))

import v4w_loop as loop_mod  # noqa: E402


def _fake_metrics(path, value_ce):
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        return json.loads(p.read_text())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"value_ce": value_ce, "n": 1}))
    return json.loads(p.read_text())


def test_baseline_cache_tracks_best_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "V4W", tmp_path)
    monkeypatch.setattr(loop_mod, "STATE_PATH", tmp_path / "loop_state.json")
    monkeypatch.setattr(loop_mod, "_value_eval",
                        lambda model, shards, jsonl, rows, out, logpath, timeout=0:
                        _fake_metrics(out, 0.5))

    def fake_pilot(model, name, out, logpath):
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            name: {"sets": {"validation": {"masks": {"all": {
                "policy_ce_decision": 1.0, "king_top1": 0.2}}}}}}))
        return json.loads(out.read_text())

    monkeypatch.setattr(loop_mod, "_pilot_eval", fake_pilot)

    st = {"best": {"name": "v2b", "path": "/m/a.pth", "sha256": "a" * 64,
                   "sidecar": "", "sidecar_sha256": "", "sidecar_steps": 1,
                   "probe_ce": 1.0, "round": 0}}
    m1 = loop_mod.best_metrics(st, tmp_path / "log")
    assert m1["sha256"] == "a" * 64
    assert (tmp_path / ("baseline_" + "a" * 12) / "pilot_eval.json").exists()

    st["best"] = {"name": "v4w_r2", "path": "/m/b.pth", "sha256": "b" * 64,
                  "sidecar": "", "sidecar_sha256": "", "sidecar_steps": 1,
                  "probe_ce": 1.0, "round": 2}
    src = tmp_path / "round_2"
    src.mkdir()
    (src / "value_validation_100k.json").write_text(json.dumps(
        {"value_ce": 0.123, "n": 1}))
    st["best_metrics"] = None
    m2 = loop_mod.best_metrics(st, tmp_path / "log", src_dir=src)
    assert m2["sha256"] == "b" * 64
    assert m2["value"]["validation_100k"]["value_ce"] == 0.123
    assert (tmp_path / ("baseline_" + "b" * 12) / "value_validation_100k.json").exists()
    assert not (tmp_path / "baseline_v2b").exists()
