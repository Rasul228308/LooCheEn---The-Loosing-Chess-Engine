#!/usr/bin/env python
"""Per-arm integrity/diversity report for the position-sampling A/B.

Consumes each arm root's EVIDENCE (lifecycle rows, book dashboard, per-worker
perf/gate JSONs) and prints the decision-support table. Loss is explanatory
telemetry only — branch selection is decided by the final paired evaluations +
book bootstrap, never by these rows. Also verifies the knob actually applied
(``max_positions_per_game`` and ``positions_kept_after_sampling`` in the
per-worker perf files).

Usage:
  python -m tools.ab_arm_report --exp experiments/position_sampling_ab_<id> [--json-out ...]
"""

import contextlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ARM_ORDER = ["control_all_positions", "sample40_evenly_spaced"]
SHORT = {"control_all_positions": "control", "sample40_evenly_spaced": "sample40"}


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _worker_perf(arm_root: str, global_iter: int) -> list[dict]:
    """Per-worker MCTS perf files for one iteration (verify the knob landed)."""
    d = os.path.join(arm_root, "datasets", f"iter{global_iter}")
    out = []
    if not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        if name.startswith("_perf_worker_") and name.endswith(".json"):
            with open(os.path.join(d, name), encoding="utf-8") as f:
                try:
                    out.append(json.load(f))
                except (json.JSONDecodeError, OSError):
                    continue
    return out


def _arm_rows(exp: str, arm_id: str, manifest: dict) -> list[dict]:
    depths = int(manifest["recipe"]["depths"])
    arm_root = os.path.join(exp, arm_id)
    lifecycle = {int(r["iteration"]): r for r in _read_jsonl(os.path.join(arm_root, "training_lifecycle.jsonl"))}
    book_rows = _read_jsonl(os.path.join(arm_root, "book_validation_dashboard.jsonl"))
    rows = []
    for d in range(1, depths + 1):
        global_iter = int(manifest["recipe"]["start_global"]) + d - 1
        row = lifecycle.get(global_iter)
        if row is None:
            rows.append({"depth": d, "global_iteration": global_iter, "error": "no lifecycle row"})
            continue
        ckpt_name = None
        for candidate_iter in (global_iter + 1,):
            for b in book_rows:
                bn = str(b.get("ckpt", ""))
                if bn.endswith(f"iter{candidate_iter}.pth.tar"):
                    ckpt_name = bn
                    break
        book = next((b for b in book_rows if str(b.get("ckpt", "")) == ckpt_name), None) if ckpt_name else None
        perfs = _worker_perf(arm_root, global_iter)
        gate = {}
        kept, knob = [], None
        for p in perfs:
            qg = p.get("quality_gate") or {}
            for k in ("attempted_games", "early_threefold_rate_ply16", "mean_unique_positions_per_accepted_game"):
                if qg.get(k) is not None:
                    gate[k] = qg.get(k)
            if p.get("positions_kept_after_sampling") is not None:
                kept.append(int(p["positions_kept_after_sampling"]))
            if p.get("max_positions_per_game") is not None:
                knob = int(p["max_positions_per_game"])
        rows.append(
            {
                "depth": d,
                "global_iteration": global_iter,
                "candidate_output_hash": (row.get("candidate_output_hash") or "")[:12],
                "best_val_loss": row.get("best_val_loss"),
                "final_train_loss": row.get("final_train_loss"),
                "train_val_gap_policy": _gap(row.get("final_train_policy_loss"), row.get("final_val_policy_loss")),
                "train_val_gap_value": _gap(row.get("final_train_value_loss"), row.get("final_val_value_loss")),
                "train_val_gap_moves_left": _gap(
                    row.get("final_train_moves_left_loss"), row.get("final_val_moves_left_loss")
                ),
                "selfplay_target_entropy_mean": row.get("selfplay_target_entropy_mean"),
                "selfplay_mean_support": row.get("selfplay_mean_support"),
                "unique_rows_after_dedup": row.get("unique_rows_after_dedup"),
                "total_rows_before_dedup": row.get("total_rows_before_dedup"),
                "loss_finite": row.get("loss_finite"),
                "promotion_status": row.get("promotion_status"),
                "book_value_accuracy": (book or {}).get("value_accuracy"),
                "book_win_top5": (book or {}).get("win_move_top5"),
                "gate": gate,
                "max_positions_per_game_effective": knob,
                "positions_kept_after_sampling": kept,
            }
        )
    return rows


def _gap(train, val):
    if train is None or val is None:
        return None
    return round(float(val) - float(train), 4)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    exp = os.path.abspath(args.exp)
    manifest = None
    if os.path.exists(os.path.join(exp, "experiment_manifest.json")):
        with open(os.path.join(exp, "experiment_manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    report = {"run_id": manifest.get("run_id"), "arms": {}}
    for arm_id in ARM_ORDER:
        rows = _arm_rows(exp, arm_id, manifest)
        report["arms"][SHORT[arm_id]] = {"rows": rows}
        print(f"\n=== {arm_id} ===")
        for r in rows:
            print(
                f"  d{r.get('depth')} iter{r.get('global_iteration')} out={r.get('candidate_output_hash')} "
                f"best_val={r.get('best_val_loss')} train={r.get('final_train_loss')} "
                f"knob={r.get('max_positions_per_game_effective')} kept={r.get('positions_kept_after_sampling')} "
                f"book_acc={r.get('book_value_accuracy')} win_top5={r.get('book_win_top5')} "
                f"promo={r.get('promotion_status')}"
            )
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        print(f"\nreport -> {args.json_out}")
    print("\nNOTE: loss/diversity rows are explanatory telemetry; selection is made by")
    print("the final paired-FEN SPRT + book bootstrap (run `run_positions_ab eval`).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
