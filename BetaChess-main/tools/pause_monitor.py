"""Pause-trigger health report (T6) — WARN-ONLY, never mutates state.

Reads training_lifecycle.jsonl, search_quality_dashboard.jsonl,
holdout_diagnostic.jsonl and data_window_report.jsonl and emits a
structured report per iteration, clearly distinguishing:

  warning        — advisory metric threshold (SP top1 reversal, KL/CE
                   return toward collapse, Brier rise, train-val gap
                   widening, entropy collapse, overlap spike)
  hard_failure   — lineage invariant violation or non-finite loss
                   (the pipeline itself already fail-fasts on no-op
                   checkpoints; this report is the post-hoc check)

It never stops, reverts, promotes, overwrites checkpoints, or alters
pipeline state. Thresholds are advisory defaults, all CLI-overridable.

    python -m tools.pause_monitor --iteration 49
"""

import argparse
import json
import os
import sys

# Advisory defaults (2026-08-30 block-3 review thresholds).
SP_TOP1_FLOOR = 0.435          # policy_distribution top1_overlap floor
KL_COLLAPSE = 1.0              # policy_distribution policy_kl ceiling
CE_COLLAPSE = 3.5              # policy_distribution policy_ce ceiling
BRIER_CEILING = 1.1            # holdout value brier ceiling (with value error)
TRAIN_VAL_GAP = 0.6            # best_val_loss - final_train_loss ceiling
ENTROPY_FLOOR = 0.5            # selfplay target entropy mean floor
OVERLAP_CEILING = 0.95         # window overlap_with_prev_window ceiling

REPORT_PATH = "pause_report.jsonl"


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _latest_dashboard_rows(rows, candidate_hash=None):
    """Rows for the newest candidate in the dashboard."""
    hashes = []
    for r in rows:
        h = r.get("candidate_checkpoint_hash")
        if h and h not in hashes:
            hashes.append(h)
    target = candidate_hash or (hashes[-1] if hashes else None)
    return target, [r for r in rows if r.get("candidate_checkpoint_hash") == target]


def _sub_suite_mean(rows, sub, metric):
    vals = [r[metric] for r in rows if r.get("sub_suite") == sub and r.get(metric) == r.get(metric)]
    return (sum(vals) / len(vals)) if vals else None


def check_lineage(lifecycle_rows):
    """HARD: non-finite loss or input/output hash chain break."""
    out = []
    if not lifecycle_rows:
        return out
    last = lifecycle_rows[-1]
    if last.get("loss_finite") is False:
        out.append({"level": "hard_failure", "trigger": "loss_finite",
                    "actual": False, "threshold": True, "detail": f"iter{last.get('iteration')} non-finite loss"})
    if len(lifecycle_rows) >= 2:
        prev = lifecycle_rows[-2]
        if last.get("trainer_input_hash") and prev.get("candidate_output_hash") \
                and last["trainer_input_hash"] != prev["candidate_output_hash"]:
            out.append({"level": "hard_failure", "trigger": "lineage_invariant",
                        "actual": last.get("trainer_input_hash"),
                        "threshold": prev.get("candidate_output_hash"),
                        "detail": f"iter{last.get('iteration')} input != iter{prev.get('iteration')} output"})
    return out


def check_quality_triggers(lifecycle_rows, dashboard_rows, holdout_rows, window_rows,
                           sp_floor, kl_ceiling, ce_ceiling, brier_ceiling,
                           gap_ceiling, entropy_floor, overlap_ceiling):
    """Advisory warnings (never hard)."""
    out = []

    cand, rows = _latest_dashboard_rows(dashboard_rows)
    if cand and rows:
        sp = _sub_suite_mean(rows, "policy_distribution", "top1_overlap")
        kl = _sub_suite_mean(rows, "policy_distribution", "policy_kl")
        ce = _sub_suite_mean(rows, "policy_distribution", "policy_ce")
        if sp is not None and sp < sp_floor:
            out.append({"level": "warning", "trigger": "sp_top1_reversal",
                        "actual": round(sp, 4), "threshold": sp_floor,
                        "detail": f"candidate {cand[:8]} policy_distribution top1 {sp:.4f}"})
        if kl is not None and kl > kl_ceiling:
            out.append({"level": "warning", "trigger": "kl_toward_collapse",
                        "actual": round(kl, 4), "threshold": kl_ceiling,
                        "detail": f"candidate {cand[:8]} policy_kl {kl:.4f}"})
        if ce is not None and ce > ce_ceiling:
            out.append({"level": "warning", "trigger": "ce_toward_collapse",
                        "actual": round(ce, 4), "threshold": ce_ceiling,
                        "detail": f"candidate {cand[:8]} policy_ce {ce:.4f}"})
        ve = _sub_suite_mean(rows, "policy_distribution", "value_error")

    if holdout_rows:
        last_ho = holdout_rows[-1]
        brier = last_ho.get("value", {}).get("value_brier_holdout")
        if brier is not None and brier > brier_ceiling:
            detail = f"{last_ho.get('candidate_path', '?')} brier {brier:.3f}"
            if ve is not None:
                detail += f", suite value_error {ve:.3f}"
            out.append({"level": "warning", "trigger": "brier_rise",
                        "actual": round(brier, 3), "threshold": brier_ceiling, "detail": detail})

    if len(lifecycle_rows) >= 1:
        last = lifecycle_rows[-1]
        tr, va = last.get("final_train_loss"), last.get("best_val_loss")
        if tr is not None and va is not None and (va - tr) > gap_ceiling:
            out.append({"level": "warning", "trigger": "train_val_gap",
                        "actual": round(va - tr, 3), "threshold": gap_ceiling,
                        "detail": f"iter{last.get('iteration')} gap {va - tr:.3f}"})
        ent = last.get("selfplay_target_entropy_mean")
        if ent is not None and ent < entropy_floor:
            out.append({"level": "warning", "trigger": "entropy_collapse",
                        "actual": round(ent, 3), "threshold": entropy_floor,
                        "detail": f"iter{last.get('iteration')} entropy {ent:.3f}"})

    if window_rows:
        last_w = window_rows[-1]
        ov = last_w.get("overlap_with_prev_window")
        if ov is not None and ov > overlap_ceiling:
            out.append({"level": "warning", "trigger": "overlap_spike",
                        "actual": round(ov, 3), "threshold": overlap_ceiling,
                        "detail": f"iter{last_w.get('iteration')} overlap {ov:.3f}"})
    return out


def build_report(iteration=None, sp_floor=SP_TOP1_FLOOR, kl_ceiling=KL_COLLAPSE,
                 ce_ceiling=CE_COLLAPSE, brier_ceiling=BRIER_CEILING,
                 gap_ceiling=TRAIN_VAL_GAP, entropy_floor=ENTROPY_FLOOR,
                 overlap_ceiling=OVERLAP_CEILING):
    lifecycle = _read_jsonl("training_lifecycle.jsonl")
    if iteration is not None:
        lifecycle = [r for r in lifecycle if int(r.get("iteration", -1)) <= iteration]
    findings = check_lineage(lifecycle)
    findings += check_quality_triggers(
        lifecycle,
        _read_jsonl("search_quality_dashboard.jsonl"),
        _read_jsonl("holdout_diagnostic.jsonl"),
        _read_jsonl("data_window_report.jsonl"),
        sp_floor, kl_ceiling, ce_ceiling, brier_ceiling,
        gap_ceiling, entropy_floor, overlap_ceiling,
    )
    last_iter = lifecycle[-1].get("iteration") if lifecycle else None
    return {
        "iteration": last_iter,
        "n_checks": len(findings),
        "hard_failures": sum(1 for f in findings if f["level"] == "hard_failure"),
        "warnings": sum(1 for f in findings if f["level"] == "warning"),
        "findings": findings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument("--sp-top1-floor", type=float, default=SP_TOP1_FLOOR)
    parser.add_argument("--kl-ceiling", type=float, default=KL_COLLAPSE)
    parser.add_argument("--ce-ceiling", type=float, default=CE_COLLAPSE)
    parser.add_argument("--brier-ceiling", type=float, default=BRIER_CEILING)
    parser.add_argument("--gap-ceiling", type=float, default=TRAIN_VAL_GAP)
    parser.add_argument("--entropy-floor", type=float, default=ENTROPY_FLOOR)
    parser.add_argument("--overlap-ceiling", type=float, default=OVERLAP_CEILING)
    args = parser.parse_args()

    report = build_report(
        iteration=args.iteration,
        sp_floor=args.sp_top1_floor,
        kl_ceiling=args.kl_ceiling,
        ce_ceiling=args.ce_ceiling,
        brier_ceiling=args.brier_ceiling,
        gap_ceiling=args.gap_ceiling,
        entropy_floor=args.entropy_floor,
        overlap_ceiling=args.overlap_ceiling,
    )
    print(f"[pause-monitor] iteration={report['iteration']} "
          f"warnings={report['warnings']} hard_failures={report['hard_failures']}")
    for f in report["findings"]:
        print(f"  [{f['level']}] {f['trigger']}: actual={f['actual']} "
              f"threshold={f['threshold']} — {f['detail']}")
    with open(REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(report, sort_keys=True) + "\n")
    return 2 if report["hard_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
