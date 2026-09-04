#!/usr/bin/env python
"""Final paired-FEN evaluations for the position-sampling A/B.

Runs the three predeclared comparisons from a frozen common anchor, plus the
per-position paired book bootstrap that is the primary external signal:

  1. control_final   vs anchor       (branch trajectory diagnosis)
  2. sample40_final  vs anchor       (branch trajectory diagnosis)
  3. sample40_final  vs control_final (PRIMARY A/B strength result)

Every candidate/baseline is sha256-verified against its arm manifest / anchor
manifest before the first game; any mismatch fails closed
(FAILED_EVALUATOR_IDENTITY). Neither branch may update production baselines,
checkpoint pointers, or settings — this module only writes under the
experiment's evaluation/ directory.

Usage:
  python -m tools.run_positions_ab eval --exp experiments/position_sampling_ab_<id>
"""

import contextlib
import json
import os
import random
import statistics
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ARM_ORDER = ["control_all_positions", "sample40_evenly_spaced"]
SHORT = {
    "control_all_positions": "control",
    "sample40_evenly_spaced": "sample40",
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None


def _require_sha256(path: str, expected: str, tag: str) -> None:
    if _sha256_file(path) != expected:
        raise SystemExit(f"FAILED_EVALUATOR_IDENTITY: {tag} sha256 mismatch at {path}")
    print(f"[eval] verified {tag}: {os.path.basename(path)} ({expected[:12]}…)")


def _arm_final(exp: str, arm_id: str, depths: int) -> dict:
    m = _load_json(os.path.join(exp, arm_id, "arm_manifest.json"))
    if m is None:
        raise SystemExit(f"arm manifest missing for {arm_id}")
    finals = [d for d in m.get("depths", []) if int(d["depth"]) == depths and d.get("verified")]
    if len(finals) != 1:
        raise SystemExit(f"arm {arm_id} has no verified final depth entry")
    return finals[0]


def _run_sprt(
    exp: str,
    label: str,
    candidate: dict,
    baseline: dict,
    tag_c: str,
    tag_b: str,
    comparison_role: str,
    candidate_arm_id: str,
    baseline_arm_id: str,
    branch_depth: int,
    min_games: int | None = None,
    max_games: int | None = None,
) -> dict:
    from config import load_config
    from evaluation.arena import evaluate_candidate_sprt_checkpoints

    e = load_config().evaluation
    _require_sha256(candidate["output_checkpoint_path"], candidate["output_checkpoint_sha256"], tag_c)
    _require_sha256(baseline["output_checkpoint_path"], baseline["output_checkpoint_sha256"], tag_b)
    results = evaluate_candidate_sprt_checkpoints(
        candidate["output_checkpoint_path"],
        baseline["output_checkpoint_path"],
        min_games=min_games if min_games is not None else e.sprt_min_games,
        max_games=max_games if max_games is not None else e.sprt_max_games,
        num_reads=e.num_reads,
        max_fullmoves=e.max_fullmoves,
        alpha=e.sprt_alpha,
        beta=e.sprt_beta,
        elo0=e.sprt_elo0,
        elo1=e.sprt_elo1,
        verbose=False,
        iteration=0,
    )
    summary = {
        "label": label,
        "comparison_role": comparison_role,
        "candidate_arm_id": candidate_arm_id,
        "baseline_arm_id": baseline_arm_id,
        "branch_depth": branch_depth,
        "candidate": candidate["output_checkpoint_path"].replace("\\", "/"),
        "baseline": baseline["output_checkpoint_path"].replace("\\", "/"),
        "candidate_sha256": candidate["output_checkpoint_sha256"],
        "baseline_sha256": baseline["output_checkpoint_sha256"],
        "outcome": results.get("outcome"),
        "sprt_stop_reason": results.get("sprt_stop_reason"),
        "games": results.get("games"),
        "candidate_score_rate": results.get("candidate_score_rate"),
        "score": results.get("score"),
        "reads": results.get("reads"),
        "max_pairs": results.get("max_pairs"),
        "suite_path": results.get("fen_suite"),
        "suite_sha256": results.get("suite_hash"),
        "temperature_tau": results.get("temperature_tau"),
        "evaluator_version": results.get("evaluator_version"),
        "evaluated_at_utc": _now_utc(),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def _book_pair_bootstrap(candidate_path: str, control_path: str, positions: int, seed: int) -> dict:
    """Paired per-position book value-accuracy delta (sample40 - control)."""
    from tools.validate_book import score_corpus

    res_a, met_a = score_corpus(candidate_path, reads=0, positions=positions, seed=seed)
    res_b, met_b = score_corpus(control_path, reads=0, positions=positions, seed=seed)
    common = {}
    for r in res_a:
        common.setdefault(r["fen"], {})["c"] = r
    for r in res_b:
        common.setdefault(r["fen"], {})["b"] = r
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}

    def _correct(r) -> bool | None:
        t = val_target.get(r.get("classification"))
        if t is None:
            return None
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    diffs = []
    for v in common.values():
        if "c" not in v or "b" not in v:
            continue
        cc, cb = _correct(v["c"]), _correct(v["b"])
        if cc is None or cb is None:
            continue
        diffs.append(int(cc) - int(cb))
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)) if diffs else []
    return {
        "n": len(diffs),
        "mean_delta_candidate_minus_control": round(statistics.fmean(diffs), 4) if diffs else None,
        "bootstrap_95_ci": [round(boots[50], 4), round(boots[1949], 4)] if boots else None,
        "candidate_value_accuracy": met_a.get("value_accuracy"),
        "control_value_accuracy": met_b.get("value_accuracy"),
        "candidate_win_top5": met_a.get("win_move_top5"),
        "control_win_top5": met_b.get("win_move_top5"),
        "positions_requested": positions,
        "seed": seed,
    }


def run_final_evaluations(
    exp: str, positions: int = 3363, seed: int = 7, sprt_min_games: int | None = None, sprt_max_games: int | None = None
) -> int:
    exp = os.path.abspath(exp)
    manifest = _load_json(os.path.join(exp, "experiment_manifest.json"))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    depths = int(manifest["recipe"]["depths"])
    anchor = manifest["anchor"]

    finals = {a: _arm_final(exp, a, depths) for a in ARM_ORDER}
    control, candidate = finals["control_all_positions"], finals["sample40_evenly_spaced"]
    if int(control["depth"]) != depths or int(candidate["depth"]) != depths:
        raise SystemExit("final arm manifests do not reach the declared branch depth")

    out_dir = os.path.join(exp, "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    anchor_entity = {
        "output_checkpoint_path": anchor["path"],
        "output_checkpoint_sha256": anchor["sha256"],
    }

    # Evaluator calibration (same checkpoint vs itself) BEFORE the real matches.
    # Earlier arena protocols could run "cleanly" while being strength-blind, so
    # a sane self-play result (~balanced / inconclusive) is a required smoke.
    calibration = _run_sprt(
        exp,
        "selfplay calibration: sample40_final vs itself",
        candidate,
        candidate,
        "sample40_final",
        "sample40_final",
        comparison_role="calibration_selfplay",
        candidate_arm_id="sample40_evenly_spaced",
        baseline_arm_id="sample40_evenly_spaced",
        branch_depth=depths,
        min_games=sprt_min_games if sprt_min_games is not None else 20,
        max_games=sprt_max_games if sprt_max_games is not None else 60,
    )

    evals = {
        "selfplay_calibration": calibration,
        "control_vs_anchor": _run_sprt(
            exp,
            "control_final vs anchor",
            control,
            anchor_entity,
            "control_final",
            "anchor",
            comparison_role="trajectory_diagnosis",
            candidate_arm_id="control_all_positions",
            baseline_arm_id="anchor",
            branch_depth=depths,
            min_games=sprt_min_games,
            max_games=sprt_max_games,
        ),
        "sample40_vs_anchor": _run_sprt(
            exp,
            "sample40_final vs anchor",
            candidate,
            anchor_entity,
            "sample40_final",
            "anchor",
            comparison_role="trajectory_diagnosis",
            candidate_arm_id="sample40_evenly_spaced",
            baseline_arm_id="anchor",
            branch_depth=depths,
            min_games=sprt_min_games,
            max_games=sprt_max_games,
        ),
        # PRIMARY A/B strength result — explicit roles, never auto-resolved.
        "sample40_vs_control": _run_sprt(
            exp,
            "sample40_final vs control_final (PRIMARY)",
            candidate,
            control,
            "sample40_final",
            "control_final",
            comparison_role="primary_ab_strength",
            candidate_arm_id="sample40_evenly_spaced",
            baseline_arm_id="control_all_positions",
            branch_depth=depths,
            min_games=sprt_min_games,
            max_games=sprt_max_games,
        ),
    }

    book = _book_pair_bootstrap(
        candidate["output_checkpoint_path"],
        control["output_checkpoint_path"],
        positions=positions,
        seed=seed,
    )
    evals["book_paired_bootstrap_sample40_minus_control"] = book

    report = {
        "run_id": manifest["run_id"],
        "experiment_id": manifest.get("experiment_id"),
        "anchor_checkpoint_sha256": anchor["sha256"],
        "settings_sha256": manifest.get("settings_sha256"),
        "git_sha": manifest.get("git_sha"),
        "branch_depth": depths,
        "evaluated_at_utc": _now_utc(),
        "evals": evals,
    }
    with open(os.path.join(out_dir, "final_evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    _append_report_line(exp, report)

    print("\n=== FINAL EVALUATION SUMMARY ===")
    for key, val in evals.items():
        if key == "book_paired_bootstrap_sample40_minus_control":
            print(
                f"book paired Δ (sample40-control) n={val['n']} "
                f"mean={val['mean_delta_candidate_minus_control']} "
                f"95% CI={val['bootstrap_95_ci']} "
                f"value_acc candidate={val['candidate_value_accuracy']} control={val['control_value_accuracy']}"
            )
        else:
            print(
                f"{key}: {val.get('outcome')} ({val.get('sprt_stop_reason')}) "
                f"score_rate={val.get('candidate_score_rate')} games={val.get('games')}"
            )
    print("=== no branch was selected or promoted automatically — DECISION_REVIEW_REQUIRED ===")
    return 0


def _append_report_line(exp: str, report: dict) -> None:
    with open(os.path.join(exp, "evaluation_report.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.exit(run_final_evaluations(sys.argv[1] if len(sys.argv) > 1 else ""))
