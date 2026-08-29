"""Candidate promotion gate — shadow-first, Elo-corrected SPRT controller.

Rollout (2026-08-28): ``promotion_mode="shadow"`` runs the SPRT every
``promotion_every_n_iters`` iterations against the *pinned baseline* and
reports ``would_promote`` / ``would_reject`` / ``inconclusive`` — it NEVER
writes ``operational_baseline.json`` and NEVER reverts the candidate
checkpoint (the self-play generator is untouched). Non-promotion
micro-iterations log ``skipped_spacing`` and skip the arena entirely.

``promotion_mode="active"`` (future) is the only mode that mutates state:
ACCEPT_H1 promotes and updates the pinned baseline; ACCEPT_H0 reverts the
candidate to the baseline. The ``promotion_score`` point estimate is
documented-only under SPRT (the decision is ACCEPT_H1).
"""

import json
import os
import shutil
import time

from config import load_config
from evaluation.arena import (
    append_promotion_log,
    evaluate_candidate_checkpoints,
    evaluate_candidate_sprt_checkpoints,
)
from evaluation.endgame import ensure_solved_val_data, evaluate_endgame_accuracy

OPERATIONAL_BASELINE_PATH = "model_data/operational_baseline.json"


def _baseline_resolution(baseline_path, pinned_baseline):
    """Effective baseline for the gate: pinned_best (from the pipeline) wins,
    else the caller-provided baseline (the checkpoint training started from).
    """
    return pinned_baseline or baseline_path


def _status_for_outcome(outcome):
    return {
        "accept_h1": "would_promote",
        "accept_h0": "would_reject",
        "inconclusive": "inconclusive",
    }.get(outcome, "inconclusive")


def apply_promotion_gate(iteration, baseline_path, candidate_path, pinned_baseline=None, generation_wall_s=None):
    cfg = load_config()
    e = cfg.evaluation
    rt = cfg.runtime
    eval_enabled = rt.eval_enabled if rt.eval_enabled is not None else e.enabled

    if not eval_enabled:
        print("Promotion gate disabled; accepting trained candidate")
        return None

    mode = str(getattr(e, "promotion_mode", "shadow") or "shadow")
    every_n = max(1, int(getattr(e, "promotion_every_n_iters", 5) or 5))
    gate_t0 = time.time()

    # Spacing skip: non-promotion micro-iterations never run the arena and
    # never touch the baseline; the trained candidate is kept unconditionally.
    if iteration % every_n != 0:
        results = {
            "iteration": iteration,
            "checkpoint_retained": True,
            "baseline_updated": False,
            "promotion_outcome": None,
            "promotion_status": "skipped_spacing",
            "promotion_mode": mode,
            "mode": mode,
            "outcome": None,
            "games": 0,
            "candidate_score_rate": None,
            "evaluation_wall_s": round(time.time() - gate_t0, 1),
        }
        append_promotion_log(e.promotion_log, results)
        print(
            f"Promotion skipped (spacing {every_n}): iteration {iteration} -> "
            f"{results['promotion_status']}; candidate checkpoint kept"
        )
        return results

    effective_promotion = e.promotion_score
    cand_acc = base_acc = delta = None

    if e.endgame_validation_enabled:
        print("#############################")
        print("# Endgame validation gate   #")
        print("#############################")
        ensure_solved_val_data()
        cand_acc, n = evaluate_endgame_accuracy(candidate_path, e.solved_val_dir, e.endgame_val_sample_size)
        base_acc, _ = evaluate_endgame_accuracy(baseline_path, e.solved_val_dir, e.endgame_val_sample_size)

        if cand_acc is not None and base_acc is not None and n > 0:
            delta = cand_acc - base_acc
            print(
                f"Endgame WDL accuracy: candidate={cand_acc:.3f}, baseline={base_acc:.3f}, delta={delta:+.3f} ({n} positions)"
            )

            if delta < -e.endgame_regression_threshold:
                print(
                    f"Endgame regression {delta:+.3f} exceeds threshold {-e.endgame_regression_threshold}; "
                    f"{'REJECTING' if mode == 'active' else 'would reject (shadow — no write)'} candidate"
                )
                if mode == "active":
                    shutil.copy2(baseline_path, candidate_path)
                results = {
                    "iteration": iteration,
                    # Active-mode reject reverts the candidate file to the
                    # baseline (see copy2 above), so it is NOT retained.
                    "checkpoint_retained": mode == "shadow",
                    "baseline_updated": False,
                    "promotion_outcome": "accept_h0",
                    "promotion_status": "would_reject" if mode == "shadow" else "rejected",
                    "promotion_mode": mode,
                    "mode": mode,
                    "rejection_reason": "endgame_regression",
                    "candidate_accuracy": float(cand_acc),
                    "baseline_accuracy": float(base_acc),
                    "endgame_delta": float(delta),
                    "evaluation_wall_s": round(time.time() - gate_t0, 1),
                }
                append_promotion_log(e.promotion_log, results)
                return results
            elif delta < 0:
                effective_promotion = e.promotion_score + 0.03
                print(
                    f"Minor endgame regression {delta:+.3f}; raising promotion bar "
                    f"{e.promotion_score:.2f} -> {effective_promotion:.2f} (logged only under SPRT)"
                )
            else:
                print(
                    f"Endgame accuracy stable or improved (delta={delta:+.3f}); normal promotion bar ({effective_promotion:.2f})"
                )
        else:
            print("No solved validation data; skipping endgame check")

    effective_baseline = _baseline_resolution(baseline_path, pinned_baseline)

    print("#############################")
    print("# Candidate evaluation gate #")
    print("#############################")
    print(f"Baseline: {effective_baseline}")
    print(f"Candidate: {candidate_path}")
    print(f"Mode: {mode}")
    if effective_baseline != baseline_path:
        print(f"Pinned baseline in effect: {effective_baseline}")

    pgn_dir = "eval_pgns" if eval_enabled else None

    if e.use_sprt:
        if e.sprt_min_games <= 0:
            print("SPRT enabled but min_games <= 0; accepting trained candidate")
            return {"would_promote": True, "checkpoint_retained": True, "baseline_updated": False,
                    "promotion_outcome": "inconclusive", "promotion_status": "inconclusive",
                    "games": 0, "candidate_score_rate": 1.0}
        results = evaluate_candidate_sprt_checkpoints(
            candidate_path,
            effective_baseline,
            min_games=e.sprt_min_games,
            max_games=e.sprt_max_games,
            num_reads=e.num_reads,
            max_fullmoves=e.max_fullmoves,
            alpha=e.sprt_alpha,
            beta=e.sprt_beta,
            elo0=e.sprt_elo0,
            elo1=e.sprt_elo1,
            promotion_score=e.promotion_score,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )
    else:
        if e.num_games <= 0:
            print("Promotion gate enabled but num_games <= 0; accepting trained candidate")
            return {"would_promote": True, "checkpoint_retained": True, "baseline_updated": False,
                    "promotion_outcome": "inconclusive", "promotion_status": "inconclusive",
                    "games": 0, "candidate_score_rate": 1.0}
        results = evaluate_candidate_checkpoints(
            candidate_path,
            effective_baseline,
            num_games=e.num_games,
            num_reads=e.num_reads,
            max_fullmoves=e.max_fullmoves,
            promotion_score=effective_promotion,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )

    results["iteration"] = iteration
    results["mode"] = mode
    results["pinned_baseline"] = effective_baseline
    results["evaluation_wall_s"] = round(time.time() - gate_t0, 1)
    # The arena-level ``promoted`` flag is subsumed by outcome/would_promote;
    # drop it so no gate result carries an ambiguous "promoted" field in
    # shadow mode (where nothing is actually promoted).
    results.pop("promoted", None)

    if e.endgame_validation_enabled and cand_acc is not None:
        results["endgame_candidate_accuracy"] = round(float(cand_acc), 4)
        results["endgame_baseline_accuracy"] = round(float(base_acc), 4)
        results["endgame_delta"] = round(float(delta), 4)

    if e.use_sprt:
        outcome = results.get("outcome", "inconclusive")
        results["promotion_outcome"] = outcome
        results["would_promote"] = outcome == "accept_h1"
        results["baseline_updated"] = False
        results["checkpoint_retained"] = True  # shadow never reverts; active sets below
        if mode == "shadow":
            # Shadow: report what WOULD happen; never write the baseline,
            # never revert the candidate checkpoint.
            results["promotion_status"] = _status_for_outcome(outcome)
            print(
                f"Shadow SPRT: {results['promotion_status']} "
                f"(score={results.get('candidate_score_rate', 0.0):.3f}, "
                f"LLR stop={results.get('sprt_stop_reason', 'N/A')}) — no state written"
            )
            append_promotion_log(e.promotion_log, results)
            return results
        # Active mode (future): the ONLY mode that mutates state.
        if results["would_promote"]:
            results["promotion_status"] = "baseline_updated"
            results["baseline_updated"] = True
            print("Candidate ACCEPT_H1: baseline updated (active mode)")
            _write_operational_baseline(candidate_path, iteration)
        else:
            results["promotion_status"] = (
                "rejected" if results.get("outcome") == "accept_h0" else "inconclusive"
            )
            results["checkpoint_retained"] = False  # active-mode revert overwrites the candidate file
            print(
                f"Candidate {results['promotion_status']} "
                f"({results.get('sprt_stop_reason', 'N/A')}); carrying forward baseline checkpoint"
            )
            shutil.copy2(effective_baseline, candidate_path)
        append_promotion_log(e.promotion_log, results)
        return results

    # Legacy point-estimate path (use_sprt=false): unchanged behavior.
    accepted = bool(results.pop("promoted", False))  # legacy arena field
    results["promotion_outcome"] = "accept_h1" if accepted else "accept_h0"
    results["would_promote"] = accepted
    results["baseline_updated"] = accepted
    results["checkpoint_retained"] = accepted  # legacy reject reverts the candidate file
    results["promotion_status"] = "baseline_updated" if accepted else "rejected"
    append_promotion_log(e.promotion_log, results)
    if accepted:
        print("Candidate ACCEPT_H1: baseline updated (legacy point-estimate path)")
        return results
    print("Candidate rejected; carrying forward baseline checkpoint")
    shutil.copy2(effective_baseline, candidate_path)
    return results


def _write_operational_baseline(candidate_path, iteration):
    """Persist the promoted checkpoint as the pinned baseline (active mode)."""
    try:
        os.makedirs(os.path.dirname(OPERATIONAL_BASELINE_PATH), exist_ok=True)
        with open(OPERATIONAL_BASELINE_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "baseline_path": candidate_path,
                    "iteration": iteration,
                    "promotion_reason": "ACCEPT_H1",
                },
                f,
                indent=2,
            )
        print(f"Pinned baseline updated -> {candidate_path}")
    except OSError as exc:
        print(f"[promotion] could not write {OPERATIONAL_BASELINE_PATH}: {exc}")
