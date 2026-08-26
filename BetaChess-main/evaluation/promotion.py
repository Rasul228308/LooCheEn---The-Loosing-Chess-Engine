"""Candidate promotion gate — endgame regression co-filter + arena/SPRT gate.

Extracted from pipeline.py. CLI runtime overrides (``--no-eval`` etc.) are
already applied to ``cfg.runtime`` by the pipeline before the iteration loop;
this module resolves the effective ``eval_enabled`` the same way the pipeline
did (runtime override ?? settings).
"""

import shutil

from config import load_config
from evaluation.arena import (
    append_promotion_log,
    evaluate_candidate_checkpoints,
    evaluate_candidate_sprt_checkpoints,
)
from evaluation.endgame import ensure_solved_val_data, evaluate_endgame_accuracy


def apply_promotion_gate(iteration, baseline_path, candidate_path):
    cfg = load_config()
    e = cfg.evaluation
    rt = cfg.runtime
    eval_enabled = rt.eval_enabled if rt.eval_enabled is not None else e.enabled

    if not eval_enabled:
        print("Promotion gate disabled; accepting trained candidate")
        return None

    effective_promotion = e.promotion_score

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
                    f"Endgame regression {delta:+.3f} exceeds threshold {-e.endgame_regression_threshold}; REJECTING candidate"
                )
                shutil.copy2(baseline_path, candidate_path)
                results = {
                    "iteration": iteration,
                    "promoted": False,
                    "rejection_reason": "endgame_regression",
                    "candidate_accuracy": float(cand_acc),
                    "baseline_accuracy": float(base_acc),
                    "endgame_delta": float(delta),
                }
                append_promotion_log(e.promotion_log, results)
                return results
            elif delta < 0:
                effective_promotion = e.promotion_score + 0.03
                print(
                    f"Minor endgame regression {delta:+.3f}; raising promotion bar {e.promotion_score:.2f} -> {effective_promotion:.2f}"
                )
            else:
                print(
                    f"Endgame accuracy stable or improved (delta={delta:+.3f}); normal promotion bar ({effective_promotion:.2f})"
                )
        else:
            print("No solved validation data; skipping endgame check")

    print("#############################")
    print("# Candidate evaluation gate #")
    print("#############################")
    print(f"Baseline: {baseline_path}")
    print(f"Candidate: {candidate_path}")
    if effective_promotion != e.promotion_score:
        print(f"Promotion score raised: {e.promotion_score:.2f} -> {effective_promotion:.2f} (endgame regression)")

    pgn_dir = "eval_pgns" if eval_enabled else None

    if e.use_sprt:
        if e.sprt_min_games <= 0:
            print("SPRT enabled but min_games <= 0; accepting trained candidate")
            return {"promoted": True, "games": 0, "candidate_score_rate": 1.0}
        results = evaluate_candidate_sprt_checkpoints(
            candidate_path,
            baseline_path,
            min_games=e.sprt_min_games,
            max_games=e.num_games,
            num_reads=e.num_reads,
            max_fullmoves=e.max_fullmoves,
            alpha=e.sprt_alpha,
            beta=e.sprt_beta,
            elo1=e.sprt_elo1,
            promotion_score=effective_promotion,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )
    else:
        if e.num_games <= 0:
            print("Promotion gate enabled but num_games <= 0; accepting trained candidate")
            return {"promoted": True, "games": 0, "candidate_score_rate": 1.0}
        results = evaluate_candidate_checkpoints(
            candidate_path,
            baseline_path,
            num_games=e.num_games,
            num_reads=e.num_reads,
            max_fullmoves=e.max_fullmoves,
            promotion_score=effective_promotion,
            verbose=False,
            pgn_dir=pgn_dir,
            iteration=iteration,
        )

    results["iteration"] = iteration
    if e.endgame_validation_enabled and cand_acc is not None:
        results["endgame_candidate_accuracy"] = round(float(cand_acc), 4)
        results["endgame_baseline_accuracy"] = round(float(base_acc), 4)
        results["endgame_delta"] = round(float(delta), 4)
    append_promotion_log(e.promotion_log, results)

    print(
        f"Candidate score: {results['candidate_score_rate']:.3f} ({results['candidate_score']:.1f}/{results['games']})"
    )
    print(
        f"W/D/L from candidate perspective: {results['candidate_wins']}/{results['draws']}/{results['baseline_wins']}"
    )
    if e.use_sprt:
        print(f"SPRT stop reason: {results.get('sprt_stop_reason', 'N/A')}")

    if results["promoted"]:
        print("Candidate promoted")
        return results

    print("Candidate rejected; carrying forward baseline checkpoint")
    shutil.copy2(baseline_path, candidate_path)
    return results
