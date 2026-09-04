#!/usr/bin/env python
"""Final paired-FEN evaluations for the position-sampling A/B (Phase-2 audit).

Runs the predeclared comparisons from a frozen common anchor plus the paired
book bootstrap that is the primary external signal:

  0. selfplay calibration: sample40_final vs itself (sanity, must stay balanced)
  1. control_final  vs anchor       (branch trajectory diagnosis)
  2. sample40_final vs anchor       (branch trajectory diagnosis)
  3. sample40_final vs control_final (PRIMARY A/B strength result)

Every candidate/baseline is sha256-verified against its arm manifest / anchor
manifest before the first game; any mismatch fails closed
(FAILED_EVALUATOR_IDENTITY). Book reporting is explicit about the corpus
population (full 3,363 / eligible labeled 3,026 / excluded unproven 337) and
FAILS if the two arms are not evaluated on the same ordered eligible FEN set.
Per-comparison game/pair accounting (never conflating games with color-swapped
pairs) is persisted alongside a raw game/pair snapshot. Neither branch may
update production baselines, pointers, or settings.

Usage:
  python -m tools.run_positions_ab eval --exp experiments/position_sampling_ab_<id>
"""

import contextlib
import hashlib
import json
import os
import random
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ARM_ORDER = ["control_all_positions", "sample40_evenly_spaced"]
BOOK_CORPUS_PATH = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")
BOOK_MANIFEST_PATH = os.path.join(ROOT, "datasets", "watkins", "manifest.json")
BOOK_LABEL = "paired checkpoint comparison conditional on the fixed labeled Watkins corpus"
BOOTSTRAP_RESAMPLES = 10000
VALUE_CLASSES = {"won", "lost", "draw"}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


# ---------------------------------------------------------------------------
# Book accounting (explicit corpus population; fails on arm FEN-set mismatch)
# ---------------------------------------------------------------------------


def _load_corpus_counts(corpus_path: str | None) -> dict | None:
    """Class counts + hash facts about the frozen labeled Watkins corpus."""
    if not corpus_path or not os.path.exists(corpus_path):
        return None
    counts = Counter()
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            counts[rec.get("classification", "unknown")] += 1
    return {
        "full_corpus_positions": sum(counts.values()),
        "class_counts": dict(counts),
        "eligible_labeled_positions": sum(counts[c] for c in VALUE_CLASSES),
        "excluded_unproven_positions": counts.get("unproven", 0) + counts.get("contradictory", 0),
    }


def _eligible_ordered(results) -> list[str]:
    return sorted(r["fen"] for r in results if r.get("classification") in VALUE_CLASSES)


def _book_accounting_core(
    results_c, results_b, corpus_counts: dict | None, positions: int, seed: int
) -> dict:
    """Paired bootstrap with explicit population bookkeeping.

    Raises RuntimeError when the two arms do not share the exact same ordered
    eligible FEN set — a silent comparison across different FENs is invalid.
    """
    cand_set = _eligible_ordered(results_c)
    ctrl_set = _eligible_ordered(results_b)
    if cand_set != ctrl_set:
        raise RuntimeError(
            "eligible FEN sets differ between candidate and control "
            f"(candidate n={len(cand_set)}, control n={len(ctrl_set)}) — refusing to report"
        )
    paired_fen_set_hash = _sha256_text(json.dumps(cand_set))
    n = len(cand_set)

    by_fen_c = {r["fen"]: r for r in results_c}
    by_fen_b = {r["fen"]: r for r in results_b}
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}

    def _correct(r) -> bool | None:
        t = val_target.get(r.get("classification"))
        if t is None:
            return None
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    diffs = []
    for fen in cand_set:
        cc, cb = _correct(by_fen_c[fen]), _correct(by_fen_b[fen])
        if cc is None or cb is None:
            continue
        diffs.append(int(cc) - int(cb))
    rng = random.Random(seed)
    boots = (
        sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(BOOTSTRAP_RESAMPLES))
        if diffs
        else []
    )
    acc = {
        "label": BOOK_LABEL,
        "book_corpus_hash": None,
        "full_corpus_positions": (corpus_counts or {}).get("full_corpus_positions"),
        "eligible_labeled_positions": (corpus_counts or {}).get("eligible_labeled_positions"),
        "excluded_unproven_positions": (corpus_counts or {}).get("excluded_unproven_positions"),
        "class_counts": (corpus_counts or {}).get("class_counts"),
        "candidate_scored_positions": len(cand_set),
        "control_scored_positions": len(ctrl_set),
        "paired_fen_set_hash": paired_fen_set_hash,
        "eligible_set_identical": True,
        "bootstrap_method": "paired_position_bootstrap",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": seed,
        "confidence_interval": "percentile_95",
        "n": n,
        "mean_delta_candidate_minus_control": round(statistics.fmean(diffs), 4) if diffs else None,
        "bootstrap_95_ci": [round(boots[50], 4), round(boots[BOOTSTRAP_RESAMPLES - 50 - 1], 4)] if boots else None,
    }
    for tag, results in (("candidate", results_c), ("control", results_b)):
        wins = sum(1 for r in results if r.get("classification") in VALUE_CLASSES and _correct(r))
        acc[f"{tag}_value_accuracy"] = round(wins / max(1, n), 4)
        won_rows = [r for r in results if r.get("winning_moves")]
        top5 = sum(
            1 for r in won_rows if any(t in r.get("winning_moves", []) for t in r.get("top5", []))
        )
        acc[f"{tag}_win_top5"] = round(top5 / max(1, len(won_rows)), 4)
    return acc


def _book_accounting(
    candidate_path: str, control_path: str, corpus_path: str | None, positions: int, seed: int
) -> dict:
    from tools.validate_book import score_corpus

    res_c, _ = score_corpus(candidate_path, reads=0, positions=positions, seed=seed)
    res_b, _ = score_corpus(control_path, reads=0, positions=positions, seed=seed)
    acc = _book_accounting_core(res_c, res_b, _load_corpus_counts(corpus_path), positions, seed)
    if os.path.exists(BOOK_MANIFEST_PATH):
        manifest = _load_json(BOOK_MANIFEST_PATH) or []
        for entry in manifest:
            if isinstance(entry, dict) and entry.get("corpus") == os.path.basename(BOOK_CORPUS_PATH):
                acc["book_corpus_hash"] = entry.get("corpus_hash")
                break
    return acc


# ---------------------------------------------------------------------------
# Arena game/pair accounting (games are never conflated with color-swapped pairs)
# ---------------------------------------------------------------------------


def _arena_accounting(comparison_id: str, results: dict, settings_sha256: str | None) -> dict:
    game_results = results.get("game_results") or []
    pair_outcomes = results.get("pair_outcomes") or []
    games = int(results.get("games", len(game_results)))
    complete_pairs = len(pair_outcomes)
    incomplete_pairs = max(0, games - 2 * complete_pairs)
    white_wins = sum(1 for g in game_results if g.get("candidate_color") == "white" and g.get("candidate_score") == 1.0)
    black_wins = sum(1 for g in game_results if g.get("candidate_color") == "black" and g.get("candidate_score") == 1.0)
    fens = [g.get("start_fen") for g in game_results]
    fen_counts = Counter(fens)
    pair_counts = {fen: c // 2 for fen, c in fen_counts.items()}
    return {
        "comparison_id": comparison_id,
        "evaluation_settings_sha256": settings_sha256,
        "mcts_reads": results.get("reads"),
        "evaluation_temperature": results.get("temperature_tau"),
        "seed_list_hash": _sha256_text(str(results.get("seed"))),
        "fen_order_hash": _sha256_text("\n".join(str(f) for f in fens)),
        "suite_sha256": results.get("suite_hash"),
        "suite_path": results.get("fen_suite"),
        "games_total": games,
        "complete_color_swapped_pairs": complete_pairs,
        "incomplete_pairs": incomplete_pairs,
        "candidate_wins": results.get("candidate_wins"),
        "control_wins": results.get("baseline_wins"),
        "draws": results.get("draws"),
        "candidate_white_score": round(white_wins / max(1, games / 2), 4),
        "candidate_black_score": round(black_wins / max(1, games / 2), 4),
        "fen_coverage": {
            "unique_fens_seen": len(set(fens)),
            "expected_fens": len(fen_counts),
            "min_pairs_per_fen": min(pair_counts.values()) if pair_counts else 0,
            "max_pairs_per_fen": max(pair_counts.values()) if pair_counts else 0,
        },
    }


def _write_raw_snapshot(out_dir: str, comparison_id: str, results: dict, accounting: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{comparison_id}_arena_raw.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "comparison_id": comparison_id,
                "game_results": results.get("game_results"),
                "pair_outcomes": results.get("pair_outcomes"),
                "sprt_llr_history": results.get("sprt_llr_history"),
                "accounting": accounting,
            },
            f,
            indent=1,
            sort_keys=True,
        )
    return path.replace("\\", "/")


# ---------------------------------------------------------------------------
# SPRT wrapper with full audit + raw persistence
# ---------------------------------------------------------------------------


def _run_sprt(
    exp: str,
    comparison_id: str,
    label: str,
    candidate: dict,
    baseline: dict,
    tag_c: str,
    tag_b: str,
    comparison_role: str,
    candidate_arm_id: str,
    baseline_arm_id: str,
    branch_depth: int,
    settings_sha256: str | None,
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
    accounting = _arena_accounting(comparison_id, results, settings_sha256)
    out_dir = os.path.join(exp, "evaluation")
    raw_path = _write_raw_snapshot(out_dir, comparison_id, results, accounting)
    summary = {
        "comparison_id": comparison_id,
        "label": label,
        "comparison_role": comparison_role,
        "candidate_arm_id": candidate_arm_id,
        "baseline_arm_id": baseline_arm_id,
        "branch_depth": branch_depth,
        "candidate": candidate["output_checkpoint_path"].replace("\\", "/"),
        "baseline": baseline["output_checkpoint_path"].replace("\\", "/"),
        "candidate_sha256": candidate["output_checkpoint_sha256"],
        "baseline_sha256": baseline["output_checkpoint_sha256"],
        "anchor_sha256": None,
        "outcome": results.get("outcome"),
        "sprt_stop_reason": results.get("sprt_stop_reason"),
        "candidate_score_rate": results.get("candidate_score_rate"),
        "raw_snapshot_path": raw_path,
        "accounting": accounting,
        "evaluated_at_utc": _now_utc(),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_final_evaluations(
    exp: str, positions: int = 3363, seed: int = 7, sprt_min_games: int | None = None, sprt_max_games: int | None = None
) -> int:
    exp = os.path.abspath(exp)
    manifest = _load_json(os.path.join(exp, "experiment_manifest.json"))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    depths = int(manifest["recipe"]["depths"])
    anchor = manifest["anchor"]
    settings_sha256 = manifest.get("settings_sha256")

    finals = {a: _arm_final(exp, a, depths) for a in ARM_ORDER}
    control, candidate = finals["control_all_positions"], finals["sample40_evenly_spaced"]
    if int(control["depth"]) != depths or int(candidate["depth"]) != depths:
        raise SystemExit("final arm manifests do not reach the declared branch depth")

    anchor_entity = {
        "output_checkpoint_path": anchor["path"],
        "output_checkpoint_sha256": anchor["sha256"],
    }

    calibration = _run_sprt(
        exp,
        comparison_id="selfplay_calibration",
        label="selfplay calibration: sample40_final vs itself",
        candidate=candidate,
        baseline=candidate,
        tag_c="sample40_final",
        tag_b="sample40_final",
        comparison_role="calibration_selfplay",
        candidate_arm_id="sample40_evenly_spaced",
        baseline_arm_id="sample40_evenly_spaced",
        branch_depth=depths,
        settings_sha256=settings_sha256,
        min_games=sprt_min_games if sprt_min_games is not None else 20,
        max_games=sprt_max_games if sprt_max_games is not None else 60,
    )

    evals = {
        "selfplay_calibration": calibration,
        "control_vs_anchor": _run_sprt(
            exp,
            comparison_id="control_d5_vs_anchor",
            label="control_final vs anchor",
            candidate=control,
            baseline=anchor_entity,
            tag_c="control_final",
            tag_b="anchor",
            comparison_role="trajectory_diagnosis",
            candidate_arm_id="control_all_positions",
            baseline_arm_id="anchor",
            branch_depth=depths,
            settings_sha256=settings_sha256,
            min_games=sprt_min_games,
            max_games=sprt_max_games,
        ),
        "sample40_vs_anchor": _run_sprt(
            exp,
            comparison_id="sample40_d5_vs_anchor",
            label="sample40_final vs anchor",
            candidate=candidate,
            baseline=anchor_entity,
            tag_c="sample40_final",
            tag_b="anchor",
            comparison_role="trajectory_diagnosis",
            candidate_arm_id="sample40_evenly_spaced",
            baseline_arm_id="anchor",
            branch_depth=depths,
            settings_sha256=settings_sha256,
            min_games=sprt_min_games,
            max_games=sprt_max_games,
        ),
        # PRIMARY A/B strength result — explicit roles, never auto-resolved.
        "sample40_vs_control": _run_sprt(
            exp,
            comparison_id="sample40_d5_vs_control_d5",
            label="sample40_final vs control_final (PRIMARY)",
            candidate=candidate,
            baseline=control,
            tag_c="sample40_final",
            tag_b="control_final",
            comparison_role="primary_ab_strength",
            candidate_arm_id="sample40_evenly_spaced",
            baseline_arm_id="control_all_positions",
            branch_depth=depths,
            settings_sha256=settings_sha256,
            min_games=sprt_min_games,
            max_games=sprt_max_games,
        ),
    }

    for name in ("control_vs_anchor", "sample40_vs_anchor"):
        evals[name]["anchor_sha256"] = anchor["sha256"]
    evals["sample40_vs_control"]["anchor_sha256"] = anchor["sha256"]

    book = _book_accounting(
        candidate["output_checkpoint_path"],
        control["output_checkpoint_path"],
        BOOK_CORPUS_PATH,
        positions=positions,
        seed=seed,
    )
    evals["book_paired_bootstrap_sample40_minus_control"] = book

    report = {
        "run_id": manifest["run_id"],
        "experiment_id": manifest.get("experiment_id"),
        "anchor_checkpoint_sha256": anchor["sha256"],
        "settings_sha256": settings_sha256,
        "git_sha": manifest.get("git_sha"),
        "branch_depth": depths,
        "evaluated_at_utc": _now_utc(),
        "report_kind": "preregistered_confirmation" if manifest.get("report_kind") == "confirmation" else "standard",
        "evals": evals,
    }
    out_dir = os.path.join(exp, "evaluation")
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
                f"population={val['eligible_labeled_positions']}/{val['full_corpus_positions']} "
                f"excluded={val['excluded_unproven_positions']} "
                f"fen_set_hash={str(val['paired_fen_set_hash'])[:12]} "
                f"value_acc candidate={val['candidate_value_accuracy']} control={val['control_value_accuracy']}"
            )
        else:
            acc = val.get("accounting") or {}
            print(
                f"{key}: {val.get('outcome')} ({val.get('sprt_stop_reason')}) "
                f"rate={val.get('candidate_score_rate')} games={acc.get('games_total')} "
                f"pairs={acc.get('complete_color_swapped_pairs')} incomplete={acc.get('incomplete_pairs')}"
            )
    print("=== no branch was selected or promoted automatically — DECISION_REVIEW_REQUIRED ===")
    return 0


def _append_report_line(exp: str, report: dict) -> None:
    with open(os.path.join(exp, "evaluation_report.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.exit(run_final_evaluations(sys.argv[1] if len(sys.argv) > 1 else ""))
