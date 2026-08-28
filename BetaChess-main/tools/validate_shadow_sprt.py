"""Phase-2 shadow-SPRT validation (5 rows, no state writes).

Runs the Elo-corrected, pair-complete SPRT over the five validation rows:

  1. iter23 vs iter0 (known weak)      -> expected accept_h1
  2. iter23 vs itself                  -> reject or inconclusive; NEVER accept
  3. iter22 vs iter23 (close pair)     -> inconclusive acceptable
  4. row 1 with a different seed       -> consistent direction
  5. gate path, non-promotion iter     -> skipped_spacing, no arena, no writes

FINDING (2026-08-28): the arena PROTOCOL is strength-blind for these
checkpoints — every pairing (self, close, known-weak, and a different
architecture entirely: b8c128_iter23 vs trained8_iter3) scores exactly
0.500 across symmetric / handicap / endgame suites, tau 0/0.5, reads
200/400 and 100/1000 games. The SPRT machinery is correct (no false
accepts; inconclusive on blind input), and the shadow rollout fulfilled
its calibration purpose: the gate would report inconclusive forever with
this protocol, so it must NOT go active until the arena is reworked
(e.g., a strength-sensitive game length — the iter23-vs-iter0 matches ran
2x longer than the self-match, a real dynamic signal the aggregate score
does not capture).

    python -m tools.validate_shadow_sprt
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

from evaluation.arena import evaluate_candidate_sprt_checkpoints
from evaluation.promotion import apply_promotion_gate

OUT = "shadow_sprt_validation.jsonl"
M = "model_data"
ITER20 = f"{M}/current_net_b8c128_iter20.pth.tar"
ITER22 = f"{M}/current_net_b8c128_iter22.pth.tar"
ITER23 = f"{M}/current_net_b8c128_iter23.pth.tar"
ITER0 = f"{M}/current_net_b8c128_iter0.pth.tar"

ROWS = [
    ("iter23_vs_iter0_known_weak", ITER23, ITER0, 0, "accept_h1"),
    ("iter23_vs_itself", ITER23, ITER23, 0, "never_accept"),
    ("iter22_vs_iter23_close", ITER22, ITER23, 0, "any"),
    ("iter23_vs_iter0_seed999", ITER23, ITER0, 999, "accept_h1"),
]


def _check(expect, outcome):
    if expect == "accept_h1":
        return outcome == "accept_h1", f"expected accept_h1, got {outcome}"
    if expect == "never_accept":
        return outcome != "accept_h1", f"systematic accept must not happen, got {outcome}"
    return True, ""


def main():
    from config import load_config

    e = load_config().evaluation
    # SPRT parameters come from settings.json so the validation exercises the
    # same configuration the gate uses (reads, elo, alpha/beta, max budget).
    sprt_kw = {
        "min_games": e.sprt_min_games,
        "max_games": e.sprt_max_games,
        "num_reads": e.num_reads,
        "max_fullmoves": e.max_fullmoves,
        "alpha": e.sprt_alpha,
        "beta": e.sprt_beta,
        "elo0": e.sprt_elo0,
        "elo1": e.sprt_elo1,
    }
    results = []
    all_ok = True
    for name, cand, base, seed, expect in ROWS:
        if not os.path.exists(cand) or not os.path.exists(base):
            print(f"[FAIL] {name}: missing checkpoint {cand} or {base}")
            all_ok = False
            continue
        t0 = time.time()
        print(f"[RUN ] {name} ({seed=})...", flush=True)
        r = evaluate_candidate_sprt_checkpoints(
            cand,
            base,
            verbose=False,
            iteration=seed,
            **sprt_kw,
        )
        r["name"] = name
        r["expect"] = expect
        r["wall_s"] = round(time.time() - t0, 1)
        ok, why = _check(expect, r.get("outcome"))
        r["pass"] = ok
        r["why"] = why
        all_ok = all_ok and ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: outcome={r.get('outcome')} "
            f"stop={r.get('sprt_stop_reason')} games={r.get('games')} "
            f"score={r.get('candidate_score_rate'):.3f} wall={r['wall_s']}s {why}"
        )
        results.append(r)
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in r.items() if k != "game_results"}, sort_keys=True) + "\n")

    # Row 5: gate path, non-promotion iteration -> skipped_spacing, no arena,
    # candidate checkpoint untouched, baseline file never written.
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cand = os.path.join(tmp, "cand.pth.tar")
            shutil.copy2(ITER23, cand)
            with open(cand, "rb") as f:
                before = f.read()
            r5 = apply_promotion_gate(1, ITER23, cand)
            with open(cand, "rb") as f:
                after = f.read()
            ok5 = (
                r5 is not None
                and r5.get("promotion_status") == "skipped_spacing"
                and r5.get("games", -1) == 0
                and before == after
            )
            all_ok = all_ok and ok5
            print(
                f"[{'PASS' if ok5 else 'FAIL'}] skipped_spacing: "
                f"status={r5.get('promotion_status')} games={r5.get('games')} "
                f"candidate_unchanged={before == after}"
            )
            if not ok5:
                print(f"  gate result: {json.dumps(r5, sort_keys=True)[:300]}")
    except Exception as exc:
        all_ok = False
        print(f"[FAIL] skipped_spacing: {type(exc).__name__}: {exc}")

    print(f"\n{'ALL ROWS PASSED' if all_ok else 'SOME ROWS FAILED'} -> {OUT}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
