#!/usr/bin/env python
"""Phase-2.6 preflight: fixed-budget paired-score OC gate (GPU-free).

Runs the frozen simulation-only exponential-tilt DGP over the OC scenarios,
evaluates the fixed-budget stratified-within-FEN bootstrap decision, and writes
the tracked Phase-2.6 artifacts. Phase 3 stays blocked until the commit + gate
are reviewed and execution is explicitly approved.

Decision (frozen): after exactly 2000 complete color-swapped pairs, clear
non-inferiority iff the 5th percentile of the stratified complete-pairs-within-
fixed-FEN bootstrap of mean(Y) is STRICTLY greater than mu(-10) ~ 0.48556.

Usage:
  python tools/phase26_preflight.py
"""

import contextlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from evaluation.oc_tilt_model import (  # noqa: E402
    STRESS_NINE_CELL,
    calibration_structures,
    mu_delta,
    sample_pairs_from_nine_cell,
    sample_pairs_from_tilt,
    solve_tilt_theta,
    stress_mean_and_split,
)
from evaluation.pair_confirm import lower_one_sided_95, upper_one_sided_95  # noqa: E402
from evaluation.paired_noninferiority import (  # noqa: E402
    MU_MINUS_10,
    evaluate_pair_records,
    schedule_allocation,
    schedule_hashes,
    stratified_bootstrap_lcb,
)

SUITE_FILE = os.path.join(ROOT, "evaluation", "openings", "mini_suite.fen")
PROTOCOLS_DIR = os.path.join(ROOT, "protocols")
TOTAL_PAIRS = 2000
SEED_BASE = 20260926
OC_REPS = int(os.environ.get("CONFIRM26_OC_REPS", "10000"))
B_INNER = int(os.environ.get("CONFIRM26_BOOTSTRAP_B", "500"))

SCORE_OF = {"W": 1.0, "D": 0.5, "L": 0.0}


def load_fen_list() -> tuple[list[str], bytes]:
    with open(SUITE_FILE, "rb") as f:
        raw = f.read()
    lines = []
    for line in raw.decode("utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    if len(lines) < 18:
        raise SystemExit(f"fixed suite has only {len(lines)} FENs (< 18 required)")
    return lines, raw


def cells_to_pair_records(cells, fen_assignment):
    recs = []
    for pair_id, (a, b, _y) in enumerate(cells):
        recs.append(
            {
                "fen": fen_assignment[pair_id],
                "pair_id": pair_id,
                "s1": SCORE_OF[a],
                "s2": SCORE_OF[b],
            }
        )
    return recs


def run_scenario_oc(gen_cells, fen_assignment, fen_counts, reps, base_seed, b_inner):
    clears = 0
    for rep in range(reps):
        cells = gen_cells(seed=base_seed + rep)
        recs = cells_to_pair_records(cells, fen_assignment)
        y_by_fen = {}
        for r in recs:
            y_by_fen.setdefault(r["fen"], []).append((r["s1"] + r["s2"]) / 2.0)
        y_by_fen = {k: np.asarray(v, dtype=float) for k, v in y_by_fen.items()}
        lcb = stratified_bootstrap_lcb(y_by_fen, fen_counts, b_inner, base_seed + rep + 500000)
        clears += int(lcb > MU_MINUS_10)
    n = reps
    p = clears / n
    return {
        "n_replicates": n,
        "clear_fraction": round(p, 6),
        "clear_lower95": round(lower_one_sided_95(p, n), 6),
        "clear_upper95": round(upper_one_sided_95(p, n), 6),
        "clears": clears,
    }


def main(argv=None) -> int:
    fen_list, fen_file_bytes = load_fen_list()
    fen_hashes = schedule_hashes(fen_list, fen_file_bytes)
    fen_counts = {}
    base, rem = divmod(TOTAL_PAIRS, len(fen_list))
    for i, fen in enumerate(fen_list):
        fen_counts[fen] = base + (1 if i < rem else 0)
    schedule = schedule_allocation(fen_list, TOTAL_PAIRS, SEED_BASE)
    fen_assignment = [p["fen"] for p in schedule["pairs"]]

    q0, cond_p, n_cohort = calibration_structures()
    theta_results = {}
    scenarios = {
        "delta_-20": -20.0,
        "delta_-10": -10.0,
        "delta_0": 0.0,
        "delta_+10": 10.0,
    }
    oc = {}
    failures = []
    support_failures = []
    for label, adv in scenarios.items():
        target = mu_delta(adv)
        try:
            theta, attained = solve_tilt_theta(q0, target)
        except RuntimeError as exc:
            support_failures.append(f"{label}: {exc}")
            continue
        theta_results[label] = {"target_mu": target, "theta": theta, "attained_mu": attained}

        def _gen(seed, _theta=theta):
            return sample_pairs_from_tilt(q0, cond_p, _theta, TOTAL_PAIRS, seed)

        res = run_scenario_oc(_gen, fen_assignment, fen_counts, OC_REPS, SEED_BASE + 1000, B_INNER)
        oc[label] = {"delta_elo": adv, "theta": theta, **res}

    # Odd-interruption: an incomplete (odd) sample must never decide.
    odd_ok = False
    odd_record = {}
    try:
        cells = sample_pairs_from_tilt(q0, cond_p, 0.0, TOTAL_PAIRS - 1, SEED_BASE + 77)
        recs = cells_to_pair_records(cells, fen_assignment[: TOTAL_PAIRS - 1])
        evaluate_pair_records(recs, fen_counts)  # expects 2000; must reject 1999
        odd_record["error"] = "no early-stop guard triggered on an odd/incomplete sample"
    except ValueError as exc:
        odd_ok = True
        odd_record["blocked_odd_or_incomplete"] = True
        odd_record["reason"] = str(exc)
    oc["odd_game_interruption"] = {"no_decision_guard": odd_ok, "detail": odd_record}
    if not odd_ok:
        failures.append("odd-game interruption produced a decision (guard failed)")

    # numeric high-split stress (report-only; separate from the tilt family)
    stress_meta = stress_mean_and_split()

    def _stress_gen(seed):
        return sample_pairs_from_nine_cell(stress_meta["probs"], TOTAL_PAIRS, seed)

    stress_res = run_scenario_oc(
        _stress_gen, fen_assignment, fen_counts, max(1000, OC_REPS // 10), SEED_BASE + 5000, B_INNER
    )
    oc["high_split_stress"] = {
        "candidate_mean_score": stress_meta["candidate_mean_score"],
        "p_wl_or_lw": stress_meta["p_wl_or_lw"],
        "nine_cell_table": {"".join(k): v for k, v in STRESS_NINE_CELL.items()},
        "report_only": True,
        **stress_res,
    }

    for label, bounds in (
        ("delta_0", ("clear_lower95", 0.80, ">=", "min-power")),
        ("delta_-10", ("clear_upper95", 0.11, "<=", "max-error")),
        ("delta_-20", ("clear_upper95", 0.05, "<=", "max-error")),
    ):
        r = oc.get(label)
        if r is None:
            continue
        stat, limit, op, kind = bounds
        val = r[stat]
        if (op == ">=" and val < limit) or (op == "<=" and val > limit):
            failures.append(f"{label}: {stat}={val:.4f} {op} {limit} ({kind})")

    summary = {
        "method": "phase_2_6_fixed_budget_paired_noninferiority",
        "decision_rule": "one-sided 95% LCB (bootstrap 5th percentile) of mean(Y) > mu(-10)",
        "mu_minus_10": MU_MINUS_10,
        "budget_pairs": TOTAL_PAIRS,
        "no_statistical_early_stopping": True,
        "bootstrap": {
            "scheme": "stratified complete-pairs-within-fixed-FEN percentile bootstrap",
            "quantile": 0.05,
            "fen_strata": len(fen_list),
            "fen_counts": dict(fen_counts),
            "inner_b": B_INNER,
        },
        "fen_schedule": {**fen_hashes, "total_pairs": TOTAL_PAIRS, "seed": SEED_BASE},
        "oc_dgp": {
            "base": "empirical q0(S) from retained near-equal opening-bridge cohort",
            "cohort_pairs": n_cohort,
            "shift": "q_theta(S) ~ q0(S)*exp(theta*S), E[S/2]=mu(Delta) for EVERY scenario incl. Delta=0",
            "ordered_outcome_generation": "frozen empirical P(X,Y|S)",
            "scope": "SIMULATION ONLY — not a Phase-3 likelihood; never fit to Phase-3 data",
            "theta_by_scenario": theta_results,
        },
        "oc": oc,
        "simulation_support_failures": support_failures,
        "gate_failures": failures,
        "oc_gate_pass": not failures and not support_failures,
        "conditional_scope": (
            "Conclusion conditional on the fixed FEN suite, bridge schedule, "
            "and pair/seed allocation."
        ),
        "stress_definition": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stress_meta.items()
        },
    }

    def _write(name, data):
        with open(os.path.join(PROTOCOLS_DIR, name), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)

    os.makedirs(PROTOCOLS_DIR, exist_ok=True)
    _write("phase26_fen_schedule.json", summary["fen_schedule"])
    _write("phase26_tilt_calibration.json", {"q0": q0.tolist(), "cond_by_S": cond_p.tolist(), "cohort_pairs": n_cohort})
    _write("phase26_oc_results.json", summary)
    with open(os.path.join(PROTOCOLS_DIR, "phase3_confirmation_nonparametric.md"), "w", encoding="utf-8") as f:
        f.write(protocol_markdown(summary))

    print(json.dumps(
        {"theta": theta_results, "oc_gate_pass": summary["oc_gate_pass"],
         "failures": failures, "support_failures": support_failures}, indent=2))

    if not summary["oc_gate_pass"]:
        print("[phase26-preflight] GATE FAILED — Phase 3 blocked.")
        return 1
    print("[phase26-preflight] PASS — artifacts written; Phase 3 still blocked pending review.")
    return 0


def protocol_markdown(summary: dict) -> str:
    md = []
    a = md.append
    a("# Phase-2.6 Confirmation Protocol (nonparametric) — FROZEN")
    a("")
    a("> Phase 3 (training/final GPU match) remains BLOCKED until this commit + OC gate are "
      "reviewed and execution is explicitly approved.")
    a("")
    for key in (
        "method",
        "decision_rule",
        "mu_minus_10",
        "budget_pairs",
        "bootstrap",
        "fen_schedule",
        "oc_dgp",
        "oc",
        "stress_definition",
        "oc_gate_pass",
        "conditional_scope",
    ):
        if key in summary:
            a(f"## {key}")
            a("")
            a("```json")
            a(json.dumps(summary[key], indent=2, sort_keys=True))
            a("```")
            a("")
    return "\n".join(md)


if __name__ == "__main__":
    sys.exit(main())
