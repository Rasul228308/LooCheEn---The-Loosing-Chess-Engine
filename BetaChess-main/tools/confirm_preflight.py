#!/usr/bin/env python
"""Phase-3 confirmation preflight: calibration + envelope-wide OC gate.

GPU-free Phase-2.5 runner. Executes the frozen adequacy pipeline on the
independent near-equal calibration records, then the envelope-wide CPU
operating-characteristic gate over the exact committed engine, and writes the
tracked ``protocols/phase3_confirmation.md`` + ``protocols/*.json`` artifacts.

Inclusion rules (frozen, never relaxed):
  - Same-checkpoint self-play OR prequalified near-equal pairs
    (archived outcome == inconclusive under its protocol AND
     |candidate_score_rate - 0.5| <= 0.05). Near-equality is NEVER inferred
     from iteration numbers.
  - Protocol-matched to opening_bridge_paired_v1 (reads 200, tau 0.5 first 8
    plies): only retained records with reads==200 and temperature_tau==0.5.
  - Complete color-swapped pairs with parseable two-game scores; known hashes.
  - Every ``*_vs_iter0*`` / ``*_known_weak*`` / ``*_seed*`` record is excluded
    (weak-versus-strong must never calibrate the mu=0.5 nuisance model).

Usage:
  python tools/confirm_preflight.py [--write-settings]
"""

import contextlib
import hashlib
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

from evaluation.pair_confirm import (  # noqa: E402
    CELL_ORDER,
    LETTERS,
    fit_mle_nine,
    gof_parametric_bootstrap,
    lower_one_sided_95,
    representable_split_max,
    score_to_letter,
    simulate_oc_replicates,
    upper_one_sided_95,
)

SHADOW_FILE = os.path.join(ROOT, "datasets", "shadow_sprt_validation.jsonl")
PROTOCOLS_DIR = os.path.join(ROOT, "protocols")
COLOR_REVIEW_THRESHOLD = 0.05
GOF_REPS = int(os.environ.get("CONFIRM_GOF_REPS", "10000"))
OC_REPS = int(os.environ.get("CONFIRM_OC_REPS", "10000"))
CI_REPS = int(os.environ.get("CONFIRM_CI_REPS", "2000"))
SEED_BASE = 20260904


def _sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def parse_pair_tokens(row):
    """Parse complete pairs into (cell_a_letter, cell_b_letter) pairs.

    Each pair token is 's1-s2' where s1 = candidate's first-color game score and
    s2 = the color-swapped game score (relative to the candidate).
    """
    tokens = []
    for p in row.get("pair_outcomes") or []:
        raw = str(p.get("outcome", ""))
        parts = raw.split("-")
        if len(parts) != 2:
            return None
        try:
            s1, s2 = float(parts[0]), float(parts[1])
        except ValueError:
            return None
        if (s1, s2) not in ((0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5),
                            (0.5, 1.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0)):
            return None
        tokens.append((score_to_letter(s1), score_to_letter(s2)))
    return tokens


def evaluate_inclusion(idx, raw, fsha):
    name = str(raw.get("name", ""))
    reason = []
    if not name:
        reason.append("missing name")
    for tok in ("_vs_iter0", "_known_weak", "_seed"):
        if tok in name:
            reason.append(f"weak/unknown-separation or seed-labeled record excluded ({tok})")
            break
    if raw.get("reads") != 200:
        reason.append(f"reads={raw.get('reads')} != 200 (protocol mismatch)")
    if raw.get("temperature_tau") != 0.5:
        reason.append(f"temperature_tau={raw.get('temperature_tau')} != 0.5 (protocol mismatch)")
    if raw.get("outcome") != "inconclusive":
        reason.append("archived outcome was not inconclusive")
    rate = raw.get("candidate_score_rate")
    if rate is None or abs(float(rate) - 0.5) > 0.05:
        reason.append(f"near-equality tolerance violated (|rate-0.5|={abs(float(rate or 0) - 0.5):.3f} > 0.05)")
    tokens = parse_pair_tokens(raw) if not reason else None
    if not reason and tokens is None:
        reason.append("unparseable/incomplete pairs")
    if not reason:
        games = raw.get("games")
        if games is None or games != 2 * len(tokens):
            reason.append(f"incomplete pair accounting (games={games}, pairs={len(tokens)})")
    if not reason and not (raw.get("candidate_hash") and raw.get("baseline_hash")):
        reason.append("missing candidate/baseline hashes")
    same = raw.get("candidate_hash") == raw.get("baseline_hash")
    include = not reason
    return {
        "run_id": f"{os.path.basename(SHADOW_FILE)}:row{idx}",
        "source_file_sha256": fsha,
        "name": name,
        "candidate_hash": raw.get("candidate_hash"),
        "baseline_hash": raw.get("baseline_hash"),
        "self_play_same_checkpoint": bool(same),
        "games": raw.get("games"),
        "complete_pairs": len(tokens or []),
        "reads": raw.get("reads"),
        "evaluation_temperature": raw.get("temperature_tau"),
        "evaluator_version": raw.get("evaluator_version"),
        "outcome": raw.get("outcome"),
        "candidate_score_rate": raw.get("candidate_score_rate"),
        "inclusion": include,
        "exclusion_reason": "; ".join(reason) if reason else None,
    }


def load_inclusion_table():
    fsha = _sha256_file(SHADOW_FILE)
    rows = []
    with open(SHADOW_FILE, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            raw = json.loads(line)
            rows.append(evaluate_inclusion(i, raw, fsha))
    return fsha, rows


def _cohort_pairs(rows):
    tokens = []
    with open(SHADOW_FILE, encoding="utf-8") as f:
        raw_rows = [json.loads(line) for line in f if line.strip()]
    included = {r["run_id"]: r for r in rows if r["inclusion"]}
    for key, meta in included.items():
        idx = int(key.rsplit("row", 1)[1])
        toks = parse_pair_tokens(raw_rows[idx])
        for cell in toks:
            tokens.append((cell, meta["run_id"]))
    return tokens


def compute_nine_counts(tokens):
    counts = np.zeros(9, dtype=float)
    for (a, b), _rid in tokens:
        counts[LETTERS.index(a) * 3 + LETTERS.index(b)] += 1
    return counts


def percentile_ci_bootstrap(counts, n_pairs, replicates, seed):
    rng = np.random.RandomState(seed)
    ds, rs = [], []
    idx_space = np.arange(9)
    for _ in range(replicates):
        sample = rng.choice(idx_space, size=int(n_pairs), replace=True, p=counts / counts.sum())
        boot = np.bincount(sample, minlength=9).astype(float)
        fit = fit_mle_nine(boot, res=140, refine_steps=1)
        ds.append(fit["d"])
        rs.append(fit["rho"])
    ds.sort()
    rs.sort()
    lo = int(round(replicates * 0.025))
    hi = int(round(replicates * 0.975)) - 1
    return {"d_low": ds[lo], "d_high": ds[hi], "rho_low": rs[lo], "rho_high": rs[hi]}


def compute_envelope(dhat, rhohat, ci):
    d_min = max(1e-6, min(dhat - 0.15, ci["d_low"]))
    d_max = min(1.0 - 1e-6, max(dhat + 0.15, ci["d_high"]))
    r_min = max(0.0, min(rhohat - 0.20, ci["rho_low"]))
    r_max = min(1.0, max(rhohat + 0.20, ci["rho_high"]))
    # Feasibility clipping bookkeeping: d in (0,1), rho in [0,1].
    clipped = []
    if (
        ci["d_low"] < d_min - 1e-6
        or ci["d_high"] > d_max + 1e-6
        or ci["rho_low"] < r_min - 1e-6
        or ci["rho_high"] > r_max + 1e-6
    ):
        clipped.append("calibration uncertainty interval clipped by feasibility bounds")
    return d_min, d_max, r_min, r_max, clipped


def build_grid(dhat, rhohat, d_min, d_max, r_min, r_max, ci):
    d_pts = {dhat, d_min, d_max}
    r_pts = {rhohat, r_min, r_max}
    if not (d_min <= ci["d_low"] <= d_max):
        d_pts.add(ci["d_low"])
    if not (d_min <= ci["d_high"] <= d_max):
        d_pts.add(ci["d_high"])
    if not (r_min <= ci["rho_low"] <= r_max):
        r_pts.add(ci["rho_low"])
    if not (r_min <= ci["rho_high"] <= r_max):
        r_pts.add(ci["rho_high"])
    d_pts = sorted(d_pts)
    r_pts = sorted(r_pts)
    return [(d, r) for d in d_pts for r in r_pts], d_pts, r_pts


def run_oc_grid(grid, margin, alpha, beta, max_pairs, reps, base_seed):
    results = {}
    scenarios = {
        "-20": -20.0,
        "-10": -10.0,
        "0": 0.0,
        "+10": 10.0,
    }
    for gi, (d, rho) in enumerate(grid):
        for label, adv in scenarios.items():
            key = f"delta_{label}_d{d:.4f}_rho{rho:.3f}"
            res = simulate_oc_replicates(adv, d, rho, margin, max_pairs, reps, base_seed + gi * 1000)
            n = res["n_replicates"]
            p_acc = res["accept"] / n
            p_rej = res["reject"] / n
            p_inc = res["inconclusive"] / n
            results[key] = {
                "d": d,
                "rho": rho,
                "delta_elo": adv,
                "accept_frac": p_acc,
                "reject_frac": p_rej,
                "inconclusive_frac": p_inc,
                "accept_lo95": lower_one_sided_95(p_acc, n),
                "reject_lo95": lower_one_sided_95(p_rej, n),
                "wrong_accept_hi95": upper_one_sided_95(p_acc, n),
                "wrong_reject_hi95": upper_one_sided_95(p_rej, n),
                "inconclusive_hi95": upper_one_sided_95(p_inc, n),
            }
    return results


def gate_checks(oc_results) -> list[str]:
    failures = []
    for key, r in oc_results.items():
        delta = r["delta_elo"]
        if delta == -20.0 and r["reject_lo95"] < 0.80:
            failures.append(f"{key}: P(reject|-20) lower95={r['reject_lo95']:.3f} < 0.80")
        if delta == -20.0 and r["wrong_accept_hi95"] > 0.05:
            failures.append(f"{key}: P(wrong accept|-20) upper95={r['wrong_accept_hi95']:.3f} > 0.05")
        if delta == -10.0 and r["wrong_accept_hi95"] > 0.06:
            failures.append(f"{key}: P(wrong accept|-10) upper95={r['wrong_accept_hi95']:.3f} > 0.06")
        if delta == 0.0 and r["accept_lo95"] < 0.60:
            failures.append(f"{key}: P(accept|0) lower95={r['accept_lo95']:.3f} < 0.60")
        if delta == 0.0 and r["inconclusive_hi95"] > 0.35:
            failures.append(f"{key}: P(inconclusive|0) upper95={r['inconclusive_hi95']:.3f} > 0.35")
        if delta == 0.0 and r["wrong_reject_hi95"] > 0.11:
            failures.append(f"{key}: P(wrong reject|0) upper95={r['wrong_reject_hi95']:.3f} > 0.11")
        if delta == 10.0 and r["wrong_reject_hi95"] > 0.11:
            failures.append(f"{key}: P(wrong reject|+10) upper95={r['wrong_reject_hi95']:.3f} > 0.11")
    return failures


def color_balance(tokens, n_pairs):
    white = 0.0
    black = 0.0
    for (a, b), _rid in tokens:
        white += {"W": 1.0, "D": 0.5, "L": 0.0}[a]
        black += {"W": 1.0, "D": 0.5, "L": 0.0}[b]
    return (white - black) / max(1, n_pairs)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def write_settings(dhat, rhohat):
    settings_path = os.path.join(ROOT, "settings.json")
    with open(settings_path, encoding="utf-8") as f:
        s = json.load(f)
    block = s.setdefault("experiments", {}).setdefault("position_sampling_confirmation", {})
    block["draw_probability"] = round(dhat, 6)
    block["agreement_rho"] = round(rhohat, 6)
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)
    print(f"[confirm-preflight] settings.json updated: d={dhat:.6f}, rho={rhohat:.6f}")


def protocol_markdown(summary):
    md = []
    a = md.append
    a("# Phase-3 Confirmation Protocol (position sampling) — FROZEN")
    a("")
    a("> Tracked pre-registration. `abfull` did NOT use this rule; it is retrospective_descriptive.")
    a("> Phase 3 (training/final match) remains BLOCKED until this file + the Phase-2.5 commit are reviewed.")
    a("")
    for k in ("protocol", "hypotheses", "budget", "model", "inclusion", "calibration", "gates", "oc", "artifacts"):
        if k in summary:
            a(f"## {k.replace('_', ' ').title()}")
            a("")
            a("```json")
            a(json.dumps(summary[k], indent=2, sort_keys=True))
            a("```")
            a("")
    return "\n".join(md)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--write-settings",
        action="store_true",
        help="write calibrated d/rho into settings.json after gates pass",
    )
    args = ap.parse_args(argv)

    if not os.path.exists(SHADOW_FILE):
        raise SystemExit(f"calibration source missing: {SHADOW_FILE}")
    os.makedirs(PROTOCOLS_DIR, exist_ok=True)

    fsha, table = load_inclusion_table()
    write_json(os.path.join(PROTOCOLS_DIR, "calibration_inclusion_table.json"), table)
    retained = [r for r in table if r["inclusion"]]
    n_pairs_total = sum(r["complete_pairs"] for r in retained)
    tokens = _cohort_pairs(table)
    if len(tokens) != n_pairs_total:
        raise SystemExit("internal mismatch between inclusion table pairs and cohort tokens")
    print(
        f"[confirm-preflight] source sha {fsha[:12]} | records {len(table)} | "
        f"retained {len(retained)} | pairs {n_pairs_total}"
    )

    if n_pairs_total < 500:
        raise SystemExit(
            "calibration_insufficient: too few qualifying complete pairs "
            f"({n_pairs_total}) for stable MLE/bootstrap — do NOT relax inclusion criteria"
        )

    counts = compute_nine_counts(tokens)
    mle = fit_mle_nine(counts)
    dhat, rhohat = mle["d"], mle["rho"]
    ci = percentile_ci_bootstrap(counts, n_pairs_total, CI_REPS, SEED_BASE + 1)
    gof = gof_parametric_bootstrap(counts, dhat, rhohat, GOF_REPS, SEED_BASE + 2)
    gof_pass = gof["p_value"] >= 0.01

    # representability of true color splits
    split_obs = float(counts[CELL_ORDER.index(("W", "L"))] + counts[CELL_ORDER.index(("L", "W"))]) / n_pairs_total
    split_lo95 = lower_one_sided_95(split_obs, n_pairs_total)
    d_min, d_max, r_min, r_max, clipped = compute_envelope(dhat, rhohat, ci)
    rep = representable_split_max([d_min, dhat, d_max], [r_min, rhohat, r_max])
    rep_pass = split_lo95 <= rep["split"] + 1e-12

    cb = color_balance(tokens, n_pairs_total)
    color_pass = abs(cb) <= COLOR_REVIEW_THRESHOLD

    grid, d_pts, r_pts = build_grid(dhat, rhohat, d_min, d_max, r_min, r_max, ci)
    margin = 10.0  # frozen contract margin (settings mirror); alpha/beta 0.05/0.10
    oc = run_oc_grid(grid, margin, 0.05, 0.10, 2000, OC_REPS, SEED_BASE + 10)
    failures = gate_checks(oc)
    nominal_oc = {k: v for k, v in oc.items() if abs(v["d"] - dhat) < 1e-9 and abs(v["rho"] - rhohat) < 1e-9}
    worst = {}
    for metric in ("accept_lo95", "reject_lo95", "wrong_accept_hi95", "wrong_reject_hi95", "inconclusive_hi95"):
        vals = {k: v[metric] for k, v in oc.items()}
        key = min(vals, key=vals.get) if metric.endswith("lo95") else max(vals, key=vals.get)
        worst[metric] = {"key": key, "value": vals[key]}

    # high-split stress coordinate = representability-max coordinate (report-only)
    stress_d, stress_r = rep["d"], rep["rho"]
    stress_split = rep["split"]
    stress_oc = simulate_oc_replicates(0.0, stress_d, stress_r, margin, 2000, max(1000, OC_REPS // 10), SEED_BASE + 99)

    summary = {
        "protocol": {
            "name": "opening_bridge_paired_v1",
            "reads": 200,
            "evaluation_temperature": 0.5,
            "temperature_plies": 8,
            "post_bridge_selection": "deterministic_argmax",
            "maximum_games": 4000,
            "maximum_complete_pairs": 2000,
        },
        "hypotheses": {"H0_advantage_elo": -10.0, "H1_advantage_elo": 0.0, "alpha_one_sided": 0.05, "beta": 0.10},
        "budget": {"max_games": 4000, "max_pairs": 2000, "assertion": "max_games == 2*max_pairs (enforced)"},
        "model": {
            "mu_delta": "1/(1+10^(-delta/400))",
            "single_game": "W=mu-d/2, D=d, L=1-mu-d/2",
            "pair_likelihood": "P(X=a,Y=b)=(1-rho)p_a p_b + rho p_a I[a=b] (agreement-mixture weight rho in [0,1])",
            "nine_cells": CELL_ORDER,
            "S1_disambiguation": "true_color_splits = WL,LW ; double_draw = DD (never collapsed)",
            "high_split_rate": "P(WL or LW), DD excluded",
            "primary_llr": "five-category complete-pair full-game-score LLR (split pairs retained)",
        },
        "inclusion": {
            "source_file": "shadow_sprt_validation.jsonl",
            "source_sha256": fsha,
            "records_total": len(table),
            "records_retained": len(retained),
            "complete_pairs_retained": n_pairs_total,
            "inclusion_rules": [
                "same-checkpoint self-play OR prequalified near-equal (inconclusive AND |rate-0.5|<=0.05)",
                "protocol-matched to opening_bridge_paired_v1 (reads 200, tau 0.5 first 8 plies)",
                "complete color-swapped pairs; known hashes",
                "every *_vs_iter0* / *_known_weak* / *_seed* record excluded (weak-vs-strong must never calibrate)",
            ],
            "excluded_weak_records": sum(1 for r in table if "iter0" in (r.get("name") or "")),
        },
        "calibration": {
            "estimator": "nine-cell MLE at mu=0.5 over retained pairs",
            "d_hat": dhat,
            "rho_hat": rhohat,
            "mle_max_ll": mle["max_ll"],
            "bootstrap_ci_95": ci,
            "bootstrap_ci_replicates": CI_REPS,
            "observed_nine_cell_counts": counts.astype(int).tolist(),
            "observed_split_rate": split_obs,
            "observed_split_lower95": split_lo95,
            "color_balance_white_minus_black": cb,
            "color_balance_review_threshold": COLOR_REVIEW_THRESHOLD,
            "envelope": {"d_min": d_min, "d_max": d_max, "rho_min": r_min, "rho_max": r_max, "clipping": clipped},
        },
        "gates": {
            "gof": gof,
            "gof_pass_rule": "parametric bootstrap deviance p >= 0.01",
            "gof_pass": gof_pass,
            "representability": {
                "max_representable_split_over_envelope": rep["split"],
                "max_split_coordinate": [rep["d"], rep["rho"]],
                "pass_rule": "observed one-sided 95% lower bound must not exceed the model maximum",
                "pass": rep_pass,
            },
            "color_balance_pass_rule": f"|white-black| <= {COLOR_REVIEW_THRESHOLD}",
            "color_balance_pass": color_pass,
        },
        "oc": {
            "grid": [{"d": d, "rho": r} for d, r in grid],
            "grid_point_count": len(grid),
            "replicates_per_cell": OC_REPS,
            "nominal": dict(nominal_oc),
            "worst_case_over_grid": worst,
            "pass_failures": failures,
            "oc_gate_pass": not failures,
        },
        "high_split_stress": {
            "coordinate_d_rho": [stress_d, stress_r],
            "expected_split_rate_wl_or_lw": stress_split,
            "report_only": True,
            "oc_summary": {
                "accept_frac": stress_oc["accept"] / stress_oc["n_replicates"],
                "reject_frac": stress_oc["reject"] / stress_oc["n_replicates"],
                "inconclusive_frac": stress_oc["inconclusive"] / stress_oc["n_replicates"],
            },
            "note": "worst-representable high-split robustness cell, reported separately; NOT empirical calibration",
        },
        "artifacts": ["protocols/phase3_confirmation.md", "protocols/calibration_inclusion_table.json"],
    }

    overall = gof_pass and rep_pass and color_pass and not failures and not clipped
    summary["overall_pass"] = bool(overall)
    summary["oc"]["oc_gate_pass"] = not failures
    summary["oc"]["pass_failures"] = failures
    summary["blocked_reason"] = None if overall else (
        "model misspecification: nine-cell agreement-mixture fit p<0.01 and/or "
        "split representability / color-balance / envelope OC gate failed — "
        "Phase 3 must NOT begin without an explicit reviewed redesign"
    )
    print(json.dumps(
        {"d_hat": dhat, "rho_hat": rhohat, "ci": ci, "gof": gof, "split_obs": split_obs,
         "split_lo95": split_lo95, "max_rep_split": rep["split"], "color_balance": cb,
         "grid_points": len(grid), "oc_failures": failures, "overall_pass": overall},
        indent=2))

    # Artifacts are ALWAYS written so a failed gate is recorded in version
    # history (never silently dropped); settings are only ever written on pass.
    write_json(os.path.join(PROTOCOLS_DIR, "oc_results.json"), summary["oc"])
    with open(os.path.join(PROTOCOLS_DIR, "phase3_confirmation.md"), "w", encoding="utf-8") as f:
        f.write(protocol_markdown(summary))

    if not overall:
        print("[confirm-preflight] GATE FAILED — Phase 3 blocked; no settings write; artifacts recorded.")
        if args.write_settings:
            print("  (settings NOT written)")
        return 1

    if args.write_settings:
        write_settings(dhat, rhohat)
    print("[confirm-preflight] PASS — protocols/phase3_confirmation.md written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
