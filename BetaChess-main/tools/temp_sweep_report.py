#!/usr/bin/env python
"""Offline report for the temperature sweep (--sweep temp).

Consumes the driver's durable artifacts (logs/sweep_plan.json,
logs/sweep_metrics.jsonl, logs/sweep_arm_summaries.jsonl) plus the existing
book/search/gate JSONLs and applies the PRE-REGISTERED decision rules:

  - Strength (descriptive, no false-pairing claim): candidate mean
    value_accuracy and win_move_top5 must be >= control - 0.02.
  - Production gate: same threshold vs the (1.0, moves=12) arm.
  - Diversity boostrap (per-game, over this arm's gate records): the 95% UCB
    of delta(early_threefold@16) vs control must be < 0, and
    delta(fraction_in_top_prefixes) must improve by >= 0.01 absolute.
  - Policy guardrail: non-finite CE/KL or legal-policy-mass outside 1e-6
    rejects the arm; CE/KL >= control + 0.05 flags it (ineligible).

Outcome: provisional_candidate(tau*) | revert | inconclusive.

Optional bootstrap subcommand performs a paired per-position comparison of
two checkpoints over the Watkins corpus using the SAME scoring core
(tools/validate_book.score_corpus) — a checkpoint comparison, not a
treatment replicate.

Usage:
  python -m tools.temp_sweep_report summary [--json logs/sweep_report.json]
                                            [--png logs/temp_sweep_diag.png]
  python -m tools.temp_sweep_report bootstrap --ckpt-a <p> --ckpt-b <p>
                                            [--positions 1500 --seed 7]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LOG_DIR = os.path.join(ROOT, "logs")
PLAN_PATH = os.path.join(LOG_DIR, "sweep_plan.json")
METRICS_PATH = os.path.join(LOG_DIR, "sweep_metrics.jsonl")
SUMMARIES_PATH = os.path.join(LOG_DIR, "sweep_arm_summaries.jsonl")
DATASETS_DIR = os.path.join(ROOT, "datasets")

STRENGTH_TOL = 0.02            # value_accuracy / win_top5 non-regression bound
SCREEN_KILL = 0.04             # wide screening kill band (3-iter noise)
POLICY_TOL = 0.05              # practical CE/KL tolerance vs control
PREFIX_IMPROVE = 0.01          # declared min repeated-prefix improvement
COVERAGE_MIN = 0.999


def _iter_jsonl(path: str):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def _load_plan() -> dict | None:
    if os.path.exists(PLAN_PATH):
        with open(PLAN_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


def _arm_summaries() -> list[dict]:
    return list(_iter_jsonl(SUMMARIES_PATH))


def _gate_records_for(iters: list[int]) -> list[dict]:
    from tools.quality_gate_report import load_records

    out = []
    for it in iters:
        out.extend(load_records(os.path.join(DATASETS_DIR, f"iter{it}")))
    return out


def _early_threefold16(records: list[dict]) -> float | None:
    if not records:
        return None
    n = len(records)
    c = sum(1 for r in records
            if r.get("termination_reason") == "threefold_repetition"
            and int(r.get("ply_count", 0)) <= 16)
    return c / n


def _top_prefix_fraction(records: list[dict], prefix_plies: int = 8, top_k: int = 10) -> float | None:
    if not records:
        return None
    from collections import Counter

    counts = Counter(tuple((r.get("uci_moves") or [])[:prefix_plies]) for r in records)
    total = sum(counts.values())
    if not total:
        return None
    top = sum(n for _, n in counts.most_common(top_k))
    return top / total


# ---------------------------------------------------------------------------
# Decision gates (pre-registered; descriptive, no false-pairing claim)
# ---------------------------------------------------------------------------


def _bootstrap_rate_delta(records_a, records_b, metric, n_boot=2000, seed=7):
    """Per-game bootstrap of a rate difference between two arms' gate records.

    Descriptive uncertainty over the observed self-play games within this
    sweep — NOT a randomized-treatment CI (arms share a lineage).
    """
    import random

    rng = random.Random(seed)

    def _rate(records):
        if metric == "early_threefold16":
            return _early_threefold16(records), len(records)
        return _top_prefix_fraction(records), len(records)

    ra, na = _rate(records_a)
    rb, nb = _rate(records_b)
    if ra is None or rb is None or na == 0 or nb == 0:
        return None, None, None
    deltas = []
    for _ in range(n_boot):
        da = _rate(rng.choices(records_a, k=na))[0]
        db = _rate(rng.choices(records_b, k=nb))[0]
        if da is not None and db is not None:
            deltas.append(da - db)
    if not deltas:
        return None, None, None
    deltas.sort()
    return (float(statistics.fmean(deltas)),
            float(deltas[int(0.025 * len(deltas))]),
            float(deltas[int(0.975 * len(deltas))]))


def _decision(summaries: dict) -> dict:
    ctrl30 = summaries.get("tau_1.00_moves_30") or summaries.get("tau_1.00_moves_30_stage2")
    ctrl12 = summaries.get("prod_1.00_moves_12")
    missing = []
    if ctrl30 is None:
        missing.append("(1.0,moves=30) control summary absent")
    if ctrl12 is None:
        missing.append("(1.0,moves=12) production control summary absent")

    def eligibility(s):
        if s["coverage"] < COVERAGE_MIN:
            return "coverage < 0.999"
        if not s["policy_guardrail_ok"]:
            return "policy guardrail failed: " + "; ".join(s["policy_guardrail_reasons"])
        if s["value_accuracy_mean"] is None or s["win_top5_mean"] is None:
            return "missing book metrics"
        if ctrl30 and ctrl30["value_accuracy_mean"] is not None:
            if s["value_accuracy_mean"] < ctrl30["value_accuracy_mean"] - STRENGTH_TOL:
                return "value_accuracy < ctrl30 - 0.02"
            if s["win_top5_mean"] < ctrl30["win_top5_mean"] - STRENGTH_TOL:
                return "win_top5 < ctrl30 - 0.02"
        if ctrl12 and ctrl12["value_accuracy_mean"] is not None:
            if s["value_accuracy_mean"] < ctrl12["value_accuracy_mean"] - STRENGTH_TOL:
                return "value_accuracy < prod ctrl12 - 0.02"
            if s["win_top5_mean"] < ctrl12["win_top5_mean"] - STRENGTH_TOL:
                return "win_top5 < prod ctrl12 - 0.02"
        if (
            ctrl30
            and ctrl30["policy_ce_mean"] is not None
            and s["policy_ce_mean"] is not None
            and s["policy_ce_mean"] > ctrl30["policy_ce_mean"] + POLICY_TOL
        ):
            return "policy_ce > ctrl30 + 0.05"
        if (
            ctrl30
            and ctrl30["policy_kl_mean"] is not None
            and s["policy_kl_mean"] is not None
            and s["policy_kl_mean"] > ctrl30["policy_kl_mean"] + POLICY_TOL
        ):
            return "policy_kl > ctrl30 + 0.05"
        if ctrl30:
            recs = _gate_records_for(s["pipeline_iterations"])
            ctrl_recs = _gate_records_for(ctrl30["pipeline_iterations"])
            md, lo, hi = _bootstrap_rate_delta(recs, ctrl_recs, "early_threefold16")
            if hi is None or hi >= 0.0:
                return "early_threefold@16 UCB >= 0 (no diversity win vs ctrl30)"
            mp, lp, hp = _bootstrap_rate_delta(recs, ctrl_recs, "top_prefix")
            if mp is None or mp >= -PREFIX_IMPROVE:
                return "repeated-prefix improvement < 0.01"
        return None

    eligible = []
    details = {}
    for arm_id, s in sorted(summaries.items()):
        if s["stage"] != 1 and not s.get("is_candidate"):
            continue
        reason = eligibility(s)
        details[arm_id] = reason or "ELIGIBLE"
        if reason is None:
            eligible.append(s)
    eligible.sort(key=lambda e: (e["early_threefold16"], -e["value_accuracy_mean"]))
    if missing:
        return {"outcome": "inconclusive", "reason": "required controls missing",
                "missing": missing, "eligible": eligible, "details": details}
    if not eligible:
        return {"outcome": "revert",
                "reason": "no arm cleared every pre-registered gate; retain tau=1.0,moves=12",
                "missing": missing, "eligible": eligible, "details": details}
    best = eligible[0]
    return {
        "outcome": "provisional_candidate",
        "tau_star": best["temperature"],
        "arm_id": best["arm_id"],
        "reason": "directional candidate meets descriptive gates; "
                  "branch-from-common-checkpoint confirmation required before production change",
        "missing": missing,
        "eligible": [{"arm_id": e["arm_id"], "temperature": e["temperature"]} for e in eligible],
        "details": details,
    }


# ---------------------------------------------------------------------------
# Reports / CLI
# ---------------------------------------------------------------------------


def _render_markdown(summaries: dict, decision: dict) -> str:
    plan = _load_plan() or {}
    lines = ["# Temperature sweep report", ""]
    lines.append(f"- sweep_id: {plan.get('sweep_id', '?')}")
    lines.append(f"- git_sha: {plan.get('git_sha', '?')}")
    lines.append(f"- settings_sha256: {plan.get('settings_sha256', '?')}")
    lines.append(f"- started: {plan.get('started_at_utc', '?')}")
    lines.append(f"- decision: **{decision['outcome']}**")
    if decision.get("reason"):
        lines.append(f"- reason: {decision['reason']}")
    if decision.get("missing"):
        lines.append(f"- missing: {', '.join(decision['missing'])}")
    lines.append("")
    lines.append("| arm | tau | moves | stage | coverage | val_acc | win_top1 | win_top5 | "
                 "early3f16 | prefix_conc | policy_ce | policy_kl | guardrail |")
    lines.append("|----|-----|-------|-------|----------|---------|----------|----------|"
                 "----------|-------------|-----------|-----------|-----------|")
    for arm_id in sorted(summaries):
        s = summaries[arm_id]
        lines.append(
            f"| {arm_id} | {s['temperature']} | {s['temperature_moves']} | {s.get('stage','')} "
            f"| {s.get('coverage') or 0:.3f} | {s.get('value_accuracy_mean') or 0:.4f} "
            f"| {s.get('win_top1_mean') or 0:.4f} | {s.get('win_top5_mean') or 0:.4f} "
            f"| {s.get('early_threefold16') or 0:.4f} | {s.get('fraction_in_top_prefixes') or 0:.4f} "
            f"| {s.get('policy_ce_mean') or 0:.4f} | {s.get('policy_kl_mean') or 0:.4f} "
            f"| {'OK' if s.get('policy_guardrail_ok') else 'FAIL'} |"
        )
    lines.append("")
    lines.append("## Gate details")
    for arm_id, d in sorted(decision.get("details", {}).items()):
        lines.append(f"- `{arm_id}`: {d}")
    lines.append("")
    lines.append("## Interpretation")
    lines.append(
        "Sequential arms share a model lineage, so these are directional "
        "trajectory comparisons, NOT a paired experiment. Formal "
        "non-inferiority requires a branch-from-common-checkpoint A/B; "
        "production settings are unchanged unless branch_confirmed."
    )
    return "\n".join(lines)


def _plot_png(summaries: dict, path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[report] plot skipped: {exc}")
        return
    stage1 = sorted([s for s in summaries.values() if s.get("stage") == 1], key=lambda s: s["temperature"])
    temps = [s["temperature"] for s in stage1]
    figs, axes = plt.subplots(3, 2, figsize=(12, 12))
    _plot = [
        ("value_accuracy_mean", "Book value accuracy", "value_accuracy", 0.84),
        ("win_top5_mean", "Book win_move_top5", "win_top5", 0.66),
        ("policy_ce_mean", "Policy CE", "policy_ce", None),
        ("early_threefold16", "Early threefold rate @16", "early3f@16", None),
        ("fraction_in_top_prefixes", "Repeated-prefix concentration", "fraction", None),
        ("policy_kl_mean", "Policy KL", "policy_kl", None),
    ]
    for (key, title, ylabel, hline), ax in zip(
        _plot, [ax for row in axes for ax in row], strict=False
    ):
        vals = [s.get(key) for s in stage1]
        if not all(v is not None for v in vals):
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
        else:
            ax.plot(temps, vals, marker="o")
            if hline is not None:
                ax.axhline(hline, color="tab:red", ls="--", lw=1)
        ax.set_xlabel("tau")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    figs.suptitle("Temperature sweep — stage-1 screening")
    figs.tight_layout()
    figs.savefig(path, dpi=130)
    print(f"[report] png -> {path}")


def summary(out_json: str | None, out_md: str | None, png: str | None) -> dict:
    summaries = {s["arm_id"]: s for s in _arm_summaries()}
    if not summaries:
        raise SystemExit("no arm summaries yet — run the sweep first")
    decision = _decision(summaries)
    report = {"plan": _load_plan() or {}, "summaries": summaries, "decision": decision}
    md = _render_markdown(summaries, decision)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[report] json -> {out_json}")
    if out_md:
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"[report] markdown -> {out_md}")
    print(md)
    if png and any(s.get("stage") == 1 for s in summaries.values()):
        _plot_png({k: v for k, v in summaries.items() if v.get("stage") == 1}, png)
    return report


def _bootstrap(ckpt_a: str, ckpt_b: str, positions: int, seed: int) -> None:
    from tools.validate_book import score_corpus

    results_a, metrics_a = score_corpus(ckpt_a, reads=0, positions=positions, seed=seed)
    results_b, metrics_b = score_corpus(ckpt_b, reads=0, positions=positions, seed=seed)
    common = {}
    for ra in results_a:
        common.setdefault(ra["fen"], {})["a"] = ra
    for rb in results_b:
        if rb["fen"] in common:
            common[rb["fen"]]["b"] = rb
    pairs = [v for v in common.values() if "a" in v and "b" in v]
    import random

    rng = random.Random(seed)
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}

    def _correct(r):
        t = val_target.get(r["classification"])
        if t is None:
            return None
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    diffs = []
    for p in pairs:
        ca, cb = _correct(p["a"]), _correct(p["b"])
        if ca is None or cb is None:
            continue
        diffs.append(int(ca) - int(cb))
    if not diffs:
        print("no common usable positions")
        return
    n = len(diffs)
    mean = statistics.fmean(diffs)
    boots = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(2000))
    print(f"[bootstrap] n={n} mean_delta(a-b)={mean:.4f} "
          f"95% CI=[{boots[50]:.4f},{boots[1949]:.4f}]")
    print(f"  metrics_a value_accuracy={metrics_a['value_accuracy']} "
          f"win_top5={metrics_a['win_move_top5']}")
    print(f"  metrics_b value_accuracy={metrics_b['value_accuracy']} "
          f"win_top5={metrics_b['win_move_top5']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("summary")
    ps.add_argument("--json", default=os.path.join(LOG_DIR, "sweep_report.json"))
    ps.add_argument("--md", default=os.path.join(LOG_DIR, "sweep_report.md"))
    ps.add_argument("--png", default=os.path.join(LOG_DIR, "temp_sweep_diag.png"))
    pb = sub.add_parser("bootstrap")
    pb.add_argument("--ckpt-a", required=True)
    pb.add_argument("--ckpt-b", required=True)
    pb.add_argument("--positions", type=int, default=1500)
    pb.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        summary(args.json, args.md, args.png)
    elif args.cmd == "bootstrap":
        _bootstrap(args.ckpt_a, args.ckpt_b, args.positions, args.seed)


if __name__ == "__main__":
    main()
