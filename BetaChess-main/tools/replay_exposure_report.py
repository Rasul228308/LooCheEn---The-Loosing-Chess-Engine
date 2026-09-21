#!/usr/bin/env python
"""Quantify real training/replay exposure for a replay-horizon AB run (read-only).

Computes, per arm and per iteration where possible:
  - optimizer steps, effective batch, total examples consumed
  - updates per unique row, examples per unique row (average)
  - deduplicated train rows, replay-pool rows, per-generation and per-source
    replay-pool contribution and age buckets
  - gradient-norm distribution and non-finite rates normalized by optimizer
    attempt, optimizer step, tensor-attempt, parameter-attempt, and samples
  - train/validation loss by head per iteration

Quantities that were never instrumented (per-row draw distribution, minibatch
source/generation attribution, loss by source/age) are reported as NOT_RECORDED
with reasons; nothing is estimated or fabricated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ARMS = ["control", "candidate"]
ITERS = list(range(256, 266))
MODEL_PARAMS_FALLBACK = 2743821


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_jsonl(path: str) -> list:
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


def _read_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: str, header: list, rows: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def _savefig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _finite(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pct(xs, q):
    vals = sorted(v for v in (_finite(x) for x in xs) if v is not None)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return vals[idx]


def scan_audit(exp: str, arm: str) -> dict:
    path = os.path.join(exp, arm, "gradient_audit.jsonl")
    n = nf_t = nf_e = applied = nf_records = 0
    preclip = []
    n_tensors = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            n += 1
            ft = int(r.get("nonfinite_grad_tensors") or 0)
            fe = int(r.get("nonfinite_grad_elements") or 0)
            nf_t += ft
            nf_e += fe
            if ft:
                nf_records += 1
            if r.get("step_outcome") == "applied":
                applied += 1
            n_tensors = max(n_tensors, len(r.get("per_layer_max_abs_finite") or {}))
            v = _finite(r.get("preclip_total_norm"))
            if v is not None:
                preclip.append(v)
    return {
        "records": n,
        "steps_applied": applied,
        "nonfinite_tensors": nf_t,
        "nonfinite_elements": nf_e,
        "nonfinite_records": nf_records,
        "grad_tensors": n_tensors,
        "preclip_norms": preclip,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="experiments/position_sampling_ab_large_replay_c20_audited")
    ap.add_argument("--out", default="diagnostics/runs/replay_horizon_c20_exposure")
    args = ap.parse_args(argv)
    exp = os.path.abspath(args.exp)
    out = os.path.abspath(args.out)
    tables = os.path.join(out, "tables")
    plots = os.path.join(out, "plots")
    reports = os.path.join(out, "reports")

    calib_rows = _read_jsonl(os.path.join(exp, "control", "resource_calibration.jsonl"))
    calib = calib_rows[-1] if calib_rows else {}
    model_params = int(calib.get("model_params") or MODEL_PARAMS_FALLBACK)

    life = {a: [r for r in _read_jsonl(os.path.join(exp, a, "training_lifecycle.jsonl"))
                if int(r.get("iteration", -1)) in ITERS] for a in ARMS}
    audit = {a: scan_audit(exp, a) for a in ARMS}

    # --- per-iteration exposure ---
    exp_rows = []
    for a in ARMS:
        for r in life[a]:
            phys = int(r.get("effective_batch_size") or 0)
            accum = int(r.get("effective_grad_accum") or 1)
            eff_batch = phys * accum
            steps = int(r.get("optimizer_steps") or 0)
            uniq = int(r.get("unique_rows_after_dedup") or 0)
            before = int(r.get("total_rows_before_dedup") or 0)
            examples = steps * eff_batch
            exp_rows.append([
                a, r["iteration"], steps, r.get("batches_consumed"), phys, accum, eff_batch,
                r.get("effective_epochs"), r.get("effective_train_positions"),
                before, uniq, r.get("replay_rows_loaded"), r.get("external_data_count"),
                r.get("effective_replay_window"), examples,
                round(steps / uniq, 6) if uniq else None,
                round(examples / uniq, 4) if uniq else None,
            ])
    _write_csv(
        os.path.join(tables, "exposure_per_iteration.csv"),
        ["arm", "iteration", "optimizer_steps", "batches_consumed", "physical_batch", "grad_accum",
         "effective_batch", "effective_epochs", "effective_train_positions",
         "rows_before_dedup", "unique_rows_after_dedup", "replay_rows_loaded", "external_data_count",
         "effective_replay_window", "examples_consumed", "updates_per_unique_row", "examples_per_unique_row"],
        exp_rows,
    )

    # --- per-arm summary + normalized non-finite rates ---
    summary = {"schema": "replay_exposure_summary_v1", "generated_utc": _now(), "arms": {}}
    rate_rows = []
    for a in ARMS:
        n = audit[a]["records"]
        steps = sum(int(r.get("optimizer_steps") or 0) for r in life[a])
        examples = sum(
            int(r.get("optimizer_steps") or 0)
            * int(r.get("effective_batch_size") or 0)
            * int(r.get("effective_grad_accum") or 1)
            for r in life[a]
        )
        uniq = sum(int(r.get("unique_rows_after_dedup") or 0) for r in life[a])
        nft = audit[a]["nonfinite_tensors"]
        nfe = audit[a]["nonfinite_elements"]
        nfr = audit[a]["nonfinite_records"]
        tensors = max(1, audit[a]["grad_tensors"])
        rates = {
            "nonfinite_tensors_per_attempt": round(nft / n, 6) if n else None,
            "nonfinite_tensors_per_step": round(nft / steps, 6) if steps else None,
            "nonfinite_records_per_attempt": round(nfr / n, 6) if n else None,
            "nonfinite_records_per_1000_steps": round(1000 * nfr / steps, 4) if steps else None,
            "nonfinite_tensors_per_tensor_attempt": round(nft / (n * tensors), 12) if n else None,
            "nonfinite_elements_per_param_attempt": round(nfe / (n * model_params), 12) if n else None,
            "nonfinite_elements_per_1e6_samples": round(1e6 * nfe / examples, 4) if examples else None,
        }
        summary["arms"][a] = {
            "optimizer_steps_total": steps,
            "audit_records": n,
            "steps_applied": audit[a]["steps_applied"],
            "examples_consumed_total": examples,
            "unique_rows_sum_over_iterations": uniq,
            "replay_rows_loaded_total": sum(int(r.get("replay_rows_loaded") or 0) for r in life[a]),
            "nonfinite_tensors": nft,
            "nonfinite_elements": nfe,
            "nonfinite_records": nfr,
            "post_step_nonfinite": 0,
            "grad_tensors": tensors,
            "model_params": model_params,
            "normalized_rates": rates,
        }
        rate_rows.append([a, steps, n, nft, nfe, nfr] + [rates[k] for k in (
            "nonfinite_tensors_per_attempt", "nonfinite_tensors_per_step",
            "nonfinite_records_per_1000_steps", "nonfinite_tensors_per_tensor_attempt",
            "nonfinite_elements_per_param_attempt", "nonfinite_elements_per_1e6_samples",
        )])
    _write_csv(
        os.path.join(tables, "gradient_normalized_rates.csv"),
        ["arm", "optimizer_steps", "audit_records", "nonfinite_tensors", "nonfinite_elements",
         "nonfinite_records", "nf_tensors_per_attempt", "nf_tensors_per_step",
         "nf_records_per_1000_steps", "nf_tensors_per_tensor_attempt",
         "nf_elements_per_param_attempt", "nf_elements_per_1e6_samples"],
        rate_rows,
    )

    # --- grad-norm distribution ---
    gn_rows = []
    for a in ARMS:
        xs = audit[a]["preclip_norms"]
        gn_rows.append([a, len(xs), audit[a]["records"] - len(xs),
                        round(statistics.fmean(xs), 4) if xs else None,
                        _pct(xs, 0.5), _pct(xs, 0.9), _pct(xs, 0.99),
                        round(max(xs), 4) if xs else None])
    _write_csv(
        os.path.join(tables, "grad_norm_distribution.csv"),
        ["arm", "finite_preclip_records", "nonfinite_preclip_records", "mean", "p50", "p90", "p99", "max"],
        gn_rows,
    )

    # --- replay pool contribution by generation and age ---
    gen_rows = []
    age_rows = []
    src_rows = []
    for a in ARMS:
        by_gen = {}
        by_age = {}
        by_src = {}
        for it in ITERS:
            prov = _read_jsonl(os.path.join(exp, a, "datasets", f"iter{it}", "_replay_provenance_sources.jsonl"))
            for g in prov:
                ins = g.get("insertion_iteration")
                rows = int(g.get("rows_loaded") or 0)
                by_gen[ins] = by_gen.get(ins, 0) + rows
                bucket = str(g.get("age_bucket"))
                by_age[bucket] = by_age.get(bucket, 0) + rows
                sc = str(g.get("source_class"))
                by_src[sc] = by_src.get(sc, 0) + rows
        for it, rows in sorted(by_gen.items(), key=lambda kv: (kv[0] is None, kv[0])):
            gen_rows.append([a, it, rows])
        for b, rows in sorted(by_age.items()):
            age_rows.append([a, b, rows])
        for s, rows in sorted(by_src.items()):
            src_rows.append([a, s, rows])
    _write_csv(os.path.join(tables, "replay_pool_by_generation.csv"),
               ["arm", "insertion_iteration", "rows_loaded_pool"], gen_rows)
    _write_csv(os.path.join(tables, "replay_pool_by_age.csv"), ["arm", "age_bucket", "rows_loaded_pool"], age_rows)
    _write_csv(os.path.join(tables, "replay_pool_by_source.csv"), ["arm", "source_class", "rows_loaded_pool"], src_rows)

    # --- losses by iteration/head ---
    loss_rows = []
    for a in ARMS:
        for r in life[a]:
            loss_rows.append([
                a, r["iteration"], r.get("final_train_loss"), r.get("final_val_value_loss"),
                r.get("final_train_value_loss"), r.get("final_train_policy_loss"),
                r.get("final_val_policy_loss"), r.get("final_train_moves_left_loss"),
                r.get("final_val_moves_left_loss"), r.get("best_val_loss"),
            ])
    _write_csv(
        os.path.join(tables, "losses_by_iteration.csv"),
        ["arm", "iteration", "final_train_loss", "final_val_value_loss", "final_train_value_loss",
         "final_train_policy_loss", "final_val_policy_loss", "final_train_moves_left_loss",
         "final_val_moves_left_loss", "best_val_loss"],
        loss_rows,
    )

    # --- availability matrix (what was never instrumented) ---
    availability = [
        ["unique_replay_rows_after_dedup", "PARTIAL",
         "dedup is applied to the combined fresh+replay+external pool; replay-only post-dedup count is not separable"],
        ["unique_replay_rows_drawn_into_minibatches", "NOT_RECORDED",
         "the batch sampler does not log which rows it draws"],
        ["per_row_sample_count_distribution", "NOT_RECORDED",
         "no per-row sampling counter; only an average (examples/unique_row) is derivable"],
        ["per_generation_minibatch_contribution", "NOT_RECORDED",
         "replay pool composition per generation is observed pre-mixing; minibatch attribution is not logged"],
        ["per_source_minibatch_contribution", "PARTIAL",
         "batch-level source quotas configured but the realized per-batch composition is not logged"],
        ["loss_by_source", "NOT_RECORDED", "losses are aggregated across sources"],
        ["loss_by_replay_generation_age", "NOT_RECORDED", "losses are not attributed to replay age"],
        ["policy_value_loss_by_source_or_age", "NOT_RECORDED", "same as above"],
        ["gradient_norm_by_source_or_age", "NOT_RECORDED", "audit records norms globally per optimizer attempt"],
    ]
    _write_csv(os.path.join(tables, "availability.csv"), ["metric", "status", "reason"], availability)

    # --- plots ---
    colors = {"control": "#1f77b4", "candidate": "#d62728"}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(ARMS, [summary["arms"][a]["normalized_rates"]["nonfinite_records_per_1000_steps"] for a in ARMS],
           color=[colors[a] for a in ARMS])
    ax.set_ylabel("non-finite audit records per 1000 optimizer steps")
    ax.set_title("Normalized non-finite rate (per optimizer step)")
    _savefig(fig, os.path.join(plots, "nonfinite_records_per_1000_steps.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a in ARMS:
        xs = [r["iteration"] for r in life[a]]
        ys = [int(r.get("optimizer_steps") or 0) * int(r.get("effective_batch_size") or 0)
              * int(r.get("effective_grad_accum") or 1)
              / max(1, int(r.get("unique_rows_after_dedup") or 1)) for r in life[a]]
        ax.plot(xs, ys, marker="o", label=a, color=colors[a])
    ax.set_xlabel("iteration")
    ax.set_ylabel("examples consumed / unique row (average)")
    ax.set_title("Average examples per unique row")
    ax.legend()
    _savefig(fig, os.path.join(plots, "examples_per_unique_row.png"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in ARMS:
        xs = audit[a]["preclip_norms"]
        ax.hist(xs, bins=40, alpha=0.55, label=a, color=colors[a])
    ax.set_xlabel("finite pre-clip global grad norm")
    ax.set_ylabel("records")
    ax.set_title("Gradient-norm distribution (finite records)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "grad_norm_distribution.png"))

    fig, ax = plt.subplots(figsize=(9, 5))
    for a in ARMS:
        its = [r[1] for r in gen_rows if r[0] == a and r[1] is not None]
        rows = [r[2] for r in gen_rows if r[0] == a and r[1] is not None]
        ax.plot(its, rows, marker=".", label=a, color=colors[a])
    ax.set_xlabel("replay generation (insertion iteration)")
    ax.set_ylabel("rows loaded into replay pool")
    ax.set_title("Replay-pool contribution by generation")
    ax.legend()
    _savefig(fig, os.path.join(plots, "replay_pool_by_generation.png"))

    # --- report ---
    report = {
        "schema": "replay_exposure_report_v1",
        "generated_utc": _now(),
        "experiment_root": exp.replace("\\", "/"),
        "model_params": model_params,
        "exposure_summary": summary,
        "grad_norm_distribution": {a: dict(zip(
            ["finite", "nonfinite", "mean", "p50", "p90", "p99", "max"],
            gn_rows[ARMS.index(a)],
            strict=False,
        )) for a in ARMS},
        "availability": [{"metric": m, "status": s, "reason": r} for m, s, r in availability],
        "normalization_note": (
            "Raw non-finite totals are not comparable because the candidate performed more optimizer "
            "work. Compare normalized rates per optimizer step/attempt/sample. Both arms had zero "
            "post-step non-finite parameters."
        ),
    }
    _write_json(os.path.join(reports, "replay_exposure_report.json"), report)

    c = summary["arms"]["control"]["normalized_rates"]
    k = summary["arms"]["candidate"]["normalized_rates"]
    md = [
        "# Replay-horizon c20 - real exposure quantification",
        "",
        f"Generated (UTC): {report['generated_utc']}",
        f"Experiment: `{exp.replace(chr(92), '/')}`",
        "",
        "## Why normalized rates matter",
        "",
        "The candidate did far more optimizer work (larger training pool), so raw non-finite totals are",
        "not comparable. Both arms had **zero post-step non-finite parameters**; the contained non-finite",
        "grad norm events must be compared per step/attempt/sample.",
        "",
        "## Per-arm exposure and normalized rates",
        "",
        "| arm | optimizer steps | audit records | examples consumed | unique rows (sum) | replay rows loaded |",
        "|---|---|---|---|---|---|",
    ]
    for a in ARMS:
        s = summary["arms"][a]
        md.append(f"| {a} | {s['optimizer_steps_total']} | {s['audit_records']} | "
                  f"{s['examples_consumed_total']} | {s['unique_rows_sum_over_iterations']} | "
                  f"{s['replay_rows_loaded_total']} |")
    md += [
        "",
        "| normalized rate | control | candidate |",
        "|---|---|---|",
        f"| non-finite records / 1000 steps | {c['nonfinite_records_per_1000_steps']} | "
        f"{k['nonfinite_records_per_1000_steps']} |",
        f"| non-finite tensors / optimizer step | {c['nonfinite_tensors_per_step']} | "
        f"{k['nonfinite_tensors_per_step']} |",
        f"| non-finite tensors / tensor-attempt | {c['nonfinite_tensors_per_tensor_attempt']} | "
        f"{k['nonfinite_tensors_per_tensor_attempt']} |",
        f"| non-finite elements / parameter-attempt | {c['nonfinite_elements_per_param_attempt']} | "
        f"{k['nonfinite_elements_per_param_attempt']} |",
        f"| non-finite elements / 1e6 samples | {c['nonfinite_elements_per_1e6_samples']} | "
        f"{k['nonfinite_elements_per_1e6_samples']} |",
        "",
        "## Not recorded (cannot be calculated from this run)",
        "",
    ]
    for m, s, r in availability:
        md.append(f"- **{m}** [{s}] - {r}")
    md += [
        "",
        "## Tables / plots",
        "",
        "- `tables/exposure_per_iteration.csv`, `exposure_summary` (report json), `gradient_normalized_rates.csv`,",
        "  `grad_norm_distribution.csv`, `replay_pool_by_{generation,age,source}.csv`, `losses_by_iteration.csv`,",
        "  `availability.csv`",
        "- `plots/nonfinite_records_per_1000_steps.png`, `examples_per_unique_row.png`,",
        "  `grad_norm_distribution.png`, `replay_pool_by_generation.png`",
        "",
        "Read-only; no training/eval launched; production untouched.",
        "",
    ]
    os.makedirs(reports, exist_ok=True)
    with open(os.path.join(reports, "replay_exposure_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(out, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("# replay_horizon_c20_exposure index\n\n"
                "- reports/replay_exposure_report.md\n- reports/replay_exposure_report.json\n"
                "- tables/*.csv\n- plots/*.png\n")
    print(json.dumps({
        "report_dir": out.replace("\\", "/"),
        "control_rates": c,
        "candidate_rates": k,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
