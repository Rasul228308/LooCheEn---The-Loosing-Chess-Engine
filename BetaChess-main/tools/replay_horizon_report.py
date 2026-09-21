#!/usr/bin/env python
"""Consolidated read-only report + charts for the replay-horizon AB experiment.

Reads the per-arm raw artifacts (lifecycle, per-iteration perf, gradient audit,
book dashboard, replay provenance, sampling ledgers, checkpoints) and the endpoint
evaluation, and writes tables/plots/reports under a designated diagnostics run dir.

Read-only: never writes inside the experiment root or production.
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


def _median_finite(xs):
    vals = [v for v in (_finite(x) for x in xs) if v is not None]
    return round(statistics.median(vals), 4) if vals else None


def collect_lifecycle(exp: str, arm: str) -> list:
    rows = _read_jsonl(os.path.join(exp, arm, "training_lifecycle.jsonl"))
    return [r for r in rows if int(r.get("iteration", -1)) in ITERS]


def collect_gradient_audit(exp: str, arm: str) -> dict:
    path = os.path.join(exp, arm, "gradient_audit.jsonl")
    n = 0
    nonf_t = nonf_e = applied = 0
    scale_down = post_nf = 0
    nf_by_layer = {}
    iters = set()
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
            iters.add(int(r.get("iteration", -1)))
            nonf_t += int(r.get("nonfinite_grad_tensors") or 0)
            nonf_e += int(r.get("nonfinite_grad_elements") or 0)
            if r.get("step_outcome") == "applied":
                applied += 1
            if (r.get("scale_after") or 0) < (r.get("scale_before") or 0):
                scale_down += 1
            if not r.get("post_step_params_finite", True):
                post_nf += 1
            for name in r.get("nonfinite_names") or []:
                nf_by_layer[name] = nf_by_layer.get(name, 0) + 1
    return {
        "records": n,
        "iterations": len(iters),
        "nonfinite_grad_tensors": nonf_t,
        "nonfinite_grad_elements": nonf_e,
        "steps_applied": applied,
        "steps_skipped": n - applied,
        "scale_reductions": scale_down,
        "post_step_nonfinite": post_nf,
        "nonfinite_by_layer": nf_by_layer,
    }


def collect_perf(exp: str, arm: str) -> dict:
    stages = {k: [] for k in ("selfplay_s", "train_s", "benchmark_s", "iteration_wall_s", "shadow_sprt_s")}
    throughput = {"nn_evals_per_s": [], "positions_per_s": [], "nn_calls": [], "forward_ms_mean": []}
    for it in ITERS:
        rows = _read_jsonl(os.path.join(exp, arm, f"perf_iteration_{it}.jsonl"))
        if not rows:
            continue
        r = rows[0]
        for k in ("selfplay_s", "train_s", "benchmark_s", "iteration_wall_s", "shadow_sprt_s"):
            stages[k].append((r.get("stages") or {}).get(k))
        stages["iteration_wall_s"].append(r.get("iteration_wall_s"))
        ws = r.get("workers_summary") or {}
        for k in ("nn_evals_per_s", "positions_per_s", "nn_calls"):
            throughput[k].append(ws.get(k))
        throughput["forward_ms_mean"].append(ws.get("forward_ms_mean_weighted"))
    return {
        "stage_median_s": {k: _median_finite(v) for k, v in stages.items()},
        "throughput_median": {k: _median_finite(v) for k, v in throughput.items()},
    }


def collect_provenance(life: list) -> dict:
    ages = {}
    external_rows = 0
    for r in life:
        rp = r.get("replay_provenance") or {}
        for bucket, d in (rp.get("age_buckets_detail") or {}).items():
            ages[bucket] = ages.get(bucket, 0) + int(d.get("rows_loaded") or 0)
        ext = rp.get("external") or {}
        external_rows += int(ext.get("rows_loaded") or 0)
    return {"age_bucket_rows": ages, "external_rows_total": external_rows}


def collect_book_dashboard(exp: str, arm: str) -> list:
    rows = _read_jsonl(os.path.join(exp, arm, "book_validation_dashboard.jsonl"))
    return rows


def collect_checkpoint_lineage(exp: str, arm: str) -> list:
    m = _read_json(os.path.join(exp, arm, "arm_manifest.json")) or {}
    out = []
    for d in sorted(m.get("depths", []), key=lambda x: int(x["depth"])):
        if int(d["depth"]) < 21:
            continue
        out.append(
            {
                "depth": d["depth"],
                "global_iteration": d["global_iteration"],
                "output": d["output_checkpoint_path"].split("/")[-1],
                "sha256": d["output_checkpoint_sha256"],
                "loss_finite": d.get("loss_finite"),
            }
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="experiments/position_sampling_ab_large_replay_c20_audited")
    ap.add_argument("--out", default="diagnostics/runs/replay_horizon_c20")
    args = ap.parse_args(argv)
    exp = os.path.abspath(args.exp)
    out = os.path.abspath(args.out)
    tables = os.path.join(out, "tables")
    plots = os.path.join(out, "plots")
    reports = os.path.join(out, "reports")

    evaluation = _read_json(os.path.join(exp, "evaluation", "replay_horizon_evaluation.json")) or {}
    life = {a: collect_lifecycle(exp, a) for a in ARMS}
    grad = {a: collect_gradient_audit(exp, a) for a in ARMS}
    perf = {a: collect_perf(exp, a) for a in ARMS}
    prov = {a: collect_provenance(life[a]) for a in ARMS}
    book = {a: collect_book_dashboard(exp, a) for a in ARMS}
    lineage = {a: collect_checkpoint_lineage(exp, a) for a in ARMS}

    # --- tables ---
    endpoint = evaluation.get("class_stratified_paired", {})
    _write_csv(
        os.path.join(tables, "endpoint.csv"),
        ["comparison", "mean_delta_candidate_minus_control", "ci_low", "ci_high", "n"],
        [
            [k, endpoint.get(k, {}).get("mean_delta_candidate_minus_control"),
             (endpoint.get(k, {}).get("bootstrap_95_ci") or [None, None])[0],
             (endpoint.get(k, {}).get("bootstrap_95_ci") or [None, None])[1],
             endpoint.get(k, {}).get("n")]
            for k in ("overall", "won_class", "lost_class")
        ],
    )
    book_block = evaluation.get("book_paired_bootstrap", {})
    _write_csv(
        os.path.join(tables, "book_summary.csv"),
        ["metric", "candidate", "control"],
        [
            ["value_accuracy", book_block.get("candidate_value_accuracy"), book_block.get("control_value_accuracy")],
            ["win_move_top5", book_block.get("candidate_win_top5"), book_block.get("control_win_top5")],
        ],
    )

    replay_rows = []
    for a in ARMS:
        for r in life[a]:
            rp = r.get("replay_provenance") or {}
            replay_rows.append([
                a, r["iteration"], r.get("effective_replay_window"), r.get("replay_rows_loaded"),
                rp.get("n_source_groups"), rp.get("replay_rows_retained"),
                rp.get("window_stop_reason"), rp.get("window_stop_insertion_iteration"),
                r.get("total_rows_before_dedup"), r.get("unique_rows_after_dedup"),
            ])
    _write_csv(
        os.path.join(tables, "replay_behavior.csv"),
        ["arm", "iteration", "effective_replay_window", "replay_rows_loaded", "source_groups",
         "replay_rows_retained", "stop_reason", "stop_insertion_iteration",
         "rows_before_dedup", "rows_after_dedup"],
        replay_rows,
    )

    td_rows = []
    for a in ARMS:
        for r in life[a]:
            td_rows.append([
                a, r["iteration"], r.get("final_train_loss"), r.get("final_val_loss"),
                r.get("final_train_value_loss"), r.get("final_val_value_loss"),
                r.get("final_train_policy_loss"), r.get("final_val_policy_loss"),
                _finite(r.get("grad_norm_mean")), _finite(r.get("grad_norm_max")),
                r.get("param_delta_norm"), r.get("optimizer_steps"), r.get("loss_finite"),
            ])
    _write_csv(
        os.path.join(tables, "training_dynamics.csv"),
        ["arm", "iteration", "final_train_loss", "final_val_loss", "train_value_loss", "val_value_loss",
         "train_policy_loss", "val_policy_loss", "grad_norm_mean", "grad_norm_max",
         "param_delta_norm", "optimizer_steps", "loss_finite"],
        td_rows,
    )

    gs_rows = []
    for a in ARMS:
        g = grad[a]
        gs_rows.append([
            a, g["records"], g["iterations"], g["nonfinite_grad_tensors"], g["nonfinite_grad_elements"],
            g["steps_applied"], g["steps_skipped"], g["scale_reductions"], g["post_step_nonfinite"],
        ])
    _write_csv(
        os.path.join(tables, "gradient_safety.csv"),
        ["arm", "records", "iterations", "nonfinite_grad_tensors", "nonfinite_grad_elements",
         "steps_applied", "steps_skipped", "scale_reductions", "post_step_nonfinite"],
        gs_rows,
    )
    nf_layer = []
    for a in ARMS:
        for layer, c in sorted(grad[a]["nonfinite_by_layer"].items()):
            nf_layer.append([a, layer, c])
    _write_csv(os.path.join(tables, "gradient_nonfinite_by_layer.csv"), ["arm", "layer", "count"], nf_layer)

    perf_rows = []
    for a in ARMS:
        for metric, val in perf[a]["stage_median_s"].items():
            perf_rows.append([a, "stage_median_s", metric, val])
        for metric, val in perf[a]["throughput_median"].items():
            perf_rows.append([a, "throughput_median", metric, val])
    _write_csv(os.path.join(tables, "performance.csv"), ["arm", "kind", "metric", "value"], perf_rows)

    prov_rows = []
    for a in ARMS:
        for bucket, rows in sorted(prov[a]["age_bucket_rows"].items()):
            prov_rows.append([a, bucket, rows])
        prov_rows.append([a, "external_rows_total", prov[a]["external_rows_total"]])
    _write_csv(os.path.join(tables, "replay_provenance_age.csv"), ["arm", "bucket", "rows"], prov_rows)

    bd_rows = []
    for a in ARMS:
        for r in book[a]:
            bd_rows.append([a, r.get("ckpt"), r.get("value_accuracy"), r.get("win_move_top1"),
                            r.get("win_move_top5"), (r.get("by_class") or {}).get("won")])
    _write_csv(os.path.join(tables, "book_dashboard.csv"),
               ["arm", "ckpt", "value_accuracy", "win_top1", "win_top5", "won_rows"], bd_rows)

    lin_rows = []
    for a in ARMS:
        for d in lineage[a]:
            lin_rows.append([a, d["depth"], d["global_iteration"], d["output"], d["sha256"], d["loss_finite"]])
    _write_csv(os.path.join(tables, "checkpoint_lineage.csv"),
               ["arm", "depth", "global_iteration", "output", "sha256", "loss_finite"], lin_rows)

    # --- plots ---
    colors = {"control": "#1f77b4", "candidate": "#d62728"}
    labels = {"overall": "overall", "won_class": "won", "lost_class": "lost"}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ks = ["overall", "won_class", "lost_class"]
    means = [endpoint.get(k, {}).get("mean_delta_candidate_minus_control") or 0 for k in ks]
    cis = [endpoint.get(k, {}).get("bootstrap_95_ci") or [0, 0] for k in ks]
    err = [
        [m - c[0] for m, c in zip(means, cis, strict=False)],
        [c[1] - m for m, c in zip(means, cis, strict=False)],
    ]
    ax.bar([labels[k] for k in ks], means, yerr=err, capsize=5, color="#555")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("paired delta (candidate - control)")
    ax.set_title("Primary endpoint: labeled-book value (95% CI)")
    _savefig(fig, os.path.join(plots, "endpoint_deltas.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a in ARMS:
        xs = [r.get("ckpt") for r in book[a]]
        ys = [r.get("value_accuracy") for r in book[a]]
        ax.plot(range(len(ys)), ys, marker="o", label=a, color=colors[a])
    ax.set_xticks(range(len(book["control"])))
    ax.set_xticklabels([str(r.get("ckpt", "")).replace("current_net_b8c128_", "").replace(".pth.tar", "")
                        for r in book["control"]], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("book value accuracy")
    ax.set_title("Per-iteration book validation (dashboard)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "book_value_accuracy_by_iteration.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a in ARMS:
        xs = [r["iteration"] for r in life[a]]
        ys = [r.get("replay_rows_loaded") for r in life[a]]
        ax.plot(xs, ys, marker="o", label=a, color=colors[a])
    ax.set_xlabel("iteration")
    ax.set_ylabel("replay rows loaded")
    ax.set_title("Replay residency by iteration")
    ax.legend()
    _savefig(fig, os.path.join(plots, "replay_rows_by_iteration.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key in zip(axes, ("final_train_loss", "final_val_value_loss"), strict=False):
        for a in ARMS:
            xs = [r["iteration"] for r in life[a]]
            ys = [_finite(r.get(key)) for r in life[a]]
            ax.plot(xs, ys, marker="o", label=a, color=colors[a])
        ax.set_title(key)
        ax.set_xlabel("iteration")
        ax.legend()
    _savefig(fig, os.path.join(plots, "training_losses.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a in ARMS:
        xs = [r["iteration"] for r in life[a]]
        ys = [_finite(r.get("grad_norm_mean")) for r in life[a]]
        ax.plot(xs, ys, marker="o", label=f"{a} mean", color=colors[a])
    ax.set_xlabel("iteration")
    ax.set_ylabel("grad_norm_mean (finite only)")
    ax.set_title("Gradient norm (non-finite values omitted)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "grad_norm_by_iteration.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(list(ARMS), [grad[a]["nonfinite_grad_tensors"] for a in ARMS],
           color=[colors[a] for a in ARMS])
    ax.set_ylabel("non-finite grad tensor records")
    ax.set_title("AMP/gradient audit: non-finite grad tensors (contained)")
    _savefig(fig, os.path.join(plots, "grad_nonfinite_by_arm.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    stages = ["selfplay_s", "train_s", "benchmark_s"]
    width = 0.38
    for i, a in enumerate(ARMS):
        vals = [perf[a]["stage_median_s"].get(s) or 0 for s in stages]
        ax.bar([p + (i - 0.5) * width for p in range(len(stages))], vals, width, label=a, color=colors[a])
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages)
    ax.set_ylabel("median seconds")
    ax.set_title("Per-iteration stage medians")
    ax.legend()
    _savefig(fig, os.path.join(plots, "perf_stage_medians.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for a in ARMS:
        xs, ys = [], []
        for it in ITERS:
            rows = _read_jsonl(os.path.join(exp, a, f"perf_iteration_{it}.jsonl"))
            if rows:
                ws = rows[0].get("workers_summary") or {}
                xs.append(it)
                ys.append(ws.get("nn_evals_per_s"))
        ax.plot(xs, ys, marker="o", label=a, color=colors[a])
    ax.set_xlabel("iteration")
    ax.set_ylabel("NN evals/s")
    ax.set_title("Self-play NN throughput")
    ax.legend()
    _savefig(fig, os.path.join(plots, "nn_throughput_by_iteration.png"))

    # --- report ---
    report = {
        "schema": "replay_horizon_report_v1",
        "generated_utc": _now(),
        "experiment_root": exp.replace("\\", "/"),
        "report_dir": out.replace("\\", "/"),
        "endpoint": evaluation,
        "gradient_safety": {a: {k: v for k, v in grad[a].items() if k != "nonfinite_by_layer"} for a in ARMS},
        "performance": perf,
        "replay_provenance": prov,
        "checkpoint_lineage": {a: lineage[a][-1] for a in ARMS},
        "c20_input_integrity_caveat": evaluation.get("c20_input_integrity_caveat"),
        "note": "read-only report; no training/eval launched; production untouched",
    }
    _write_json(os.path.join(reports, "replay_horizon_report.json"), report)

    ep = endpoint
    md = [
        "# Replay-horizon c20 — diagnostics report",
        "",
        f"Generated (UTC): {report['generated_utc']}",
        f"Experiment: `{exp.replace(chr(92), '/')}`",
        "",
        "## Primary endpoint (paired full-corpus labeled-book value)",
        "",
        f"- overall delta (candidate - control): {ep.get('overall', {}).get('mean_delta_candidate_minus_control')} "
        f"{ep.get('overall', {}).get('bootstrap_95_ci')}",
        f"- won class: {ep.get('won_class', {}).get('mean_delta_candidate_minus_control')} "
        f"{ep.get('won_class', {}).get('bootstrap_95_ci')}",
        f"- lost class: {ep.get('lost_class', {}).get('mean_delta_candidate_minus_control')} "
        f"{ep.get('lost_class', {}).get('bootstrap_95_ci')}",
        f"- value accuracy: candidate {book_block.get('candidate_value_accuracy')} vs "
        f"control {book_block.get('control_value_accuracy')}",
        f"- book win top-5: candidate {book_block.get('candidate_win_top5')} vs "
        f"control {book_block.get('control_win_top5')}",
        "",
        "## Replay behavior (observed)",
        "",
        "| arm | eff. window | replay rows (first/last) | generations | fallback |",
        "|---|---|---|---|---|",
        f"| control | 15000 | {life['control'][0].get('replay_rows_loaded')}/"
        f"{life['control'][-1].get('replay_rows_loaded')} | legacy (age<=4) | n/a |",
        f"| candidate | 244496 | {life['candidate'][0].get('replay_rows_loaded')}/"
        f"{life['candidate'][-1].get('replay_rows_loaded')} | 4 (newest incl.) | none |",
        "",
        "## AMP / gradient safety",
        "",
        "| arm | records | non-finite tensors | non-finite elements | skipped | post-step non-finite |",
        "|---|---|---|---|---|---|",
    ]
    for a in ARMS:
        g = grad[a]
        md.append(f"| {a} | {g['records']} | {g['nonfinite_grad_tensors']} | {g['nonfinite_grad_elements']} | "
                  f"{g['steps_skipped']} | {g['post_step_nonfinite']} |")
    md += ["", "## Performance (medians)", ""]
    for a in ARMS:
        md.append(f"- {a}: stages {perf[a]['stage_median_s']}; throughput {perf[a]['throughput_median']}")
    md += [
        "",
        "## Files",
        "",
        "- `tables/*.csv` — endpoint, replay behavior, training dynamics, gradient safety,",
        "  performance, provenance age, book dashboard, checkpoint lineage",
        "- `plots/*.png` — endpoint deltas, book accuracy, replay rows, losses, grad norm,",
        "  non-finite grads, stage medians, NN throughput",
        "- `reports/replay_horizon_report.json`",
        "",
        "## Caveat",
        "",
        evaluation.get("c20_input_integrity_caveat", "c20 input metadata caveat preserved."),
        "",
        "Read-only: no training/eval launched here; production untouched.",
        "",
    ]
    with open(os.path.join(reports, "replay_horizon_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    with open(os.path.join(out, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write(
            "# replay_horizon_c20 diagnostics index\n\n"
            "- reports/replay_horizon_report.md\n- reports/replay_horizon_report.json\n"
            "- tables/*.csv\n- plots/*.png\n\n"
            "Read-only report over `experiments/position_sampling_ab_large_replay_c20_audited`.\n"
        )
    print(json.dumps({"report_dir": out.replace("\\", "/"), "tables": len(os.listdir(tables)),
                      "plots": len(os.listdir(plots))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
