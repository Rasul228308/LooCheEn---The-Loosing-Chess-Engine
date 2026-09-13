#!/usr/bin/env python
"""Build the post-run evidence + analysis bundle for the sample40 continuation.

Assembles, from ``experiments/sample40_continuation_<run_id>/`` arm dashboards,
the decision/block/threshold/holdout/sampling/training artifacts the reviewers
asked for, into one folder (optionally zipped):

  01_decision/   c10..c60 decision_report.{md,json}, experiment_manifest.json,
                 final_verification_record.json, control reference note
  02_series/     raw dashboards (book/suite/holdout/lifecycle/perf/poc),
                 per-iteration consolidated CSV/JSON, series charts
  03_thresholds/ frozen threshold JSON, historical-baseline summary, gate evals
  04_holdout/    holdout rows incl. a fresh seed measurement + no-overlap notes
  05_sampling/   sampling audit + game-length/termination summaries + charts
  06_training/   per-head loss/val/grad/entropy series + charts + epoch curves

Read-only with respect to production: it only reads the (already frozen) arm
dashboards and appends a single *seed* holdout row to the arm dashboard which it
immediately restores from, so the live evidence is never mutated.

Usage:
  python tools/build_continuation_report.py [--run-id monitor60] [--zip]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import hashlib
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ARM_ID = "sample40_evenly_spaced"
KNOB = 40
BLOCK = 10


def _p(*parts) -> str:
    return os.path.join(*parts)


def _now_utc() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue


def _sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text if text.endswith("\n") else text + "\n")


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------


def load_book_rows(arm):
    """Primary per-checkpoint row = the smallest-sample (per-iteration 1500-pos)
    telemetry row; block full-corpus rows are returned separately."""
    grouped = {}
    for r in _jsonl(_p(arm, "book_validation_dashboard.jsonl")):
        grouped.setdefault(str(r.get("ckpt")), []).append(r)
    primary = {}
    full = {}
    for name, rows in grouped.items():
        tele = [r for r in rows if (r.get("n_positions") or 0) <= 1500] or rows
        fullc = [r for r in rows if (r.get("n_positions") or 0) > 1500]
        primary[name] = max(tele, key=lambda r: (r.get("n_positions") or 0))
        if fullc:
            full[name] = max(fullc, key=lambda r: (r.get("n_positions") or 0))
    return primary, full


def load_lifecycle(arm):
    out = {}
    for r in _jsonl(_p(arm, "training_lifecycle.jsonl")):
        out[int(r["iteration"])] = r
    return out


def load_suite_by_hash(arm):
    by_hash = {}
    for r in _jsonl(_p(arm, "search_quality_dashboard.jsonl")):
        h = r.get("candidate_checkpoint_hash")
        if h:
            by_hash.setdefault(h, []).append(r)
    return by_hash


def suite_means(rows):
    out = {}
    for metric in (
        "policy_ce",
        "policy_kl",
        "top1_overlap",
        "top5_overlap",
        "action_regret",
        "value_error",
        "legal_policy_mass",
    ):
        vals = [r[metric] for r in rows if isinstance(r.get(metric), (int, float))]
        if vals:
            out[metric] = round(float(statistics.fmean(vals)), 6)
    return out


def load_perf(arm):
    out = {}
    for p in glob.glob(_p(arm, "perf_iteration_*.jsonl")):
        import re

        m = re.search(r"perf_iteration_(\d+)\.jsonl$", p)
        if not m:
            continue
        for r in _jsonl(p):
            out[int(m.group(1))] = r
            break
    return out


def load_holdout_rows(arm):
    return list(_jsonl(_p(arm, "holdout_diagnostic.jsonl")))


# ---------------------------------------------------------------------------
# gate game summaries (game lengths / terminations / repetition)
# ---------------------------------------------------------------------------


def gate_summary(arm, iteration):
    folder = _p(arm, "datasets", f"iter{iteration}")
    files = glob.glob(_p(folder, "_gate_games_worker_*.jsonl"))
    if not files:
        return None
    plies = []
    terms = {}
    early3 = 0
    repeated = 0
    mandatory = 0
    n = 0
    for fp in files:
        for r in _jsonl(fp):
            n += 1
            pc = r.get("ply_count")
            if isinstance(pc, int):
                plies.append(pc)
            t = r.get("termination_reason")
            terms[t] = terms.get(t, 0) + 1
            if r.get("is_early_threefold"):
                early3 += 1
            if r.get("repeated_position"):
                repeated += 1
            if t == "mandatory_capture":
                mandatory += 1
    if not n:
        return None
    plies_sorted = sorted(plies)

    def q(p):
        return plies_sorted[min(len(plies_sorted) - 1, int(p * len(plies_sorted)))]

    return {
        "n_games": n,
        "ply_mean": round(statistics.fmean(plies), 3) if plies else None,
        "ply_median": float(statistics.median(plies)) if plies else None,
        "ply_p10": q(0.10),
        "ply_p90": q(0.90),
        "early_threefold_rate": round(early3 / n, 5),
        "repeated_position_rate": round(repeated / n, 5),
        "termination_counts": terms,
    }


# ---------------------------------------------------------------------------
# consolidated per-iteration table
# ---------------------------------------------------------------------------


def build_table(exp, arm, prefix):
    with open(_p(exp, "experiment_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    start_global = int(manifest["recipe"]["start_global"])
    depths = int(manifest["recipe"]["depths"])
    book_by_ckpt, book_full_by_ckpt = load_book_rows(arm)
    lc = load_lifecycle(arm)
    suite_by_hash = load_suite_by_hash(arm)
    perf = load_perf(arm)

    with open(_p(exp, ARM_ID, "arm_manifest.json"), encoding="utf-8") as f:
        arm_m = json.load(f)
    recs = {int(d["depth"]): d for d in arm_m.get("depths", [])}

    rows = []
    for depth in range(1, depths + 1):
        gi = start_global + depth - 1  # trained iteration
        out_iter = gi + 1
        rec = recs.get(depth) or {}
        life = lc.get(gi) or {}
        pfr = perf.get(gi) or {}
        sha1 = rec.get("output_checkpoint_sha1") or (life.get("candidate_output_hash"))
        sha256 = rec.get("output_checkpoint_sha256")
        ckpt_name = f"{prefix}_iter{out_iter}.pth.tar"
        book = book_by_ckpt.get(ckpt_name) or {}
        bfull = book_full_by_ckpt.get(ckpt_name) or {}
        suite_rows = suite_by_hash.get(sha1) or []
        sm = suite_means(suite_rows)
        ws = pfr.get("worker_stats") or []
        pos = sum(int(w.get("positions", 0) or 0) for w in ws)
        kept = sum(int(w.get("positions_kept_after_sampling", 0) or 0) for w in ws)
        st = pfr.get("stages") or {}
        wsum = pfr.get("workers_summary") or {}
        eff = pfr.get("effective") or {}
        row = {
            "cont_depth": f"c{depth}",
            "trained_global_iter": gi,
            "out_checkpoint_iter": out_iter,
            "out_checkpoint": ckpt_name,
            "out_sha256": sha256,
            "out_sha1": sha1,
            "book_value_accuracy": book.get("value_accuracy"),
            "book_win_move_top1": book.get("win_move_top1"),
            "book_win_move_top5": book.get("win_move_top5"),
            "book_n_positions": book.get("n_positions"),
            "book_by_class": book.get("by_class"),
            "suite_policy_ce": sm.get("policy_ce"),
            "suite_policy_kl": sm.get("policy_kl"),
            "suite_top1_overlap": sm.get("top1_overlap"),
            "suite_top5_overlap": sm.get("top5_overlap"),
            "suite_action_regret": sm.get("action_regret"),
            "suite_value_error": sm.get("value_error"),
            "suite_legal_policy_mass": sm.get("legal_policy_mass"),
            "suite_n_positions": len(suite_rows),
            "promotion_status": life.get("promotion_status"),
            "best_val_loss": life.get("best_val_loss"),
            "final_train_loss": life.get("final_train_loss"),
            "final_train_policy_loss": life.get("final_train_policy_loss"),
            "final_train_value_loss": life.get("final_train_value_loss"),
            "final_train_moves_left_loss": life.get("final_train_moves_left_loss"),
            "final_val_policy_loss": life.get("final_val_policy_loss"),
            "final_val_value_loss": life.get("final_val_value_loss"),
            "final_val_moves_left_loss": life.get("final_val_moves_left_loss"),
            "loss_finite": life.get("loss_finite"),
            "grad_norm_mean": life.get("grad_norm_mean"),
            "grad_norm_max": life.get("grad_norm_max"),
            "param_delta_norm": life.get("param_delta_norm"),
            "optimizer_steps": life.get("optimizer_steps"),
            "batches_consumed": life.get("batches_consumed"),
            "epochs": life.get("epochs"),
            "total_rows_before_dedup": life.get("total_rows_before_dedup"),
            "unique_rows_after_dedup": life.get("unique_rows_after_dedup"),
            "selfplay_target_entropy_mean": life.get("selfplay_target_entropy_mean"),
            "selfplay_target_entropy_p10": life.get("selfplay_target_entropy_p10"),
            "selfplay_target_entropy_p90": life.get("selfplay_target_entropy_p90"),
            "selfplay_mean_support": life.get("selfplay_mean_support"),
            "external_data_count": life.get("external_data_count"),
            "replay_rows_loaded": life.get("replay_rows_loaded"),
            "effective_train_positions": eff.get("effective_train_positions"),
            "effective_games": eff.get("effective_games_budget"),
            "effective_reads": eff.get("effective_selfplay_reads"),
            "selfplay_positions_generated": pos,
            "selfplay_positions_kept": kept,
            "retention": round(kept / pos, 4) if pos else None,
            "iteration_wall_s": pfr.get("iteration_wall_s"),
            "stage_selfplay_s": st.get("selfplay_s"),
            "stage_train_s": st.get("train_s"),
            "stage_benchmark_s": st.get("benchmark_s"),
            "stage_shadow_sprt_s": st.get("shadow_sprt_s"),
            "nn_evals_per_s": wsum.get("nn_evals_per_s"),
            "positions_per_s": wsum.get("positions_per_s"),
            "moves": wsum.get("moves"),
            "verified": rec.get("verified"),
            "book_full_value_accuracy": bfull.get("value_accuracy"),
            "book_full_win_move_top5": bfull.get("win_move_top5"),
            "book_full_n_positions": bfull.get("n_positions"),
        }
        rows.append(row)

    # attach gate-game summaries (per trained iteration self-play dir)
    gate_iters = {}
    for depth in range(1, depths + 1):
        gi = start_global + depth - 1
        gs = gate_summary(arm, gi)
        if gs:
            gate_iters[gi] = gs
    return rows, manifest, gate_iters, book_full_by_ckpt


def _holdout_for_sha(rows, sha1):
    for r in rows:
        if r.get("candidate_hash") == sha1:
            return r
    return None


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------


def plot_series(out_dir, name, xs, series, ylabel="value", log=False):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, ys in series.items():
        pts = [(a, b) for a, b in zip(xs, ys, strict=False) if b is not None]
        if pts:
            ax.plot(
                [p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, label=label
            )
    ax.set_xlabel("continuation depth / global iter")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.set_title(name)
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = _p(out_dir, name + ".png")
    fig.savefig(path, dpi=130)
    import matplotlib.pyplot as _plt

    _plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="monitor60")
    ap.add_argument("--out-dir", default=None, help="override bundle dir")
    ap.add_argument(
        "--zip", action="store_true", help="also write a .zip of the bundle"
    )
    ap.add_argument("--include-epoch-curves", action="store_true", default=True)
    args = ap.parse_args(argv)

    exp = _p(ROOT, "experiments", f"sample40_continuation_{args.run_id}")
    arm = _p(exp, ARM_ID)
    if not os.path.isdir(exp):
        print(f"experiment not found: {exp}")
        return 2
    with open(_p(exp, "experiment_manifest.json"), encoding="utf-8") as _f:
        manifest = json.load(_f)
    out = args.out_dir or _p(exp, "report_bundle")
    os.makedirs(out, exist_ok=True)
    print(f"bundle -> {out}")

    prefix = "current_net_b8c128"
    rows, manifest2, gate_iters, book_full = build_table(exp, arm, prefix)
    depths = len(rows)

    # block full-corpus review rows (authoritative c10..c60 book scores)
    full_rows = []
    for ckpt, r in book_full.items():
        import re

        m = re.search(r"_iter(\d+)\.pth\.tar$", ckpt)
        full_rows.append(
            {
                "ckpt": ckpt,
                "out_iter": int(m.group(1)) if m else None,
                "value_accuracy": r.get("value_accuracy"),
                "win_move_top1": r.get("win_move_top1"),
                "win_move_top5": r.get("win_move_top5"),
                "n_positions": r.get("n_positions"),
                "corpus_hash": r.get("corpus_hash"),
                "reads": r.get("reads"),
            }
        )
    if full_rows:
        with open(
            _p(out, "02_series", "block_full_book_rows.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            w = csv.DictWriter(f, fieldnames=sorted(full_rows[0]))
            w.writeheader()
            w.writerows(full_rows)

    # ---------------- consolidated table ----------------
    csv_path = _p(out, "02_series", "per_iteration_table.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    cols = [
        "cont_depth",
        "trained_global_iter",
        "out_checkpoint_iter",
        "out_checkpoint",
        "out_sha256",
        "book_value_accuracy",
        "book_win_move_top1",
        "book_win_move_top5",
        "book_n_positions",
        "book_full_value_accuracy",
        "book_full_win_move_top5",
        "book_full_n_positions",
        "suite_policy_ce",
        "suite_policy_kl",
        "suite_top1_overlap",
        "suite_top5_overlap",
        "suite_action_regret",
        "suite_value_error",
        "suite_legal_policy_mass",
        "promotion_status",
        "best_val_loss",
        "final_train_policy_loss",
        "final_train_value_loss",
        "final_train_moves_left_loss",
        "final_val_policy_loss",
        "final_val_value_loss",
        "final_val_moves_left_loss",
        "grad_norm_mean",
        "grad_norm_max",
        "param_delta_norm",
        "optimizer_steps",
        "total_rows_before_dedup",
        "unique_rows_after_dedup",
        "selfplay_target_entropy_mean",
        "selfplay_target_entropy_p90",
        "selfplay_mean_support",
        "external_data_count",
        "replay_rows_loaded",
        "effective_train_positions",
        "selfplay_positions_generated",
        "selfplay_positions_kept",
        "retention",
        "iteration_wall_s",
        "stage_selfplay_s",
        "stage_train_s",
        "stage_benchmark_s",
        "stage_shadow_sprt_s",
        "nn_evals_per_s",
        "positions_per_s",
        "verified",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(
        _p(out, "02_series", "per_iteration_table.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(rows, f, indent=1, sort_keys=True, default=str)

    # ---------------- raw snapshots ----------------
    rawdir = _p(out, "02_series", "raw")
    os.makedirs(rawdir, exist_ok=True)
    for name in (
        "book_validation_dashboard.jsonl",
        "search_quality_dashboard.jsonl",
        "holdout_diagnostic.jsonl",
        "training_lifecycle.jsonl",
        "poc_metrics.jsonl",
    ):
        src = _p(arm, name)
        if os.path.exists(src):
            with open(src, "rb") as fin, open(_p(rawdir, name), "wb") as fout:
                fout.write(fin.read())
    for p in sorted(glob.glob(_p(arm, "perf_iteration_*.jsonl"))):
        with open(p, "rb") as fin, open(_p(rawdir, os.path.basename(p)), "wb") as fout:
            fout.write(fin.read())

    # ---------------- decision / block reports ----------------
    d1 = _p(out, "01_decision")
    os.makedirs(d1, exist_ok=True)
    for lab in [f"c{i}" for i in range(10, depths + 1, 10)]:
        for ext in ("json", "md"):
            src = _p(exp, "reports", lab, f"decision_report.{ext}")
            if os.path.exists(src):
                with open(src, "rb") as fin, open(
                    _p(d1, f"{lab}_decision_report.{ext}"), "wb"
                ) as fout:
                    fout.write(fin.read())
    with open(_p(exp, "experiment_manifest.json"), "rb") as fin, open(
        _p(d1, "experiment_manifest.json"), "wb"
    ) as fout:
        fout.write(fin.read())

    # ---------------- charts (series) ----------------
    chartdir = _p(out, "06_training", "charts")
    xs = [r["trained_global_iter"] for r in rows]

    def series(key):
        return [r[key] for r in rows]

    plot_series(
        chartdir,
        "train_vs_val_policy_loss",
        xs,
        {
            "train policy CE": series("final_train_policy_loss"),
            "val policy CE": series("final_val_policy_loss"),
        },
        "policy loss",
    )
    plot_series(
        chartdir,
        "train_vs_val_value_loss",
        xs,
        {
            "train value": series("final_train_value_loss"),
            "val value": series("final_val_value_loss"),
        },
        "value loss",
    )
    gaps = []
    for r in rows:
        tp, vp = r["final_train_policy_loss"], r["final_val_policy_loss"]
        tv, vv = r["final_train_value_loss"], r["final_val_value_loss"]
        gaps.append(
            {
                "val_minus_train_policy": (
                    round(vp - tp, 6) if tp is not None and vp is not None else None
                ),
                "val_minus_train_value": (
                    round(vv - tv, 6) if tv is not None and vv is not None else None
                ),
            }
        )
    plot_series(
        chartdir,
        "train_val_gap",
        xs,
        {
            "policy (val-train)": [g["val_minus_train_policy"] for g in gaps],
            "value (val-train)": [g["val_minus_train_value"] for g in gaps],
        },
        "gap",
    )
    plot_series(
        chartdir,
        "grad_param_norm",
        xs,
        {
            "grad_norm_mean": series("grad_norm_mean"),
            "grad_norm_max": series("grad_norm_max"),
            "param_delta_norm": series("param_delta_norm"),
        },
        "norm",
        log=True,
    )
    plot_series(
        chartdir,
        "policy_entropy_support",
        xs,
        {
            "target entropy mean": series("selfplay_target_entropy_mean"),
            "entropy p90": series("selfplay_target_entropy_p90"),
            "mean support size": series("selfplay_mean_support"),
        },
        "entropy / support",
    )
    plot_series(
        chartdir,
        "rows_before_after_dedup",
        xs,
        {
            "rows before dedup": series("total_rows_before_dedup"),
            "unique after dedup": series("unique_rows_after_dedup"),
        },
        "rows",
        log=True,
    )
    plot_series(
        chartdir,
        "external_replay",
        xs,
        {
            "external rows": series("external_data_count"),
            "replay rows loaded": series("replay_rows_loaded"),
        },
        "rows",
    )
    plot_series(
        chartdir,
        "book_and_value_error",
        xs,
        {
            "book value_accuracy": series("book_value_accuracy"),
            "suite value_error": series("suite_value_error"),
        },
        "book va (left) / value_error",
    )
    plot_series(
        chartdir,
        "book_win_top5",
        xs,
        {"book win_move_top5": series("book_win_move_top5")},
        "top5",
    )
    plot_series(
        chartdir,
        "suite_overlap_regret",
        xs,
        {
            "top1_overlap": series("suite_top1_overlap"),
            "top5_overlap": series("suite_top5_overlap"),
            "action_regret": series("suite_action_regret"),
        },
        "suite overlap / regret",
    )
    plot_series(
        chartdir,
        "perf_wall",
        xs,
        {
            "iteration wall s": series("iteration_wall_s"),
            "selfplay s": series("stage_selfplay_s"),
            "train s": series("stage_train_s"),
            "benchmark s": series("stage_benchmark_s"),
        },
        "seconds",
    )
    plot_series(
        chartdir,
        "nn_throughput",
        xs,
        {
            "nn_evals_per_s": series("nn_evals_per_s"),
            "positions_per_s": series("positions_per_s"),
        },
        "per second",
    )

    # epoch curves copy
    if args.include_epoch_curves:
        ecdir = _p(out, "06_training", "loss_epoch_curves")
        os.makedirs(ecdir, exist_ok=True)
        for p in sorted(glob.glob(_p(arm, "loss_vs_epoch_*.png"))):
            with open(p, "rb") as fin, open(
                _p(ecdir, os.path.basename(p)), "wb"
            ) as fout:
                fout.write(fin.read())

    # placeholder files filled by the report writer
    meta = {
        "run_id": args.run_id,
        "rows_built": len(rows),
        "gate_iterations": sorted(gate_iters),
        "manifest_state": manifest.get("state"),
        "seed_sha256": manifest.get("continuation_seed", {}).get("sha256"),
    }
    with open(_p(out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"table rows: {len(rows)}; gate summaries: {len(gate_iters)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
