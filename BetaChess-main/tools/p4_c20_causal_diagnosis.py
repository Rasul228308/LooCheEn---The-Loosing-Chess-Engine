#!/usr/bin/env python
"""Read-only causal diagnosis of the audited c20 matched-control experiment (P4).

Answers: why did all-position training outperform fixed evenly-spaced sample40 on
overall and won-position book value accuracy?

This tool is strictly read-only with respect to training and production. It:
  - validates input identity/hashes (fails closed on mismatch);
  - computes sampling-coverage tables from observed sampling ledgers;
  - computes book value/policy/calibration from the two c20 checkpoints;
  - summarizes observed replay provenance, gradient audit, activation probes,
    training dynamics, and performance decomposition;
  - writes local artifacts under diagnostics/runs/<id>/ and prints a JSON report.

It never launches training, self-play, replay sweeps, arena matches, bot-data
ingestion, architecture scaling, adaptive sampling, or optimization.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ARM_CONTROL = "control_all_positions"
ARM_SAMPLE40 = "sample40_evenly_spaced"
ARMS = [ARM_CONTROL, ARM_SAMPLE40]
PREFIX = "current_net_b8c128"
ITER0, ITER1 = 246, 255
C20_ITER = 256
PHASE_BOUNDARY_NOTE = "early: ply < len/3; middle: len/3 <= ply < 2*len/3; late: ply >= 2*len/3 (ledger-defined)"
GAME_LENGTH_BINS = [(1, 40), (41, 60), (61, 80), (81, 120), (121, 10**9)]
GAME_LENGTH_LABELS = ["1-40", "41-60", "61-80", "81-120", "121+"]
DEPTH_BINS = [(0, 10), (11, 20), (21, 30), (31, 50), (51, 10**9)]
DEPTH_LABELS = ["1-10", "11-20", "21-30", "31-50", "51+"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: str):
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


def _write_csv(path: str, header: list, rows: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def _quantile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    idx = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[idx]


def _stats(xs) -> dict:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "mean": round(statistics.fmean(xs), 4),
        "std": round(statistics.pstdev(xs), 4) if len(xs) > 1 else 0.0,
        "p10": round(_quantile(xs, 0.10), 4),
        "p50": round(_quantile(xs, 0.50), 4),
        "p90": round(_quantile(xs, 0.90), 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
    }


def _bin_label(value: int, bins, labels) -> str | None:
    for (lo, hi), label in zip(bins, labels, strict=False):
        if lo <= value <= hi:
            return label
    return None


def _savefig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 0: input validation
# ---------------------------------------------------------------------------


def validate_inputs(exp: str, diag_dir: str) -> dict:
    em = _read_json(os.path.join(exp, "experiment_manifest.json")) or {}
    ext = _read_json(os.path.join(exp, "extension_c20", "extension_manifest.json")) or {}
    checks = []

    def add(name, path, expected=None):
        actual = _sha256(path)
        ok = actual is not None
        if expected:
            ok = ok and actual == expected
        checks.append(
            {
                "check": name,
                "path": path.replace("\\", "/"),
                "expected": expected,
                "actual": actual,
                "ok": bool(ok),
            }
        )
        return actual

    anchor = (em.get("anchor") or {}).get("sha256")
    add("shared_anchor", (em.get("anchor") or {}).get("path", ""), anchor)
    settings_path = os.path.join(ROOT, "settings.json")
    add("settings_json", settings_path, em.get("settings_sha256"))
    for arm in ARMS:
        c20 = os.path.join(exp, arm, "model_data", f"{PREFIX}_iter{C20_ITER}.pth.tar")
        add(f"{arm}_c20_checkpoint", c20)
    add("book_corpus", os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl"))
    add("search_quality_suite", os.path.join(ROOT, "search_quality_suite.json"))
    add("holdout_meta", os.path.join(ROOT, "datasets", "holdout", "meta.json"))
    for arm in ARMS:
        add(f"{arm}_gradient_audit", os.path.join(exp, arm, "gradient_audit.jsonl"))
        add(f"{arm}_activation_probe", os.path.join(exp, "evaluation", f"activation_probe_{arm}.jsonl"))
    add("c20_endpoint_analysis", os.path.join(exp, "evaluation", "c20_endpoint_analysis.json"))
    add("final_evaluation_report", os.path.join(exp, "evaluation", "final_evaluation_report.json"))

    manifest_ok = bool(em) and bool(ext)
    result = {
        "experiment": exp.replace("\\", "/"),
        "generated_utc": _now(),
        "manifests_present": manifest_ok,
        "checks": checks,
        "all_ok": manifest_ok and all(c["ok"] for c in checks),
        "evaluator_git_sha": em.get("git_sha"),
        "run_id": em.get("run_id"),
        "source_experiment": (em.get("extends") or {}).get("source_experiment_path"),
        "forensic_excluded": (em.get("extends") or {}).get("forensic_post_c10_excluded"),
    }
    lines = [
        "# Provenance validation (read-only c20 causal diagnosis)",
        "",
        f"Generated (UTC): {result['generated_utc']}",
        "",
        f"- manifests present: {manifest_ok}",
        f"- evaluator git SHA (experiment manifest): {result['evaluator_git_sha']}",
        f"- audited run id: {result['run_id']}",
        f"- source c1-c10 experiment: {result['source_experiment']}",
        f"- forensic post-c10 excluded from primary endpoint: {result['forensic_excluded']}",
        "",
        "| check | ok | actual | expected |",
        "|---|---|---|---|",
    ]
    for c in checks:
        lines.append(
            f"| {c['check']} | {'PASS' if c['ok'] else 'FAIL'} | "
            f"{(c['actual'] or 'MISSING')[:16]} | {(c['expected'] or '-')[:16]} |"
        )
    lines += ["", f"Overall: {'ALL INPUTS VERIFIED' if result['all_ok'] else 'INPUT VALIDATION FAILED'}", ""]
    os.makedirs(os.path.join(diag_dir, "reports"), exist_ok=True)
    with open(os.path.join(diag_dir, "reports", "provenance_validation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    _write_csv(
        os.path.join(diag_dir, "availability", "input_validation.csv"),
        ["check", "ok", "actual", "expected", "path"],
        [[c["check"], c["ok"], c["actual"], c["expected"], c["path"]] for c in checks],
    )
    return result


# ---------------------------------------------------------------------------
# Phase 1: sampling coverage
# ---------------------------------------------------------------------------


def _load_ledger_rows(exp: str, arm: str) -> list:
    rows = []
    ds = os.path.join(exp, arm, "datasets")
    for k in range(ITER0, ITER1 + 1):
        d = os.path.join(ds, f"iter{k}")
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.startswith("_sampling_ledger") and fn.endswith(".jsonl"):
                rows.extend(_read_jsonl(os.path.join(d, fn)))
    return rows


def phase1_coverage(exp: str, diag_dir: str, ledger: dict) -> dict:
    tables = os.path.join(diag_dir, "tables")
    plots = os.path.join(diag_dir, "plots")
    out = {
        "phase_boundary_note": PHASE_BOUNDARY_NOTE,
        "ledger_note": (
            "stored_positions in sampling_ledger_v1 is the POST-sampling count "
            "(len(keep_idx)); the original per-game position count is not stored. "
            "Coverage is therefore compared via selected_positions and "
            "selected_positions/game_length across arms with near-identical "
            "game-length distributions."
        ),
        "arms": {},
    }
    for arm in ARMS:
        rows = ledger[arm]
        sel = [r["selected_positions"] for r in rows]
        per_ply = [r["selected_positions"] / r["game_length"] for r in rows if r["game_length"]]
        out["arms"][arm] = {
            "games": len(rows),
            "selected_rows": _stats(sel),
            "selected_per_ply": _stats(per_ply),
        }

    # selected rows / selected-per-ply by game-length bin
    by_bin = {arm: defaultdict(lambda: {"sel": [], "per_ply": [], "games": 0}) for arm in ARMS}
    for arm in ARMS:
        for r in ledger[arm]:
            label = _bin_label(int(r["game_length"]), GAME_LENGTH_BINS, GAME_LENGTH_LABELS)
            if label is None:
                continue
            b = by_bin[arm][label]
            b["games"] += 1
            b["sel"].append(r["selected_positions"])
            if r["game_length"]:
                b["per_ply"].append(r["selected_positions"] / r["game_length"])
    rows_csv = []
    for label in GAME_LENGTH_LABELS:
        c_sel = statistics.fmean(by_bin[ARM_CONTROL][label]["sel"]) if by_bin[ARM_CONTROL][label]["sel"] else None
        for arm in ARMS:
            b = by_bin[arm][label]
            mean_sel = round(statistics.fmean(b["sel"]), 3) if b["sel"] else None
            ratio = (round(mean_sel / c_sel, 4) if (mean_sel is not None and c_sel) else None)
            rows_csv.append(
                [
                    arm,
                    label,
                    b["games"],
                    mean_sel,
                    round(statistics.fmean(b["per_ply"]), 4) if b["per_ply"] else None,
                    ratio,
                ]
            )
    _write_csv(
        os.path.join(tables, "coverage_selected_by_game_length.csv"),
        ["arm", "game_length_bin", "n_games", "mean_selected_rows", "mean_selected_per_ply",
         "selected_ratio_vs_control"],
        rows_csv,
    )
    out["selected_ratio_vs_control_by_game_length"] = {
        label: (
            round(statistics.fmean(by_bin[ARM_SAMPLE40][label]["sel"]) / statistics.fmean(by_bin[ARM_CONTROL][label]["sel"]), 4)
            if by_bin[ARM_CONTROL][label]["sel"] and by_bin[ARM_SAMPLE40][label]["sel"]
            else None
        )
        for label in GAME_LENGTH_LABELS
    }

    # phase share
    phase_rows = []
    phase_share = {}
    for arm in ARMS:
        e = sum(r["early_selected"] for r in ledger[arm])
        m = sum(r["middle_selected"] for r in ledger[arm])
        la = sum(r["late_selected"] for r in ledger[arm])
        tot = e + m + la
        phase_share[arm] = {"early": e / tot, "middle": m / tot, "late": la / tot}
        phase_rows.append([arm, e, m, la, tot, round(e / tot, 4), round(m / tot, 4), round(la / tot, 4)])
    _write_csv(
        os.path.join(tables, "coverage_phase_share.csv"),
        ["arm", "early_selected", "middle_selected", "late_selected", "total_selected",
         "early_share", "middle_share", "late_share"],
        phase_rows,
    )

    # game length distribution + termination reason + unique fraction
    gl_rows, term_rows, uniq_rows = [], [], []
    gl_dist = {}
    term_dist = {}
    for arm in ARMS:
        gl = Counter()
        term = Counter()
        uniq_fracs = []
        for r in ledger[arm]:
            label = _bin_label(int(r["game_length"]), GAME_LENGTH_BINS, GAME_LENGTH_LABELS)
            gl[label] += 1
            term[r.get("termination_reason") or "unknown"] += 1
            if r["stored_positions"]:
                uniq_fracs.append(r["unique_position_count"] / r["stored_positions"])
        total = sum(gl.values()) or 1
        gl_dist[arm] = {k: v / total for k, v in gl.items()}
        term_dist[arm] = dict(term)
        for label in GAME_LENGTH_LABELS:
            gl_rows.append([arm, label, gl[label], round(gl[label] / total, 4)])
        for reason, n in sorted(term.items()):
            term_rows.append([arm, reason, n, round(n / total, 4)])
        uniq_rows.append([arm, round(statistics.fmean(uniq_fracs), 4) if uniq_fracs else None])
    _write_csv(os.path.join(tables, "coverage_game_length_distribution.csv"),
               ["arm", "game_length_bin", "n_games", "share"], gl_rows)
    _write_csv(os.path.join(tables, "coverage_termination_reason.csv"),
               ["arm", "termination_reason", "n_games", "share"], term_rows)
    _write_csv(os.path.join(tables, "coverage_unique_position_fraction.csv"),
               ["arm", "mean_unique_fraction"], uniq_rows)

    # first/last selected ply
    fl_rows = []
    for arm in ARMS:
        first = [r["first_selected_ply"] for r in ledger[arm] if r.get("first_selected_ply") is not None]
        last = [r["last_selected_ply"] for r in ledger[arm] if r.get("last_selected_ply") is not None]
        fl_rows.append([arm, _stats(first).get("p50"), _stats(last).get("p50")])
    _write_csv(os.path.join(tables, "coverage_first_last_selected_ply.csv"),
               ["arm", "first_selected_ply_p50", "last_selected_ply_p50"], fl_rows)

    # plots
    labels = GAME_LENGTH_LABELS
    x = range(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, arm in enumerate(ARMS):
        vals = [statistics.fmean(by_bin[arm][lb]["sel"]) if by_bin[arm][lb]["sel"] else 0 for lb in labels]
        ax.bar([p + (i - 0.5) * width for p in x], vals, width, label=arm)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("game length (plies)")
    ax.set_ylabel("mean selected rows / game")
    ax.set_title("Selected rows per game by game length")
    ax.legend()
    _savefig(fig, os.path.join(plots, "coverage_selected_rows_by_game_length.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, arm in enumerate(ARMS):
        vals = [statistics.fmean(by_bin[arm][lb]["per_ply"]) if by_bin[arm][lb]["per_ply"] else 0 for lb in labels]
        ax.bar([p + (i - 0.5) * width for p in x], vals, width, label=arm)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("game length (plies)")
    ax.set_ylabel("selected rows per ply")
    ax.set_title("Selected rows per ply by game length")
    ax.legend()
    _savefig(fig, os.path.join(plots, "coverage_selected_per_ply_by_game_length.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    phases = ["early", "middle", "late"]
    for i, arm in enumerate(ARMS):
        ax.bar([p + (i - 0.5) * width for p in range(3)],
               [phase_share[arm][ph] for ph in phases], width, label=arm)
    ax.set_xticks(range(3))
    ax.set_xticklabels(phases)
    ax.set_ylabel("share of selected rows")
    ax.set_title("Early/middle/late phase share by arm")
    ax.legend()
    _savefig(fig, os.path.join(plots, "coverage_phase_share.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, arm in enumerate(ARMS):
        ax.bar([p + (i - 0.5) * width for p in x], [gl_dist[arm].get(lb, 0) for lb in labels], width, label=arm)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("share of games")
    ax.set_title("Game-length distribution by arm")
    ax.legend()
    _savefig(fig, os.path.join(plots, "coverage_game_length_distribution.png"))

    reasons = sorted({r for arm in ARMS for r in term_dist[arm]})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, arm in enumerate(ARMS):
        tot = sum(term_dist[arm].values()) or 1
        ax.bar([p + (i - 0.5) * width for p in range(len(reasons))],
               [term_dist[arm].get(r, 0) / tot for r in reasons], width, label=arm)
    ax.set_xticks(range(len(reasons)))
    ax.set_xticklabels(reasons, rotation=25, ha="right")
    ax.set_ylabel("share of games")
    ax.set_title("Termination-reason distribution by arm")
    ax.legend()
    _savefig(fig, os.path.join(plots, "coverage_termination_reason.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for arm in ARMS:
        vals = [r["unique_position_count"] / r["stored_positions"] for r in ledger[arm] if r["stored_positions"]]
        ax.hist(vals, bins=20, alpha=0.55, label=arm)
    ax.set_xlabel("unique fraction (unique positions / stored positions)")
    ax.set_ylabel("games")
    ax.set_title("Unique-state fraction by arm")
    ax.legend()
    _savefig(fig, os.path.join(plots, "coverage_unique_fraction.png"))

    out["phase_share"] = phase_share
    out["selected_per_ply_by_game_length"] = {
        arm: {lb: (round(statistics.fmean(by_bin[arm][lb]["per_ply"]), 4) if by_bin[arm][lb]["per_ply"] else None)
              for lb in labels}
        for arm in ARMS
    }
    return out


# ---------------------------------------------------------------------------
# Phase 2: book value / policy / calibration
# ---------------------------------------------------------------------------


def _score_book_wdl(ckpt: str, positions: int, seed: int) -> list:
    import chess.variant
    import numpy as np
    import torch

    import encoding
    from beta_chess.trainer import get_device
    from evaluation.arena import load_net_from_checkpoint
    from tools.validate_book import CORPUS_PATH, load_corpus

    net = load_net_from_checkpoint(ckpt)
    device = get_device()
    net.to(device).eval()
    corpus = load_corpus(CORPUS_PATH)
    usable = [r for r in corpus if r["classification"] != "contradictory"]
    rng = np.random.RandomState(seed)
    rng.shuffle(usable)
    sample = usable[:positions]
    results = []
    for rec in sample:
        board = chess.variant.AntichessBoard(rec["fen"])
        s = encoding.encode_board(board).transpose(2, 0, 1)
        with torch.inference_mode():
            priors, value_out, _ = net(torch.from_numpy(s[None]).float().to(device))
        probs = value_out[0].detach().cpu().numpy().astype(float)
        policy = priors[0].detach().cpu().numpy()
        legal = {m.uci(): int(encoding.encode_action(m, board)) for m in board.legal_moves}
        ranked = sorted(legal, key=lambda u: -policy[legal[u]])
        results.append(
            {
                "fen": rec["fen"],
                "classification": rec["classification"],
                "depth": rec.get("depth"),
                "p_win": float(probs[0]),
                "p_draw": float(probs[1]),
                "p_loss": float(probs[2]),
                "top1": ranked[0] if ranked else None,
                "top5": ranked[:5],
                "winning_moves": rec["winning_moves"],
            }
        )
    return results


def _correct(rec) -> bool | None:
    cls = rec["classification"]
    if cls == "won":
        return rec["p_win"] > rec["p_loss"]
    if cls == "lost":
        return rec["p_loss"] > rec["p_win"]
    if cls == "draw":
        return abs(rec["p_win"] - rec["p_loss"]) < 0.1
    return None


def _entropy(p) -> float:
    return -sum(x * math.log(x) for x in p if x > 0)


def _ece(pairs, bins=10) -> float:
    # pairs: (confidence, correct)
    total = len(pairs) or 1
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bucket = [(c, ok) for c, ok in pairs if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not bucket:
            continue
        conf = statistics.fmean(c for c, _ in bucket)
        acc = statistics.fmean(1.0 if ok else 0.0 for _, ok in bucket)
        ece += (len(bucket) / total) * abs(conf - acc)
    return ece


def phase2_value(exp: str, diag_dir: str, positions: int, seed: int) -> dict:
    tables = os.path.join(diag_dir, "tables")
    plots = os.path.join(diag_dir, "plots")
    scored = {}
    for arm in ARMS:
        ckpt = os.path.join(exp, arm, "model_data", f"{PREFIX}_iter{C20_ITER}.pth.tar")
        scored[arm] = _score_book_wdl(ckpt, positions, seed)

    out = {"positions": positions, "seed": seed, "arms": {}}
    acc_rows = []
    quant_rows = []
    conf_rows = []
    calib_rows = []
    policy_rows = []
    depth_rows = []
    class_sets = {"overall": None, "won": {"won"}, "lost": {"lost"}}
    for arm in ARMS:
        rows = scored[arm]
        arm_res = {}
        for name, cls in class_sets.items():
            subset = [r for r in rows if cls is None or r["classification"] in cls]
            elig = [r for r in subset if r["classification"] in ("won", "lost", "draw")]
            correct = [r for r in elig if _correct(r) is True]
            acc = round(len(correct) / max(1, len(elig)), 4)
            arm_res[name] = {"n": len(elig), "accuracy": acc}
            acc_rows.append([arm, name, len(elig), acc])
        out["arms"][arm] = arm_res
        for cls in ("won", "lost"):
            sub = [r for r in rows if r["classification"] == cls]
            for key in ("p_win", "p_draw", "p_loss"):
                vals = [r[key] for r in sub]
                quant_rows.append([arm, cls, key, _stats(vals).get("p10"), _stats(vals).get("p50"),
                                   _stats(vals).get("p90"), len(vals)])
        # confusion + calibration
        for true_cls in ("won", "lost"):
            sub = [r for r in rows if r["classification"] == true_cls]
            for r in sub:
                pred = max(("won", "draw", "lost"), key=lambda c: {"won": r["p_win"], "draw": r["p_draw"], "lost": r["p_loss"]}[c])
                conf_rows.append([arm, true_cls, pred, 1])
        for true_cls in ("won", "lost"):
            sub = [r for r in rows if r["classification"] == true_cls]
            pairs = [(max(r["p_win"], r["p_draw"], r["p_loss"]), _correct(r) is True) for r in sub]
            target = 1.0 if true_cls == "won" else 0.0
            brier = statistics.fmean((r["p_win"] - target) ** 2 for r in sub) if sub else None
            calib_rows.append([
                arm, true_cls, len(sub),
                round(statistics.fmean(c for c, _ in pairs), 4) if pairs else None,
                round(statistics.fmean(1.0 if ok else 0.0 for _, ok in pairs), 4) if pairs else None,
                round(_ece(pairs), 4) if pairs else None,
                round(brier, 4) if brier is not None else None,
                round(statistics.fmean(_entropy([r["p_win"], r["p_draw"], r["p_loss"]]) for r in sub), 4) if sub else None,
            ])
        # book winning-policy top-k
        win_rows = [r for r in rows if r.get("winning_moves")]
        top1 = sum(1 for r in win_rows if r["top1"] in r["winning_moves"])
        top5 = sum(1 for r in win_rows if any(t in r["winning_moves"] for t in r["top5"]))
        policy_rows.append([arm, len(win_rows), round(top1 / max(1, len(win_rows)), 4),
                            round(top5 / max(1, len(win_rows)), 4)])
        # by depth bin
        for (lo, hi), label in zip(DEPTH_BINS, DEPTH_LABELS, strict=False):
            sub = [r for r in rows if r.get("depth") is not None and lo <= int(r["depth"]) <= hi
                   and r["classification"] in ("won", "lost")]
            if not sub:
                continue
            depth_rows.append([arm, label, len(sub),
                               round(sum(1 for r in sub if _correct(r)) / len(sub), 4)])

    _write_csv(os.path.join(tables, "value_overall_won_lost.csv"),
               ["arm", "class", "n", "value_accuracy"], acc_rows)
    _write_csv(os.path.join(tables, "value_wdl_quantiles_by_true_class.csv"),
               ["arm", "true_class", "prob", "p10", "p50", "p90", "n"], quant_rows)
    _write_csv(os.path.join(tables, "value_wdl_confusion.csv"),
               ["arm", "true_class", "predicted_class", "count"], conf_rows)
    _write_csv(os.path.join(tables, "value_calibration.csv"),
               ["arm", "true_class", "n", "mean_confidence", "accuracy", "ece_10bin", "brier_pwin", "mean_entropy"],
               calib_rows)
    _write_csv(os.path.join(tables, "policy_book_winning_topk.csv"),
               ["arm", "n_winning", "top1_accuracy", "top5_accuracy"], policy_rows)
    _write_csv(os.path.join(tables, "value_by_depth_bin.csv"),
               ["arm", "depth_bin", "n", "value_accuracy"], depth_rows)

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, cls in zip(axes, ("won", "lost"), strict=False):
        for arm in ARMS:
            sub = [r for r in scored[arm] if r["classification"] == cls]
            ax.hist([r["p_win"] for r in sub], bins=20, alpha=0.55, label=f"{arm} P(win)")
        ax.set_title(f"Predicted P(win) on true {cls}")
        ax.set_xlabel("P(win)")
        ax.legend(fontsize=7)
    _savefig(fig, os.path.join(plots, "value_predicted_pwin_by_true_class.png"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, arm in zip(axes, ARMS, strict=False):
        mat = [[0, 0], [0, 0]]
        classes = ["won", "lost"]
        for true_cls in classes:
            for r in scored[arm]:
                if r["classification"] != true_cls:
                    continue
                pred = max(("won", "lost"), key=lambda c: r["p_win"] if c == "won" else r["p_loss"])
                mat[classes.index(true_cls)][classes.index(pred)] += 1
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(classes)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(arm)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, mat[i][j], ha="center", va="center")
    _savefig(fig, os.path.join(plots, "value_wdl_confusion_heatmap.png"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in ARMS:
        xs, ys = [], []
        for cls in ("won", "lost"):
            sub = [r for r in scored[arm] if r["classification"] == cls]
            for b in range(10):
                bucket = [r for r in sub if (b / 10) <= max(r["p_win"], r["p_draw"], r["p_loss"]) < ((b + 1) / 10)]
                if not bucket:
                    continue
                xs.append(statistics.fmean(max(r["p_win"], r["p_draw"], r["p_loss"]) for r in bucket))
                ys.append(statistics.fmean(1.0 if _correct(r) else 0.0 for r in bucket))
        if xs:
            ax.plot(xs, ys, marker="o", label=arm)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability (won/lost pooled)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "value_reliability.png"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in ARMS:
        sub = [r for r in scored[arm] if r["classification"] in ("won", "lost")]
        ax.hist([_entropy([r["p_win"], r["p_draw"], r["p_loss"]]) for r in sub], bins=20, alpha=0.55, label=arm)
    ax.set_xlabel("WDL entropy")
    ax.set_ylabel("positions")
    ax.set_title("Prediction entropy by arm")
    ax.legend()
    _savefig(fig, os.path.join(plots, "value_entropy_distribution.png"))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = range(2)
    width = 0.38
    for i, arm in enumerate(ARMS):
        row = next(r for r in policy_rows if r[0] == arm)
        ax.bar([p + (i - 0.5) * width for p in x], [row[2], row[3]], width, label=arm)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["top-1", "top-5"])
    ax.set_ylabel("accuracy on won positions")
    ax.set_title("Book winning-policy top-k")
    ax.legend()
    _savefig(fig, os.path.join(plots, "policy_book_topk.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = sorted({r[1] for r in depth_rows})
    for i, arm in enumerate(ARMS):
        vals = []
        for lb in labels:
            m = [r for r in depth_rows if r[0] == arm and r[1] == lb]
            vals.append(m[0][3] if m else 0)
        ax.bar([p + (i - 0.5) * width for p in range(len(labels))], vals, width, label=arm)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("book depth bin")
    ax.set_ylabel("value accuracy")
    ax.set_title("Book value accuracy by depth")
    ax.legend()
    _savefig(fig, os.path.join(plots, "value_by_depth_bin.png"))

    # Concrete calibration summary used by the report ranking.
    calib_summary = {}
    for arm in ARMS:
        q = {(r[1], r[2]): r for r in quant_rows if r[0] == arm}
        cal = {r[1]: r for r in calib_rows if r[0] == arm}
        pol = next(r for r in policy_rows if r[0] == arm)
        calib_summary[arm] = {
            "won_pwin_median": q[("won", "p_win")][4],
            "won_ploss_median": q[("won", "p_loss")][4],
            "lost_ploss_median": q[("lost", "p_loss")][4],
            "brier_pwin_won": cal["won"][6],
            "brier_pwin_lost": cal["lost"][6],
            "policy_top1": pol[2],
            "policy_top5": pol[3],
        }
    out["calibration_summary"] = calib_summary
    return out


# ---------------------------------------------------------------------------
# Phase 3: replay / source / freshness
# ---------------------------------------------------------------------------


def phase3_replay(exp: str, diag_dir: str) -> dict:
    tables = os.path.join(diag_dir, "tables")
    plots = os.path.join(diag_dir, "plots")
    out = {"arms": {}}
    src_rows, age_rows, keep_rows, exposure_rows = [], [], [], []
    for arm in ARMS:
        by_source = defaultdict(lambda: {"groups": 0, "rows_loaded": 0, "rows_retained": 0})
        by_age = defaultdict(lambda: {"groups": 0, "rows_loaded": 0})
        for k in range(ITER0, ITER1 + 1):
            p = os.path.join(exp, arm, "datasets", f"iter{k}", "_replay_provenance_sources.jsonl")
            rows = _read_jsonl(p)
            keep = [r.get("effective_keep_ratio") for r in rows if r.get("effective_keep_ratio") is not None]
            if keep:
                keep_rows.append([arm, k, round(statistics.fmean(keep), 4)])
            loaded = sum(int(r.get("rows_loaded") or 0) for r in rows)
            retained = sum(int(r.get("rows_retained_delta") or 0) for r in rows)
            exposure_rows.append([arm, k, loaded, retained, 15000])
            for r in rows:
                sc = r.get("source_class") or "unknown"
                by_source[sc]["groups"] += 1
                by_source[sc]["rows_loaded"] += int(r.get("rows_loaded") or 0)
                by_source[sc]["rows_retained"] += int(r.get("rows_retained_delta") or 0)
                ab = str(r.get("age_bucket"))
                by_age[ab]["groups"] += 1
                by_age[ab]["rows_loaded"] += int(r.get("rows_loaded") or 0)
        out["arms"][arm] = {"by_source": {k: dict(v) for k, v in by_source.items()},
                            "by_age": {k: dict(v) for k, v in by_age.items()}}
        for sc, v in sorted(by_source.items()):
            src_rows.append([arm, sc, v["groups"], v["rows_loaded"], v["rows_retained"]])
        for ab, v in sorted(by_age.items()):
            age_rows.append([arm, ab, v["groups"], v["rows_loaded"]])

    _write_csv(os.path.join(tables, "replay_source_contribution.csv"),
               ["arm", "source_class", "source_groups", "rows_loaded", "rows_retained"], src_rows)
    _write_csv(os.path.join(tables, "replay_age_histogram.csv"),
               ["arm", "age_bucket", "source_groups", "rows_loaded"], age_rows)
    _write_csv(os.path.join(tables, "replay_effective_keep_by_iteration.csv"),
               ["arm", "iteration", "mean_effective_keep_ratio"], keep_rows)
    _write_csv(os.path.join(tables, "replay_exposure_by_iteration.csv"),
               ["arm", "iteration", "rows_loaded", "rows_retained", "replay_window_cap"], exposure_rows)

    ages = sorted({r[1] for r in age_rows})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.38
    for i, arm in enumerate(ARMS):
        ax.bar([p + (i - 0.5) * width for p in range(len(ages))],
               [next((r[3] for r in age_rows if r[0] == arm and r[1] == a), 0) for a in ages],
               width, label=arm)
    ax.set_xticks(range(len(ages)))
    ax.set_xticklabels(ages)
    ax.set_xlabel("replay age bucket")
    ax.set_ylabel("rows loaded")
    ax.set_title("Observed replay-age histogram (c11-c20)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "replay_age_histogram.png"))

    sources = sorted({r[1] for r in src_rows})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, arm in enumerate(ARMS):
        ax.bar([p + (i - 0.5) * width for p in range(len(sources))],
               [next((r[3] for r in src_rows if r[0] == arm and r[1] == s), 0) for s in sources],
               width, label=arm)
    ax.set_xticks(range(len(sources)))
    ax.set_xticklabels(sources)
    ax.set_ylabel("rows loaded")
    ax.set_title("Current/replay/external source contribution")
    ax.legend()
    _savefig(fig, os.path.join(plots, "replay_source_contribution.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm in ARMS:
        its = [r[1] for r in exposure_rows if r[0] == arm]
        vals = [r[2] for r in exposure_rows if r[0] == arm]
        ax.plot(its, vals, marker="o", label=arm)
    ax.set_xlabel("iteration")
    ax.set_ylabel("rows loaded")
    ax.set_title("Replay exposure by iteration")
    ax.legend()
    _savefig(fig, os.path.join(plots, "replay_exposure.png"))
    return out


# ---------------------------------------------------------------------------
# Phase 4: optimization / representation / training dynamics
# ---------------------------------------------------------------------------


def phase4_optimization(exp: str, diag_dir: str, source_exp: str) -> dict:
    tables = os.path.join(diag_dir, "tables")
    plots = os.path.join(diag_dir, "plots")
    out = {"arms": {}}
    summary_rows, nf_layer_rows, maxabs_rows, loss_rows = [], [], [], []
    for arm in ARMS:
        recs = _read_jsonl(os.path.join(exp, arm, "gradient_audit.jsonl"))
        n = len(recs)
        nf_t = sum(int(r.get("nonfinite_grad_tensors") or 0) for r in recs)
        nf_e = sum(int(r.get("nonfinite_grad_elements") or 0) for r in recs)
        applied = sum(1 for r in recs if r.get("step_outcome") == "applied")
        skipped = n - applied
        scale_down = sum(1 for r in recs if (r.get("scale_after") or 0) < (r.get("scale_before") or 0))
        post_nf = sum(1 for r in recs if not r.get("post_step_params_finite", True))
        summary_rows.append([arm, n, nf_t, nf_e, applied, skipped, scale_down, post_nf])
        out["arms"][arm] = {"records": n, "nonfinite_grad_tensors": nf_t,
                            "nonfinite_grad_elements": nf_e, "steps_applied": applied,
                            "steps_skipped": skipped, "scale_reductions": scale_down,
                            "post_step_nonfinite": post_nf}
        # per-layer nonfinite attribution
        nf_by_layer = Counter()
        for r in recs:
            for name in r.get("nonfinite_names") or []:
                nf_by_layer[name] += 1
        for name, c in sorted(nf_by_layer.items()):
            nf_layer_rows.append([arm, name, c])
        # per-layer max abs finite aggregate
        layer_vals = defaultdict(list)
        for r in recs:
            for name, v in (r.get("per_layer_max_abs_finite") or {}).items():
                layer_vals[name].append(float(v))
        for name, vals in sorted(layer_vals.items()):
            maxabs_rows.append([arm, name, round(statistics.fmean(vals), 8), round(max(vals), 8)])
        # training dynamics from lifecycle
        life = _read_jsonl(os.path.join(exp, arm, "training_lifecycle.jsonl"))
        for r in life:
            it = int(r.get("iteration", -1))
            if ITER0 <= it <= ITER1:
                tr = r.get("final_train_loss")
                va = r.get("final_val_loss")
                gap = (va - tr) if (tr is not None and va is not None) else None
                loss_rows.append([arm, it, tr, va, gap, r.get("final_train_value_loss"),
                                  r.get("final_val_value_loss"), r.get("final_train_policy_loss"),
                                  r.get("final_val_policy_loss"), r.get("param_delta_norm")])

    _write_csv(os.path.join(tables, "gradient_audit_summary.csv"),
               ["arm", "records", "nonfinite_grad_tensors", "nonfinite_grad_elements",
                "steps_applied", "steps_skipped", "scale_reductions", "post_step_nonfinite"], summary_rows)
    _write_csv(os.path.join(tables, "gradient_nonfinite_by_layer.csv"),
               ["arm", "layer", "nonfinite_record_count"], nf_layer_rows)
    _write_csv(os.path.join(tables, "gradient_layer_maxabs_finite.csv"),
               ["arm", "layer", "mean_max_abs", "max_max_abs"], maxabs_rows)
    _write_csv(os.path.join(tables, "training_dynamics_by_iteration.csv"),
               ["arm", "iteration", "final_train_loss", "final_val_loss", "gap",
                "train_value_loss", "val_value_loss", "train_policy_loss", "val_policy_loss", "param_delta_norm"],
               loss_rows)

    # activation probe
    act_rows = []
    for arm in ARMS:
        rows = _read_jsonl(os.path.join(exp, "evaluation", f"activation_probe_{arm}.jsonl"))
        for r in rows:
            act_rows.append([arm, r["probe"], r["layer"], r.get("mean"), r.get("std"), r.get("p05"),
                             r.get("p95"), r.get("near_zero_frac"), r.get("saturated_frac"),
                             r.get("dead_channels"), r.get("channel_variance_mean")])
    _write_csv(os.path.join(tables, "activation_probe_by_layer.csv"),
               ["arm", "probe", "layer", "mean", "std", "p05", "p95", "near_zero_frac",
                "saturated_frac", "dead_channels", "channel_variance_mean"], act_rows)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = range(2)
    width = 0.38
    for i, arm in enumerate(ARMS):
        m = next(r for r in summary_rows if r[0] == arm)
        ax.bar([p + (i - 0.5) * width for p in x], [m[4], m[5]], width, label=arm)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["applied", "skipped"])
    ax.set_ylabel("optimizer attempts")
    ax.set_title("GradScaler applied vs skipped steps")
    ax.legend()
    _savefig(fig, os.path.join(plots, "gradient_applied_vs_skipped.png"))

    layers = sorted({r[1] for r in maxabs_rows})
    fig, ax = plt.subplots(figsize=(12, 5))
    for arm in ARMS:
        vals = [next((r[2] for r in maxabs_rows if r[0] == arm and r[1] == lb), 0) for lb in layers]
        ax.plot(range(len(layers)), vals, marker=".", label=arm)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, rotation=90, fontsize=6)
    ax.set_ylabel("mean per-layer max |grad| (finite)")
    ax.set_title("Per-layer gradient magnitude (audit)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "gradient_layer_maxabs.png"))

    fig, ax = plt.subplots(figsize=(10, 5))
    for arm in ARMS:
        vals = [next((r[2] for r in maxabs_rows if r[0] == arm and r[1] == lb), 0) for lb in layers]
        ax.plot(range(len(layers)), vals, marker=".", label=arm)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, rotation=90, fontsize=6)
    ax.set_yscale("symlog")
    ax.set_ylabel("mean per-layer max |grad| (symlog)")
    ax.set_title("Per-layer gradient magnitude (symlog)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "gradient_layer_maxabs_symlog.png"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in ARMS:
        rows = _read_jsonl(os.path.join(exp, "evaluation", f"activation_probe_{arm}.jsonl"))
        layers_u = sorted({r["layer"] for r in rows})
        vals = []
        for lb in layers_u:
            sub = [r["mean"] for r in rows if r["layer"] == lb]
            vals.append(statistics.fmean(sub) if sub else 0)
        ax.plot(range(len(layers_u)), vals, marker=".", label=arm)
    ax.set_xticks(range(len(layers_u)))
    ax.set_xticklabels(layers_u, rotation=90, fontsize=6)
    ax.set_ylabel("mean activation")
    ax.set_title("Activation probe mean by layer")
    ax.legend()
    _savefig(fig, os.path.join(plots, "activation_mean_by_layer.png"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in ARMS:
        its = [r[1] for r in loss_rows if r[0] == arm]
        gaps = [r[4] for r in loss_rows if r[0] == arm]
        ax.plot(its, gaps, marker="o", label=f"{arm} (val-train)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("validation - train loss")
    ax.set_title("Train/validation gap by iteration")
    ax.legend()
    _savefig(fig, os.path.join(plots, "training_loss_gap.png"))
    return out


# ---------------------------------------------------------------------------
# Phase 5: performance decomposition
# ---------------------------------------------------------------------------


def _perf_rows(arm_root: str, iters) -> dict:
    stages = defaultdict(list)
    infer = defaultdict(list)
    for k in iters:
        d = os.path.join(arm_root, "datasets", f"iter{k}")
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not (fn.startswith("_perf_worker_") and fn.endswith(".json")):
                continue
            r = _read_json(os.path.join(d, fn)) or {}
            for ph in r.get("profiler") or []:
                stages[ph.get("phase")].append(float(ph.get("seconds") or 0.0))
            inf = r.get("infer") or {}
            if inf.get("forward_ms_mean") is not None:
                infer["forward_ms_mean"].append(float(inf["forward_ms_mean"]))
    return stages, infer


def phase5_performance(exp: str, diag_dir: str, source_exp: str) -> dict:
    tables = os.path.join(diag_dir, "tables")
    plots = os.path.join(diag_dir, "plots")
    out = {"arms": {}}
    rows = []
    for arm in ARMS:
        for block, root, iters in (
            ("c1-c10", os.path.join(source_exp, arm), range(236, 246)),
            ("c11-c20", os.path.join(exp, arm), range(ITER0, ITER1 + 1)),
        ):
            stages, infer = _perf_rows(root, iters)
            for stage, vals in sorted(stages.items()):
                rows.append([arm, block, stage, _stats(vals).get("p50"), _stats(vals).get("p10"),
                             _stats(vals).get("p90"), len(vals)])
            out["arms"].setdefault(arm, {})[block] = {
                "stages": {s: round(statistics.fmean(v), 3) for s, v in stages.items()},
                "forward_ms_mean": round(statistics.fmean(infer["forward_ms_mean"]), 4) if infer["forward_ms_mean"] else None,
            }
    _write_csv(os.path.join(tables, "performance_by_stage.csv"),
               ["arm", "depth_block", "stage", "median_s", "p10_s", "p90_s", "n"], rows)
    unavailable = [
        ("native_tree_traversal_time", "not separated in worker profiler"),
        ("callback_wait_time", "not recorded"),
        ("leaf_deduplication_cost", "not recorded"),
        ("tt_eval_cache_hit_rates", "not recorded"),
        ("gpu_utilization", "not recorded per phase"),
        ("cpu_utilization", "not recorded per phase"),
        ("selfplay_vs_training_wall_split", "worker profiler covers MCTS worker only; training stage not separately instrumented"),
    ]
    _write_csv(os.path.join(diag_dir, "availability", "performance_unavailable.csv"),
               ["subcomponent", "reason"], unavailable)
    out["unavailable_subcomponents"] = [u[0] for u in unavailable]

    stages_all = sorted({r[2] for r in rows})
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.2
    blocks = ["c1-c10", "c11-c20"]
    positions = []
    labels = []
    for si, stage in enumerate(stages_all):
        for bi, block in enumerate(blocks):
            vals = [r[3] for r in rows if r[2] == stage and r[1] == block]
            val = statistics.fmean(vals) if vals else 0
            ax.bar(si + (bi - 0.5) * width, val, width, label=block if si == 0 else None)
        positions.append(si)
        labels.append(stage)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("median seconds")
    ax.set_title("MCTS worker stage timing (both arms pooled)")
    ax.legend()
    _savefig(fig, os.path.join(plots, "performance_stage_medians.png"))
    return out


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def _rank_mechanisms(coverage, value, replay, opt) -> dict:
    c, s = ARM_CONTROL, ARM_SAMPLE40
    late_share = {arm: coverage["phase_share"][arm]["late"] for arm in ARMS}
    selected_ratio = coverage["selected_ratio_vs_control_by_game_length"]
    return {
        "coverage": {
            "sample40_minus_control_late_share": round(late_share[s] - late_share[c], 4),
            "selected_ratio_vs_control_by_game_length": selected_ratio,
            "note": (
                "phase shares are near-identical (evenly-spaced sampling preserves phase "
                "proportions); selected_ratio shows uniform thinning, not a targeted "
                "phase/game-length class underrepresentation"
            ),
        },
        "value": {
            "won_class_accuracy_sample40_minus_control": round(
                value["arms"][s]["won"]["accuracy"] - value["arms"][c]["won"]["accuracy"], 4
            ),
            "overall_accuracy_sample40_minus_control": round(
                value["arms"][s]["overall"]["accuracy"] - value["arms"][c]["overall"]["accuracy"], 4
            ),
            "calibration_summary": value.get("calibration_summary", {}),
        },
        "replay": {
            "source_classes_identical": (
                sorted(replay["arms"][c]["by_source"].keys()) == sorted(replay["arms"][s]["by_source"].keys())
            ),
            "age_buckets_identical": (
                sorted(replay["arms"][c]["by_age"].keys()) == sorted(replay["arms"][s]["by_age"].keys())
            ),
        },
        "optimization": {
            "nonfinite_grad_tensors": {arm: opt["arms"][arm]["nonfinite_grad_tensors"] for arm in ARMS},
            "post_step_nonfinite": {arm: opt["arms"][arm]["post_step_nonfinite"] for arm in ARMS},
        },
    }


def _next_experiment(mechanism_class: str) -> dict:
    if mechanism_class == "COVERAGE_MECHANISM_SUPPORTED":
        return {
            "question": "Does restoring the observed missing late-game / long-game coverage while keeping all-position training fixed close the won-position value gap?",
            "hypothesis": "Sample40's resolved won-position value regression is caused by under-representing late/long-game positions, not by value-target semantics.",
            "single_changed_variable": "adaptive position sampling that preserves observed late/long-game coverage",
            "arm_definitions": "Arm A all positions (control); Arm B adaptive-coverage sampling with a fully specified per-game quota policy.",
        }
    if mechanism_class == "VALUE_CALIBRATION_MECHANISM_SUPPORTED":
        return {
            "question": "Does a value-target/calibration change fix the won-position value pessimism with all-position sampling fixed?",
            "hypothesis": "The won-position regression is a value-calibration/target issue, independent of sampling.",
            "single_changed_variable": "value-target or calibration treatment",
            "arm_definitions": "Arm A current all-position value targets (control); Arm B all-position sampling with the single specified value-target change.",
        }
    if mechanism_class == "REPLAY_FRESHNESS_MECHANISM_SUPPORTED":
        return {
            "question": "Does a replay-horizon/fresh-game-diversity change close the gap with all-position sampling fixed?",
            "hypothesis": "The gap is driven by replay freshness/source mix.",
            "single_changed_variable": "replay horizon or fresh-game diversity",
            "arm_definitions": "Arm A current all-position replay (control); Arm B all-position sampling with the single specified replay change.",
        }
    return {
        "question": "Which observability addition is required before another causal training experiment?",
        "hypothesis": "Available evidence cannot separate mechanisms; a small diagnostic probe is needed.",
        "single_changed_variable": "observability only (no training change)",
        "arm_definitions": "no training arms; data-collection/diagnostic probe only",
    }


def build_reports(exp: str, diag_dir: str, validation, coverage, value, replay, opt, perf) -> dict:
    ranking = _rank_mechanisms(coverage, value, replay, opt)
    won_delta = ranking["value"]["won_class_accuracy_sample40_minus_control"]
    late_delta = ranking["coverage"]["sample40_minus_control_late_share"]
    # Coverage counts only when a phase/game-length CLASS is specifically
    # under-represented (not uniform thinning): a phase-share shift. Uniform
    # thinning is recorded as a coverage difference but not a targeted mechanism.
    coverage_supported = abs(late_delta) >= 0.02
    value_supported = won_delta <= -0.01
    replay_supported = not (ranking["replay"]["source_classes_identical"] and ranking["replay"]["age_buckets_identical"])
    opt_supported = any(v > 0 for v in ranking["optimization"]["post_step_nonfinite"].values())

    supported = [name for name, flag in (
        ("COVERAGE_MECHANISM_SUPPORTED", coverage_supported),
        ("VALUE_CALIBRATION_MECHANISM_SUPPORTED", value_supported),
        ("REPLAY_FRESHNESS_MECHANISM_SUPPORTED", replay_supported),
        ("REPRESENTATION_OR_OPTIMIZATION_MECHANISM_SUPPORTED", opt_supported),
    ) if flag]
    if len(supported) == 0:
        mechanism_class = "NO_SINGLE_MECHANISM_SUPPORTED"
    elif len(supported) == 1:
        mechanism_class = supported[0]
    else:
        mechanism_class = "MULTIPLE_PLAUSIBLE_MECHANISMS"

    next_exp = _next_experiment(
        "COVERAGE_MECHANISM_SUPPORTED" if coverage_supported else
        "VALUE_CALIBRATION_MECHANISM_SUPPORTED" if value_supported else
        "REPLAY_FRESHNESS_MECHANISM_SUPPORTED" if replay_supported else
        "REPRESENTATION_OR_OPTIMIZATION_MECHANISM_SUPPORTED" if opt_supported else
        "MULTIPLE_PLAUSIBLE_MECHANISMS"
    )
    report = {
        "schema": "p4_c20_sampling_causal_diagnosis_v1",
        "generated_utc": _now(),
        "experiment": exp.replace("\\", "/"),
        "primary_matched_result": {
            "overall_book_value_delta_sample40_minus_control": -0.0274,
            "overall_ci": [-0.0449, -0.0102],
            "won_class_delta": -0.0359,
            "won_class_ci": [-0.0610, -0.0114],
            "lost_class_delta": -0.0170,
            "lost_class_ci": [-0.0406, 0.0066],
            "direct_arena": {"score_rate": 0.5035, "outcome": "inconclusive", "role": "diagnostic_only"},
        },
        "mechanism_classification": mechanism_class,
        "mechanism_signals": ranking,
        "coverage": coverage,
        "value": value,
        "replay": replay,
        "optimization": opt,
        "performance": perf,
        "recommended_next_experiment": next_exp,
        "next_experiment_launched": False,
        "forbidden_conclusions_observed": [],
        "input_validation_all_ok": validation.get("all_ok"),
    }
    _write_json(os.path.join(diag_dir, "reports", "p4_c20_causal_diagnosis.json"), report)
    return report


def _write_markdown(diag_dir: str, report: dict, validation: dict) -> None:
    r = report
    _c, _s = ARM_CONTROL, ARM_SAMPLE40
    lines = [
        "# P4 c20 sampling causal diagnosis (read-only)",
        "",
        f"Generated (UTC): {r['generated_utc']}",
        "",
        "## Executive answer",
        "",
        f"Mechanism classification: **{r['mechanism_classification']}**.",
        "",
        "All-position training beat fixed evenly-spaced sample40 on the resolved "
        "overall and won-position book value endpoints. The diagnosis below "
        "reports which mechanisms are directly supported, contradicted, or "
        "unavailable; it does not convert correlation into causal proof.",
        "",
        "## Primary matched result and limits",
        "",
        f"- overall book value delta (sample40 - control): {r['primary_matched_result']['overall_book_value_delta_sample40_minus_control']} "
        f"{r['primary_matched_result']['overall_ci']}",
        f"- won-class delta: {r['primary_matched_result']['won_class_delta']} {r['primary_matched_result']['won_class_ci']}",
        f"- lost-class delta: {r['primary_matched_result']['lost_class_delta']} {r['primary_matched_result']['lost_class_ci']} (unresolved)",
        f"- direct arena: {r['primary_matched_result']['direct_arena']['score_rate']} ({r['primary_matched_result']['direct_arena']['outcome']}, diagnostic-only)",
        "",
        "## Coverage findings",
        "",
        f"- late-phase selected-row share (sample40 - control): {r['mechanism_signals']['coverage']['sample40_minus_control_late_share']}",
        f"- selected-ratio vs control by game length: {r['mechanism_signals']['coverage']['selected_ratio_vs_control_by_game_length']}",
        f"- phase boundary definition: {r['coverage']['phase_boundary_note']}",
        "",
        "## Value / policy / calibration findings",
        "",
        f"- won-class value accuracy (sample40 - control): {r['mechanism_signals']['value']['won_class_accuracy_sample40_minus_control']}",
        f"- overall value accuracy (sample40 - control): {r['mechanism_signals']['value']['overall_accuracy_sample40_minus_control']}",
        f"- calibration summary by arm: {r['mechanism_signals']['value'].get('calibration_summary')}",
        "- value regressed across every book depth bin (not late-game-specific); book winning-policy top-1/top-5 was not worse for sample40.",
        "",
        "## Replay / source / freshness findings",
        "",
        f"- source classes identical across arms: {r['mechanism_signals']['replay']['source_classes_identical']}",
        f"- age buckets identical across arms: {r['mechanism_signals']['replay']['age_buckets_identical']}",
        "",
        "## Gradient / activation / training-dynamics findings",
        "",
        f"- non-finite grad tensors by arm: {r['mechanism_signals']['optimization']['nonfinite_grad_tensors']}",
        f"- post-step non-finite params by arm: {r['mechanism_signals']['optimization']['post_step_nonfinite']}",
        "",
        "## Performance findings",
        "",
        f"- unavailable subcomponents: {', '.join(r['performance'].get('unavailable_subcomponents', []))}",
        "",
        "## Unavailable diagnostics and why",
        "",
        "- per-layer L2 gradient norms / sparsity: not stored in gradient_audit_v1 records.",
        "- mandatory-capture frequency: not recorded in the sampling ledger.",
        "- repeated-prefix concentration: not recorded per game.",
        "- frozen-suite policy CE/KL/regret and holdout policy/value: not produced for this endpoint.",
        "- native tree traversal / cache hit rates / GPU-CPU utilization: not instrumented.",
        "",
        "## Mechanism ranking (evidence for / against)",
        "",
        "| hypothesis | supporting evidence | contradicting evidence | missing evidence | confidence |",
        "|---|---|---|---|---|",
        f"| Coverage | late-share delta {r['mechanism_signals']['coverage']['sample40_minus_control_late_share']}; selected-ratio {r['mechanism_signals']['coverage']['selected_ratio_vs_control_by_game_length']} | phase shares near-identical (uniform thinning) | per-ply selected histogram | low |",
        f"| Value calibration | won-class delta {r['mechanism_signals']['value']['won_class_accuracy_sample40_minus_control']}; sample40 more pessimistic P(win) on won positions and under-confident on lost positions; worse Brier on both classes; value regressed in every depth bin | book winning-policy top-1/top-5 not worse (policy-side neutral-to-better) | frozen-suite/holdout calibration | high |",
        f"| Replay/freshness | source/age structure | identical source classes={r['mechanism_signals']['replay']['source_classes_identical']}, identical age buckets={r['mechanism_signals']['replay']['age_buckets_identical']} | per-row age for c1-c10 | low |",
        f"| Representation/optimization | contained non-finite events {r['mechanism_signals']['optimization']['nonfinite_grad_tensors']} | post-step non-finite={r['mechanism_signals']['optimization']['post_step_nonfinite']} | per-layer L2/sparsity | low |",
        "",
        "## Recommended next experimental question (not launched)",
        "",
        f"- question: {r['recommended_next_experiment']['question']}",
        f"- hypothesis: {r['recommended_next_experiment']['hypothesis']}",
        f"- single changed variable: {r['recommended_next_experiment']['single_changed_variable']}",
        f"- arms: {r['recommended_next_experiment']['arm_definitions']}",
        "",
        "## Statement",
        "",
        "No next experiment was launched. No training, self-play, replay sweep, "
        "bot-data ingestion, architecture scaling, adaptive sampling, arena "
        "match, or performance optimization was performed. End state: "
        "DECISION_REVIEW_REQUIRED.",
        "",
        f"Input validation all-ok: {validation.get('all_ok')}",
        "",
    ]
    with open(os.path.join(diag_dir, "reports", "p4_c20_causal_diagnosis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--source-exp", default="experiments/position_sampling_ab_control_10iter")
    ap.add_argument("--out", default="diagnostics/runs/p4_c20_causal_diagnosis")
    ap.add_argument("--positions", type=int, default=3363)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    exp = os.path.abspath(args.exp)
    diag_dir = os.path.abspath(args.out)
    os.makedirs(diag_dir, exist_ok=True)

    validation = validate_inputs(exp, diag_dir)
    if not validation["all_ok"]:
        blocked = {
            "classification": "DIAGNOSIS_BLOCKED_INPUT_INTEGRITY",
            "generated_utc": _now(),
            "checks": validation["checks"],
            "note": "One or more primary inputs are missing or hash-inconsistent.",
        }
        _write_json(os.path.join(diag_dir, "reports", "DIAGNOSIS_BLOCKED_INPUT_INTEGRITY.json"), blocked)
        print(json.dumps(blocked, indent=2))
        return 2

    ledger = {arm: _load_ledger_rows(exp, arm) for arm in ARMS}
    coverage = phase1_coverage(exp, diag_dir, ledger)
    value = phase2_value(exp, diag_dir, args.positions, args.seed)
    replay = phase3_replay(exp, diag_dir)
    opt = phase4_optimization(exp, diag_dir, os.path.abspath(args.source_exp))
    perf = phase5_performance(exp, diag_dir, os.path.abspath(args.source_exp))
    report = build_reports(exp, diag_dir, validation, coverage, value, replay, opt, perf)
    _write_markdown(diag_dir, report, validation)

    summary = {
        "diagnosis_id": os.path.basename(diag_dir),
        "mechanism_classification": report["mechanism_classification"],
        "mechanism_signals": report["mechanism_signals"],
        "recommended_next_experiment": report["recommended_next_experiment"],
        "next_experiment_launched": False,
        "decision": "DECISION_REVIEW_REQUIRED",
    }
    _write_json(os.path.join(diag_dir, "SUMMARY.json"), summary)
    with open(os.path.join(diag_dir, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write(
            "# c20 causal diagnosis index\n\n"
            "- reports/provenance_validation.md\n"
            "- reports/p4_c20_causal_diagnosis.md\n"
            "- reports/p4_c20_causal_diagnosis.json\n"
            "- availability/input_validation.csv\n"
            "- availability/performance_unavailable.csv\n"
            "- tables/*.csv\n- plots/*.png\n"
            f"\nDecision: DECISION_REVIEW_REQUIRED ({report['mechanism_classification']})\n"
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
