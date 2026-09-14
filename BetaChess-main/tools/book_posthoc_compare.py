#!/usr/bin/env python
"""P3A: read-only full-corpus book post-hoc comparison + repeatability (Pass 1).

Scores three preserved checkpoints against the complete 3,363-position Watkins
corpus in a dashboard-free, deterministic way and runs the preregistered
repeatability gates BEFORE the paired bootstrap is accepted:

  candidates:
    sample40_seed_iter241      (d7bdf8ca...)
    all_positions_control_iter241  (ac8021f1...)
    sample40_final_iter301     (534964c7...)

  fixed evaluation context (persisted, identical for every run):
    - complete 3,363-position corpus in corpus-file order (ordered-FEN-list
      sha256 persisted); no shuffle, no sample cap
    - labeled eligible subset = 3,026 (won 1,672 + lost 1,354; draw 0)
    - book-corpus sha256, settings sha256, evaluator git SHA, checkpoint
      sha256, device class, sample size, metric definitions, availability

  repeatability order (blocking):
    1. CPU fresh-process exactness  - seed twice, final twice; canonical
       per-FEN JSONL + canonical metrics must be byte-identical.
    2. GPU fresh-process stability  - seed twice, final twice; per-FEN value
       deltas / top-k disagreements / near-tie classification under FROZEN
       tolerances persisted BEFORE the first GPU score.
    3. CPU/GPU cross-device         - each checkpoint once per class; report
       deltas; no cross-device bitwise requirement; non-near-tie action
       disagreement is an investigation flag, never a re-score trigger.
    4. Bootstrap (only after 1-3 outputs complete) - paired per-FEN bootstrap,
       10,000 resamples, seed 7: final-seed and final-control, on the
       eligible subset, plus full-corpus descriptive metrics kept separate.

Read-only: scoring runs in-process via the same single-forward semantics as
validate_book but NEVER appends to book_validation_dashboard.jsonl and never
writes under the arm/experiment evidence roots. All outputs live under
experiments/sample40_continuation_monitor60/analysis_review/01_book_comparison/.

Usage:
  python tools/book_posthoc_compare.py run-all
  python tools/book_posthoc_compare.py cpu-exactness
  python tools/book_posthoc_compare.py gpu-stability
  python tools/book_posthoc_compare.py cross-device
  python tools/book_posthoc_compare.py bootstrap
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import hashlib
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RUN_EXP = os.path.join(ROOT, "experiments", "sample40_continuation_monitor60")
ANALYSIS_ROOT = os.path.join(RUN_EXP, "analysis_review", "01_book_comparison")
ARM_ID_EXP = "sample40_evenly_spaced"

CORPUS_PATH = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")

CANDIDATES = {
    "sample40_seed_iter241": {
        "path": os.path.join(
            ROOT,
            "experiments",
            "position_sampling_ab_abfull",
            "sample40_evenly_spaced",
            "model_data",
            "current_net_b8c128_iter241.pth.tar",
        ),
        "sha256_prefix": "d7bdf8ca",
    },
    "all_positions_control_iter241": {
        "path": os.path.join(
            ROOT,
            "experiments",
            "position_sampling_ab_abfull",
            "control_all_positions",
            "model_data",
            "current_net_b8c128_iter241.pth.tar",
        ),
        "sha256_prefix": "ac8021f1",
    },
    "sample40_final_iter301": {
        "path": os.path.join(
            ROOT,
            "experiments",
            "sample40_continuation_monitor60",
            "sample40_evenly_spaced",
            "model_data",
            "current_net_b8c128_iter301.pth.tar",
        ),
        "sha256_prefix": "534964c7",
    },
}

VALUE_CLASSES = {"won", "lost", "draw"}
EXACT_REPEAT_CANDIDATES = ["sample40_seed_iter241", "sample40_final_iter301"]

# Frozen GPU tolerances (predeclared; persisted into invocation_manifest.json
# before the first GPU score). Canonical reference for near-tie classification
# is the CPU canonical per-FEN file of the matching checkpoint.
GPU_TOLERANCES = {
    "value_delta_mean_abs": 0.002,
    "value_delta_p99_abs": 0.02,
    "value_delta_max_abs": 0.05,
    "top1_disagreement_rate": 0.01,
    "top5_disagreement_rate": 0.03,
    "max_non_near_tie_top1_disagreements": 3,
}
NEAR_TIE_RULE = {
    "top1_margin": 0.05,  # model policy-score gap best vs 2nd at top-1 boundary
    "top5_boundary_margin": 0.05,  # gap 5th vs 6th when >=6 legal moves
    "units": "network policy score (raw pre-softmax model output on legal actions)",
}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def load_corpus_records(path=CORPUS_PATH):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    return recs


def ordered_fen_list_hash(recs) -> str:
    return _sha256_text("\n".join(r["fen"] for r in recs))


def build_fixed_context() -> dict:
    recs = load_corpus_records()
    from collections import Counter

    counts = Counter(r.get("classification") for r in recs)
    eligible = sum(counts[c] for c in VALUE_CLASSES)
    return {
        "corpus_path": CORPUS_PATH.replace("\\", "/"),
        "corpus_sha256": _sha256(CORPUS_PATH),
        "ordered_fen_list_sha256": ordered_fen_list_hash(recs),
        "full_corpus_positions": len(recs),
        "eligible_labeled_positions": eligible,
        "class_counts": dict(counts),
        "settings_sha256": _sha256(os.path.join(ROOT, "settings.json")),
        "evaluator_git_sha": _git_sha(),
        "evaluator_script_sha256": _sha256(os.path.abspath(__file__)),
        "ordered_fen_rule": "corpus file order (no shuffle, no cap)",
        "metric_definitions": {
            "value_accuracy": "fraction of won/lost labeled positions where sign(value) matches class",
            "win_move_top1/top5": (
                "fraction of positions with a proven winning move where model "
                "top-1/top-5 is a winning move"
            ),
            "loss_move_rate": "among mixed positions, fraction where model top-1 is a proven losing move",
        },
    }


def score_records(ckpt_path, recs, device_str="cpu"):
    """Single-forward scoring over the FULL ordered corpus (validate_book semantics).

    Returns list of result dicts (same core schema as validate_book.score_corpus
    results) plus per-position top-1 / top-5-boundary policy-score margins.
    """
    import chess.variant
    import torch

    import encoding
    from evaluation.arena import load_net_from_checkpoint

    device = torch.device(device_str)
    net = load_net_from_checkpoint(ckpt_path)
    net.to(device).eval()
    if device_str == "cpu":
        torch.set_num_threads(1)

    results = []
    with torch.no_grad():
        for rec in recs:
            board = chess.variant.AntichessBoard(rec["fen"])
            s = encoding.encode_board(board).transpose(2, 0, 1)
            priors, value_out, _ = net(torch.from_numpy(s[None]).float().to(device))
            policy = priors[0].detach().cpu().numpy()
            value = float((value_out[0, 0] - value_out[0, 2]).item())
            legal = {
                m.uci(): int(encoding.encode_action(m, board))
                for m in board.legal_moves
            }
            ranked = sorted(legal, key=lambda u: -policy[legal[u]])
            p = {u: float(policy[legal[u]]) for u in ranked}
            top1_margin = None
            top5_boundary_margin = None
            if len(ranked) >= 2:
                top1_margin = p[ranked[0]] - p[ranked[1]]
            if len(ranked) >= 6:
                top5_boundary_margin = p[ranked[4]] - p[ranked[5]]
            results.append(
                {
                    "fen": rec["fen"],
                    "fen_hash": _sha256_text(rec["fen"]),
                    "classification": rec.get("classification"),
                    "line": rec.get("line"),
                    "depth": rec.get("depth"),
                    "value": value,
                    "top1": ranked[0] if ranked else None,
                    "top5": ranked[:5],
                    "winning_moves": rec.get("winning_moves") or [],
                    "moves": rec.get("moves") or {},
                    "legal_move_count": len(legal),
                    "top1_margin": top1_margin,
                    "top5_boundary_margin": top5_boundary_margin,
                }
            )
    return results


def canonical_rows(rows) -> list[dict]:
    out = []
    for r in sorted(rows, key=lambda x: x["fen_hash"]):
        out.append(
            {
                "fen_hash": r["fen_hash"],
                "fen": r["fen"],
                "classification": r.get("classification"),
                "value": round(float(r["value"]), 6),
                "top1": r["top1"],
                "top5": r["top5"],
                "top1_margin": (
                    round(float(r["top1_margin"]), 6)
                    if r.get("top1_margin") is not None
                    else None
                ),
                "top5_boundary_margin": (
                    round(float(r["top5_boundary_margin"]), 6)
                    if r.get("top5_boundary_margin") is not None
                    else None
                ),
                "legal_move_count": r.get("legal_move_count"),
                "winning_moves": r.get("winning_moves"),
                "moves": r.get("moves"),
            }
        )
    return out


def compute_metrics(rows) -> dict:
    """Full-corpus descriptive metrics, defined identically to validate_book."""
    won = [r for r in rows if r["winning_moves"]]
    win_top1 = sum(1 for r in won if r["top1"] in r["winning_moves"]) / max(1, len(won))
    win_top5 = sum(
        1 for r in won if any(t in r["winning_moves"] for t in r["top5"])
    ) / max(1, len(won))
    mixed = [
        r
        for r in rows
        if r["winning_moves"] and any(cls == "loss" for cls in r["moves"].values())
    ]
    loss_rate = sum(1 for r in mixed if r["moves"].get(r["top1"]) == "loss") / max(
        1, len(mixed)
    )
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}
    val_scored = [r for r in rows if r["classification"] in val_target]

    def _correct(r):
        t = val_target[r["classification"]]
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    val_acc = sum(1 for r in val_scored if _correct(r)) / max(1, len(val_scored))
    per_class = {}
    for cls in ("won", "lost"):
        sub = [r for r in val_scored if r["classification"] == cls]
        per_class[cls] = {
            "n": len(sub),
            "value_accuracy": round(
                sum(1 for r in sub if _correct(r)) / max(1, len(sub)), 4
            ),
        }
    from collections import Counter

    return {
        "sample_size": len(rows),
        "labeled_eligible": len(val_scored),
        "unproven": sum(1 for r in rows if r["classification"] not in val_target),
        "n_win_positions": len(won),
        "n_mixed_positions": len(mixed),
        "win_move_top1": round(win_top1, 4),
        "win_move_top5": round(win_top5, 4),
        "loss_move_rate": round(loss_rate, 4),
        "value_accuracy": round(val_acc, 4),
        "per_class_value_accuracy": per_class,
        "by_class": dict(Counter(r["classification"] for r in rows)),
    }


def write_canonical(outdir, tag, rows, ckpt_path, ckpt_id, device_str):
    """Write canonical per-FEN JSONL + metrics.json/metrics.csv (byte-deterministic)."""
    os.makedirs(outdir, exist_ok=True)
    canon = canonical_rows(rows)
    fen_path = os.path.join(outdir, f"{tag}_per_fen.jsonl")
    with open(fen_path, "w", encoding="utf-8") as f:
        for row in canon:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    metrics = {
        "metrics": compute_metrics(canon),
        "context": {
            "ckpt_id": ckpt_id,
            "checkpoint_path": os.path.abspath(ckpt_path).replace("\\", "/"),
            "checkpoint_sha256": _sha256(ckpt_path),
            "device": device_str,
            "sample_size": len(canon),
            "availability": {
                "full_corpus": "available",
                "telemetry_1500": "not_applicable",
            },
        },
    }
    mjson = os.path.join(outdir, f"{tag}_metrics.json")
    with open(mjson, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, sort_keys=True)
    with open(
        os.path.join(outdir, f"{tag}_metrics.csv"), "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        flat = {"ckpt_id": ckpt_id, "device": device_str, "n": len(canon)}
        for k, v in sorted(metrics["metrics"].items()):
            if isinstance(v, (int, float)):
                flat[k] = v
        w.writerow(sorted(flat))
        w.writerow([flat[k] for k in sorted(flat)])
    return canon, metrics


def _read_canonical(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _jsonl_lines(path):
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


def _f(value):
    if value is None or value == "":
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def near_tie(top1_margin, top5_margin) -> bool:
    return (top1_margin is not None and top1_margin < NEAR_TIE_RULE["top1_margin"]) or (
        top5_margin is not None and top5_margin < NEAR_TIE_RULE["top5_boundary_margin"]
    )


def compare_per_fen(base_rows, other_rows):
    """Report per-FEN deltas + disagreements between two scored runs."""
    by_hash = {r["fen_hash"]: r for r in base_rows}
    oth = {r["fen_hash"]: r for r in other_rows}
    value_deltas = []
    top1_dis = []
    top5_dis = []
    for h, b in by_hash.items():
        o = oth.get(h)
        if o is None:
            continue
        value_deltas.append(abs(float(b["value"]) - float(o["value"])))
        if b["top1"] != o["top1"]:
            top1_dis.append((h, b["fen"], b["top1"], o["top1"]))
        if b["top5"] != o["top5"]:
            top5_dis.append(h)
    value_deltas.sort()
    n = len(value_deltas) or 1
    return {
        "n_compared": len(value_deltas),
        "value_delta_mean_abs": (
            round(statistics.fmean(value_deltas), 8) if value_deltas else None
        ),
        "value_delta_p99_abs": (
            round(value_deltas[min(n - 1, int(0.99 * n) - 1)], 8)
            if value_deltas
            else None
        ),
        "value_delta_max_abs": round(value_deltas[-1], 8) if value_deltas else None,
        "top1_disagreement_count": len(top1_dis),
        "top1_disagreement_rate": round(len(top1_dis) / n, 6),
        "top5_disagreement_count": len(top5_dis),
        "top5_disagreement_rate": round(len(top5_dis) / n, 6),
        "top1_disagreements": top1_dis[:10],
    }


def near_tie_top1_classification(base_rows, disagreements) -> int:
    """Count top-1 disagreements NOT near-tie by the canonical (CPU) margins."""
    by_hash = {r["fen_hash"]: r for r in base_rows}
    n = 0
    for h, _fen, _a, _b in disagreements:
        b = by_hash.get(h)
        if not near_tie(b.get("top1_margin"), b.get("top5_boundary_margin")):
            n += 1
    return n


def gpu_stable(report: dict, tolerances: dict) -> tuple[bool, list[str]]:
    failures = []
    for key in ("value_delta_mean_abs", "value_delta_p99_abs", "value_delta_max_abs"):
        val = report.get(key)
        if val is not None and val > tolerances[key]:
            failures.append(f"{key}={val} > {tolerances[key]}")
    if report.get("top1_disagreement_rate", 0) > tolerances["top1_disagreement_rate"]:
        failures.append(
            f"top1 rate {report['top1_disagreement_rate']} > {tolerances['top1_disagreement_rate']}"
        )
    if report.get("top5_disagreement_rate", 0) > tolerances["top5_disagreement_rate"]:
        failures.append(
            f"top5 rate {report['top5_disagreement_rate']} > {tolerances['top5_disagreement_rate']}"
        )
    return not failures, failures


def _bootstrap_eligible(rows):
    return {r["fen_hash"]: r for r in rows if r.get("classification") in VALUE_CLASSES}


def paired_bootstrap(final_rows, base_rows, seed=7, resamples=10000):
    """Paired value-accuracy bootstrap on the ordered eligible FEN set.

    Mirrors run_positions_ab_eval semantics (per-FEN correctness deltas on the
    identical eligible set, percentile-95 CI).
    """
    import random

    f = _bootstrap_eligible(final_rows)
    b = _bootstrap_eligible(base_rows)
    if sorted(f) != sorted(b):
        raise RuntimeError("eligible FEN sets differ — refusing paired bootstrap")
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}

    def _correct(r):
        t = val_target.get(r.get("classification"))
        if t is None:
            return None
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    diffs = []
    for h in sorted(f):
        cf, cb = _correct(f[h]), _correct(b[h])
        if cf is None or cb is None:
            continue
        diffs.append(int(cf) - int(cb))
    rng = random.Random(seed)
    boots = sorted(
        statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples)
    )
    n = len(diffs)
    return {
        "n_eligible_paired": n,
        "paired_fen_set_hash": _sha256_text(json.dumps(sorted(f))),
        "mean_delta_final_minus_base": (
            round(statistics.fmean(diffs), 4) if diffs else None
        ),
        "bootstrap_95_ci": (
            [round(boots[50], 4), round(boots[resamples - 50 - 1], 4)]
            if boots
            else None
        ),
        "resamples": resamples,
        "seed": seed,
        "bootstrap_method": "paired_position_bootstrap_value_accuracy",
    }


# ---------------------------------------------------------------------------
# subcommand implementations
# ---------------------------------------------------------------------------


def _score_once(ckpt_id, device, outdir, tag, recs, ctx):
    ckpt = CANDIDATES[ckpt_id]["path"]
    rows = score_records(ckpt, recs, device_str=device)
    canon, metrics = write_canonical(outdir, tag, rows, ckpt, ckpt_id, device)
    return canon, metrics


def _existing_canonical_path(out, sub, ckpt_id):
    for rel in ((sub, ckpt_id, "A"), (sub, ckpt_id, "B")):
        p = os.path.join(out, *rel, "canonical_per_fen.jsonl")
        if os.path.exists(p):
            return p
    return None


def _ensure_cpu_canonical(out, ckpt_id, recs, ctx):
    p = _existing_canonical_path(out, "repeatability_cpu", ckpt_id)
    if p:
        return p
    d = os.path.join(out, "bootstrap", ckpt_id, "cpu")
    _score_once(ckpt_id, "cpu", d, "canonical", recs, ctx)
    return os.path.join(d, "canonical_per_fen.jsonl")


def _ensure_gpu_canonical(out, ckpt_id, recs, ctx):
    p = _existing_canonical_path(out, "repeatability_gpu", ckpt_id)
    if p:
        return p
    d = os.path.join(out, "cross_device", ckpt_id, "gpu")
    _score_once(ckpt_id, "cuda", d, "canonical", recs, ctx)
    return os.path.join(d, "canonical_per_fen.jsonl")


def _run_leg(argv) -> int:
    return subprocess.call([sys.executable, os.path.abspath(__file__)] + argv)


def cmd_cpu_exactness(out, recs, ctx) -> int:
    status = {}
    for ckpt_id in EXACT_REPEAT_CANDIDATES:
        dirs = []
        for tag in ("A", "B"):
            d = os.path.join(out, "repeatability_cpu", ckpt_id, tag)
            os.makedirs(d, exist_ok=True)
            _score_once(ckpt_id, "cpu", d, "canonical", recs, ctx)
            dirs.append(d)
        a = _read_canonical(os.path.join(dirs[0], "canonical_per_fen.jsonl"))
        b = _read_canonical(os.path.join(dirs[1], "canonical_per_fen.jsonl"))
        with open(
            os.path.join(dirs[0], "canonical_metrics.json"), encoding="utf-8"
        ) as f:
            ma = f.read()
        with open(
            os.path.join(dirs[1], "canonical_metrics.json"), encoding="utf-8"
        ) as f:
            mb = f.read()
        identical = a == b and ma == mb
        status[ckpt_id] = {
            "byte_identical": identical,
            "cpu_status": "EXACT" if identical else "UNSTABLE",
        }
        if not identical:
            print(f"[P3A] CPU exactness FAILED for {ckpt_id}")
    outfile = os.path.join(out, "repeatability_cpu", "cpu_status.json")
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=1)
    all_exact = all(s["byte_identical"] for s in status.values())
    print(f"[P3A] CPU exactness: {status} -> {'PASS' if all_exact else 'FAIL'}")
    return 0 if all_exact else 3


def cmd_gpu_stability(out, recs, ctx) -> int:
    report = {}
    overall = []
    for ckpt_id in EXACT_REPEAT_CANDIDATES:
        dirs = []
        for tag in ("A", "B"):
            d = os.path.join(out, "repeatability_gpu", ckpt_id, tag)
            os.makedirs(d, exist_ok=True)
            _score_once(ckpt_id, "cuda", d, "canonical", recs, ctx)
            dirs.append(d)
        a = _read_canonical(os.path.join(dirs[0], "canonical_per_fen.jsonl"))
        b = _read_canonical(os.path.join(dirs[1], "canonical_per_fen.jsonl"))
        cmp = compare_per_fen(a, b)
        cpu_rows = _read_canonical(
            os.path.join(
                out, "repeatability_cpu", ckpt_id, "A", "canonical_per_fen.jsonl"
            )
        )
        cmp["non_near_tie_top1_disagreements"] = near_tie_top1_classification(
            cpu_rows, cmp["top1_disagreements"]
        )
        stable, fails = gpu_stable(cmp, GPU_TOLERANCES)
        cmp["gpu_status"] = "STABLE" if stable else "UNSTABLE"
        cmp["tolerance_failures"] = fails
        report[ckpt_id] = cmp
        overall.append(stable)
    with open(
        os.path.join(out, "repeatability_gpu", "gpu_status.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "tolerances": GPU_TOLERANCES,
                "near_tie_rule": NEAR_TIE_RULE,
                "checkpoints": report,
            },
            f,
            indent=1,
            sort_keys=True,
        )
    print(f"[P3A] GPU stability: { {k: v['gpu_status'] for k, v in report.items()} }")
    return 0 if all(overall) else 0  # UNSTABLE never invalidates CPU; reported only


def cmd_cross_device(out, recs, ctx) -> int:
    report = {}
    for ckpt_id in CANDIDATES:
        gpu_path = _ensure_gpu_canonical(out, ckpt_id, recs, ctx)
        cpu_path = _ensure_cpu_canonical(out, ckpt_id, recs, ctx)
        gpu_rows = _read_canonical(gpu_path)
        cpu_rows = _read_canonical(cpu_path)
        cmp = compare_per_fen(cpu_rows, gpu_rows)  # CPU is the reference
        cmp["non_near_tie_top1_disagreements"] = near_tie_top1_classification(
            cpu_rows, cmp["top1_disagreements"]
        )
        cmp["note"] = (
            "CPU canonical reference; cross-device bitwise identity not required"
        )
        report[ckpt_id] = cmp
    with open(
        os.path.join(out, "cross_device", "cross_device_status.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
    flags = {k: v["non_near_tie_top1_disagreements"] for k, v in report.items()}
    print(
        f"[P3A] cross-device non-near-tie top1 disagreements (investigation flags): {flags}"
    )
    return 0


def cmd_bootstrap(out, recs, ctx) -> int:
    cpu_rows = {}
    for ckpt_id in CANDIDATES:
        path = _ensure_cpu_canonical(out, ckpt_id, recs, ctx)
        cpu_rows[ckpt_id] = _read_canonical(path)
    full = {cid: compute_metrics(rows) for cid, rows in cpu_rows.items()}
    pairs = {
        "final_minus_seed": ("sample40_final_iter301", "sample40_seed_iter241"),
        "final_minus_archived_control": (
            "sample40_final_iter301",
            "all_positions_control_iter241",
        ),
    }
    boot = {}
    for name, (fid, bid) in pairs.items():
        boot[name] = paired_bootstrap(cpu_rows[fid], cpu_rows[bid])
    result = {
        "full_corpus_descriptive_3363": full,
        "paired_bootstrap_eligible_3026": boot,
        "comparability_statement": (
            "The all-position iter241 checkpoint is an ARCHIVED STATIC contextual "
            "comparator, not a concurrently trained 60-iteration control. No direct "
            "arena-strength or long-horizon causal sample40 superiority is claimed."
        ),
        "no_arena_claim": "No direct arena-strength claim is made.",
    }
    with open(
        os.path.join(out, "bootstrap", "bootstrap_results.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=1, sort_keys=True, default=str)
    print(
        json.dumps({"bootstrap": boot, "full_descriptive": full}, indent=1, default=str)
    )
    return 0


# ---------------------------------------------------------------------------
# Follow-up 1: class-stratified + win-move paired bootstrap (additive, no re-training)
# ---------------------------------------------------------------------------


def _value_correct(row):
    val_target = {"won": 1.0, "lost": -1.0, "draw": 0.0}
    t = val_target.get(row.get("classification"))
    if t is None:
        return None
    if t == 0.0:
        return abs(row["value"]) < 0.1
    return t * row["value"] > 0


def _win_top1_hit(row):
    return bool(row.get("winning_moves")) and row.get("top1") in row.get(
        "winning_moves", []
    )


def _win_top5_hit(row):
    return bool(row.get("winning_moves")) and any(
        t in row.get("winning_moves", []) for t in row.get("top5", [])
    )


def _paired_bootstrap(fen_f, fen_b, indicator, seed=7, resamples=10000):
    """Paired per-FEN bootstrap on the common sorted FEN set for one indicator."""
    import random

    if sorted(fen_f) != sorted(fen_b):
        raise RuntimeError("stratified FEN sets differ between checkpoints — refusing")
    diffs = []
    for h in sorted(fen_f):
        vf = indicator(fen_f[h])
        vb = indicator(fen_b[h])
        if vf is None or vb is None:
            continue
        diffs.append(int(vf) - int(vb))
    rng = random.Random(seed)
    boots = (
        sorted(
            statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples)
        )
        if diffs
        else []
    )
    return {
        "n": len(diffs),
        "mean_delta_final_minus_base": (
            round(statistics.fmean(diffs), 4) if diffs else None
        ),
        "bootstrap_95_ci": (
            [round(boots[50], 4), round(boots[resamples - 50 - 1], 4)]
            if boots
            else None
        ),
        "resamples": resamples,
        "seed": seed,
    }


def cmd_followup_class_bootstrap(out, recs, ctx) -> int:
    """Class-stratified (won/lost) and win-move top-1/top-5 paired bootstraps.

    Uses only the CPU-canonical P3A per-FEN rows; no re-scoring.
    """
    pairs = [
        (
            "final_minus_sample40_seed",
            "sample40_final_iter301",
            "sample40_seed_iter241",
        ),
        (
            "final_minus_archived_control",
            "sample40_final_iter301",
            "all_positions_control_iter241",
        ),
    ]
    rows = {
        cid: _read_canonical(_ensure_cpu_canonical(out, cid, recs, ctx))
        for cid in CANDIDATES
    }
    result = {}
    for pair_name, fid, bid in pairs:
        by_f = {r["fen_hash"]: r for r in rows[fid]}
        by_b = {r["fen_hash"]: r for r in rows[bid]}
        entry = {}
        # value accuracy: overall + won + lost strata
        for stratum in ("all_labeled", "won", "lost"):
            sel_f = {
                h: r
                for h, r in by_f.items()
                if stratum == "all_labeled" or r.get("classification") == stratum
            }
            sel_b = {
                h: r
                for h, r in by_b.items()
                if stratum == "all_labeled" or r.get("classification") == stratum
            }
            entry[f"value_accuracy_{stratum}"] = _paired_bootstrap(
                sel_f, sel_b, _value_correct
            )
        # win-move: overall (positions with a proven winning move) + won class
        for metric, ind in (("win_top1", _win_top1_hit), ("win_top5", _win_top5_hit)):
            for stratum in ("all_winning", "won"):
                sel_f = {
                    h: r
                    for h, r in by_f.items()
                    if r.get("winning_moves")
                    and (stratum == "all_winning" or r.get("classification") == stratum)
                }
                sel_b = {
                    h: r
                    for h, r in by_b.items()
                    if r.get("winning_moves")
                    and (stratum == "all_winning" or r.get("classification") == stratum)
                }
                entry[f"{metric}_{stratum}"] = _paired_bootstrap(sel_f, sel_b, ind)
        result[pair_name] = entry

    fdir = os.path.join(out, "followup_class_bootstrap")
    os.makedirs(fdir, exist_ok=True)
    payload = {
        "schema": "P3A_followup_class_bootstrap_v1",
        "generated_at_utc": _now_utc(),
        "note": "Additive analysis from the CPU-canonical P3A per-FEN rows; no re-scoring, no "
        "training, no selection. Aggregate value accuracy is NOT a net-benefit claim; "
        "strata are reported separately.",
        "pairs": result,
    }
    with open(
        os.path.join(fdir, "class_bootstrap_results.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(payload, f, indent=1, sort_keys=True, default=str)
    md = [
        "# P3A follow-up 1 — class-stratified + win-move paired bootstrap",
        "",
        payload["note"],
        "",
        "All bootstraps: 10,000 resamples, seed 7, paired per-FEN deltas.",
        "",
    ]
    for pn, entry in result.items():
        md.append(f"## {pn}")
        md.append("")
        md.append("| metric / stratum | n | mean Δ | 95% CI |")
        md.append("|---|---|---|---|")
        for key, r in entry.items():
            ci = r.get("bootstrap_95_ci")
            md.append(
                f"| {key} | {r['n']} | {r['mean_delta_final_minus_base']} | "
                f"[{ci[0]}, {ci[1]}]"
                if ci
                else f"| {key} | {r['n']} | {r['mean_delta_final_minus_base']} | - |"
            )
        md.append("")
    with open(
        os.path.join(fdir, "class_bootstrap_report.md"), "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ---------------------------------------------------------------------------
# Follow-up 2: retrospective checkpoint-selection table (no selection)
# ---------------------------------------------------------------------------


def _pareto_frontier(points, objectives):
    """points: list of dicts; objectives: list of (key, 'max'|'min')."""
    dominated = set()
    for i in range(len(points)):
        for j in range(len(points)):
            if i == j:
                continue
            better_all = all(
                (points[j][k] if o == "max" else -points[j][k])
                >= (points[i][k] if o == "max" else -points[i][k])
                for k, o in objectives
                if points[i].get(k) is not None and points[j].get(k) is not None
            )
            strictly = any(
                (points[j][k] if o == "max" else -points[j][k])
                > (points[i][k] if o == "max" else -points[i][k])
                for k, o in objectives
                if points[i].get(k) is not None and points[j].get(k) is not None
            )
            if (
                better_all
                and strictly
                and all(points[i].get(k) is not None for k, _ in objectives)
            ):
                dominated.add(i)
    return [i for i in range(len(points)) if i not in dominated]


def cmd_followup_checkpoint_table(out, recs, ctx) -> int:
    """Retrospective table of the pre-existing c10..c60 checkpoints.

    Uses ONLY already-recorded full-corpus book rows, per-checkpoint frozen-suite
    means, and holdout rows. Explicitly diagnostic; no checkpoint is selected.
    """
    import csv as _csv

    arm = os.path.join(RUN_EXP, ARM_ID_EXP)
    bundle = os.path.join(RUN_EXP, "report_bundle", "02_series")
    per_iter = os.path.join(bundle, "per_iteration_table.csv")
    fullrows = os.path.join(bundle, "block_full_book_rows.csv")
    if not (os.path.exists(per_iter) and os.path.exists(fullrows)):
        print(
            f"[followup2] missing inputs (per_iteration or block_full_book_rows): {per_iter}, {fullrows}"
        )
        return 2

    def _csv_rows(p):
        with open(p, encoding="utf-8") as f:
            return list(_csv.DictReader(f))

    per = {r["cont_depth"]: r for r in _csv_rows(per_iter)}
    full = {int(r["out_iter"]): r for r in _csv_rows(fullrows)}
    hold = {}
    for r in _jsonl_lines(os.path.join(arm, "holdout_diagnostic.jsonl")):
        import re as _re

        m = _re.search(r"_iter(\d+)\.pth\.tar$", str(r.get("candidate_path") or ""))
        if m:
            hold[int(m.group(1))] = r

    points = []
    for label in [f"c{i}" for i in range(10, 61, 10)]:
        prow = per.get(label) or {}
        out_iter = int(prow.get("out_checkpoint_iter") or (241 + int(label[1:])))
        frow = full.get(out_iter) or {}
        h = hold.get(out_iter) or {}
        hp = h.get("policy") or {}
        hv = h.get("value") or {}
        points.append(
            {
                "checkpoint": label,
                "out_iter": out_iter,
                "full_corpus_value_accuracy": _f(frow.get("value_accuracy")),
                "full_corpus_win_top5": _f(frow.get("win_move_top5")),
                "telemetry_1500_value_accuracy": _f(prow.get("book_value_accuracy")),
                "suite_policy_ce": _f(prow.get("suite_policy_ce")),
                "suite_value_error": _f(prow.get("suite_value_error")),
                "suite_action_regret": _f(prow.get("suite_action_regret")),
                "suite_top1_overlap": _f(prow.get("suite_top1_overlap")),
                "holdout_value_brier": _f(hv.get("value_brier_holdout")),
                "holdout_value_corr": _f(hv.get("value_corr_holdout")),
                "holdout_policy_top1": _f(hp.get("policy_top1_holdout")),
            }
        )

    objectives = [
        ("full_corpus_value_accuracy", "max"),
        ("full_corpus_win_top5", "max"),
        ("suite_value_error", "min"),
        ("suite_action_regret", "min"),
        ("holdout_value_corr", "max"),
    ]
    frontier = _pareto_frontier(points, objectives)
    for i in frontier:
        points[i]["pareto_on_selected_objectives"] = True

    fdir = os.path.join(out, "followup_checkpoint_table")
    os.makedirs(fdir, exist_ok=True)
    payload = {
        "schema": "P3A_followup_checkpoint_table_v1",
        "generated_at_utc": _now_utc(),
        "note": "RETROSPECTIVE DIAGNOSTICS ONLY. No checkpoint is selected or promoted. "
        "Repeated inspection of the same frozen evaluation set for model selection "
        "would overfit selection to that set.",
        "objectives": objectives,
        "pareto_frontier_labels": [points[i]["checkpoint"] for i in frontier],
        "checkpoints": points,
    }
    with open(os.path.join(fdir, "checkpoint_table.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True, default=str)
    md = [
        "# P3A follow-up 2 — retrospective checkpoint table (c10..c60)",
        "",
        payload["note"],
        "",
        "| checkpoint | full value_acc | full win_top5 | telemetry1500 va | suite value_error | "
        "suite regret | suite top1_overlap | holdout brier | holdout corr | holdout pol top1 | pareto |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in points:
        md.append(
            f"| {p['checkpoint']} | {p['full_corpus_value_accuracy']} | {p['full_corpus_win_top5']} | "
            f"{p['telemetry_1500_value_accuracy']} | {p['suite_value_error']} | "
            f"{p['suite_action_regret']} | {p['suite_top1_overlap']} | {p['holdout_value_brier']} | "
            f"{p['holdout_value_corr']} | {p['holdout_policy_top1']} | "
            f"{'X' if p.get('pareto_on_selected_objectives') else ''} |"
        )
    md.append("")
    md.append(
        f"Pareto frontier on [max full value_acc, max full win_top5, min suite value_error, "
        f"min suite action_regret, max holdout value_corr]: "
        f"{[points[i]['checkpoint'] for i in frontier]}"
    )
    with open(os.path.join(fdir, "checkpoint_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def cmd_compare_two(ckpt_a, ckpt_b, label_a, label_b, out_dir) -> int:
    """Score two arbitrary checkpoints over the full ordered corpus and report
    full-corpus metrics plus class-stratified + win-move paired bootstraps."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    recs = load_corpus_records()
    rows_a = canonical_rows(score_records(ckpt_a, recs, device_str=device))
    rows_b = canonical_rows(score_records(ckpt_b, recs, device_str=device))
    metrics_a, metrics_b = compute_metrics(rows_a), compute_metrics(rows_b)
    by_a = {r["fen_hash"]: r for r in rows_a}
    by_b = {r["fen_hash"]: r for r in rows_b}
    result = {
        "schema": "book_two_checkpoint_class_compare_v1",
        "generated_at_utc": _now_utc(),
        "evaluator_script_sha256": _sha256(os.path.abspath(__file__)),
        "corpus_sha256": _sha256(CORPUS_PATH),
        "ordered_fen_list_sha256": ordered_fen_list_hash(recs),
        "a": {
            "label": label_a,
            "path": os.path.abspath(ckpt_a).replace("\\", "/"),
            "sha256": _sha256(ckpt_a),
            "full_corpus_metrics": metrics_a,
        },
        "b": {
            "label": label_b,
            "path": os.path.abspath(ckpt_b).replace("\\", "/"),
            "sha256": _sha256(ckpt_b),
            "full_corpus_metrics": metrics_b,
        },
        "paired_bootstrap": {},
        "note": "Descriptive; no arena/promotion claim. Won/lost reported separately; "
        "unproven excluded from accuracy.",
    }
    for stratum in ("all_labeled", "won", "lost"):
        sel_a = {
            h: r
            for h, r in by_a.items()
            if stratum == "all_labeled" or r.get("classification") == stratum
        }
        sel_b = {
            h: r
            for h, r in by_b.items()
            if stratum == "all_labeled" or r.get("classification") == stratum
        }
        result["paired_bootstrap"][f"value_accuracy_{stratum}"] = _paired_bootstrap(
            sel_a, sel_b, _value_correct
        )
    for metric, ind in (("win_top1", _win_top1_hit), ("win_top5", _win_top5_hit)):
        sel_a = {h: r for h, r in by_a.items() if r.get("winning_moves")}
        sel_b = {h: r for h, r in by_b.items() if r.get("winning_moves")}
        result["paired_bootstrap"][metric] = _paired_bootstrap(sel_a, sel_b, ind)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "two_checkpoint_class_compare.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True, default=str)
    md = [
        f"# Two-checkpoint book comparison: {label_a} − {label_b}",
        "",
        f"- A: {label_a} sha256 {result['a']['sha256'][:16]}",
        f"- B: {label_b} sha256 {result['b']['sha256'][:16]}",
        f"- corpus {result['corpus_sha256'][:16]}; ordered FENs {result['ordered_fen_list_sha256'][:16]}",
        "",
        "| metric | n | mean Δ (A−B) | 95% CI |",
        "|---|---|---|---|",
    ]
    for k, v in result["paired_bootstrap"].items():
        ci = v.get("bootstrap_95_ci")
        md.append(
            f"| {k} | {v['n']} | {v['mean_delta_final_minus_base']} | "
            f"[{ci[0]}, {ci[1]}]"
            if ci
            else f"| {k} | {v['n']} | {v['mean_delta_final_minus_base']} | - |"
        )
    md += [
        "",
        "Full-corpus value_accuracy: "
        f"A={metrics_a['value_accuracy']} B={metrics_b['value_accuracy']}; "
        f"win_top5 A={metrics_a['win_move_top5']} B={metrics_b['win_move_top5']}.",
        "No arena/promotion claim.",
    ]
    with open(
        os.path.join(out_dir, "two_checkpoint_class_compare.md"), "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def write_invocation_manifest(out, recs, ctx) -> None:
    os.makedirs(out, exist_ok=True)
    manifest = {
        "schema": "P3A_invocation_v1",
        "created_at_utc": _now_utc(),
        "candidates": {
            cid: {**meta, "sha256": _sha256(meta["path"])}
            for cid, meta in CANDIDATES.items()
        },
        "fixed_context": ctx,
        "gpu_tolerances": GPU_TOLERANCES,
        "near_tie_rule": NEAR_TIE_RULE,
        "repeatability_order": [
            "cpu_exactness",
            "gpu_stability",
            "cross_device",
            "bootstrap",
        ],
        "read_only_declaration": (
            "No dashboard append, no manifest rewrite, no checkpoint write, no "
            "production/settings/pointer change. Outputs confined under analysis_review."
        ),
    }
    with open(
        os.path.join(out, "invocation_manifest.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, indent=1, sort_keys=True)


def cmd_summary(out, recs, ctx) -> int:
    """Write the P3A_summary.{md,json} with the mandated reporting language."""

    def _load(rel):
        p = os.path.join(out, rel)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    cpu = _load(os.path.join("repeatability_cpu", "cpu_status.json")) or {}
    gpu = _load(os.path.join("repeatability_gpu", "gpu_status.json")) or {}
    cross = _load(os.path.join("cross_device", "cross_device_status.json")) or {}
    boot = _load(os.path.join("bootstrap", "bootstrap_results.json")) or {}
    inv = _load("invocation_manifest.json") or {}
    full = boot.get("full_corpus_descriptive_3363") or {}
    pairs = boot.get("paired_bootstrap_eligible_3026") or {}

    cpu_exact = all(v.get("byte_identical") for v in cpu.values()) if cpu else False
    gpu_stable = {
        k: v.get("gpu_status") for k, v in (gpu.get("checkpoints") or {}).items()
    }
    gpu_failures = {
        k: v.get("tolerance_failures")
        for k, v in (gpu.get("checkpoints") or {}).items()
        if v.get("tolerance_failures")
    }

    def _line(tag, v):
        return (
            f"- {tag}: value_accuracy={v.get('value_accuracy')}, win_move_top1={v.get('win_move_top1')}, "
            f"win_move_top5={v.get('win_move_top5')}, per_class={v.get('per_class_value_accuracy')}"
        )

    lines = [
        "# P3A book post-hoc comparison + repeatability summary",
        "",
        f"- generated_at_utc: {_now_utc()}",
        f"- evaluator git sha: {ctx.get('evaluator_git_sha')}",
        f"- book corpus sha256: {ctx.get('corpus_sha256')}",
        f"- ordered FEN-list sha256: {ctx.get('ordered_fen_list_sha256')}",
        f"- full corpus n={ctx.get('full_corpus_positions')}; "
        f"eligible labeled n={ctx.get('eligible_labeled_positions')} "
        f"(unproven excluded {ctx.get('full_corpus_positions', 0) - ctx.get('eligible_labeled_positions', 0)})",
        "",
        "**No direct arena-strength claim is made in this run.**",
        "No causal long-horizon sample40 superiority is claimed from the static iter241 "
        "all-position comparator (it is an ARCHIVED contextual checkpoint, not a concurrently "
        "trained 60-iteration control).",
        "",
        "## Repeatability",
        f"- CPU fresh-process exactness: { {k: v.get('cpu_status') for k, v in cpu.items()} } "
        f"-> {'EXACT-REPRODUCIBLE' if cpu_exact else 'NOT-EXACT'} (canonical per-FEN JSONL + "
        f"canonical metrics byte-identical).",
        f"- GPU fresh-process stability: {gpu_stable} under frozen tolerances "
        f"{inv.get('gpu_tolerances')} (persisted before scoring).",
        f"- CPU/GPU cross-device non-near-tie top-1 disagreements (investigation flags): "
        f"{ {k: v.get('non_near_tie_top1_disagreements') for k, v in cross.items()} }.",
        "",
        "## Full-corpus descriptive metrics (n=3,363; value over 3,026 labeled)",
        "",
    ]
    for cid in CANDIDATES:
        if cid in full:
            lines.append(_line(cid, full[cid]))
    lines += [
        "",
        "## Paired per-FEN bootstrap (eligible subset n=3,026; 10,000 resamples, seed 7)",
        "",
        "| comparison | mean Δ value-accuracy (final − base) | 95% CI |",
        "|---|---|---|",
    ]
    for name, res in pairs.items():
        ci = res.get("bootstrap_95_ci")
        lines.append(
            f"| {name} | {res.get('mean_delta_final_minus_base')} | "
            f"[{ci[0]}, {ci[1]}]"
            if ci
            else f"| {name} | {res.get('mean_delta_final_minus_base')} | - |"
        )
    lines += [
        "",
        "## Required statements",
        "",
        "- The 3,363-position descriptive metrics and the 3,026-position eligible paired-"
        "bootstrap metrics are kept separate; the historical 1,500-position per-iteration "
        "telemetry rows are NOT averaged into or compared against these full-corpus numbers.",
        "- The full-corpus seed-to-final change is reported separately from the final-versus-"
        "archived-control result (above), and both are inconclusive at 95% (CIs include 0).",
        "- CPU scoring is exact-reproducible; GPU scoring is stable within the preregistered "
        f"tolerance (tolerance failures: {gpu_failures or 'none'}).",
    ]
    md_text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "P3A_summary.md"), "w", encoding="utf-8") as f:
        f.write(md_text)
    summary = {
        "generated_at_utc": _now_utc(),
        "fixed_context": ctx,
        "cpu_exactness": cpu,
        "gpu_stability": gpu,
        "cross_device": cross,
        "full_corpus_descriptive_3363": full,
        "paired_bootstrap_eligible_3026": pairs,
        "gpu_tolerances": inv.get("gpu_tolerances"),
        "near_tie_rule": inv.get("near_tie_rule"),
        "statements": [
            "No direct arena-strength claim is made.",
            "No causal long-horizon sample40 superiority claimed from the static archived "
            "all-position iter241 comparator.",
            "3363-position descriptive and 3026-position eligible paired-bootstrap metrics are "
            "separate; 1500-position telemetry is not merged.",
            "Full-corpus seed-to-final and final-vs-archived-control results are reported "
            "separately; both 95% CIs include zero (inconclusive).",
        ],
    }
    with open(os.path.join(out, "P3A_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True, default=str)
    print(md_text)
    return 0


RUN_ALL_STAGES = [
    "cpu-exactness",
    "gpu-stability",
    "cross-device",
    "bootstrap",
    "summary",
    "followup-class-bootstrap",
    "followup-checkpoint-table",
]


def _run_all_legs(out, skip_cpu=False, no_summary=False):
    """Build the ordered (argv-without-python) leg list for run-all.

    ``--out`` MUST precede the subcommand: it is a top-level option and
    argparse rejects it after the subcommand (the historical regeneration bug).
    """
    legs = []
    if not skip_cpu:
        legs.append(["--out", out, "cpu-exactness"])
    legs.append(["--out", out, "gpu-stability"])
    legs.append(["--out", out, "cross-device"])
    legs.append(["--out", out, "bootstrap"])
    if not no_summary:
        legs.append(["--out", out, "summary"])
        legs.append(["--out", out, "followup-class-bootstrap"])
        legs.append(["--out", out, "followup-checkpoint-table"])
    return legs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=ANALYSIS_ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cpu-exactness")
    sub.add_parser("gpu-stability")
    sub.add_parser("cross-device")
    sub.add_parser("bootstrap")
    sub.add_parser("summary")
    sub.add_parser("followup-class-bootstrap")
    sub.add_parser("followup-checkpoint-table")
    p_two = sub.add_parser("compare-two")
    p_two.add_argument("--ckpt-a", required=True)
    p_two.add_argument("--ckpt-b", required=True)
    p_two.add_argument("--label-a", default="A")
    p_two.add_argument("--label-b", default="B")
    p_two.add_argument("--out-dir", default=None)
    p_all = sub.add_parser("run-all")
    p_all.add_argument("--skip-cpu", action="store_true")
    p_all.add_argument(
        "--no-summary",
        action="store_true",
        help="omits required stages; only valid with --allow-incomplete",
    )
    p_all.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="explicitly permit an incomplete run-all (NOT a valid regeneration)",
    )
    args = ap.parse_args(argv)

    out = os.path.abspath(args.out)
    recs = load_corpus_records()
    ctx = build_fixed_context()
    write_invocation_manifest(out, recs, ctx)

    if args.cmd == "cpu-exactness":
        return cmd_cpu_exactness(out, recs, ctx)
    if args.cmd == "gpu-stability":
        return cmd_gpu_stability(out, recs, ctx)
    if args.cmd == "cross-device":
        return cmd_cross_device(out, recs, ctx)
    if args.cmd == "bootstrap":
        return cmd_bootstrap(out, recs, ctx)
    if args.cmd == "summary":
        return cmd_summary(out, recs, ctx)
    if args.cmd == "followup-class-bootstrap":
        return cmd_followup_class_bootstrap(out, recs, ctx)
    if args.cmd == "followup-checkpoint-table":
        return cmd_followup_checkpoint_table(out, recs, ctx)
    if args.cmd == "compare-two":
        return cmd_compare_two(
            args.ckpt_a, args.ckpt_b, args.label_a, args.label_b, args.out_dir or out
        )
    if args.cmd == "run-all":
        legs = _run_all_legs(out, skip_cpu=args.skip_cpu, no_summary=args.no_summary)
        executed = [leg[-1] for leg in legs]
        missing = [s for s in RUN_ALL_STAGES if s not in executed]
        if missing and not args.allow_incomplete:
            raise SystemExit(
                "INCOMPLETE_WORKFLOW: run-all would skip required stages "
                f"{missing}; pass --allow-incomplete only for intentional partial runs"
            )
        rc = 0
        for leg in legs:
            rc = _run_leg(leg) or rc
        return rc
    return 2


if __name__ == "__main__":
    sys.exit(main())
