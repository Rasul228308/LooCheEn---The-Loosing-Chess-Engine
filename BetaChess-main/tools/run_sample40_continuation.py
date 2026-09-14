#!/usr/bin/env python
"""Monitored 60-iteration sample40 continuation driver (single arm).

Approved plan + amendments (the run is fully automatic through c60):

  - Amendment 1: c10 is an AUTOMATIC integrity/reporting checkpoint only. The
    run continues automatically through c60 on a clean mechanical stage; there
    is NO human stop at c10.
  - Amendment 2: no stop on ordinary metric weakness / a mixed block / a
    temporary book decline / a single search-quality regression / absence of a
    clear gain. The 60-iteration horizon exists to learn whether the effect
    persists beyond the initial five iterations as self-play adapts.
  - Amendments 3/4: hard operational stops stay exactly as proposed (no-op
    checkpoint, broken lineage, missing required evidence rows, NaN/Inf,
    invalid sparse-policy mass, sampling mismatch, changed frozen inputs,
    source-quota failure, path-isolation failure, any production mutation).
    A single narrowly-defined strength-safety stop fires only for strong,
    persistent, cross-family deterioration computed against FROZEN thresholds
    that were derived from historical variation BEFORE the run.
  - Amendment 5: "strong deterioration" == present in two consecutive
    10-iteration blocks, in >= 2 independent external metric families, exceeding
    both the historical-variation threshold and the practical absolute
    threshold, and not explainable by a reporting/data-quality failure. It emits
    a durable SAFETY_REVIEW_REQUIRED report and never modifies production,
    pointers, baselines, or settings.
  - Amendment 6: if no pre-run historical variance is available the strength
    metrics stay advisory-only (no invented numeric threshold) and the run
    continues through c60 unless an operational hard stop occurs.
  - Amendment 7: every report records "No direct arena-strength claim is made
    in this run." (the arena is diagnostic-only; its Phase 2.7 calibration
    failed the archived discrimination criteria).
  - Amendment 8: pipeline per-iteration rows are trend telemetry; the periodic
    (c10/c20/.../c60) full reports are the review-quality artifacts. Both are
    produced; neither is silently substituted for the other.
  - Amendment 9: a missing holdout is NEVER aggregated as neutral. Either the
    frozen holdout evaluator runs at the scheduled block cadence or the report
    records HOLDOUT_STATUS = NOT_AVAILABLE with HOLDOUT_REASON.
  - Amendment 11: the smoke run uses a separate disposable experiment id and
    separate roots; it never occupies or mutates the real c1-c60 run. Only
    disposable smoke outputs are deleted after production/input snapshots are
    verified; the smoke manifest + final verification record are retained.
  - Amendment 12: the c60 conclusion is DECISION_REVIEW_REQUIRED. A healthy
    continuation makes the recipe a provisional ongoing recipe but does NOT
    automatically alter the production settings file or erase the
    max_positions_per_game=0 rollback path.

Reuse (not duplication) of the audited A/B infrastructure: this driver imports
``tools.run_positions_ab`` and reuses its junction guards, input freeze,
production snapshot/verify, arm-root builder, per-depth evidence verification,
process-tree kill and sampling-audit helpers WITHOUT refactoring its two-arm
paired-eval machinery. Amendment 10 was assessed: generalizing the A/B driver
into a full one-arm mode would have to unwind its two-arm interleave, paired
evaluation and confirmation-contract logic; importing its single-arm-primitive
helpers preserves correctness and safety with materially less churn.

Recipe (identical to the closed abfull candidate branch, no other knob):
  knob 40 (BETACHESS_MAX_POSITIONS_PER_GAME), mode evenly_spaced_v1,
  games/reads/epochs/batch/LR/replay/source mix == the frozen settings.json
  snapshot recorded in the manifest; pinned baseline = the frozen iter241 seed
  (shadow-only SPRT), fail-closed via --pinned-baseline + --expected-baseline-sha256.

Cadence (automatic):
  every iteration:  per-depth evidence verify (lifecycle + book + suite +
                    sampling/perf audit + parameter finiteness), quick prod check
  every 5 depths:   lightweight diagnostics report (diagnostics --rolling)
  every 10 depths:  full block review (diagnostics --block, corpus-wide book
                    score, suite block comparison, holdout evaluator attempt,
                    quality-gate + data-window spot checks, resource summary,
                    strength-safety deterioration gate (frozen thresholds),
                    decision report)
  fired safety stop: SAFETY_REVIEW_REQUIRED (durable; all artifacts preserved;
                    production/inputs untouched).

Terminal condition at c60 (no auto-promotion): state =
DECISION_REVIEW_REQUIRED; inputs + production proven byte-identical.

Usage:
  python tools/run_sample40_continuation.py prepare --base-ckpt <iter241.pth.tar> \
      [--run-id ...] [--games 1000] [--max-positions 250000] [--depths 60] \
      [--thresholds diagnostics/continuation_thresholds.json] [--source-arm <abfull arm root>]
  python tools/run_sample40_continuation.py run    [--exp ...] [--depths N]
  python tools/run_sample40_continuation.py status [--exp ...]
  python tools/run_sample40_continuation.py verify [--exp ...]
  python tools/run_sample40_continuation.py report [--exp ...] [--at c10]
  python tools/run_sample40_continuation.py clean-smoke [--exp ...]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from tools import run_positions_ab as ab  # noqa: E402

# ---------------------------------------------------------------------------
# Identity + recipe constants (single-arm continuation of the sample40 branch)
# ---------------------------------------------------------------------------

ARM_ID = "sample40_evenly_spaced"
KNOB = 40
MODE = "evenly_spaced_v1"
EXP_PREFIX = "sample40_continuation"
SEED_ROLE = "sample40_continuation_seed"

# Continuation depth c1 trains global iteration 241 (seed checkpoint iter241 ->
# output iter242); depth cN trains start_global + N - 1.
DEFAULT_START_GLOBAL = 241
DEFAULT_DEPTHS = 60
DEFAULT_GAMES = 1000
DEFAULT_MAX_POSITIONS = 250000

BLOCK_SIZE = 10
LIGHT_REPORT_EVERY = 5
FULL_REPORT_EVERY = 10

DEPTH_TIMEOUT_S = 120 * 60  # 2 h safety net per depth (measured ~9-13 min/depth)
DEPTH_WARN_S = 60 * 60
SLOW_ITER_WARN_S = 30 * 60

# Deterioration-gate rule (frozen at prepare; see amendment 4-6).
MIN_FAMILIES_FOR_SAFETY_STOP = 2  # book + search_quality (holdout advisory-only)
CONSECUTIVE_BLOCKS_FOR_SAFETY_STOP = 2

CONT_STATES = [
    "PLANNED",
    "SEED_ANCHORED",
    "INPUT_MANIFEST_FROZEN",
    "CONTINUATION_READY",
    "RUNNING_DEPTH",
    "SAFETY_REVIEW_REQUIRED",
    "DECISION_REVIEW_REQUIRED",
    "CLOSED",
    "FAILED_PRECONDITION",
    "FAILED_LINEAGE",
    "FAILED_CONFIG_MISMATCH",
    "FAILED_EVALUATOR_IDENTITY",
    "INTERRUPTED_RECOVERABLE",
]
TERMINAL_FAILURES = {
    "FAILED_PRECONDITION",
    "FAILED_LINEAGE",
    "FAILED_CONFIG_MISMATCH",
    "FAILED_EVALUATOR_IDENTITY",
}

NO_ARENA_CLAIM = "No direct arena-strength claim is made in this run."

# Fast diagnostic profiles: instrumentation/observability fixtures, NOT strength runs.
PROFILE_PRESETS = {
    "diagnostic_2iter": {"depths": 2, "games": 64, "max_positions": 20000},
    "diagnostic_5iter": {"depths": 5, "games": 128, "max_positions": 40000},
}

HARD_STOPS = [
    "checkpoint hash unchanged after a depth (no-op)",
    "broken lineage chain (missing/in==out hash, missing lifecycle row, missing book/search-quality row)",
    "NaN or Inf loss / gradient / parameter",
    "invalid sparse-policy rows or loss of policy mass",
    "sampling audit mismatch (knob/mode/retention anomaly)",
    "production-path or production-pointer mutation",
    "broken source quotas or unexpected source disappearance",
    "missing/changed frozen evaluator inputs or hashes (suite hash, book corpus hash, settings sha)",
]

# ---------------------------------------------------------------------------
# Time / path helpers
# ---------------------------------------------------------------------------


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _log(msg: str) -> None:
    print(f"[cont] {msg}")


def _exp_dir(run_id: str) -> str:
    return os.path.join(ab.EXP_BASE, f"{EXP_PREFIX}_{run_id}")


def _exp_manifest_path(exp: str) -> str:
    return os.path.join(exp, "experiment_manifest.json")


def _arm_manifest_path(exp: str) -> str:
    return os.path.join(exp, ARM_ID, "arm_manifest.json")


def _arm_root_path(exp: str) -> str:
    return os.path.join(exp, ARM_ID)


def _history_path(exp: str) -> str:
    return os.path.join(exp, "history.jsonl")


def _append_history(exp: str, event: str, detail: dict | None = None) -> None:
    with open(_history_path(exp), "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"ts": _now_utc(), "event": event, **(detail or {})}, sort_keys=True
            )
            + "\n"
        )


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()[:12]
    except Exception:
        pass
    return "unknown"


def _settings_sha() -> str:
    return ab._file_sha256(os.path.join(ROOT, "settings.json"))


def _read_json(path: str):
    return ab._read_json(path)


def _write_json_atomic(path: str, data: dict) -> None:
    ab._write_json_atomic(path, data)


def _write_state_cache(exp: str, state: str, detail: dict | None = None) -> None:
    ab._write_state_cache(exp, state, detail)


def _sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ckpt_file(arm_root: str, iteration: int, prefix: str) -> str:
    return os.path.join(arm_root, "model_data", f"{prefix}_iter{iteration}.pth.tar")


def _cfg_book_positions() -> int:
    from config import load_config

    return int(load_config().book_validation.positions or 1500)


def _read_suite() -> dict | None:
    path = os.path.join(ROOT, "search_quality_suite.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)
        except ValueError:
            return None


def _suite_reference_files() -> list[str]:
    """Files that let the suite bench resolve its frozen reference checkpoint."""
    suite = _read_suite()
    want = (suite or {}).get("reference_checkpoint_hash")
    out = []
    forensic_dir = os.path.join(ROOT, "model_data", "forensic")
    if os.path.isdir(forensic_dir):
        for name in sorted(os.listdir(forensic_dir)):
            if not name.endswith(".pth.tar"):
                continue
            path = os.path.join(forensic_dir, name)
            if not want or _sha1_file(path) == want:
                out.append(path)
    if not out and want:
        # fall back to mirroring everything under forensic so the glob-based
        # resolver in benchmark_search_quality always has a candidate.
        for name in sorted(os.listdir(forensic_dir)):
            path = os.path.join(forensic_dir, name)
            if name.endswith(".pth.tar"):
                out.append(path)
    return out


# ---------------------------------------------------------------------------
# Dashboard/evidence readers (arm-local files written by the pipeline)
# ---------------------------------------------------------------------------


def _iter_jsonl(path: str):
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


def _latest_book_row(arm_root: str, ckpt_name: str) -> dict | None:
    last = None
    for row in _iter_jsonl(os.path.join(arm_root, "book_validation_dashboard.jsonl")):
        if str(row.get("ckpt", "")) == str(ckpt_name):
            last = row
    return last


def _suite_rows_for_hash(arm_root: str, sha1_hex: str) -> list[dict]:
    rows = []
    for row in _iter_jsonl(os.path.join(arm_root, "search_quality_dashboard.jsonl")):
        if str(row.get("candidate_checkpoint_hash", "")) == str(sha1_hex):
            rows.append(row)
    return rows


def _suite_means_for_hash(arm_root: str, sha1_hex: str) -> dict:
    rows = _suite_rows_for_hash(arm_root, sha1_hex)
    means: dict[str, float] = {}
    metrics = (
        "policy_ce",
        "policy_kl",
        "value_error",
        "top1_overlap",
        "top5_overlap",
        "action_regret",
        "legal_policy_mass",
    )
    for metric in metrics:
        vals = [r[metric] for r in rows if isinstance(r.get(metric), (int, float))]
        if vals:
            means[metric] = round(float(statistics.fmean(vals)), 6)
    return means


def _latest_holdout_row(arm_root: str, sha1_hex: str) -> dict | None:
    last = None
    for row in _iter_jsonl(os.path.join(arm_root, "holdout_diagnostic.jsonl")):
        if str(row.get("candidate_hash", "")) == str(sha1_hex):
            last = row
    return last


def _lifecycle_row(arm_root: str, iteration: int) -> dict | None:
    for row in _iter_jsonl(os.path.join(arm_root, "training_lifecycle.jsonl")):
        if row.get("iteration") == iteration:
            return row
    return None


def _perf_row(arm_root: str, iteration: int) -> dict | None:
    path = os.path.join(arm_root, f"perf_iteration_{iteration}.jsonl")
    for row in _iter_jsonl(path):
        return row
    return None


def _params_finite(ckpt_path: str) -> dict:
    """Cheap NaN/Inf scan over every float tensor in a checkpoint (CPU load)."""
    try:
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # torch missing or unreadable checkpoint
        return {
            "checked": False,
            "finite": None,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    bad = 0
    total = 0
    try:
        state = ckpt.get("model_state_dict", ckpt)
        if not isinstance(state, dict):
            return {"checked": False, "finite": None, "reason": "no model_state_dict"}
        for val in state.values():
            if not hasattr(val, "numel"):
                continue
            total += int(val.numel())
            if not bool(torch.isfinite(val.float()).all()):
                bad += 1
    finally:
        del ckpt
        with contextlib.suppress(Exception):
            import torch as _t

            if _t.cuda.is_available():
                _t.cuda.empty_cache()
    return {
        "checked": True,
        "finite": bad == 0,
        "bad_tensors": bad,
        "total_tensors": total,
    }


# ---------------------------------------------------------------------------
# Sampling / recipe audit against the recorded perf row
# ---------------------------------------------------------------------------


def _sampling_audit_evidence(
    arm_root: str, iteration: int, knob: int, expected_reads: int, expected_games: int
):
    """Audit one depth's self-play sampling + recipe against the perf ledger."""
    perf = _perf_row(arm_root, iteration)
    if perf is None:
        return {"ok": False, "reason": f"perf_iteration_{iteration}.jsonl missing"}
    issues = []
    workers = perf.get("worker_stats") or []
    knob_bad = [w for w in workers if int(w.get("max_positions_per_game", -1)) != knob]
    if knob_bad:
        issues.append(
            f"max_positions_per_game != {knob} for {len(knob_bad)}/{len(workers)} workers "
            f"(values={sorted({w.get('max_positions_per_game') for w in workers})})"
        )
    total_pos = sum(int(w.get("positions", 0) or 0) for w in workers)
    total_kept = sum(
        int(w.get("positions_kept_after_sampling", 0) or 0) for w in workers
    )
    retention = (total_kept / total_pos) if total_pos else None
    if total_pos <= 0:
        issues.append("no self-play positions recorded")
    elif retention is not None and not (0.10 <= retention <= 1.0):
        issues.append(f"retention {retention:.3f} outside sane envelope [0.10,1.0]")
    eff = perf.get("effective") or {}
    eff_reads = eff.get("effective_selfplay_reads")
    if eff_reads is not None and int(eff_reads) != int(expected_reads):
        issues.append(
            f"effective_selfplay_reads={eff_reads} != expected {expected_reads}"
        )
    eff_games = eff.get("effective_games_budget")
    if eff_games is not None and int(eff_games) != int(expected_games):
        issues.append(
            f"effective_games_budget={eff_games} != recipe games {expected_games}"
        )
    return {
        "ok": not issues,
        "issues": issues,
        "workers": len(workers),
        "positions": total_pos,
        "positions_kept_after_sampling": total_kept,
        "retention": round(retention, 4) if retention is not None else None,
        "effective_reads": eff_reads,
        "effective_games": eff_games,
    }


# ---------------------------------------------------------------------------
# Depth verification (evidence first)
# ---------------------------------------------------------------------------


def _verify_continuation_depth(
    exp: str, depth: int, global_iter: int, prefix: str, recipe: dict
) -> dict:
    """Extend ``ab._verify_depth`` with book/suite/perf/sampling/param evidence."""
    arm_root = _arm_root_path(exp)
    base = ab._verify_depth(exp, ARM_ID, depth, global_iter, prefix)
    out_path = base["output_checkpoint_path"]
    out_name = os.path.basename(out_path)
    out_sha1 = _sha1_file(out_path)

    lifecycle = _lifecycle_row(arm_root, global_iter)
    if lifecycle is None:
        raise RuntimeError(
            f"[{ARM_ID} c{depth}] no lifecycle row for iteration {global_iter}"
        )
    life_hash = lifecycle.get("candidate_output_hash")
    if not life_hash or str(life_hash) != str(out_sha1):
        raise RuntimeError(
            f"[{ARM_ID} c{depth}] lifecycle candidate_output_hash {str(life_hash)[:12]} "
            f"!= sha1 of output checkpoint {out_sha1[:12]} — lineage mismatch"
        )
    if lifecycle.get("loss_finite") is False:
        raise RuntimeError(
            f"[{ARM_ID} c{depth}] lifecycle loss_finite=False (NaN/Inf loss)"
        )

    book = _latest_book_row(arm_root, out_name)
    if book is None:
        raise RuntimeError(f"[{ARM_ID} c{depth}] no book_validation row for {out_name}")

    suite_rows = _suite_rows_for_hash(arm_root, out_sha1)
    if not suite_rows:
        raise RuntimeError(
            f"[{ARM_ID} c{depth}] no search-quality rows for output hash {out_sha1[:12]}"
        )
    suite = _suite_means_for_hash(arm_root, out_sha1)

    pf = _params_finite(out_path)
    if pf.get("checked") and pf.get("finite") is False:
        raise RuntimeError(f"[{ARM_ID} c{depth}] NaN/Inf parameters in {out_name}")

    expected_reads = int(recipe.get("reads_pinned", 300))
    audit = _sampling_audit_evidence(
        arm_root,
        global_iter,
        int(recipe.get("knob", KNOB)),
        expected_reads,
        int(recipe["games"]),
    )
    if not audit.get("ok"):
        raise RuntimeError(
            f"[{ARM_ID} c{depth}] sampling/recipe audit failed: {audit['issues']}"
        )

    return {
        **base,
        "c_iter": f"c{depth}",
        "output_checkpoint_sha1": out_sha1,
        "book": {
            "value_accuracy": book.get("value_accuracy"),
            "win_move_top5": book.get("win_move_top5"),
            "n_positions": book.get("n_positions"),
            "corpus_hash": book.get("corpus_hash"),
        },
        "suite_rows": len(suite_rows),
        "suite": suite,
        "params": pf,
        "sampling": audit,
        "lifecycle": {
            "final_train_policy_loss": lifecycle.get("final_train_policy_loss"),
            "final_val_policy_loss": lifecycle.get("final_val_policy_loss"),
            "final_train_value_loss": lifecycle.get("final_train_value_loss"),
            "final_val_value_loss": lifecycle.get("final_val_value_loss"),
            "param_delta_norm": lifecycle.get("param_delta_norm"),
            "grad_norm_mean": lifecycle.get("grad_norm_mean"),
            "grad_norm_max": lifecycle.get("grad_norm_max"),
            "legal_policy_mass": lifecycle.get("legal_policy_mass"),
            "selfplay_target_entropy_mean": lifecycle.get(
                "selfplay_target_entropy_mean"
            ),
            "unique_rows_after_dedup": lifecycle.get("unique_rows_after_dedup"),
            "total_rows_before_dedup": lifecycle.get("total_rows_before_dedup"),
            "external_data_count": lifecycle.get("external_data_count"),
            "replay_rows_loaded": lifecycle.get("replay_rows_loaded"),
            "source_histogram": lifecycle.get("source_histogram"),
        },
        "verified": True,
    }


def _load_arm_manifest(exp: str) -> dict:
    m = _read_json(_arm_manifest_path(exp))
    if m is None:
        raise RuntimeError("arm manifest missing — run prepare first")
    return m


def _save_arm_manifest(exp: str, manifest: dict) -> None:
    _write_json_atomic(_arm_manifest_path(exp), manifest)


def _max_verified_depth(exp: str) -> int:
    m = _load_arm_manifest(exp)
    return max(
        (d["depth"] for d in m.get("depths", []) if d.get("verified")), default=0
    )


def _verified_record(exp: str, depth: int) -> dict | None:
    m = _load_arm_manifest(exp)
    for d in m.get("depths", []):
        if int(d.get("depth")) == depth and d.get("verified"):
            return d
    return None


# ---------------------------------------------------------------------------
# Thresholds + block aggregation (strength-safety gate; frozen pre-run)
# ---------------------------------------------------------------------------


def _load_frozen_thresholds(path: str) -> dict:
    """Load the pre-computed thresholds file or return an advisory-only record."""
    if path and os.path.exists(path):
        data = _read_json(path)
        if isinstance(data, dict):
            return data
    return {
        "schema_version": 1,
        "computed_at_utc": None,
        "source_dir": None,
        "block_size": BLOCK_SIZE,
        "method": (
            "No pre-run historical variance available — strength metrics are "
            "advisory-only; no numeric deterioration threshold was invented "
            "(approved amendment 6)."
        ),
        "armed": False,
        "families": {},
        "reason": f"thresholds file not found at {path or 'None'}",
    }


def _armed_families(thresholds: dict) -> list[str]:
    fams = []
    for fam, metrics in (thresholds.get("families") or {}).items():
        present = [m for m, rec in metrics.items() if rec.get("data_present")]
        if present:
            fams.append(fam)
    return fams


def _block_depths(block: int) -> range:
    return range((block - 1) * BLOCK_SIZE + 1, block * BLOCK_SIZE + 1)


def _block_records(exp: str, block: int) -> list[dict]:
    out = []
    for depth in _block_depths(block):
        rec = _verified_record(exp, depth)
        if rec is None:
            return []
        out.append(rec)
    return out


def _metric_direction(thresholds: dict, family: str, metric: str) -> str:
    rec = ((thresholds.get("families") or {}).get(family) or {}).get(metric) or {}
    return rec.get("direction", "higher")


def _metric_deterioration(baseline, block_mean, direction) -> float:
    if baseline is None or block_mean is None:
        return 0.0
    if direction == "lower":
        return max(0.0, float(block_mean) - float(baseline))
    return max(0.0, float(baseline) - float(block_mean))


def _block_family_breaches(
    thresholds: dict, seed_baseline: dict, records: list[dict]
) -> dict:
    """Per-family breach summary for one completed 10-iteration block.

    Only the external families carrying frozen thresholds are evaluated
    (holdout stays advisory-only; amendment 5b/6).
    """
    families = thresholds.get("families") or {}
    result = {}
    for fam, metrics in families.items():
        if fam not in ("book", "search_quality"):
            continue
        entry = {"metrics": {}, "breached": False, "data_present": False}
        src = {"book": "book", "search_quality": "suite"}[fam]
        for metric, rec in metrics.items():
            if not rec.get("data_present"):
                continue
            entry["data_present"] = True
            vals = [
                r.get(src, {}).get(metric)
                for r in records
                if isinstance(r.get(src, {}).get(metric), (int, float))
            ]
            if not vals:
                continue
            block_mean = float(statistics.fmean(vals))
            baseline = ((seed_baseline or {}).get(fam) or {}).get(metric)
            if not isinstance(baseline, (int, float)):
                continue
            det = _metric_deterioration(
                baseline, block_mean, rec.get("direction", "higher")
            )
            eff = float(rec.get("effective_threshold") or 0.0)
            breached = det > eff
            if breached:
                entry["breached"] = True
            entry["metrics"][metric] = {
                "direction": rec.get("direction"),
                "seed_baseline": round(float(baseline), 6),
                "block_mean": round(block_mean, 6),
                "deterioration": round(det, 6),
                "effective_threshold": eff,
                "hist_threshold": rec.get("hist_threshold"),
                "abs_threshold": rec.get("abs_threshold"),
                "breached": breached,
            }
        result[fam] = entry
    return result


def _evaluate_safety_gate(exp: str, manifest: dict, block: int) -> dict:
    """Evaluate the frozen deterioration rule at a completed block boundary.

    Returns a summary; a ``fire`` result means two consecutive completed blocks
    both breached >= MIN_FAMILIES families (advisory families excluded).
    """
    thresholds = manifest.get("deterioration_gate") or {}
    families = thresholds.get("families") or {}
    if not families:
        return {
            "enabled": False,
            "reason": "gate not armed (no frozen thresholds)",
            "fire": False,
            "block": block,
        }
    # Holdout is advisory-only for this run (frozen holdout thresholds were
    # not historically present) — the gate counts external families that carry
    # frozen thresholds: labeled-book and frozen search-quality.
    external = [
        f
        for f in ("book", "search_quality")
        if any((m.get("data_present")) for m in (families.get(f) or {}).values())
    ]
    if len(external) < MIN_FAMILIES_FOR_SAFETY_STOP:
        return {
            "enabled": False,
            "reason": "fewer than 2 data-bearing external families — strength metrics advisory-only "
            "(amendment 6); no automatic strength stop",
            "armed_families": external,
            "fire": False,
            "block": block,
        }
    if block < 2:
        return {
            "enabled": True,
            "armed_families": external,
            "block": block,
            "note": "first block only; two consecutive blocks required",
            "fire": False,
        }
    seed_base = manifest.get("seed_baseline") or {}
    cur_records = _block_records(exp, block)
    prev_records = _block_records(exp, block - 1)
    if len(cur_records) < BLOCK_SIZE or len(prev_records) < BLOCK_SIZE:
        return {
            "enabled": True,
            "armed_families": external,
            "block": block,
            "note": "incomplete block evidence; gate not evaluated",
            "fire": False,
        }
    cur = _block_family_breaches(thresholds, seed_base, cur_records)
    prev = _block_family_breaches(thresholds, seed_base, prev_records)
    cur_fires = [f for f in external if (cur.get(f) or {}).get("breached")]
    prev_fires = [f for f in external if (prev.get(f) or {}).get("breached")]
    fire = (
        len(cur_fires) >= MIN_FAMILIES_FOR_SAFETY_STOP
        and len(prev_fires) >= MIN_FAMILIES_FOR_SAFETY_STOP
    )
    return {
        "enabled": True,
        "armed_families": external,
        "block": block,
        "fire": fire,
        "current_block": {"families": cur, "breached_families": cur_fires},
        "previous_block": {"families": prev, "breached_families": prev_fires},
        "consecutive_required": CONSECUTIVE_BLOCKS_FOR_SAFETY_STOP,
        "min_families": MIN_FAMILIES_FOR_SAFETY_STOP,
    }


# ---------------------------------------------------------------------------
# Cadence scheduling helpers (pure; unit-tested)
# ---------------------------------------------------------------------------


def cadence_for_depth(depth: int) -> dict:
    """What runs after depth ``depth`` verifies."""
    return {
        "light_report": depth % LIGHT_REPORT_EVERY == 0
        and depth % FULL_REPORT_EVERY != 0,
        "full_block": depth % FULL_REPORT_EVERY == 0,
        "decision": depth % FULL_REPORT_EVERY == 0,
    }


def block_for_depth(depth: int) -> int:
    return (depth - 1) // BLOCK_SIZE + 1


def pending_depths(exp: str, depths: int) -> list[int]:
    verified = _max_verified_depth(exp)
    return [d for d in range(1, int(depths) + 1) if d > verified]


# ---------------------------------------------------------------------------
# Subprocess helpers (tools that must resolve the arm root via CWD)
# ---------------------------------------------------------------------------


def _run_tool(
    cmd: list[str], cwd: str, timeout_s: int = 3600, label: str = "tool"
) -> dict:
    """Run a tool subprocess with the arm root as CWD (so __file__ ROOT == arm)."""
    env = dict(os.environ)
    env["BETACHESS_MAX_POSITIONS_PER_GAME"] = str(KNOB)
    try:
        res = subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout_s
        )
        return {
            "ok": res.returncode == 0,
            "rc": res.returncode,
            "stdout": res.stdout or "",
            "stderr": res.stderr or "",
            "label": label,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "rc": -1,
            "stdout": (
                (exc.stdout or b"").decode("utf-8", "replace") if exc.stdout else ""
            ),
            "stderr": f"timeout after {timeout_s}s",
            "label": label,
        }
    except Exception as exc:
        return {
            "ok": False,
            "rc": -1,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "label": label,
        }


def _pipeline_argv(manifest: dict, global_iter: int) -> list[str]:
    recipe = manifest["recipe"]
    seed = manifest["continuation_seed"]
    return [
        sys.executable,
        "-u",
        "pipeline.py",
        "--games",
        str(recipe["games"]),
        "--max-positions",
        str(recipe["max_positions"]),
        "--start-iter",
        str(global_iter),
        "--end-iter",
        str(global_iter + 1),
        "--pinned-baseline",
        seed["path"],
        "--expected-baseline-sha256",
        seed["sha256"],
    ]


def _run_one_depth(exp: str, depth: int, global_iter: int) -> dict:
    """Run exactly one pipeline iteration in the arm root (single GPU process)."""
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit("experiment manifest not found")
    arm = _arm_root_path(exp)
    cmd = _pipeline_argv(manifest, global_iter)
    log_path = os.path.join(exp, "logs", f"sample40_continuation_c{depth}_stdout.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ)
    env["BETACHESS_MAX_POSITIONS_PER_GAME"] = str(manifest["recipe"]["knob"])
    # Fast diagnostic profiles enable the observational gradient audit automatically
    # (still no optimizer/clip/GradScaler/settings change; audit is read-only).
    if manifest["recipe"].get("profile"):
        env["BETACHESS_GRADIENT_AUDIT"] = "1"
        env["BETACHESS_GRADIENT_AUDIT_OUT"] = os.path.join(exp, "gradient_audit.jsonl")
    t0 = time.time()
    info: dict = {"exit_code": None, "timeout": False, "slowed": False, "attempts": 0}
    with open(log_path, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(
            cmd, cwd=arm, stdout=out, stderr=subprocess.STDOUT, env=env
        )
        while True:
            time.sleep(20)
            elapsed = time.time() - t0
            if proc.poll() is not None:
                break
            if not info["slowed"] and elapsed >= SLOW_ITER_WARN_S:
                info["slowed"] = True
                _log(
                    f"[c{depth}] SLOW after {elapsed / 60:.1f} min (target iter {global_iter})"
                )
            if elapsed >= DEPTH_TIMEOUT_S:
                info["timeout"] = True
                _log(
                    f"[c{depth}] TIMEOUT after {elapsed / 60:.1f} min — killing process tree"
                )
                ab._kill_process_tree(proc)
                break
        info["exit_code"] = proc.returncode
        info["attempts"] += 1
    info["elapsed_s"] = time.time() - t0
    info["started_at_utc"] = _now_utc()
    _log(
        f"[c{depth}] exit={info['exit_code']} elapsed={info['elapsed_s'] / 60:.1f}min "
        f"timeout={info['timeout']}"
    )
    return info


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _diagnostics_report(
    arm_root: str, out_dir: str, mode: str, a=None, b=None, window=None
) -> dict:
    """Run the Step-2 diagnostics generator against the arm's live dashboards."""
    cmd = [
        sys.executable,
        os.path.join(ROOT, "tools", "diagnostics_report.py"),
        "report",
    ]
    if mode == "all":
        cmd.append("--all")
    elif mode == "rolling":
        cmd += ["--rolling", str(a)]
        cmd += ["--window", str(window or BLOCK_SIZE)]
    elif mode == "block":
        cmd += ["--block", str(a), str(b)]
    else:
        return {"ok": False, "stderr": f"unknown mode {mode}"}
    cmd += ["--source-dir", arm_root, "--out-dir", out_dir]
    return _run_tool(cmd, cwd=arm_root, timeout_s=1200, label="diagnostics_report")


def _corpus_size() -> int:
    path = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")
    n = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("classification") != "contradictory":
                    n += 1
    return n


def _book_full_score(exp: str, ckpt_path: str, label: str) -> dict:
    """Corpus-wide book score in the arm context; returns the metrics row."""
    arm = _arm_root_path(exp)
    out_dir = os.path.join(exp, "reports", label)
    os.makedirs(out_dir, exist_ok=True)
    n = _corpus_size() or 100000
    res = _run_tool(
        [
            sys.executable,
            "-m",
            "tools.validate_book",
            "score",
            "--ckpt",
            ckpt_path,
            "--positions",
            str(n),
            "--reads",
            "0",
            "--seed",
            "7",
        ],
        cwd=arm,
        timeout_s=3600,
        label="validate_book_full",
    )
    if not res["ok"]:
        return {"ok": False, "stderr": res["stderr"][-2000:], "label": label}
    ckpt_name = os.path.basename(ckpt_path)
    row = _latest_book_row(arm, ckpt_name)
    return {"ok": True, "row": row, "ckpt": ckpt_name, "label": label}


def _holdout_attempt(exp: str, ckpt_path: str, label: str) -> dict:
    """Attempt the frozen holdout evaluator at a block boundary (amendment 9)."""
    arm = _arm_root_path(exp)
    res = _run_tool(
        [
            sys.executable,
            "-m",
            "tools.benchmark_search_quality",
            "--holdout",
            ckpt_path,
        ],
        cwd=arm,
        timeout_s=3600,
        label="holdout",
    )
    if not res["ok"]:
        return {
            "status": "NOT_AVAILABLE",
            "reason": "holdout evaluator failed; "
            + (res["stderr"].strip()[-500:] or res["stdout"].strip()[-300:]),
        }
    sha1 = _sha1_file(ckpt_path)
    row = _latest_holdout_row(arm, sha1)
    if row is None:
        return {
            "status": "NOT_AVAILABLE",
            "reason": "holdout evaluator exited 0 but appended no row for candidate",
        }
    return {"status": "AVAILABLE", "row": row}


def _resource_summary(exp: str, depths: list[int]) -> dict:
    arm = _arm_root_path(exp)
    out = {}
    for iteration in depths:
        perf = _perf_row(arm, iteration)
        if not perf:
            continue
        out[iteration] = {
            "iteration_wall_s": perf.get("iteration_wall_s"),
            "stages": {
                k: v
                for k, v in (perf.get("stages") or {}).items()
                if isinstance(v, (int, float))
            },
            "workers_summary": perf.get("workers_summary"),
        }
    return out


def _decision_report(
    exp: str,
    manifest: dict,
    label: str,
    block: int,
    gate: dict | None,
    holdout: dict,
    note: str = "",
) -> str:
    """Write a human-readable decision report (md + json) with the interpretive matrix."""
    out_dir = os.path.join(exp, "reports", label)
    os.makedirs(out_dir, exist_ok=True)
    start_global = int(manifest["recipe"]["start_global"])
    block_depths = list(
        _block_depths(block)
        if block
        else range(1, int(manifest["recipe"]["depths"]) + 1)
    )
    block_depths = [d for d in block_depths if _verified_record(exp, d)]
    block_iters = [start_global + d - 1 for d in block_depths]

    record_data = []
    for d in block_depths:
        rec = _verified_record(exp, d)
        if not rec:
            continue
        record_data.append(rec)

    seed_base = manifest.get("seed_baseline") or {}

    def _summary_table(family, seed_fam_key, src_key, metric_names):
        rows = []
        for metric in metric_names:
            baseline = (seed_base.get(seed_fam_key) or {}).get(metric)
            vals = [
                r.get(src_key, {}).get(metric)
                for r in record_data
                if isinstance(r.get(src_key, {}).get(metric), (int, float))
            ]
            if not vals and baseline is None:
                continue
            rows.append(
                {
                    "metric": metric,
                    "seed_baseline": (
                        round(float(baseline), 6)
                        if isinstance(baseline, (int, float))
                        else None
                    ),
                    "mean": round(float(statistics.fmean(vals)), 6) if vals else None,
                    "n": len(vals),
                    "min": round(min(vals), 6) if vals else None,
                    "max": round(max(vals), 6) if vals else None,
                }
            )
        return rows

    families = {
        "book": _summary_table(
            "book", "book", "book", ["value_accuracy", "win_move_top5"]
        ),
        "search_quality": _summary_table(
            "search_quality",
            "search_quality",
            "suite",
            [
                "policy_ce",
                "policy_kl",
                "value_error",
                "top1_overlap",
                "top5_overlap",
                "action_regret",
                "legal_policy_mass",
            ],
        ),
    }

    md = []
    md.append(f"# Decision report {label} — sample40 monitored continuation")
    md.append("")
    md.append(f"**{NO_ARENA_CLAIM}**")
    md.append("")
    md.append(f"- experiment: `{os.path.basename(exp)}`")
    blk = block_depths[0] if block_depths else "-"
    blk_end = block_depths[-1] if block_depths else "-"
    md.append(f"- block: {block} (depths {blk}..{blk_end})")
    it_lo = block_iters[0] if block_iters else "-"
    it_hi = block_iters[-1] if block_iters else "-"
    md.append(f"- iterations covered (trained): {it_lo}..{it_hi}")
    md.append(
        f"- seed baseline (iter{start_global}): sha256 {manifest['continuation_seed']['sha256'][:16]}…"
    )
    md.append("")
    md.append("## Evidence health")
    md.append("")
    md.append(
        f"- verified depths in block: {len(record_data)}/{len(_block_depths(block))}"
    )
    md.append(f"- note: {note or 'automatic cadence'}")
    md.append("")
    md.append("## External metric families vs the run's own start")
    md.append("")
    for fam, rows in families.items():
        if not rows:
            continue
        md.append(f"### {fam}")
        md.append("")
        md.append("| metric | seed baseline | block mean | min | max | n |")
        md.append("|---|---|---|---|---|---|")
        for r in rows:
            md.append(
                f"| {r['metric']} | {r['seed_baseline'] if r['seed_baseline'] is not None else '-'} "
                f"| {r['mean'] if r['mean'] is not None else '-'} "
                f"| {r['min'] if r['min'] is not None else '-'} "
                f"| {r['max'] if r['max'] is not None else '-'} | {r['n']} |"
            )
        md.append("")
    md.append("## Holdout")
    md.append("")
    md.append(f"- HOLDOUT_STATUS = {holdout.get('status')}")
    if holdout.get("status") == "NOT_AVAILABLE":
        md.append(f"- HOLDOUT_REASON = {holdout.get('reason')}")
    md.append("")
    md.append("## Strength-safety deterioration gate (frozen thresholds)")
    md.append("")
    if gate is None:
        md.append("- gate not evaluated at this cadence point")
    else:
        md.append(
            f"- enabled: {gate.get('enabled')} | fire: {gate.get('fire')} | block: {gate.get('block')}"
        )
        if gate.get("reason"):
            md.append(f"- reason: {gate['reason']}")
        for side in ("previous_block", "current_block"):
            entry = gate.get(side)
            if not entry:
                continue
            md.append(f"### {side}")
            for fam, famentry in (entry.get("families") or {}).items():
                md.append(
                    f"- {fam}: data_present={famentry.get('data_present')} breached={famentry.get('breached')}"
                )
        if gate.get("fire"):
            md.append("")
            md.append(
                "**SAFETY_REVIEW_REQUIRED** — persistent cross-family deterioration across two "
                "consecutive blocks exceeded frozen thresholds. Training halts here (operational "
                "hard-stop rule only; production/inputs untouched)."
            )
    md.append("")
    md.append("## Class-stratified interpretation (required when class results exist)")
    md.append("")
    cs = manifest.get("class_stratified_results")
    if cs:
        md.append(f"- Overall labeled-book result: {cs.get('overall', 'unknown')}")
        md.append(f"- Won-class value result: {cs.get('won', 'unknown')}")
        md.append(f"- Lost-class value result: {cs.get('lost', 'unknown')}")
        md.append(f"- Class-tradeoff status: {cs.get('tradeoff_status', 'unknown')}")
        md.append(f"- Policy evidence (top-1/top-5): {cs.get('policy', 'unknown')}")
        md.append(f"- Search-quality evidence: {cs.get('search_quality', 'unknown')}")
        md.append(f"- Holdout evidence: {cs.get('holdout', 'unknown')}")
    else:
        md.append(
            "- class-stratified book results are NOT available from this run's recorded "
            "per-iteration rows (class accuracy requires per-FEN scoring; see the P3A "
            "artifacts / protocols/sample40_continuation_conclusion.md)."
        )
    md.append("")
    md.append(
        "**Do not use the aggregate labeled-book result alone when class results diverge.** "
        "A near-neutral aggregate can be a cancellation of a resolved won-class regression "
        "and lost-class improvement. Unproven positions have no ground-truth WDL label and "
        "must never receive an accuracy, calibration, or confusion-matrix truth row."
    )
    md.append("")
    md.append("## Interpretive matrix (applies at c60)")
    md.append("")
    md.append("| Result at c60 | Interpretation | Action |")
    md.append("|---|---|---|")
    md.append(
        "| Book + search-quality + holdout broadly improve/hold | credible operating recipe | "
        "keep as provisional standard; later short all-positions control |"
    )
    md.append(
        "| Book improves but search/holdout regress | oracle-distribution specialization | "
        "not adopted; test adaptive sampling separately |"
    )
    md.append(
        "| Train loss improves but all frozen metrics flatten | better fitting, no generalization gain | "
        "research candidate only |"
    )
    md.append(
        "| Mixed but no sustained regression | inconclusive | continue only if coherent trend |"
    )
    md.append(
        "| Persistent multi-metric regression | possibly harmful at this stage | revert to all-positions, "
        "preserve artifacts |"
    )
    md.append(
        "| Diversity/integrity degrades | pipeline defect / sampling bias | stop, investigate |"
    )
    md.append("")
    payload = {
        "label": label,
        "block": block,
        "no_arena_strength_claim": NO_ARENA_CLAIM,
        "experiment": os.path.basename(exp),
        "seed_sha256": manifest["continuation_seed"]["sha256"],
        "families": families,
        "holdout": holdout,
        "safety_gate": gate,
        "verified_depths_in_block": len(record_data),
        "decision_at_c60": "DECISION_REVIEW_REQUIRED (no auto-promotion; amendment 12)",
        "class_stratified_results": cs or None,
        "class_stratified_requirement": (
            "Overall/won/lost labeled-book results and tradeoff status must be reported "
            "separately; the aggregate must not be presented alone when class results diverge. "
            "Unproven positions are descriptive-only (no ground truth)."
        ),
    }
    json_path = os.path.join(out_dir, "decision_report.json")
    _write_json_atomic(json_path, payload)
    md_path = os.path.join(out_dir, "decision_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    _log(f"decision report -> {md_path}")
    return json_path


def _light_report(exp: str, depth: int) -> None:
    arm = _arm_root_path(exp)
    start_global = 0
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest:
        start_global = int(manifest["recipe"]["start_global"])
    out_dir = os.path.join(exp, "diagnostics", f"light_c{depth}")
    anchor_iter = start_global + depth - 1
    res = _diagnostics_report(
        arm, out_dir, "rolling", a=anchor_iter, window=LIGHT_REPORT_EVERY
    )
    _log(f"[light c{depth}] diagnostics rolling -> rc={res.get('rc')}")


def _full_block_cadence(exp: str, depth: int, manifest: dict) -> dict:
    """Everything that runs automatically at a c10/c20/... boundary."""
    arm = _arm_root_path(exp)
    prefix = ab._checkpoint_prefix()
    start_global = int(manifest["recipe"]["start_global"])
    block = block_for_depth(depth)
    label = f"c{depth}"
    out = {"label": label, "block": block}
    gi = start_global + depth - 1
    last_ckpt = _ckpt_file(arm, gi + 1, prefix)
    if not os.path.exists(last_ckpt):
        last_ckpt = _ckpt_file(arm, gi, prefix)

    # diagnostics block view (family trends over the completed block)
    lo_iter = start_global + (block - 1) * BLOCK_SIZE
    hi_iter = start_global + block * BLOCK_SIZE - 1
    out["diagnostics_block"] = _diagnostics_report(
        arm,
        os.path.join(exp, "diagnostics", label),
        "block",
        a=lo_iter,
        b=hi_iter,
    )

    # corpus-wide book score for the block's last candidate (review-quality row)
    out["book_full"] = _book_full_score(exp, last_ckpt, label)

    # frozen-holdout evaluator attempt (amendment 9)
    out["holdout"] = _holdout_attempt(exp, last_ckpt, label)

    # resource summary from perf rows
    block_depths = list(_block_depths(block))
    out["resource"] = _resource_summary(
        exp, [start_global + d - 1 for d in block_depths]
    )

    # strength-safety deterioration gate
    gate = _evaluate_safety_gate(exp, manifest, block)
    out["safety_gate"] = gate

    decision_path = _decision_report(exp, manifest, label, block, gate, out["holdout"])
    out["decision_report"] = decision_path
    return out


# ---------------------------------------------------------------------------
# Arm finishing (warm start, forensic reference, iter0 mirror, branch shard state)
# ---------------------------------------------------------------------------


def _finish_arm(exp: str, manifest: dict, source_arm_root: str) -> None:
    """Apply continuation-specific scaffolding on top of ``ab._build_arm_root``.

    - mirror the suite-reference checkpoint into arm/model_data/forensic so the
      per-iteration search-quality bench can resolve its frozen reference
    - mirror production iter0 (byte-identical lineage seed, as in the A/B arms)
    - junction the source branch's local replay dirs (iter{start-5..start-1})
      into the arm datasets so the replay window continues seamlessly
    - copy the source branch's advanced lichess _shard_state.json into the arm
    - record all warm-start references in the manifest for byte verification
    """
    arm = _arm_root_path(exp)
    prefix = ab._checkpoint_prefix()
    start_global = int(manifest["recipe"]["start_global"])
    arm_model = os.path.join(arm, "model_data")
    arm_datasets = os.path.join(arm, "datasets")

    # 1) suite-reference forensic mirror
    forensic_src = os.path.join(ROOT, "model_data", "forensic")
    if os.path.isdir(forensic_src):
        dst = os.path.join(arm_model, "forensic")
        os.makedirs(dst, exist_ok=True)
        for src in _suite_reference_files():
            name = os.path.basename(src)
            link = os.path.join(dst, name)
            if not os.path.exists(link):
                try:
                    os.link(src, link)
                except OSError:
                    shutil.copyfile(src, link)

    # 2) byte-identical iter0 lineage seed
    prod_iter0 = _ckpt_file(ROOT, 0, prefix)
    if os.path.exists(prod_iter0):
        link = _ckpt_file(arm, 0, prefix)
        if not os.path.exists(link):
            try:
                os.link(prod_iter0, link)
            except OSError:
                shutil.copyfile(prod_iter0, link)

    # 3) warm replay dirs from the source branch (read-only junctions)
    warm = []
    for i in range(max(0, start_global - 5), start_global):
        src = os.path.join(source_arm_root, "datasets", f"iter{i}")
        if not os.path.isdir(src):
            continue
        dst = os.path.join(arm_datasets, f"iter{i}")
        if not os.path.exists(dst) and not ab._junction_dir(dst, src):
            raise SystemExit(f"cannot junction warm replay dir {dst}")
        warm.append(
            {
                "name": f"iter{i}",
                "target": src.replace("\\", "/"),
                **ab._scan_immediate_meta(src),
            }
        )

    # 4) branch lichess shard-state (the source arm's advanced window position)
    branch_state = os.path.join(
        source_arm_root, "datasets", "human_antichess_strict", "_shard_state.json"
    )
    human_dst = os.path.join(arm_datasets, "human_antichess_strict")
    branch_state_sha = None
    if os.path.exists(branch_state):
        shutil.copyfile(branch_state, os.path.join(human_dst, "_shard_state.json"))
        branch_state_sha = ab._file_sha256(branch_state)

    warm_ref = {
        "source_arm_root": source_arm_root.replace("\\", "/"),
        "replay_dirs": warm,
        "branch_shard_state_sha256": branch_state_sha,
        "production_shard_state_sha256": manifest.get("input_manifest", {}).get(
            "human_shard_state_sha256"
        ),
        "suite_reference_files": [
            os.path.basename(p) for p in _suite_reference_files()
        ],
        "forensic_mirror": True,
        "iter0_mirror": bool(os.path.exists(prod_iter0)),
    }
    manifest["warm_start"] = warm_ref
    _write_json_atomic(_exp_manifest_path(exp), manifest)
    _log(
        f"arm finishing applied ({len(warm)} warm replay dirs, forensic + iter0 mirrors)"
    )


def _verify_warm_start(manifest: dict) -> list[str]:
    """Byte-verify every warm-start reference recorded at prepare."""
    diffs = []
    warm = manifest.get("warm_start") or {}
    for rec in warm.get("replay_dirs", []):
        actual = ab._scan_immediate_meta(rec["target"])
        for key in ("file_count", "total_bytes", "meta_sha256"):
            if actual.get(key) != rec.get(key):
                diffs.append(f"WARM:replay:{rec['name']}:{key} changed")
                break
    bsha = warm.get("branch_shard_state_sha256")
    if bsha:
        src = os.path.join(
            warm.get("source_arm_root", ""),
            "datasets",
            "human_antichess_strict",
            "_shard_state.json",
        )
        if not os.path.exists(src) or ab._file_sha256(src) != bsha:
            diffs.append("WARM:branch_shard_state changed")
    return diffs


# ---------------------------------------------------------------------------
# Seed baseline scan (run's own start: iter241 book + suite bands)
# ---------------------------------------------------------------------------


def _score_seed_baseline(exp: str, manifest: dict) -> dict:
    """Score the seed (iter241) against the frozen suite + book once, at prepare.

    Establishes the run's own-start band used by the decision reports and the
    deterioration gate. Rows are appended to the arm's own dashboards.
    """
    arm = _arm_root_path(exp)
    prefix = ab._checkpoint_prefix()
    start_global = int(manifest["recipe"]["start_global"])
    seed_ckpt = _ckpt_file(arm, start_global, prefix)
    seed_name = os.path.basename(seed_ckpt)
    out = {}

    res = _run_tool(
        [
            sys.executable,
            "-m",
            "tools.benchmark_search_quality",
            "--score-candidate",
            seed_ckpt,
            "--suite",
            "search_quality_suite.json",
        ],
        cwd=arm,
        timeout_s=3600,
        label="seed_suite_scan",
    )
    seed_sha1 = _sha1_file(seed_ckpt)
    if res["ok"]:
        suite = _suite_means_for_hash(arm, seed_sha1)
        out["suite"] = suite
        _log(f"seed suite scan ok: {len(_suite_rows_for_hash(arm, seed_sha1))} rows")
    else:
        raise SystemExit(
            f"seed suite scan failed at prepare (must succeed): {res['stderr'][-800:]}"
        )

    res = _run_tool(
        [
            sys.executable,
            "-m",
            "tools.validate_book",
            "score",
            "--ckpt",
            seed_ckpt,
            "--positions",
            str(_cfg_book_positions()),
            "--reads",
            "0",
            "--seed",
            "7",
        ],
        cwd=arm,
        timeout_s=3600,
        label="seed_book_scan",
    )
    if res["ok"]:
        row = _latest_book_row(arm, seed_name)
        out["book"] = row
        _log(f"seed book scan ok: value_accuracy={row.get('value_accuracy')}")
    else:
        raise SystemExit(
            f"seed book scan failed at prepare (must succeed): {res['stderr'][-800:]}"
        )

    out["seed_ckpt"] = seed_ckpt.replace("\\", "/")
    out["seed_name"] = seed_name
    return out


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def _command_prepare(args) -> int:
    prod_datasets = os.path.join(ROOT, "datasets")
    if not os.path.isdir(prod_datasets):
        raise SystemExit(f"production datasets dir missing: {prod_datasets}")
    source = os.path.abspath(args.base_ckpt)
    if not os.path.exists(source):
        raise SystemExit(f"base (seed) checkpoint not found: {source}")

    if getattr(args, "profile", None):
        preset = PROFILE_PRESETS[args.profile]
        args.depths = preset["depths"]
        args.games = preset["games"]
        args.max_positions = preset["max_positions"]
        _log(
            f"profile {args.profile}: depths={args.depths} games={args.games} "
            f"max_positions={args.max_positions} (NOT a strength comparison)"
        )

    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%d-%H%M%S"
    )
    exp = _exp_dir(run_id)
    if os.path.exists(exp):
        raise SystemExit(
            f"experiment dir already exists: {exp} — resume with `run --exp` instead"
        )
    os.makedirs(exp)

    prod_snapshot = ab._production_snapshot()

    source_arm_root = os.path.abspath(
        args.source_arm
        or os.path.join(ab.EXP_BASE, "position_sampling_ab_abfull", ARM_ID)
    )
    if not os.path.isdir(source_arm_root):
        raise SystemExit(f"source arm root missing: {source_arm_root}")

    # Content-address the seed (role continuation_seed) BEFORE freezing inputs.
    from beta_chess.checkpoint import (
        anchor_existing_checkpoint,
        verify_checkpoint_sha256,
    )

    anchor_name = args.anchor_name or f"{EXP_PREFIX}_{run_id}_seed"
    entry = anchor_existing_checkpoint(source, anchor_name, role=SEED_ROLE, verify=True)
    if not verify_checkpoint_sha256(
        entry["path"], entry["sha256"], tag="continuation_seed"
    ):
        raise SystemExit("continuation seed post-write verification failed — aborting")
    seed_anchor = {
        "name": anchor_name,
        "source_checkpoint_path": source.replace("\\", "/"),
        "path": os.path.abspath(entry["path"]).replace("\\", "/"),
        "sha256": entry["sha256"],
        "size_bytes": entry.get("size_bytes") or os.path.getsize(source),
        "role": entry.get("role"),
    }
    _write_state_cache(exp, "SEED_ANCHORED", {"seed": seed_anchor["path"]})

    input_manifest = ab._freeze_input_manifest(prod_datasets)
    thresholds = _load_frozen_thresholds(args.thresholds)
    thresholds.setdefault("armed", bool(_armed_families(thresholds)))
    thresholds.setdefault("reason", None)

    start_global = int(args.start_global)
    manifest = {
        "schema_version": 4,
        "run_id": run_id,
        "experiment_id": f"sample40_monitored_continuation_{run_id}",
        "kind": "sample40_monitored_continuation",
        "created_at_utc": _now_utc(),
        "git_sha": _git_sha(),
        "settings_sha256": _settings_sha(),
        "no_arena_strength_claim": NO_ARENA_CLAIM,
        "production_snapshot": prod_snapshot,
        "continuation_seed": seed_anchor,
        "recipe": {
            "start_global": start_global,
            "depths": int(args.depths),
            "games": int(args.games),
            "max_positions": int(args.max_positions),
            "knob": KNOB,
            "mode": MODE,
            "knob_env": "BETACHESS_MAX_POSITIONS_PER_GAME",
            "reads_pinned": 300,
            "sampling": ab._sampling_audit(KNOB),
            "pinned_baseline_fail_closed": True,
            "profile": getattr(args, "profile", None),
            "not_strength_comparable": bool(getattr(args, "profile", None)),
            "rollback_config": "repo settings.json keeps mcts.max_positions_per_game=0 "
            "(all-positions production rollback); never altered",
        },
        "input_manifest": input_manifest,
        "monitoring": {
            "cadence": "automatic through c60; c10 is an integrity/reporting checkpoint only "
            "(amendment 1)",
            "block_size": BLOCK_SIZE,
            "light_report_every": LIGHT_REPORT_EVERY,
            "full_report_every": FULL_REPORT_EVERY,
            "decision_report_at": list(
                range(FULL_REPORT_EVERY, int(args.depths) + 1, FULL_REPORT_EVERY)
            ),
            "strength_metrics_advisory_only": not bool(_armed_families(thresholds)),
        },
        "deterioration_gate": thresholds,
        "hard_stops": HARD_STOPS,
        "state": "SEED_ANCHORED",
    }

    ab._build_arm_root(exp, ARM_ID, manifest, seed_anchor, prod_datasets)
    _finish_arm(exp, manifest, source_arm_root)

    seed_baseline = _score_seed_baseline(exp, manifest)
    # Family-keyed aliases: gate/decision code reads seed_baseline["search_quality"]
    # and seed_baseline["book"]; the score function keys the suite band under
    # "suite". Store both spellings so baselines always resolve.
    if "suite" in seed_baseline and "search_quality" not in seed_baseline:
        seed_baseline["search_quality"] = seed_baseline["suite"]
    manifest["seed_baseline"] = seed_baseline
    manifest["state"] = "CONTINUATION_READY"
    _write_json_atomic(_exp_manifest_path(exp), manifest)

    arm_m = _load_arm_manifest(exp)
    arm_m["continuation_stage"] = "single_arm_monitored"
    arm_m["cadence"] = {
        "block_size": BLOCK_SIZE,
        "light_every": LIGHT_REPORT_EVERY,
        "full_every": FULL_REPORT_EVERY,
    }
    arm_m["hard_stops"] = HARD_STOPS
    arm_m["seed_baseline"] = seed_baseline
    _save_arm_manifest(exp, arm_m)

    _append_history(
        exp,
        "prepared",
        {
            "exp": exp,
            "run_id": run_id,
            "kind": manifest["kind"],
            "seed_sha256": seed_anchor["sha256"],
            "depths": int(args.depths),
            "games": int(args.games),
            "max_positions": int(args.max_positions),
            "thresholds_armed": bool(_armed_families(thresholds)),
        },
    )
    _write_state_cache(exp, "CONTINUATION_READY", {"exp": exp, "run_id": run_id})
    _log(f"experiment prepared: {exp}")
    _log(f"seed anchor: {seed_anchor['path']}")
    _log(f"seed sha256: {seed_anchor['sha256']}")
    _log(
        f"depths={args.depths} games={args.games} max_positions={args.max_positions} "
        f"start_global={start_global}"
    )
    _log(f"deterioration gate armed={bool(_armed_families(thresholds))}")
    return 0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _command_run(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp} — run prepare first")
    depths = int(args.depths or manifest["recipe"].get("depths", DEFAULT_DEPTHS))
    prefix = ab._checkpoint_prefix()
    start_global = int(manifest["recipe"]["start_global"])

    pending = pending_depths(exp, depths)
    if not pending:
        _log("all requested depths verified — nothing to run")
        manifest["state"] = "DECISION_REVIEW_REQUIRED"
        _write_json_atomic(_exp_manifest_path(exp), manifest)
        _write_state_cache(exp, "DECISION_REVIEW_REQUIRED", {"verified_depths": depths})
        return 0

    _write_state_cache(exp, "RUNNING_DEPTH", {"pending": pending})
    for depth in pending:
        gi = start_global + depth - 1
        arm_root = _arm_root_path(exp)
        _log(f"=== c{depth} (global iteration {gi}) ===")
        ab._check_arm_write_roots(exp, arm_root, gi)
        info = _run_one_depth(exp, depth, gi)
        if info["exit_code"] != 0:
            _append_history(
                exp,
                "depth_failed_run",
                {"depth": depth, "global_iteration": gi, "info": info},
            )
            manifest["state"] = "INTERRUPTED_RECOVERABLE"
            _write_json_atomic(_exp_manifest_path(exp), manifest)
            _write_state_cache(
                exp,
                "INTERRUPTED_RECOVERABLE",
                {
                    "depth": depth,
                    "global_iteration": gi,
                    "exit_code": info["exit_code"],
                    "timeout": info["timeout"],
                },
            )
            _log(
                f"c{depth} failed (exit={info['exit_code']} timeout={info['timeout']}) — "
                f"re-run `run` after investigation"
            )
            return 1
        try:
            verified = _verify_continuation_depth(
                exp, depth, gi, prefix, manifest["recipe"]
            )
        except RuntimeError as exc:
            _append_history(
                exp, "depth_verification_failed", {"depth": depth, "error": str(exc)}
            )
            manifest["state"] = "FAILED_LINEAGE"
            _write_json_atomic(_exp_manifest_path(exp), manifest)
            _write_state_cache(
                exp, "FAILED_LINEAGE", {"depth": depth, "error": str(exc)}
            )
            _log(f"verification failed: {exc}")
            return 1
        quick_diffs = ab._quick_production_check(manifest)
        if quick_diffs:
            _append_history(
                exp,
                "production_mutation_detected",
                {"diffs": quick_diffs, "depth": depth},
            )
            manifest["state"] = "FAILED_PRECONDITION"
            _write_json_atomic(_exp_manifest_path(exp), manifest)
            _write_state_cache(
                exp, "FAILED_PRECONDITION", {"diffs": quick_diffs, "depth": depth}
            )
            _log(f"PRODUCTION MUTATION DETECTED after c{depth}: {quick_diffs}")
            return 1

        arm_m = _load_arm_manifest(exp)
        arm_m.setdefault("depths", [])
        arm_m["depths"] = [d for d in arm_m["depths"] if int(d["depth"]) != depth] + [
            verified
        ]
        _save_arm_manifest(exp, arm_m)
        _append_history(
            exp,
            "depth_verified",
            {
                "depth": depth,
                "global_iteration": gi,
                "c_iter": f"c{depth}",
                "sha": verified["output_checkpoint_sha256"][:12],
            },
        )

        cadence = cadence_for_depth(depth)
        if cadence["full_block"]:
            _log(f"=== full block cadence at c{depth} ===")
            block_out = _full_block_cadence(exp, depth, manifest)
            gate = block_out.get("safety_gate") or {}
            if gate.get("fire"):
                _append_history(
                    exp,
                    "safety_review_triggered",
                    {"block": gate.get("block"), "detail": gate},
                )
                manifest["state"] = "SAFETY_REVIEW_REQUIRED"
                _write_json_atomic(_exp_manifest_path(exp), manifest)
                _write_state_cache(
                    exp,
                    "SAFETY_REVIEW_REQUIRED",
                    {"block": gate.get("block"), "depth": depth},
                )
                _log(
                    "SAFETY_REVIEW_REQUIRED — persistent cross-family deterioration across two "
                    "consecutive blocks; stopping (production/inputs untouched)"
                )
                return 3
            if block_out.get("holdout", {}).get("status") == "NOT_AVAILABLE":
                _log(
                    f"[c{depth}] holdout NOT_AVAILABLE: {block_out['holdout'].get('reason')}"
                )
        elif cadence["light_report"]:
            _log(f"=== light report at c{depth} ===")
            _light_report(exp, depth)

    # Final full verification before declaring the monitored run complete.
    prod_datasets = os.path.join(ROOT, "datasets")
    diffs = (
        ab._verify_inputs_unchanged(manifest, prod_datasets)
        + ab._verify_production_untouched(manifest)
        + _verify_warm_start(manifest)
    )
    if diffs:
        _append_history(exp, "final_verification_failed", {"diffs": diffs})
        manifest["state"] = "FAILED_PRECONDITION"
        _write_json_atomic(_exp_manifest_path(exp), manifest)
        _write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": diffs})
        for d in diffs:
            _log(f"VERIFY-FAIL: {d}")
        return 1
    _append_history(exp, "run_verified", {"verified_depths": depths})
    manifest["state"] = "DECISION_REVIEW_REQUIRED"
    _write_json_atomic(_exp_manifest_path(exp), manifest)
    _write_state_cache(
        exp,
        "DECISION_REVIEW_REQUIRED",
        {"verified_depths": depths, "note": "no auto-promotion; amendment 12"},
    )
    _log(
        "all requested depths verified AND inputs/production proven byte-identical — "
        "state=DECISION_REVIEW_REQUIRED (no auto-promotion)"
    )
    return 0


# ---------------------------------------------------------------------------
# status / verify / report / clean-smoke
# ---------------------------------------------------------------------------


def _command_status(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    m = _load_arm_manifest(exp)
    recipe = manifest["recipe"]
    print(
        json.dumps(
            {
                "run_id": manifest.get("run_id"),
                "kind": manifest.get("kind"),
                "state": manifest.get("state"),
                "seed_sha256": manifest["continuation_seed"]["sha256"][:16],
                "depths": recipe["depths"],
                "verified_depth": _max_verified_depth(exp),
                "gate_armed": bool(
                    (manifest.get("deterioration_gate") or {}).get("armed")
                ),
            },
            indent=2,
        )
    )
    for d in m.get("depths", []):
        print(
            f"  c{d['depth']} iter{d.get('global_iteration')} out={d.get('output_checkpoint_sha256', '')[:12]} "
            f"book_va={d.get('book', {}).get('value_accuracy')} "
            f"best_val={d.get('best_val_loss')} promo={d.get('promotion_status')}"
        )
    print(f"pending: {len(pending_depths(exp, recipe['depths']))} steps")
    return 0


def _command_verify(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    prod_datasets = os.path.join(ROOT, "datasets")
    diffs = (
        ab._verify_inputs_unchanged(manifest, prod_datasets)
        + ab._verify_production_untouched(manifest)
        + _verify_warm_start(manifest)
    )
    if not diffs:
        print(
            "[verify] OK — frozen inputs, warm-start references and the production root "
            "are byte-identical"
        )
        return 0
    for d in diffs:
        print(f"[verify] FAIL: {d}")
    return 1


def _command_report(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    if args.at:
        label = args.at if args.at.startswith("c") else f"c{args.at}"
        depth = int(label[1:])
        if depth % FULL_REPORT_EVERY != 0:
            raise SystemExit(
                f"decision reports are only produced at c multiples of {FULL_REPORT_EVERY}"
            )
        if _verified_record(exp, depth) is None:
            raise SystemExit(f"no verified evidence for {label} yet")
        block = block_for_depth(depth)
        gate = _evaluate_safety_gate(exp, manifest, block)
        holdout = {
            "status": "NOT_AVAILABLE",
            "reason": "regenerate with `run` to re-attempt the "
            "frozen holdout evaluator at the block boundary",
        }
        _decision_report(
            exp, manifest, label, block, gate, holdout, note="regenerated on demand"
        )
        return 0
    # full run report over all verified depths (c60 style)
    last = _max_verified_depth(exp)
    if last == 0:
        raise SystemExit("no verified depths yet")
    block = block_for_depth(last)
    label = f"c{last}"
    gate = _evaluate_safety_gate(exp, manifest, block)
    holdout = {
        "status": "NOT_AVAILABLE",
        "reason": "regenerate with `run` to re-attempt the frozen "
        "holdout evaluator at the block boundary",
    }
    _decision_report(exp, manifest, label, block, gate, holdout, note="full-run report")
    return 0


def _command_clean_smoke(args) -> int:
    """Delete disposable smoke outputs; retain manifests + evidence records.

    Amendment 11: the smoke run uses a disposable experiment id; after the
    smoke manifests and the final verification record are retained, only heavy
    disposable artifacts (produced checkpoints, produced datasets, logs, plots,
    runs/) are removed.
    """
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    prod_datasets = os.path.join(ROOT, "datasets")
    diffs = ab._verify_inputs_unchanged(
        manifest, prod_datasets
    ) + ab._verify_production_untouched(manifest)
    if diffs:
        for d in diffs:
            print(f"[clean-smoke] REFUSE (production/input drift): {d}")
        return 1
    arm = _arm_root_path(exp)
    prefix = ab._checkpoint_prefix()
    start_global = int(manifest["recipe"]["start_global"])

    # record the verification before deletion (retained)
    record = {
        "experiment": os.path.basename(exp),
        "run_id": manifest.get("run_id"),
        "kind": "smoke",
        "cleaned_at_utc": _now_utc(),
        "inputs_production_byte_identical_before_clean": True,
        "retained": [
            "experiment_manifest.json",
            "arm_manifest.json",
            "history.jsonl",
            "state/execution_state.json",
        ],
        "verified_depths": _max_verified_depth(exp),
    }
    rec_dir = os.path.join(exp, "state")
    os.makedirs(rec_dir, exist_ok=True)
    _write_json_atomic(os.path.join(exp, "smoke_verification_record.json"), record)

    removed = []
    # produced model_data checkpoints (keep the seed iter{start_global} + iter0)
    for name in glob.glob(os.path.join(arm, "model_data", f"{prefix}_iter*.pth.tar")):
        it = re.search(r"_iter(\d+)\.pth\.tar$", name)
        if it and int(it.group(1)) not in (0, start_global):
            with contextlib.suppress(OSError):
                os.remove(name)
                removed.append(name)
    # produced datasets iteration dirs >= start_global
    for name in sorted(glob.glob(os.path.join(arm, "datasets", "iter*"))):
        it = re.search(r"iter(\d+)$", name)
        if it and int(it.group(1)) >= start_global:
            with contextlib.suppress(Exception):
                shutil.rmtree(name)
                removed.append(name)
    # loss plots + runs + per-depth stdout logs
    for pat in (
        os.path.join(arm, "loss_vs_epoch_*.png"),
        os.path.join(exp, "logs", "sample40_continuation_c*_stdout.log"),
    ):
        for name in glob.glob(pat):
            with contextlib.suppress(OSError):
                os.remove(name)
                removed.append(name)
    runs_dir = os.path.join(arm, "runs")
    if os.path.isdir(runs_dir):
        with contextlib.suppress(Exception):
            shutil.rmtree(runs_dir)
            removed.append(runs_dir)
    _log(
        f"clean-smoke removed {len(removed)} disposable artifacts; retained smoke manifest + "
        f"verification record in {exp}"
    )
    return 0


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument(
        "--base-ckpt",
        required=True,
        help="sample40 seed checkpoint (current_net_b8c128_iter241.pth.tar)",
    )
    p_prep.add_argument("--run-id", default=None)
    p_prep.add_argument("--anchor-name", default=None)
    p_prep.add_argument("--start-global", type=int, default=DEFAULT_START_GLOBAL)
    p_prep.add_argument("--depths", type=int, default=DEFAULT_DEPTHS)
    p_prep.add_argument("--games", type=int, default=DEFAULT_GAMES)
    p_prep.add_argument("--max-positions", type=int, default=DEFAULT_MAX_POSITIONS)
    p_prep.add_argument(
        "--profile",
        choices=sorted(PROFILE_PRESETS),
        default=None,
        help="fast diagnostic profile preset (instrumentation fixture; NOT a strength run); "
        "overrides --depths/--games/--max-positions",
    )
    p_prep.add_argument(
        "--thresholds",
        default=os.path.join(ROOT, "diagnostics", "continuation_thresholds.json"),
    )
    p_prep.add_argument(
        "--source-arm",
        default=None,
        help="source branch arm root to inherit warm replay + lichess window from "
        "(default: experiments/position_sampling_ab_abfull/sample40_evenly_spaced)",
    )
    p_prep.add_argument(
        "--smoke",
        action="store_true",
        help="tag this preparation as a disposable smoke run",
    )

    p_run = sub.add_parser("run")
    p_run.add_argument("--exp", required=True)
    p_run.add_argument("--depths", type=int, default=None)

    p_status = sub.add_parser("status")
    p_status.add_argument("--exp", required=True)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--exp", required=True)

    p_report = sub.add_parser("report")
    p_report.add_argument("--exp", required=True)
    p_report.add_argument("--at", default=None, help="e.g. c10/c20/.../c60")

    p_clean = sub.add_parser("clean-smoke")
    p_clean.add_argument("--exp", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        return _command_prepare(args)
    if args.cmd == "run":
        return _command_run(args)
    if args.cmd == "status":
        return _command_status(args)
    if args.cmd == "verify":
        return _command_verify(args)
    if args.cmd == "report":
        return _command_report(args)
    if args.cmd == "clean-smoke":
        return _command_clean_smoke(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
