#!/usr/bin/env python
"""P3A end-to-end artifact regeneration verifier.

Compares an ORIGINAL P3A output tree with a REGENERATED tree and reports
P3A_REGENERATION_MATCH plus a mismatch classification. Only canonical content
is compared; timestamps, absolute output paths, wall times and device banners
are normalized away (they are expected to differ).

Expected byte-identical / value-identical:
  - CPU canonical per-FEN JSONL (per checkpoint)
  - CPU canonical metrics.json (normalized)
  - bootstrap/bootstrap_results.json
  - followup_class_bootstrap/class_bootstrap_results.json (normalized timestamps)
  - P3A_summary.json (normalized timestamps)
  - provenance subset: input hashes, code hash, seeds/resamples, ordered FEN hash,
    metric definitions, candidate identities, device config

Mismatch classes:
  MISSING_ARTIFACT, INPUT_MISMATCH, CODE_MISMATCH, METRIC_DEFINITION_MISMATCH,
  NONDETERMINISTIC_CPU_OUTPUT, GPU_TOLERANCE_FAILURE, BOOTSTRAP_RESULT_MISMATCH,
  PATH_OR_TIMESTAMP_ONLY

Usage:
  python tools/verify_p3a_regeneration.py \
      --original experiments/sample40_continuation_monitor60/analysis_review/01_book_comparison \
      --regenerated analysis_review/01_book_comparison_REPRO \
      [--out analysis_review/01_book_comparison_REPRO/regeneration_match.json]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

IGNORE_KEYS = {
    "generated_at_utc",
    "created_at_utc",
    "ts_utc",
    "audit_out",
    "source_dir",
}
CANDIDATE_IDS = [
    "sample40_seed_iter241",
    "all_positions_control_iter241",
    "sample40_final_iter301",
]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(obj):
    """Normalize absolute paths + volatile keys for comparison."""
    if isinstance(obj, dict):
        return {k: _norm(v) for k, v in obj.items() if k not in IGNORE_KEYS}
    if isinstance(obj, list):
        return [_norm(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace(ROOT.replace("\\", "/"), "<ROOT>").replace(ROOT, "<ROOT>")
    return obj


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _deep_diff(a, b, path=""):
    if type(a) is not type(b):
        return [f"{path}: type {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        diffs = []
        for k in sorted(set(a) | set(b)):
            if k not in a:
                diffs.append(f"{path}.{k}: missing in original")
            elif k not in b:
                diffs.append(f"{path}.{k}: missing in regenerated")
            else:
                diffs += _deep_diff(a[k], b[k], f"{path}.{k}")
        return diffs
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} vs {len(b)}"]
        diffs = []
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            diffs += _deep_diff(x, y, f"{path}[{i}]")
        return diffs
    if a != b:
        return [f"{path}: {a!r} != {b!r}"]
    return []


def verify(original, regenerated):
    result = {"P3A_REGENERATION_MATCH": True, "mismatch_classes": [], "details": []}

    def fail(cls, detail):
        result["P3A_REGENERATION_MATCH"] = False
        if cls not in result["mismatch_classes"]:
            result["mismatch_classes"].append(cls)
        result["details"].append(f"[{cls}] {detail}")

    # 1) CPU canonical per-FEN byte identity + canonical metrics
    for cid in CANDIDATE_IDS:
        for tag in ("A", "B"):
            rel = os.path.join("repeatability_cpu", cid, tag)
            o = os.path.join(original, rel, "canonical_per_fen.jsonl")
            r = os.path.join(regenerated, rel, "canonical_per_fen.jsonl")
            if not (os.path.exists(o) and os.path.exists(r)):
                fail("MISSING_ARTIFACT", f"cpu per-fen missing for {cid}/{tag}")
                continue
            if _sha256_file(o) != _sha256_file(r):
                fail(
                    "NONDETERMINISTIC_CPU_OUTPUT",
                    f"cpu per-fen not byte-identical for {cid}/{tag}",
                )
            om = _norm(
                _load_json(os.path.join(original, rel, "canonical_metrics.json"))
            )
            rm = _norm(
                _load_json(os.path.join(regenerated, rel, "canonical_metrics.json"))
            )
            for d in _deep_diff(om, rm, f"metrics.{cid}.{tag}"):
                fail("METRIC_DEFINITION_MISMATCH", d)

    # 2) bootstrap + class bootstrap + summary (normalized)
    for rel, cls in (
        (
            os.path.join("bootstrap", "bootstrap_results.json"),
            "BOOTSTRAP_RESULT_MISMATCH",
        ),
        (
            os.path.join("followup_class_bootstrap", "class_bootstrap_results.json"),
            "BOOTSTRAP_RESULT_MISMATCH",
        ),
        ("P3A_summary.json", "METRIC_DEFINITION_MISMATCH"),
    ):
        o = _norm(_load_json(os.path.join(original, rel)))
        r = _norm(_load_json(os.path.join(regenerated, rel)))
        if o is None or r is None:
            fail("MISSING_ARTIFACT", f"missing {rel}")
            continue
        for d in _deep_diff(o, r, rel):
            fail(cls, d)

    # 3) provenance subset (input/code hashes, seeds, metric defs, FEN hash)
    def _prov(tree):
        m = _load_json(os.path.join(tree, "invocation_manifest.json")) or {}
        fc = m.get("fixed_context") or {}
        return {
            "corpus_sha256": fc.get("corpus_sha256"),
            "ordered_fen_list_sha256": fc.get("ordered_fen_list_sha256"),
            "settings_sha256": fc.get("settings_sha256"),
            "evaluator_git_sha": fc.get("evaluator_git_sha"),
            "metric_definitions": fc.get("metric_definitions"),
            "gpu_tolerances": m.get("gpu_tolerances"),
            "near_tie_rule": m.get("near_tie_rule"),
            "candidates": {
                k: v.get("sha256") for k, v in (m.get("candidates") or {}).items()
            },
            "repeatability_order": m.get("repeatability_order"),
        }

    po, pr = _prov(original), _prov(regenerated)
    for d in _deep_diff(po, pr, "provenance"):
        if "evaluator_git_sha" in d:
            fail("CODE_MISMATCH", d)
        elif "corpus_sha256" in d or "candidates" in d or "ordered_fen_list" in d:
            fail("INPUT_MISMATCH", d)
        else:
            fail("METRIC_DEFINITION_MISMATCH", d)

    # 4) GPU stability status must match (values may differ within tolerance)
    gs_o = _norm(
        _load_json(os.path.join(original, "repeatability_gpu", "gpu_status.json"))
    )
    gs_r = _norm(
        _load_json(os.path.join(regenerated, "repeatability_gpu", "gpu_status.json"))
    )
    if gs_o is not None and gs_r is not None:
        so = {
            k: v.get("gpu_status") for k, v in (gs_o.get("checkpoints") or {}).items()
        }
        sr = {
            k: v.get("gpu_status") for k, v in (gs_r.get("checkpoints") or {}).items()
        }
        if so != sr:
            fail("GPU_TOLERANCE_FAILURE", f"gpu status {so} != {sr}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", required=True)
    ap.add_argument("--regenerated", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = verify(args.original, args.regenerated)
    res["verified_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )
    res["original"] = os.path.abspath(args.original).replace("\\", "/")
    res["regenerated"] = os.path.abspath(args.regenerated).replace("\\", "/")
    out = args.out or os.path.join(args.regenerated, "regeneration_match.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print(f"P3A_REGENERATION_MATCH = {res['P3A_REGENERATION_MATCH']}")
    if not res["P3A_REGENERATION_MATCH"]:
        print("mismatch classes:", res["mismatch_classes"])
        for d in res["details"][:25]:
            print("  ", d)
    return 0 if res["P3A_REGENERATION_MATCH"] else 1


if __name__ == "__main__":
    sys.exit(main())
