#!/usr/bin/env python
"""Replay-horizon A/B runner (control legacy vs candidate generation-aware replay).

PRELAUNCH INTEGRATION ONLY. This runner prepares and verifies an isolated
experiment in which the two arms differ ONLY in replay configuration:

  control   : legacy replay, max_replay_positions=15000
  candidate : generation-aware replay, max_replay_positions=244496,
              replay_recent_generation_count=4, hard ceiling 250000, seed 7

It reuses the audited driver's arm-root/verification machinery. The base
``settings.json`` is read-only and identical across arms; each arm receives an
immutable replay overlay materialized as its own ``settings.json`` (a fresh file,
never an in-place write through a hardlink), hashed and recorded in the manifest.

Commands:
  prepare : build the experiment root, arm roots, overlays, manifests
  verify  : fail-closed verification of arm configs, anchor, inputs, production
  status  : show pending depths
  run     : execute pending depths (REQUIRES separate explicit approval)

Do NOT launch training without separate approval.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import replay_arm_config as rac  # noqa: E402
from tools import replay_output_isolation as iso  # noqa: E402
from tools import run_positions_ab as ab  # noqa: E402

CONTROL = "control"
CANDIDATE = "candidate"
ARMS = [CONTROL, CANDIDATE]
KNOB = {CONTROL: 0, CANDIDATE: 0}

CONTROL_OVERLAY = {
    "training": {
        "max_replay_positions": 15000,
        "replay_generation_aware": False,
    }
}
CANDIDATE_OVERLAY = {
    "training": {
        "max_replay_positions": 244496,
        "replay_generation_aware": True,
        "replay_recent_generation_count": 4,
        "replay_per_generation_positions": 0,
        "replay_hard_max_positions": 250000,
        "replay_selection_seed": 7,
        "replay_allow_above_hard_max": False,
        "replay_generation_fallback_legacy": False,
    }
}
EXPECTED_TRAINING = {CONTROL: CONTROL_OVERLAY["training"], CANDIDATE: CANDIDATE_OVERLAY["training"]}
OVERLAYS = {CONTROL: CONTROL_OVERLAY, CANDIDATE: CANDIDATE_OVERLAY}

DEFAULT_SOURCE_EXP = "experiments/position_sampling_ab_control_10iter_audited_c20"
DEFAULT_SOURCE_ARM = "control_all_positions"  # the authoritative all-position lineage


def _now() -> str:
    return ab._now_utc()


def _canonical_hash(obj) -> str:
    import hashlib

    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_input_manifest_hash(manifest: dict) -> str:
    return _canonical_hash(manifest.get("input_manifest") or {})


def _replay_schema_version() -> str:
    from beta_chess import replay_contribution as _rc

    return _rc.SCHEMA_VERSION


def _exp_dir(run_id: str) -> str:
    return os.path.join(ab.EXP_BASE, f"position_sampling_ab_{run_id}")


def _arm_root(exp: str, arm: str) -> str:
    return os.path.join(exp, arm)


def _read_source(source_exp: str, source_arm: str, from_depth: int) -> dict:
    src_manifest = ab._read_json(os.path.join(source_exp, "experiment_manifest.json"))
    if src_manifest is None:
        raise SystemExit(f"source experiment manifest not found: {source_exp}")
    arm_manifest = ab._load_arm_manifest(source_exp, source_arm)
    by_depth = {int(d["depth"]): d for d in arm_manifest.get("depths", []) if d.get("verified")}
    for d in range(1, from_depth + 1):
        if d not in by_depth:
            raise SystemExit(f"source arm {source_arm} lacks verified depth {d}")
    return {"manifest": src_manifest, "arm_manifest": arm_manifest, "by_depth": by_depth}


def _source_ckpt(source_exp: str, source_arm: str, entry: dict) -> tuple:
    path = entry["output_checkpoint_path"]
    if not os.path.exists(path):
        raise SystemExit(f"source checkpoint missing: {path}")
    if ab._file_sha256(path) != entry["output_checkpoint_sha256"]:
        raise SystemExit("source checkpoint hash mismatch vs source arm manifest")
    return path, entry["output_checkpoint_sha256"]


def _prepare(args) -> int:
    source_exp = os.path.abspath(args.from_exp)
    src = _read_source(source_exp, args.source_arm, args.from_depth)
    from_depth = int(args.from_depth)
    depths = int(args.depths)
    start_global = int(src["manifest"]["recipe"]["start_global"])
    prefix = ab._checkpoint_prefix()

    anchor_path, anchor_sha = _source_ckpt(source_exp, args.source_arm, src["by_depth"][from_depth])
    if args.anchor_sha and anchor_sha != args.anchor_sha:
        raise SystemExit(f"anchor sha mismatch: source={anchor_sha} expected={args.anchor_sha}")

    exp = os.path.abspath(args.exp_root) if getattr(args, "exp_root", None) else _exp_dir(args.run_id)
    if os.path.exists(exp):
        raise SystemExit(f"experiment dir already exists: {exp} — choose a new --run-id")

    base_settings = ab._read_json(os.path.join(ROOT, "settings.json"))
    if base_settings is None:
        raise SystemExit("production settings.json not found")
    prod_datasets = os.path.join(ROOT, "datasets")
    os.makedirs(exp)

    inputs_manifest = ab._freeze_input_manifest(prod_datasets)
    anchor = {
        "name": f"large_replay_{args.run_id}_anchor",
        "path": anchor_path.replace("\\", "/"),
        "sha256": anchor_sha,
        "role": "replay_horizon_common_anchor",
    }
    manifest_stub = {
        "input_manifest": inputs_manifest,
        "recipe": {
            "start_global": start_global,
            "depths": depths,
            "games": int(args.games if args.games is not None else src["manifest"]["recipe"].get("games", 1000)),
            "max_positions": int(
                args.max_positions
                if args.max_positions is not None
                else src["manifest"]["recipe"].get("max_positions", 250000)
            ),
        },
    }

    arm_records = {}
    overlays = {arm: copy.deepcopy(OVERLAYS[arm]) for arm in ARMS}
    if getattr(args, "diagnostics_replay_contribution", False):
        for arm in ARMS:
            overlays[arm]["diagnostics"] = {"replay_contribution_enabled": True}
    for arm in ARMS:
        root = _arm_root(exp, arm)
        ab._mirror_shared_into_arm(root, arm, manifest_stub, prod_datasets)

        # Inherit the source arm's replay generations read-only.
        for k in range(start_global, start_global + from_depth):
            src_dir = os.path.join(source_exp, args.source_arm, "datasets", f"iter{k}")
            dst_dir = os.path.join(root, "datasets", f"iter{k}")
            if not os.path.isdir(src_dir):
                raise SystemExit(f"missing inherited replay dir datasets/iter{k}")
            if not ab._junction_dir(dst_dir, src_dir):
                raise SystemExit(f"cannot inherit replay dir datasets/iter{k}")

        # Seed the branch input checkpoint (hardlink of the verified anchor).
        seed = os.path.join(root, "model_data", f"{prefix}_iter{start_global + from_depth}.pth.tar")
        if os.path.exists(seed):
            raise SystemExit(f"seed already exists: {seed}")
        if not ab._link_file(seed, anchor_path):
            raise SystemExit("cannot seed anchor checkpoint")
        if ab._file_sha256(seed) != anchor_sha:
            raise SystemExit("seeded anchor checkpoint failed hash verification")

        verification = rac.materialize_arm_config(
            root,
            base_settings,
            overlays[arm],
            arm,
            EXPECTED_TRAINING[arm],
            code_revision=ab._git_sha(),
        )

        inherited = []
        for d in range(1, from_depth + 1):
            entry = dict(src["by_depth"][d])
            entry["verified"] = True
            entry["inherited_from"] = {
                "experiment": source_exp.replace("\\", "/"),
                "arm": args.source_arm,
                "source_depth": d,
                "source_output_sha256": src["by_depth"][d].get("output_checkpoint_sha256"),
            }
            inherited.append(entry)

        arm_manifest = {
            "arm_id": arm,
            "arm_role": arm,
            "knob": KNOB[arm],
            "sampling": ab._sampling_audit(KNOB[arm]),
            "root": root.replace("\\", "/"),
            "anchor_sha256": anchor_sha,
            "replay_overlay_sha256": verification["overlay_sha256"],
            "resolved_settings_sha256": verification["resolved_settings_sha256"],
            "replay_training": EXPECTED_TRAINING[arm],
            "depths": inherited,
            "inherited_depths": from_depth,
            "created_at_utc": _now(),
        }
        ab._write_json_atomic(os.path.join(root, "arm_manifest.json"), arm_manifest)
        arm_records[arm] = {
            "root": root,
            "overlay": overlays[arm],
            "expected_training": EXPECTED_TRAINING[arm],
            "overlay_sha256": verification["overlay_sha256"],
            "resolved_settings_sha256": verification["resolved_settings_sha256"],
        }

    # Control/candidate config diff must differ only in allowed replay fields.
    control_resolved = rac.resolve_settings(base_settings, overlays[CONTROL])
    candidate_resolved = rac.resolve_settings(base_settings, overlays[CANDIDATE])
    diff = rac.config_diff(control_resolved, candidate_resolved)
    if not diff["only_allowed"]:
        raise SystemExit(f"control/candidate config differ in non-replay fields: {diff['diffs']}")

    manifest = {
        "schema_version": "replay_horizon_experiment_manifest_v1",
        "run_id": args.run_id,
        "experiment_id": f"replay_horizon_{args.run_id}",
        "created_at_utc": _now(),
        "git_sha": ab._git_sha(),
        "settings_sha256": ab._file_sha256(os.path.join(ROOT, "settings.json")),
        "report_kind": "replay_horizon",
        "anchor": anchor,
        "recipe": {**manifest_stub["recipe"], "inherited_depths": from_depth},
        "arms": {arm: {"role": arm, "expected_training": EXPECTED_TRAINING[arm],
                       "overlay_sha256": arm_records[arm]["overlay_sha256"],
                       "resolved_settings_sha256": arm_records[arm]["resolved_settings_sha256"]} for arm in ARMS},
        "single_changed_variable": "replay configuration (legacy vs generation-aware)",
        "replay_generation_count_semantics": "TOTAL generation directories including the newest",
        "observability": {
            "gradient_audit": {
                "required": True,
                "env": f"{ab.GRADIENT_AUDIT_ENV}=1",
                "per_arm_paths": {a: p.replace("\\", "/") for a, p in ab._gradient_audit_paths(exp, arms=ARMS).items()},
                "schema": ab.GRADIENT_AUDIT_SCHEMA,
                "driver_owned": True,
            },
        },
        "config_diff": diff,
        "diagnostics_replay_contribution": bool(getattr(args, "diagnostics_replay_contribution", False)),
        "input_manifest": inputs_manifest,
        "c20_input_integrity_caveat": (
            "Inherited from the audited c20 lineage: the original c20 solved_val input tree "
            "has a preserved metadata/mtime verification warning; historical content identity "
            "is unresolved. This experiment did not modify those inputs; conclusions are "
            "conditional on the recorded c20 lineage and manifest evidence."
        ),
        "state": "PREPARED",
    }
    ab._write_json_atomic(os.path.join(exp, "experiment_manifest.json"), manifest)
    ab._write_json_atomic(os.path.join(exp, "inputs_manifest.json"), inputs_manifest)
    ab._write_json_atomic(os.path.join(exp, "config_diff_allowlist.json"), diff)
    ab._append_history(exp, "prepared", {"from_exp": source_exp, "from_depth": from_depth, "depths": depths})
    ab._write_state_cache(exp, "PREPARED", {"anchor_sha256": anchor_sha})
    print(
        json.dumps(
            {"experiment": exp, "anchor_sha256": anchor_sha, "config_diff_only_allowed": diff["only_allowed"]},
            indent=2,
        )
    )
    return 0


def _verify(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = ab._read_json(os.path.join(exp, "experiment_manifest.json"))
    if manifest is None:
        raise SystemExit(f"manifest not found: {exp}")
    diffs = []

    # Per-arm config identity.
    for arm in ARMS:
        rec = (manifest.get("arms") or {}).get(arm) or {}
        diffs += rac.verify_arm_config(
            _arm_root(exp, arm),
            arm,
            rec.get("overlay_sha256"),
            rec.get("resolved_settings_sha256"),
        )

    # Declared diagnostics overlay must match the resolved arm settings.
    want_diag = bool(manifest.get("diagnostics_replay_contribution"))
    for arm in ARMS:
        res = rac.load_json(os.path.join(_arm_root(exp, arm), "resolved_settings.json"))
        got = bool((res.get("diagnostics") or {}).get("replay_contribution_enabled", False))
        if got != want_diag:
            diffs.append(f"{arm}: diagnostics.replay_contribution_enabled={got} != declared {want_diag}")

    # Config diff must remain only-allowed; read the overlays actually
    # materialized on disk so diagnostics overlays are reflected.
    base_settings = ab._read_json(os.path.join(ROOT, "settings.json"))
    disk_overlays = {
        arm: rac.load_json(os.path.join(_arm_root(exp, arm), "replay_overlay.json")) for arm in ARMS
    }
    diff = rac.config_diff(
        rac.resolve_settings(base_settings, disk_overlays[CONTROL]),
        rac.resolve_settings(base_settings, disk_overlays[CANDIDATE]),
    )
    if not diff["only_allowed"]:
        diffs.append(f"config diff contains non-allowed fields: {diff['diffs']}")

    # Anchor identity.
    anchor = manifest.get("anchor") or {}
    ap = anchor.get("path", "")
    if not ap or not os.path.exists(ap):
        diffs.append("anchor checkpoint missing")
    elif ab._file_sha256(ap) != anchor.get("sha256"):
        diffs.append("anchor checkpoint hash changed")
    if manifest.get("settings_sha256") != ab._file_sha256(os.path.join(ROOT, "settings.json")):
        diffs.append("production settings.json changed since prepare")

    # Inputs frozen by THIS experiment (contains the current solved_val meta; the
    # pre-existing c20 warning lives in the c20 manifest and is not touched).
    diffs += ab._verify_inputs_unchanged(manifest, os.path.join(ROOT, "datasets"))

    if diffs:
        for d in diffs:
            print(f"[replay-ab verify] FAIL: {d}")
        return 1
    print("[replay-ab verify] OK — per-arm configs, anchor, inputs, and production verified")
    return 0


def _pending(exp: str, depths: int, from_depth: int) -> list:
    pending = []
    for d in range(from_depth + 1, depths + 1):
        for arm in ARMS:
            if ab._max_verified_depth(exp, arm) < d:
                pending.append((arm, d))
    return pending


def _status(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = ab._read_json(os.path.join(exp, "experiment_manifest.json"))
    if manifest is None:
        raise SystemExit(f"manifest not found: {exp}")
    depths = int(manifest["recipe"]["depths"])
    from_depth = int(manifest["recipe"].get("inherited_depths", 0))
    for arm in ARMS:
        print(f"{arm}: verified depth {ab._max_verified_depth(exp, arm)}/{depths}")
    pending = _pending(exp, depths, from_depth)
    print(f"pending: {len(pending)} steps -> {pending}")
    return 0


def _write_isolation_failure(exp: str, diffs: list) -> None:
    payload = {
        "classification": "ARTIFACT_OUTPUT_ISOLATION_FAILURE",
        "hard_stop": "Replay-contribution output isolation failed before any worker/trainer start",
        "generated_utc": _now(),
        "experiment": exp.replace("\\", "/"),
        "diffs": list(diffs),
        "action": "No self-play, training, checkpoint write, or diagnostics write was started.",
    }
    out_dir = os.path.join(exp, "extension_c20")
    os.makedirs(out_dir, exist_ok=True)
    ab._write_json_atomic(os.path.join(out_dir, "ARTIFACT_OUTPUT_ISOLATION_FAILURE.json"), payload)
    lines = [
        "# ARTIFACT_OUTPUT_ISOLATION_FAILURE",
        "",
        f"Generated (UTC): {payload['generated_utc']}",
        "",
        "Diffs:",
        "",
    ]
    lines += [f"- {d}" for d in diffs] or ["- (none)"]
    lines += ["", "No worker/trainer was started. Evidence preserved.", ""]
    with open(os.path.join(out_dir, "ARTIFACT_OUTPUT_ISOLATION_FAILURE.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _run(args) -> int:
    """Execute pending depths. REQUIRES separate explicit user approval to invoke."""
    exp = os.path.abspath(args.exp)
    manifest = ab._read_json(os.path.join(exp, "experiment_manifest.json"))
    if manifest is None:
        raise SystemExit(f"manifest not found: {exp}")

    vdiffs = []
    for arm in ARMS:
        rec = (manifest.get("arms") or {}).get(arm) or {}
        vdiffs += rac.verify_arm_config(
            _arm_root(exp, arm), arm, rec.get("overlay_sha256"), rec.get("resolved_settings_sha256")
        )
    if vdiffs:
        for d in vdiffs:
            ab._log(f"CONFIG VERIFY FAIL: {d}")
        return 1

    # Arm-isolated replay-contribution output preflight (fail closed before any worker).
    contribution_on = bool(manifest.get("diagnostics_replay_contribution"))
    arm_extra_env = {}
    if contribution_on:
        experiment_id = manifest.get("experiment_id")
        run_id = manifest.get("run_id")
        code_rev = manifest.get("git_sha")
        arms_info = {}
        for arm in ARMS:
            rec = (manifest.get("arms") or {}).get(arm) or {}
            arm_root = _arm_root(exp, arm)
            arms_info[arm] = {
                "arm_root": arm_root,
                "out_root": iso.arm_output_root(arm_root),
                "identity": {
                    "experiment_id": experiment_id,
                    "run_id": run_id,
                    "code_revision": code_rev,
                    "resolved_settings_hash": rec.get("resolved_settings_sha256"),
                    "replay_overlay_hash": rec.get("overlay_sha256"),
                },
            }
        iso_diffs = iso.validate_isolation(
            {a: {"arm_root": v["arm_root"], "out_root": v["out_root"]} for a, v in arms_info.items()},
            ROOT,
        )
        if iso_diffs:
            _write_isolation_failure(exp, iso_diffs)
            for d in iso_diffs:
                ab._log(f"OUTPUT ISOLATION FAIL: {d}")
            return 1
        for arm, v in arms_info.items():
            try:
                iso.prepare_arm_output(arm, arm, v["arm_root"], v["identity"])
            except (OSError, RuntimeError) as exc:
                _write_isolation_failure(exp, [f"{arm}: {exc}"])
                ab._log(f"OUTPUT ISOLATION FAIL: {arm}: {exc}")
                return 1
            arm_extra_env[arm] = iso.env_for_arm(arm, arm, v["arm_root"], v["identity"])
        ab._append_history(
            exp,
            "replay_contribution_isolation_ok",
            {"out_roots": {a: arm_extra_env[a][iso.ENV_OUT] for a in ARMS}},
        )

    audit_mode = ab._resolve_audit_mode(manifest, "required")
    audit_paths = ab._gradient_audit_paths(exp, arms=ARMS)
    env_by_arm = {a: ab._arm_child_env(a, os.environ, "required", audit_paths[a], knob=0) for a in ARMS}
    pdiffs = ab._preflight_gradient_audit(env_by_arm, audit_paths, arms=ARMS)
    if pdiffs:
        ab._append_history(exp, "gradient_audit_preflight_failed", {"diffs": pdiffs})
        ab._write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": pdiffs})
        ab._write_gradient_audit_failure(exp, "FAILED_MISSING_GRADIENT_AUDIT", pdiffs)
        for d in pdiffs:
            ab._log(f"GRADIENT-AUDIT PREFLIGHT FAIL: {d}")
        return 1

    depths = int(manifest["recipe"]["depths"])
    from_depth = int(manifest["recipe"].get("inherited_depths", 0))
    start_global = int(manifest["recipe"]["start_global"])
    prefix = ab._checkpoint_prefix()
    anchor = manifest["anchor"]

    pending = _pending(exp, depths, from_depth)
    if not pending:
        ab._log("all depths verified — nothing to run")
        ab._write_state_cache(exp, "FINAL_EVALUATION_READY")
        return 0

    ab._write_state_cache(exp, "RUNNING_DEPTH", {"pending": pending})
    for arm, depth in pending:
        global_iter = start_global + depth - 1
        root = _arm_root(exp, arm)
        ab._log(f"=== {arm} depth {depth} (global iteration {global_iter}) ===")
        ab._check_arm_write_roots(exp, root, global_iter)
        info = ab._run_one_depth(
            exp, arm, depth, global_iter, anchor, manifest["recipe"],
            audit_mode=audit_mode, audit_path=audit_paths[arm], knob=0,
            extra_env=arm_extra_env.get(arm),
        )
        if info["exit_code"] != 0:
            ab._append_history(exp, "depth_failed_run", {"arm": arm, "depth": depth, "info": info})
            ab._write_state_cache(exp, "INTERRUPTED_RECOVERABLE", {"arm": arm, "depth": depth})
            return 1
        try:
            verified = ab._verify_depth(exp, arm, depth, global_iter, prefix)
        except RuntimeError as exc:
            ab._append_history(exp, "depth_verification_failed", {"arm": arm, "depth": depth, "error": str(exc)})
            ab._write_state_cache(exp, "FAILED_LINEAGE", {"arm": arm, "depth": depth, "error": str(exc)})
            return 1
        quick = ab._quick_production_check(manifest)
        if quick:
            ab._write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": quick})
            return 1
        arm_m = ab._load_arm_manifest(exp, arm)
        arm_m.setdefault("depths", [])
        verified["verified"] = True
        arm_m["depths"] = [d for d in arm_m["depths"] if int(d["depth"]) != depth] + [verified]
        ab._save_arm_manifest(exp, arm, arm_m)
        ab._append_history(
            exp,
            "depth_verified",
            {"arm": arm, "depth": depth, "sha": verified["output_checkpoint_sha256"][:12]},
        )
        if contribution_on:
            # Post-pipeline immutable manifest binding the OUTPUT checkpoint
            # (the in-train telemetry only carries PENDING).
            rec = (manifest.get("arms") or {}).get(arm) or {}
            out_root = iso.arm_output_root(root)
            try:
                iso.write_final_iteration_manifest(
                    out_root,
                    global_iter,
                    {
                        "experiment_id": manifest.get("experiment_id"),
                        "run_id": manifest.get("run_id"),
                        "arm_id": arm,
                        "arm_role": arm,
                        "arm_root": iso.resolve(root),
                        "physical_output_root": iso.resolve(out_root),
                        "code_revision": manifest.get("git_sha"),
                        "resolved_settings_hash": rec.get("resolved_settings_sha256"),
                        "replay_overlay_hash": rec.get("overlay_sha256"),
                        "source_input_manifest_hash": _source_input_manifest_hash(manifest),
                        "checkpoint_input_hash": verified.get("input_checkpoint_sha256"),
                        "checkpoint_output_hash": verified.get("output_checkpoint_sha256"),
                        "checkpoint_write_status": "WRITTEN",
                        "diagnostics_schema_version": _replay_schema_version(),
                        "iteration_completion_status": "COMPLETED_VERIFIED",
                    },
                )
            except (OSError, ValueError, RuntimeError) as exc:
                ab._append_history(
                    exp,
                    "final_manifest_failed",
                    {"arm": arm, "depth": depth, "error": str(exc)},
                )
                ab._write_state_cache(exp, "FAILED_PRECONDITION", {"arm": arm, "depth": depth})
                return 1
            ab._append_history(
                exp,
                "final_iteration_manifest_written",
                {"arm": arm, "depth": depth},
            )
        if all(ab._max_verified_depth(exp, a) >= depth for a in ARMS):
            gate = ab._paired_depth_audit_gate(exp, depth, global_iter, prefix, audit_mode, arms=ARMS)
            if gate:
                ab._write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": gate})
                ab._write_gradient_audit_failure(exp, "FAILED_MISSING_GRADIENT_AUDIT", gate)
                return 1
            ab._append_history(exp, "paired_audit_gate_ok", {"depth": depth})

    ab._append_history(exp, "run_verified", {})
    ab._write_state_cache(exp, "FINAL_EVALUATION_READY")
    ab._log("all depths verified — ready for evaluation (separate approval required)")
    return 0


def _eval(args) -> int:
    """Pre-registered endpoint evaluation for the replay-horizon experiment.

    Reuses the frozen book corpus and paired-bootstrap methodology
    (10,000 resamples, seed 7) from ``tools/run_positions_ab_eval`` with the
    control/candidate arm names. The primary endpoint is paired full-corpus
    labeled-book value; won/lost classes are reported separately.
    """
    import random
    import statistics

    from tools import run_positions_ab_eval as ev
    from tools.validate_book import score_corpus

    exp = os.path.abspath(args.exp)
    manifest = ab._read_json(os.path.join(exp, "experiment_manifest.json"))
    if manifest is None:
        raise SystemExit(f"manifest not found: {exp}")
    depths = int(manifest["recipe"]["depths"])
    control = ev._arm_final(exp, CONTROL, depths)
    candidate = ev._arm_final(exp, CANDIDATE, depths)
    positions = int(args.positions)
    seed = int(args.seed)

    book = ev._book_accounting(
        candidate["output_checkpoint_path"],
        control["output_checkpoint_path"],
        ev.BOOK_CORPUS_PATH,
        positions,
        seed,
    )

    res_c, _ = score_corpus(candidate["output_checkpoint_path"], reads=0, positions=positions, seed=seed)
    res_b, _ = score_corpus(control["output_checkpoint_path"], reads=0, positions=positions, seed=seed)
    by_c = {r["fen"]: r for r in res_c}
    by_b = {r["fen"]: r for r in res_b}
    target = {"won": 1.0, "lost": -1.0, "draw": 0.0}

    def _correct(r):
        t = target.get(r.get("classification"))
        if t is None:
            return None
        if t == 0.0:
            return abs(r["value"]) < 0.1
        return t * r["value"] > 0

    def _paired(classes=None):
        diffs = []
        for fen, rc in by_c.items():
            rb = by_b.get(fen)
            if rb is None:
                continue
            if classes and rc.get("classification") not in classes:
                continue
            cc, cb = _correct(rc), _correct(rb)
            if cc is None or cb is None:
                continue
            diffs.append(int(cc) - int(cb))
        if not diffs:
            return {"n": 0, "mean_delta_candidate_minus_control": None, "bootstrap_95_ci": None}
        rng = random.Random(seed)
        boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(ev.BOOTSTRAP_RESAMPLES))
        return {
            "n": len(diffs),
            "mean_delta_candidate_minus_control": round(statistics.fmean(diffs), 4),
            "bootstrap_95_ci": [round(boots[50], 4), round(boots[ev.BOOTSTRAP_RESAMPLES - 51], 4)],
        }

    report = {
        "schema": "replay_horizon_evaluation_v1",
        "run_id": manifest["run_id"],
        "evaluated_at_utc": _now(),
        "anchor_sha256": manifest["anchor"]["sha256"],
        "control": {"path": control["output_checkpoint_path"], "sha256": control["output_checkpoint_sha256"]},
        "candidate": {"path": candidate["output_checkpoint_path"], "sha256": candidate["output_checkpoint_sha256"]},
        "primary_endpoint": "paired_full_corpus_labeled_book_value",
        "book_paired_bootstrap": book,
        "class_stratified_paired": {
            "overall": _paired(None),
            "won_class": _paired({"won"}),
            "lost_class": _paired({"lost"}),
        },
        "method": {"positions": positions, "seed": seed, "resamples": ev.BOOTSTRAP_RESAMPLES, "paired_per_fen": True},
        "c20_input_integrity_caveat": manifest.get("c20_input_integrity_caveat")
        or "c20 solved_val metadata/mtime warning preserved; content identity unresolved",
    }
    out_dir = os.path.join(exp, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    ab._write_json_atomic(os.path.join(out_dir, "replay_horizon_evaluation.json"), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--run-id", required=True)
    p.add_argument(
        "--exp-root",
        default=None,
        help="explicit scratch experiment directory (overrides the derived path)",
    )
    p.add_argument("--from-exp", default=DEFAULT_SOURCE_EXP)
    p.add_argument("--source-arm", default=DEFAULT_SOURCE_ARM)
    p.add_argument("--from-depth", type=int, default=20)
    p.add_argument("--depths", type=int, default=30)
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--max-positions", type=int, default=None)
    p.add_argument("--anchor-sha", default=None)
    p.add_argument(
        "--diagnostics-replay-contribution",
        action="store_true",
        help="add the behavior-neutral diagnostics.replay_contribution_enabled overlay to both arms (validation runs)",
    )

    v = sub.add_parser("verify")
    v.add_argument("--exp", required=True)

    s = sub.add_parser("status")
    s.add_argument("--exp", required=True)

    r = sub.add_parser("run")
    r.add_argument("--exp", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--exp", required=True)
    e.add_argument("--positions", type=int, default=3363)
    e.add_argument("--seed", type=int, default=7)

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        return _prepare(args)
    if args.cmd == "verify":
        return _verify(args)
    if args.cmd == "status":
        return _status(args)
    if args.cmd == "run":
        return _run(args)
    if args.cmd == "eval":
        return _eval(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
