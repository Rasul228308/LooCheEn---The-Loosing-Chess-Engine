"""Arm-isolated output-root resolution and fail-closed validation.

Replay-contribution telemetry must never be written under a junctioned
``<arm-root>/diagnostics`` (which resolves to the shared repository diagnostics)
or to any directory shared between arms. The experiment-arm driver must inject an
explicit per-arm root via ``BETACHESS_REPLAY_CONTRIBUTION_OUT`` and validate
isolation before any worker/trainer starts.

This module is pure/testable except for the explicit ``prepare_arm_output``
filesystem helper.
"""

from __future__ import annotations

import json
import os

CONTRIBUTION_SUBDIR = "replay_contribution"
ENV_OUT = "BETACHESS_REPLAY_CONTRIBUTION_OUT"
ENV_ARM_ID = "BETACHESS_ARM_ID"
ENV_ARM_ROLE = "BETACHESS_ARM_ROLE"
ENV_ARM_ROOT = "BETACHESS_ARM_ROOT"
ENV_EXPERIMENT_ID = "BETACHESS_EXPERIMENT_ID"
ENV_RUN_ID = "BETACHESS_RUN_ID"
ENV_CODE_REV = "BETACHESS_CODE_REV"
ENV_RESOLVED_HASH = "BETACHESS_RESOLVED_SETTINGS_HASH"
ENV_OVERLAY_HASH = "BETACHESS_REPLAY_OVERLAY_HASH"

REQUIRED_META_KEYS = (
    "schema_version",
    "experiment_id",
    "run_id",
    "arm_id",
    "arm_role",
    "arm_root",
    "physical_output_root",
    "iteration",
    "code_revision",
    "resolved_settings_hash",
    "replay_overlay_hash",
    "checkpoint_input_hash",
    "checkpoint_output_hash",
)


def arm_output_root(arm_root: str) -> str:
    """The physical, arm-owned contribution root: <physical-arm-root>/replay_contribution."""
    return os.path.join(arm_root, CONTRIBUTION_SUBDIR)


def resolve(p: str) -> str:
    return os.path.realpath(os.path.abspath(p))


def validate_isolation(arms: dict, repo_root: str) -> list:
    """Return diffs; empty means every arm output root is validly isolated.

    ``arms`` maps arm_id -> {"arm_root": str, "out_root": str}.
    """
    diffs = []
    repo_diag = resolve(os.path.join(repo_root, "diagnostics"))
    resolved = {}
    for arm_id, info in arms.items():
        arm_root = info["arm_root"]
        out_root = info["out_root"]
        if not out_root:
            diffs.append(f"{arm_id}: missing output root")
            continue
        r_out = resolve(out_root)
        r_arm = resolve(arm_root)
        resolved[arm_id] = r_out
        if not (r_out == r_arm or r_out.startswith(r_arm + os.sep)):
            diffs.append(f"{arm_id}: output root {r_out} escapes physical arm root {r_arm}")
        if r_out == repo_diag or r_out.startswith(repo_diag + os.sep):
            diffs.append(f"{arm_id}: output root resolves under shared repository diagnostics")
        if os.path.islink(out_root) or os.path.islink(arm_root):
            diffs.append(f"{arm_id}: output/arm root is a link/junction")
        # must not resolve into another arm's root
        for other, other_root in (
            (o, resolve(i["arm_root"])) for o, i in arms.items() if o != arm_id
        ):
            if r_out == other_root or r_out.startswith(other_root + os.sep):
                diffs.append(f"{arm_id}: output root resolves under arm {other}")
    if len(set(resolved.values())) != len(resolved):
        diffs.append("arm output roots are not distinct after resolve")
    return diffs


def _writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".isolation_probe")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def _write_json_atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def prepare_arm_output(arm_id: str, arm_role: str, arm_root: str, identity: dict) -> dict:
    """Create + stamp one arm's output root with a fresh manifest; return its record.

    Does not validate isolation (call ``validate_isolation`` first).
    """
    out_root = arm_output_root(arm_root)
    os.makedirs(out_root, exist_ok=True)
    if not _writable(out_root):
        raise OSError(f"output root not writable: {out_root}")
    existing = os.path.join(out_root, "manifest.json")
    if os.path.exists(existing):
        with open(existing, encoding="utf-8") as f:
            try:
                prev = json.load(f)
            except ValueError:
                prev = {}
        for key in ("experiment_id", "run_id", "arm_id"):
            if prev.get(key) not in (None, identity.get(key)):
                raise RuntimeError(
                    f"incompatible existing output manifest at {existing}: {key} "
                    f"{prev.get(key)!r} != {identity.get(key)!r}"
                )
    manifest = {
        "schema_version": "replay_contribution_output_manifest_v1",
        "arm_id": arm_id,
        "arm_role": arm_role,
        "arm_root": resolve(arm_root).replace("\\", "/"),
        "physical_output_root": resolve(out_root).replace("\\", "/"),
        **{k: identity.get(k) for k in ("experiment_id", "run_id", "code_revision",
                                        "resolved_settings_hash", "replay_overlay_hash")},
    }
    _write_json_atomic(existing, manifest)
    return {"arm_id": arm_id, "arm_role": arm_role, "arm_root": resolve(arm_root),
            "out_root": resolve(out_root), "manifest": manifest}


FINAL_MANIFEST_REQUIRED = (
    "iteration",
    "experiment_id",
    "run_id",
    "arm_id",
    "arm_role",
    "arm_root",
    "physical_output_root",
    "code_revision",
    "resolved_settings_hash",
    "replay_overlay_hash",
    "source_input_manifest_hash",
    "checkpoint_input_hash",
    "checkpoint_output_hash",
    "checkpoint_write_status",
    "diagnostics_schema_version",
    "iteration_completion_status",
)


def final_manifest_path(out_root: str, iteration: int) -> str:
    return os.path.join(out_root, f"iter{int(iteration)}", "final_iteration_manifest.json")


def write_final_iteration_manifest(out_root: str, iteration: int, fields: dict) -> str:
    """Write the immutable post-pipeline manifest binding the OUTPUT checkpoint.

    Telemetry written during training carries ``checkpoint_output_hash =
    PENDING`` (the file does not exist yet). This manifest is created only after
    the pipeline has written and hashed the output checkpoint, and it refuses to
    overwrite an existing manifest with different content.
    """
    path = final_manifest_path(out_root, iteration)
    payload = {
        "schema_version": "replay_contribution_final_iteration_manifest_v1",
        "iteration": int(iteration),
        **fields,
    }
    missing = [k for k in FINAL_MANIFEST_REQUIRED if payload.get(k) in (None, "")]
    if missing:
        raise ValueError(f"final iteration manifest missing required fields: {missing}")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
        if prev != payload:
            raise RuntimeError(f"refusing to overwrite existing final manifest: {path}")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_json_atomic(path, payload)
    return path


def env_for_arm(arm_id: str, arm_role: str, arm_root: str, identity: dict) -> dict:
    """The exact environment additions injected into a child arm process."""
    return {
        ENV_OUT: arm_output_root(arm_root),
        ENV_ARM_ID: arm_id,
        ENV_ARM_ROLE: arm_role,
        ENV_ARM_ROOT: resolve(arm_root),
        ENV_EXPERIMENT_ID: str(identity.get("experiment_id") or ""),
        ENV_RUN_ID: str(identity.get("run_id") or ""),
        ENV_CODE_REV: str(identity.get("code_revision") or ""),
        ENV_RESOLVED_HASH: str(identity.get("resolved_settings_hash") or ""),
        ENV_OVERLAY_HASH: str(identity.get("replay_overlay_hash") or ""),
    }
