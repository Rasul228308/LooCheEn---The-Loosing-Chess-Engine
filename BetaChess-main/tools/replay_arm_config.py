"""Immutable per-arm replay configuration overlays for the replay-horizon AB runner.

The base ``settings.json`` is read-only and identical across arms. Each arm gets
a small overlay containing ONLY replay keys; the resolved settings are
materialized as the arm's own ``settings.json`` (a fresh file, never an in-place
write through a hardlink), hashed, and recorded in the arm manifest. The runner
fails closed if a resolved configuration, its hash, or the control/candidate
config diff does not match what was declared.

Pure functions plus explicit filesystem helpers; no training side effects.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os

REPLAY_ALLOWED_FIELDS = frozenset(
    {
        "replay_generation_aware",
        "replay_recent_generation_count",
        "replay_per_generation_positions",
        "replay_hard_max_positions",
        "replay_selection_seed",
        "replay_allow_above_hard_max",
        "replay_generation_fallback_legacy",
        "max_replay_positions",
    }
)

# Behavior-neutral diagnostics keys that may differ in an isolated scratch root
# (e.g. the instrumentation-validation run). These change NO training semantics.
DIAGNOSTICS_ALLOWED_FIELDS = frozenset(
    {
        "replay_contribution_enabled",
    }
)

CONTROL_ROLE = "control"
CANDIDATE_ROLE = "candidate"
ARM_ROLES = (CONTROL_ROLE, CANDIDATE_ROLE)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def hash_obj(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def flatten(obj, prefix: str = "") -> dict:
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        flat[prefix] = obj
    return flat


def validate_overlay(overlay: dict, role: str) -> dict:
    """Return the overlay's training block; raise on anything outside replay keys."""
    if not isinstance(overlay, dict):
        raise ValueError("overlay must be a JSON object")
    extra_sections = set(overlay) - {"training", "diagnostics"}
    if extra_sections:
        raise ValueError(
            f"overlay may only contain 'training'/'diagnostics'; found extra sections {sorted(extra_sections)}"
        )
    tr = overlay.get("training", {})
    if not isinstance(tr, dict):
        raise ValueError("overlay.training must be an object")
    extra = set(tr) - REPLAY_ALLOWED_FIELDS
    if extra:
        raise ValueError(f"overlay.training contains non-replay fields: {sorted(extra)}")
    dg = overlay.get("diagnostics", {})
    if not isinstance(dg, dict):
        raise ValueError("overlay.diagnostics must be an object")
    extra_dg = set(dg) - DIAGNOSTICS_ALLOWED_FIELDS
    if extra_dg:
        raise ValueError(f"overlay.diagnostics contains non-approved fields: {sorted(extra_dg)}")
    if role == CONTROL_ROLE and tr.get("replay_generation_aware", False) is True:
        raise ValueError("control overlay must not enable generation-aware replay")
    if role == CANDIDATE_ROLE and tr.get("replay_generation_aware") is not True:
        raise ValueError("candidate overlay must enable generation-aware replay")
    return tr


def resolve_settings(base_settings: dict, overlay: dict) -> dict:
    """Deep-copy base and apply the overlay's replay + diagnostics keys."""
    resolved = copy.deepcopy(base_settings)
    resolved.setdefault("training", {})
    resolved["training"].update(overlay.get("training", {}))
    resolved.setdefault("diagnostics", {})
    resolved["diagnostics"].update(overlay.get("diagnostics", {}))
    return resolved


def verify_role(role: str, resolved_training: dict, expected: dict) -> list:
    """Return diffs where the resolved training block violates the declared role."""
    diffs = []
    if role == CONTROL_ROLE and resolved_training.get("replay_generation_aware", False):
        diffs.append("control.enabled must be false")
    for key, want in expected.items():
        got = resolved_training.get(key)
        if got != want:
            diffs.append(f"{role}.{key}={got!r} != expected {want!r}")
    return diffs


def config_diff(
    control_resolved: dict,
    candidate_resolved: dict,
    allowlist=REPLAY_ALLOWED_FIELDS | DIAGNOSTICS_ALLOWED_FIELDS,
) -> dict:
    """Field-level diff between two resolved configs.

    ``only_allowed`` is true only when every differing leaf is an allowed replay
    or approved-diagnostics field.
    """
    fc = flatten(control_resolved)
    fk = flatten(candidate_resolved)
    diffs = []
    for key in sorted(set(fc) | set(fk)):
        if fc.get(key) == fk.get(key):
            continue
        leaf = key.split(".")[-1]
        diffs.append(
            {
                "field": key,
                "control": fc.get(key),
                "candidate": fk.get(key),
                "allowed": leaf in allowlist,
            }
        )
    return {"only_allowed": all(d["allowed"] for d in diffs), "diffs": diffs}


def materialize_arm_config(
    arm_root: str,
    base_settings: dict,
    overlay: dict,
    role: str,
    expected_training: dict,
    code_revision: str | None = None,
) -> dict:
    """Write overlay/resolved/verification artifacts and the arm's live settings.json.

    The arm's ``settings.json`` is written with ``os.replace`` so a hardlink to
    production (created by mirroring) is replaced by a new inode; production is
    never written through.
    """
    tr = validate_overlay(overlay, role)
    resolved = resolve_settings(base_settings, overlay)
    role_diffs = verify_role(role, resolved.get("training", {}), expected_training)
    if role_diffs:
        raise ValueError("resolved role mismatch: " + "; ".join(role_diffs))
    base_vs_resolved = config_diff(base_settings, resolved)
    if not base_vs_resolved["only_allowed"]:
        raise ValueError(f"overlay changed non-approved fields vs base: {base_vs_resolved['diffs']}")

    os.makedirs(arm_root, exist_ok=True)
    overlay_path = os.path.join(arm_root, "replay_overlay.json")
    resolved_path = os.path.join(arm_root, "resolved_settings.json")
    allow_path = os.path.join(arm_root, "config_diff_allowlist.json")
    ver_dir = os.path.join(arm_root, "verification")

    write_json_atomic(overlay_path, overlay)
    write_json_atomic(resolved_path, resolved)
    write_json_atomic(
        allow_path,
        {
            "role": role,
            "allowed_fields": sorted(REPLAY_ALLOWED_FIELDS | DIAGNOSTICS_ALLOWED_FIELDS),
            "note": "arms/base may differ only in these replay or approved-diagnostics fields",
        },
    )

    base_sha = hash_obj(base_settings)
    overlay_sha = hash_file(overlay_path)
    resolved_sha = hash_file(resolved_path)

    # Materialize the live arm settings as a fresh file (never in-place through a link).
    live_path = os.path.join(arm_root, "settings.json")
    write_json_atomic(live_path, resolved)
    live_sha = hash_file(live_path)
    if live_sha != resolved_sha:
        raise RuntimeError("live arm settings.json hash != resolved settings hash")

    verification = {
        "role": role,
        "base_settings_sha256": base_sha,
        "overlay_sha256": overlay_sha,
        "resolved_settings_sha256": resolved_sha,
        "live_settings_sha256": live_sha,
        "code_revision": code_revision,
        "replay_fields": tr,
        "diagnostics_fields": overlay.get("diagnostics", {}),
        "base_vs_resolved_diff": base_vs_resolved,
        "checks": {
            "overlay_only_approved_fields": True,
            "role_expected_training_match": True,
            "live_settings_matches_resolved": True,
            "production_settings_not_written": True,
        },
    }
    write_json_atomic(os.path.join(ver_dir, f"{role}_config_verification.json"), verification)
    return verification


def verify_arm_config(arm_root: str, role: str, expected_overlay_sha: str, expected_resolved_sha: str) -> list:
    """Fail-closed verification of an arm's materialized configuration."""
    diffs = []
    overlay_path = os.path.join(arm_root, "replay_overlay.json")
    resolved_path = os.path.join(arm_root, "resolved_settings.json")
    live_path = os.path.join(arm_root, "settings.json")
    for p in (overlay_path, resolved_path, live_path):
        if not os.path.exists(p):
            diffs.append(f"missing {os.path.relpath(p, arm_root)}")
    if diffs:
        return diffs
    overlay = load_json(overlay_path)
    if hash_file(overlay_path) != expected_overlay_sha:
        diffs.append(f"{role}: overlay hash mismatch")
    if hash_file(resolved_path) != expected_resolved_sha:
        diffs.append(f"{role}: resolved settings hash mismatch")
    try:
        validate_overlay(overlay, role)
    except ValueError as exc:
        diffs.append(f"{role}: {exc}")
    if hash_file(live_path) != expected_resolved_sha:
        diffs.append(f"{role}: live settings.json does not match resolved settings")
    return diffs
