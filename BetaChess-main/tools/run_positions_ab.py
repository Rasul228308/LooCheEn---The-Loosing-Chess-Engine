#!/usr/bin/env python
"""Serial, depth-interleaved, isolated-arm A/B driver — position sampling.

Runs the approved ``max_positions_per_game`` experiment (SKILL.state form):

  - ONE common content-addressed anchor (sha256-verified copy) seeds both arms.
  - Two independent arm roots (control = all plies, candidate = 40/game via
    BETACHESS_MAX_POSITIONS_PER_GAME env injected per subprocess) never read or
    write each other's artifacts.
  - Exactly one GPU pipeline process at a time, interleaved by branch depth:
      control-d1, sample40-d1, control-d2, sample40-d2, ... depth N.
  - Production state (repo training_checkpoint.json, model_data, datasets,
    *_dashboard.jsonl) is NEVER touched; arm roots live under
    ``experiments/position_sampling_ab_<run_id>/`` and mirror shared read-only
    data through junctions/hardlinks captured at a frozen input manifest.
  - Every depth is verified from EVIDENCE (checkpoint hashes, lifecycle rows,
    training_checkpoint advance) before its state transition is recorded.
    ``execution_state.json`` is a reconstructible coordination cache only —
    never the source of experimental truth.

The immutable skill spec + structured execution state live in
``experiment_manifest.json`` / ``arm_manifest.json``; see the approved plan.

Usage:
  python tools/run_positions_ab.py prepare --base-ckpt model_data/current_net_b8c128_iter236.pth.tar [--run-id ...]
  python tools/run_positions_ab.py run [--exp experiments/position_sampling_ab_<id>] [--depths 5]
  python tools/run_positions_ab.py eval [--exp ...]
  python tools/run_positions_ab.py status [--exp ...]
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)  # make `import beta_chess/tools.*` work when run as a script

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")

EXP_BASE = os.path.join(ROOT, "experiments")

DEFAULT_START_GLOBAL = 236      # branch-depth 1 = global iteration index 236
DEFAULT_DEPTHS = 5
DEFAULT_GAMES = 1000
DEFAULT_MAX_POSITIONS = 250000
DEPTH_TIMEOUT_S = 120 * 60      # single-depth hard limit (incl. the depth-5 SPRT)
DEPTH_WARN_S = 60 * 60

CONTROL = "control_all_positions"
CANDIDATE = "sample40_evenly_spaced"
ARMS = [CONTROL, CANDIDATE]
ARM_ORDER = [CONTROL, CANDIDATE]  # interleave within each depth in this order
ARM_KNOB = {CONTROL: 0, CANDIDATE: 40}

# P4 audited-extension gradient audit (driver-owned; see protocols/p4_*).
GRADIENT_AUDIT_ENV = "BETACHESS_GRADIENT_AUDIT"
GRADIENT_AUDIT_OUT_ENV = "BETACHESS_GRADIENT_AUDIT_OUT"
GRADIENT_AUDIT_SCHEMA = "gradient_audit_v1"
AUDIT_MODES = ("inherit", "required", "off")

# Authoritative experiment-control state machine (approved plan).
STATES = [
    "PLANNED",
    "ANCHOR_COPIED",
    "ANCHOR_HASH_VERIFIED",
    "INPUT_MANIFEST_FROZEN",
    "CONTROL_READY",
    "SAMPLE40_READY",
    "RUNNING_DEPTH",
    "FINAL_EVALUATION_READY",
    "FINAL_EVALUATION_VERIFIED",
    "REPORT_GENERATED",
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

# Production artifacts the arm roots must OWN (real files/dirs), never mirror.
ARM_OWN_DIRS = {
    "datasets",
    "model_data",
    "logs",
    "runs",
    "eval_pgns",
    "experiments",
    "__pycache__",
    ".git",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".trunk",
    ".github",
}
ARM_OWN_FILE_SUFFIXES = (".jsonl", ".log", ".png", ".jpg", ".pdf")
ARM_OWN_FILE_NAMES = {"training_checkpoint.json"}

HUMAN_SOURCE_SUBDIR = "human_antichess_strict"


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _log(msg: str) -> None:
    print(f"[ab] {msg}")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None


def _write_json_atomic(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Windows filesystem mirroring (junctions for dirs, hardlinks for files)
# ---------------------------------------------------------------------------


def _junction_dir(link: str, target: str) -> bool:
    """Create a directory junction (link -> target). Returns True on success."""
    if os.path.exists(link) or os.path.islink(link):
        return True
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if os.name == "nt":
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", link, target],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            _log(f"junction failed {link} -> {target}: {res.stderr.strip()}")
            return False
        return True
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError as exc:
        _log(f"symlink failed {link} -> {target}: {exc}")
        return False


def _link_file(link: str, source: str) -> bool:
    """Hardlink a file into an arm root (fallback: byte copy)."""
    if os.path.exists(link):
        return True
    os.makedirs(os.path.dirname(link), exist_ok=True)
    try:
        os.link(source, link)
        return True
    except OSError:
        try:
            shutil.copyfile(source, link)
            return True
        except OSError as exc:
            _log(f"file mirror failed {link} <- {source}: {exc}")
            return False


# ---------------------------------------------------------------------------
# Anchor + manifests
# ---------------------------------------------------------------------------


def _make_anchor(args) -> dict:
    from beta_chess.checkpoint import anchor_existing_checkpoint, verify_checkpoint_sha256

    source = os.path.abspath(args.base_ckpt)
    if not os.path.exists(source):
        raise SystemExit(f"base checkpoint not found: {source}")
    name = args.anchor_name or f"possampling_ab_{args.run_id}_anchor"
    entry = anchor_existing_checkpoint(source, name, role="position_sampling_ab_common_anchor", verify=True)
    anchor_path = os.path.abspath(entry["path"])
    if not verify_checkpoint_sha256(anchor_path, entry["sha256"], tag="anchor"):
        raise SystemExit("anchor post-write verification failed — aborting")
    return {
        "name": name,
        "source_checkpoint_path": source.replace("\\", "/"),
        # Absolute on purpose: the pipeline subprocess runs with CWD = the ARM
        # ROOT, so a ROOT-relative anchor path would resolve against the wrong
        # directory and fail the fail-closed pinned-baseline check.
        "path": anchor_path.replace("\\", "/"),
        "sha256": entry["sha256"],
        "size_bytes": entry.get("size_bytes"),
        "role": entry.get("role"),
    }


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _settings_sha() -> str:
    return _file_sha256(os.path.join(ROOT, "settings.json"))


def _exp_dir(run_id: str) -> str:
    return os.path.join(EXP_BASE, f"position_sampling_ab_{run_id}")


def _exp_manifest_path(exp: str) -> str:
    return os.path.join(exp, "experiment_manifest.json")


def _arm_manifest_path(exp: str, arm_id: str) -> str:
    return os.path.join(exp, arm_id, "arm_manifest.json")


def _arm_root_path(exp: str, arm_id: str) -> str:
    return os.path.join(exp, arm_id)


def _state_cache_path(exp: str) -> str:
    return os.path.join(exp, "state", "execution_state.json")


def _history_path(exp: str) -> str:
    return os.path.join(exp, "history.jsonl")


def _append_history(exp: str, event: str, detail: dict | None = None) -> None:
    with open(_history_path(exp), "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": _now_utc(), "event": event, **(detail or {})}, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Frozen external-source input manifest + arm scaffolding
# ---------------------------------------------------------------------------


def _scan_immediate_meta(dirpath: str) -> dict:
    """Quick integrity fingerprint of a directory's IMMEDIATE regular files.

    Deliberately non-recursive (shard directories hold their files flat) so the
    snapshot/verify cycle is cheap. Tuple hash covers name + size + mtime, so
    ANY write through a junction (new sentinel, overwrite, rename) is detected.
    """
    count = 0
    total_bytes = 0
    parts = []
    if os.path.isdir(dirpath):
        with os.scandir(dirpath) as it:
            for e in it:
                if e.is_file():
                    count += 1
                    try:
                        st = e.stat()
                    except OSError:
                        continue
                    total_bytes += st.st_size
                    parts.append(f"{e.name}\t{st.st_size}\t{st.st_mtime_ns}")
    parts.sort()
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", "surrogateescape"))
    return {"file_count": count, "total_bytes": total_bytes, "meta_sha256": h.hexdigest()}


def _freeze_input_manifest(prod_datasets: str) -> dict:
    """Snapshot which production datasets entries the arms may read.

    Both arms are built from THIS snapshot so an externally changed pool cannot
    make the branches see different inputs. Junctioned directories are read-only
    in the arms; ``human_antichess_strict`` is mirrored file-by-file with the
    frozen ``_shard_state.json`` copied so each arm advances its OWN window.
    Per-file sha256 (human pool) and per-directory fingerprints (junctions) are
    recorded so ``verify`` can prove nothing behind a junction/hardlink changed.
    """
    entries = sorted(os.listdir(prod_datasets)) if os.path.isdir(prod_datasets) else []
    dirs = [e for e in entries if os.path.isdir(os.path.join(prod_datasets, e))]
    human_src = os.path.join(prod_datasets, HUMAN_SOURCE_SUBDIR)
    human_files = []
    human_file_hashes = []
    human_state_sha = None
    if os.path.isdir(human_src):
        human_files = sorted(
            f for f in os.listdir(human_src)
            if f.lower().endswith((".npz", ".pkl")) and os.path.isfile(os.path.join(human_src, f))
        )
        for fname in human_files:
            fpath = os.path.join(human_src, fname)
            human_file_hashes.append(
                {"name": fname, "sha256": _file_sha256(fpath), "size": os.path.getsize(fpath)}
            )
        state_path = os.path.join(human_src, "_shard_state.json")
        if os.path.exists(state_path):
            human_state_sha = _file_sha256(state_path)
    junction_meta = []
    for name in dirs:
        if name == HUMAN_SOURCE_SUBDIR:
            continue
        junction_meta.append({"name": name, **_scan_immediate_meta(os.path.join(prod_datasets, name))})
    book_corpus = os.path.join(prod_datasets, "watkins", "book_positions.jsonl")
    return {
        "production_datasets": prod_datasets.replace("\\", "/"),
        "junction_dirs": dirs,
        "junction_dir_meta": junction_meta,
        "human_source_subdir": HUMAN_SOURCE_SUBDIR,
        "human_shard_files": human_files,
        "human_shard_hashes": human_file_hashes,
        "human_shard_count": len(human_files),
        "human_shard_state_sha256": human_state_sha,
        "book_corpus_sha256": _file_sha256(book_corpus) if os.path.exists(book_corpus) else None,
        "frozen_at_utc": _now_utc(),
    }


def _production_snapshot() -> dict:
    """Integrity snapshot of the PRODUCTION root (must never be mutated).

    Covers training_checkpoint.json, every top-level JSONL/dashboard/log the
    pipeline writes, settings.json, and the live iteration checkpoints in
    model_data/. Compare with ``verify`` before/after the experiment: a drift is
    an unaccounted production mutation and invalidates the A/B.
    """
    top_files = {}
    for name in sorted(os.listdir(ROOT)):
        path = os.path.join(ROOT, name)
        if not os.path.isfile(path):
            continue
        if name == "training_checkpoint.json" or name.endswith(ARM_OWN_FILE_SUFFIXES):
            top_files[name] = {"sha256": _file_sha256(path), "size": os.path.getsize(path)}
    model_iters = {}
    model_dir = os.path.join(ROOT, "model_data")
    if os.path.isdir(model_dir):
        for name in sorted(os.listdir(model_dir)):
            if name.startswith("current_net_") and name.endswith(".pth.tar"):
                p = os.path.join(model_dir, name)
                model_iters[name] = {"sha256": _file_sha256(p), "size": os.path.getsize(p)}
    settings = os.path.join(ROOT, "settings.json")
    ckpt = os.path.join(ROOT, "training_checkpoint.json")
    return {
        "settings_sha256": _file_sha256(settings) if os.path.exists(settings) else None,
        "training_checkpoint_sha256": _file_sha256(ckpt) if os.path.exists(ckpt) else None,
        "top_files": top_files,
        "model_iter_checkpoints": model_iters,
        "captured_at_utc": _now_utc(),
    }


def _snapshot_diffs(expected: dict, actual: dict, prefix: str) -> list[str]:
    """Compare two integrity snapshots; return human-readable differences."""
    diffs = []
    for key in ("settings_sha256", "training_checkpoint_sha256"):
        if expected.get(key) != actual.get(key):
            diffs.append(f"{prefix}:{key} changed {str(expected.get(key))[:12]} -> {str(actual.get(key))[:12]}")
    for bucket, src, dst in (
        ("top_files", expected.get("top_files", {}), actual.get("top_files", {})),
        (
            "model_iter_checkpoints",
            expected.get("model_iter_checkpoints", {}),
            actual.get("model_iter_checkpoints", {}),
        ),
    ):
        if set(src) != set(dst):
            diffs.append(f"{prefix}:{bucket} file set changed")
            continue
        for name in src:
            if src[name].get("sha256") != dst[name].get("sha256"):
                diffs.append(f"{prefix}:{bucket}:{name} content changed")
    return diffs


def _verify_production_untouched(manifest: dict) -> list[str]:
    """Recompute the production snapshot and diff against the frozen one."""
    expected = manifest.get("production_snapshot") or {}
    if not expected:
        return ["no production_snapshot recorded — run prepare with the guard enabled"]
    return _snapshot_diffs(expected, _production_snapshot(), "PROD")


def _verify_inputs_unchanged(manifest: dict, prod_datasets: str) -> list[str]:
    """Prove every frozen input (junction dirs + human shards) is byte-identical."""
    fm = manifest.get("input_manifest") or {}
    if not fm:
        return ["no input_manifest recorded"]
    diffs = []
    human_src = os.path.join(prod_datasets, HUMAN_SOURCE_SUBDIR)
    for rec in fm.get("human_shard_hashes", []):
        p = os.path.join(human_src, rec["name"])
        if not os.path.exists(p):
            diffs.append(f"INPUT:human:{rec['name']} missing")
        elif _file_sha256(p) != rec["sha256"]:
            diffs.append(f"INPUT:human:{rec['name']} hash changed")
    state_path = os.path.join(human_src, "_shard_state.json")
    if fm.get("human_shard_state_sha256") and (
        not os.path.exists(state_path) or _file_sha256(state_path) != fm["human_shard_state_sha256"]
    ):
        diffs.append("INPUT:human:_shard_state.json changed (production window advanced during the A/B)")
    for rec in fm.get("junction_dir_meta", []):
        actual = _scan_immediate_meta(os.path.join(prod_datasets, rec["name"]))
        for key in ("file_count", "total_bytes", "meta_sha256"):
            if actual.get(key) != rec.get(key):
                diffs.append(f"INPUT:dir:{rec['name']}:{key} changed")
                break
    return diffs


def _check_arm_write_roots(exp: str, arm_root: str, global_iter: int) -> None:
    """Refuse to start a depth if any writable path resolves outside the arm.

    os.path.realpath resolves junctions, so an output path that points through a
    junction into production (or another arm, or the source tree) is caught here
    instead of silently writing behind the link.
    """
    exp_real = os.path.realpath(exp)
    arm_real = os.path.realpath(arm_root)
    if not arm_real.startswith(exp_real + os.sep):
        raise SystemExit(f"FAILED_PRECONDITION: arm root {arm_root} escapes experiment {exp}")
    for sub in ("model_data", "datasets"):
        real = os.path.realpath(os.path.join(arm_root, sub))
        if not real.startswith(arm_real + os.sep):
            raise SystemExit(f"FAILED_PRECONDITION: writable dir {sub} resolves outside arm root: {real}")
    iter_dir = os.path.join(arm_root, "datasets", f"iter{global_iter}")
    real_iter = os.path.realpath(iter_dir)
    if real_iter.startswith(os.path.realpath(ROOT) + os.sep) and not real_iter.startswith(arm_real + os.sep):
        raise SystemExit(
            f"FAILED_PRECONDITION: this iteration's write dir {iter_dir} resolves into the production tree"
        )


def _quick_production_check(manifest: dict) -> list[str]:
    """Cheap per-depth mutation guard: settings + checkpoint + top-level files.

    Only names/sizes/sha of the small production JSONLs are re-checked here; the
    full input-shard verification runs in ``verify`` and before FINAL_EVALUATION_READY.
    """
    expected = manifest.get("production_snapshot") or {}
    top = {}
    for name in (expected.get("top_files") or {}):
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            top[name] = None
        else:
            top[name] = {"sha256": _file_sha256(path), "size": os.path.getsize(path)}
    return _snapshot_diffs(expected, {**expected, "top_files": top}, "PROD-QUICK")


def _mirror_shared_into_arm(arm: str, arm_id: str, manifest: dict, prod_datasets: str) -> None:
    """Mirror the shared code tree + frozen read-only datasets into an arm root.

    Shared inputs are junctions/hardlinks (never copies) so they cannot be
    mutated by the arm; only arm-local ``datasets/iter{N}`` and ``model_data``
    are writable.
    """
    arm_datasets = os.path.join(arm, "datasets")
    os.makedirs(arm, exist_ok=True)
    os.makedirs(arm_datasets, exist_ok=True)
    os.makedirs(os.path.join(arm, "model_data"), exist_ok=True)

    # 1) Mirror the shared source/config tree (code + data are read-only in the
    # arm; python resolves --pinned-baseline/config from the shared settings).
    for name in sorted(os.listdir(ROOT)):
        src = os.path.join(ROOT, name)
        dst = os.path.join(arm, name)
        if name in ARM_OWN_DIRS:
            continue
        if not os.path.exists(dst):
            if os.path.isdir(src):
                if not _junction_dir(dst, src):
                    raise SystemExit(f"cannot junction {name} into {arm}")
            elif name in ARM_OWN_FILE_NAMES or name.endswith(ARM_OWN_FILE_SUFFIXES):
                continue
            else:
                if not _link_file(dst, src):
                    raise SystemExit(f"cannot mirror file {name} into {arm}")

    # 2) datasets mirrors from the frozen input manifest.
    fm = manifest["input_manifest"]
    for entry in fm["junction_dirs"]:
        if entry == HUMAN_SOURCE_SUBDIR:
            continue
        src = os.path.join(prod_datasets, entry)
        dst = os.path.join(arm_datasets, entry)
        if os.path.isdir(src) and not _junction_dir(dst, src):
            raise SystemExit(f"cannot junction dataset {entry} into arm {arm_id}")
    human_dst = os.path.join(arm_datasets, HUMAN_SOURCE_SUBDIR)
    human_src = os.path.join(prod_datasets, HUMAN_SOURCE_SUBDIR)
    os.makedirs(human_dst, exist_ok=True)
    for fname in fm["human_shard_files"]:
        if not _link_file(os.path.join(human_dst, fname), os.path.join(human_src, fname)):
            raise SystemExit(f"cannot mirror human shard {fname} into arm {arm_id}")
    if os.path.exists(os.path.join(human_src, "_shard_state.json")):
        shutil.copyfile(
            os.path.join(human_src, "_shard_state.json"),
            os.path.join(human_dst, "_shard_state.json"),
        )


def _build_arm_root(exp: str, arm_id: str, manifest: dict, anchor: dict, prod_datasets: str) -> None:
    """Create one arm's isolated run root under the experiment.

    Only ``datasets/iter{new}``, ``model_data/``, and arm-local JSONLs/logs are
    written here; all shared inputs come from the frozen input manifest and are
    read-only (junctions/hardlinks).
    """
    arm = _arm_root_path(exp, arm_id)
    _mirror_shared_into_arm(arm, arm_id, manifest, prod_datasets)

    # Seed the branch input checkpoint: iter{start_global} == anchor bytes.
    prefix = _checkpoint_prefix()
    seed_file = os.path.join(arm, "model_data", f"{prefix}_iter{manifest['recipe']['start_global']}.pth.tar")
    if not os.path.exists(seed_file):
        shutil.copyfile(anchor["path"], seed_file)
        if _file_sha256(seed_file) != anchor["sha256"]:
            raise SystemExit(f"seed checkpoint copy for {arm_id} failed hash verification")

    _write_json_atomic(
        _arm_manifest_path(exp, arm_id),
        {
            "arm_id": arm_id,
            "anchor_sha256": anchor["sha256"],
            "knob": ARM_KNOB[arm_id],
            "mode": "all_plies" if ARM_KNOB[arm_id] == 0 else "evenly_spaced_v1",
            "sampling": _sampling_audit(ARM_KNOB[arm_id]),
            "root": arm.replace("\\", "/"),
            "depths": [],
            "created_at_utc": _now_utc(),
        },
    )
    _log(f"arm root built: {arm_id} ({arm})")


def _build_extension_arm_root(
    exp: str,
    arm_id: str,
    manifest: dict,
    src_exp: str,
    src_entry: dict,
    start_global: int,
    from_depth: int,
) -> None:
    """Build one arm root for an audited extension from inherited c1-c10 evidence.

    The c10 output checkpoint is hardlinked (immutable, byte-identical) and the
    c1-c10 replay dataset directories are junctioned read-only. Only c11+ data
    is ever written beneath the new root; forensic post-c10 artifacts are never
    referenced.
    """
    arm = _arm_root_path(exp, arm_id)
    src_arm = _arm_root_path(src_exp, arm_id)
    prefix = _checkpoint_prefix()
    seed_iter = start_global + from_depth
    c10 = src_entry["c10"]
    c10_path = c10["output_checkpoint_path"]
    c10_sha = c10["output_checkpoint_sha256"]
    if _file_sha256(c10_path) != c10_sha:
        raise SystemExit(f"[{arm_id}] source c10 checkpoint hash mismatch — refusing to extend")

    _mirror_shared_into_arm(arm, arm_id, manifest, os.path.join(ROOT, "datasets"))

    # Seed the branch input checkpoint with the verified c10 output (hardlink).
    seed_file = os.path.join(arm, "model_data", f"{prefix}_iter{seed_iter}.pth.tar")
    if os.path.exists(seed_file):
        raise SystemExit(f"[{arm_id}] extension seed already exists: {seed_file}")
    if not _link_file(seed_file, c10_path):
        raise SystemExit(f"[{arm_id}] cannot inherit c10 checkpoint")
    if _file_sha256(seed_file) != c10_sha:
        raise SystemExit(f"[{arm_id}] inherited c10 checkpoint failed hash verification")

    # Inherit c1-c10 replay dataset dirs read-only (junction to source arm).
    for k in range(start_global, seed_iter):
        src_dir = os.path.join(src_arm, "datasets", f"iter{k}")
        dst_dir = os.path.join(arm, "datasets", f"iter{k}")
        if not os.path.isdir(src_dir):
            raise SystemExit(f"[{arm_id}] missing inherited replay dir datasets/iter{k}")
        if not _junction_dir(dst_dir, src_dir):
            raise SystemExit(f"[{arm_id}] cannot inherit replay dir datasets/iter{k}")

    # Copy c1-c10 lifecycle rows only (never hardlink: the new run appends here).
    src_life = os.path.join(src_arm, "training_lifecycle.jsonl")
    dst_life = os.path.join(arm, "training_lifecycle.jsonl")
    kept = []
    if os.path.exists(src_life):
        with open(src_life, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if int(rec.get("iteration", -1)) < seed_iter:
                    kept.append(line)
    with open(dst_life, "w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")

    _write_json_atomic(
        os.path.join(arm, "training_checkpoint.json"),
        {"last_completed_iteration": seed_iter - 1, "status": "completed"},
    )

    inherited = []
    for d in range(1, from_depth + 1):
        entry = src_entry["verified_by_depth"][d]
        inherited.append(
            {
                **entry,
                "verified": True,
                "inherited_from": {
                    "experiment": src_exp.replace("\\", "/"),
                    "arm": arm_id,
                    "source_depth": d,
                    "source_output_sha256": entry.get("output_checkpoint_sha256"),
                },
            }
        )
    _write_json_atomic(
        _arm_manifest_path(exp, arm_id),
        {
            "arm_id": arm_id,
            "anchor_sha256": manifest["anchor"]["sha256"],
            "knob": ARM_KNOB[arm_id],
            "mode": "all_plies" if ARM_KNOB[arm_id] == 0 else "evenly_spaced_v1",
            "sampling": _sampling_audit(ARM_KNOB[arm_id]),
            "root": arm.replace("\\", "/"),
            "depths": inherited,
            "inherited_depths": from_depth,
            "created_at_utc": _now_utc(),
        },
    )
    _log(f"extension arm root built: {arm_id} ({arm}) seeded at iter{seed_iter}")


def _checkpoint_prefix() -> str:
    from config import load_config

    t = load_config().training
    return f"current_net_b{t.num_residual_blocks}c{t.conv_channels}"


def _sampling_audit(knob: int) -> dict:
    """Immutable sampling-identity audit for arm/experiment records.

    Uses the implementation constants from ``search.mcts`` so a future refactor
    of the selector cannot silently change what a recorded result means while
    leaving ``max_positions_per_game`` untouched. ``enabled=False`` with limit 0
    means the all-rows production path (never evenly-spaced sampling).
    """
    from search.mcts import POSITION_SAMPLING_MODE, POSITION_SAMPLING_VERSION

    knob = int(knob)
    return {
        "enabled": knob > 0,
        "positions_per_game_limit": knob,
        "position_sampling_mode": POSITION_SAMPLING_MODE if knob > 0 else "all_plies",
        "position_sampling_algorithm_version": POSITION_SAMPLING_VERSION,
        "retains_all_rows_when_zero": knob == 0,
    }


def _checkpoint_file(arm: str, iteration: int, prefix: str) -> str:
    return os.path.join(arm, "model_data", f"{prefix}_iter{iteration}.pth.tar")


# ---------------------------------------------------------------------------
# Driver-owned gradient audit (P4 audited extension): env, paths, preflight
# ---------------------------------------------------------------------------


def _gradient_audit_paths(exp: str, arms=None) -> dict:
    """Deterministic, distinct per-arm audit sinks: <exp>/<arm>/gradient_audit.jsonl."""
    return {arm: os.path.join(_arm_root_path(exp, arm), "gradient_audit.jsonl") for arm in (arms or ARM_ORDER)}


def _arm_child_env(
    arm_id: str,
    base_env: dict,
    audit_mode: str,
    audit_path: str | None = None,
    knob: int | None = None,
    extra_env: dict | None = None,
) -> dict:
    """Build the exact environment a child pipeline process receives for one arm.

    In ``required`` mode the driver itself injects audit enablement and the
    per-arm sink (a base value of "0"/malformed is overridden, never trusted).
    In ``off`` mode audit is explicitly disabled and no sink is required.
    ``knob`` defaults to the sampling A/B knob for the arm id; callers running a
    non-sampling experiment (e.g. the replay-horizon runner) pass it explicitly.
    """
    env = dict(base_env)
    if knob is None:
        knob = ARM_KNOB[arm_id]
    env["BETACHESS_MAX_POSITIONS_PER_GAME"] = str(knob)
    if audit_mode == "required":
        if not audit_path:
            raise ValueError("audit_path is required when audit_mode == 'required'")
        env[GRADIENT_AUDIT_ENV] = "1"
        env[GRADIENT_AUDIT_OUT_ENV] = audit_path
    else:
        env[GRADIENT_AUDIT_ENV] = "0"
        env.pop(GRADIENT_AUDIT_OUT_ENV, None)
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


_PREFLIGHT_SNIPPET = r"""
import json, os, sys
res = {"ok": False, "reasons": []}
try:
    from beta_chess import gradient_audit as ga
    if not ga.enabled():
        res["reasons"].append("gradient_audit.enabled() is false")
except Exception as exc:
    res["reasons"].append("gradient_audit import failed: %s" % (exc,))
try:
    import beta_chess.trainer as tr
    if not bool(getattr(tr, "_GRADIENT_AUDIT_ENABLED", False)):
        res["reasons"].append("trainer._GRADIENT_AUDIT_ENABLED is false")
except Exception as exc:
    res["reasons"].append("trainer import failed: %s" % (exc,))
out = os.environ.get("BETACHESS_GRADIENT_AUDIT_OUT")
res["audit_out"] = out
if not out:
    res["reasons"].append("BETACHESS_GRADIENT_AUDIT_OUT missing")
else:
    parent = os.path.dirname(os.path.abspath(out))
    try:
        os.makedirs(parent, exist_ok=True)
        probe = os.path.join(parent, ".gradient_audit_preflight_probe")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        res["writable"] = True
    except Exception as exc:
        res["writable"] = False
        res["reasons"].append("audit sink not writable: %s" % (exc,))
res["ok"] = not res["reasons"]
print(json.dumps(res))
sys.exit(0 if res["ok"] else 3)
"""


def _default_preflight_runner(python_exe: str, env: dict) -> dict:
    proc = subprocess.run(
        [python_exe, "-c", _PREFLIGHT_SNIPPET],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    parsed = None
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            break
        except ValueError:
            continue
    if parsed is None:
        err = proc.stderr.strip()[:200]
        return {"ok": False, "reasons": [f"preflight produced no JSON (rc={proc.returncode}): {err}"]}
    return parsed


def _preflight_gradient_audit(
    env_by_arm: dict,
    paths: dict,
    python_exe: str | None = None,
    runner=None,
    arms=None,
) -> list:
    """Validate the EXACT child environment in a fresh subprocess, per arm.

    Returns a list of human-readable diffs (empty == pass). ``runner`` is an
    injection seam for tests: ``runner(python_exe, env) -> dict``.
    """
    diffs = []
    abspaths = [os.path.abspath(p) for p in paths.values()]
    if len(set(abspaths)) != len(abspaths):
        diffs.append("gradient-audit output paths are not distinct across arms")
    python_exe = python_exe or sys.executable
    run = runner or (lambda exe, env: _default_preflight_runner(exe, env))
    for arm_id in (arms or ARM_ORDER):
        env = env_by_arm.get(arm_id)
        if env is None:
            diffs.append(f"{arm_id}: no child environment provided")
            continue
        result = run(python_exe, env)
        if not isinstance(result, dict):
            diffs.append(f"{arm_id}: preflight runner returned no result")
            continue
        if not result.get("ok"):
            reasons = result.get("reasons") or ["unknown preflight failure"]
            diffs.append(f"{arm_id}: " + "; ".join(str(r) for r in reasons))
        expected = os.path.abspath(paths[arm_id]).replace("\\", "/")
        actual = (result.get("audit_out") or "")
        if actual and os.path.abspath(actual).replace("\\", "/") != expected:
            diffs.append(f"{arm_id}: child audit_out {actual!r} != expected {expected!r}")
    return diffs


def _resolve_audit_mode(manifest: dict, requested: str) -> str:
    """Resolve the effective audit mode without changing legacy `run` behavior.

    Legacy experiments (no ``observability.gradient_audit.required``) default to
    ``off``. The audited extension declares ``required: true`` in its manifest,
    so a plain ``run`` enforces audit automatically and ``--gradient-audit off``
    is refused on it (fail closed).
    """
    declared = bool(((manifest.get("observability") or {}).get("gradient_audit") or {}).get("required"))
    if requested == "required":
        return "required"
    if requested == "off":
        if declared:
            raise SystemExit(
                "FAILED_PRECONDITION: this experiment declares gradient audit required; "
                "--gradient-audit off is refused (fail closed)"
            )
        return "off"
    return "required" if declared else "off"


def _write_gradient_audit_failure(exp: str, kind: str, diffs: list, detail: dict | None = None) -> None:
    """Fail-closed report for a missing/failed gradient-audit prerequisite."""
    payload = {
        "classification": kind,
        "hard_stop": "Gradient-audit prerequisite failed before any worker launch",
        "generated_utc": _now_utc(),
        "experiment": exp.replace("\\", "/"),
        "diffs": list(diffs),
        "detail": detail or {},
        "action": "No self-play or training process was launched. Evidence preserved.",
    }
    out_dir = os.path.join(exp, "extension_c20")
    os.makedirs(out_dir, exist_ok=True)
    _write_json_atomic(os.path.join(out_dir, f"{kind}.json"), payload)
    lines = [
        f"# {kind}",
        "",
        f"Generated (UTC): {payload['generated_utc']}",
        "",
        "Gradient-audit prerequisite failed before any worker launch.",
        "",
        "## Diffs",
        "",
    ]
    lines += [f"- {d}" for d in diffs] or ["- (none recorded)"]
    lines += ["", "No self-play or training process was launched. Evidence preserved.", ""]
    with open(os.path.join(out_dir, f"{kind}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _audit_records_for_iteration(path: str, global_iter: int) -> list:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if int(rec.get("iteration", -1)) == int(global_iter):
                rows.append(rec)
    return rows


def _paired_depth_audit_gate(exp: str, depth: int, global_iter: int, prefix: str, audit_mode: str, arms=None) -> list:
    """Automatic paired-depth observability gate (runs after both arms).

    Verifies, for BOTH arms at this depth: lineage is already checked by
    ``_verify_depth``; the gradient-audit sink contains new valid records for
    the depth iteration (in required mode); the sampling ledger and replay
    provenance exist; and production remains unchanged. Returns diffs.
    """
    diffs = []
    arms = arms or ARM_ORDER
    audit_paths = _gradient_audit_paths(exp, arms=arms)
    for arm_id in arms:
        arm = _arm_root_path(exp, arm_id)
        if audit_mode == "required":
            rows = _audit_records_for_iteration(audit_paths[arm_id], global_iter)
            if not rows:
                diffs.append(f"{arm_id} d{depth}: no gradient_audit_v1 record for iteration {global_iter}")
            else:
                expected = os.path.abspath(audit_paths[arm_id]).replace("\\", "/")
                for rec in rows:
                    got = (rec.get("audit_out") or "")
                    if got and os.path.abspath(got).replace("\\", "/") != expected:
                        diffs.append(f"{arm_id} d{depth}: audit record audit_out mismatch ({got})")
                        break
                    if rec.get("schema") != GRADIENT_AUDIT_SCHEMA:
                        diffs.append(f"{arm_id} d{depth}: audit record schema != {GRADIENT_AUDIT_SCHEMA}")
                        break
        iter_dir = os.path.join(arm, "datasets", f"iter{global_iter}")
        ledgers = []
        if os.path.isdir(iter_dir):
            ledgers = [
                f for f in os.listdir(iter_dir)
                if f.startswith("_sampling_ledger") and f.endswith(".jsonl")
            ]
        if not ledgers:
            diffs.append(f"{arm_id} d{depth}: sampling ledger missing under datasets/iter{global_iter}")
        prov = os.path.join(iter_dir, "_replay_provenance_sources.jsonl")
        if not os.path.exists(prov):
            diffs.append(f"{arm_id} d{depth}: replay provenance missing at datasets/iter{global_iter}")
    return diffs


# ---------------------------------------------------------------------------
# Verification (evidence first; never trust the coordination cache)
# ---------------------------------------------------------------------------


def _verify_depth(exp: str, arm_id: str, depth: int, global_iter: int, prefix: str) -> dict:
    arm = _arm_root_path(exp, arm_id)
    ckpt = _read_json(os.path.join(arm, "training_checkpoint.json"))
    if ckpt is None or int(ckpt.get("last_completed_iteration", -1)) < global_iter:
        raise RuntimeError(f"[{arm_id} d{depth}] training_checkpoint did not advance to {global_iter}")
    if str(ckpt.get("status", "")) not in ("completed", "paused"):
        _log(f"[{arm_id} d{depth}] checkpoint status = {ckpt.get('status')}")

    lifecycle = os.path.join(arm, "training_lifecycle.jsonl")
    row = None
    if os.path.exists(lifecycle):
        with open(lifecycle, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if int(r.get("iteration", -1)) == global_iter:
                    row = r
    if row is None:
        raise RuntimeError(f"[{arm_id} d{depth}] no lifecycle row for iteration {global_iter}")

    in_file = _checkpoint_file(arm, global_iter, prefix)
    out_file = _checkpoint_file(arm, global_iter + 1, prefix)
    if not os.path.exists(in_file) or not os.path.exists(out_file):
        raise RuntimeError(f"[{arm_id} d{depth}] input/output checkpoint missing for {global_iter}")
    in_sha = _file_sha256(in_file)
    out_sha = _file_sha256(out_file)
    if in_sha == out_sha:
        raise RuntimeError(f"[{arm_id} d{depth}] no-op checkpoint (input hash == output hash) — FAILED_LINEAGE")
    if not row.get("candidate_output_hash"):
        raise RuntimeError(f"[{arm_id} d{depth}] lifecycle row missing candidate_output_hash")

    return {
        "depth": depth,
        "global_iteration": global_iter,
        "input_checkpoint_path": in_file.replace("\\", "/"),
        "input_checkpoint_sha256": in_sha,
        "output_checkpoint_path": out_file.replace("\\", "/"),
        "output_checkpoint_sha256": out_sha,
        "checkpoint_advanced": True,
        "best_val_loss": row.get("best_val_loss"),
        "final_train_loss": row.get("final_train_loss"),
        "loss_finite": bool(row.get("loss_finite")),
        "promotion_status": row.get("promotion_status"),
        "verified_at_utc": _now_utc(),
    }


def _load_arm_manifest(exp: str, arm_id: str) -> dict:
    m = _read_json(_arm_manifest_path(exp, arm_id))
    if m is None:
        raise RuntimeError(f"arm manifest missing: {arm_id} — run prepare first")
    return m


def _save_arm_manifest(exp: str, arm_id: str, manifest: dict) -> None:
    _write_json_atomic(_arm_manifest_path(exp, arm_id), manifest)


def _max_verified_depth(exp: str, arm_id: str) -> int:
    m = _load_arm_manifest(exp, arm_id)
    return max((d["depth"] for d in m.get("depths", []) if d.get("verified")), default=0)


# ---------------------------------------------------------------------------
# Pipeline subprocess
# ---------------------------------------------------------------------------


def _kill_process_tree(proc: subprocess.Popen) -> None:
    import contextlib

    try:
        import psutil

        with contextlib.suppress(Exception):
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                with contextlib.suppress(Exception):
                    child.kill()
            parent.kill()
    except ImportError:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            with contextlib.suppress(Exception):
                proc.kill()
    for _ in range(20):
        if proc.poll() is not None:
            break
        time.sleep(0.5)


def _run_one_depth(
    exp: str,
    arm_id: str,
    depth: int,
    global_iter: int,
    anchor: dict,
    recipe: dict,
    audit_mode: str = "off",
    audit_path: str | None = None,
    knob: int | None = None,
    extra_env: dict | None = None,
) -> dict:
    """Run exactly one pipeline iteration in the arm root (single GPU process)."""
    arm = _arm_root_path(exp, arm_id)
    cmd = [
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
        anchor["path"],
        "--expected-baseline-sha256",
        anchor["sha256"],
    ]
    log_path = os.path.join(exp, "logs", f"{arm_id}_d{depth}_stdout.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Driver owns audit enablement: the child env is constructed here, never
    # inherited from whatever the operator's shell happened to export.
    env = _arm_child_env(arm_id, os.environ, audit_mode, audit_path, knob=knob, extra_env=extra_env)
    t0 = time.time()
    info: dict = {"exit_code": None, "timeout": False, "slowed": False, "attempts": 0}
    with open(log_path, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, cwd=arm, stdout=out, stderr=subprocess.STDOUT, env=env)
        while True:
            time.sleep(20)
            elapsed = time.time() - t0
            if proc.poll() is not None:
                break
            if not info["slowed"] and elapsed >= DEPTH_WARN_S:
                info["slowed"] = True
                _log(f"[{arm_id} d{depth}] SLOW after {elapsed / 60:.1f} min")
            if elapsed >= DEPTH_TIMEOUT_S:
                info["timeout"] = True
                _log(f"[{arm_id} d{depth}] TIMEOUT after {elapsed / 60:.1f} min — killing")
                _kill_process_tree(proc)
                break
        info["exit_code"] = proc.returncode
        info["attempts"] += 1
    info["elapsed_s"] = time.time() - t0
    info["started_at_utc"] = _now_utc()
    _log(
        f"[{arm_id} d{depth}] exit={info['exit_code']} elapsed={info['elapsed_s'] / 60:.1f}min "
        f"timeout={info['timeout']}"
    )
    return info


# ---------------------------------------------------------------------------
# Orchestration (interleaved by depth; resume recomputes state from evidence)
# ---------------------------------------------------------------------------


def _plan_pending(exp: str, depths: int) -> list[tuple[str, int]]:
    """Pending (arm, depth) steps in the approved interleaved order."""
    pending = []
    for d in range(1, depths + 1):
        for arm_id in ARM_ORDER:
            if _max_verified_depth(exp, arm_id) < d:
                pending.append((arm_id, d))
    return pending


def _write_state_cache(exp: str, state: str, detail: dict | None = None) -> None:
    _write_json_atomic(_state_cache_path(exp), {"state": state, "detail": detail or {}, "updated_at_utc": _now_utc()})


def _command_run(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp} — run prepare first")
    depths = int(args.depths or manifest["recipe"].get("depths", DEFAULT_DEPTHS))
    prefix = _checkpoint_prefix()
    start_global = int(manifest["recipe"]["start_global"])
    anchor = manifest["anchor"]

    requested = getattr(args, "gradient_audit", "inherit") or "inherit"
    audit_mode = _resolve_audit_mode(manifest, requested)

    pending = _plan_pending(exp, depths)
    if not pending:
        _log("all depths verified — nothing to run")
        _write_state_cache(exp, "FINAL_EVALUATION_READY")
        return 0

    audit_paths = _gradient_audit_paths(exp)
    if audit_mode == "required":
        # Fail closed BEFORE scheduling any worker: validate the exact child
        # environment (fresh subprocess) for both arms.
        env_by_arm = {arm: _arm_child_env(arm, os.environ, "required", audit_paths[arm]) for arm in ARM_ORDER}
        diffs = _preflight_gradient_audit(env_by_arm, audit_paths)
        if diffs:
            _append_history(exp, "gradient_audit_preflight_failed", {"diffs": diffs})
            _write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": diffs})
            _write_gradient_audit_failure(
                exp,
                "FAILED_MISSING_GRADIENT_AUDIT",
                diffs,
                {"mode": audit_mode, "paths": {a: p.replace("\\", "/") for a, p in audit_paths.items()}},
            )
            for d in diffs:
                _log(f"GRADIENT-AUDIT PREFLIGHT FAIL: {d}")
            _log("no worker launched — failing closed")
            return 1
        manifest.setdefault("observability", {})["gradient_audit"] = {
            "required": True,
            "env": f"{GRADIENT_AUDIT_ENV}=1",
            "per_arm_paths": {a: p.replace("\\", "/") for a, p in audit_paths.items()},
            "schema": GRADIENT_AUDIT_SCHEMA,
            "preflight_ok": True,
            "preflight_at_utc": _now_utc(),
        }
        _write_json_atomic(_exp_manifest_path(exp), manifest)
        audit_paths_rel = manifest["observability"]["gradient_audit"]["per_arm_paths"]
        _append_history(exp, "gradient_audit_preflight_ok", {"paths": audit_paths_rel})
    else:
        manifest.setdefault("observability", {})["gradient_audit"] = {
            "required": False,
            "enabled": False,
            "schema": GRADIENT_AUDIT_SCHEMA,
        }
        _write_json_atomic(_exp_manifest_path(exp), manifest)

    _write_state_cache(exp, "RUNNING_DEPTH", {"pending": pending, "gradient_audit": audit_mode})
    for arm_id, depth in pending:
        global_iter = start_global + depth - 1
        arm_root = _arm_root_path(exp, arm_id)
        _log(f"=== {arm_id} depth {depth} (global iteration {global_iter}) ===")
        _check_arm_write_roots(exp, arm_root, global_iter)
        info = _run_one_depth(
            exp, arm_id, depth, global_iter, anchor, manifest["recipe"],
            audit_mode=audit_mode, audit_path=audit_paths.get(arm_id),
        )
        if info["exit_code"] != 0:
            # Timeout or crash: evidence-based recovery — the arm keeps its
            # partial state and `run` is re-invoked after investigation. Only a
            # zero-exit that fails verification is a systematic FAILED_LINEAGE.
            _append_history(
                exp,
                "depth_failed_run",
                {"arm": arm_id, "depth": depth, "info": info},
            )
            _write_state_cache(
                exp,
                "INTERRUPTED_RECOVERABLE",
                {"arm": arm_id, "depth": depth, "exit_code": info["exit_code"], "timeout": info["timeout"]},
            )
            _log(
                f"depth {depth} failed (exit={info['exit_code']} timeout={info['timeout']}) — "
                f"re-run `run` after investigation"
            )
            return 1
        try:
            verified = _verify_depth(exp, arm_id, depth, global_iter, prefix)
        except RuntimeError as exc:
            _append_history(exp, "depth_verification_failed", {"arm": arm_id, "depth": depth, "error": str(exc)})
            _write_state_cache(exp, "FAILED_LINEAGE", {"arm": arm_id, "depth": depth, "error": str(exc)})
            _log(f"verification failed: {exc}")
            return 1
        # Junction/hardlink guard: a production mutation after a completed depth
        # invalidates the whole A/B — stop before scheduling the next step.
        quick_diffs = _quick_production_check(manifest)
        if quick_diffs:
            _append_history(exp, "production_mutation_detected", {"diffs": quick_diffs})
            _write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": quick_diffs})
            _log(f"PRODUCTION MUTATION DETECTED after {arm_id} d{depth}: {quick_diffs}")
            return 1
        arm_m = _load_arm_manifest(exp, arm_id)
        arm_m.setdefault("depths", [])
        verified["verified"] = True
        arm_m["depths"] = [d for d in arm_m["depths"] if int(d["depth"]) != depth] + [verified]
        _save_arm_manifest(exp, arm_id, arm_m)
        _append_history(
            exp,
            "depth_verified",
            {"arm": arm_id, "depth": depth, "sha": verified["output_checkpoint_sha256"][:12]},
        )

        # Automatic paired-depth observability gate: once BOTH arms have this
        # depth, verify audit/ledger/provenance. This replaces a human pause and
        # prevents another silent observability gap. The c11 pair is the
        # pre-registered gate; later pairs get the same check for free.
        if all(_max_verified_depth(exp, a) >= depth for a in ARM_ORDER):
            gate_diffs = _paired_depth_audit_gate(exp, depth, global_iter, prefix, audit_mode)
            if gate_diffs:
                _append_history(exp, "paired_audit_gate_failed", {"depth": depth, "diffs": gate_diffs})
                _write_state_cache(exp, "FAILED_PRECONDITION", {"depth": depth, "diffs": gate_diffs})
                _write_gradient_audit_failure(
                    exp,
                    "FAILED_MISSING_GRADIENT_AUDIT" if audit_mode == "required" else "FAILED_MISSING_DEPTH_EVIDENCE",
                    gate_diffs,
                    {"depth": depth, "global_iter": global_iter, "audit_mode": audit_mode},
                )
                for d in gate_diffs:
                    _log(f"PAIRED AUDIT GATE FAIL d{depth}: {d}")
                _log("stopping safely with evidence preserved")
                return 1
            _append_history(exp, "paired_audit_gate_ok", {"depth": depth, "global_iter": global_iter})
            _log(f"paired audit gate OK for depth {depth} (both arms)")

    # Full input + production verification before declaring the run ready for
    # the final evaluations (junction/hardlink write-through proof).
    prod_datasets = os.path.join(ROOT, "datasets")
    input_diffs = _verify_inputs_unchanged(manifest, prod_datasets)
    prod_diffs = _verify_production_untouched(manifest)
    all_diffs = input_diffs + prod_diffs
    if all_diffs:
        _append_history(exp, "final_verification_failed", {"diffs": all_diffs})
        _write_state_cache(exp, "FAILED_PRECONDITION", {"diffs": all_diffs})
        for d in all_diffs:
            _log(f"VERIFY-FAIL: {d}")
        return 1
    _append_history(exp, "run_verified", {})
    _write_state_cache(exp, "FINAL_EVALUATION_READY")
    _log("all depths verified AND inputs/production proven untouched — experiment ready for `eval`")
    return 0


# ---------------------------------------------------------------------------
# prepare / status
# ---------------------------------------------------------------------------


def _command_prepare(args) -> int:
    prod_datasets = os.path.join(ROOT, "datasets")
    if not os.path.isdir(prod_datasets):
        raise SystemExit(f"production datasets dir missing: {prod_datasets}")
    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    exp = _exp_dir(run_id)
    if os.path.exists(exp):
        raise SystemExit(f"experiment dir already exists: {exp} — resume with `run --exp` instead")
    os.makedirs(exp)

    prod_snapshot = _production_snapshot()  # frozen BEFORE any experiment write
    anchor = _make_anchor(args)
    _write_state_cache(exp, "ANCHOR_COPIED", {"anchor": anchor["path"]})
    manifest = {
        "schema_version": 3,
        "run_id": run_id,
        "experiment_id": f"position_sample_40_ab_{run_id}",
        "created_at_utc": _now_utc(),
        "git_sha": _git_sha(),
        "settings_sha256": _settings_sha(),
        "production_snapshot": prod_snapshot,
        "anchor": anchor,
        "recipe": {
            "start_global": int(args.start_global),
            "depths": int(args.depths),
            "games": int(args.games),
            "max_positions": int(args.max_positions),
            "knob_env": "BETACHESS_MAX_POSITIONS_PER_GAME",
            "arms": {
                a: {
                    "knob": k,
                    "mode": "all_plies" if k == 0 else "evenly_spaced_v1",
                    "sampling": _sampling_audit(k),
                }
                for a, k in ARM_KNOB.items()
            },
            "interleave": "control-dN, sample40-dN per depth",
            "pinned_baseline_fail_closed": True,
        },
        "input_manifest": _freeze_input_manifest(prod_datasets),
        "state": "ANCHOR_HASH_VERIFIED",
    }
    if args.confirm:
        import dataclasses

        from evaluation.confirm_contract import load_confirm_contract

        manifest["report_kind"] = "confirmation"
        manifest["confirm_contract"] = dataclasses.asdict(load_confirm_contract())
    _write_json_atomic(_exp_manifest_path(exp), manifest)

    for arm_id in ARM_ORDER:
        _build_arm_root(exp, arm_id, manifest, anchor, prod_datasets)

    manifest["state"] = "CONTROL_READY"
    _write_json_atomic(_exp_manifest_path(exp), manifest)
    _append_history(exp, "prepared", {"exp": exp, "anchor_sha256": anchor["sha256"][:16]})
    _write_state_cache(exp, "CONTROL_READY", {"exp": exp})
    _log(f"experiment prepared: {exp}")
    _log(f"anchor: {anchor['path']} sha256={anchor['sha256']}")
    return 0


def _command_extend(args) -> int:
    """Create a NEW, separately-rooted audited extension from verified c10 endpoints.

    Inherits only verified c1-c10 evidence (checkpoint hardlink + read-only
    replay-dir junctions). All post-c10 forensic artifacts are excluded. The new
    manifest declares gradient audit required, so a plain ``run`` enforces it.
    """
    src_exp = os.path.abspath(args.from_exp)
    src_manifest = _read_json(_exp_manifest_path(src_exp))
    if src_manifest is None:
        raise SystemExit(f"source experiment manifest not found at {src_exp}")
    from_depth = int(args.from_depth)
    depths = int(args.depths)
    if from_depth < 1 or depths <= from_depth:
        raise SystemExit("extend requires 1 <= --from-depth < --depths")
    start_global = int(src_manifest["recipe"]["start_global"])

    run_id = args.run_id
    exp = _exp_dir(run_id)
    if os.path.exists(exp):
        raise SystemExit(f"experiment dir already exists: {exp} — choose a new --run-id")

    expected_c10 = {
        CANDIDATE: getattr(args, "expect_sample40_c10_sha", None),
        CONTROL: getattr(args, "expect_control_c10_sha", None),
    }

    src_entries = {}
    for arm_id in ARM_ORDER:
        m = _load_arm_manifest(src_exp, arm_id)
        verified_by_depth = {int(d["depth"]): d for d in m.get("depths", []) if d.get("verified")}
        for d in range(1, from_depth + 1):
            if d not in verified_by_depth:
                raise SystemExit(f"[{arm_id}] source has no verified depth {d} — cannot extend")
        c10 = verified_by_depth[from_depth]
        ckpt = c10["output_checkpoint_path"]
        if not os.path.exists(ckpt):
            raise SystemExit(f"[{arm_id}] c10 output checkpoint missing: {ckpt}")
        actual = _file_sha256(ckpt)
        if actual != c10["output_checkpoint_sha256"]:
            raise SystemExit(f"[{arm_id}] c10 output hash mismatch vs source arm manifest")
        if expected_c10[arm_id] and actual != expected_c10[arm_id]:
            raise SystemExit(f"[{arm_id}] c10 output hash mismatch vs frozen protocol expectation")
        src_entries[arm_id] = {"c10": c10, "verified_by_depth": verified_by_depth}

    os.makedirs(exp)

    manifest = {
        "schema_version": 3,
        "run_id": run_id,
        "experiment_id": f"position_sample_40_ab_{run_id}",
        "created_at_utc": _now_utc(),
        "git_sha": _git_sha(),
        "settings_sha256": _settings_sha(),
        "production_snapshot": _production_snapshot(),
        "anchor": src_manifest["anchor"],
        "recipe": {**src_manifest["recipe"], "depths": depths},
        "input_manifest": src_manifest["input_manifest"],
        "report_kind": "audited_extension",
        "extends": {
            "source_experiment_path": src_exp.replace("\\", "/"),
            "source_experiment_id": src_manifest.get("experiment_id"),
            "source_run_id": src_manifest.get("run_id"),
            "from_depth": from_depth,
            "start_global": start_global,
            "shared_anchor_sha256": src_manifest["anchor"]["sha256"],
            "c10_endpoints": {
                arm: {
                    "output_checkpoint_path": src_entries[arm]["c10"]["output_checkpoint_path"],
                    "output_checkpoint_sha256": src_entries[arm]["c10"]["output_checkpoint_sha256"],
                }
                for arm in ARM_ORDER
            },
            "forensic_post_c10_excluded": True,
        },
        "observability": {
            "gradient_audit": {
                "required": True,
                "env": f"{GRADIENT_AUDIT_ENV}=1",
                "per_arm_paths": {a: p.replace("\\", "/") for a, p in _gradient_audit_paths(exp).items()},
                "schema": GRADIENT_AUDIT_SCHEMA,
                "driver_owned": True,
            },
            "replay_provenance": "default-on, schema replay_provenance_v1",
            "sampling_ledger": "always-on sampling_ledger_v1",
            "activation_probe": "frozen list/hash, evaluated at the final c20 checkpoint",
        },
        "state": "CONTROL_READY",
    }
    _write_json_atomic(_exp_manifest_path(exp), manifest)

    for arm_id in ARM_ORDER:
        _build_extension_arm_root(exp, arm_id, manifest, src_exp, src_entries[arm_id], start_global, from_depth)

    ext_dir = os.path.join(exp, "extension_c20")
    os.makedirs(ext_dir, exist_ok=True)
    _write_json_atomic(
        os.path.join(ext_dir, "extension_manifest.json"),
        {
            "schema": "p4_matched_control_extension_manifest_v1",
            "created_at_utc": _now_utc(),
            "extension_of": {
                "experiment_id": src_manifest.get("experiment_id"),
                "run_id": src_manifest.get("run_id"),
                "source_experiment_path": src_exp.replace("\\", "/"),
            },
            "anchor": src_manifest["anchor"],
            "depths": {
                "completed": f"c1-c{from_depth} (inherited)",
                "target_total": depths,
                "to_run": f"c{from_depth + 1}-c{depths}",
            },
            "start_global": start_global,
            "c10_endpoints": manifest["extends"]["c10_endpoints"],
            "observability": manifest["observability"],
            "gradient_audit_required": True,
            "forensic_post_c10_excluded": True,
            "protocol_ref": "protocols/p4_matched_sampling_control_extension_c20.json",
        },
    )
    _append_history(exp, "extended", {"source": src_exp, "from_depth": from_depth, "depths": depths})
    _write_state_cache(exp, "CONTROL_READY", {"exp": exp, "extended_from": src_exp})
    _log(f"audited extension prepared: {exp}")
    _log(f"inherited c1-c{from_depth} from {src_exp}; target c{depths}")
    return 0


def _command_status(args) -> int:
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    print(json.dumps({"run_id": manifest.get("run_id"), "anchor_sha256": manifest["anchor"]["sha256"][:16]}, indent=2))
    for arm_id in ARM_ORDER:
        m = _load_arm_manifest(exp, arm_id)
        print(f"{arm_id}: verified depth {_max_verified_depth(exp, arm_id)}/{manifest['recipe']['depths']}")
        for d in m.get("depths", []):
            print(
                f"  d{d['depth']} iter{d['global_iteration']} out={d.get('output_checkpoint_sha256', '')[:12]} "
                f"best_val={d.get('best_val_loss')} loss={d.get('final_train_loss')} promo={d.get('promotion_status')}"
            )
    pending = _plan_pending(exp, manifest["recipe"]["depths"])
    print(f"pending: {len(pending)} steps")
    return 0


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def _command_verify(args) -> int:
    """Full junction/hardlink/production integrity check for an experiment."""
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    prod_datasets = os.path.join(ROOT, "datasets")
    diffs = _verify_inputs_unchanged(manifest, prod_datasets) + _verify_production_untouched(manifest)
    if not diffs:
        print("[verify] OK — frozen inputs and production root are byte-identical")
        return 0
    for d in diffs:
        print(f"[verify] FAIL: {d}")
    return 1


def _command_backfill(args) -> int:
    """Retrospective DESCRIPTIVE book-accounting addendum for an experiment.

    Never rewrites the authoritative final_evaluation_report.json and never
    interprets the completed result under any pre-registered decision rule —
    the addendum is tagged ``retrospective_descriptive`` (abfull did NOT use the
    Phase-3 confirmation contract). Per-pair arena raw data was not persisted
    before Phase 2, so those fields are recorded as null with an explicit reason.
    """
    exp = os.path.abspath(args.exp)
    manifest = _read_json(_exp_manifest_path(exp))
    if manifest is None:
        raise SystemExit(f"experiment manifest not found at {exp}")
    report = _read_json(os.path.join(exp, "evaluation", "final_evaluation_report.json"))
    if report is None:
        raise SystemExit(f"final evaluation report not found for {exp}")

    corpus_path = os.path.join(ROOT, "datasets", "watkins", "book_positions.jsonl")
    from collections import Counter

    counts = Counter()
    if os.path.exists(corpus_path):
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                counts[rec.get("classification", "unknown")] += 1
    corpus_hash = None
    manifest_path = os.path.join(ROOT, "datasets", "watkins", "manifest.json")
    if os.path.exists(manifest_path):
        for entry in _read_json(manifest_path) or []:
            if isinstance(entry, dict) and entry.get("corpus") == os.path.basename(corpus_path):
                corpus_hash = entry.get("corpus_hash")
                break

    old_book = (report.get("evals") or {}).get("book_paired_bootstrap_sample40_minus_control") or {}
    addendum = {
        "report_kind": "retrospective_descriptive",
        "experiment_id": manifest.get("experiment_id"),
        "run_id": manifest.get("run_id"),
        "generated_at_utc": _now_utc(),
        "abfull_did_not_use_confirm_contract": True,
        "preregistered_confirmation_required": True,
        "book_accounting": {
            "book_corpus_hash": corpus_hash,
            "full_corpus_positions": sum(counts.values()) or None,
            "eligible_labeled_positions": sum(counts[c] for c in ("won", "lost", "draw")) or None,
            "excluded_unproven_positions": (counts.get("unproven", 0) + counts.get("contradictory", 0)) or None,
            "class_counts": dict(counts) or None,
            "candidate_scored_positions": old_book.get("n"),
            "control_scored_positions": old_book.get("n"),
            "paired_fen_set_hash": None,
            "mean_delta_candidate_minus_control": old_book.get("mean_delta_candidate_minus_control"),
            "bootstrap_95_ci": old_book.get("bootstrap_95_ci"),
            "candidate_value_accuracy": old_book.get("candidate_value_accuracy"),
            "control_value_accuracy": old_book.get("control_value_accuracy"),
            "candidate_win_top5": old_book.get("candidate_win_top5"),
            "control_win_top5": old_book.get("control_win_top5"),
        },
        "notes": [
            "retrospective and DESCRIPTIVE only; abfull did NOT use the pre-registered confirmation rule",
            "per-pair arena raw data (game_results/pair_outcomes) was not persisted before Phase 2 — "
            "pair accounting fields are unavailable for abfull and are null with this reason",
        ],
    }
    out = os.path.join(exp, "evaluation", "retrospective_accounting.json")
    _write_json_atomic(out, addendum)
    _log(f"backfill (retrospective_descriptive) -> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument(
        "--base-ckpt",
        required=True,
        help="verified resume checkpoint (e.g. current_net_b8c128_iter236.pth.tar)",
    )
    p_prep.add_argument("--run-id", default=None)
    p_prep.add_argument("--anchor-name", default=None)
    p_prep.add_argument("--start-global", type=int, default=DEFAULT_START_GLOBAL)
    p_prep.add_argument("--depths", type=int, default=DEFAULT_DEPTHS)
    p_prep.add_argument("--games", type=int, default=DEFAULT_GAMES)
    p_prep.add_argument("--max-positions", type=int, default=DEFAULT_MAX_POSITIONS)
    p_prep.add_argument(
        "--confirm",
        action="store_true",
        help="tag this experiment as the pre-registered Phase-3 CONFIRMATION replicate "
        "(freezes the settings.json confirm_* contract into the manifest; the final "
        "direct sample40-vs-control decision then uses the non-inferiority rule)",
    )

    p_run = sub.add_parser("run")
    p_run.add_argument("--exp", required=True)
    p_run.add_argument("--depths", type=int, default=None)
    p_run.add_argument(
        "--gradient-audit",
        choices=AUDIT_MODES,
        default="inherit",
        help="inherit (default): required iff the experiment manifest declares it; "
        "required: driver injects BETACHESS_GRADIENT_AUDIT=1 and fails closed; "
        "off: legacy/non-P4 mode (refused on an audited experiment)",
    )

    p_ext = sub.add_parser(
        "extend",
        help="create a NEW separately-rooted audited extension seeded from verified c10 endpoints",
    )
    p_ext.add_argument("--from-exp", required=True, help="source experiment to inherit verified depths from")
    p_ext.add_argument("--run-id", required=True, help="new run id (new experiment root)")
    p_ext.add_argument("--from-depth", type=int, default=10, help="last verified depth to inherit (c10)")
    p_ext.add_argument("--depths", type=int, default=20, help="target total depth (c20)")
    p_ext.add_argument("--expect-sample40-c10-sha", default=None, help="optional frozen protocol sha to verify")
    p_ext.add_argument("--expect-control-c10-sha", default=None, help="optional frozen protocol sha to verify")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--exp", required=True)
    p_eval.add_argument("--positions", type=int, default=3363, help="book-corpus paired bootstrap size")
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--sprt-min-games", type=int, default=None, help="override cfg sprt_min_games (smoke runs)")
    p_eval.add_argument("--sprt-max-games", type=int, default=None, help="override cfg sprt_max_games (smoke runs)")

    p_report = sub.add_parser("report")
    p_report.add_argument("--exp", required=True)
    p_report.add_argument("--json-out", default=None)

    p_status = sub.add_parser("status")
    p_status.add_argument("--exp", required=True)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--exp", required=True)

    p_backfill = sub.add_parser(
        "backfill",
        help="write a retrospective_descriptive book-accounting addendum for a completed experiment",
    )
    p_backfill.add_argument("--exp", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        return _command_prepare(args)
    if args.cmd == "extend":
        return _command_extend(args)
    if args.cmd == "run":
        return _command_run(args)
    if args.cmd == "eval":
        from tools.run_positions_ab_eval import run_final_evaluations

        return run_final_evaluations(
            args.exp,
            positions=args.positions,
            seed=args.seed,
            sprt_min_games=args.sprt_min_games,
            sprt_max_games=args.sprt_max_games,
        )
    if args.cmd == "report":
        from tools.ab_arm_report import main as _report_main

        return _report_main(["--exp", args.exp] + (["--json-out", args.json_out] if args.json_out else []))
    if args.cmd == "status":
        return _command_status(args)
    if args.cmd == "verify":
        return _command_verify(args)
    if args.cmd == "backfill":
        return _command_backfill(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
