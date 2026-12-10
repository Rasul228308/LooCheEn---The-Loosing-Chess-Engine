"""BetaChess checkpoint I/O — model save/load, crash-resume support."""

import os

import torch

from encoding import ENCODING_VERSION


def _get_checkpoint_defaults():
    """Lazy-load architecture metadata from cached config."""
    from config import load_config

    t = load_config().training
    return {
        "input_channels": t.input_channels,
        "num_residual_blocks": t.num_residual_blocks,
        "conv_channels": t.conv_channels,
        "se_channels": t.se_channels,
        "policy_channels": t.policy_channels,
        "value_fc_size": t.value_fc_size,
        "moves_left_fc_size": t.moves_left_fc_size,
    }


def get_model_config():
    d = _get_checkpoint_defaults()
    return {
        "input_channels": d["input_channels"],
        "move_representation_size": 4672,
        "num_residual_blocks": d["num_residual_blocks"],
        "conv_channels": d["conv_channels"],
        "se_channels": d["se_channels"],
        "policy_channels": d["policy_channels"],
        "value_fc_size": d["value_fc_size"],
        "moves_left_fc_size": d["moves_left_fc_size"],
        "value_head": "wdl",
        "policy_head": "conv_8x8x73",
        "encoding_version": ENCODING_VERSION,
    }


def save_model_checkpoint(net, path):
    # The asset root is a read-only supply of existing weights and immutable
    # backup/anchor assets (e.g. F:). New run checkpoints must be written to the
    # mutable working directory, never into ASSET_ROOT.
    from storage_paths import asset_root_contains

    if asset_root_contains(path):
        raise PermissionError(
            f"Refusing to write checkpoint into the read-only asset root: {path}. "
            "Write new checkpoints to the working model_data directory instead."
        )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Atomic replace: a kill -9 mid-write must never leave a truncated
    # checkpoint that a resume would trust. Format unchanged.
    tmp = f"{path}.tmp"
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "model_config": get_model_config(),
            "encoding_version": ENCODING_VERSION,
        },
        tmp,
    )
    os.replace(tmp, path)


RESUME_SIDECAR_SUFFIX = ".resume.pt"


def resume_sidecar_path(checkpoint_path):
    """Path of the D5c resume sidecar next to a model checkpoint."""
    return f"{checkpoint_path}{RESUME_SIDECAR_SUFFIX}"


def save_resume_sidecar(
    checkpoint_path,
    optimizer,
    scaler,
    scheduler,
    *,
    global_step=None,
    optimizer_steps=None,
    sampler_position=None,
    rng_state=None,
    extra=None,
):
    """Save optimizer/GradScaler/scheduler state next to ``checkpoint_path``.

    The model checkpoint format is unchanged: training state lives in a
    separate ``<checkpoint>.resume.pt`` file and can be deleted independently.
    """
    path = resume_sidecar_path(checkpoint_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "format_version": 1,
        "checkpoint_path": checkpoint_path,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "global_step": global_step,
        "optimizer_steps": optimizer_steps,
        "sampler_position": sampler_position,
        "rng_state": rng_state,
    }
    if extra:
        state.update(extra)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def _filter_optimizer_state(state, keep_indices):
    """Keep only saved param indices in ``keep_indices`` (old -> new order)."""
    state = dict(state)
    first = state.get("param_groups", [{}])[0].get("params", [])
    if [int(p) for p in first] == list(range(len(keep_indices))):
        # Already an optimizer over the filtered parameter list (W1 segments 1+).
        return state
    old_to_new = {int(old): new for new, old in enumerate(keep_indices)}
    groups = []
    for group in state.get("param_groups", []):
        g = dict(group)
        g["params"] = [old_to_new[int(p)] for p in group.get("params", [])
                       if int(p) in old_to_new]
        if g["params"]:
            groups.append(g)
    state["param_groups"] = groups
    state["state"] = {
        old_to_new[int(k)]: v for k, v in state.get("state", {}).items()
        if int(k) in old_to_new
    }
    return state


def load_resume_sidecar(
    checkpoint_path,
    optimizer=None,
    scaler=None,
    scheduler=None,
    restore_rng=False,
    optimizer_param_indices=None,
):
    """Load a D5c sidecar; returns its dict, or None when absent/corrupt.

    Only objects passed in are restored, so a model-only resume stays valid.
    """
    path = resume_sidecar_path(checkpoint_path)
    if not os.path.exists(path):
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[resume] failed to load sidecar {path}: {exc}")
        return None
    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        osd = state["optimizer_state_dict"]
        if optimizer_param_indices is not None:
            osd = _filter_optimizer_state(osd, optimizer_param_indices)
        optimizer.load_state_dict(osd)
    if scaler is not None and state.get("scaler_state_dict"):
        scaler.load_state_dict(state["scaler_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    if restore_rng:
        _restore_rng_state(state.get("rng_state"))
    return state


# ---------------------------------------------------------------------------
# Immutable, content-addressed anchors (2026-08-29 incident: the pinned
# baseline FILE iter38.pth.tar was overwritten by a same-numbered retrain;
# an iteration number alone is not a safe artifact identity).
# ---------------------------------------------------------------------------

ANCHORS_DIR = os.path.join("model_data", "anchors")
ANCHORS_MANIFEST = os.path.join(ANCHORS_DIR, "anchors.json")


def _sha256_file(path, _bufsize=1 << 20):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(_bufsize)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_file(path, _bufsize=1 << 20):
    """Public content hash (sha256) of a checkpoint file — provenance/identity."""
    return _sha256_file(path, _bufsize)


def verify_checkpoint_sha256(path, expected_hex, tag="checkpoint", _bufsize=1 << 20):
    """Fail-closed baseline/candidate identity check.

    Returns True when the file's sha256 equals ``expected_hex``; otherwise
    prints the mismatch and returns False. Callers MUST treat a False as a
    hard precondition failure — never evaluate or train against an unverified
    checkpoint (the iter38 overwrite incident is the reason identity is by
    hash, not filename).
    """
    if not os.path.exists(path):
        print(f"[identity] {tag} file missing: {path} — refusing")
        return False
    actual = _sha256_file(path, _bufsize)
    if actual != expected_hex.lower():
        print(
            f"[identity] HASH MISMATCH for {tag}: file={actual[:16]}… "
            f"expected={expected_hex[:16]}… ({path}) — refusing"
        )
        return False
    return True


def _load_anchor_manifest():
    if os.path.exists(ANCHORS_MANIFEST):
        import json

        with open(ANCHORS_MANIFEST, encoding="utf-8") as f:
            return json.load(f)
    return {"anchors": {}}


def _write_anchor_manifest(manifest):
    import json

    os.makedirs(ANCHORS_DIR, exist_ok=True)
    tmp = ANCHORS_MANIFEST + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, ANCHORS_MANIFEST)


def save_anchor_checkpoint(net, name, role="anchor"):
    """Write-once, content-addressed anchor save.

    Saves to a temp file, hashes it (sha256), and atomically renames it to
    ``model_data/anchors/{name}_{hash12}.pth.tar``. Re-saving the same name
    with different weights creates a NEW file — existing anchor files are
    never modified or overwritten. Returns the manifest entry.
    """
    os.makedirs(ANCHORS_DIR, exist_ok=True)
    tmp = os.path.join(ANCHORS_DIR, f".tmp_{name}.pth.tar")
    try:
        save_model_checkpoint(net, tmp)
        digest = _sha256_file(tmp)
        final = os.path.join(ANCHORS_DIR, f"{name}_{digest[:12]}.pth.tar")
        if os.path.exists(final):
            existing_hash = _sha256_file(final)
            if existing_hash != digest:
                # Path collision with different content: never overwrite;
                # disambiguate with the fuller hash prefix.
                final = os.path.join(ANCHORS_DIR, f"{name}_{digest[:16]}.pth.tar")
            else:
                os.remove(tmp)  # identical content; idempotent re-save
        if os.path.exists(tmp):
            os.replace(tmp, final)
        manifest = _load_anchor_manifest()
        entry = {
            "path": final.replace("\\", "/"),
            "sha256": digest,
            "role": role,
            "immutable": True,
            "saved_at_iteration_name": name,
        }
        manifest["anchors"][name] = entry
        _write_anchor_manifest(manifest)
        print(f"[anchor] saved {name} -> {final} (sha256 {digest[:12]})")
        return entry
    finally:
        import contextlib

        with contextlib.suppress(OSError):
            os.remove(tmp)


def load_anchor_checkpoint(net, name, verify=True):
    """Load an anchor by manifest name; verify sha256 before loading."""
    manifest = _load_anchor_manifest()
    entry = manifest.get("anchors", {}).get(name)
    if not entry or not os.path.exists(entry["path"]):
        print(f"[anchor] {name!r} not found in manifest or file missing")
        return False
    if verify:
        digest = _sha256_file(entry["path"])
        if digest != entry["sha256"]:
            print(
                f"[anchor] HASH MISMATCH for {name}: file {digest[:12]} "
                f"!= manifest {entry['sha256'][:12]} — refusing to load"
            )
            return False
    return load_model_checkpoint(net, entry["path"])


def anchor_protected_paths():
    """All existing anchor files — cleanup must never delete these."""
    import glob

    return glob.glob(os.path.join(ANCHORS_DIR, "*.pth.tar"))


def anchor_existing_checkpoint(source_path, name, role="anchor", verify=True):
    """Content-address an ALREADY-SAVED checkpoint file by copying it.

    Unlike ``save_anchor_checkpoint`` (which serializes a live net), this takes
    an existing ``.pth.tar`` on disk and stores a COPY (never a hard link, so an
    accidental in-place overwrite of the source cannot corrupt the anchor) at
    ``model_data/anchors/{name}_{sha12}.pth.tar``. The copy's sha256 is verified
    against the source before the manifest entry is written. Re-anchoring the
    same name with identical content is idempotent; different content gets a
    longer disambiguating hash prefix and never overwrites an existing file.
    Returns the manifest entry dict.
    """
    import shutil

    if not os.path.exists(source_path):
        raise FileNotFoundError(f"cannot anchor missing checkpoint: {source_path}")
    source_digest = _sha256_file(source_path)
    os.makedirs(ANCHORS_DIR, exist_ok=True)
    anchor_path = None
    for prefix_len in (12, 16, 32, 64):
        candidate = os.path.join(ANCHORS_DIR, f"{name}_{source_digest[:prefix_len]}.pth.tar")
        if not os.path.exists(candidate):
            anchor_path = candidate
            break
        if _sha256_file(candidate) == source_digest:
            anchor_path = candidate
            break
    if anchor_path is None:
        raise RuntimeError(f"could not find a free content-addressed name for anchor {name}")
    if not os.path.exists(anchor_path):
        import contextlib

        tmp = os.path.join(ANCHORS_DIR, f".tmp_{name}.pth.tar")
        try:
            shutil.copyfile(source_path, tmp)
            if verify and _sha256_file(tmp) != source_digest:
                raise RuntimeError(f"copy of {source_path} failed sha256 verification")
            os.replace(tmp, anchor_path)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)
    manifest = _load_anchor_manifest()
    entry = {
        "path": anchor_path.replace("\\", "/"),
        "sha256": source_digest,
        "role": role,
        "immutable": True,
        "size_bytes": os.path.getsize(source_path),
        "saved_at_iteration_name": name,
    }
    manifest["anchors"][name] = entry
    _write_anchor_manifest(manifest)
    print(f"[anchor] copied {source_path} -> {entry['path']} (sha256 {source_digest[:12]})")
    return entry


def get_anchor(name):
    """Look up an anchored checkpoint manifest entry by name (None if absent)."""
    return _load_anchor_manifest().get("anchors", {}).get(name)


def load_model_checkpoint(net, path, strict=True):
    if not os.path.exists(path):
        return False

    checkpoint = torch.load(path, map_location="cpu")
    saved_enc = _encoding_version_of(checkpoint)
    if saved_enc is None:
        print(
            f"Checkpoint {path} has no encoding_version tag (pre-king-promotion); "
            f"loading as base and will be re-saved tagged v{ENCODING_VERSION}."
        )
    if saved_enc is not None and saved_enc != ENCODING_VERSION:
        print(
            f"Checkpoint {path} has encoding_version={saved_enc} but this build "
            f"expects {ENCODING_VERSION}; refusing to load a mismatched action/board "
            "encoding."
        )
        return False
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    current_state = net.state_dict()
    compatible = {}
    skipped = []

    for key, value in state_dict.items():
        if key in current_state and current_state[key].shape == value.shape:
            compatible[key] = value
        else:
            skipped.append(key)

    missing = [key for key in current_state if key not in compatible]
    if strict and (skipped or missing):
        print(
            f"Checkpoint {path} is not compatible with the current model "
            f"({len(skipped)} mismatched, {len(missing)} missing tensors)."
        )
        return False

    current_state.update(compatible)
    net.load_state_dict(current_state)
    if skipped or missing:
        print(
            f"Loaded compatible subset from {path}; skipped {len(skipped)} "
            f"mismatched and {len(missing)} missing tensors."
        )
    return True


def _encoding_version_of(checkpoint):
    """Return the encoding_version recorded in a checkpoint dict, or None if absent.

    Legacy checkpoints (pre king-promotion remap) carry no tag; they are treated
    as the base and may be loaded, but never re-saved without the tag.
    """
    if isinstance(checkpoint, dict):
        if "encoding_version" in checkpoint:
            return checkpoint["encoding_version"]
        cfg = checkpoint.get("model_config")
        if isinstance(cfg, dict) and "encoding_version" in cfg:
            return cfg["encoding_version"]
    return None


def _crash_path(iteration):
    # An environment tag isolates concurrent/sequential runs that share the
    # legacy iteration index (full2 continues full1 but must not load its
    # stale crash slots).
    tag = os.environ.get("BETACHESS_CRASH_TAG", "")
    return f"model_data/crash_resume_iter{iteration + 1}{tag}.pth.tar"


def _crash_paths(iteration, keep=3):
    """Return the rotating crash-resume paths, newest first.

    ``_crash_path`` (no suffix) is the newest slot; ``.<1..keep-1>`` hold the
    previous snapshots. Keeping a few lets us resume from the last good state
    if the newest write was interrupted mid-iteration.
    """
    primary = _crash_path(iteration)
    return [primary] + [f"{primary}.{slot}" for slot in range(1, keep)]


def _save_crash_checkpoint(
    net,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    counter,
    ema_val,
    train_losses,
    val_losses,
    saved_best,
    scaler,
    iteration,
    train_policy_losses=None,
    train_value_losses=None,
    train_moves_left_losses=None,
    val_policy_losses=None,
    val_value_losses=None,
    val_moves_left_losses=None,
    global_step=None,
    rng_state=None,
    sampler_position=None,
    manifest_identity=None,
    batches_consumed=None,
    optimizer_steps=None,
):
    os.makedirs("model_data", exist_ok=True)
    state = {
        "model_state_dict": net.state_dict(),
        "model_config": get_model_config(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "counter": int(counter),
        "ema_val": None if ema_val is None else float(ema_val),
        "train_losses": [float(x) for x in train_losses],
        "val_losses": [float(x) for x in val_losses],
        "saved_best": bool(saved_best),
    }
    if global_step is not None:
        state["global_step"] = int(global_step)
    if rng_state is not None:
        state["rng_state"] = rng_state
    if sampler_position is not None:
        state["sampler_position"] = sampler_position
    if manifest_identity is not None:
        state["manifest_identity"] = manifest_identity
    if batches_consumed is not None:
        state["batches_consumed"] = int(batches_consumed)
    if optimizer_steps is not None:
        state["optimizer_steps"] = int(optimizer_steps)
    if train_policy_losses is not None:
        state["train_policy_losses"] = [float(x) for x in train_policy_losses]
        state["train_value_losses"] = [float(x) for x in train_value_losses]
        state["train_moves_left_losses"] = [float(x) for x in train_moves_left_losses]
        state["val_policy_losses"] = [float(x) for x in val_policy_losses]
        state["val_value_losses"] = [float(x) for x in val_value_losses]
        state["val_moves_left_losses"] = [float(x) for x in val_moves_left_losses]

    # Rotate previous snapshots, then write the newest atomically so a crash
    # mid-write never corrupts the newest slot (os.replace is atomic on POSIX).
    paths = _crash_paths(iteration, keep=3)
    for slot in range(len(paths) - 1, 0, -1):
        src, dst = paths[slot - 1], paths[slot]
        if os.path.exists(src):
            os.replace(src, dst)
    primary = paths[0]
    tmp = primary + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, primary)
    print(f"[Crash] Checkpoint saved at epoch {epoch} -> {primary}")


def _load_crash_checkpoint(net, optimizer, scheduler, scaler, iteration):
    path = next((p for p in _crash_paths(iteration, keep=3) if os.path.exists(p)), None)
    if path is None:
        return None
    try:
        # weights_only=False: crash checkpoints carry RNG state (numpy
        # RandomState tuples), which the restricted unpickler rejects. The file
        # is written by this process into the local run root, so it is trusted.
        state = torch.load(path, map_location="cpu", weights_only=False)
        saved_config = state.get("model_config")
        if saved_config is not None:
            current_config = get_model_config()
            if saved_config != current_config:
                print(
                    f"[Crash] Skip stale resume checkpoint — model config changed:\n"
                    f"  saved:   {saved_config}\n"
                    f"  current: {current_config}"
                )
                os.remove(path)
                return None
        net.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        state_dict_scaler = state.get("scaler_state_dict", {})
        if state_dict_scaler:
            scaler.load_state_dict(state_dict_scaler)
        result = {
            "epoch": state["epoch"],
            "best_val_loss": state["best_val_loss"],
            "counter": state["counter"],
            "ema_val": state.get("ema_val"),
            "train_losses": state.get("train_losses", []),
            "val_losses": state.get("val_losses", []),
            "train_policy_losses": state.get("train_policy_losses", []),
            "train_value_losses": state.get("train_value_losses", []),
            "train_moves_left_losses": state.get("train_moves_left_losses", []),
            "val_policy_losses": state.get("val_policy_losses", []),
            "val_value_losses": state.get("val_value_losses", []),
            "val_moves_left_losses": state.get("val_moves_left_losses", []),
            "saved_best": state.get("saved_best", False),
            "global_step": state.get("global_step"),
            "rng_state": state.get("rng_state"),
            "sampler_position": state.get("sampler_position"),
            "manifest_identity": state.get("manifest_identity"),
            "batches_consumed": state.get("batches_consumed", 0) or 0,
            "optimizer_steps": state.get("optimizer_steps", 0) or 0,
        }
        _restore_rng_state(result["rng_state"])
        print(f"[Crash] Resuming from epoch {result['epoch']} ({path})")
        return result
    except Exception as exc:
        print(f"[Crash] Failed to load crash checkpoint {path}: {exc}")
        return None


def _restore_rng_state(rng_state):
    """Restore torch / numpy / python RNG from a crash-resume snapshot."""
    if not isinstance(rng_state, dict):
        return
    if "torch" in rng_state:
        try:
            torch.set_rng_state(rng_state["torch"])
        except Exception as exc:
            print(f"[Crash] Failed to restore torch RNG: {exc}")
    if "torch_cuda" in rng_state:
        try:
            # `_snapshot_rng_state` stores `torch.cuda.get_rng_state_all()`
            # (a per-device list), so restore with the matching all-devices
            # setter. `set_rng_state` expects a single ByteTensor and rejects
            # the list.
            torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
        except Exception as exc:
            print(f"[Crash] Failed to restore cuda RNG: {exc}")
    if "numpy" in rng_state:
        try:
            import numpy as np

            np.random.set_state(rng_state["numpy"])
        except Exception as exc:
            print(f"[Crash] Failed to restore numpy RNG: {exc}")
    if "random" in rng_state:
        try:
            import random

            random.setstate(rng_state["random"])
        except Exception as exc:
            print(f"[Crash] Failed to restore python RNG: {exc}")


def _delete_crash_checkpoint(iteration):
    path = _crash_path(iteration)
    if os.path.exists(path):
        try:
            os.remove(path)
            print(f"[Crash] Deleted resume checkpoint {path}")
        except OSError:
            pass


def _cleanup_old_checkpoints(keep_last=10, protected=None, dry_run=False):
    """Delete old bXcY checkpoints, keeping the newest ``keep_last``.

    ``protected``: iterable of absolute paths that must NEVER be deleted —
    the pinned SPRT baseline and the current iteration's input/output
    checkpoints. Default 3 wiped the pinned baseline + benchmark anchors
    mid-block (2026-08-29 incident: iter28 baseline deleted -> gate crash;
    iter23 anchor and iter28 reference destroyed).

    ``dry_run``: if True, report what *would* be deleted without removing
    anything, and assert no protected path is ever a deletion candidate.
    """
    import glob
    import re

    protected_set = {os.path.abspath(p) for p in (protected or [])}
    # Anchors are always protected, regardless of what the caller passes.
    try:
        from beta_chess.checkpoint import anchor_protected_paths

        protected_set.update(os.path.abspath(p) for p in anchor_protected_paths())
    except Exception:
        pass
    d = _get_checkpoint_defaults()
    prefix = f"current_net_b{d['num_residual_blocks']}c{d['conv_channels']}"
    pattern = f"model_data/{prefix}_iter*.pth.tar"

    def iter_num(path):
        m = re.search(r"_iter(\d+)\.pth\.tar$", path)
        return int(m.group(1)) if m else -1

    # Numeric sort: lexicographic order makes iter10 < iter2, which kept the
    # wrong checkpoints and deleted the just-trained newest one (2026-08
    # incident: iter20 + iter18/19/0 deleted, only 7/8/9 survived).
    files = sorted(glob.glob(pattern), key=iter_num)
    keep_last = max(1, keep_last)
    candidates = [p for p in files if os.path.abspath(p) not in protected_set]
    if len(candidates) <= keep_last:
        if dry_run:
            print("[cleanup] nothing to delete (kept within keep_last)")
        return

    doomed = candidates[:-keep_last]
    # Safety invariant: a protected path must never appear here.
    for path in doomed:
        if os.path.abspath(path) in protected_set:
            raise RuntimeError(
                f"[cleanup] refusing to delete protected checkpoint: {path}"
            )

    if dry_run:
        print(f"[cleanup][dry-run] would delete {len(doomed)} checkpoint(s):")
        for path in doomed:
            print(f"  WOULD DELETE  {path}")
        print(f"[cleanup][dry-run] would keep newest {keep_last}:")
        for path in candidates[-keep_last:]:
            print(f"  KEEP  {path}")
        return list(doomed)

    for path in doomed:
        try:
            os.remove(path)
            print(f"Cleaned up old checkpoint: {path}")
        except OSError:
            pass
