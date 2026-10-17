"""Checkpoint path helpers + crash-resume state (extracted from pipeline.py)."""

import json
import os
import time

from beta_chess import ChessNet, create_beta_net, get_device, load_model_checkpoint
from storage_paths import asset_path, resolve_run_path, storage_config_active


def checkpoint_prefix():
    from config import load_config

    t = load_config().training
    return f"current_net_b{t.num_residual_blocks}c{t.conv_channels}"


def checkpoint_path(iteration):
    """Read/resume path for a checkpoint (default, no explicit selection).

    Resolution order: an existing local checkpoint, else an existing supplied
    weight under ASSET_ROOT (read-only supply, e.g. F:), else the default local
    write location. Never returns a not-yet-existing ASSET_ROOT path. For an
    explicitly selected input use :func:`resolve_input_checkpoint`.
    """
    name = f"{checkpoint_prefix()}_iter{iteration}.pth.tar"
    local = os.path.join("./model_data/", name)
    if os.path.exists(local):
        return local
    if storage_config_active():
        supplied = asset_path(f"model_data/{name}")
        if os.path.exists(supplied):
            return supplied
    return local


def _sha256_file(path):
    from beta_chess.checkpoint import sha256_file

    return sha256_file(path)


def resolve_input_checkpoint(iteration, path=None, expected_sha256=None):
    """Resolve the training input checkpoint unambiguously.

    An explicit selection — the ``path`` argument, else the environment variable
    ``BETACHESS_INPUT_CHECKPOINT`` — is honored verbatim. It must exist, and when
    an expected hash is given (the ``expected_sha256`` argument, else
    ``BETACHESS_INPUT_CHECKPOINT_SHA256``) its sha256 must match. Explicit
    selection never falls back to a same-named local file, so a stale C: copy can
    never silently shadow a selected F: asset.

    Without an explicit selection the default read path
    (:func:`checkpoint_path`) is used.
    """
    selected = path or os.environ.get("BETACHESS_INPUT_CHECKPOINT") or None
    expected = expected_sha256 or os.environ.get("BETACHESS_INPUT_CHECKPOINT_SHA256") or None
    if not selected:
        if expected:
            raise ValueError(
                "expected_sha256/BETACHESS_INPUT_CHECKPOINT_SHA256 given without a selected "
                "input checkpoint path; refusing ambiguous resolution."
            )
        return checkpoint_path(iteration)
    if not os.path.exists(selected):
        raise FileNotFoundError(f"Selected input checkpoint missing: {selected}")
    if expected:
        actual = _sha256_file(selected)
        if actual.lower() != expected.lower():
            raise ValueError(
                f"Selected input checkpoint hash mismatch: {selected} "
                f"actual={actual[:16]}... expected={expected[:16]}... (refusing)"
            )
    return selected


def checkpoint_output_path(iteration):
    """Write path for a new run checkpoint.

    Uses the mutable run root when ``RUN_ROOT`` is configured, else the mutable
    working directory. Never the read-only ASSET_ROOT, so a new run can never
    overwrite an immutable backup/anchor asset even when ASSET_ROOT is set.
    """
    name = f"{checkpoint_prefix()}_iter{iteration}.pth.tar"
    if os.environ.get("RUN_ROOT", "").strip():
        return resolve_run_path(os.path.join("model_data", name))
    return os.path.join("./model_data/", name)


def save_checkpoint(iteration, status="paused"):
    checkpoint = {
        "last_completed_iteration": iteration,
        "status": status,
        "timestamp": time.time(),
        "device": str(get_device()),
    }
    with open("training_checkpoint.json", "w") as f:
        json.dump(checkpoint, f, indent=4)
    print(f"\nCheckpoint saved: completed up to iteration {iteration}")


def load_checkpoint():
    if os.path.exists("training_checkpoint.json"):
        with open("training_checkpoint.json") as f:
            checkpoint = json.load(f)
        if int(checkpoint.get("last_completed_iteration", -1)) < 0:
            return None
        return checkpoint
    return None


def ensure_checkpoint(iteration):
    path = checkpoint_path(iteration)
    net = ChessNet()

    if os.path.exists(path) and load_model_checkpoint(net, path, strict=True):
        return path

    if iteration == 0:
        print("Creating a fresh initial checkpoint for the current architecture")
        create_beta_net(iteration=0)
        return path

    raise RuntimeError(
        f"Checkpoint {path} is missing or incompatible. Restart from iteration 0 "
        "or provide a compatible model checkpoint."
    )
