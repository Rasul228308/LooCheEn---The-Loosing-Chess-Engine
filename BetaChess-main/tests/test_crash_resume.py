#!/usr/bin/env python3
"""Fast check: atomic crash-checkpoint rotation and resume fields.

No training. Builds a b8c128 net, writes a few crash checkpoints into a
throwaway cwd, and verifies rotation, atomic replace, and that
batches_consumed / optimizer_steps / global_step / manifest_identity survive
a reload.
"""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

APP = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.checkpoint import (  # noqa: E402
    _crash_paths,
    _load_crash_checkpoint,
    _save_crash_checkpoint,
)
from beta_chess.model import ChessNet  # noqa: E402
from beta_chess.trainer import _snapshot_rng_state  # noqa: E402


def build():
    net = ChessNet(
        input_channels=16,
        num_residual_blocks=8,
        conv_channels=128,
        se_channels=16,
        policy_channels=32,
        value_fc_size=64,
        moves_left_fc_size=64,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.001, total_iters=250)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return net, opt, sched, scaler


def main() -> int:
    cwd = pathlib.Path.cwd()
    (cwd / "model_data").mkdir(parents=True, exist_ok=True)
    net, opt, sched, scaler = build()

    paths = _crash_paths(0, keep=3)
    print("slot paths:", paths)
    assert len(paths) == 3 and paths[0].endswith("crash_resume_iter1.pth.tar")

    for i, epoch in enumerate((1, 2, 3, 4)):
        _save_crash_checkpoint(
            net,
            opt,
            sched,
            epoch,
            1.0 / (i + 1),
            0,
            1.0,
            [1.0],
            [1.0],
            False,
            scaler,
            0,
            global_step=10 + i,
            rng_state=_snapshot_rng_state(),
            batches_consumed=100 + i,
            optimizer_steps=90 + i,
            manifest_identity="manifest-abc",
        )

    existing = [p for p in paths if pathlib.Path(p).exists()]
    print("existing slots:", existing)
    assert len(existing) == 3, existing
    assert not pathlib.Path(str(paths[0]) + ".tmp").exists()

    # Corrupt the live weights, then confirm resume restores them.
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    state = _load_crash_checkpoint(net, opt, sched, scaler, 0)
    assert state is not None
    print(
        "resumed:",
        {
            k: state[k]
            for k in (
                "epoch",
                "global_step",
                "batches_consumed",
                "optimizer_steps",
                "manifest_identity",
            )
        },
    )
    assert state["epoch"] == 4
    assert state["global_step"] == 13
    assert state["batches_consumed"] == 103
    assert state["optimizer_steps"] == 93
    assert state["manifest_identity"] == "manifest-abc"
    nonzero = sum(1 for p in net.parameters() if p.abs().sum() > 0)
    assert nonzero >= 1, "weights were not restored"

    raw = torch.load(paths[0], map_location="cpu", weights_only=False)
    assert raw["batches_consumed"] == 103
    assert raw["optimizer_steps"] == 93
    assert raw["model_config"]["encoding_version"] == 1
    print("PASS: crash checkpoint rotation + resume fields")
    return 0


if __name__ == "__main__":
    sys.exit(main())
