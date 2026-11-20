#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Read-only identity/architecture/scheduler preflight for iter235.

No forward, backward, optimizer step, or checkpoint write.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

REPO = Path("/home/youpiter/work/betachess/BetaChess-main")
CKPT = REPO / "model_data" / "current_net_b8c128_iter235.pth.tar"
EXPECTED_SHA = "b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88"
OUT = Path(__file__).resolve().parent / "out" / "checkpoint_preflight.json"
sys.path.insert(0, str(REPO))
from beta_chess.model import ChessNet  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    actual = sha256(CKPT)
    assert actual == EXPECTED_SHA, f"checkpoint hash {actual} != {EXPECTED_SHA}"
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    assert set(payload) == {"model_state_dict", "model_config"}, sorted(payload)
    cfg = payload["model_config"]
    required = {
        "input_channels",
        "move_representation_size",
        "num_residual_blocks",
        "conv_channels",
        "se_channels",
        "policy_channels",
        "value_fc_size",
        "moves_left_fc_size",
    }
    missing = required - set(cfg)
    assert not missing, f"missing model_config keys: {sorted(missing)}"
    assert cfg["move_representation_size"] == 4672
    assert cfg.get("value_head", "wdl") == "wdl"

    net = ChessNet(
        input_channels=cfg["input_channels"],
        num_residual_blocks=cfg["num_residual_blocks"],
        conv_channels=cfg["conv_channels"],
        se_channels=cfg["se_channels"],
        policy_channels=cfg["policy_channels"],
        value_fc_size=cfg["value_fc_size"],
        moves_left_fc_size=cfg["moves_left_fc_size"],
    )
    result = net.load_state_dict(payload["model_state_dict"], strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    params = sum(p.numel() for p in net.parameters())
    shapes = {k: list(v.shape) for k, v in payload["model_state_dict"].items()}

    # One-epoch LR audit.  Trainer creates LinearLR(start_factor=0.001,
    # total_iters=5) then CosineAnnealingLR.  With num_epochs=1, the first
    # epoch stays inside warmup.
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.001, total_iters=5)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1, eta_min=1e-5)
    seq = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cosine], milestones=[5])
    current_first = float(seq.get_last_lr()[0])
    seq.step()
    current_after_one = float(seq.get_last_lr()[0])

    # Disposable save/load round-trip; never touches the original checkpoint.
    roundtrip = OUT.parent / "roundtrip_checkpoint.pth.tar"
    torch.save({"model_state_dict": net.state_dict(), "model_config": cfg}, roundtrip)
    rt = torch.load(roundtrip, map_location="cpu", weights_only=False)
    net2 = ChessNet(
        input_channels=cfg["input_channels"], num_residual_blocks=cfg["num_residual_blocks"],
        conv_channels=cfg["conv_channels"], se_channels=cfg["se_channels"],
        policy_channels=cfg["policy_channels"], value_fc_size=cfg["value_fc_size"],
        moves_left_fc_size=cfg["moves_left_fc_size"],
    )
    net2.load_state_dict(rt["model_state_dict"], strict=True)
    max_diff = max((a - b).abs().max().item() for a, b in zip(net.state_dict().values(), net2.state_dict().values()))
    roundtrip.unlink()

    report = {
        "checkpoint": str(CKPT),
        "checkpoint_sha256": actual,
        "checkpoint_bytes": CKPT.stat().st_size,
        "checkpoint_keys": sorted(payload),
        "model_config": cfg,
        "architecture_from_metadata": True,
        "strict_load": True,
        "parameter_count": params,
        "state_tensor_count": len(shapes),
        "optimizer_state_present": False,
        "scheduler_state_present": False,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "model_placement_check": "NOT_RUN_NO_FORWARD",
        "checkpoint_roundtrip_ok": True,
        "checkpoint_roundtrip_max_abs_diff": max_diff,
        "current_scheduler": {
            "name": "cosine",
            "warmup_epochs": 5,
            "base_lr": 0.002,
            "first_epoch_lr": current_first,
            "after_one_epoch_lr": current_after_one,
            "first_epoch_fraction_of_base": current_first / 0.002,
        },
        "proposed_one_epoch_scheduler": {
            "name": "constant_or_step_gamma_1",
            "first_epoch_lr": 0.0003,
            "last_epoch_lr": 0.0003,
            "proposed_adaptation_lr": 0.0003,
            "smoke_only_sweep": [0.0001, 0.0003, 0.001],
            "rationale": "conservative 15% of base for 469 updates; 0.002 is not assumed safe",
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "reset_optimizer": True,
            "reset_scheduler": True,
        },
        "update_budget_formula": "ceil(N_train_positions / 256), grad_accum=1, one epoch",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
