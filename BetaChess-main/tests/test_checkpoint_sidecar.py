"""D5c: training-state sidecar leaves the model checkpoint format unchanged."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from beta_chess.checkpoint import (  # noqa: E402
    _restore_rng_state,
    load_resume_sidecar,
    resume_sidecar_path,
    save_model_checkpoint,
    save_resume_sidecar,
)


def test_model_checkpoint_keys_unchanged_and_sidecar_roundtrip(tmp_path):
    net = torch.nn.Linear(4, 3)

    ckpt = tmp_path / "model.pth.tar"
    save_model_checkpoint(net, str(ckpt))
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert set(saved) == {"model_state_dict", "model_config", "encoding_version"}

    nn = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(nn.parameters(), lr=1.0)
    sch = torch.optim.lr_scheduler.LinearLR(opt, total_iters=10)
    scl = torch.amp.GradScaler("cpu", enabled=False)
    loss = nn(torch.ones(2, 4)).sum()
    loss.backward()
    opt.step()
    opt.zero_grad()
    sch.step()

    sidecar = save_resume_sidecar(
        str(ckpt),
        opt,
        scl,
        sch,
        global_step=7,
        optimizer_steps=5,
        sampler_position=123,
        extra={"probe_baseline_ce": 1.25},
    )
    assert sidecar == resume_sidecar_path(str(ckpt))
    assert Path(sidecar).exists()

    opt2 = torch.optim.AdamW(nn.parameters(), lr=2.0)
    sch2 = torch.optim.lr_scheduler.LinearLR(opt2, total_iters=10)
    scl2 = torch.amp.GradScaler("cpu", enabled=False)
    state = load_resume_sidecar(str(ckpt), opt2, scl2, sch2)
    assert state is not None
    assert state["global_step"] == 7
    assert state["optimizer_steps"] == 5
    assert state["sampler_position"] == 123
    assert state["probe_baseline_ce"] == 1.25
    assert opt2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]

    assert load_resume_sidecar(str(tmp_path / "missing.pth.tar")) is None


def test_d5a_cuda_rng_restore_uses_all_device_setter(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda states: calls.append(states),
    )
    sentinel = [torch.zeros(16, dtype=torch.uint8)]
    _restore_rng_state({"torch_cuda": sentinel})
    assert calls == [sentinel]
