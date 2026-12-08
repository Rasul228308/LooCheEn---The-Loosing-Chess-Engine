# ruff: noqa: E402
"""3-point LR check on the shard path (no save).

600 steps at each of 1e-4 / 3e-4 / 1e-3 from the iter235 weights, batch 256,
250-step warmup, legal-masked CE. Logs RSS and swap every 50 steps. Prints the
post-warmup loss slope per LR so the choice is auditable.
"""
import multiprocessing as mp
import os
import time

os.environ.setdefault(
    "BETACHESS_SOURCE_INPUT_MANIFEST_HASH",
    "1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db",
)
mp.set_start_method("spawn", force=True)

import numpy as np
import torch
from torch.utils.data import DataLoader

from beta_chess.checkpoint import load_model_checkpoint
from beta_chess.data_loader import BoardData, _slice_columnar, collate_sparse_batch
from beta_chess.human_run_config import HumanRunConfig
from beta_chess.human_shards import build_shards, open_pool
from beta_chess.loss import ChessLoss
from beta_chess.memory_guard import check_available, estimate_peak_gb, preflight_check
from beta_chess.model import ChessNet

BASE = "datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB"
TRAIN = f"{BASE}/train.jsonl.gz"
SHARDS = f"{BASE}/lr_shards_u8"
CKPT = "model_data/current_net_b8c128_iter235.pth.tar"
LRS = (1e-4, 3e-4, 1e-3)
STEPS = 600
BATCH = 256


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def swap_used_gb():
    vals = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, val = line.split(":", 1)
            if key in ("SwapTotal", "SwapFree"):
                vals[key] = int(val.split()[0]) / (1024 * 1024)
    return vals.get("SwapTotal", 0.0) - vals.get("SwapFree", 0.0)


def run_lr(ds, lr, device, hr):
    net = ChessNet(input_channels=16, num_residual_blocks=8, conv_channels=128,
                   se_channels=16, policy_channels=32, value_fc_size=64,
                   moves_left_fc_size=64)
    assert load_model_checkpoint(net, CKPT, strict=True)
    net.to(device).train()
    criterion = ChessLoss().to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, amsgrad=False)
    sched = torch.optim.lr_scheduler.LinearLR(
        optim, start_factor=hr.warmup_start_factor, end_factor=1.0,
        total_iters=max(1, hr.warmup_steps))
    gen = torch.Generator().manual_seed(hr.shuffle_seed)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, generator=gen,
                        num_workers=hr.num_workers, collate_fn=collate_sparse_batch)
    losses = []
    step = 0
    peak = 0.0
    t0 = time.perf_counter()
    while step < STEPS:
        for data in loader:
            state, pi, pp, pr, zv, qv, pw, vw, src, ml, ok, oi, li, lp, gw = data
            state = state.to(device, non_blocking=True)
            pi = pi.to(device, non_blocking=True)
            pp = pp.to(device, non_blocking=True)
            pr = pr.to(device, non_blocking=True)
            zv = zv.to(device, non_blocking=True)
            qv = qv.to(device, non_blocking=True)
            pw = pw.to(device, non_blocking=True)
            vw = vw.to(device, non_blocking=True)
            li = li.to(device, non_blocking=True)
            lp = lp.to(device, non_blocking=True)
            policy_pred, value_pred, ml_pred = net(state)
            loss, pl, vl, _ = criterion(
                zv, value_pred, (pi, pp, pr), policy_pred, pw, vw,
                target_moves_left=ml, moves_left_pred=ml_pred,
                return_parts=True, legal_indices=li, legal_row_ptr=lp,
                legal_masked=True)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            sched.step()
            step += 1
            losses.append(float(loss))
            peak = max(peak, rss_gb())
            if step % 50 == 0:
                check_available(hr.watchdog_mem_floor_gb)
                print(f"[lr {lr:g}] step={step} loss={float(loss):.4f} "
                      f"rss={rss_gb():.3f} GB swap={swap_used_gb():.3f} GB", flush=True)
            if step >= STEPS:
                break
    tail = np.array(losses[-50:])
    post = np.array(losses[250:])
    slope = float(np.polyfit(np.arange(len(post)), post, 1)[0]) if len(post) > 2 else 0.0
    elapsed = time.perf_counter() - t0
    out = {
        "lr": lr,
        "loss_init": float(losses[0]),
        "loss_final": float(tail.mean()),
        "loss_min": float(min(losses)),
        "slope_post_warmup": slope,
        "peak_rss_gb": peak,
        "steps_per_s": step / elapsed,
    }
    print(f"[lr {lr:g}] RESULT {out}", flush=True)
    return out


def main():
    hr = HumanRunConfig()
    if not os.path.exists(os.path.join(SHARDS, "manifest.json")):
        build_shards([TRAIN], SHARDS, cap=STEPS * BATCH, lambda_h=hr.lambda_h)
    est = estimate_peak_gb(model_params=2_743_821, batch_size=BATCH, num_workers=0)
    preflight_check(est, fraction=hr.preflight_mem_fraction, label="lr_check")
    cd = open_pool(SHARDS)
    ds = BoardData.from_columns(_slice_columnar(cd, slice(0, min(STEPS * BATCH, len(cd)))))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[lr] device={device} rows={len(ds)} steps={STEPS} batch={BATCH}", flush=True)
    results = [run_lr(ds, lr, device, hr) for lr in LRS]
    print(f"[lr] SUMMARY {results}", flush=True)


if __name__ == "__main__":
    main()
