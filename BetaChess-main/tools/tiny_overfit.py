"""Tiny-overfit sanity check (Phase 5).

Trains 1-2 batches with augmentation/regularization off (~50 steps) and
asserts the model CAN overfit: loss -> near 0 and policy top-1 -> ~1.0.
A failure means the optimizer/model/loader setup is broken, not the data.
"""

import argparse

import numpy as np
import torch

from beta_chess import ChessNet, get_device, load_model_checkpoint
from beta_chess.loss import ChessLoss
from evaluation.metrics import load_holdout_rows

STEPS = 50
BATCH = 64
LOSS_FLOOR = 0.05
TOP1_FLOOR = 0.9


def main():
    parser = argparse.ArgumentParser(description="Tiny-overfit sanity: can the model fit 1-2 batches?")
    parser.add_argument("--ckpt", default=None, help="checkpoint to start from (default: random init)")
    parser.add_argument("--holdout-dir", default="datasets/holdout")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=0.002)
    args = parser.parse_args()

    device = get_device()
    rows = load_holdout_rows(args.holdout_dir)
    if len(rows) < args.batch * 2:
        print(f"[tiny_overfit] need >= {args.batch * 2} holdout rows, found {len(rows)}")
        return 1

    net = ChessNet()
    if args.ckpt:
        net.to(device)
        if not load_model_checkpoint(net, args.ckpt, strict=True):
            print(f"[tiny_overfit] could not load {args.ckpt}")
            return 1
    net.to(device)
    net.train()

    criterion = ChessLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    batches = []
    for start in (0, args.batch):
        chunk = rows[start : start + args.batch]
        states = torch.from_numpy(
            np.stack([np.asarray(r[0], dtype=np.float32) for r in chunk])
        ).permute(0, 3, 1, 2)
        policy = torch.from_numpy(np.stack([np.asarray(r[1], dtype=np.float32) for r in chunk]))
        value = torch.from_numpy(np.array([float(r[2]) for r in chunk], dtype=np.float32))
        moves_left = torch.from_numpy(np.array([float(r[7]) if r[7] == r[7] else 0.0 for r in chunk], dtype=np.float32))
        batches.append((states.to(device), policy.to(device), value.to(device), moves_left.to(device)))

    initial_loss = None
    for step in range(args.steps):
        states, policy, value, moves_left = batches[step % len(batches)]
        pred_policy, pred_value, pred_ml = net(states)
        loss = criterion(
            target_value=value,
            value_pred=pred_value,
            target_policy=policy,
            policy_pred=pred_policy,
            target_moves_left=moves_left,
            moves_left_pred=pred_ml,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if initial_loss is None:
            initial_loss = float(loss.item())
        if (step + 1) % 10 == 0:
            top1 = float((pred_policy.argmax(1) == policy.argmax(1)).float().mean().item())
            print(f"  step {step + 1}: loss={loss.item():.4f} top1={top1:.3f}")

    with torch.no_grad():
        net.eval()
        final_loss, final_top1 = 0.0, 0.0
        for states, policy, value, moves_left in batches:
            pred_policy, pred_value, pred_ml = net(states)
            loss = criterion(
            target_value=value,
            value_pred=pred_value,
            target_policy=policy,
            policy_pred=pred_policy,
            target_moves_left=moves_left,
            moves_left_pred=pred_ml,
        )
            final_loss += float(loss.item())
            final_top1 += float((pred_policy.argmax(1) == policy.argmax(1)).float().mean().item())
        final_loss /= len(batches)
        final_top1 /= len(batches)

    ok = final_loss < max(LOSS_FLOOR, 0.05 * initial_loss) and final_top1 >= TOP1_FLOOR
    print(f"\n[tiny_overfit] initial_loss={initial_loss:.4f} final_loss={final_loss:.4f} final_top1={final_top1:.3f}")
    print(f"[tiny_overfit] {'PASS' if ok else 'FAIL'} (loss<{LOSS_FLOOR} and top1>={TOP1_FLOOR})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
