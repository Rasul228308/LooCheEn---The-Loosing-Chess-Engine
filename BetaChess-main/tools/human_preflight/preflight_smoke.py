#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md; local values are explicit constants/CLI defaults.
"""Bounded eight-step optimizer smoke proposal. NOT EXECUTED.

This script is the exact entry point for a separately approved smoke. It never
writes a checkpoint and never changes the production pointer.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from pathlib import Path

import chess.variant
import torch

REPO = Path('/home/youpiter/work/betachess/BetaChess-main')
sys.path.insert(0, str(REPO))
from actual_loss import masked_policy_ce_from_probs

import encoding
from beta_chess.model import ChessNet


def build_model(config):
    return ChessNet(
        input_channels=config['input_channels'],
        num_residual_blocks=config['num_residual_blocks'],
        conv_channels=config['conv_channels'],
        se_channels=config['se_channels'],
        policy_channels=config['policy_channels'],
        value_fc_size=config['value_fc_size'],
        moves_left_fc_size=config['moves_left_fc_size'],
    )


def row_batch(rows):
    states, targets, legal, wdl, pweights, vweights = [], [], [], [], [], []
    for r in rows:
        board = chess.variant.AntichessBoard(r['fen'])
        states.append(encoding.encode_board(board))
        targets.append(int(r['move_index']))
        mask = torch.zeros(encoding.MOVE_REPRESENTATION_SIZE, dtype=torch.bool)
        for m in board.legal_moves:
            mask[encoding.encode_action(m, board)] = True
        legal.append(mask)
        wdl.append(float(r['wdl_stm']))
        pweights.append(float(r['rating_factor'] * r['length_factor'] * r['speed_factor']))
        vweights.append(float(r['outcome_reliability']))
    return (
        torch.tensor(states, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.long),
        torch.stack(legal),
        torch.tensor(wdl, dtype=torch.float32),
        torch.tensor(pweights, dtype=torch.float32),
        torch.tensor(vweights, dtype=torch.float32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--train-file', required=True)
    ap.add_argument('--sample-manifest', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--max-batches', type=int, default=8)
    ap.add_argument('--lr', type=float, default=0.0003)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--lambda-h', type=float, default=0.035)
    ap.add_argument('--output', required=True)
    ap.add_argument('--execute', action='store_true', help='required; no-op plan otherwise')
    args = ap.parse_args()
    if not args.execute:
        print(json.dumps({'status': 'PLAN_ONLY', 'reason': 'pass --execute only after separate approval', 'max_batches': args.max_batches, 'batch_size': args.batch_size, 'lr': args.lr}))
        return 0
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = build_model(ckpt['model_config']); model.load_state_dict(ckpt['model_state_dict'], strict=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=False)
    # Constant LR; no scheduler.
    wanted = set(json.load(open(args.sample_manifest))['row_ids'][: args.max_batches * args.batch_size])
    rows = []
    with gzip.open(args.train_file, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['row_id'] in wanted:
                rows.append(r)
                if len(rows) == len(wanted):
                    break
    if len(rows) < min(len(wanted), args.batch_size):
        raise SystemExit(f'insufficient rows: {len(rows)}')
    base = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().clone()
    t0 = time.time(); history = []
    for step in range(min(args.max_batches, math.ceil(len(rows) / args.batch_size))):
        batch = rows[step * args.batch_size:(step + 1) * args.batch_size]
        st, target, legal, wdl, pw, vw = row_batch(batch)
        st, target, legal, wdl, pw, vw = [x.to(device) for x in (st, target, legal, wdl, pw, vw)]
        policy, value, _ = model(st)
        pce = masked_policy_ce_from_probs(policy, target, legal)
        cls = torch.where(wdl > 0, torch.zeros_like(wdl, dtype=torch.long), torch.where(wdl < 0, torch.full_like(wdl, 2, dtype=torch.long), torch.ones_like(wdl, dtype=torch.long)))
        vce = -(torch.nn.functional.one_hot(cls, 3).float() * value.clamp_min(1e-8).log()).sum(dim=1)
        loss = 1.5 * (pce * pw).sum() / len(batch) + 0.5 * args.lambda_h * (vce * vw).sum() / len(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        history.append({'step': step + 1, 'loss': float(loss.detach()), 'grad_norm': float(grad), 'finite': bool(torch.isfinite(loss))})
    delta = float((torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu() - base).norm())
    out = {'status': 'EXECUTED_SMOKE', 'steps': len(history), 'batch_size': args.batch_size, 'lr': args.lr, 'device': str(device), 'elapsed_s': round(time.time() - t0, 3), 'param_delta_norm': delta, 'history': history, 'checkpoint_saved': False, 'production_pointer_changed': False}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
