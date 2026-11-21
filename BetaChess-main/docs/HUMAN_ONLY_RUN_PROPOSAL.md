# Human-only supervised run — proposed configuration and run plan

Date: 2026-11-21
Status: PROPOSED. Nothing here is approved. No long run starts without guide
approval. No optimizer smoke has been executed.

## Base checkpoint

- `model_data/current_net_b8c128_iter235.pth.tar`, sha256
  `b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88`.
- b8c128: num_residual_blocks 8, conv_channels 128, se_channels 16,
  policy_channels 32, value_fc_size 64, moves_left_fc_size 64.
- Parameter count: 2,748,385.
- Checkpoint holds ONLY `model_state_dict` + `model_config` (fresh optimizer at
  step 0). This is NOT the config.py b12c256 default; the human run must use
  b8c128.

## Pool

- Pool capacity = 2,748,385 positions (= parameter count, LC0-style).
- One iteration = one epoch over a pool of that size.
- Pool source: monthly P1 train (3,866,847 rows) first; if the guide wants the
  API set to join training it is a separate decision (currently the API set is
  held out as an external check and does NOT join).

## Scheduler / optimizer

- Optimizer: AdamW (weight_decay 0.01, amsgrad False), as implemented.
- Learning rate: PROPOSED 3e-4 constant (after warmup). Needs guide decision.
- Warmup: 250 steps, LinearLR start_factor 0.001 -> end_factor 1.0
  (`hr.constant_lr=True`, `hr.warmup_steps=250`).
- Gradient clip: existing `t.grad_clip_norm`.

## Loss

- Legal-masked policy CE (renormalize over legal moves) for human rows.
- Source-normalized value CE with `lambda_h = 0.035` folded into value_weight
  (`outcome_reliability * lambda_h`).
- Policy component weight 1.5; value component weight 0.5 (ChessLoss defaults).
- Oracle policy/value/weights exactly zero; oracle training disabled.

## Steps per iteration

- 2,748,385 positions / batch 256 ≈ 10,736 optimizer steps per iteration.

## Run plan (chunked)

1. Optional bounded smoke (50 steps, cuda:0, 2048 rows) to measure step
   throughput — NOT executed, pending guide approval.
2. One iteration = one epoch over the 2,748,385-position pool; checkpoint
   `current_net_b8c128_iter236.pth.tar` at end.
3. Subsequent iterations resume via crash checkpoint (model + optimizer +
   global_step + RNG + manifest identity); encoding-version tag rejects
   mismatched pairs.

## Guardrails already implemented

- Source allowlist `('human',)`; forbidden-source tripwire for
  `('book','solved','oracle')`.
- Non-finite loss tripwire; grad-norm threshold tripwire (threshold None by
  default).
- Device-mismatch and resume-mismatch tripwires.
- Checkpoint every iteration; telemetry every 10 steps.

## Pending guide decisions

- Learning rate value (proposed 3e-4).
- Whether to run the 50-step throughput smoke first.
- Whether the API set ever joins training (currently no).
- Whether P3 monthly dumps (2025-11..2026-10) are fully ingested first.
