# Matched sample40 vs all-position control — design (control_10iter)

Purpose: answer whether **sample40 itself** (not merely the passage of self-play
time) changes the external generalization trajectory versus all-position
training, using one shared immutable anchor and only the sampling knob varying.

## Design

- Shared immutable anchor: content-addressed copy of the verified production
  current best **iter236** (sha256 `ed1a4c6447b76338ba2dbb8aee18796858bcdc6b3e0e4a60d00f95d16ba4398b`),
  copied into both arm roots before either runs; neither arm reads a mutable
  production pointer after prepare.
- Arm A: `max_positions_per_game = 40`, `evenly_spaced_v1`.
- Arm B: `max_positions_per_game = 0`, all positions retained.
- Duration: 10 iterations per arm (interleaved by the A/B driver), `games=1000`,
  `max_positions=250000`, reads pinned 300.
- Frozen: architecture (b8c128), games, reads, temperature, source mix, replay,
  epochs, batch, LR, evaluator hashes. Only the sampling knob differs.

## Instrumentation (required)

- Observed per-game sampling ledger (always-on, P3C).
- Step-level gradient audit per arm (`BETACHESS_GRADIENT_AUDIT=1`; per-arm files
  `gradient_audit_<arm>.jsonl`).
- Frozen activation probe on each arm's final checkpoint.
- Full-corpus book evaluation + **won/lost class-stratified paired bootstrap**;
  win top-1/top-5 comparison.
- Frozen search-quality suite and frozen holdout metrics.
- Data-distribution / replay / source-mix diagnostics via the P3V generator.

## Evidence rules

- No direct arena-promotion claim; no automatic adoption.
- Final state `DECISION_REVIEW_REQUIRED`; both arms preserved.
- Diagnostics generator ingests per-arm audit + probe JSONL; class-level
  predicted-WDL/calibration via `--backfill-book-predictions`.

## Commands

```
python tools/run_positions_ab.py prepare \
    --base-ckpt model_data/current_net_b8c128_iter236.pth.tar \
    --run-id control_10iter --start-global 236 --depths 10 \
    --games 1000 --max-positions 250000
python tools/run_positions_ab.py run \
    --exp experiments/position_sampling_ab_control_10iter --depths 10
python tools/run_positions_ab.py eval \
    --exp experiments/position_sampling_ab_control_10iter
```

The driver owns gradient-audit enablement for the P4 audited protocol: an
audited extension declares `gradient_audit.required = true` in its manifest, and
`run` then injects `BETACHESS_GRADIENT_AUDIT=1` and a distinct per-arm sink
itself, with a fresh-child preflight before any worker launches. No operator
shell export is required (or trusted). Legacy/non-P4 experiments keep the
previous default and may pass `--gradient-audit off` explicitly.

This is the only next causal training experiment; it runs after P0–P3 and
remains gated on explicit approval in normal workflow.
