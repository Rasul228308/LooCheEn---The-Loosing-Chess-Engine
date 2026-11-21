# Human-only long run — proposal (PROPOSED, not approved)

Date: 2026-11-21. No long run started. This supersedes the one-epoch-per-iteration
chunked run with a continuous optimizer and schedule. Numbers are PROPOSED until
the user approves.

## 1. One continuous optimizer and schedule

Replace the current "fresh AdamW + 250-step warmup restarted every iteration"
with a single optimizer and schedule that spans the whole run.

- Optimizer: one `AdamW` (lr 3e-4, weight_decay 0.01, amsgrad False, eps default),
  constructed ONCE at iteration 1 start from the iter235 (or later) base checkpoint.
- Warmup: `LinearLR(start_factor 0.001, total_iters 250)` run ONCE at the very
  start of the run (not per iteration).
- Main schedule (proposed, pick one on approval):
  - (A) constant LR 3e-4 after warmup (matches the 3-iteration result; simplest).
  - (B) cosine anneal from 3e-4 to 1e-5 over the total step budget (LC0-style;
    needs a chosen total-step budget first).
  - Recommendation: start with (A); switch to (B) only if validation plateaus
    and a total budget is fixed.
- LR record: 3e-4 is the highest LR with a monotone negative post-warmup slope
  from the 3-point check (1e-4 near-flat, 3e-4 -2.91e-4, 1e-3 plateaus).

## 2. Optimizer state in checkpoints

Iteration checkpoints today hold only `model_state_dict` + `model_config`
(+ encoding_version). For a continuous run the checkpoint must also persist the
optimizer and scheduler so a resume does not reset momentum. Proposed additions:

- `save_model_checkpoint` (or a new `save_run_checkpoint`) additionally writes:
  `optimizer_state_dict`, `scheduler_state_dict`, `global_step`, `iteration`,
  `rng_state` (torch/numpy/random/cuda), and a `manifest_identity`.
- Resume restores all of the above (the crash-resume path already restores
  model/optimizer/scheduler/global_step/RNG; extend the same fields to the
  iteration checkpoint so iteration boundaries are also lossless).
- Keep the checkpoint small enough: AdamW state is ~2x params (fp32 moments),
  ~2 x 2.75M x 4 B = ~22 MB extra per checkpoint; acceptable under the 50 GB
  disk floor (keep last 3 + anchors).

## 3. Per-game exposure cap of 2

Currently every train row is presented 3 times (3 iterations x 1 epoch), and
~30% of rows repeat a board (start position = 2.0% of rows). Proposal:

- Maintain a per-game pass counter (`game_id -> passes`).
- Before a row is presented, skip it if its game already reached 2 passes in
  the current run.
- Cap = 2 passes per game total across the long run (a game is ~50 rows on
  average; ~2 passes keeps the opening-repeat over-weighting bounded).
- Requires: a `game_id`-keyed ledger (game IDs are already in each row), and a
  deterministic skip that composes with the seeded RandomSampler.

## 4. P3 preparation plan (preparation only, no training)

P3 = 12 monthly dumps 2025-11..2026-10, already downloaded and zstd-verified
under `datasets/human_antichess_preflight/monthly/{month}/`.

- Parse each month once (stdlib `compression.zstd` + `chess.pgn`, ~500 games/s).
- Admission (same contract as P1): variant Antichess; official speed bullet/blitz;
  both ratings present; average >= 1500; termination != Abandoned; not bot-vs-bot;
  result in 1-0/0-1/1/2. Human-vs-bot keeps human mover rows only.
- Dedupe: exclude any game whose GameId OR either account already appears in the
  API set (22,846 games) or in P1 (99,969 selected). Precedence unchanged
  (`X_api > V2_both > V1_one > T_train`).
- Build uint8 shards per month (same `human_shards.build_shards` path), capped to
  a per-month row budget so disk stays under the 50 GB floor.
- Report per-month admission/band/speed/overlap before any selection; no training
  until the long-run plan above is approved.
- One heavy job at a time (parse + shard = nice, low priority); pause if the
  training run is active.

## Register

All numbers here are PROPOSED: continuous AdamW lr 3e-4 (A) vs cosine (B);
250-step warmup once; optimizer/scheduler/global_step/RNG persisted in iteration
checkpoints; per-game exposure cap 2; P3 admission/dedupe identical to P1 with a
per-month row budget. See `docs/NUMERICAL_DECISIONS.md`.
