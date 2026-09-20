# Large-replay controlled experiment — design (NOT launched)

Status: **DESIGN_ONLY_PENDING_PREFLIGHT_RESULTS_AND_EXPLICIT_USER_APPROVAL**

No training, self-play, replay sweep, or arena match was launched. This document
freezes one controlled replay-horizon experiment so it can be reviewed and, only
after explicit approval, executed with a single changed variable.

## Scientific basis

- All-position sampling (`max_positions_per_game = 0`) remains the production-safe
  and experimental operating recipe (audited c20 matched result).
- Fixed evenly-spaced sample40 is not revisited in this workstream.
- Capacity preflight (see `protocols/replay_semantics_and_capacity.md`) measured
  that current replay is ≈0.25 of one fresh generation (cap 15,000 rows vs
  ≈61,124 fresh rows/generation), and that a 4-generation buffer (244,496 rows)
  costs ≈15.5 s load+dedup and ≈1.0 GB RAM. Replay horizon is therefore a real,
  under-configured axis with a measured safe enlargement.

## Fixed recipe (unchanged across arms)

All positions retained (`max_positions_per_game=0`); verified 8×128 SE(16)
architecture; 1000 games/iteration; reads pinned 300; 6 epochs; LR 0.002;
temperature 1.0; batch 256; identical loss weights; identical source mix
(lichess/external curriculum unchanged); identical evaluator hashes, book corpus,
holdout, activation probe, and gradient audit. No arena gate. No bot/engine data.
No architecture scaling. No value-target change.

## Shared immutable anchor

One new content-addressed anchor seeded identically into both arms, taken from
the current verified all-position line after preflight:

- proposed checkpoint: `control_all_positions` c20 endpoint (iter256),
  sha256 `dda0428a2320b2f721fd386c703a124b379c9bd3493c52f5e45def4f30389e49`.

No mutable production pointer is used; the anchor is copied and hash-verified.

## Arms and single changed variable

| arm | replay behavior |
|---|---|
| `control` | Current replay exactly: legacy loader, `training.max_replay_positions = 15000`, `replay_generation_aware = false`. |
| `large_replay` | Generation-aware loader, global cap `244,496` rows, `replay_target_generations = 4`, `replay_per_generation_positions = 0`, newest-generation-first. |

**Single changed variable:** replay horizon/capacity and its generation-aware
retention policy. Fresh games, source mix, sampling, epochs, batch, LR, loss
weights, architecture, and evaluators are frozen.

## Iteration budget

10 iterations per arm (same block length as the c1–c10 matched block), interleaved
by the existing A/B driver.

## Required instrumentation

Replay provenance + row-age records; per-game sampling ledger; gradient audit;
activation probes; full lifecycle/lineage verification; book, frozen suite, and
holdout evaluation; performance decomposition; train/validation losses by head;
source/replay/current-generation contribution. Replay-age histogram and
source/age contribution are mandatory report sections.

## Endpoints

- **Primary:** full-corpus paired labeled-book value accuracy at final
  checkpoints, won and lost class-stratified paired bootstrap (10,000 resamples,
  seed 7), paired per FEN.
- **Secondary:** book top-1/top-5; frozen search-quality policy/value metrics;
  frozen holdout metrics; value calibration by true won/lost class; replay-age
  distribution and effective unique exposure; training resource cost per
  iteration; gradient/AMP event rates.

## Decision rules

- Large replay is favorable only if it improves or preserves overall and
  class-specific external metrics without a resolved contradictory regression,
  within the predeclared resource limits (global cap ≤ 250,000 rows; replay
  load+dedup ≲ 30 s/iteration; ColumnarData replay RAM ≲ 1.5 GB).
- A value gain accompanied by a large policy/search/holdout regression is
  `MIXED_EXTERNAL_EVIDENCE`, not an adoption.
- A class tradeoff is not an overall improvement.
- A non-firing safety gate is not evidence of efficacy.
- Direct arena remains diagnostic-only and is never a stopping/selection/
  promotion/adoption signal.
- No automatic production adoption; end at `DECISION_REVIEW_REQUIRED`.

## Resource guardrails

- Never exceed the measured safe RAM budget; the recommended cap is clamped to
  250,000 rows (≈1.0 GB replay ColumnarData measured).
- Data/replay stage must stay within a predeclared fraction of iteration wall
  time; measured replay cost ≈15.5 s vs ≈8–14 min/iteration (well under 5%).
- No single high-volume generation may dominate: the per-generation quota is
  available and set to 0 only because observed generations are near-equal in size.
- Source categories required by the frozen recipe are never silently evicted.

## Expected compute cost

2 arms × 10 iterations ≈ 3–5 hours based on the audited c20 per-depth wall time
(≈8–14 min), plus ≈15 s/iteration replay loading.

## Accept / reject / inconclusive

- **Accept:** large replay improves or preserves the primary book value endpoint
  (overall and won class) within resource limits.
- **Reject:** a resolved regression on the primary endpoint or a resource-limit
  breach.
- **Inconclusive:** confidence intervals include 0.

## Launch rule

Do not execute. Wait for explicit user approval. Any later execution must begin
with the driver-owned gradient-audit preflight and the automatic paired-depth
audit gate from the P4 audited-extension protocol.

## Addendum: activated configuration contract (2026-09-20)

The replay configuration surface is now implemented and validated
(`config.TrainingSettings`; see the configuration-contract section of
`protocols/replay_semantics_and_capacity.md`). Reviewed activation artifact:
`protocols/large_replay_activation_config.json`. Exact resolved fields:

- control: `replay_generation_aware=false`, `max_replay_positions=15000` (legacy
  path, byte-for-byte unchanged).
- candidate: `replay_generation_aware=true`, `max_replay_positions=244496`,
  `replay_recent_generation_count=4`, `replay_per_generation_positions=0`,
  `replay_hard_max_positions=250000`, `replay_selection_seed=7`,
  `replay_allow_above_hard_max=false`, `replay_generation_fallback_legacy=false`.

Activation preflight (read-only,
`diagnostics/replay_capacity_preflight/activation_preflight_2026-09-20/`):
candidate selected 244,496 rows over 5 generations, deduped 242,769 rows,
≈986.6 MB ColumnarData RAM; deterministic repeatability = true; legacy baseline =
15,000 rows. Production `settings.json` is unchanged.

Runner integration is the remaining separately-approvable item: the A/B driver
currently mirrors one shared `settings.json` into both arm roots, so a per-arm
replay overlay must be applied before launch. **No runner change was made by this
activation.**
